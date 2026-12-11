"""检索计划生成、Embedding 粗排、Rocchio 纠偏、LLM 结构化精排。

实现方式统一为 OpenAI 兼容接口，改 .env 即可切换 DeepSeek / Gemini / OpenAI。
未配置 LLM_API_KEY 时自动使用离线可复现评估器，便于无密钥跑通链路。
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from core.schemas import (
    DEFAULT_CITATION_ROLE,
    DIRECTION_COLUMN,
    NOT_MENTIONED,
    EvaluationBatch,
    OutlineSection,
    PaperCandidate,
    PaperEvaluation,
    PerspectivePreset,
    ResultRow,
    SearchPlan,
    SectionEvalBatch,
    SectionPaperEval,
    SectionPaperRow,
    TopicOutlinePlan,
    directions_to_en,
)

logger = logging.getLogger("lit-finder.ranker")

# --------------------------------------------------------------------------- #
# Prompts：防幻觉抽表约束写死在这里
# --------------------------------------------------------------------------- #
PLAN_SYSTEM = """你是学术检索规划器。仅依据用户给出的需求文本（以及可选的样本文献正文）生成检索计划。
硬性规则：
1. 不得把需求中没有提到的具体方法、数据集、样本量写进检索式。
2. query 应为适合 OpenAlex/S2/PubMed 的英文或中文关键词串，突出方法与数据维度。
3. hard_filters 仅允许 year_min / year_max / language / require_abstract / min_citations。
   language 必须是 ISO-639-1 两字母代码（如 "en"、"zh"），无法确定就留空字符串；严禁输出 "English"、"Chinese"、"英文" 这类写法。
   year_min / year_max / language 不确定时一律留空（0 或 ""），不要凭推测收紧年份或语言，否则会把大量相关文献误杀。
4. 只输出一个 JSON 对象，不要 Markdown 代码块，不要解释。
5. 不要输出任何 URL 或 DOI。
6. 若提供了 sample_text（样本文献正文/摘要），必须优先依据它提炼特征；只有没有 sample_text 时才依据 requirement 与种子标题推测。
7. 当 reference_directions 非空时，必须做「单轴对齐」，围绕这些方向输出下面三个字段：
   - anchor_focus：只保留严格属于参考方向的核心特征（方法/模型/实验设计/数据与特征/指标），用精炼短语写清楚要对齐什么。
   - ignore_context：明确列出样本文献中不用于对齐的背景领域、病种、研究对象、材料或场景，逗号分隔。
   - hyde_anchor_text：100~150 词英文的「理想目标摘要」，融合 anchor_focus 与 requirement 的新场景，彻底洗掉 ignore_context 里的背景词。
8. anchor_focus、hyde_anchor_text、query 中禁止出现 ignore_context 里的背景领域词；跨领域借鉴时宁可只保留方法/数据特征。
9. 当 reference_directions 为空时，anchor_focus / ignore_context / hyde_anchor_text 输出空字符串。
10. boolean_queries 必须围绕 anchor_focus（及用户要求的新场景），禁止带入 ignore_context 的原领域词。

输出 JSON 对象必须完整包含以下字段结构：
{
  "perspective": "字符串",
  "seed_doi": "字符串或 null",
  "seed_title": "字符串",
  "query": "字符串",
  "keywords": ["字符串"],
  "hard_filters": {"year_min": 数字或0, "year_max": 数字或0, "language": "字符串", "require_abstract": true或false, "min_citations": 数字},
  "extraction_columns": ["字符串"],
  "rationale": "字符串",
  "reference_directions": ["字符串"],
  "anchor_focus": "字符串",
  "ignore_context": "字符串",
  "hyde_anchor_text": "字符串",
  "boolean_queries": ["字符串"]
}"""

EVAL_SYSTEM = """你是严格的文献精排与结构化抽表器。必须遵守以下硬性规则，违反即无效：
1. 只能依据每条文献提供的 abstract 字段提取信息。禁止使用你自己的先验知识、标题推测或常识补全。
2. 如果 abstract 没有明确提及某个抽取列，该列必须原样输出字符串 "摘要未提及"；不得输出空字符串、null、"无"、"未知"或任何推测内容。
3. abstract 中只提到部分内容时，只摘录原文依据，不要补齐未提及的部分。
4. internal_id 必须逐字原样返回，不得改写、重排、增删。
5. relevance_score 只衡量摘要与用户需求的匹配程度，范围 0-10。
6. 你不会收到任何 URL 或 DOI；也不要输出任何 URL 或 DOI。
7. 只输出一个 JSON 对象，不要 Markdown 代码块，不要额外解释。
8. 当输入给出 reference_directions / anchor_focus / ignore_context 时，relevance_score 衡量的是「在参考方向上可借鉴的程度」：
   - 不要因为背景领域、病种、研究对象或材料不同而扣分；
   - 只有方法/模型/设计/数据维度本身不相关，才给低分；
   - 背景主题相同但方向不相关，也不应给高分。
9. 若 extracted 包含「方向对标点」列：用一句话说明该文献在指定方向上与样本的共通点及差异。
   这一列允许综合 abstract 与参考方向做判断，但不得虚构 abstract 中不存在的方法或数据；
   abstract 完全无法支撑时仍输出 "摘要未提及"。

输出 JSON 对象必须完整包含以下字段结构（extracted 的键必须等于输入的 extraction_columns）：
{
  "evaluations": [
    {
      "internal_id": "与输入逐字一致的字符串",
      "relevance_score": 0到10的数字,
      "relevance_reason": "字符串",
      "extracted": {"抽取列名": "摘要原文依据或 摘要未提及"}
    }
  ]
}"""


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


# --------------------------------------------------------------------------- #
# LLM 异常分类：不再笼统吞掉，按类型给出可定位的原因
# --------------------------------------------------------------------------- #
LLM_ERROR_LABELS: Dict[str, str] = {
    "auth": "鉴权失败（API Key 无效或无权限）",
    "balance": "账户余额/额度不足",
    "rate_limit": "触发限流",
    "timeout": "请求超时",
    "network": "网络连接失败",
    "bad_request": "请求被服务端拒绝（常见于模型名或参数不支持）",
    "server": "服务端错误",
    "json": "模型输出不是合法 JSON",
    "schema": "输出未通过 Pydantic 字段校验",
    "unknown": "未分类异常",
}

LLM_ERROR_HINTS: Dict[str, str] = {
    "auth": "检查 .env 里的 LLM_API_KEY 是否与 LLM_BASE_URL 匹配（DeepSeek 要用 sk- 开头的 platform key）。",
    "balance": "到服务商控制台充值或换一个可用 Key。",
    "rate_limit": "降低并发/稍后重试；DeepSeek 免费额度容易触发 429。",
    "timeout": "检查网络或代理；可把请求超时调大后重试。",
    "network": "检查本机网络、代理与防火墙是否能访问 LLM_BASE_URL。",
    "bad_request": "确认 LLM_MODEL 名称存在；如填写了 LLM_STRUCTURED_MODE=json_schema，DeepSeek 不支持，改回 json_object。",
    "server": "服务商侧异常，稍后重试。",
    "json": "通常为偶发；已自动重试，若持续出现可降低 temperature 到 0。",
    "schema": "模型输出字段不合规（常见于 internal_id 被改写）；已带上错误信息重试，多次失败请换更强模型。",
    "unknown": "查看下方原始异常与响应片段定位。",
}


class LLMError(RuntimeError):
    """带分类的 LLM 异常，供 UI 直接展示可定位的诊断信息。"""

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        http_status: Optional[int] = None,
        raw_excerpt: str = "",
        fields: Optional[List[str]] = None,
        attempts: int = 1,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.http_status = http_status
        self.raw_excerpt = raw_excerpt[:400]
        self.fields = fields or []
        self.attempts = attempts

    @property
    def label(self) -> str:
        return LLM_ERROR_LABELS.get(self.kind, LLM_ERROR_LABELS["unknown"])

    @property
    def hint(self) -> str:
        return LLM_ERROR_HINTS.get(self.kind, LLM_ERROR_HINTS["unknown"])

    def as_dict(self) -> Dict[str, Any]:
        return {
            "类型": self.kind,
            "说明": self.label,
            "HTTP": str(self.http_status) if self.http_status is not None else "-",
            "尝试次数": int(self.attempts),
            "涉及字段": "、".join(self.fields) if self.fields else "-",
            "原始输出片段": self.raw_excerpt or "-",
            "建议": self.hint,
        }


def classify_llm_error(exc: BaseException, *, attempts: int = 1) -> LLMError:
    """把各家 SDK 的异常收敛成可定位的 LLMError。"""
    if isinstance(exc, LLMError):
        return exc

    name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)

    raw = ""
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            raw = resp.text or ""
        except Exception:  # noqa: BLE001
            raw = ""

    if isinstance(exc, ValidationError):
        fields: List[str] = []
        for item in exc.errors():
            loc = ".".join(str(x) for x in item.get("loc", ())) or "<root>"
            if loc not in fields:
                fields.append(loc)
        return LLMError(
            "schema",
            f"{LLM_ERROR_LABELS['schema']}：{exc.error_count()} 处错误，涉及字段 {', '.join(fields[:6])}",
            fields=fields[:6],
            raw_excerpt=str(exc)[:400],
            attempts=attempts,
        )

    if isinstance(exc, json.JSONDecodeError):
        return LLMError("json", f"{LLM_ERROR_LABELS['json']}：{exc.msg}（位置 {exc.pos}）", attempts=attempts)

    if status == 401 or status == 403 or "Authentication" in name or "PermissionDenied" in name:
        return LLMError("auth", f"{LLM_ERROR_LABELS['auth']}：{exc}", http_status=status or 401, raw_excerpt=raw, attempts=attempts)
    if status == 402 or "InsufficientBalance" in name or "insufficient_quota" in str(exc).lower():
        return LLMError("balance", f"{LLM_ERROR_LABELS['balance']}：{exc}", http_status=status or 402, raw_excerpt=raw, attempts=attempts)
    if status == 429 or "RateLimit" in name:
        return LLMError("rate_limit", f"{LLM_ERROR_LABELS['rate_limit']}：{exc}", http_status=status or 429, raw_excerpt=raw, attempts=attempts)
    if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)) or "Timeout" in name:
        return LLMError("timeout", f"{LLM_ERROR_LABELS['timeout']}：{exc or name}", attempts=attempts)
    if isinstance(exc, httpx.ConnectError) or "Connect" in name or "APIConnection" in name:
        return LLMError("network", f"{LLM_ERROR_LABELS['network']}：{exc or name}", attempts=attempts)
    if status == 400 or "BadRequest" in name:
        return LLMError("bad_request", f"{LLM_ERROR_LABELS['bad_request']}：{exc}", http_status=400, raw_excerpt=raw, attempts=attempts)
    if status is not None and 500 <= int(status) < 600:
        return LLMError("server", f"{LLM_ERROR_LABELS['server']}：{exc}", http_status=int(status), raw_excerpt=raw, attempts=attempts)

    return LLMError("unknown", f"{name}: {exc}", http_status=status, raw_excerpt=raw, attempts=attempts)


# --------------------------------------------------------------------------- #
# LLM 客户端：真实（OpenAI 兼容）
# --------------------------------------------------------------------------- #
class LLMClient:
    """OpenAI 兼容结构化输出客户端。DeepSeek / Gemini / OpenAI 通用。"""

    mode = "llm"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        structured_mode: str = "json_object",
        temperature: float = 0.0,
    ) -> None:
        from openai import AsyncOpenAI

        self.model = model
        self.structured_mode = structured_mode
        self.temperature = temperature
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    @staticmethod
    def _parse_response(resp: Any, schema: Any, attempt: int) -> Any:
        """解析 + 校验，失败时抛出带分类的 LLMError（不再笼统报 Exception）。"""
        content = ""
        if getattr(resp, "choices", None):
            content = resp.choices[0].message.content or ""
        if not content.strip():
            raise LLMError("json", "模型返回空内容（content 为空）", attempts=attempt)
        try:
            obj = json.loads(_strip_fences(content))
        except json.JSONDecodeError as exc:
            raise LLMError(
                "json",
                f"模型输出不是合法 JSON：{exc.msg}（位置 {exc.pos}）",
                raw_excerpt=content,
                attempts=attempt,
            ) from exc
        try:
            return schema.model_validate(obj)
        except ValidationError as exc:
            fields: List[str] = []
            for item in exc.errors():
                loc = ".".join(str(x) for x in item.get("loc", ())) or "<root>"
                if loc not in fields:
                    fields.append(loc)
            raise LLMError(
                "schema",
                f"输出未通过字段校验：{exc.error_count()} 处错误，涉及字段 {', '.join(fields[:6])}",
                fields=fields[:6],
                raw_excerpt=json.dumps(obj, ensure_ascii=False)[:400],
                attempts=attempt,
            ) from exc

    async def _structured(self, system: str, user: str, schema: Any, max_retries: int = 3) -> Any:
        schema_json = schema.model_json_schema()
        last: Optional[LLMError] = None

        for attempt in range(1, max_retries + 1):
            suffix = (
                f"\n\n上一次输出未通过 Schema 校验：{last}\n请严格修正后重新输出。"
                if last
                else ""
            )
            messages = [
                {
                    "role": "system",
                    "content": system + "\n\n输出必须符合以下 JSON Schema：\n" + json.dumps(schema_json, ensure_ascii=False),
                },
                {"role": "user", "content": user + suffix},
            ]
            kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            }

            # 默认（auto / json_object）直接走 json_object + Pydantic 手动校验，
            # 避免 DeepSeek 对 OpenAI 专属 strict json_schema 返回 400。
            # 只有显式配置 json_schema 时才先试原生 structured outputs。
            if self.structured_mode == "json_schema":
                try:
                    resp = await self.client.chat.completions.create(
                        **kwargs,
                        response_format={
                            "type": "json_schema",
                            "json_schema": {
                                "name": schema.__name__,
                                "strict": False,
                                "schema": schema_json,
                            },
                        },
                    )
                    return self._parse_response(resp, schema, attempt)
                except LLMError as exc:
                    last = exc
                    if exc.kind in ("auth", "balance"):
                        raise
                    logger.warning("原生 structured output 不可用（%s），降级 json_object", exc.kind)
                except Exception as exc:  # noqa: BLE001 - 供应商不支持 json_schema 时降级
                    last = classify_llm_error(exc, attempts=attempt)
                    logger.warning("原生 structured output 不可用（%s），降级 json_object", last.kind)

            try:
                resp = await self.client.chat.completions.create(
                    **kwargs, response_format={"type": "json_object"}
                )
                return self._parse_response(resp, schema, attempt)
            except LLMError as exc:
                last = exc
            except Exception as exc:  # noqa: BLE001
                last = classify_llm_error(exc, attempts=attempt)

            # 鉴权 / 余额 / 参数错误重试无意义，直接抛给上层做诊断展示
            if last is not None and last.kind in ("auth", "balance", "bad_request"):
                raise last
            logger.warning("LLM 调用失败（第 %d/%d 次，%s）：%s", attempt, max_retries, last.kind, last)
            if last is not None and last.kind in ("rate_limit", "timeout", "server", "network"):
                await asyncio.sleep(min(8.0, 2 ** (attempt - 1)))

        raise last or LLMError("unknown", "结构化输出连续失败且未捕获具体异常")

    async def generate_plan(
        self,
        requirement: str,
        seed_doi: Optional[str],
        seed_title: str,
        preset: PerspectivePreset,
        columns: Sequence[str],
        clean_text: str = "",
        reference_directions: Sequence[str] = (),
    ) -> SearchPlan:
        directions = [str(d) for d in (reference_directions or ())]
        user = json.dumps(
            {
                "requirement": requirement,
                "seed_doi": seed_doi,
                "seed_title": seed_title,
                "perspective": preset.key,
                "extraction_columns": list(columns),
                "reference_directions": directions,
                # 上传文件时优先喂清洗后的正文（最多 8000 字），否则留空由摘要兜底
                "sample_text": (clean_text or "")[:8000],
            },
            ensure_ascii=False,
        )
        plan = await self._structured(PLAN_SYSTEM, user, SearchPlan)
        # 以用户实际输入为准，避免模型回显改写导致 UI 与检索不一致
        plan.perspective = preset.key
        plan.seed_doi, plan.seed_title = seed_doi, seed_title
        plan.extraction_columns = list(columns)
        plan.reference_directions = directions
        if not directions:
            plan.anchor_focus = ""
            plan.ignore_context = ""
            plan.hyde_anchor_text = ""
        return plan

    async def evaluate(
        self,
        candidates: Sequence[PaperCandidate],
        columns: Sequence[str],
        requirement: str,
        anchor_focus: str = "",
        ignore_context: str = "",
        reference_directions: Sequence[str] = (),
    ) -> List[PaperEvaluation]:
        if not candidates:
            return []
        payload = {
            "requirement": requirement,
            "extraction_columns": list(columns),
            "reference_directions": [str(d) for d in (reference_directions or ())],
            "anchor_focus": anchor_focus or "",
            "ignore_context": ignore_context or "",
            "papers": [_llm_paper(c) for c in candidates],  # 白名单 + 网址擦除，绝不含 URL/DOI
        }
        batch = await self._structured(EVAL_SYSTEM, json.dumps(payload, ensure_ascii=False), EvaluationBatch)
        return _align_evaluations(batch.evaluations, candidates, columns)


def _llm_paper(candidate: PaperCandidate) -> Dict[str, Any]:
    """送模型的单篇载荷：白名单字段 + 文本内网址擦除。

    to_llm_payload() 已经从结构上剔除了 doi / landing_url / oa_pdf_url，
    但摘要正文里偶尔会夹带作者的 "data available at http://..." 之类网址，
    这里再擦一遍，确保模型连字符串层面的链接都接触不到。
    """
    payload = candidate.to_llm_payload()
    payload["title"] = _scrub_urls(payload.get("title", ""))
    payload["abstract"] = _scrub_urls(payload.get("abstract", ""))
    return payload


def _align_evaluations(
    evals: Sequence[PaperEvaluation],
    candidates: Sequence[PaperCandidate],
    columns: Sequence[str],
) -> List[PaperEvaluation]:
    """校验并补齐：ID 不得改写、缺失补全、列缺失填 '摘要未提及'。"""
    requested = [c.internal_id for c in candidates]
    by_id = {e.internal_id: e for e in evals if e.internal_id in requested}
    out: List[PaperEvaluation] = []
    for cid in requested:
        ev = by_id.get(cid)
        if ev is None:
            ev = PaperEvaluation(internal_id=cid, relevance_score=0.0, relevance_reason="LLM 未返回该条目，已按 0 分处理")
        ev.extracted = {col: ev.extracted.get(col, NOT_MENTIONED) or NOT_MENTIONED for col in columns}
        out.append(ev)
    return out


# --------------------------------------------------------------------------- #
# LLM 客户端：离线可复现兜底（无密钥时）
# --------------------------------------------------------------------------- #
COLUMN_HINTS: Dict[str, List[str]] = {
    "研究设计": ["random", "cohort", "case-control", "trial", "队列", "随机", "回顾", "前瞻"],
    "样本量": ["patients", "participants", "subjects", "n =", "n=", "例", "样本", "cells", "细胞"],
    "人群/入排标准": ["inclusion", "exclusion", "eligible", "纳入", "排除", "患者"],
    "数据来源": ["dataset", "database", "registry", "data from", "dataset of", "数据来自", "数据库"],
    "随访时长": ["follow-up", "months", "years", "随访"],
    "主要终点": ["primary endpoint", "primary outcome", "主要终点", "主要结局"],
    "统计方法": ["regression", "cox", "kaplan", "statistical", "回归", "统计"],
    "关键结论": ["we found", "results show", "conclusion", "结果表明", "发现"],
    "任务类型": ["classification", "detection", "segmentation", "task", "分类", "检测", "分割"],
    "模型/架构": ["model", "network", "cnn", "transformer", "模型", "网络"],
    "训练数据量": ["training set", "images", "samples", "训练集", "训练数据"],
    "评价指标": ["auc", "accuracy", "sensitivity", "specificity", "dice", "准确率", "敏感度"],
    "对比基线": ["compared with", "baseline", "对比", "基线"],
    "外部验证": ["external validation", "independent cohort", "外部验证", "独立队列"],
    "研究方法": ["method", "approach", "using", "we used", "方法", "采用"],
    "研究对象/材料": ["diamond", "nanoparticle", "cells", "probe", "细胞", "纳米", "探针", "材料"],
    "探针/材料": ["diamond", "nanoparticle", "probe", "纳米金刚石", "探针", "材料"],
    "温度分辨率": ["resolution", "temperature resolution", "分辨率", "温度分辨率"],
    "对照条件": ["control", "baseline", "compared", "对照", "对照组"],
    "关键指标": ["resolution", "accuracy", "sensitivity", "指标", "分辨率"],
    "主要结论": ["we found", "results show", "conclusion", "结果表明", "结论"],
    "局限性": ["limitation", "however", "局限", "不足"],
    "方向对标点": ["method", "approach", "framework", "设计", "方法", "模型"],
}

STOPWORDS = {"的", "和", "与", "及", "在", "对", "中", "为", "是", "了", "a", "of", "the", "and", "for"}

# 离线评估器专用：中文需求 -> 英文摘要可命中的术语（真实 LLM 不需要）
ZH_EN_HINTS: Dict[str, List[str]] = {
    "活细胞": ["living cell", "live cell", "intracellular", "inside living cells"],
    "细胞内": ["intracellular", "inside cells", "living cell"],
    "纳米尺度": ["nanometre scale", "nanometer scale", "nanoscale"],
    "温度测量": ["thermometry", "temperature measurement", "temperature sensing"],
    "温度": ["temperature", "thermometry"],
    "荧光": ["fluorescent", "fluorescence"],
    "纳米金刚石": ["nanodiamond", "nanodiamonds"],
    "量子": ["quantum", "nv center", "nitrogen-vacancy"],
    "分辨率": ["resolution", "sensitivity", "microkelvin"],
    "样本量": ["sample", "cells", "participants", "subjects"],
    "细胞数": ["cells", "number of cells"],
    "对照": ["control", "baseline", "compared", "comparison"],
    "实验数据": ["experiment", "experimental", "in vitro"],
    "数据来源": ["data from", "dataset", "database"],
    "方法": ["method", "using", "approach"],
}


def _query_keywords(text: str) -> List[str]:
    low = text.lower()
    tokens: List[str] = []
    for zh, ens in ZH_EN_HINTS.items():
        if zh in low:
            tokens.extend(ens)
    tokens.extend(re.findall(r"[a-z]{3,}", low))
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", low):
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    seen = set()
    out: List[str] = []
    for t in tokens:
        if t in STOPWORDS or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out[:24]


def _find_snippet(abstract: str, column: str) -> str:
    if not abstract:
        return NOT_MENTIONED
    hints = COLUMN_HINTS.get(column, [column])
    low = abstract.lower()
    for hint in hints:
        pos = low.find(hint.lower())
        if pos >= 0:
            start = max(0, pos - 45)
            end = min(len(abstract), pos + len(hint) + 95)
            snippet = re.sub(r"\s+", " ", abstract[start:end]).strip()
            return ("…" if start > 0 else "") + snippet + ("…" if end < len(abstract) else "")
    return NOT_MENTIONED


def _mock_hyde(keywords: Sequence[str], dirs_en: Sequence[str], requirement: str) -> str:
    """离线兜底锚点：英文、100 词左右，只带方法/数据维度，不带具体背景领域。"""
    core = ", ".join([f'"{k}"' for k in list(keywords)[:12]]) or "the target method"
    focus = ", ".join(dirs_en) or "the reference direction"
    return (
        f"This study addresses {focus} as its central contribution rather than a specific application "
        f"domain. The work builds on {core}. It reports the experimental or modeling setup in detail, "
        "the dataset and the engineered features, the evaluation protocol and the quantitative results, "
        "and it compares the approach against baselines under controlled conditions. Limitations of the "
        "design and the conditions under which the method transfers to other fields are discussed "
        "explicitly. Background disease, organism, material and cohort names are deliberately omitted so "
        "that the methodology can be judged independently of the original subject area. "
        "(offline mock anchor, 非 LLM 生成)"
    )


def _mock_direction_note(candidate: PaperCandidate, keywords: Sequence[str]) -> str:
    """离线模式下给『方向对标点』一个保守提示，不做真实判断。"""
    text = f"{candidate.title} {candidate.abstract}".lower()
    hits = [k for k in list(keywords)[:12] if k and k in text]
    if hits:
        return f"（离线近似）与样本在以下方向词上重合：{'、'.join(hits[:5])}；差异需人工复核。"
    return NOT_MENTIONED


class MockLLMClient:
    """离线评估器：只用于未配置密钥时跑通链路，不替代真实 LLM 判定。"""

    mode = "mock"

    async def generate_plan(
        self,
        requirement: str,
        seed_doi: Optional[str],
        seed_title: str,
        preset: PerspectivePreset,
        columns: Sequence[str],
        clean_text: str = "",
        reference_directions: Sequence[str] = (),
    ) -> SearchPlan:
        dirs = [str(d) for d in (reference_directions or ())]
        dirs_en = directions_to_en(dirs)
        keywords = _query_keywords(
            " ".join([requirement, (clean_text or "")[:1200], " ".join(dirs_en)])
        )
        anchor, ignore, hyde, boolean = "", "", "", []
        if dirs:
            anchor = "；".join(f"{label} → {' / '.join(en.split(', '))}" for label, en in zip(dirs, dirs_en))
            ignore = "样本文献的原始背景领域与研究对象（离线模式无法自动识别，请在 Step 2 手工确认）"
            hyde = _mock_hyde(keywords, dirs_en, requirement)
            if keywords[:3]:
                boolean.append(" AND ".join(f'"{k}"' for k in keywords[:3]))
        return SearchPlan(
            perspective=preset.key,
            seed_doi=seed_doi,
            seed_title=seed_title,
            query=" ".join(keywords[:8]),
            keywords=keywords[:10],
            hard_filters={"year_min": 2010, "require_abstract": True},
            extraction_columns=list(columns),
            rationale="离线评估器按需求文本提取关键词生成（非 LLM）。",
            reference_directions=dirs,
            anchor_focus=anchor,
            ignore_context=ignore,
            hyde_anchor_text=hyde,
            boolean_queries=boolean,
        )

    async def evaluate(
        self,
        candidates: Sequence[PaperCandidate],
        columns: Sequence[str],
        requirement: str,
        anchor_focus: str = "",
        ignore_context: str = "",
        reference_directions: Sequence[str] = (),
    ) -> List[PaperEvaluation]:
        keywords = _query_keywords(
            " ".join(
                [
                    requirement,
                    anchor_focus or "",
                    " ".join(directions_to_en(reference_directions)),
                ]
            )
        )
        out: List[PaperEvaluation] = []
        for c in candidates:
            text = (c.title + " " + c.abstract).lower()
            hits = sum(1 for k in keywords if k in text)
            score = round(min(10.0, 1.5 + hits * 1.2 + min(c.cited_by_count, 50) / 100.0), 2)
            extracted = {
                col: _find_snippet(c.abstract, col) for col in columns if col != DIRECTION_COLUMN
            }
            if DIRECTION_COLUMN in columns:
                extracted[DIRECTION_COLUMN] = _mock_direction_note(c, keywords)
            out.append(
                PaperEvaluation(
                    internal_id=c.internal_id,
                    relevance_score=score,
                    relevance_reason=f"离线评估器：摘要命中 {hits} 个需求关键词（非 LLM 判定）。",
                    extracted=extracted,
                )
            )
        return out


# --------------------------------------------------------------------------- #
# Embedding
# --------------------------------------------------------------------------- #
_EMBED_MAX_RESPONSE_BYTES = 5 * 1024 * 1024  # 单次 /embeddings 响应体硬上限（v2.0）


class Embedder:
    """双模向量器：远程语义（OpenAI 兼容 `/embeddings`）+ 本地哈希兜底。

    - 未配置 `api_key` / `base_url` / `model` 时走本地哈希（零依赖、可复现）；
    - 远程模式先查 SQLite `embedding_cache`（float32 BLOB），命中即 0 请求；
    - 任一批次异常（超时 / 鉴权 / 条数或维度不符 / NaN、Inf / 响应超 5MB）**整个实例降级**
      到哈希，且**绝不把哈希向量写回 `embedding_cache`**，避免污染后续命中。
    """

    def __init__(
        self,
        model: str = "local-hash-v1",
        api_key: str = "",
        base_url: str = "",
        force_local: bool = False,
        dim: int = 512,
        storage: Any = None,
        batch_size: int = 32,
        timeout: float = 15.0,
        max_chars: int = 2000,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.force_local = force_local
        self.dim = dim
        self.storage = storage
        self.batch_size = max(1, int(batch_size))
        self.timeout = float(timeout)
        self.max_chars = max(1, int(max_chars))
        self.mode = "api" if (api_key and base_url and model and not force_local) else "local"
        self._api_broken = False
        self.stats: Dict[str, Any] = {"mode": "remote" if self.mode == "api" else "hash",
                                      "cache_hits": 0, "cache_misses": 0,
                                      "remote_calls": 0, "fallbacks": 0}

    # ---- 对外 ---- #
    async def embed(self, texts: Sequence[str]) -> np.ndarray:
        prepared = [self._prepare(text) for text in texts]
        if self.mode == "api" and not self._api_broken:
            try:
                return await self._embed_remote(prepared)
            except Exception as exc:  # noqa: BLE001 —— 远程失败必须降级而不是中断检索
                self._api_broken = True
                self.stats["mode"] = "hash_fallback"
                self.stats["fallbacks"] += 1
                logger.warning("Embedding 远程失败，本次实例降级本地哈希：%s: %s",
                               type(exc).__name__, exc)
        return self._embed_local(prepared)

    def embed_stats(self) -> Dict[str, Any]:
        """给诊断摘要用：mode / 缓存命中 / 远程调用次数。"""
        return dict(self.stats)

    # ---- 内部 ---- #
    def _prepare(self, text: Any) -> str:
        """脱敏 + 截断 + 空白占位：既防 URL/DOI 外泄，也避免上游对空串报 400。"""
        cleaned = _scrub_urls(str(text or "")).strip()
        if not cleaned:
            cleaned = "[empty]"
        return cleaned[: self.max_chars]

    def _store(self) -> Any:
        return _storage_handle(self.storage)

    async def _embed_remote(self, texts: Sequence[str]) -> np.ndarray:
        from core.storage import make_embed_key

        store = self._store()
        keys = [make_embed_key(self.model, text) for text in texts]
        cached: Dict[str, List[float]] = {}
        if store is not None:
            try:
                cached = store.get_embeddings_batch(keys)
            except Exception as exc:  # noqa: BLE001 —— 缓存不可用不影响远程请求
                logger.warning("[storage] 向量缓存读取降级：%s", exc)
                cached = {}
        out: List[Optional[np.ndarray]] = [None] * len(texts)
        todo: List[tuple] = []
        width: Optional[int] = None
        for index, (text, key) in enumerate(zip(texts, keys)):
            vector = cached.get(key)
            if vector and (width is None or len(vector) == width):
                width = len(vector)
                out[index] = np.asarray(vector, dtype=np.float32)
            else:
                todo.append((index, key, text))
        self.stats["cache_hits"] += len(texts) - len(todo)
        self.stats["cache_misses"] += len(todo)

        for start in range(0, len(todo), self.batch_size):
            batch = todo[start:start + self.batch_size]
            matrix = await self._request([item[2] for item in batch])
            if width is None:
                width = int(matrix.shape[1])
            elif matrix.shape[1] != width:
                raise ValueError(f"向量维度不一致：{matrix.shape[1]} != {width}")
            if store is not None:
                try:
                    store.upsert_embeddings_batch([
                        dict(embed_key=key, model_name=self.model, vector=list(map(float, row)))
                        for row, (_, key, _) in zip(matrix, batch)])
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[storage] 向量缓存写入降级：%s", exc)
            for row, (index, _, _) in zip(matrix, batch):
                out[index] = row
        filled = [vec if vec is not None else np.zeros(width or 1, dtype=np.float32) for vec in out]
        return np.vstack(filled).astype(np.float32)

    async def _request(self, texts: Sequence[str]) -> np.ndarray:
        self.stats["remote_calls"] += 1
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST", self.base_url + "/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": list(texts)},
            ) as resp:
                resp.raise_for_status()
                # v2.0：响应体 5MB 硬上限 —— Content-Length 预检 + 流式分块读取超限即中止
                declared = resp.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > _EMBED_MAX_RESPONSE_BYTES:
                    raise ValueError(f"Embedding 响应体 {int(declared)} 字节，超过 "
                                     f"{_EMBED_MAX_RESPONSE_BYTES} 上限，已中止读取")
                total, chunks = 0, []
                async for piece in resp.aiter_bytes(65536):
                    total += len(piece)
                    if total > _EMBED_MAX_RESPONSE_BYTES:
                        raise ValueError(f"Embedding 响应体超过 {_EMBED_MAX_RESPONSE_BYTES}"
                                         f" 字节上限，已中止读取")
                    chunks.append(piece)
            payload = json.loads(b"".join(chunks).decode("utf-8", "replace"))
        data = sorted(payload.get("data") or [], key=lambda x: x.get("index", 0))
        if len(data) != len(texts):
            raise ValueError(f"返回条数不匹配：{len(data)} != {len(texts)}")
        matrix = np.asarray([item.get("embedding") or [] for item in data], dtype=np.float32)
        if matrix.ndim != 2 or not matrix.size:
            raise ValueError("向量返回为空或形状非法")
        if not np.all(np.isfinite(matrix)):  # 拦截 NaN / Inf
            raise ValueError("向量包含 NaN 或 Inf")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)

    def _embed_local(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in _tokens(text):
                h = int.from_bytes(hashlib.md5(token.encode("utf-8")).digest()[:8], "big")
                vectors[i, h % self.dim] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)


def _tokens(text: str) -> List[str]:
    low = text.lower()
    out = re.findall(r"[a-z0-9]{2,}", low)
    cjk = re.findall(r"[\u4e00-\u9fff]+", low)
    for run in cjk:
        out.extend(run)
        out.extend(run[i : i + 2] for i in range(len(run) - 1))
    return out


# --------------------------------------------------------------------------- #
# 排序
# --------------------------------------------------------------------------- #
@dataclass
class Ranking:
    pairs: List[Tuple[PaperCandidate, float]]
    query_vec: np.ndarray
    vectors: Dict[str, np.ndarray]
    coarse_scores: Dict[str, float] = field(default_factory=dict)
    scores: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.coarse_scores = {c.internal_id: float(s) for c, s in self.pairs}
        self.scores = dict(self.coarse_scores)

    def rocchio(
        self,
        pos_ids: Sequence[str],
        neg_ids: Sequence[str],
        pos_weight: float = 0.7,
        neg_weight: float = 0.5,
    ) -> None:
        """q_new = q_old + pos_weight * mean(v_pos) - neg_weight * mean(v_neg)

        权重可由配置中心（EngineConfig.rocchio_pos_weight / neg_weight）下发，
        默认值保持 v1.2 行为不变。
        """
        q = self.query_vec.copy()
        pos_w = float(pos_weight)
        neg_w = float(neg_weight)

        def mean_vec(ids: Sequence[str]) -> Optional[np.ndarray]:
            # 维度不一致的向量直接跳过：本地哈希(512) 与远程模型(768/1024…) 可能混存
            vs = [self.vectors[i] for i in ids
                  if i in self.vectors and self.vectors[i].shape == q.shape]
            return np.mean(vs, axis=0) if vs else None

        pos = mean_vec(pos_ids)
        if pos is not None:
            q = q + pos_w * pos
        neg = mean_vec(neg_ids)
        if neg is not None:
            q = q - neg_w * neg
        norm = np.linalg.norm(q)
        if norm > 0:
            q = q / norm
        self.query_vec = q
        self.scores = {
            cid: (float(np.dot(vec, q)) if vec.shape == q.shape else 0.0)
            for cid, vec in self.vectors.items()
        }
        index = {c.internal_id: c for c, _ in self.pairs}
        self.pairs = sorted(
            ((index[cid], score) for cid, score in self.scores.items() if cid in index),
            key=lambda x: -x[1],
        )
        logger.info("Rocchio 重排完成：+pos=%d, -neg=%d", len(pos_ids), len(neg_ids))


def resolve_coarse_query(plan: Any, fallback: str) -> str:
    """粗排查询文本：有定向虚拟锚点时用它替换种子摘要，保证跨领域同方向文献拿高分。"""
    anchor = str(getattr(plan, "hyde_anchor_text", "") or "").strip()
    return anchor if anchor else fallback


async def coarse_rank(
    candidates: Sequence[PaperCandidate], query_text: str, embedder: Embedder
) -> Ranking:
    if not candidates:
        empty = np.zeros(embedder.dim, dtype=np.float32)
        return Ranking([], empty, {})
    texts = [query_text] + [f"{c.title}. {c.abstract}" for c in candidates]
    vecs = await embedder.embed(texts)
    q = vecs[0]
    mat = vecs[1:]
    if mat.size and mat.shape[1] != q.shape[0]:  # 维度不一致：整批退回哈希，绝不抛 ValueError
        logger.warning("粗排向量维度不一致（%s vs %s），已回退本地哈希",
                       mat.shape[1], q.shape[0])
        vecs = embedder._embed_local(texts)
        q, mat = vecs[0], vecs[1:]
    scores = mat @ q
    vectors = {c.internal_id: mat[i] for i, c in enumerate(candidates)}
    pairs = sorted(
        ((c, float(scores[i])) for i, c in enumerate(candidates)),
        key=lambda x: -x[1],
    )
    return Ranking(pairs, q, vectors)


def _chunks(items: Sequence[PaperCandidate], size: int = 10) -> List[List[PaperCandidate]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


# --------------------------------------------------------------------------- #
# 0-Token 缓存（M1）：命中即跳过 LLM 请求，逐步把重复检索变成 0 token
# --------------------------------------------------------------------------- #
def _storage_handle(storage: Any) -> Any:
    """显式传入的库优先；否则只认「上层已初始化」的单例，测试与冷启动不落盘。"""
    if storage is not None:
        return storage
    try:
        from core.storage import peek_storage

        return peek_storage()
    except Exception:  # noqa: BLE001 —— 本地库不可用不影响主流程
        return None


def _cache_bundle(task_type: str, ctx: Dict[str, Any], candidates: Sequence[Any],
                  model_name: str) -> Dict[str, Tuple[str, str]]:
    """{internal_id: (paper_key, cache_key)}；上下文哈希进键，改抽取列/方向即失效。"""
    from core.storage import make_cache_key, make_paper_key

    bundle: Dict[str, Tuple[str, str]] = {}
    for candidate in candidates:
        paper_key = make_paper_key(candidate)
        bundle[candidate.internal_id] = (
            paper_key, make_cache_key(task_type, paper_key, ctx, model_name))
    return bundle


def _cache_fetch(store: Any, keys: Dict[str, Tuple[str, str]]) -> Dict[str, Any]:
    try:
        return store.get_llm_cache_batch([key for _, key in keys.values()])
    except Exception as exc:  # noqa: BLE001
        logger.warning("[storage] 缓存读取降级：%s", exc)
        return {}


def _cache_write(store: Any, task_type: str, keys: Dict[str, Tuple[str, str]],
                 evaluations: Sequence[Any], model_name: str, payload_of: Any) -> int:
    records = []
    for item in evaluations:
        pair = keys.get(item.internal_id)
        if pair is None:  # 复用命中/异常兜底的结果不重复写
            continue
        records.append({"cache_key": pair[1], "paper_key": pair[0], "task_type": task_type,
                        "model_name": model_name, "payload": payload_of(item)})
    try:
        return store.set_llm_cache_batch(records)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[storage] 缓存写入降级：%s", exc)
        return 0


def _eval_payload(ev: PaperEvaluation) -> Dict[str, Any]:
    """缓存载荷：只含分数/理由/抽表，绝不含 URL 与 DOI。"""
    return {"relevance_score": ev.relevance_score, "relevance_reason": ev.relevance_reason,
            "extracted": dict(ev.extracted or {})}


def _eval_from_cache(candidate: Any, payload: Any,
                     columns: Sequence[str]) -> Optional[PaperEvaluation]:
    if not isinstance(payload, dict):
        return None
    try:
        score = float(payload.get("relevance_score"))
    except (TypeError, ValueError):
        return None
    extracted = payload.get("extracted")
    extracted = extracted if isinstance(extracted, dict) else {}
    return PaperEvaluation(
        internal_id=candidate.internal_id,
        relevance_score=score,
        relevance_reason=str(payload.get("relevance_reason") or "（本地缓存复用的历史评估）"),
        extracted={str(col): str(extracted.get(col) or NOT_MENTIONED) for col in columns},
    )


def _section_payload(ev: SectionPaperEval) -> Dict[str, Any]:
    return {"relevance_score": ev.relevance_score, "citation_role": ev.citation_role,
            "citation_usage": ev.citation_usage}


def _section_from_cache(candidate: Any, section_id: str, payload: Any) -> Optional[SectionPaperEval]:
    if not isinstance(payload, dict):
        return None
    try:
        score = float(payload.get("relevance_score"))
    except (TypeError, ValueError):
        return None
    return SectionPaperEval(
        internal_id=candidate.internal_id, section_id=section_id, relevance_score=score,
        citation_role=str(payload.get("citation_role") or DEFAULT_CITATION_ROLE),
        citation_usage=str(payload.get("citation_usage") or ""),
    )


async def fine_rank_incremental(
    ranking: Ranking,
    requirement: str,
    columns: Sequence[str],
    llm: Any,
    cache: Dict[str, PaperEvaluation],
    top_n: int,
    error_log: Optional[List[Dict[str, Any]]] = None,
    anchor_focus: str = "",
    ignore_context: str = "",
    reference_directions: Sequence[str] = (),
    cache_stats: Optional[Dict[str, int]] = None,
    storage: Any = None,
) -> List[ResultRow]:
    """仅对『新进入 Top N 且尚未评估』的文献补跑精排；已评估直接复用缓存。

    error_log：可选的失败记录列表，按 LLM 异常类型分类后追加，供 UI 诊断面板展示。
    anchor_focus / ignore_context / reference_directions：定向检索的单轴对齐信息，
    精排时一并注入，避免模型因「背景主题不同」错误扣分。
    cache_stats / storage：M1 的 0-Token 缓存入口；未传 storage 时只用「上层已初始化」
    的本地库，因此单测不会落盘。
    """
    targets = [c for c, _ in ranking.pairs[:top_n]]
    uncached = [c for c in targets if c.internal_id not in cache]

    # —— 0-Token 缓存：只对真实 LLM 生效；离线确定性兜底绝不读写模型缓存 ——
    store = _storage_handle(storage) if getattr(llm, "mode", "llm") == "llm" else None
    model_name = str(getattr(llm, "model", "") or "")
    keys: Dict[str, Tuple[str, str]] = {}
    hits = 0
    if store is not None and uncached:
        ctx = {
            "columns": [str(c) for c in columns],
            "requirement": str(requirement or ""),
            "anchor_focus": str(anchor_focus or ""),
            "ignore_context": str(ignore_context or ""),
            "reference_directions": [str(d) for d in (reference_directions or ())],
        }
        keys = _cache_bundle("seed_eval", ctx, uncached, model_name)
        found = _cache_fetch(store, keys)
        for candidate in list(uncached):
            cached = _eval_from_cache(
                candidate, (found.get(keys[candidate.internal_id][1]) or {}).get("payload"), columns
            )
            if cached is not None:
                cache[candidate.internal_id] = cached
                uncached.remove(candidate)
                hits += 1
    if cache_stats is not None:
        cache_stats["hits"] = int(cache_stats.get("hits", 0)) + hits
        cache_stats["misses"] = int(cache_stats.get("misses", 0)) + len(uncached)

    batches = _chunks(uncached, 10)
    fresh: List[PaperEvaluation] = []
    logger.info("精排：Top %d 篇，会话缓存 %d 篇，0-Token 命中 %d 篇，补跑 %d 篇（%d 批）",
                len(targets), len(targets) - len(uncached) - hits, hits, len(uncached), len(batches))

    if batches:
        results = await asyncio.gather(
            *[
                llm.evaluate(
                    batch,
                    columns,
                    requirement,
                    anchor_focus=anchor_focus,
                    ignore_context=ignore_context,
                    reference_directions=reference_directions,
                )
                for batch in batches
            ],
            return_exceptions=True,
        )
        for batch, result in zip(batches, results):
            if isinstance(result, Exception):
                err = classify_llm_error(result)
                logger.warning("精排批次失败（%s），按 0 分兜底：%s", err.kind, err)
                if error_log is not None:
                    record: Dict[str, Any] = {"阶段": "LLM 精排", "批次": [c.internal_id for c in batch]}
                    record.update(err.as_dict())
                    error_log.append(record)
                for c in batch:
                    cache[c.internal_id] = PaperEvaluation(
                        internal_id=c.internal_id,
                        relevance_score=0.0,
                        relevance_reason=f"精排失败（{err.label}），已按 0 分处理",
                        extracted={col: NOT_MENTIONED for col in columns},
                    )
            else:
                for ev in result:
                    cache[ev.internal_id] = ev
                    fresh.append(ev)

    if store is not None and fresh:
        _cache_write(store, "seed_eval", keys, fresh, model_name, _eval_payload)

    rows: List[ResultRow] = []
    for c in targets:
        ev = cache.get(c.internal_id)
        if ev is None:
            continue
        rows.append(
            ResultRow(
                internal_id=c.internal_id,
                title=c.title,
                year=c.year,
                journal=c.journal,
                authors=c.authors,
                source=c.source,
                doi=c.doi,
                coarse_score=ranking.coarse_scores.get(c.internal_id, 0.0),
                rerank_score=ranking.scores.get(c.internal_id, 0.0),
                relevance_score=ev.relevance_score,
                relevance_reason=ev.relevance_reason,
                extracted=ev.extracted,
            )
        )
    return rows


def backfill_urls(rows: Sequence[ResultRow], candidates: Sequence[PaperCandidate]) -> None:
    """唯一允许把真实 URL 写回结果的地方：按 internal_id 从代码层候选池回填。"""
    index = {c.internal_id: c for c in candidates}
    for row in rows:
        c = index.get(row.internal_id)
        if c is None:
            raise KeyError(f"internal_id {row.internal_id} 不在候选池中，拒绝回填 URL")
        row.landing_url = c.landing_url
        row.oa_pdf_url = c.oa_pdf_url
        row.doi = c.doi


# --------------------------------------------------------------------------- #
# 导出
# --------------------------------------------------------------------------- #
def rows_to_dataframe(rows: Sequence[ResultRow], columns: Sequence[str]):
    import pandas as pd

    data = []
    for r in rows:
        item: Dict[str, Any] = {
            "internal_id": r.internal_id,
            "相关度": r.relevance_score,
            "粗排分": round(r.coarse_score, 4),
            "重排分": round(r.rerank_score, 4),
            "标题": r.title,
            "年份": r.year,
            "期刊": r.journal,
            "数据源": r.source,
            "DOI": r.doi,
            "落地页": r.landing_url,
            "PDF": r.oa_pdf_url,
            "判定理由": r.relevance_reason,
        }
        for col in columns:
            item[col] = r.extracted.get(col, NOT_MENTIONED)
        data.append(item)
    return pd.DataFrame(data)


def _bibtex_key(row: ResultRow) -> str:
    author = (row.title or "paper").split()[0]
    author = re.sub(r"[^A-Za-z]", "", author) or "paper"
    year = str(row.year or "nd")
    word = re.sub(r"[^A-Za-z]", "", (row.title or "").split()[1] if len((row.title or "").split()) > 1 else "")
    return f"{author.capitalize()}{year}{word[:6].lower()}"


def to_bibtex(rows: Sequence[ResultRow]) -> str:
    entries = []
    for r in rows:
        authors = " and ".join(r.authors[:10]) if r.authors else "Unknown"
        fields = [
            ("author", authors),
            ("title", r.title),
            ("journal", r.journal or ""),
            ("year", str(r.year or "")),
            ("doi", r.doi or ""),
            ("url", r.landing_url),
        ]
        body = ",\n".join(
            f"  {k} = {{{v}}}" for k, v in fields if v
        )
        entries.append(f"@article{{{_bibtex_key(r)},\n{body}\n}}")
    return "\n\n".join(entries)


# --------------------------------------------------------------------------- #
# 选中文献跨篇总结（Part 1）
#
# 红线：入参只走白名单（标题/年份/期刊/摘要/已抽字段/方向对标点），
# 任何 URL、DOI、落地页字段都不进 payload；正文里的网址先被替换成占位符。
# --------------------------------------------------------------------------- #
SUMMARY_SYSTEM = """你是学术综述撰写助手。仅依据给定的 papers 字段撰写中文综述。
硬性规则：
1. 不得编造未给出的事实、数字、方法细节、数据集名称或结论；信息缺失就写「摘要未提及」。
2. 严禁输出任何 URL、DOI 或链接（包括 https://、doi.org 等），需要指代文献时只用 [P1][P2] 这类编号。
3. 不要引用 papers 之外的知识，也不要做超出摘要的判断。
4. 只输出一个 JSON 对象：{"markdown": "完整 Markdown 文本"}，不要 Markdown 代码块包裹。
5. markdown 必须按顺序包含这四个二级标题：
   ## 一、综合结论与共性脉络
   ## 二、方法与数据横向对比
   ## 三、针对需求与参考方向的借鉴建议
   ## 四、逐篇精要与局限性
   其中第二节必须是 Markdown 表格，表头至少包含：编号 | 文献 | 年份 | 研究方法 | 数据/样本 | 方向对标点。
"""


class SummaryReport(BaseModel):
    """LLM 跨篇总结的结构化外壳。"""

    markdown: str = Field(min_length=1)


@dataclass
class SummaryPaper:
    """跨篇总结的入参单元（刻意不含 URL / DOI / 落地页）。"""

    internal_id: str
    title: str
    year: Optional[int] = None
    journal: Optional[str] = None
    abstract: str = ""
    extracted: Dict[str, str] = field(default_factory=dict)


def to_summary_paper(row: Any, abstract: str = "", **extra: Any) -> SummaryPaper:
    """把 ResultRow（或任意带同名属性的对象）收敛成总结入参。"""
    extracted = getattr(row, "extracted", None) or {}
    if not isinstance(extracted, dict):
        extracted = {}
    return SummaryPaper(
        internal_id=str(getattr(row, "internal_id", "")),
        title=str(getattr(row, "title", "")),
        year=getattr(row, "year", None),
        journal=getattr(row, "journal", None),
        abstract=str(abstract or getattr(row, "abstract", "") or ""),
        extracted={str(k): str(v) for k, v in extracted.items()},
    )


def _scrub_urls(text: Any) -> str:
    """把文本里的网址与裸 DOI 替换成占位符，确保 LLM 既看不到也不能改写链接。"""
    cleaned = re.sub(r"https?://\S+", "[链接已移除]", str(text or ""))
    return re.sub(r"\b10\.\d{4,9}/[^\s,;)\]]+", "[DOI 已移除]", cleaned)


def _plan_attr(plan: Any, name: str, default: Any) -> Any:
    if isinstance(plan, dict):
        return plan.get(name, default)
    value = getattr(plan, name, default)
    return default if value is None else value


def _summary_payload(papers: Sequence[Any], user_need: str, plan: Any) -> Dict[str, Any]:
    """白名单载荷：逐篇只保留 6 个字段 + 方向对标点。"""
    columns = [str(c) for c in (_plan_attr(plan, "extraction_columns", []) or [])]
    directions = [str(d) for d in (_plan_attr(plan, "reference_directions", []) or [])]
    items: List[Dict[str, Any]] = []
    for index, paper in enumerate(papers, 1):
        row = to_summary_paper(paper) if not isinstance(paper, SummaryPaper) else paper
        extracted = {k: _scrub_urls(v) for k, v in row.extracted.items()}
        items.append(
            {
                "id": f"P{index}",
                "internal_id": row.internal_id,
                "title": _scrub_urls(row.title),
                "year": row.year,
                "journal": _scrub_urls(row.journal or ""),
                "abstract": _scrub_urls(row.abstract)[:1500],
                "extracted": extracted,
                "direction_note": extracted.get(DIRECTION_COLUMN, ""),
            }
        )
    return {
        "user_need": _scrub_urls(user_need)[:800],
        "reference_directions": directions,
        "anchor_focus": _scrub_urls(_plan_attr(plan, "anchor_focus", "")),
        "ignore_context": _scrub_urls(_plan_attr(plan, "ignore_context", "")),
        "extraction_columns": columns,
        "papers": items,
    }


def _most_common(values: Sequence[str]) -> str:
    counts: Dict[str, int] = {}
    for value in values:
        text = str(value or "").strip()
        if not text or text == NOT_MENTIONED:
            continue
        counts[text] = counts.get(text, 0) + 1
    if not counts:
        return ""
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _deterministic_summary(payload: Dict[str, Any], reason: str = "") -> str:
    """离线 / LLM 失败时的确定性汇总：只用已抽取字段，不编造内容。"""
    papers = payload.get("papers") or []
    columns = payload.get("extraction_columns") or []
    years = [p.get("year") for p in papers if isinstance(p.get("year"), int)]
    span = f"{min(years)}–{max(years)}" if years else "年份未标注"

    lines: List[str] = []
    if reason:
        lines.append(f"> ⚠️ {reason}；以下为本地确定性汇总。\n")

    lines.append("## 一、综合结论与共性脉络\n")
    lines.append(f"纳入 {len(papers)} 篇文献，年份跨度 {span}。")
    for column in columns[:3]:
        common = _most_common([p["extracted"].get(column, "") for p in papers])
        if common:
            lines.append(f"- 在「{column}」上出现最多的描述：{common[:120]}")
    if payload.get("reference_directions"):
        lines.append(
            "- 参考方向："
            + "、".join(payload["reference_directions"])
            + "；下表按方向对标点归纳各篇与本需求的共通点。"
        )
    lines.append("")

    lines.append("## 二、方法与数据横向对比\n")
    head = ["编号", "文献", "年份", "研究方法", "数据/样本", "方向对标点"]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "|".join([" --- "] * len(head)) + "|")
    for paper in papers:
        extracted = paper.get("extracted") or {}
        method = (
            extracted.get("研究方法")
            or extracted.get("方法")
            or next((v for k, v in extracted.items() if "方法" in k), NOT_MENTIONED)
        )
        data = (
            extracted.get("数据来源")
            or extracted.get("数据集")
            or next((v for k, v in extracted.items() if "数据" in k or "样本" in k), NOT_MENTIONED)
        )
        cells = [
            str(paper.get("id", "")),
            str(paper.get("title", ""))[:60],
            str(paper.get("year") or "-"),
            str(method)[:60].replace("|", "/"),
            str(data)[:60].replace("|", "/"),
            str(paper.get("direction_note") or "-")[:60].replace("|", "/"),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 三、针对需求与参考方向的借鉴建议\n")
    lines.append(f"需求原文：{payload.get('user_need') or '（未填写）'}")
    for paper in papers[:3]:
        note = paper.get("direction_note") or ""
        if note:
            lines.append(f"- [{paper['id']}] {note[:160]}")
    lines.append("- 建议优先复用上表中「数据/样本」描述最完整的方案，并在原文 Data Availability 处核对数据可得性。")
    lines.append("")

    lines.append("## 四、逐篇精要与局限性\n")
    for paper in papers:
        extracted = paper.get("extracted") or {}
        conclusion = (
            extracted.get("主要结论")
            or next((v for k, v in extracted.items() if "结论" in k), NOT_MENTIONED)
        )
        missing = [k for k, v in extracted.items() if str(v).strip() in ("", NOT_MENTIONED)]
        lines.append(f"- **[{paper.get('id')}] {paper.get('title', '')}**（{paper.get('year') or '年份未标注'}）")
        lines.append(f"  - 主要结论：{str(conclusion)[:200]}")
        if missing:
            lines.append(f"  - 局限性/信息缺口：{'、'.join(missing[:5])} 未在摘要中提及")
        else:
            lines.append("  - 局限性：摘要未提供对照条件与外部验证细节，需查原文。")
    lines.append("")
    return "\n".join(lines)


async def summarize_selected(
    papers: Sequence[Any],
    user_need: str,
    plan: Any = None,
    llm: Any = None,
) -> str:
    """对选中文献做跨篇总结，输出 Markdown（离线/失败自动兜底）。"""
    payload = _summary_payload(papers, user_need, plan)
    if not payload["papers"]:
        return ""

    if llm is None or getattr(llm, "mode", "mock") != "llm":
        return _deterministic_summary(payload, reason="当前为离线评估模式（未配置 LLM_API_KEY）")

    try:
        report = await llm._structured(
            SUMMARY_SYSTEM, json.dumps(payload, ensure_ascii=False), SummaryReport
        )
    except Exception as exc:  # noqa: BLE001 - 总结失败不能拖垮页面
        err = exc if isinstance(exc, LLMError) else classify_llm_error(exc)
        logger.warning("[summarize] LLM 总结失败：%s: %s", err.kind, err)
        return _deterministic_summary(payload, reason=f"LLM 总结失败（{err.kind}）：{err}")

    text = str(getattr(report, "markdown", "") or "").strip()
    if not text:
        return _deterministic_summary(payload, reason="LLM 返回空内容")
    return text


# --------------------------------------------------------------------------- #
# 主题 / 大纲驱动配文献（v1.2）
#
# 红线与既有链路一致：LLM 只拿到「章节描述 + 白名单文献字段」，
# 任何 URL / DOI / 落地页都不进 payload；真实链接最后由代码按 internal_id 回填。
# --------------------------------------------------------------------------- #
OUTLINE_SYSTEM = """你是学术写作大纲规划器。根据用户给出的主题与论文类型，规划章节并给出每节的检索策略。
硬性规则：
1. 不要编造具体文献、作者、年份或数据；只规划章节结构与检索词。
2. 章节标题与写作要点用中文；keywords 必须是英文短词（2~3 个单词一组，不要整句），2~3 组。
3. hyde_anchor_text 必须是 80~120 个英文单词的「理想文献摘要」（虚拟锚点），描述这一节希望引用什么样的研究，
   只写这类研究通常具备的方法/数据/结论特征，不要写具体论文名或链接。
4. 严禁输出任何 URL、DOI 或链接。
5. 只输出一个 JSON 对象：{"topic": 字符串, "paper_type": 字符串, "split_by_outline": true/false,
   "sections": [{"section_id": "S1", "title": 字符串, "writing_points": 字符串,
   "lit_preference": "classic_review|recent_empirical|method_data|balanced",
   "keywords": [字符串], "hyde_anchor_text": 字符串, "target_count": 数字}],
   "global_pubmed_keywords": [字符串]}
6. split_by_outline 为 true 时给 3~5 节；为 false 时只给 1 节（整篇合一）。
7. lit_preference 含义：classic_review=高引经典综述、recent_empirical=近 3 年最新实证、
   method_data=方法与数据支撑、balanced=均衡。
"""

SECTION_EVAL_SYSTEM = """你是学术配文助手。给定论文大纲中的一节，判断候选文献在该节的可用性。
硬性规则：
1. 只能依据每篇文献的 title / abstract / 年份 / 被引判断，摘要没写的信息一律按「摘要未提及」处理，不得猜。
2. 严禁输出任何 URL、DOI 或链接。
3. relevance_score 为 0~10 的浮点数，表示该文献对这一节的写作价值。
4. citation_role 只能取以下之一：经典奠基 / 权威综述 / 最新实证 / 方法/数据支撑 / 争议/对比观点。
5. citation_usage 用一句中文说明「这篇能支撑本节哪个论点、建议引在什么位置」，不超过 60 字。
6. 只输出 JSON：{"evaluations": [{"internal_id": 字符串, "section_id": 字符串,
   "relevance_score": 数字, "citation_role": 字符串, "citation_usage": 字符串}]}
"""

# 不同论文类型的默认章节骨架（离线兜底 / LLM 失败时使用）
_OUTLINE_TEMPLATES: Dict[str, List[Tuple[str, str, str]]] = {
    "学术综述": [
        ("研究背景与问题界定", "交代领域现状、核心概念与本文要回答的问题。", "classic_review"),
        ("国内外研究现状", "按技术路线梳理已有工作，指出代表性成果与共识。", "classic_review"),
        ("关键方法与技术路线", "对比主流方法的模型结构、训练方式与适用边界。", "method_data"),
        ("数据、评价与实证结果", "总结常用数据集、评价指标与已报道的性能区间。", "recent_empirical"),
        ("挑战与未来方向", "归纳局限性、争议点与可行的下一步研究。", "recent_empirical"),
    ],
    "实证研究论文": [
        ("引言与研究问题", "提出研究缺口与假设。", "classic_review"),
        ("文献回顾与理论框架", "梳理理论来源与既有实证结论。", "classic_review"),
        ("研究方法与数据", "说明样本、变量、模型设定与识别策略。", "method_data"),
        ("结果与稳健性检验", "报告主结果与对照/稳健性证据。", "recent_empirical"),
        ("结论与局限", "总结贡献、边界条件与未解决的问题。", "balanced"),
    ],
    "开题报告": [
        ("选题背景与意义", "说明问题来源、研究价值与现实需求。", "classic_review"),
        ("研究现状与缺口", "综述已有工作并指出尚未解决之处。", "classic_review"),
        ("研究目标与内容", "拆解研究问题、章节安排与预期产出。", "balanced"),
        ("研究方法与数据来源", "给出技术路线、数据获取与可行性论证。", "method_data"),
        ("进度安排与预期成果", "说明时间计划、风险与应对。", "balanced"),
    ],
    "行业/政策分析": [
        ("行业概况与发展阶段", "描述市场规模、产业链与关键参与者。", "balanced"),
        ("政策演进与监管框架", "梳理政策脉络与监管要点。", "classic_review"),
        ("现状问题与数据证据", "用统计数据指出结构性矛盾。", "recent_empirical"),
        ("国际经验比较", "对比其他市场的做法与效果。", "recent_empirical"),
        ("对策建议", "给出可执行的政策/商业建议。", "balanced"),
    ],
}

_HYDE_FILLER: Dict[str, str] = {
    "classic_review": (
        "Seminal and highly cited studies are expected, with explicit theoretical framing and widely "
        "adopted terminology. The work should define key concepts, summarize prior evidence, and "
        "establish the canonical baselines that later studies compare against. Reviews and position "
        "papers that consolidate a field are especially relevant, as they provide the vocabulary and "
        "the causal arguments that a background section needs. Reported claims should trace back to "
        "primary studies rather than blog posts or vendor documentation."
    ),
    "recent_empirical": (
        "Recent empirical studies are expected, reporting newly collected data, contemporary cohorts "
        "or benchmarks, and transparent evaluation protocols. Results should include effect sizes or "
        "performance metrics together with ablation studies, confidence intervals, and robustness "
        "checks against reasonable alternatives. Studies that publish their code, data, or "
        "pre-registration details are preferred, because they allow the reported numbers to be "
        "verified and compared across settings."
    ),
    "method_data": (
        "Methodological and data-oriented studies are expected, describing model architecture or "
        "analytical pipeline, dataset construction, preprocessing, feature design, and reproducible "
        "implementation details. Papers should state sample sizes, inclusion criteria, hardware or "
        "instrument settings, and the exact evaluation split, so that the protocol can be reproduced "
        "in a different laboratory. Availability statements pointing to public repositories are a "
        "strong signal of practical reusability."
    ),
    "balanced": (
        "A balanced mix of foundational and recent work is expected, covering problem definition, "
        "representative methods, data resources, and evaluation practice. The section should be "
        "supportable by both classic references that established the framing and up-to-date evidence "
        "that reports current performance. Studies are expected to describe their data sources and "
        "limitations explicitly, so that claims can be qualified rather than accepted at face value."
    ),
}


def _ascii_tokens(text: str, limit: int = 6) -> List[str]:
    """从主题里抽可用作英文检索词的原样英文片段（中文主题返回空）。"""
    tokens: List[str] = []
    for token in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", str(text or "")):
        low = token.lower()
        if low not in {t.lower() for t in tokens}:
            tokens.append(token)
    return tokens[:limit]


_PREF_KEYWORDS: Dict[str, List[str]] = {
    "classic_review": ["seminal review", "foundational theory", "highly cited overview"],
    "recent_empirical": ["recent empirical", "latest results", "cohort study"],
    "method_data": ["benchmark dataset", "method evaluation", "experimental protocol"],
    "balanced": ["research review", "empirical study", "method comparison"],
}


def _fallback_keywords(topic: str, section_title: str, preference: str = "balanced") -> List[str]:
    """英文检索词兜底：优先用主题里的英文词，其次按该节文献倾向给差异化短词。

    差异化很关键：各节关键词如果完全相同，离线模式下各节得分会全部打平，
    跨节去重就会把文献全塞进第一节。
    """
    base = _ascii_tokens(topic, 4)
    pool = list(_PREF_KEYWORDS.get(preference, _PREF_KEYWORDS["balanced"]))
    if base:
        derived = [" ".join(base[i : i + 2]) for i in range(0, len(base), 2)][:2]
        derived.append(f"{base[0].lower()} {pool[0]}")
        return derived[:3]
    return pool


def _deterministic_outline(
    topic: str, paper_type: str, split_by_outline: bool, target_per_section: int
) -> TopicOutlinePlan:
    """离线 / LLM 失败时的确定性大纲：固定骨架 + 由主题派生的英文锚点。"""
    skeleton = _OUTLINE_TEMPLATES.get(paper_type, _OUTLINE_TEMPLATES["学术综述"])
    if not split_by_outline:
        skeleton = [
            (
                f"{topic}：整体研究现状",
                "把背景、方法、数据与结论合并为一节，按主题整体配文献。",
                "balanced",
            )
        ]
    sections: List[OutlineSection] = []
    english_topic = " ".join(_ascii_tokens(topic, 5)) or "the research topic"
    for index, (title, points, preference) in enumerate(skeleton, 1):
        keywords = _fallback_keywords(topic, title, preference)
        hyde = (
            f"This section focuses on {title} in the context of {english_topic}. "
            + _HYDE_FILLER.get(preference, _HYDE_FILLER["balanced"])
            + " Studies are expected to report concrete methods, data sources, and quantitative "
            "outcomes, and to state their limitations explicitly."
        )
        sections.append(
            OutlineSection(
                section_id=f"S{index}",
                title=title,
                writing_points=points,
                lit_preference=preference,  # type: ignore[arg-type]
                keywords=keywords,
                hyde_anchor_text=hyde,
                target_count=target_per_section,
            )
        )
    return TopicOutlinePlan(
        topic=topic,
        paper_type=paper_type,
        split_by_outline=split_by_outline,
        sections=sections,
        global_pubmed_keywords=_ascii_tokens(topic, 5),
    )


def _normalise_outline(
    plan: TopicOutlinePlan,
    topic: str,
    paper_type: str,
    split_by_outline: bool,
    target_per_section: int,
) -> TopicOutlinePlan:
    """以用户输入为准收敛 LLM 结果：主题/类型/分节数/每节目标数。"""
    plan.topic = topic
    plan.paper_type = paper_type
    plan.split_by_outline = split_by_outline
    sections = list(plan.sections)
    if not split_by_outline:
        sections = sections[:1]
    elif len(sections) < 3:
        # LLM 只给 1~2 节时分节模式名不副实，用模板补足到 3 节
        extra = _deterministic_outline(topic, paper_type, True, target_per_section).sections
        sections = sections + [s for s in extra if all(s.title != x.title for x in sections)]
    sections = sections[:5]
    for index, section in enumerate(sections, 1):
        section.section_id = f"S{index}"
        section.target_count = max(1, min(15, int(target_per_section)))
        if not section.keywords:
            section.keywords = _fallback_keywords(topic, section.title, section.lit_preference)
        if not section.hyde_anchor_text:
            section.hyde_anchor_text = (
                f"This section focuses on {section.title} regarding "
                f"{' '.join(_ascii_tokens(topic, 5)) or 'the research topic'}. "
                + _HYDE_FILLER.get(section.lit_preference, _HYDE_FILLER["balanced"])
            )
    plan.sections = sections
    if not plan.global_pubmed_keywords:
        plan.global_pubmed_keywords = _ascii_tokens(topic, 5)
    return plan


async def generate_topic_outline(
    topic: str,
    paper_type: str = "学术综述",
    split_by_outline: bool = True,
    target_per_section: int = 5,
    llm: Any = None,
) -> TopicOutlinePlan:
    """生成大纲：LLM 优先，离线/失败回落确定性模板（不抛异常）。"""
    topic = str(topic or "").strip()
    if not topic:
        raise ValueError("主题不能为空")
    target_per_section = max(1, min(15, int(target_per_section)))

    if llm is None or getattr(llm, "mode", "mock") != "llm":
        return _deterministic_outline(topic, paper_type, split_by_outline, target_per_section)

    payload = json.dumps(
        {
            "topic": topic,
            "paper_type": paper_type,
            "split_by_outline": split_by_outline,
            "target_per_section": target_per_section,
        },
        ensure_ascii=False,
    )
    try:
        plan = await llm._structured(OUTLINE_SYSTEM, payload, TopicOutlinePlan)
    except Exception as exc:  # noqa: BLE001 - 大纲失败不能挡住流程
        err = exc if isinstance(exc, LLMError) else classify_llm_error(exc)
        logger.warning("[outline] LLM 生成大纲失败（%s）：%s", err.kind, err)
        return _deterministic_outline(topic, paper_type, split_by_outline, target_per_section)
    return _normalise_outline(plan, topic, paper_type, split_by_outline, target_per_section)


# ---- v2.1 追加：单节「按最新写作要点」重生成检索关键词与锚点摘要 ---------- #

SECTION_REGEN_SYSTEM = (
    "你是学术检索策略师。用户已定稿某一节的写作要点，请只为这一节重新规划检索策略。\n"
    "硬性规则：\n"
    "1. keywords 必须是英文短词（2~3 个单词一组，不要整句），2~3 组，与写作要点强相关；\n"
    "2. hyde_anchor_text 必须是 80~120 个英文单词的「理想文献摘要」（虚拟锚点），"
    "描述该节按最新要点希望引用什么研究，只写方法/数据/结论特征，不要写具体论文名或链接；\n"
    "3. 严禁输出任何 URL、DOI 或链接；不要复述写作要点原文；\n"
    '4. 只输出 JSON：{"keywords": [字符串], "hyde_anchor_text": 字符串}。'
)


class SectionRegenOutput(BaseModel):
    """单节重生成的 LLM 输出 Schema。"""

    keywords: List[str] = Field(default_factory=list)
    hyde_anchor_text: str = ""


def _norm_regen_input(text: str) -> str:
    """规范化入参：折叠空白，保证相同要点（仅排版差异）命中同一缓存键。"""
    return re.sub(r"\s+", " ", str(text or "").strip())


def regenerate_section_queries_and_anchor(
    topic: str,
    section_title: str,
    writing_points: str,
    lit_preference: str = "balanced",
    llm: Any = None,
    storage: Any = None,
) -> Dict[str, Any]:
    """按最新写作要点重生成单节的检索关键词与锚点摘要（同步入口）。

    - 仅依赖 (topic, section_title, writing_points, lit_preference)；缓存键 = 规范化入参哈希 + 模型；
    - 复用 llm_cache 表；相同要点重复点击 0 次模型调用；
    - 未配置 LLM / 调用失败时返回 ok=False + 人话 reason，绝不抛异常，绝不给占位数据冒充成功；
    - 返回 {ok, keywords: List[str], anchor: str, cached, reason, model}。
    """
    points = str(writing_points or "").strip()
    if not points:
        return {"ok": False, "reason": "本节写作要点为空：请先填写要点再重生成。",
                "keywords": [], "anchor": "", "cached": False, "model": ""}
    mode = str(getattr(llm, "mode", "mock"))
    model = str(getattr(llm, "model", "") or "")
    if mode != "llm":
        return {"ok": False,
                "reason": "未配置 LLM API Key，智能重生成不可用（检索词与锚点仍可手动修改，0-LLM 功能不受影响）。",
                "keywords": [], "anchor": "", "cached": False, "model": ""}

    pref = str(lit_preference or "balanced")
    payload = json.dumps({
        "topic": _norm_regen_input(topic)[:300],
        "section_title": _norm_regen_input(section_title)[:200],
        "writing_points": _norm_regen_input(points)[:2000],
        "lit_preference": pref,
    }, ensure_ascii=False)

    # 缓存键 = 规范化入参整体哈希 + 模型（与 translate 同一套 llm_cache 机制）
    cache_key = ""
    if storage is not None:
        try:
            from core.storage import make_cache_key
            digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
            cache_key = make_cache_key("outline_section_regen", digest, {"pref": pref}, model)
            hits = storage.get_llm_cache_batch([cache_key])
            if cache_key in hits:
                hit = hits[cache_key].get("payload") or {}
                kws = [str(k).strip() for k in (hit.get("keywords") or []) if str(k).strip()]
                anchor = str(hit.get("hyde_anchor_text") or "").strip()
                if kws and anchor:
                    return {"ok": True, "keywords": kws[:4], "anchor": anchor,
                            "cached": True, "reason": "", "model": model}
        except Exception as exc:  # noqa: BLE001 - 缓存读写失败不影响主链路
            logger.warning("[outline_regen] 缓存读取失败（跳过缓存）：%s", exc)
            cache_key = ""

    try:
        coro = llm._structured(SECTION_REGEN_SYSTEM, payload, SectionRegenOutput)
        result = asyncio.run(coro) if inspect.iscoroutine(coro) else coro
        kws = [str(k).strip() for k in (getattr(result, "keywords", None) or []) if str(k).strip()]
        anchor = str(getattr(result, "hyde_anchor_text", "") or "").strip()
    except Exception as exc:  # noqa: BLE001 - 重生成失败不能破坏分节数据
        err = exc if isinstance(exc, LLMError) else classify_llm_error(exc)
        logger.warning("[outline_regen] 重生成失败（%s）：%s", err.kind, err)
        return {"ok": False, "reason": f"重生成调用失败（{err.label}）：{str(exc)[:160]}",
                "keywords": [], "anchor": "", "cached": False, "model": model}

    # 模型部分缺席时用确定性兜底补齐（关键词/锚点都为空才算失败）
    if not kws:
        kws = _fallback_keywords(str(topic or section_title), str(section_title), pref)
    if not anchor:
        anchor = (
            f"This section focuses on {str(section_title or 'the topic')} regarding "
            f"{' '.join(_ascii_tokens(str(topic or ''), 5)) or 'the research topic'}. "
            + _HYDE_FILLER.get(pref, _HYDE_FILLER["balanced"])
        )
    if not kws or not anchor:
        return {"ok": False, "reason": "模型未返回有效的关键词或锚点，请重试或手动修改。",
                "keywords": [], "anchor": "", "cached": False, "model": model}

    if storage is not None and cache_key:
        try:
            storage.set_llm_cache_batch([{
                "cache_key": cache_key, "paper_key": "outline_regen",
                "task_type": "outline_section_regen", "model_name": model,
                "payload": {"keywords": kws[:4], "hyde_anchor_text": anchor},
            }])
        except Exception as exc:  # noqa: BLE001 - 写缓存失败不影响本次返回
            logger.warning("[outline_regen] 缓存写入失败：%s", exc)
    return {"ok": True, "keywords": kws[:4], "anchor": anchor,
            "cached": False, "reason": "", "model": model}



def _mock_section_eval(candidate: PaperCandidate, section: OutlineSection) -> SectionPaperEval:
    """离线分区精排：用短词覆盖率打分，角色由该节偏好决定。"""
    keywords = [str(k).lower() for k in (section.keywords or []) if str(k).strip()]
    haystack = f"{candidate.title} {candidate.abstract}".lower()
    hits = sum(1 for k in keywords if k and k in haystack)
    coverage = hits / max(1, len(keywords))
    score = round(min(10.0, 3.0 + 6.0 * coverage), 2)
    role_by_pref = {
        "classic_review": "经典奠基" if candidate.cited_by_count >= 100 else "权威综述",
        "recent_empirical": "最新实证",
        "method_data": "方法/数据支撑",
        "balanced": "方法/数据支撑",
    }
    return SectionPaperEval(
        internal_id=candidate.internal_id,
        section_id=section.section_id,
        relevance_score=score,
        citation_role=role_by_pref.get(section.lit_preference, "方法/数据支撑"),
        citation_usage=(
            f"可在「{section.title}」中作为{'方法' if '方法' in section.title else '论据'}参考，"
            f"摘要与本节关键词重合 {hits}/{max(1, len(keywords))}。"
        ),
    )


def _align_section_evals(
    evals: Sequence[SectionPaperEval],
    candidates: Sequence[PaperCandidate],
    section_id: str,
) -> List[SectionPaperEval]:
    """按 internal_id 对齐：缺失的补 0 分，多余的丢弃，section_id 以代码为准。"""
    by_id = {e.internal_id: e for e in evals}
    out: List[SectionPaperEval] = []
    for candidate in candidates:
        found = by_id.get(candidate.internal_id)
        if found is None:
            found = SectionPaperEval(
                internal_id=candidate.internal_id,
                section_id=section_id,
                relevance_score=0.0,
                citation_role="方法/数据支撑",
                citation_usage="模型未返回该篇的判定，已按 0 分处理。",
            )
        found.section_id = section_id
        out.append(found)
    return out


async def _eval_section(
    llm: Any,
    candidates: Sequence[PaperCandidate],
    section: OutlineSection,
    topic: str,
    error_log: Optional[List[Dict[str, Any]]] = None,
) -> List[SectionPaperEval]:
    if not candidates:
        return []
    if llm is None or getattr(llm, "mode", "mock") != "llm":
        return [_mock_section_eval(c, section) for c in candidates]

    payload = {
        "topic": topic,
        "section": {
            "section_id": section.section_id,
            "title": section.title,
            "writing_points": section.writing_points,
            "lit_preference": section.lit_preference,
        },
        # 白名单：绝不含 URL / DOI / 落地页
        "papers": [_llm_paper(c) for c in candidates],
    }
    try:
        batch = await llm._structured(
            SECTION_EVAL_SYSTEM, json.dumps(payload, ensure_ascii=False), SectionEvalBatch
        )
    except Exception as exc:  # noqa: BLE001 - 单节失败只影响本节
        err = exc if isinstance(exc, LLMError) else classify_llm_error(exc)
        logger.warning("[section_eval] %s 精排失败（%s）：%s", section.section_id, err.kind, err)
        if error_log is not None:
            record: Dict[str, Any] = {"阶段": f"分区精排 {section.section_id}", "批次": [c.internal_id for c in candidates]}
            record.update(err.as_dict())
            error_log.append(record)
        return [
            SectionPaperEval(
                internal_id=c.internal_id,
                section_id=section.section_id,
                relevance_score=0.0,
                citation_role="方法/数据支撑",
                citation_usage=f"本节精排失败（{err.label}），已按 0 分处理。",
            )
            for c in candidates
        ]
    return _align_section_evals(batch.evaluations, candidates, section.section_id)


async def rank_and_assign_sections(
    outline_plan: TopicOutlinePlan,
    candidates: Sequence[PaperCandidate],
    *,
    embedder: Embedder,
    llm: Any = None,
    total_limit: int = 45,
    per_section_cap: int = 10,
    top_n_extra: int = 4,
    error_log: Optional[List[Dict[str, Any]]] = None,
    cache_stats: Optional[Dict[str, int]] = None,
    storage: Any = None,
) -> List[SectionPaperRow]:
    """各节用自己的虚拟锚点粗排 → 分区精排 → 跨节去重 → 全局连续编号。"""
    sections = list(getattr(outline_plan, "sections", None) or [])
    pool = list(candidates)
    if not sections or not pool:
        return []

    anchors = [
        str(section.hyde_anchor_text or "").strip()
        or f"{section.title}. {' '.join(section.keywords or [])}"
        for section in sections
    ]
    docs = [f"{c.title}. {c.abstract}" for c in pool]
    vectors = await embedder.embed(anchors + docs)
    anchor_vecs = vectors[: len(anchors)]
    doc_vecs = vectors[len(anchors) :]

    coarse: Dict[str, Dict[str, float]] = {}
    rank_pos: Dict[str, Dict[str, int]] = {}
    per_section: Dict[str, List[PaperCandidate]] = {}
    union: Dict[str, PaperCandidate] = {}
    best_coarse: Dict[str, float] = {}

    for index, section in enumerate(sections):
        sims = doc_vecs @ anchor_vecs[index]
        ranked = sorted(
            zip(pool, sims.tolist()), key=lambda pair: -pair[1]
        )
        take = max(1, min(int(section.target_count) + int(top_n_extra), int(per_section_cap)))
        picked = ranked[:take]
        per_section[section.section_id] = [c for c, _ in picked]
        coarse[section.section_id] = {c.internal_id: float(score) for c, score in ranked}
        rank_pos[section.section_id] = {c.internal_id: pos for pos, (c, _) in enumerate(ranked)}
        for candidate, score in picked:
            union.setdefault(candidate.internal_id, candidate)
            best_coarse[candidate.internal_id] = max(best_coarse.get(candidate.internal_id, 0.0), float(score))

    # 总精排上限：超出时按「各节最高粗排分」保留最强的 45 篇
    if len(union) > total_limit:
        keep = sorted(union, key=lambda cid: -best_coarse.get(cid, 0.0))[:total_limit]
        keep_set = set(keep)
        union = {cid: cand for cid, cand in union.items() if cid in keep_set}
        for sid in list(per_section):
            per_section[sid] = [c for c in per_section[sid] if c.internal_id in keep_set]

    # 分区精排（各节独立并发）；先批量查 0-Token 缓存，命中项不再进 LLM 请求
    store = _storage_handle(storage) if getattr(llm, "mode", "mock") == "llm" else None
    model_name = str(getattr(llm, "model", "") or "")
    pending: Dict[str, List[PaperCandidate]] = {
        section.section_id: list(per_section.get(section.section_id, [])) for section in sections
    }
    section_keys: Dict[str, Dict[str, Tuple[str, str]]] = {}
    prefetched: Dict[str, List[SectionPaperEval]] = {}
    hits = 0
    if store is not None:
        for section in sections:
            sid = section.section_id
            if not pending[sid]:
                continue
            ctx = {
                "topic": str(outline_plan.topic or ""),
                "title": str(section.title or ""),
                "writing_points": str(section.writing_points or ""),
                "lit_preference": str(section.lit_preference or ""),
            }
            keys = _cache_bundle("section_eval", ctx, pending[sid], model_name)
            section_keys[sid] = keys
            found = _cache_fetch(store, keys)
            remain: List[PaperCandidate] = []
            for candidate in pending[sid]:
                cached = _section_from_cache(
                    candidate, sid, (found.get(keys[candidate.internal_id][1]) or {}).get("payload")
                )
                if cached is not None:
                    prefetched.setdefault(sid, []).append(cached)
                    hits += 1
                else:
                    remain.append(candidate)
            pending[sid] = remain
    if cache_stats is not None:
        cache_stats["hits"] = int(cache_stats.get("hits", 0)) + hits
        cache_stats["misses"] = int(cache_stats.get("misses", 0)) + sum(
            len(items) for items in pending.values())

    eval_lists = await asyncio.gather(
        *[
            _eval_section(llm, pending[section.section_id], section, outline_plan.topic, error_log)
            for section in sections
        ],
        return_exceptions=True,
    )
    evaluated: List[SectionPaperEval] = []
    fresh: List[SectionPaperEval] = []
    for section, result in zip(sections, eval_lists):
        evaluated.extend(prefetched.get(section.section_id, []))
        if isinstance(result, BaseException):
            logger.warning("[section_eval] %s 异常：%s", section.section_id, result)
            continue
        evaluated.extend(result)
        fresh.extend(result)

    if store is not None and fresh:
        for section in sections:
            keys = section_keys.get(section.section_id) or {}
            mine = [item for item in fresh if item.section_id == section.section_id]
            if mine and keys:
                _cache_write(store, "section_eval", keys, mine, model_name, _section_payload)

    # 跨节去重：同一篇只归属得分最高的那一节
    best_eval: Dict[str, SectionPaperEval] = {}
    for item in evaluated:
        current = best_eval.get(item.internal_id)
        if current is None:
            best_eval[item.internal_id] = item
            continue
        gap = item.relevance_score - current.relevance_score
        if gap > 1e-9:
            best_eval[item.internal_id] = item
        elif abs(gap) <= 1e-9:
            # 同分时归给「在该节内粗排位次更靠前」的一节，
            # 避免离线模式全打平时所有文献都被第一节吃掉。
            mine = rank_pos.get(item.section_id, {}).get(item.internal_id, 999)
            theirs = rank_pos.get(current.section_id, {}).get(current.internal_id, 999)
            if mine < theirs:
                best_eval[item.internal_id] = item

    eval_by_section: Dict[str, Dict[str, SectionPaperEval]] = {}
    for item in evaluated:
        eval_by_section.setdefault(item.section_id, {})[item.internal_id] = item

    index_by_id = {c.internal_id: c for c in union.values()}
    assigned: set = set()
    rows: List[SectionPaperRow] = []
    counter = 0

    for section in sections:
        sid = section.section_id
        target = max(1, int(section.target_count))
        mine = [e for e in best_eval.values() if e.section_id == sid]
        mine.sort(
            key=lambda e: (-e.relevance_score, -coarse.get(sid, {}).get(e.internal_id, 0.0))
        )
        chosen: List[SectionPaperEval] = []
        for item in mine:
            if len(chosen) >= target:
                break
            if item.internal_id in assigned:
                continue
            chosen.append(item)
            assigned.add(item.internal_id)

        # 补位：本节自己的粗排列表里还有没被别的章节认领的文献时补进来，
        # 避免「top-k 各节高度重叠 + 跨节去重」把某节留空。
        if len(chosen) < target:
            for candidate in per_section.get(sid, []):
                if len(chosen) >= target:
                    break
                if candidate.internal_id in assigned:
                    continue
                item = eval_by_section.get(sid, {}).get(candidate.internal_id)
                if item is None:
                    item = _mock_section_eval(candidate, section)
                chosen.append(item)
                assigned.add(candidate.internal_id)

        for item in chosen:
            candidate = index_by_id.get(item.internal_id)
            if candidate is None:
                continue
            counter += 1
            score = float(item.relevance_score)
            rows.append(
                SectionPaperRow(
                    internal_id=candidate.internal_id,
                    title=candidate.title,
                    year=candidate.year,
                    journal=candidate.journal,
                    authors=list(candidate.authors),
                    source=candidate.source,
                    doi=candidate.doi,
                    landing_url=candidate.landing_url,
                    oa_pdf_url=candidate.oa_pdf_url,
                    coarse_score=float(coarse.get(sid, {}).get(candidate.internal_id, 0.0)),
                    rerank_score=float(coarse.get(sid, {}).get(candidate.internal_id, 0.0)),
                    relevance_score=score,
                    relevance_reason=item.citation_usage,
                    extracted={},
                    section_id=sid,
                    global_index=counter,
                    citation_role=item.citation_role,
                    citation_usage=item.citation_usage,
                    section_score=score,
                    cited_by_count=int(getattr(candidate, "cited_by_count", 0) or 0),
                )
            )
    logger.info(
        "分区配文献：%d 节 / 候选 %d 篇 / 精排 %d 篇 / 入选 %d 篇",
        len(sections), len(pool), len(evaluated), len(rows),
    )
    return rows


# --------------------------------------------------------------------------- #
# M3：全文深度抽表 + 句级坐标溯源
# 全项目唯一「按需」LLM 调用点：仅对用户勾选的 ≤5 篇、且仅在精排之后二次深挖。
# 模型只允许输出「结论 + 坐标」，原文由代码按坐标回查 SQLite 回填，编造坐标一律拦截。
# --------------------------------------------------------------------------- #
DEEP_NOT_MENTIONED = "原文未提及"  # 深度抽表专用：与精排的「摘要未提及」区分开

DEEP_SYSTEM = """你是学术原文证据抽取器。只能依据给定的 evidence 片段与 tables 作答，禁止引入外部知识。
硬性规则：
1. 每个抽取列输出一个对象 {"value": "简明结论（中文，不超过 60 字）", "evidence_ref": "片段坐标"}。
2. evidence_ref 只能从给定片段的 ref 标签原样复制（形如 p4#2 / T1）；找不到依据就填 ""，value 填 "原文未提及"。
3. 不得编造页码、不得拼接坐标、不得输出任何链接或 DOI。
4. 严格输出 JSON：{"cells": {"列名": {"value": "...", "evidence_ref": "..."}}}"""


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _deterministic_cells(bundle: Dict[str, Any], columns: Sequence[str]) -> Dict[str, Dict[str, str]]:
    """离线兜底：按列名词元在证据里找最相近的一段，坐标只取真实存在的 ref。"""
    chunks = list(bundle.get("chunks") or [])
    cells: Dict[str, Dict[str, str]] = {}
    for column in columns:
        terms, best, score = set(_tokens(str(column))), None, 0.0
        for chunk in chunks:
            overlap = len(terms & set(_tokens(str(chunk.get("text") or ""))))
            if overlap > score:
                best, score = chunk, overlap
        if best is None:  # 列名与正文无词元交集时，退到得分最高的一段（仍用真实坐标）
            best = chunks[0] if chunks else None
        if best is None:
            cells[str(column)] = {"value": DEEP_NOT_MENTIONED, "evidence_ref": ""}
            continue
        sentence = re.split(r"(?<=[。.!?])\s+", str(best.get("text") or ""))[0][:120]
        cells[str(column)] = {"value": sentence or DEEP_NOT_MENTIONED,
                              "evidence_ref": str(best.get("coord_ref") or "")}
    return cells


def _cells_with_provenance(paper_key: str, raw: Dict[str, Any], columns: Sequence[str],
                           store: Any, diag: Dict[str, Any]) -> List[Dict[str, Any]]:
    """逐列核验坐标：查不到即视为编造，清空引用并标 verified=False。"""
    rows: List[Dict[str, Any]] = []
    for column in columns:
        item = raw.get(str(column)) or {}
        value = str(item.get("value") or "").strip() or DEEP_NOT_MENTIONED
        ref = str(item.get("evidence_ref") or "").strip()
        hit = None
        if ref:
            try:
                hit = store.get_evidence_by_ref(paper_key, ref)
            except Exception:  # noqa: BLE001 - 核验失败按「未核验」处理，绝不信任模型
                hit = None
        if ref and hit is None:
            diag["hallucinated_refs"] = int(diag.get("hallucinated_refs", 0)) + 1
            rows.append({"column": str(column), "value": value, "evidence_ref": "",
                         "verified": False, "quote_text": "", "page_num": 0, "section": ""})
            continue
        data = hit or {}
        rows.append({"column": str(column), "value": value,
                     "evidence_ref": ref if hit else "",
                     "verified": bool(hit), "quote_text": str(data.get("text") or ""),
                     "page_num": int(data.get("page_num") or 0),
                     "section": str(data.get("section") or "")})
    return rows


async def deep_extract_with_provenance(
    papers: Sequence[Any],
    columns: Sequence[str],
    storage: Any,
    pdf_bytes_map: Optional[Dict[str, bytes]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
    llm: Any = None,
    queries: Sequence[str] = (),
    max_words: int = 700,
    max_papers: int = 5,
) -> List[Dict[str, Any]]:
    """对 ≤5 篇文献做全文深度抽表，每条结论都带可回查的原文坐标。"""
    from core.fulltext import parse_pdf_to_fulltext
    from core.local_rag import retrieve_evidence_bundle
    from core.storage import make_cache_key, make_paper_key
    from core.schemas import DeepExtractionPayload

    diag = diagnostics if isinstance(diagnostics, dict) else {}
    for name in ("llm_calls", "cache_hits", "parsed_fulltext", "abstract_fallbacks",
                 "hallucinated_refs", "truncated"):
        diag.setdefault(name, 0)
    diag.setdefault("warnings", [])
    cols = [str(c) for c in (columns or []) if str(c).strip()]
    batch = list(papers or [])
    if len(batch) > int(max_papers):
        diag["truncated"] = len(batch) - int(max_papers)
        diag["warnings"].append(f"深度抽表单批上限 {max_papers} 篇，已截断 {diag['truncated']} 篇")
        batch = batch[:int(max_papers)]
    store = _storage_handle(storage)
    if store is None or not cols:
        if store is None:
            diag["warnings"].append("本地库不可用，深度抽表已跳过")
        return []

    model_name = str(getattr(llm, "model", "") or "")
    use_llm = getattr(llm, "mode", "mock") == "llm"
    query_list = cols + [str(q) for q in (queries or []) if str(q).strip()]
    results: List[Dict[str, Any]] = []

    for paper in batch:
        key = str(_attr(paper, "paper_key") or "").strip() or make_paper_key(paper)
        if not key:
            continue
        stored_meta: Dict[str, Any] = {}
        if not _attr(paper, "oa_pdf_url") or not _attr(paper, "abstract"):
            try:  # API/MCP 只给 paper_key 时，元数据从本地库补齐
                stored_meta = store.get_papers([key]).get(key) or {}
            except Exception:  # noqa: BLE001 - 读库失败按缺省处理
                stored_meta = {}
        title = str(_attr(paper, "title") or stored_meta.get("title") or "")
        source_type = "fulltext"
        if not store.has_fulltext(key):
            source = ((pdf_bytes_map or {}).get(key) or str(_attr(paper, "oa_pdf_url") or "")
                      or str(stored_meta.get("oa_pdf_url") or ""))
            parsed: Dict[str, Any] = {"chunks": []}
            if source:
                parsed = parse_pdf_to_fulltext(source, key, store)
                diag["warnings"].extend(parsed.get("warnings") or [])
            if parsed.get("chunks"):
                diag["parsed_fulltext"] = int(diag["parsed_fulltext"]) + 1
        if store.has_fulltext(key):
            bundle = retrieve_evidence_bundle(key, query_list, store, max_words=max_words)
            if bundle.get("mode") in ("empty", "storage_error") or not bundle.get("chunks"):
                bundle = {"chunks": [], "tables": [], "total_words": 0}
        else:
            abstract = str(_attr(paper, "abstract") or stored_meta.get("abstract") or "").strip()
            source_type = "abstract_fallback"
            diag["abstract_fallbacks"] = int(diag["abstract_fallbacks"]) + 1
            bundle = {"chunks": ([{"chunk_id": f"{key}::abstract#1", "coord_ref": "abstract#1",
                                   "section": "abstract", "page_num": 1, "text": abstract,
                                   "score": 1.0}] if abstract else []),
                      "tables": [], "total_words": 0, "mode": "abstract"}

        evidence = [{"ref": str(c.get("coord_ref") or ""), "section": str(c.get("section") or ""),
                     "text": _scrub_urls(c.get("text"))} for c in bundle.get("chunks") or []]
        tables = [{"ref": str(t.get("table_ref") or ""), "caption": _scrub_urls(t.get("caption")),
                   "markdown": _scrub_urls(t.get("markdown"))} for t in bundle.get("tables") or []]
        ctx = {"columns": cols, "queries": query_list, "source_type": source_type,
               "evidence": [[e["ref"], hashlib.sha256(e["text"].encode("utf-8")).hexdigest()[:12]]
                            for e in evidence],
               "tables": [[t["ref"], hashlib.sha256(t["markdown"].encode("utf-8")).hexdigest()[:12]]
                          for t in tables]}
        cache_key = make_cache_key("deep_fulltext_eval", key, ctx, model_name)

        cached_payload: Optional[Dict[str, Any]] = None
        if use_llm and evidence:
            try:
                cached_payload = (store.get_llm_cache_batch([cache_key]).get(cache_key) or {}).get("payload")
            except Exception as exc:  # noqa: BLE001 - 缓存不可用直接走实时链路
                diag["warnings"].append(f"深度抽表缓存读取降级：{type(exc).__name__}")

        if isinstance(cached_payload, dict) and cached_payload.get("cells"):
            raw = cached_payload["cells"]
            source_type = str(cached_payload.get("source_type") or source_type)
            diag["cache_hits"] = int(diag["cache_hits"]) + 1
        elif not evidence:
            raw = {col: {"value": DEEP_NOT_MENTIONED, "evidence_ref": ""} for col in cols}
            diag["warnings"].append(f"{title[:40] or key} 无全文也无摘要，已标原文未提及")
        elif use_llm:
            payload = {"columns": cols, "evidence": evidence, "tables": tables}
            parsed_llm = await llm._structured(DEEP_SYSTEM, json.dumps(payload, ensure_ascii=False),
                                               DeepExtractionPayload)
            diag["llm_calls"] = int(diag["llm_calls"]) + 1
            raw = {str(k): {"value": v.value, "evidence_ref": v.evidence_ref}
                   for k, v in (parsed_llm.cells or {}).items()}
        else:
            raw = _deterministic_cells(bundle, cols)

        cells = _cells_with_provenance(key, raw, cols, store, diag)
        if use_llm and isinstance(cached_payload, dict) is False and evidence:
            records = [{"cache_key": cache_key, "paper_key": key, "task_type": "deep_fulltext_eval",
                        "model_name": model_name,
                        "payload": {"source_type": source_type,
                                    "cells": {c["column"]: {k: c[k] for k in
                                              ("value", "evidence_ref", "verified", "quote_text",
                                               "page_num", "section")} for c in cells}}}]
            try:
                store.set_llm_cache_batch(records)
            except Exception as exc:  # noqa: BLE001
                diag["warnings"].append(f"深度抽表缓存写入降级：{type(exc).__name__}")
        verified = sum(1 for c in cells if c["verified"])
        results.append({"paper_key": key, "title": title or key, "source_type": source_type,
                        "cells": cells, "tables": list(bundle.get("tables") or []),
                        "total_words": int(bundle.get("total_words") or 0),
                        "verified_count": verified, "cell_count": len(cells)})
    return results
