"""检索计划生成、Embedding 粗排、Rocchio 纠偏、LLM 结构化精排。

实现方式统一为 OpenAI 兼容接口，改 .env 即可切换 DeepSeek / Gemini / OpenAI。
未配置 LLM_API_KEY 时自动使用离线可复现评估器，便于无密钥跑通链路。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from schemas import (
    DIRECTION_COLUMN,
    NOT_MENTIONED,
    EvaluationBatch,
    PaperCandidate,
    PaperEvaluation,
    PerspectivePreset,
    ResultRow,
    SearchPlan,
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
            "papers": [c.to_llm_payload() for c in candidates],  # 白名单，绝不含 URL/DOI
        }
        batch = await self._structured(EVAL_SYSTEM, json.dumps(payload, ensure_ascii=False), EvaluationBatch)
        return _align_evaluations(batch.evaluations, candidates, columns)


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
class Embedder:
    """OpenAI 兼容 /embeddings；未配置则用内置离线哈希向量（无下载、可复现）。"""

    def __init__(
        self,
        model: str = "local-hash-v1",
        api_key: str = "",
        base_url: str = "",
        force_local: bool = False,
        dim: int = 512,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.force_local = force_local
        self.dim = dim
        self.mode = "api" if (api_key and base_url and not force_local) else "local"

    async def embed(self, texts: Sequence[str]) -> np.ndarray:
        if self.mode == "api":
            try:
                return await self._embed_api(texts)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Embedding API 失败，降级本地向量：%s: %s", type(exc).__name__, exc)
        return self._embed_local(texts)

    async def _embed_api(self, texts: Sequence[str]) -> np.ndarray:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                self.base_url + "/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": list(texts)},
            )
            resp.raise_for_status()
            data = resp.json().get("data", [])
            data = sorted(data, key=lambda x: x.get("index", 0))
            mat = np.asarray([d["embedding"] for d in data], dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            return mat / np.maximum(norms, 1e-12)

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

    def rocchio(self, pos_ids: Sequence[str], neg_ids: Sequence[str]) -> None:
        """q_new = q_old + 0.7 * mean(v_pos) - 0.5 * mean(v_neg)"""
        q = self.query_vec.copy()

        def mean_vec(ids: Sequence[str]) -> Optional[np.ndarray]:
            vs = [self.vectors[i] for i in ids if i in self.vectors]
            return np.mean(vs, axis=0) if vs else None

        pos = mean_vec(pos_ids)
        if pos is not None:
            q = q + 0.7 * pos
        neg = mean_vec(neg_ids)
        if neg is not None:
            q = q - 0.5 * neg
        norm = np.linalg.norm(q)
        if norm > 0:
            q = q / norm
        self.query_vec = q
        self.scores = {
            cid: float(np.dot(vec, q)) for cid, vec in self.vectors.items()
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
    scores = mat @ q
    vectors = {c.internal_id: mat[i] for i, c in enumerate(candidates)}
    pairs = sorted(
        ((c, float(scores[i])) for i, c in enumerate(candidates)),
        key=lambda x: -x[1],
    )
    return Ranking(pairs, q, vectors)


def _chunks(items: Sequence[PaperCandidate], size: int = 10) -> List[List[PaperCandidate]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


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
) -> List[ResultRow]:
    """仅对『新进入 Top N 且尚未评估』的文献补跑精排；已评估直接复用缓存。

    error_log：可选的失败记录列表，按 LLM 异常类型分类后追加，供 UI 诊断面板展示。
    anchor_focus / ignore_context / reference_directions：定向检索的单轴对齐信息，
    精排时一并注入，避免模型因「背景主题不同」错误扣分。
    """
    targets = [c for c, _ in ranking.pairs[:top_n]]
    uncached = [c for c in targets if c.internal_id not in cache]
    batches = _chunks(uncached, 10)
    logger.info("精排：Top %d 篇，缓存命中 %d 篇，补跑 %d 篇（%d 批）",
                len(targets), len(targets) - len(uncached), len(uncached), len(batches))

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
        body = "\n".join(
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
    """把文本里的网址替换成占位符，确保 LLM 既看不到也不能改写链接。"""
    return re.sub(r"https?://\S+", "[链接已移除]", str(text or ""))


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
