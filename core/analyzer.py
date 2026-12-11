"""学术共识与冲突雷达（M4 功能 A）+ 与引文体检共享的本地小工具。

雷达：≤8 篇、每篇证据 ≤150 词，**合并为 1 次** `json_object` 调用；模型只输出局部编号
1..N，真实标题 / 年份 / DOI 由 `papers` 编号对照回填，越界编号（如 `[99]`）在核验阶段过滤；
同输入二次调用命中 `llm_cache`，**0 Token**；离线或调用失败走确定性分组兜底且不写缓存。

功能 B（草稿引文体检）实现在 `core/factcheck.py`（为守住本文件 ≤350 行红线），
这里保留同名入口 `check_draft_citations` / `build_factcheck_markdown` 以免上层分叉。

红线：仅复用标准库 + storage + ranker 的 LLM 封装；送模型的证据全部经 `_scrub_urls` 擦除
URL 与裸 DOI；本文件无 SQL、不建表、不改既有函数签名。
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from core.exporters import build_conflict_radar_markdown
from core.ranker import _scrub_urls

MAX_PAPERS, MIN_PAPERS, EVIDENCE_WORDS = 8, 2, 150
MAX_CLAIMS = 15
STRENGTHS = ("强共识", "初步共识", "条件性一致")
CACHE_SALT = "v2"  # v1.6.1：新增 heterogeneity_note / 两段式核验，旧缓存必须整体失效
OVERFLOW = "越界引用"
VERDICTS = ("完全支持", "部分支持/过度推断", "与原文矛盾", "证据不足")
ATTRIBUTIONS = ("样本差异", "方法差异", "指标定义差异", "时间/背景差异", "其他")
METHOD_HINTS = (
    ("随机对照试验", ("randomi", "rct", "随机对照", "双盲")),
    ("队列/观察研究", ("cohort", "队列", "观察性", "cross-sectional", "横断面")),
    ("仿真/计算建模", ("simulation", "仿真", "computational model", "in silico", "建模")),
    ("综述/元分析", ("meta-analysis", "systematic review", "元分析", "综述")),
    ("基准/评测研究", ("benchmark", "评测", "evaluation suite", "leaderboard")),
)
CONSENSUS_SYSTEM = """你是学术共识与冲突分析师。只能依据 papers 的标题、年份、方法标签与 evidence 判断，禁止引入外部知识。
规则：1) 只能引用 1..N 的 ref 编号，不得编造；2) 每条共识给 claim(≤40字)、supporting_refs(≥1)、strength(仅「强共识」/「初步共识」/「条件性一致」)、summary(≤40字)、heterogeneity_note(≤40字)；
3) 判断强度时必须区分「文献数量」与「证据强度」：综合核对研究设计、人群/实验条件、样本量与测量口径；小样本、高异质性或仅 1~2 篇支撑的研究**不得**标「强共识」，至多「初步共识」或「条件性一致」；heterogeneity_note 要写明具体异质性来源，若设计、人群、样本量、指标口径均一致则填「研究口径基本一致」；
4) 每条冲突给 topic、side_a/side_b(各含 stance 与 refs，两侧都必须有支撑编号)、attribution(仅「样本差异」「方法差异」「指标定义差异」「时间/背景差异」「其他」)、explanation(≤60字)；
5) research_gaps 给 1~3 条；6) 证据不足宁可不写，不得输出链接、DOI 或页码。
严格输出 JSON：{"consensus_points": [...], "conflict_points": [...], "research_gaps": [...]}"""


def _get(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _diag(diagnostics: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    diag = diagnostics if isinstance(diagnostics, dict) else {}
    for name in ("llm_calls", "cache_hits", "truncated", "filtered_refs", "filtered_points",
                 "overflow_refs", "abstract_fallbacks", "verified_refs", "truncated_claims"):
        diag.setdefault(name, 0)
    diag.setdefault("warnings", [])
    return diag


def _clip(text: Any, limit: int = EVIDENCE_WORDS) -> str:
    """按词数硬截断（字母数字串算 1 词，单个汉字算 1 词）。"""
    raw, limit = str(text or "").strip(), max(0, int(limit))
    spans = list(re.finditer(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", raw))
    if not limit:
        return ""
    return raw if len(spans) <= limit else raw[:spans[limit - 1].end()] + "…"


def _clean_refs(refs: Any, total: int, diag: Dict[str, Any]) -> List[int]:
    """只留 1..total 内的整数编号，越界编号丢弃并计数（防模型编造序号）。"""
    raw = list(refs or [])
    nums = [int(item) if str(item).strip().lstrip("+-").isdigit() else 0 for item in raw]
    found = sorted({num for num in nums if 1 <= num <= total})
    diag["filtered_refs"] += len(raw) - len(found)
    return found


def _method_hint(text: Any) -> str:
    low = str(text or "").lower()
    return next((label for label, hints in METHOD_HINTS if any(h in low for h in hints)), "未标注方法")


def _entry(item: Dict[str, Any], num: int) -> Dict[str, Any]:
    return dict(ref=num, paper_key=item["paper_key"], title=item["title"] or item["paper_key"],
                year=item["year"], doi=item["doi"], landing_url=item["landing_url"])


def _norm_papers(papers: Sequence[Any], storage: Any) -> List[Dict[str, Any]]:
    """入参归一：局部编号 1..N + 元数据补全 + 证据压缩（≤150 词，已脱敏）。"""
    from core.storage import make_paper_key

    items, seen = [], set()
    for paper in papers or []:
        key = str(_get(paper, "paper_key") or "").strip() or make_paper_key(paper)
        if not key or key in seen:
            continue
        seen.add(key)
        extracted = _get(paper, "extracted") or {}
        items.append(dict(
            paper_key=key, title=str(_get(paper, "title") or "").strip(), year=_get(paper, "year"),
            doi=str(_get(paper, "doi") or "").strip(),
            landing_url=str(_get(paper, "landing_url") or "").strip(),
            abstract=str(_get(paper, "abstract") or "").strip(),
            core="；".join(f"{k}：{v}" for k, v in extracted.items()
                           if str(v).strip() not in ("", "摘要未提及", "原文未提及"))))
    meta: Dict[str, Dict[str, Any]] = {}
    if storage is not None and items:
        try:
            meta = storage.get_papers([item["paper_key"] for item in items])
        except Exception:  # noqa: BLE001 - 读库失败按入参缺省处理
            meta = {}
    for item in items:
        stored = meta.get(item["paper_key"]) or {}
        for field in ("title", "year", "doi", "landing_url", "abstract"):
            item[field] = item[field] or stored.get(field) or ""
        item["method"] = _method_hint(item["title"] + " " + item["abstract"])
        item["evidence"] = _clip(_scrub_urls(item["core"] or item["abstract"]))
    return items


def _assemble(items: List[Dict[str, Any]], raw: Dict[str, Any], diag: Dict[str, Any],
              mode: str, topic: str) -> Dict[str, Any]:
    """核验 + 回填：模型只给 1..N 编号，标题 / 年份 / DOI 一律由 `papers` 对照表提供。"""
    mapping = {num: _entry(item, num) for num, item in enumerate(items, 1)}
    total = len(mapping)
    consensus: List[Dict[str, Any]] = []
    for point in raw.get("consensus_points") or []:
        claim = str(_get(point, "claim") or "").strip()
        refs = _clean_refs(_get(point, "supporting_refs"), total, diag)
        if not claim or not refs:
            diag["filtered_points"] += 1
            continue
        strength = str(_get(point, "strength") or "").strip()
        if strength not in STRENGTHS:
            strength = "初步共识"
        note = str(_get(point, "heterogeneity_note") or "").strip()
        if strength == "强共识" and len(refs) <= 2:  # 硬门禁：≤2 篇支撑不可能构成强共识
            strength = "初步共识"
            note = (note + "；" if note else "") + "支撑文献不足3篇，已自动降级"
            diag["downgraded_consensus"] = int(diag.get("downgraded_consensus", 0)) + 1
        consensus.append(dict(
            claim=claim, supporting_refs=refs, summary=str(_get(point, "summary") or "").strip(),
            strength=strength, heterogeneity_note=note or "研究口径基本一致"))
    conflicts: List[Dict[str, Any]] = []
    for point in raw.get("conflict_points") or []:
        sides = []
        for key in ("side_a", "side_b"):
            side = _get(point, key) or {}
            sides.append(dict(stance=str(_get(side, "stance") or "").strip(),
                              refs=_clean_refs(_get(side, "refs"), total, diag)))
        if not sides[0]["refs"] or not sides[1]["refs"]:
            diag["filtered_points"] += 1
            continue
        attribution = str(_get(point, "attribution") or "").strip()
        conflicts.append(dict(
            topic=str(_get(point, "topic") or "未命名争议").strip(), side_a=sides[0], side_b=sides[1],
            attribution=attribution if attribution in ATTRIBUTIONS else "其他",
            explanation=str(_get(point, "explanation") or "").strip()))
    gaps = [str(gap).strip() for gap in (raw.get("research_gaps") or []) if str(gap).strip()][:3]
    result = dict(
        mode=mode, topic=topic, paper_count=total, papers=[mapping[num] for num in sorted(mapping)],
        consensus_points=consensus, conflict_points=conflicts,
        research_gaps=gaps or ["证据不足以提炼研究空白：可补充更多文献或解析全文后重试。"],
        diagnostics={key: diag.get(key, 0) for key in
                     ("llm_calls", "cache_hits", "truncated", "filtered_refs",
                      "filtered_points", "warnings")})
    result["markdown"] = build_conflict_radar_markdown(result)
    return result


def _deterministic_radar(items: List[Dict[str, Any]], topic: str, diag: Dict[str, Any]) -> Dict[str, Any]:
    """离线兜底：按年份 / 方法标签分组，只陈述可从入参直接读出的事实。"""
    years = [int(item["year"]) for item in items if str(item.get("year") or "").isdigit()]
    groups: Dict[str, List[int]] = {}
    for num, item in enumerate(items, 1):
        groups.setdefault(item["method"], []).append(num)
    label, refs = max(groups.items(), key=lambda kv: len(kv[1]))
    consensus: List[Dict[str, Any]] = []
    if years:
        consensus.append(dict(claim=f"研究集中在 {min(years)}–{max(years)} 年，问题意识基本一致",
                              supporting_refs=list(range(1, len(items) + 1)), strength="初步共识",
                              summary=f"{len(items)} 篇文献发表年份落在同一区间"))
    if label != "未标注方法":
        consensus.append(dict(claim=f"方法路线以「{label}」为主", supporting_refs=refs,
                              strength="强共识" if len(refs) * 2 > len(items) else "初步共识",
                              summary=f"{len(refs)}/{len(items)} 篇属于该路线"))
    labels = [name for name in groups if name != "未标注方法"]
    conflicts: List[Dict[str, Any]] = []
    if len(labels) >= 2:
        conflicts.append(dict(topic=f"「{labels[0]}」与「{labels[1]}」的结论可比性",
                              side_a=dict(stance=f"{labels[0]}路线下的结论", refs=groups[labels[0]]),
                              side_b=dict(stance=f"{labels[1]}路线下的结论", refs=groups[labels[1]]),
                              attribution="方法差异",
                              explanation="两条路线的方法标签直接冲突，未经同一套评测对齐，结论不可直接合并。"))
    elif len(items) >= 2:
        conflicts.append(dict(topic="不同年份结论的时间漂移",
                              side_a=dict(stance="早期研究结论", refs=[1]),
                              side_b=dict(stance="近期研究结论", refs=list(range(2, len(items) + 1))),
                              attribution="时间/背景差异",
                              explanation="方法标签一致但年份跨度大，背景与数据可得性变化可能带来结论漂移。"))
    gaps = ["缺统一评测口径：入选文献的指标定义不一致，跨研究直接比较仍缺基准。"]
    if not any(item["evidence"] for item in items):
        gaps.append("缺原文级证据：所选文献均无摘要或抽取结论，建议先解析全文再判断冲突。")
    diag["warnings"].append("离线/失败兜底：结论由年份与方法标签分组生成，未调用模型。")
    return _assemble(items, dict(consensus_points=consensus, conflict_points=conflicts,
                                 research_gaps=gaps), diag, "deterministic", topic)


async def analyze_consensus_and_conflicts(papers: Sequence[Any], storage: Any, topic: str = "",
                                          diagnostics: Optional[Dict[str, Any]] = None,
                                          llm: Any = None,
                                          max_papers: int = MAX_PAPERS) -> Dict[str, Any]:
    """少于 2 篇 0-LLM 拦截；否则 1 次 `json_object` 调用，同输入二次直接命中缓存。"""
    from core.storage import make_cache_key
    from core.schemas import ConsensusRadarPayload

    diag = _diag(diagnostics)
    items = _norm_papers(papers, storage)
    topic_text = str(topic or "").strip()
    if len(items) > int(max_papers):
        diag["truncated"] = len(items) - int(max_papers)
        diag["warnings"].append(f"共识雷达单批上限 {max_papers} 篇，已截断 {diag['truncated']} 篇")
        items = items[:int(max_papers)]
    if len(items) < MIN_PAPERS:
        diag["warnings"].append(f"至少需要 {MIN_PAPERS} 篇文献才能分析共识与冲突")
        result = _assemble(items, {}, diag, "skipped", topic_text)
        result["message"] = f"仅 {len(items)} 篇可选：请再勾选至少 {MIN_PAPERS} 篇文献。"
        return result

    model_name = str(getattr(llm, "model", "") or "")
    use_llm = getattr(llm, "mode", "mock") == "llm"
    cache_key = make_cache_key(f"consensus_conflict:{CACHE_SALT}",
                               "|".join(item["paper_key"] for item in items),
                               {"topic": topic_text}, model_name,
                               float(getattr(llm, "temperature", 0.0) or 0.0))
    cached: Dict[str, Any] = {}
    if use_llm and storage is not None:
        try:
            cached = (storage.get_llm_cache_batch([cache_key]).get(cache_key) or {}).get("payload") or {}
        except Exception as exc:  # noqa: BLE001 - 缓存不可用直接走实时链路
            diag["warnings"].append(f"共识雷达缓存读取降级：{type(exc).__name__}")
    if cached.get("consensus_points") is not None:
        diag["cache_hits"] += 1
        return _assemble(items, cached, diag, "cached", topic_text)
    if not use_llm:
        return _deterministic_radar(items, topic_text, diag)

    payload = dict(topic=topic_text or "（未指定，按文献共同主题归纳）",
                   papers=[dict(ref=num, title=item["title"], year=item["year"],
                                method=item["method"], evidence=item["evidence"])
                           for num, item in enumerate(items, 1)])
    try:
        parsed = await llm._structured(CONSENSUS_SYSTEM, json.dumps(payload, ensure_ascii=False),
                                       ConsensusRadarPayload)
    except Exception as exc:  # noqa: BLE001 - 模型失败必须降级而不是中断
        diag["warnings"].append(f"共识雷达调用失败（{type(exc).__name__}），已用确定性兜底")
        return _deterministic_radar(items, topic_text, diag)
    diag["llm_calls"] += 1
    raw = dict(consensus_points=[point.model_dump() for point in parsed.consensus_points],
               conflict_points=[point.model_dump() for point in parsed.conflict_points],
               research_gaps=list(parsed.research_gaps))
    if storage is not None:  # 离线兜底不写缓存，只有真实模型输出落盘
        try:
            storage.set_llm_cache_batch([dict(
                cache_key=cache_key, paper_key="|".join(item["paper_key"] for item in items),
                task_type="consensus_conflict", model_name=model_name, payload=raw)])
        except Exception as exc:  # noqa: BLE001
            diag["warnings"].append(f"共识雷达缓存写入降级：{type(exc).__name__}")
    return _assemble(items, raw, diag, "llm", topic_text)


# --------------------------------------------------------------------------- #
# 功能 B 的对外入口（实现见 `core/factcheck.py`，此处懒加载避免循环导入）
# --------------------------------------------------------------------------- #
async def check_draft_citations(draft_text: str, ref_papers: Sequence[Any], storage: Any,
                                max_claims: int = MAX_CLAIMS,
                                diagnostics: Optional[Dict[str, Any]] = None,
                                llm: Any = None) -> Dict[str, Any]:
    """草稿引文体检：正则解析 + 精准证据 + 1 次批量核验 + 坐标回查，详见 `core/factcheck.py`。"""
    from core.factcheck import check_draft_citations as run

    return await run(draft_text, ref_papers, storage, max_claims=max_claims,
                     diagnostics=diagnostics, llm=llm)


def build_factcheck_markdown(result: Dict[str, Any]) -> str:
    """引文体检 Markdown 报告（转调 `exporters.build_factcheck_markdown`）。"""
    from core.exporters import build_factcheck_markdown as build

    return build(result)
