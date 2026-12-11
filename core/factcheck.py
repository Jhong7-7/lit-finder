"""草稿引文体检（M4 功能 B）：判断 `[1]` `[2]` 是否张冠李戴。

四步全部在本地先跑完，只有 Step 3 才允许 1 次模型调用：

1. **纯正则解析（0 LLM）**：按中英文句号 / 换行切句，提取 `[1]`、`[1, 2]`、`[1-3]`、`[1–3]`
   并展开为整数序号；编号超出 `1..N` 时**由代码直接判「越界引用」，0 Token**。
2. **精准证据截取（0 LLM）**：有全文走 `core/local_rag.retrieve_evidence_bundle`
   （`top_k_chunks=2` / `top_k_tables=1` / `max_words=250`），否则降级摘要坐标 `abstract#1`。
3. **单次批量核验**：所有合法 (claim_id, ref_num) 合并为 **1 次** `json_object` 请求，
   走 `llm_cache`（`task_type="draft_factcheck"`），二次体检 **0 Token**。
4. **坐标核验与回填**：模型给的 `evidence_ref` 逐条 `get_evidence_by_ref` 回查 SQLite，
   编造的坐标清空并标 `verified=False`，通过的坐标回填真实原文原句、页码与 DOI / 链接。

红线：仅复用标准库 + storage + local_rag + ranker 的 LLM 封装；送模型的草稿与证据全部经
`_scrub_urls` 擦除 URL 与裸 DOI；离线或失败走关键词重合度兜底且不写真实 `llm_cache`。
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from core.analyzer import CACHE_SALT, MAX_CLAIMS, OVERFLOW, VERDICTS, _clip, _diag, _entry, _norm_papers
from core.local_rag import retrieve_evidence_bundle
from core.exporters import build_factcheck_markdown
from core.ranker import _scrub_urls

FACTCHECK_SYSTEM = """你是严格的引文核查员，逐条判断草稿论断是否被所引文献证据支持，禁止引入外部知识。
规则：1) 每条输入 (claim_id, ref_num) 必须输出一个对象，claim_id 与 ref_num 原样回填；2) verdict 仅「完全支持」/「部分支持/过度推断」/「与原文矛盾」/「证据不足」；
3) evidence_ref 只能从该条 evidence / tables 的 ref 标签原样复制（如 p4#2 / T1 / abstract#1），找不到填空串，绝不编造坐标；
4) supported_part 填原文**明确支持**的具体事实片段（≤60字），unsupported_part 填草稿中**超出原文/过度推断/与原文矛盾**的片段（≤60字）；「完全支持」时 unsupported_part 必须为空串；
5) 非「完全支持」必须给 suggestion；6) 不得输出链接或 DOI。
严格输出 JSON：{"items": [{"claim_id": "...", "ref_num": 1, "verdict": "...", "reason": "...", "evidence_ref": "...", "supported_part": "...", "unsupported_part": "...", "suggestion": "..."}]}"""

_CITE_RE = re.compile(r"\[\s*(\d+(?:\s*[-–—~]\s*\d+)?(?:\s*[,，、]\s*\d+(?:\s*[-–—~]\s*\d+)?)*)\s*\]")
_RANGE_RE = re.compile(r"^(\d+)\s*[-–—~]\s*(\d+)$")


def _split_sentences(text: Any) -> List[str]:
    return [part.strip() for line in str(text or "").splitlines()
            for part in re.split(r"(?<=[。！？!?；;])\s*", line) if part.strip()]


def _expand_refs(token: str, diag: Dict[str, Any]) -> List[int]:
    """`1` / `1,2` / `1-3` / `1–3` 统一展开为整数序号集合。"""
    numbers: List[int] = []
    for piece in re.split(r"[,，、]", str(token or "")):
        matched = _RANGE_RE.match(piece.strip())
        if matched:
            low, high = sorted((int(matched.group(1)), int(matched.group(2))))
            if high - low > 50:  # 异常大区间夹逼，避免 [1-99999] 撑爆
                high = low + 50
                diag["warnings"].append("引文区间过大，已按前 50 项截断")
            numbers.extend(range(low, high + 1))
        elif piece.strip().isdigit():
            numbers.append(int(piece.strip()))
    return sorted(dict.fromkeys(numbers))


def _evidence_for(paper: Dict[str, Any], sentence: str, storage: Any, diag: Dict[str, Any]) -> Dict[str, Any]:
    """有全文走 local_rag 精准段落/表格，否则降级摘要（坐标 abstract#1）。"""
    if storage is not None:
        try:
            if storage.has_fulltext(paper["paper_key"]):
                bundle = retrieve_evidence_bundle(paper["paper_key"], [sentence], storage,
                                                  top_k_chunks=2, top_k_tables=1, max_words=250)
                if bundle.get("chunks") or bundle.get("tables"):
                    return dict(source_type="fulltext",
                                chunks=[dict(ref=str(c.get("coord_ref") or ""),
                                             text=_scrub_urls(c.get("text"))) for c in bundle["chunks"]],
                                tables=[dict(ref=str(t.get("table_ref") or ""),
                                             caption=_scrub_urls(t.get("caption")),
                                             markdown=_scrub_urls(t.get("markdown")))
                                        for t in bundle["tables"]])
        except Exception as exc:  # noqa: BLE001 - 路由失败落摘要兜底
            diag["warnings"].append(f"证据路由降级：{type(exc).__name__}")
    diag["abstract_fallbacks"] += 1
    abstract = _scrub_urls(paper.get("abstract") or "")
    return dict(source_type="abstract_fallback", tables=[],
                chunks=[dict(ref="abstract#1", text=_clip(abstract, 250))] if abstract else [])


def _deterministic_verdict(sentence: str, evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
    """离线兜底：只按关键词重合度判断，宁可判「证据不足」也绝不断言矛盾。"""
    words = {word.lower() for word in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]{2}", sentence)}
    text = " ".join(str(item.get("text") or "") for item in evidence).lower()
    ratio = sum(1 for word in words if word in text) / float(len(words) or 1)
    if not evidence or not words:
        verdict, reason = "证据不足", "无可用证据（既无全文也无摘要）"
    elif ratio >= 0.6:
        verdict, reason = "完全支持", f"论断关键词与原文重合度 {ratio:.0%}"
    elif ratio >= 0.3:
        verdict, reason = "部分支持/过度推断", f"论断关键词与原文重合度仅 {ratio:.0%}"
    else:
        verdict, reason = "证据不足", f"原文几乎未覆盖论断关键词（重合度 {ratio:.0%}），无法判定支持"
    supported = sentence if verdict == "完全支持" else ""
    return dict(verdict=verdict, reason=reason,
                evidence_ref=str(evidence[0].get("ref") or "") if evidence else "",
                supported_part=supported,
                unsupported_part="" if verdict == "完全支持" else sentence,
                suggestion="" if verdict == "完全支持" else "补充或替换为直接支持该论断的原文表述")


def _pair_payload(pair: Dict[str, Any]) -> Dict[str, Any]:
    claim = pair["claim"]
    return dict(claim_id=claim["claim_id"], ref_num=pair["ref_num"], sentence=claim["sentence"],
                evidence=pair["evidence"]["chunks"], tables=pair["evidence"]["tables"])


async def check_draft_citations(draft_text: str, ref_papers: Sequence[Any], storage: Any,
                                max_claims: int = MAX_CLAIMS,
                                diagnostics: Optional[Dict[str, Any]] = None,
                                llm: Any = None) -> Dict[str, Any]:
    """正则解析 → 越界 0-LLM 判错 → 精准证据 → 1 次批量核验 → 坐标回查回填。"""
    from core.storage import make_cache_key
    from core.schemas import FactCheckPayload

    diag = _diag(diagnostics)
    papers = _norm_papers(ref_papers, storage)
    total, ref_map = len(papers), [_entry(paper, num) for num, paper in enumerate(papers, 1)]

    claims: List[Dict[str, Any]] = []  # Step 1 · 纯正则，0 LLM
    for sentence in _split_sentences(draft_text):
        refs: List[int] = []
        for found in _CITE_RE.finditer(sentence):
            refs.extend(_expand_refs(found.group(1), diag))
        refs = sorted(dict.fromkeys(refs))
        if not refs:
            continue
        overflow = [num for num in refs if not 1 <= num <= total]
        diag["overflow_refs"] += len(overflow)
        claims.append(dict(claim_id=f"c{len(claims) + 1}", sentence=_scrub_urls(sentence),
                           ref_indices=refs, overflow_refs=overflow,
                           legal_refs=[num for num in refs if 1 <= num <= total]))
    pending = [claim for claim in claims if claim["legal_refs"]]
    if len(pending) > int(max_claims):
        diag["truncated_claims"] = len(pending) - int(max_claims)
        diag["warnings"].append(f"单次体检上限 {max_claims} 条论断，已截断 {diag['truncated_claims']} 条")
        pending = pending[:int(max_claims)]
    # 只有越界编号的句子不需要模型，也绝不算「被截断」
    allowed = {claim["claim_id"] for claim in pending} | {
        claim["claim_id"] for claim in claims if not claim["legal_refs"]}

    pairs = [dict(claim=claim, ref_num=num,  # Step 2 · 精准证据，0 LLM
                  evidence=_evidence_for(papers[num - 1], claim["sentence"], storage, diag))
             for claim in pending for num in claim["legal_refs"]]
    model_name = str(getattr(llm, "model", "") or "")
    use_llm = getattr(llm, "mode", "mock") == "llm"
    context = dict(claims=[[pair["claim"]["claim_id"], _clip(pair["claim"]["sentence"], 40),
                            pair["ref_num"], pair["evidence"]["source_type"],
                            [[c["ref"], _clip(c["text"], 12)] for c in pair["evidence"]["chunks"]],
                            [[t["ref"], _clip(t["markdown"], 12)] for t in pair["evidence"]["tables"]]]
                           for pair in pairs])
    cache_key = make_cache_key(f"draft_factcheck:{CACHE_SALT}", "|".join(
        f"{pair['claim']['claim_id']}@{pair['ref_num']}" for pair in pairs) or "-", context,
        model_name, float(getattr(llm, "temperature", 0.0) or 0.0))
    judgments: Dict[tuple, Dict[str, Any]] = {}

    if use_llm and pairs and storage is not None:  # 命中缓存则 0 Token
        try:
            cached = (storage.get_llm_cache_batch([cache_key]).get(cache_key) or {}).get("payload")
        except Exception as exc:  # noqa: BLE001
            cached = None
            diag["warnings"].append(f"引文体检缓存读取降级：{type(exc).__name__}")
        if isinstance(cached, dict) and cached.get("items"):
            diag["cache_hits"] += 1
            judgments = {(str(item.get("claim_id")), int(item.get("ref_num") or 0)): item
                         for item in cached["items"]}
    if pairs and not judgments:  # Step 3 · 全部合法引用合并为 1 次请求
        fallback = {(pair["claim"]["claim_id"], pair["ref_num"]):
                    _deterministic_verdict(pair["claim"]["sentence"], pair["evidence"]["chunks"])
                    for pair in pairs}
        if not use_llm:
            judgments = fallback
        else:
            payload = dict(claims=[_pair_payload(pair) for pair in pairs])
            try:
                parsed = await llm._structured(FACTCHECK_SYSTEM, json.dumps(payload, ensure_ascii=False),
                                               FactCheckPayload)
            except Exception as exc:  # noqa: BLE001 - 失败降级，不中断
                diag["warnings"].append(f"引文体检调用失败（{type(exc).__name__}），已用关键词兜底")
                judgments = fallback
            else:
                diag["llm_calls"] += 1
                judgments = {(item.claim_id, int(item.ref_num)): item.model_dump() for item in parsed.items}
                if storage is not None:  # 只有真实模型输出才落缓存
                    try:
                        storage.set_llm_cache_batch([dict(
                            cache_key=cache_key, paper_key=cache_key[:16],
                            task_type="draft_factcheck", model_name=model_name,
                            payload=dict(items=list(judgments.values())))])
                    except Exception as exc:  # noqa: BLE001
                        diag["warnings"].append(f"引文体检缓存写入降级：{type(exc).__name__}")

    grouped: Dict[str, List[Dict[str, Any]]] = {}  # Step 4 · 坐标核验与原文回填
    for pair in pairs:
        claim, num = pair["claim"], pair["ref_num"]
        raw = judgments.get((claim["claim_id"], num)) or {}
        ref = str(raw.get("evidence_ref") or "").strip()
        hit = None
        if ref and storage is not None:
            try:
                hit = storage.get_evidence_by_ref(papers[num - 1]["paper_key"], ref)
            except Exception:  # noqa: BLE001 - 核验失败按编造处理
                hit = None
        if ref and hit is None:
            diag["filtered_refs"] += 1
            ref = ""
        if hit:
            diag["verified_refs"] += 1
        verdict = str(raw.get("verdict") or "").strip()
        reason = str(raw.get("reason") or "").strip() or ("" if raw else "模型未返回该条判定，按证据不足处理")
        verdict = verdict if verdict in VERDICTS else "证据不足"
        supported = str(raw.get("supported_part") or "").strip()
        unsupported = str(raw.get("unsupported_part") or "").strip()
        if verdict == "完全支持":  # 代码硬归一：完全支持不允许留「超范围片段」
            unsupported = ""
        grouped.setdefault(claim["claim_id"], []).append(dict(
            **_entry(papers[num - 1], num), claim_id=claim["claim_id"], sentence=claim["sentence"],
            ref_num=num, verdict=verdict,
            reason=reason, evidence_ref=ref, verified=bool(hit),
            quote_text=str((hit or {}).get("text") or ""), section=str((hit or {}).get("section") or ""),
            page_num=int((hit or {}).get("page_num") or 0), source_type=pair["evidence"]["source_type"],
            supported_part=supported, unsupported_part=unsupported,
            suggestion=str(raw.get("suggestion") or "").strip()))

    graded: List[Dict[str, Any]] = []
    for claim in claims:
        skipped = claim["claim_id"] not in allowed
        own = [] if skipped else list(grouped.get(claim["claim_id"]) or [])
        own += [dict(claim_id=claim["claim_id"], sentence=claim["sentence"], ref_num=num,
                     verdict=OVERFLOW, reason=f"参考文献只有 {total} 篇，编号 [{num}] 不存在",
                     evidence_ref="", verified=False, quote_text="", page_num=0, section="",
                     source_type="none", title="", year=None, doi="", landing_url="",
                     supported_part="", unsupported_part=claim["sentence"],
                     suggestion=f"把 [{num}] 改成 1..{total} 内的真实编号，或补齐参考文献")
                for num in claim["overflow_refs"]]
        graded.append(dict(claim_id=claim["claim_id"], sentence=claim["sentence"], items=own,
                           ref_indices=claim["ref_indices"], legal_refs=claim["legal_refs"],
                           overflow_refs=claim["overflow_refs"], skipped=skipped))

    stats: Dict[str, Any] = dict(claims=len(graded), citations=sum(len(g["items"]) for g in graded))
    stats.update({verdict: sum(1 for group in graded for item in group["items"]
                               if item["verdict"] == verdict) for verdict in VERDICTS + (OVERFLOW,)})
    result = dict(mode="cached" if diag["cache_hits"] else ("llm" if diag["llm_calls"] else "deterministic"),
                  ref_map=ref_map, claims=graded, stats=stats,
                  diagnostics={key: diag.get(key, 0) for key in
                               ("llm_calls", "cache_hits", "truncated_claims", "overflow_refs",
                                "abstract_fallbacks", "verified_refs", "filtered_refs", "warnings")})
    result["markdown"] = build_factcheck_markdown(result)
    return result
