"""本地轻量证据路由器（M3）：全文切片与表格的确定性召回，严格 0 LLM。

打分 = FTS5 关键词命中 + 本地哈希向量余弦 + 章节先验；三者都可离线复现。
红线：① 不调模型、不联网；② 输出词数由 `max_words` 硬截断（从源头锁死下游 Token 成本）；
③ 只产出坐标 `p4#2` / `T1`，绝不拼装或猜测页码。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

# 查询意图 → 章节先验：命中关键词就把该章节的候选整体抬一档
SECTION_HINTS: Dict[str, tuple] = {
    "methods": ("方法", "样本", "被试", "纳排", "纳入", "排除", "模型", "实验", "protocol",
                "method", "sample", "cohort", "participant", "instrument", "procedure"),
    "results": ("结果", "指标", "效应", "显著", "精度", "准确", "auc", "p值", "p 值", "提升",
                "result", "metric", "accuracy", "precision", "effect", "performance", "auc"),
    "discussion": ("讨论", "局限", "不足", "机制", "解释", "discussion", "limitation",
                   "mechanism", "implication"),
    "conclusion": ("结论", "总结", "贡献", "conclusion", "summary", "contribution"),
    "abstract": ("摘要", "概述", "abstract", "overview"),
}
_LATIN = re.compile(r"[a-z0-9]{2,}")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")
PRIOR_BOOST = 0.25


def _terms(text: Any) -> List[str]:
    """英文词 + 中文单字/双字；与检索层口径一致，不引入任何模型分词。"""
    low = str(text or "").lower()
    out = _LATIN.findall(low)
    for run in _CJK_RUN.findall(low):
        out.extend(run)
        out.extend(run[i:i + 2] for i in range(len(run) - 1))
    return out


def _word_count(text: Any) -> int:
    raw = str(text or "")
    return len(re.findall(r"[A-Za-z0-9]+", raw)) + len(_CJK_CHAR.findall(raw))


def _truncate_words(text: Any, limit: int) -> str:
    """按词数硬截断（保留完整词边界），用于「单段就超预算」的极端情况。"""
    words = re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]|[^\s]", str(text or ""))
    if limit <= 0:
        return ""
    if len(words) <= limit:
        return str(text or "").strip()
    return "".join(words[:limit]).strip() + "…"


def _locale_vectors(texts: Sequence[str]) -> List[List[float]]:
    """本地哈希向量（纯 CPU）；ranker 不可用时返回空表，调用方回退 Jaccard。"""
    try:
        from core.ranker import Embedder

        matrix = Embedder(force_local=True)._embed_local(list(texts))
        return [list(map(float, row)) for row in matrix]
    except Exception:  # noqa: BLE001 - 依赖缺失不应阻断路由
        return []


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """维度不一致直接返回 0（交由词面特征决定排序），绝不抛 ValueError。"""
    if not a or not b or len(a) != len(b):
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    left, right = set(a), set(b)
    if not left or not right:
        return 0.0
    return len(left & right) / float(len(left | right))


def _section_prior(queries: Sequence[str]) -> Dict[str, float]:
    text = " ".join(str(q or "") for q in queries).lower()
    prior: Dict[str, float] = {}
    for section, hints in SECTION_HINTS.items():
        if any(hint in text for hint in hints):
            prior[section] = PRIOR_BOOST
    return prior


def _table_matches(table: Dict[str, Any], query_terms: set) -> float:
    """表格相关性：caption + 首行表头的词元重合度（标题里的 "Table 1" 已剔除）。"""
    head = " ".join(str(table.get("markdown") or "").splitlines()[:1])
    caption = re.sub(r"(?i)^table\s*\d+[a-z]?[.:]?\s*", "", str(table.get("caption") or ""))
    text = f"{caption} {head}".strip()
    return _jaccard(_terms(text), list(query_terms))


def retrieve_evidence_bundle(paper_key: str, queries: Sequence[str], storage: Any,
                             top_k_chunks: int = 4, top_k_tables: int = 2,
                             max_words: int = 700) -> Dict[str, Any]:
    """单篇文献的证据包：按混合得分装填，总词数严格 ≤ max_words。

    返回结构：{paper_key, chunks:[{coord_ref,section,page_num,text,score}],
               tables:[{table_ref,page_num,caption,markdown,csv_text,score}],
               total_words, mode}
    """
    key = str(paper_key or "").strip()
    query_list = [str(q or "") for q in (queries or []) if str(q or "").strip()]
    budget = max(20, int(max_words or 700))
    bundle: Dict[str, Any] = {"paper_key": key, "chunks": [], "tables": [],
                              "total_words": 0, "mode": "empty"}
    if not key or storage is None:
        return bundle
    try:
        chunks = storage.get_paper_chunks(key)
        tables = storage.get_paper_tables(key)
    except Exception as exc:  # noqa: BLE001 - 库异常降级为空证据
        bundle["mode"] = f"storage_error:{type(exc).__name__}"
        return bundle
    if not chunks:
        return bundle

    fts_hits: Dict[str, float] = {}
    for query in query_list:
        try:
            rows = storage.search_paper_chunks_fts(key, query, limit=max(8, len(chunks)))
        except Exception:  # noqa: BLE001 - 单条查询失败不影响其它查询
            rows = []
        for rank, row in enumerate(rows):
            coord = str(row.get("coord_ref") or "")
            if coord:
                fts_hits[coord] = fts_hits.get(coord, 0.0) + 1.0 / (1.0 + rank)
    top_fts = max(fts_hits.values()) if fts_hits else 0.0

    query_text = " ".join(query_list) or " ".join(str(c.get("text") or "")[:80] for c in chunks[:1])
    vectors = _locale_vectors([query_text] + [str(c.get("text") or "") for c in chunks])
    query_vec = vectors[0] if vectors else []
    prior = _section_prior(query_list)
    query_term_set = set(_terms(query_text))
    use_hybrid = bool(vectors)

    scored: List[Dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        text = str(chunk.get("text") or "")
        if not text:
            continue
        if use_hybrid:
            sim = _cosine(query_vec, vectors[index + 1])
        else:
            sim = _jaccard(_terms(text), list(query_term_set))
        fts_norm = fts_hits.get(str(chunk.get("coord_ref") or ""), 0.0) / top_fts if top_fts else 0.0
        score = 0.45 * fts_norm + 0.35 * sim + prior.get(str(chunk.get("section") or ""), 0.0)
        scored.append({**chunk, "score": round(float(score), 4)})
    scored.sort(key=lambda c: (-c["score"], int(c.get("page_num") or 0),
                               int(c.get("para_idx") or 0)))

    chunk_budget = int(budget * 0.7)  # 给表格预留 30%，避免只有正文抢满预算
    total = 0
    for chunk in scored:
        words = _word_count(chunk.get("text"))
        if len(bundle["chunks"]) >= max(1, int(top_k_chunks)):
            break
        if total + words > chunk_budget:
            if bundle["chunks"]:
                continue
            words = chunk_budget  # 首段就超预算：截断后再收，保证总词数不破线
            chunk = {**chunk, "text": _truncate_words(chunk.get("text"), words)}
        bundle["chunks"].append({"chunk_id": chunk.get("chunk_id"), "coord_ref": chunk.get("coord_ref"),
                                 "section": chunk.get("section"), "page_num": chunk.get("page_num"),
                                 "text": chunk.get("text"), "score": chunk["score"]})
        total += words

    table_scored = [{**t, "score": round(_table_matches(t, query_term_set), 4)} for t in tables]
    table_scored.sort(key=lambda t: (-t["score"], int(t.get("page_num") or 0)))
    for table in table_scored[:max(1, int(top_k_tables))]:
        words = _word_count(table.get("markdown"))
        if total + words > budget:
            continue  # 硬预算：装不下就跳过，绝不越界
        bundle["tables"].append({"table_id": table.get("table_id"), "table_ref": table.get("table_ref"),
                                 "page_num": table.get("page_num"), "caption": table.get("caption"),
                                 "markdown": table.get("markdown"), "csv_text": table.get("csv_text"),
                                 "score": table["score"]})
        total += words

    bundle["total_words"] = total
    bundle["mode"] = "hybrid" if use_hybrid else "lexical"
    return bundle
