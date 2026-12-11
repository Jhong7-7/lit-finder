"""零 LLM 引文滚雪球与共被引挖掘（M2）。

红线：① 严格 0 LLM —— 不导入 ranker / 模型客户端，全链路纯算法 + OpenAlex；
② 零重型依赖 —— 仅标准库（Counter）+ httpx + core.storage，无图数据库、无 networkx；
③ 单向分层 —— 图谱计算只在这里，app.py / api_server.py 只调用；
④ URL 隔离 —— DOI / landing_url / oa_pdf_url 全取自 OpenAlex 真实元数据；
⑤ 测试隔离 —— storage 由调用方注入，默认只 peek_storage() 不建库，HTTP 可注入替身。
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from collections import Counter
from datetime import date
from typing import Any, Dict, List, Optional, Sequence

import httpx

from .storage import LitStorage, make_paper_key, normalize_doi, normalize_title, peek_storage
from core.schemas import (ROLE_CO_CITED, ROLE_FOUNDATION, ROLE_FRONTIER, ROLE_TRACKING,
                     GraphPaper, SnowballResult)

OA_BASE = "https://api.openalex.org"
MAX_SEEDS = 10        # 种子上限：控流，避免 filter 过长
BACK_CANDIDATES = 40  # 后向候选池上限（再按共引/被引截断）
BATCH_SIZE = 50       # 单次 filter 的 ID 数量上限
_OA_ID_RE = re.compile(r"^W\d+$", re.I)

def _get(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _short_id(raw: Any) -> str:
    """'https://openalex.org/W123' -> 'W123'。"""
    text = str(raw or "").strip().rstrip("/")
    return text.split("/")[-1] if text else ""


def _restore_abstract(index: Any) -> str:
    """倒排索引还原摘要；脏数据一律返回空串，绝不抛错。"""
    if not isinstance(index, dict):
        return ""
    pairs = sorted((int(pos), str(word)) for word, positions in index.items()
                   for pos in (positions or []) if str(pos).lstrip("-").isdigit())
    return " ".join(word for _, word in pairs)


def _seed_items(seeds: Any) -> List[Dict[str, str]]:
    """归一任意形态的种子（纯 DOI / 标题 / OpenAlex ID / dict / 对象）+ 去重 + 截断 10 篇。"""
    if seeds is None:
        return []
    raw = [seeds] if isinstance(seeds, (str, dict)) or hasattr(seeds, "doi") else list(seeds)
    items, seen = [], set()
    for seed in raw[:MAX_SEEDS]:
        if isinstance(seed, str):
            text = seed.strip()
            doi = normalize_doi(text)
            item = ({"oa_id": text, "doi": "", "title": ""} if _OA_ID_RE.match(text)
                    else {"oa_id": "", "doi": doi, "title": ""} if doi.startswith("10.")
                    else {"oa_id": "", "doi": "", "title": text})
        else:
            doi = normalize_doi(_get(seed, "doi"))
            oa_id = _short_id(_get(seed, "oa_id") or _get(seed, "openalex_id"))
            title = str(_get(seed, "title") or "").strip()
            item = ({"oa_id": doi, "doi": "", "title": ""} if not oa_id and _OA_ID_RE.match(doi)
                    else {"oa_id": oa_id, "doi": doi, "title": title})
        signature = item["oa_id"] or item["doi"] or normalize_title(item["title"])
        if signature and signature not in seen:
            seen.add(signature)
            items.append(item)
    return items


def _work_to_paper(work: Dict[str, Any], direction: str, role: str, overlap: int,
                   seed_total: int, connected: Sequence[str]) -> GraphPaper:
    """OpenAlex work -> GraphPaper：链接只用接口给的字段，绝不拼装臆造。"""
    doi = normalize_doi(work.get("doi"))
    source = (work.get("primary_location") or {}).get("source") or {}
    open_access, best = work.get("open_access") or {}, work.get("best_oa_location") or {}
    pdf = ""
    if open_access.get("is_oa"):
        pdf = str(best.get("pdf_url") or "")
        if not pdf and str(open_access.get("oa_url") or "").lower().endswith(".pdf"):
            pdf = str(open_access.get("oa_url") or "")
    authors = [str((e.get("author") or {}).get("display_name") or "")
               for e in (work.get("authorships") or [])[:10]]
    paper = GraphPaper(
        oa_id=_short_id(work.get("id")), doi=doi or None,
        title=str(work.get("title") or work.get("display_name") or ""),
        year=work.get("publication_year"), journal=source.get("display_name") or None,
        authors=[a for a in authors if a],
        abstract=_restore_abstract(work.get("abstract_inverted_index")),
        cited_by_count=int(work.get("cited_by_count") or 0),
        landing_url=f"https://doi.org/{doi}" if doi else str(work.get("id") or ""),
        oa_pdf_url=pdf or None, direction=direction, graph_role=role,
        overlap_count=int(overlap), seed_total=int(seed_total),
        connected_seeds=[c for c in connected if c][:3])
    paper.paper_key = make_paper_key(paper)
    return paper


class _OAClient:
    """OpenAlex /works 客户端：礼貌池 + 429/5xx 退避重试一次（与 retrievers 同策略）。"""
    def __init__(self, email: str = "", timeout: float = 20.0) -> None:
        self.email = (email or os.getenv("OPENALEX_EMAIL", "") or "anonymous@example.com").strip()
        self.timeout, self._http = timeout, None
    async def works(self, params: Dict[str, Any]) -> Dict[str, Any]:
        query = dict(params)
        query.setdefault("mailto", self.email)
        if self._http is None:
            self._http = httpx.AsyncClient(
                timeout=self.timeout,
                headers={"User-Agent": f"lit-finder/1.0 (mailto:{self.email})"})
        for attempt in range(2):
            response = await self._http.get(f"{OA_BASE}/works", params=query)
            if response.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                await asyncio.sleep(1.0)
                continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError("OpenAlex 重试次数已达上限")
    async def aclose(self) -> None:
        if self._http is not None:
            try:
                await self._http.aclose()
            except Exception:  # noqa: BLE001 - 关闭失败不影响结果
                pass
            self._http = None


async def _resolve_seeds(items: List[Dict[str, str]], fetch: Any, store: Optional[LitStorage],
                         stats: Dict[str, int], warnings: List[str]) -> List[Dict[str, Any]]:
    """Step A：种子 -> {oa_id, doi, title, refs}；命中 oa_graph_cache 的直接复用。"""
    cached: Dict[str, Dict[str, Any]] = {}
    keys = [it["oa_id"] or it["doi"] for it in items if it["oa_id"] or it["doi"]]
    if store is not None and keys:
        try:
            cached = store.get_oa_graph_rows(keys)
        except Exception as exc:  # noqa: BLE001 - 缓存坏了就当作没命中
            stats["cache_errors"] += 1
            warnings.append(f"图谱边缓存读取降级：{type(exc).__name__}")
    rows: Dict[int, Dict[str, Any]] = {}
    pending: Dict[str, List[str]] = {"doi": [], "openalex": [], "title": []}
    for index, item in enumerate(items):
        key = item["oa_id"] or item["doi"]
        hit = cached.get(key) if key else None
        if hit and hit.get("refs"):
            stats["cache_hits"] += 1
            rows[index] = {"oa_id": hit.get("oa_id") or item["oa_id"],
                           "doi": hit.get("doi") or item["doi"], "title": item["title"],
                           "refs": list(hit["refs"]), "cached": True}
        elif item["doi"]:
            pending["doi"].append(item["doi"])
        elif item["oa_id"]:
            pending["openalex"].append(item["oa_id"])
        elif item["title"]:
            pending["title"].append(item["title"])
    work_by_doi: Dict[str, Dict[str, Any]] = {}
    work_by_id: Dict[str, Dict[str, Any]] = {}
    batches = [{"filter": f"{name}:" + "|".join(values), "per-page": max(25, len(values))}
               for name, values in pending.items() if values and name != "title"]
    for params in batches:
        try:
            data = await fetch(params)
        except Exception as exc:  # noqa: BLE001 - 单批失败不阻断其余种子
            warnings.append(f"种子解析降级：{type(exc).__name__}：{exc}"[:200])
            continue
        for work in data.get("results") or []:
            work_id, doi = _short_id(work.get("id")), normalize_doi(work.get("doi"))
            work_by_id.update({work_id: work} if work_id else {})
            work_by_doi.update({doi: work} if doi else {})
    by_title: Dict[str, Dict[str, Any]] = {}
    for title in pending["title"][:5]:  # 无 DOI 种子按标题单查兜底，最多 5 次
        try:
            data = await fetch({"filter": f"title.search:{title}", "per-page": 1})
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"无 DOI 种子按标题解析失败：{type(exc).__name__}")
            continue
        for work in data.get("results") or []:
            if _short_id(work.get("id")):
                by_title[title] = work
                break
    for index, item in enumerate(items):
        if index in rows:
            continue
        work = (work_by_doi.get(item["doi"]) or work_by_id.get(item["oa_id"])
                or by_title.get(item["title"]))
        if not work:
            warnings.append("种子未能在 OpenAlex 解析："
                            f"{(item['doi'] or item['oa_id'] or item['title'])[:48]}")
            continue
        rows[index] = {"oa_id": _short_id(work.get("id")),
                       "doi": normalize_doi(work.get("doi")) or item["doi"],
                       "title": item["title"] or str(work.get("title") or ""),
                       "refs": [_short_id(r) for r in (work.get("referenced_works") or []) if r],
                       "cached": False}
    new_edges = [{"oa_id": row["oa_id"], "doi": row["doi"], "refs": row["refs"]}
                 for row in rows.values() if not row.get("cached") and row.get("oa_id")]
    if store is not None and new_edges:
        try:
            stats["cache_writes"] = store.set_oa_refs_batch(new_edges)
        except Exception as exc:  # noqa: BLE001 - 写缓存失败只降级，下次再拉
            stats["cache_errors"] += 1
            warnings.append(f"图谱边缓存写入降级：{type(exc).__name__}")
    return [rows[i] for i in sorted(rows)]


async def _mine_backward(seed_rows: List[Dict[str, Any]], seed_ids: set, seed_dois: set,
                         fetch: Any, stats: Dict[str, int], warnings: List[str],
                         max_backward: int, seed_pairs: List[tuple]) -> List[GraphPaper]:
    """Step B：共被引计数 -> 取候选元数据 -> (共引数降序, 被引降序) 截断。"""
    counts: Counter = Counter(ref for row in seed_rows for ref in row["refs"]
                              if ref and ref not in seed_ids)
    if not counts:
        warnings.append("后向挖掘：种子均无 referenced_works，无法做共被引分析。")
        return []
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    chosen = ([rid for rid, n in ordered if n >= 2] + [rid for rid, n in ordered if n < 2])
    chosen, stats["backward_scanned"] = chosen[:BACK_CANDIDATES], len(chosen[:BACK_CANDIDATES])
    works: Dict[str, Dict[str, Any]] = {}
    for start in range(0, len(chosen), BATCH_SIZE):
        batch = chosen[start:start + BATCH_SIZE]
        try:
            data = await fetch({"filter": "openalex:" + "|".join(batch), "per-page": len(batch)})
        except Exception as exc:  # noqa: BLE001 - 整批失败只丢这批
            warnings.append(f"后向参考元数据降级：{type(exc).__name__}（跳过 {len(batch)} 条）")
            continue
        for work in data.get("results") or []:
            if _short_id(work.get("id")):
                works[_short_id(work.get("id"))] = work
    papers: List[GraphPaper] = []
    for rid in chosen:
        work = works.get(rid)
        doi = normalize_doi((work or {}).get("doi"))
        if not work or (doi and doi in seed_dois):  # 双保险：种子本身绝不回流
            continue
        overlap = counts[rid]
        papers.append(_work_to_paper(
            work, "backward", ROLE_CO_CITED if overlap >= 2 else ROLE_FOUNDATION, overlap,
            len(seed_pairs), [label for label, row in seed_pairs if rid in row["refs"]]))
    papers.sort(key=lambda paper: (-paper.overlap_count, -paper.cited_by_count))
    return papers[:max_backward]


async def _mine_forward(seed_ids: set, seed_dois: set, fetch: Any, stats: Dict[str, int],
                        warnings: List[str], max_forward: int, recent_years: int,
                        seed_pairs: List[tuple]) -> List[GraphPaper]:
    """Step C：cites: 批量查近 N 年施引文献，本地算与种子集合的交集。"""
    if not seed_ids:
        warnings.append("前向追踪：无已解析的 OpenAlex 种子 ID，已跳过施引追踪。")
        return []
    cites = "cites:" + "|".join(sorted(seed_ids))
    cutoff = f"{date.today().year - max(1, int(recent_years or 1))}-01-01"
    try:
        data = await fetch({"filter": f"{cites},from_publication_date:{cutoff}",
                            "sort": "cited_by_count:desc", "per-page": 50})
    except Exception as exc:  # noqa: BLE001 - 前向失败只降级，后向照常返回
        warnings.append(f"前向施引追踪降级（近 {recent_years} 年）：{type(exc).__name__}")
        stats["forward_degraded"] = 1
        return []
    works = list(data.get("results") or [])
    if len(works) < 5:  # 近 N 年太窄时放宽时间窗补 1 次
        try:
            relaxed = await fetch({"filter": cites, "sort": "cited_by_count:desc", "per-page": 50})
            if relaxed.get("results"):
                works, stats["forward_relaxed"] = list(relaxed.get("results") or []), 1
                warnings.append(f"近 {recent_years} 年施引不足 5 篇，已放宽时间窗补足。")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"前向施引放宽时间窗失败：{type(exc).__name__}")
    papers: List[GraphPaper] = []
    seen_ids: set = set()
    seen_keys: set = set()
    for work in works:
        work_id, doi = _short_id(work.get("id")), normalize_doi(work.get("doi"))
        if not work_id or work_id in seed_ids or (doi and doi in seed_dois) or work_id in seen_ids:
            continue  # 种子本身绝不回流；ID 去重
        refs = {_short_id(r) for r in (work.get("referenced_works") or []) if r}
        overlap = len(refs & seed_ids) if refs else 1  # 缺 referenced_works 时按 1 计
        paper = _work_to_paper(
            work, "forward", ROLE_FRONTIER if overlap >= 2 else ROLE_TRACKING, overlap,
            len(seed_pairs),
            [label for label, row in seed_pairs if row["oa_id"] in refs] if refs else [])
        if paper.paper_key and paper.paper_key in seen_keys:  # DOI 键二次去重
            continue
        seen_ids.add(work_id)
        seen_keys.add(paper.paper_key)
        papers.append(paper)
    papers.sort(key=lambda paper: (-paper.overlap_count, -(paper.year or 0), -paper.cited_by_count))
    return papers[:max_forward]


async def run_citation_snowball(
        seeds: Any, storage: Optional[LitStorage] = None, max_backward: int = 15,
        max_forward: int = 15, recent_years: int = 3, oa: Optional[Any] = None,
        email: str = "") -> SnowballResult:
    """1 跳「后向共被引 + 前向施引」滚雪球，全程 0 次 LLM 调用。

    seeds 支持纯 DOI / 纯标题 / OpenAlex ID / dict / PaperCandidate / ResultRow；
    oa 可注入任意实现 `async def works(params) -> dict` 的替身（测试用 Mock）。
    """
    started = time.perf_counter()
    warnings: List[str] = []
    stats: Dict[str, int] = {"openalex_requests": 0, "cache_hits": 0, "cache_writes": 0, "cache_errors": 0, "deduped": 0}
    store = storage if storage is not None else peek_storage()
    own_client = oa is None
    client = oa if oa is not None else _OAClient(email=email)
    async def fetch(params: Dict[str, Any]) -> Dict[str, Any]:
        stats["openalex_requests"] += 1
        return await client.works(params)
    items = _seed_items(seeds)
    seed_rows: List[Dict[str, Any]] = []
    backward, forward = [], []
    try:
        if not items:
            warnings.append("未收到有效种子（需 DOI / 标题 / OpenAlex ID 之一）。")
        else:
            seed_rows = await _resolve_seeds(items, fetch, store, stats, warnings)
            seed_ids = {row["oa_id"] for row in seed_rows if row["oa_id"]}
            seed_dois = {row["doi"] for row in seed_rows if row["doi"]}
            seed_pairs = [(row["title"] or f"种子{index + 1}", row)
                          for index, row in enumerate(seed_rows)]
            backward = await _mine_backward(seed_rows, seed_ids, seed_dois, fetch, stats,
                                            warnings, max(1, int(max_backward)), seed_pairs)
            forward = await _mine_forward(seed_ids, seed_dois, fetch, stats, warnings,
                                          max(1, int(max_forward)), recent_years, seed_pairs)
            # 同一篇既被种子引用又引用了种子时只保留在后向（信息量更高）
            kept = {paper.oa_id for paper in backward} | {paper.paper_key for paper in backward}
            trimmed = [p for p in forward if p.oa_id not in kept and p.paper_key not in kept]
            stats["deduped"], forward = len(forward) - len(trimmed), trimmed
            if store is not None and (backward or forward):
                try:
                    stats["papers_written"] = store.upsert_papers(backward + forward)
                except Exception as exc:  # noqa: BLE001 - 入库失败不影响返回
                    warnings.append(f"本地入库降级：{type(exc).__name__}")
    finally:
        if own_client:
            await client.aclose()
    diagnostics = {
        "mode": "zero-llm", "llm_calls": 0,
        "seeds_requested": len(items), "resolved_seeds_count": len(seed_rows),
        "backward_count": len(backward), "forward_count": len(forward),
        "recent_years": int(recent_years), "max_backward": int(max_backward),
        "max_forward": int(max_forward), "elapsed_ms": int((time.perf_counter() - started) * 1000),
        **stats, "warnings": warnings,
    }
    return SnowballResult(resolved_seeds_count=len(seed_rows), backward_papers=backward,
                          forward_papers=forward, diagnostics=diagnostics)
