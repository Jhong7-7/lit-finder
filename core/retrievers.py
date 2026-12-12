"""三路学术数据源召回（不依赖 Streamlit / LLM）。

- OpenAlex：主力。礼貌池 User-Agent、倒排索引摘要还原、关键词/引文/参考文献召回。
- Semantic Scholar：相似推荐。无 Key 时 1 req/s 节流 + 429 指数退避。
- PubMed：E-utilities 关键词/MeSH 补充召回。

任意一路失败都只记 warning 并降级，绝不让整次检索崩溃。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, timedelta
from difflib import SequenceMatcher
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union
from urllib.parse import quote

import httpx

from core.schemas import CROSS_DOMAIN_DIRECTIONS, PaperCandidate, normalize_language

logger = logging.getLogger("lit-finder.retrievers")

S2_FIELDS = "title,year,abstract,externalIds,openAccessPdf,authors,citationCount,venue,url"

# OpenAlex 单页上限 200；超过这个数量只能靠 cursor 翻页
OA_MAX_PER_PAGE = 200
# 翻页上限：控制交互延迟，避免深分页把首屏拖死
OA_MAX_PAGES = 3


# --------------------------------------------------------------------------- #
# 诊断：脱敏 + 路由级记录（不依赖 Streamlit / LLM）
# --------------------------------------------------------------------------- #
_MASK_RULES = [
    (re.compile(r"(sk-[A-Za-z0-9_\-]{6,})"), "sk-***"),
    (re.compile(r"(?i)(x-api-key[\"']?\s*[:=]\s*[\"']?)([^\s\"',}&]+)"), r"\1***"),
    # v1.6.1：EMBEDDING_API_KEY 与通用 api_key 一样必须遮蔽，且要覆盖大写环境变量写法
    (re.compile(r"(?i)(embedding[_-]?api[_-]?key[\"']?\s*[:=]\s*[\"']?)([^\s\"',}&]+)"), r"\1***"),
    # v2.0：OWNER_PASSCODE 口令同样遮蔽（key=value / json 两种形态）
    (re.compile(r"(?i)(owner[_-]?passcode[\"']?\s*[:=]\s*[\"']?)([^\s\"',}&]+)"), r"\1***"),
    (re.compile(r"(?i)(api[_-]?key[\"']?\s*[:=]\s*[\"']?)([^\s\"',}&]+)"), r"\1***"),
    (re.compile(r"(?i)(mailto[=:])([^\s&,]+)"), r"\1***"),
    (re.compile(r"([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})"), r"***@\2"),
]

# v2.0：运行时密钥注册表（如访客 BYOK Key、st.secrets 里的口令）。
# 只保存在模块内列表，供 mask_secrets 统一遮蔽；进程结束即消失，绝不落盘。
_RUNTIME_SECRETS: List[str] = []


def register_runtime_secrets(*keys: str) -> None:
    """把运行期出现的密钥（访客 Key / 口令）加入统一遮蔽名单（>=6 字符才收）。"""
    for item in keys or ():
        text = str(item or "")
        if len(text) >= 6 and text not in _RUNTIME_SECRETS:
            _RUNTIME_SECRETS.append(text)


def clear_runtime_secrets() -> None:
    """清空运行时密钥注册表（会话结束 / 测试隔离用）。"""
    _RUNTIME_SECRETS.clear()


def mask_secrets(text: Any, secrets: Sequence[str] = ()) -> str:
    """把密钥、口令、邮箱等敏感串从诊断文本里抹掉（含运行时注册的访客 Key）。"""
    s = "" if text is None else str(text)
    effective = list(secrets or ()) + list(_RUNTIME_SECRETS)
    env_passcode = os.environ.get("OWNER_PASSCODE", "")
    if env_passcode and len(env_passcode) >= 6:
        effective.append(env_passcode)
    for sec in effective:
        if sec and len(str(sec)) >= 6:
            s = s.replace(str(sec), "***")
    for pattern, repl in _MASK_RULES:
        s = pattern.sub(repl, s)
    return s


def _brief_error(exc: BaseException, secrets: Sequence[str] = ()) -> Tuple[str, str, Optional[int]]:
    """异常 -> (异常类型, 简短原因+响应片段, HTTP 状态码)。"""
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None) if resp is not None else None
    snippet = ""
    if resp is not None:
        try:
            snippet = resp.text or ""
        except Exception:  # noqa: BLE001 - 读不到响应体就只保留原因
            snippet = ""

    if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)) or "Timeout" in type(exc).__name__:
        reason = "请求超时"
    elif isinstance(exc, httpx.ConnectError) or "Connect" in type(exc).__name__:
        reason = "连接失败（检查网络或代理）"
    elif status is not None:
        reason = f"HTTP {status}"
    else:
        reason = str(exc) or type(exc).__name__

    detail = mask_secrets(f"{reason} {snippet}".strip(), secrets)
    return type(exc).__name__, detail[:400], status


@dataclass
class RouteRecord:
    """单路数据源的一次结构化诊断记录。"""

    route: str
    label: str
    params: Dict[str, Any] = field(default_factory=dict)
    status: Optional[int] = None
    elapsed_ms: int = 0
    returned: int = 0
    attempts: int = 1
    ok: bool = True
    skipped: bool = False
    error_type: str = ""
    error: str = ""
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        state = "跳过" if self.skipped else ("成功" if self.ok else "失败")
        return {
            "路由": self.label,
            "route": self.route,
            "状态": state,
            "HTTP": str(self.status) if self.status is not None else "-",
            "耗时(ms)": int(self.elapsed_ms),
            "返回条数": int(self.returned),
            "请求次数": int(self.attempts),
            "请求参数": self.params,
            "错误类型": self.error_type or "-",
            "错误原因": self.error or "-",
            "备注": self.note or "",
        }


class Diagnostics:
    """收集所有路由记录与说明，最后整体交给 UI 展示。"""

    def __init__(self, secrets: Sequence[str] = (), enabled: bool = True) -> None:
        self.records: List[RouteRecord] = []
        self.notes: List[str] = []
        self.secrets = [str(s) for s in (secrets or ()) if s]
        self.enabled = enabled

    def _clean_params(self, params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        return {str(k): mask_secrets(v, self.secrets) for k, v in (params or {}).items()}

    @contextmanager
    def track(
        self, route: str, label: str, params: Optional[Dict[str, Any]] = None
    ) -> Iterator[RouteRecord]:
        rec = RouteRecord(route=route, label=label, params=self._clean_params(params))
        start = time.perf_counter()
        try:
            yield rec
        except Exception as exc:  # noqa: BLE001 - 记录后原样抛出，由 _safe 决定是否降级
            rec.ok = False
            err_type, err_msg, status = _brief_error(exc, self.secrets)
            rec.error_type = err_type
            rec.error = err_msg
            if status is not None:
                rec.status = status
            raise
        finally:
            rec.elapsed_ms = int((time.perf_counter() - start) * 1000)
            if self.enabled:
                self.records.append(rec)

    def skip(self, route: str, label: str, reason: str) -> None:
        if not self.enabled:
            return
        self.records.append(
            RouteRecord(route=route, label=label, skipped=True, ok=True, note=f"跳过：{reason}")
        )

    def note(self, text: str) -> None:
        if self.enabled:
            self.notes.append(mask_secrets(text, self.secrets))

    def as_list(self) -> List[Dict[str, Any]]:
        return [r.as_dict() for r in self.records]


_NULL_DIAG = Diagnostics(enabled=False)


def _persist_papers(
    papers: Sequence[Any], diag: Optional[Diagnostics] = None, note: str = "已写入本地文献库"
) -> int:
    """把候选静默写入本地库（M1）。

    只在「上层已经初始化过本地库」时动手（`peek_storage()` 不建库），
    因此单测与冷启动都不会落盘；数据库只读/锁表/磁盘满时仅记诊断并降级跳过，
    绝不让存储层的问题中断检索主流程。
    """
    try:
        from core.storage import peek_storage

        store = peek_storage()
        if store is None:
            return 0
        written = store.upsert_papers(list(papers))
    except Exception as exc:  # noqa: BLE001 —— 存储层任何异常都不得影响检索
        logger.warning("[storage] 本地库写入失败，已跳过：%s", exc)
        if diag is not None:
            diag.note(f"本地库写入已降级跳过（{type(exc).__name__}）")
        return 0
    if diag is not None and written:
        diag.note(f"{note} {written} 篇")
    return written


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
def restore_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    """OpenAlex abstract_inverted_index -> 纯文本摘要。

    inverted_index 形如 {"nanometre": [0, 5], "scale": [1]}，按位置升序拼回。
    """
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    items: List[Tuple[int, int, str]] = []
    for seq, (word, positions) in enumerate(inverted_index.items()):
        if not isinstance(word, str) or not isinstance(positions, (list, tuple)):
            continue
        for pos in positions:
            try:
                items.append((int(pos), seq, word))
            except (TypeError, ValueError):
                continue
    if not items:
        return ""
    items.sort()
    return " ".join(word for _, _, word in items).strip()


def normalize_doi(doi: Optional[str]) -> str:
    if not doi:
        return ""
    s = str(doi).strip().lower()
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s)
    s = re.sub(r"^doi:\s*", "", s)
    return s.strip().rstrip(".")


def normalize_title(title: Optional[str]) -> str:
    if not title:
        return ""
    s = unicodedata.normalize("NFKC", str(title)).lower()
    s = re.sub(r"[^\w\u4e00-\u9fff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_PMID_TAIL = re.compile(r"(\d{4,9})\D*$")


def normalize_pmid(value: Optional[str]) -> str:
    """把 `https://pubmed.ncbi.nlm.nih.gov/34150672/`、`PMID:34150672`、裸数字统一成纯数字 PMID。"""
    text = str(value or "").strip()
    if not text:
        return ""
    if text.isdigit():
        return text
    matched = _PMID_TAIL.search(text)
    return matched.group(1) if matched else ""


def _doi_url(doi: Optional[str]) -> str:
    d = normalize_doi(doi)
    return f"https://doi.org/{d}" if d else ""


def _openalex_id(raw: Optional[str]) -> str:
    if not raw:
        return ""
    return str(raw).rstrip("/").split("/")[-1]


def _oa_filter(filters: Dict[str, object]) -> str:
    parts: List[str] = []
    if filters.get("year_min"):
        parts.append(f"publication_year:>{int(filters['year_min']) - 1}")
    if filters.get("year_max"):
        parts.append(f"publication_year:<{int(filters['year_max']) + 1}")
    if filters.get("language"):
        # 必须用 ISO-639-1 代码；"English" 这类写法会让 OpenAlex 返回 0 条
        lang = normalize_language(filters.get("language"))
        if lang:
            parts.append(f"language:{lang}")
    # work_type 已从检索层移除：UI 与 schema 都不再产出该条件，
    # 避免出现「面板显示了类型限制、实际请求没带」的幽灵过滤。
    return ",".join(parts)


# --------------------------------------------------------------------------- #
# OpenAlex
# --------------------------------------------------------------------------- #
def parse_openalex_work(w: Dict[str, Any]) -> PaperCandidate:
    doi = normalize_doi(w.get("doi"))
    oa = w.get("open_access") or {}
    best = w.get("best_oa_location") or {}
    pdf_url = None
    if oa.get("is_oa"):
        pdf_url = best.get("pdf_url") or None
        if not pdf_url and str(oa.get("oa_url") or "").lower().endswith(".pdf"):
            pdf_url = oa.get("oa_url")
    primary = w.get("primary_location") or {}
    source = primary.get("source") or {}
    authors = [
        (a.get("author") or {}).get("display_name", "")
        for a in (w.get("authorships") or [])[:10]
        if (a.get("author") or {}).get("display_name")
    ]
    ids = w.get("ids") or {}
    return PaperCandidate(
        title=w.get("title") or w.get("display_name") or "",
        abstract=restore_abstract(w.get("abstract_inverted_index")),
        year=w.get("publication_year"),
        authors=authors,
        journal=source.get("display_name"),
        language=w.get("language"),
        work_type=w.get("type"),
        cited_by_count=int(w.get("cited_by_count") or 0),
        doi=doi or None,
        pmid=normalize_pmid(ids.get("pmid")) or normalize_pmid(w.get("pmid")) or None,
        source="openalex",
        landing_url=_doi_url(doi) or (w.get("id") or ""),
        oa_pdf_url=pdf_url,
    )


class OpenAlexRetriever:
    BASE = "https://api.openalex.org"

    def __init__(self, email: str, timeout: float = 20.0):
        self.email = email or "anonymous@example.com"
        self.timeout = timeout
        self.headers = {"User-Agent": f"lit-finder/1.0 (mailto:{self.email})"}

    async def _get(
        self,
        client: httpx.AsyncClient,
        path: str,
        params: Dict[str, Any],
        *,
        diag: Optional[Diagnostics] = None,
        route: str = "openalex",
        label: str = "OpenAlex",
    ) -> Tuple[Dict[str, Any], RouteRecord]:
        p = dict(params)
        p.setdefault("mailto", self.email)
        sink = diag if diag is not None else _NULL_DIAG
        with sink.track(route, label, {"path": path, **p}) as rec:
            resp = await client.get(
                self.BASE + path,
                params=p,
                headers=self.headers,
                timeout=self.timeout,
            )
            rec.status = resp.status_code
            resp.raise_for_status()
            data = resp.json()
        return data, rec

    async def resolve_seed(
        self,
        client: httpx.AsyncClient,
        doi: Optional[str],
        title: Optional[str],
        diag: Optional[Diagnostics] = None,
    ) -> Tuple[Optional[str], Optional[PaperCandidate]]:
        """标题自动反查 OpenAlex 获取种子 DOI / work id。"""
        if doi:
            data, rec = await self._get(
                client,
                "/works",
                {"filter": f"doi:{normalize_doi(doi)}", "per-page": 1},
                diag=diag,
                route="openalex_seed",
                label="OpenAlex 种子解析（DOI）",
            )
            works = data.get("results") or []
            rec.returned = len(works)
            if works:
                return _openalex_id(works[0].get("id")), parse_openalex_work(works[0])
        if title:
            data, rec = await self._get(
                client,
                "/works",
                {"filter": f"title.search:{title}", "per-page": 1},
                diag=diag,
                route="openalex_seed",
                label="OpenAlex 种子解析（标题）",
            )
            works = data.get("results") or []
            rec.returned = len(works)
            if works:
                return _openalex_id(works[0].get("id")), parse_openalex_work(works[0])
        return None, None

    async def by_keyword(
        self,
        client: httpx.AsyncClient,
        query: str,
        filters: Dict[str, object],
        limit: int,
        diag: Optional[Diagnostics] = None,
        per_page_cap: Optional[int] = None,
    ) -> List[PaperCandidate]:
        """关键词检索。

        OpenAlex 单页上限 200，因此优先一次性 `per-page=limit`（≤200）拿满，
        避免「一页 30 条」式的自我截断；只有当 limit > 200 时才用 cursor=*
        继续翻页（最多 2 页，防拖慢交互）。

        per_page_cap：配置中心下发的单页条数（EngineConfig.openalex_per_page）。
        它只限制「一次请求拿多少」，总量仍按 limit 由 cursor 补齐，因此调小它
        不会丢召回，只会多几次往返。
        """
        limit = max(1, int(limit))
        cap = OA_MAX_PER_PAGE if per_page_cap is None else max(1, min(int(per_page_cap), OA_MAX_PER_PAGE))
        per_page = min(limit, cap)
        params: Dict[str, Any] = {"search": query, "per-page": per_page}
        f = _oa_filter(filters)
        if f:
            params["filter"] = f
        data, rec = await self._get(
            client, "/works", params, diag=diag, route="openalex_keyword", label="OpenAlex 关键词"
        )
        out = [parse_openalex_work(w) for w in data.get("results", [])]

        pages = 1
        cursor = (data.get("meta") or {}).get("next_cursor")
        while cursor and len(out) < limit and pages < OA_MAX_PAGES:
            more_params = dict(params)
            more_params["per-page"] = min(limit - len(out), cap)
            more_params["cursor"] = cursor
            page_data, _page_rec = await self._get(
                client,
                "/works",
                more_params,
                diag=diag,
                route="openalex_keyword",
                label="OpenAlex 关键词（翻页）",
            )
            out.extend(parse_openalex_work(w) for w in page_data.get("results", []))
            cursor = (page_data.get("meta") or {}).get("next_cursor")
            pages += 1

        rec.returned = len(out)
        return out

    async def by_title(
        self,
        client: httpx.AsyncClient,
        title: str,
        filters: Dict[str, object],
        limit: int,
        diag: Optional[Diagnostics] = None,
    ) -> List[PaperCandidate]:
        params: Dict[str, Any] = {"filter": f"title.search:{title}", "per-page": limit}
        f = _oa_filter(filters)
        if f:
            params["filter"] += "," + f
        data, rec = await self._get(
            client, "/works", params, diag=diag, route="openalex_title", label="OpenAlex 标题兜底"
        )
        out = [parse_openalex_work(w) for w in data.get("results", [])]
        rec.returned = len(out)
        return out

    async def by_citations(
        self,
        client: httpx.AsyncClient,
        seed_id: str,
        filters: Dict[str, object],
        limit: int,
        diag: Optional[Diagnostics] = None,
    ) -> List[PaperCandidate]:
        """引用了种子文献的工作（citations）。"""
        if not seed_id:
            return []
        params: Dict[str, Any] = {"filter": f"cites:{_openalex_id(seed_id)}", "per-page": limit}
        f = _oa_filter(filters)
        if f:
            params["filter"] += "," + f
        data, rec = await self._get(
            client,
            "/works",
            params,
            diag=diag,
            route="openalex_citations",
            label="OpenAlex 引文(citations)",
        )
        out = [parse_openalex_work(w) for w in data.get("results", [])]
        rec.returned = len(out)
        return out

    async def by_references(
        self,
        client: httpx.AsyncClient,
        seed_id: str,
        filters: Dict[str, object],
        limit: int,
        diag: Optional[Diagnostics] = None,
    ) -> List[PaperCandidate]:
        """种子文献引用的工作（references）。"""
        if not seed_id:
            return []
        params: Dict[str, Any] = {"filter": f"cited_by:{_openalex_id(seed_id)}", "per-page": limit}
        f = _oa_filter(filters)
        if f:
            params["filter"] += "," + f
        data, rec = await self._get(
            client,
            "/works",
            params,
            diag=diag,
            route="openalex_references",
            label="OpenAlex 参考文献(references)",
        )
        out = [parse_openalex_work(w) for w in data.get("results", [])]
        rec.returned = len(out)
        return out


# --------------------------------------------------------------------------- #
# Semantic Scholar
# --------------------------------------------------------------------------- #
class S2Retriever:
    BASE = "https://api.semanticscholar.org"

    def __init__(self, api_key: str = "", timeout: float = 15.0):
        self.api_key = api_key or ""
        self.timeout = timeout
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def _throttle(self) -> None:
        """无 Key 也强制 1 req/s。"""
        async with self._lock:
            now = asyncio.get_event_loop().time()
            wait = 1.0 - (now - self._last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = asyncio.get_event_loop().time()

    async def _get(
        self,
        client: httpx.AsyncClient,
        path: str,
        params: Dict[str, Any],
        *,
        diag: Optional[Diagnostics] = None,
        route: str = "s2",
        label: str = "Semantic Scholar",
    ) -> Tuple[Dict[str, Any], RouteRecord]:
        headers = {"User-Agent": "lit-finder/1.0"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        sink = diag if diag is not None else _NULL_DIAG
        with sink.track(route, label, {"path": path, **params}) as rec:
            for attempt in range(5):
                rec.attempts = attempt + 1
                await self._throttle()
                try:
                    resp = await client.get(
                        self.BASE + path,
                        params=params,
                        headers=headers,
                        timeout=self.timeout,
                    )
                    rec.status = resp.status_code
                    if resp.status_code == 429:
                        retry_after = resp.headers.get("Retry-After")
                        try:
                            delay = float(retry_after) if retry_after else min(8.0, 2**attempt)
                        except ValueError:
                            delay = min(8.0, 2**attempt)
                        logger.warning("S2 触发 429，指数退避 %.1fs（第 %d 次）", delay, attempt + 1)
                        await asyncio.sleep(delay)
                        continue
                    resp.raise_for_status()
                    return resp.json(), rec
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code in (500, 502, 503, 504) and attempt < 3:
                        await asyncio.sleep(2**attempt)
                        continue
                    raise
            raise RuntimeError("Semantic Scholar 重试次数耗尽（持续 429）")

    async def resolve_paper_id(
        self,
        client: httpx.AsyncClient,
        doi: Optional[str],
        title: Optional[str],
        diag: Optional[Diagnostics] = None,
    ) -> Optional[str]:
        if doi:
            data, rec = await self._get(
                client,
                f"/graph/v1/paper/DOI:{normalize_doi(doi)}",
                {"fields": "paperId,title,externalIds"},
                diag=diag,
                route="s2_seed",
                label="Semantic Scholar 种子解析（DOI）",
            )
            rec.returned = 1 if data.get("paperId") else 0
            if data.get("paperId"):
                return data["paperId"]
        if title:
            data, rec = await self._get(
                client,
                "/graph/v1/paper/search",
                {"query": title, "limit": 1, "fields": "paperId,title"},
                diag=diag,
                route="s2_seed",
                label="Semantic Scholar 种子解析（标题）",
            )
            rows = data.get("data") or []
            rec.returned = len(rows)
            if rows:
                return rows[0].get("paperId")
        return None

    async def recommend(
        self,
        client: httpx.AsyncClient,
        paper_id: str,
        limit: int,
        diag: Optional[Diagnostics] = None,
    ) -> List[PaperCandidate]:
        if not paper_id:
            return []
        data, rec = await self._get(
            client,
            f"/recommendations/v1/papers/forpaper/{paper_id}",
            {"limit": limit, "fields": S2_FIELDS},
            diag=diag,
            route="s2_recommendations",
            label="Semantic Scholar 相似推荐",
        )
        out = [parse_s2_paper(p) for p in data.get("recommendedPapers", [])]
        rec.returned = len(out)
        return out

    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        limit: int,
        diag: Optional[Diagnostics] = None,
    ) -> List[PaperCandidate]:
        data, rec = await self._get(
            client,
            "/graph/v1/paper/search",
            {"query": query, "limit": limit, "fields": S2_FIELDS},
            diag=diag,
            route="s2_search",
            label="Semantic Scholar 关键词",
        )
        out = [parse_s2_paper(p) for p in data.get("data", [])]
        rec.returned = len(out)
        return out


def parse_s2_paper(d: Dict[str, Any]) -> PaperCandidate:
    ids = d.get("externalIds") or {}
    doi = normalize_doi(ids.get("DOI"))
    pdf = (d.get("openAccessPdf") or {}).get("url")
    authors = [a.get("name", "") for a in (d.get("authors") or [])[:10] if a.get("name")]
    return PaperCandidate(
        title=d.get("title") or "",
        abstract=d.get("abstract") or "",
        year=d.get("year"),
        authors=authors,
        journal=d.get("venue"),
        cited_by_count=int(d.get("citationCount") or 0),
        doi=doi or None,
        source="s2",
        landing_url=_doi_url(doi) or (d.get("url") or ""),
        oa_pdf_url=pdf,
    )


# --------------------------------------------------------------------------- #
# PubMed
# --------------------------------------------------------------------------- #
def build_pubmed_term(keywords: Sequence[str], query: str = "", max_terms: int = 5) -> str:
    """把关键词/长句压成 PubMed 能命中的短检索式。

    PubMed 默认把空格分隔的词**全部 AND**：直接塞 LLM 长句等于要求每个词都出现，
    实测长句 13 条、中文原句 0 条，而「protein structure prediction AND deep learning」
    有 3925 条。这里取前 2 个核心词做 AND 主体，其余词放进 OR 备选组。
    """
    terms: List[str] = []

    def push(text: str) -> None:
        text = text.strip().strip('"').strip()
        if not text:
            return
        # 只接受英文词：PubMed 对中文命中极低，中文主题交给 OpenAlex
        if re.fullmatch(r"[A-Za-z0-9\-\s]+", text) is None:
            return
        if text.lower() not in {t.lower() for t in terms}:
            terms.append(text)

    for raw in keywords or ():
        for part in re.split(r"[;；,，/|]", str(raw)):
            push(part)

    if not terms and query:
        # 没有关键词时退化为「前 4 个英文词 AND」：比整句 AND 宽松得多，
        # 又不像纯 OR 那样召回上千万条。
        tokens: List[str] = []
        for token in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", query):
            if token.lower() not in {t.lower() for t in tokens}:
                tokens.append(token)
        if tokens:
            return " AND ".join(f'"{t}"' for t in tokens[:4])

    if terms:
        # 只用前 2 个核心词做 AND：实测再加 OR 备选组会把命中从数千压到个位数
        # （PubMed 对带引号的短语极敏感），精度交给粗排/精排，这里只保召回。
        picked = terms[: min(2, max_terms)]
        return " AND ".join(f'"{t}"' for t in picked)

    # 关键词全是中文、也没有可用英文查询时返回空串：由调用方跳过 PubMed，
    # 而不是拿中文去 esearch 换一个必然的 0 命中。
    return ""


class PubMedRetriever:
    BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def __init__(self, timeout: float = 15.0, retmax: int = 10):
        self.timeout = timeout
        self.retmax = retmax

    async def search(
        self, client: httpx.AsyncClient, term: str, diag: Optional[Diagnostics] = None
    ) -> List[PaperCandidate]:
        sink = diag if diag is not None else _NULL_DIAG
        with sink.track("pubmed", "PubMed", {"db": "pubmed", "term": term, "retmax": self.retmax}) as rec:
            r = await client.get(
                f"{self.BASE}/esearch.fcgi",
                params={"db": "pubmed", "term": term, "retmode": "json", "retmax": self.retmax},
                timeout=self.timeout,
            )
            rec.status = r.status_code
            rec.attempts = 1
            r.raise_for_status()
            ids = (r.json().get("esearchresult") or {}).get("idlist") or []
            if not ids:
                rec.returned = 0
                rec.note = "esearch 无命中"
                return []
            r = await client.get(
                f"{self.BASE}/efetch.fcgi",
                params={"db": "pubmed", "id": ",".join(ids), "retmode": "xml"},
                timeout=self.timeout,
            )
            rec.status = r.status_code
            rec.attempts = 2
            r.raise_for_status()
            out = parse_pubmed_xml(r.text)
            rec.returned = len(out)
            return out


def _text(el: Optional[ET.Element]) -> str:
    if el is None:
        return ""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def parse_pubmed_xml(xml: str) -> List[PaperCandidate]:
    root = ET.fromstring(xml)
    out: List[PaperCandidate] = []
    for art in root.findall(".//PubmedArticle"):
        pmid_el = art.find(".//PMID")
        pmid = _text(pmid_el)
        article = art.find(".//Article")
        if article is None or not pmid:
            continue
        title = _text(article.find("ArticleTitle"))
        abstract_parts = []
        for node in article.findall(".//Abstract/AbstractText"):
            label = node.get("Label")
            chunk = _text(node)
            if chunk:
                abstract_parts.append(f"{label}: {chunk}" if label else chunk)
        year = ""
        pubdate = article.find(".//JournalIssue/PubDate")
        if pubdate is not None:
            year = _text(pubdate.find("Year")) or _text(pubdate.find("MedlineDate"))[:4]
        authors = []
        for a in article.findall(".//AuthorList/Author")[:10]:
            name = " ".join(filter(None, [_text(a.find("ForeName")), _text(a.find("LastName"))]))
            if name:
                authors.append(name)
        doi = ""
        for aid in art.findall(".//ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi":
                doi = normalize_doi(_text(aid))
                break
        langs = [_text(x) for x in art.findall(".//Language") if _text(x)]
        out.append(
            PaperCandidate(
                title=title,
                abstract=" ".join(abstract_parts),
                year=int(year) if year.isdigit() else None,
                authors=authors,
                journal=_text(article.find(".//Journal/Title")) or None,
                language=langs[0] if langs else None,
                doi=doi or None,
                pmid=pmid or None,
                source="pubmed",
                landing_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                oa_pdf_url=None,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# 去重 + 硬过滤 + 编排
# --------------------------------------------------------------------------- #
def _merge(rep: PaperCandidate, inc: PaperCandidate) -> None:
    sources = set(filter(None, rep.source.split("+"))) | set(filter(None, inc.source.split("+")))
    rep.source = "+".join(sorted(sources))
    if not rep.doi and inc.doi:
        rep.doi = inc.doi
    if not rep.pmid and inc.pmid:
        rep.pmid = inc.pmid
    if not rep.title and inc.title:
        rep.title = inc.title
    if len(inc.abstract) > len(rep.abstract):
        rep.abstract = inc.abstract
    if not rep.year and inc.year:
        rep.year = inc.year
    if not rep.journal and inc.journal:
        rep.journal = inc.journal
    if not rep.language and inc.language:
        rep.language = inc.language
    rep.cited_by_count = max(rep.cited_by_count, inc.cited_by_count)
    if not rep.landing_url and inc.landing_url:
        rep.landing_url = inc.landing_url
    if not rep.oa_pdf_url and inc.oa_pdf_url:
        rep.oa_pdf_url = inc.oa_pdf_url


def dedupe_and_filter(
    raw: List[PaperCandidate], filters: Dict[str, object]
) -> Tuple[List[PaperCandidate], Dict[str, Any]]:
    """DOI 优先 + 规范化标题兜底去重，随后逐步硬过滤，并记录每一步的损耗。

    返回 (候选池, stats)，stats["funnel"] 是漏斗明细，用来回答
    “到底是在哪一步被筛成 0 篇的”。
    """
    total = len(raw)
    funnel: List[Dict[str, Any]] = [
        {"步骤": "原始召回", "剩余": total, "剔除": 0, "说明": "各数据源返回合计（未去重）"}
    ]

    rep_by_doi: Dict[str, PaperCandidate] = {}
    rep_by_title: Dict[str, PaperCandidate] = {}
    reps: List[PaperCandidate] = []
    doi_hits = 0
    invalid = 0

    for c in raw:
        d, t = normalize_doi(c.doi), normalize_title(c.title)
        if not d and not t:
            invalid += 1
            continue
        rep = rep_by_doi.get(d) if d else None
        if rep is None and t:
            rep = rep_by_title.get(t)
        if rep is None:
            rep = c
            reps.append(rep)
        else:
            if d:
                doi_hits += 1
            _merge(rep, c)
        if d:
            rep_by_doi[d] = rep
        if t:
            rep_by_title[t] = rep

    if invalid:
        funnel.append(
            {"步骤": "无效条目", "剩余": total - invalid, "剔除": invalid, "说明": "DOI 与标题都为空，无法去重/回填 URL"}
        )
    funnel.append(
        {
            "步骤": "去重合并",
            "剩余": len(reps),
            "剔除": (total - invalid) - len(reps),
            "说明": f"DOI 命中合并 {doi_hits} 次；标题归一化兜底",
        }
    )

    current: List[PaperCandidate] = reps

    def apply_step(predicate: Any, step: str, note: str) -> None:
        nonlocal current
        kept = [c for c in current if predicate(c)]
        funnel.append({"步骤": step, "剩余": len(kept), "剔除": len(current) - len(kept), "说明": note})
        current = kept

    if filters.get("require_abstract"):
        apply_step(
            lambda c: bool(c.abstract.strip()),
            "无摘要剔除",
            "关闭「必须有摘要」可显著增加召回",
        )

    ymin, ymax = filters.get("year_min"), filters.get("year_max")
    if ymin or ymax:
        def _year_ok(c: PaperCandidate) -> bool:
            if c.year is None:
                return True  # 无年份记录的保留，避免误杀
            if ymin and c.year < int(ymin):
                return False
            if ymax and c.year > int(ymax):
                return False
            return True

        apply_step(
            _year_ok,
            "年份范围",
            f"{ymin or '不限'}~{ymax or '不限'}（无年份记录保留）",
        )

    minc = filters.get("min_citations")
    if minc:
        apply_step(
            lambda c: c.cited_by_count >= int(minc),
            "最少被引",
            f"cited_by_count >= {int(minc)}",
        )

    raw_lang = filters.get("language")
    if raw_lang:
        lang = normalize_language(raw_lang)
        if not lang:
            funnel.append(
                {
                    "步骤": "语言过滤",
                    "剩余": len(current),
                    "剔除": 0,
                    "说明": f"无法识别的语言写法 {raw_lang!r}，已忽略该条件（仅支持 en/zh 等 ISO-639-1）",
                }
            )
        else:
            apply_step(
                lambda c: (not c.language) or normalize_language(c.language) == lang,
                "语言过滤",
                f"language = {lang}（未标注语言的保留）",
            )

    kept = current
    for i, c in enumerate(kept, 1):
        c.internal_id = f"C{i:04d}"

    funnel.append(
        {"步骤": "最终候选池", "剩余": len(kept), "剔除": 0, "说明": "分配的 internal_id 从 C0001 起"}
    )

    stats: Dict[str, Any] = {
        "raw": total,
        "unique": len(reps),
        "kept": len(kept),
        "doi_merge_hits": doi_hits,
        "funnel": funnel,
    }
    return kept, stats


@dataclass
class RetrievalBundle:
    candidates: List[PaperCandidate]
    raw_counts: Dict[str, int] = field(default_factory=dict)
    dedup_stats: Dict[str, Any] = field(default_factory=dict)
    seed: Optional[PaperCandidate] = None
    seed_openalex_id: Optional[str] = None
    abstract_samples: List[Dict[str, str]] = field(default_factory=list)
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    funnel: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


async def _safe(name: str, coro: Any) -> List[PaperCandidate]:
    try:
        result = await coro
        logger.info("[%s] 召回 %d 篇", name, len(result))
        return result
    except Exception as exc:  # noqa: BLE001 - 单路容错，绝不外泄
        logger.warning("[%s] 召回失败，已降级使用其余数据源：%s: %s", name, type(exc).__name__, exc)
        return []


async def retrieve_all(
    *,
    query: str,
    filters: Dict[str, object],
    email: str,
    s2_key: str = "",
    enable_s2: bool = True,
    enable_pubmed: bool = True,
    seed_doi: Optional[str] = None,
    seed_title: Optional[str] = None,
    limits: Optional[Dict[str, int]] = None,
    reference_directions: Sequence[str] = (),
    keywords: Sequence[str] = (),
    s2_query: str = "",
    diag: Optional[Diagnostics] = None,
    keyword_per_page: Optional[int] = None,
) -> RetrievalBundle:
    limits = dict(
        limits or {"keyword": 100, "citations": 25, "references": 25, "title": 5, "s2": 10, "pubmed": 20}
    )
    raw_counts: Dict[str, int] = {}
    diag = diag if diag is not None else Diagnostics(secrets=[s2_key])

    # 参考方向偏「跨领域借鉴」时：抬高 OpenAlex 关键词/引文配额，压低 S2 相似推荐占比，
    # 避免相似推荐把结果继续锁死在原论文主题里（主题绑架）。
    cross = [str(d) for d in (reference_directions or ()) if str(d) in CROSS_DOMAIN_DIRECTIONS]
    if cross:
        before = dict(limits)
        limits["keyword"] = max(limits["keyword"], int(before["keyword"] * 1.5) + 1)
        limits["citations"] = max(limits["citations"], int(before["citations"] * 1.5) + 1)
        limits["references"] = max(limits["references"], int(before["references"] * 1.5) + 1)
        limits["s2"] = max(3, int(before["s2"] * 0.6))
        diag.note(
            "参考方向偏跨领域借鉴（" + "、".join(cross) + "）："
            f"OpenAlex 关键词 {before['keyword']}→{limits['keyword']}、"
            f"引文 {before['citations']}→{limits['citations']}，"
            f"S2 相似推荐 {before['s2']}→{limits['s2']}（防主题绑架）。"
        )

    async with httpx.AsyncClient(follow_redirects=True, trust_env=True) as client:
        oa = OpenAlexRetriever(email)
        s2 = S2Retriever(s2_key)

        has_seed_hint = bool(seed_doi or seed_title)
        # 相似推荐需要一个 paperId；能否用要等 Phase A 解析完才知道
        s2_available = enable_s2 and has_seed_hint

        # Phase A：种子解析（DOI 优先，标题反查兜底）
        async def resolve_oa() -> Tuple[Optional[str], Optional[PaperCandidate]]:
            try:
                return await oa.resolve_seed(client, seed_doi, seed_title, diag=diag)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[openalex_seed] 解析失败：%s: %s", type(exc).__name__, exc)
                return None, None

        async def resolve_s2() -> Optional[str]:
            if not (enable_s2 and has_seed_hint):
                return None
            try:
                return await s2.resolve_paper_id(client, seed_doi, seed_title, diag=diag)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[s2_seed] 解析失败：%s: %s", type(exc).__name__, exc)
                return None

        if not has_seed_hint:
            diag.note("未提供种子 DOI / 标题：引文与参考文献两路不会召回，仅走关键词检索。")
        if not enable_s2:
            diag.skip("s2", "Semantic Scholar（全部）", "侧边栏已关闭该数据源")
        if not enable_pubmed:
            diag.skip("pubmed", "PubMed", "侧边栏已关闭该数据源")

        (oa_id, oa_seed), s2_id = await asyncio.gather(resolve_oa(), resolve_s2())
        if oa_id:
            diag.note(f"种子在 OpenAlex 解析成功：{oa_id}")
        elif seed_doi or seed_title:
            diag.note("种子未能在 OpenAlex 解析出 ID（DOI 可能不存在或标题不精确），引文/参考文献两路将跳过。")
        if oa_seed is None and seed_title:
            try:
                pulled = await oa.by_title(client, seed_title, filters, 1, diag=diag)
                oa_seed = pulled[0] if pulled else None
            except Exception as exc:  # noqa: BLE001
                logger.warning("[openalex_title] 兜底失败：%s: %s", type(exc).__name__, exc)

        if not oa_id:
            diag.skip(
                "openalex_citations",
                "OpenAlex 引文(citations)",
                "无线上种子 ID（本地草稿/未发表文档，未反查到 DOI 或 OpenAlex ID）",
            )
            diag.skip(
                "openalex_references",
                "OpenAlex 参考文献(references)",
                "无线上种子 ID（本地草稿/未发表文档，未反查到 DOI 或 OpenAlex ID）",
            )
            # 补偿：引文/参考文献无种子可用时，抬高 PubMed 配额；
            # 关键词路已按 per-page 满额取（默认 100），不再翻倍，避免 200 条拖慢首屏。
            before_kw, before_pm = limits["keyword"], limits["pubmed"]
            limits["pubmed"] = max(before_pm, int(before_pm * 1.5))
            diag.note(
                "无线上种子 ID：引文/参考文献两路跳过，S2 改走关键词兜底（1 条精炼查询）；"
                f"OpenAlex 关键词 {before_kw} 条、PubMed {before_pm}→{limits['pubmed']}（配额补偿）。"
            )

        # 相似推荐必须拿到 paperId 才能走 /recommendations；没有种子时退回
        # 「一条精炼核心词」的 /paper/search（只发 1 条，复用 S2 的 1 req/s 节流与 429 退避）
        s2_available = enable_s2 and bool(s2_id or oa_id)
        if enable_s2 and not s2_available and not (s2_query.strip() or query.strip()):
            diag.skip("s2", "Semantic Scholar 关键词", "未提供可用检索词")

        # Phase B：并发召回，每路独立容错
        kw, cites, refs = await asyncio.gather(
            _safe(
                "openalex_keyword",
                oa.by_keyword(
                    client,
                    query,
                    filters,
                    limits["keyword"],
                    diag=diag,
                    per_page_cap=keyword_per_page,
                ),
            ),
            _safe("openalex_citations", oa.by_citations(client, oa_id or "", filters, limits["citations"], diag=diag)),
            _safe("openalex_references", oa.by_references(client, oa_id or "", filters, limits["references"], diag=diag)),
        )
        if not s2_available:
            s2_rec = []
            s2_kw = (
                await _safe(
                    "s2_search",
                    s2.search(client, (s2_query or query).strip(), limits["s2"], diag=diag),
                )
                if enable_s2
                else []
            )
        elif s2_id:
            s2_rec = await _safe(
                "s2_recommendations", s2.recommend(client, s2_id, limits["s2"], diag=diag)
            )
            s2_kw = []
        else:
            s2_rec = []
            s2_kw = await _safe("s2_search", s2.search(client, query, limits["s2"], diag=diag))

        pubmed_term = build_pubmed_term(keywords, query)
        if not enable_pubmed:
            pm: List[PaperCandidate] = []
        elif not pubmed_term:
            diag.skip("pubmed", "PubMed", "关键词无可用英文词：PubMed 对中文主题命中极低，已跳过")
            pm = []
        else:
            if pubmed_term != query.strip():
                diag.note(f"PubMed 检索式已压缩为短词组合：{pubmed_term}")
            pm = await _safe(
                "pubmed", PubMedRetriever(retmax=limits["pubmed"]).search(client, pubmed_term, diag=diag)
            )

        if not enable_s2:
            s2_label = "Semantic Scholar（已关闭）"
        elif not s2_available:
            s2_label = "Semantic Scholar 关键词（无种子兜底）"
        elif s2_id:
            s2_label = "Semantic Scholar 相似推荐"
        else:
            s2_label = "Semantic Scholar 关键词"

        raw_counts = {
            "OpenAlex 关键词": len(kw),
            "OpenAlex 引文(citations)": len(cites),
            "OpenAlex 参考文献(references)": len(refs),
            s2_label: len(s2_rec or s2_kw),
            "PubMed": len(pm) if enable_pubmed else 0,
        }
        all_raw = kw + cites + refs + s2_rec + s2_kw + pm
        candidates, dedup_stats = dedupe_and_filter(all_raw, filters)
        _persist_papers(candidates, diag)

        failed = [r for r in diag.records if not r.ok and not r.skipped]
        if failed:
            diag.note(f"有 {len(failed)} 路接口失败，已降级使用其余数据源继续检索。")

        # 样本必须来自 OpenAlex 关键词召回的倒排索引还原结果，并用去重后的 internal_id 标注
        oa_abstracts = {normalize_title(c.title): c.abstract for c in kw if c.abstract}
        samples = []
        for c in sorted(candidates, key=lambda x: len(oa_abstracts.get(normalize_title(x.title), "")), reverse=True):
            text = oa_abstracts.get(normalize_title(c.title), "")
            if len(text) > 120:
                samples.append({"internal_id": c.internal_id, "title": c.title, "abstract": text})
            if len(samples) >= 2:
                break

        return RetrievalBundle(
            candidates=candidates,
            raw_counts=raw_counts,
            dedup_stats=dedup_stats,
            seed=oa_seed,
            seed_openalex_id=oa_id,
            abstract_samples=samples,
            diagnostics=diag.as_list(),
            funnel=dedup_stats.get("funnel", []),
            notes=diag.notes,
        )


# --------------------------------------------------------------------------- #
# 按需资源抓取：全文 PDF 补全 + 关联数据/代码直链
#
# 红线：所有链接都由代码层「从文本提取」或「按登录号模板拼接」，
# LLM 全程不参与，也不接收任何 URL。
# --------------------------------------------------------------------------- #
UNPAYWALL_API = "https://api.unpaywall.org/v2/"
EUROPEPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPEPMC_FULLTEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

# 常见代码/数据仓库主机：命中即收录，(域名, 展示名, 类别)
_REPO_HOSTS: Tuple[Tuple[str, str, str], ...] = (
    ("github.com", "GitHub", "代码仓库"),
    ("gitlab.com", "GitLab", "代码仓库"),
    ("bitbucket.org", "Bitbucket", "代码仓库"),
    ("zenodo.org", "Zenodo", "数据仓库"),
    ("figshare.com", "Figshare", "数据仓库"),
    ("datadryad.org", "Dryad", "数据仓库"),
    ("dryad.org", "Dryad", "数据仓库"),
    ("osf.io", "OSF", "数据仓库"),
    ("kaggle.com", "Kaggle", "数据集"),
    ("huggingface.co", "HuggingFace", "模型/数据集"),
    ("bioconductor.org", "Bioconductor", "代码包"),
    ("codeocean.com", "Code Ocean", "代码/环境"),
    ("gigadb.org", "GigaDB", "数据仓库"),
    ("metabolights.org", "MetaboLights", "数据仓库"),
    ("ebi.ac.uk", "EBI", "数据仓库"),
    ("ncbi.nlm.nih.gov", "NCBI", "数据仓库"),
)

_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.I)
# URL 末尾常见的标点/括号，提取时必须清掉
_URL_TRAILING = ".,;:!?、。，；：）)]}>»\"'“”’"

# 登录号 → 官方直达链接（由代码拼接，不经模型）
_ACCESSION_RULES: Tuple[Tuple[Any, str, str], ...] = (
    (re.compile(r"\b(PRJNA\d{4,})\b"), "https://www.ncbi.nlm.nih.gov/bioproject/{0}", "NCBI BioProject"),
    (re.compile(r"\b(PRJEB\d{4,})\b"), "https://www.ebi.ac.uk/ena/browser/view/{0}", "ENA"),
    (re.compile(r"\b(GSE\d{3,})\b"), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={0}", "NCBI GEO"),
    (re.compile(r"\b(NCT\d{6,})\b"), "https://clinicaltrials.gov/study/{0}", "ClinicalTrials.gov"),
    (re.compile(r"\b(10\.5281/zenodo\.\d{3,})\b"), "https://doi.org/{0}", "Zenodo"),
)

# Data Availability 章节标题（Europe PMC 全文 XML 里定位）
_DA_HEAD_RE = re.compile(
    r"(?i)(data\s+(?:and\s+(?:code|materials)\s+)?availability(?:\s+statement)?"
    r"|availability\s+of\s+data(?:\s+and\s+materials)?|data\s+sharing\s+statement)"
)


def _clean_url(url: str) -> str:
    """清掉 URL 末尾的标点与残留标签，避免把「.」或「)」拼进链接。"""
    text = str(url or "").strip()
    text = re.sub(r"</?[a-zA-Z][^>]*>$", "", text)
    while text and text[-1] in _URL_TRAILING:
        text = text[:-1]
    return text


def _host_of(url: str) -> str:
    match = re.match(r"https?://(?:www\.)?([^/?#]+)", url, re.I)
    return (match.group(1) if match else "").lower()


def extract_repo_links(*texts: str, limit: int = 12) -> List[Dict[str, str]]:
    """从任意文本里提取代码/数据仓库直链（纯正则，确定性）。"""
    out: List[Dict[str, str]] = []
    seen: set = set()
    for text in texts:
        if not text:
            continue
        for raw in _URL_RE.findall(str(text)):
            url = _clean_url(raw)
            if not url or url.lower() in seen:
                continue
            host = _host_of(url)
            if not host:
                continue
            for domain, name, kind in _REPO_HOSTS:
                if host == domain or host.endswith("." + domain):
                    out.append(
                        {"label": f"{name}（{kind}）", "url": url, "source": f"regex:{domain}"}
                    )
                    seen.add(url.lower())
                    break
            if len(out) >= limit:
                return out
    return out


def extract_accession_links(*texts: str, limit: int = 15) -> List[Dict[str, str]]:
    """匹配科研数据登录号并拼官方直达链接（PRJNA/PRJEB/GSE/NCT/Zenodo DOI）。"""
    out: List[Dict[str, str]] = []
    seen: set = set()
    for text in texts:
        if not text:
            continue
        haystack = str(text)
        for pattern, template, source in _ACCESSION_RULES:
            for match in pattern.finditer(haystack):
                accession = match.group(1)
                url = template.format(accession)
                if url.lower() in seen:
                    continue
                out.append({"label": f"{accession}（{source}）", "url": url, "source": f"accession:{source}"})
                seen.add(url.lower())
                if len(out) >= limit:
                    return out
    return out


def extract_data_links(*texts: str, limit: int = 15) -> List[Dict[str, str]]:
    """三层提取的纯文本部分：仓库直链优先，其次登录号拼接，按 URL 去重。"""
    merged: List[Dict[str, str]] = []
    seen: set = set()
    for item in extract_repo_links(*texts, limit=limit) + extract_accession_links(*texts, limit=limit):
        key = item["url"].lower()
        if key in seen:
            continue
        merged.append(item)
        seen.add(key)
        if len(merged) >= limit:
            break
    return merged


def extract_data_availability(xml_text: str, window: int = 1600) -> str:
    """从 Europe PMC 全文 XML 里切出 Data Availability 片段（含其后一小段文本）。"""
    plain = re.sub(r"<[^>]+>", " ", xml_text or "")
    plain = re.sub(r"\s+", " ", plain).strip()
    match = _DA_HEAD_RE.search(plain)
    if not match:
        return ""
    return plain[match.start() : match.start() + window]


async def _unpaywall_pdf(
    client: httpx.AsyncClient,
    doi: str,
    email: str,
    diag: Diagnostics,
    timeout: float,
) -> str:
    """Unpaywall 补全 OA PDF 地址；无 DOI / 无邮箱时返回空串。"""
    if not doi or not email:
        return ""
    with diag.track("unpaywall", "Unpaywall 全文补全", {"doi": doi, "email": email}) as rec:
        resp = await client.get(
            UNPAYWALL_API + quote(doi, safe=""), params={"email": email}, timeout=timeout
        )
        rec.status = resp.status_code
        resp.raise_for_status()
        data = resp.json()
        best = data.get("best_oa_location") or {}
        url = _clean_url(best.get("url_for_pdf") or best.get("url") or "")
        rec.returned = 1 if url else 0
        if not url:
            rec.note = "Unpaywall 无 open access 位置"
        return url


async def _europepmc_data(
    client: httpx.AsyncClient, doi: str, diag: Diagnostics, timeout: float
) -> Tuple[str, List[Dict[str, str]]]:
    """Europe PMC：拿官方全文地址 + Data Availability 文本。"""
    if not doi:
        return "", []
    official: List[Dict[str, str]] = []
    with diag.track("europepmc", "Europe PMC 关联数据", {"query": f'DOI:"{doi}"'}) as rec:
        # Europe PMC 会间歇性返回 503 "temporarily unavailable"，退避重试一次即可
        for attempt in range(2):
            resp = await client.get(
                EUROPEPMC_SEARCH,
                params={"query": f'DOI:"{doi}"', "resultType": "core", "format": "json", "pageSize": 1},
                timeout=timeout,
            )
            rec.status = resp.status_code
            rec.attempts = attempt + 1
            if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                await asyncio.sleep(1.5)
                continue
            resp.raise_for_status()
            break
        hits = ((resp.json().get("resultList") or {}).get("result")) or []
        rec.returned = len(hits)
        if not hits:
            rec.note = "Europe PMC 无该 DOI 记录"
            return "", []

        hit = hits[0]
        for item in (hit.get("fullTextUrlList") or {}).get("fullTextUrl") or []:
            url = _clean_url(item.get("url") or "")
            if not url:
                continue
            style = str(item.get("documentStyle") or "html").strip().lower()
            official.append({"label": f"Europe PMC 全文（{style}）", "url": url, "source": "europepmc"})
        pmcid = str(hit.get("pmcid") or "").strip()

    if not pmcid:
        return "", official

    try:
        with diag.track("europepmc_fulltext", "Europe PMC 全文（Data Availability）", {"pmcid": pmcid}) as rec2:
            resp2 = await client.get(EUROPEPMC_FULLTEXT.format(pmcid=pmcid), timeout=timeout)
            rec2.status = resp2.status_code
            resp2.raise_for_status()
            text = extract_data_availability(resp2.text)
            rec2.returned = 1 if text else 0
            if not text:
                rec2.note = "全文无 Data Availability 章节"
            return text, official
    except Exception as exc:  # noqa: BLE001 - 全文抓取失败只降级，不影响链接清单
        logger.warning("[europepmc_fulltext] 抓取失败：%s: %s", type(exc).__name__, exc)
        return "", official


async def fetch_paper_resources(
    candidates: Sequence[PaperCandidate],
    *,
    email: str = "",
    diag: Optional[Diagnostics] = None,
    timeout: float = 12.0,
    max_concurrency: int = 4,
) -> Dict[str, Dict[str, Any]]:
    """只对「用户勾选的那几篇」按需抓取原文与关联数据链接。

    返回 {internal_id: {"pdf_url", "landing_url", "data_links", "notes", "doi"}}。
    单篇失败/超时静默降级，原因写进 notes 与诊断记录，绝不影响其余篇。
    """
    sink = diag if diag is not None else _NULL_DIAG
    if not candidates:
        return {}

    semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))

    async with httpx.AsyncClient(follow_redirects=True, trust_env=True) as client:

        async def one(cand: PaperCandidate) -> Tuple[str, Dict[str, Any]]:
            result: Dict[str, Any] = {
                "pdf_url": _clean_url(cand.oa_pdf_url or ""),
                "landing_url": cand.landing_url or _doi_url(cand.doi),
                "data_links": [],
                "notes": [],
                "doi": cand.doi or "",
            }
            texts: List[str] = [cand.abstract or ""]
            async with semaphore:
                if cand.doi:
                    if not result["pdf_url"]:
                        try:
                            result["pdf_url"] = await _unpaywall_pdf(
                                client, cand.doi, email, sink, timeout
                            )
                        except Exception as exc:  # noqa: BLE001
                            result["notes"].append(
                                f"Unpaywall 未取到 PDF：{type(exc).__name__}"
                            )
                            logger.warning("[unpaywall] %s: %s", type(exc).__name__, exc)

                    try:
                        da_text, official = await _europepmc_data(client, cand.doi, sink, timeout)
                    except Exception as exc:  # noqa: BLE001
                        da_text, official = "", []
                        result["notes"].append(f"Europe PMC 查询失败：{type(exc).__name__}")
                        logger.warning("[europepmc] %s: %s", type(exc).__name__, exc)

                    if da_text:
                        texts.append(da_text)
                    result["data_links"].extend(official)
                    if not result["pdf_url"]:
                        for link in official:
                            if "pdf" in link["label"].lower():
                                result["pdf_url"] = link["url"]
                                break
                else:
                    result["notes"].append("无 DOI：跳过 Unpaywall / Europe PMC")

                result["data_links"].extend(extract_data_links(*texts))

            # 去重（保留先出现的官方来源）并封顶
            deduped: List[Dict[str, str]] = []
            seen: set = set()
            for link in result["data_links"]:
                key = str(link.get("url", "")).lower()
                if not key or key in seen:
                    continue
                deduped.append({"label": link.get("label", ""), "url": link["url"], "source": link.get("source", "")})
                seen.add(key)
                if len(deduped) >= 12:
                    break
            result["data_links"] = deduped
            if not deduped:
                result["notes"].append("未检测到公开数据/代码直链")
            return cand.internal_id, result

        pairs = await asyncio.gather(*(one(c) for c in candidates), return_exceptions=True)

    out: Dict[str, Dict[str, Any]] = {}
    for cand, pair in zip(candidates, pairs):
        if isinstance(pair, BaseException):
            logger.warning("[fetch_paper_resources] %s 失败：%s", cand.internal_id, pair)
            out[cand.internal_id] = {
                "pdf_url": _clean_url(cand.oa_pdf_url or ""),
                "landing_url": cand.landing_url or _doi_url(cand.doi),
                "data_links": [],
                "notes": [f"资源抓取失败：{type(pair).__name__}"],
                "doi": cand.doi or "",
            }
        else:
            out[pair[0]] = pair[1]

    # Unpaywall 补全出的 pdf_url / landing_url 写回本地库：
    # 下次同一篇命中缓存即可直接带出真实链接，无需重复请求。
    by_id = {c.internal_id: c for c in candidates}
    enriched: List[Dict[str, Any]] = []
    for iid, info in out.items():
        cand = by_id.get(iid)
        if cand is None:
            continue
        enriched.append({
            "doi": cand.doi, "title": cand.title, "year": cand.year, "journal": cand.journal,
            "authors": cand.authors, "abstract": cand.abstract, "source": cand.source,
            "cited_by_count": cand.cited_by_count,
            "landing_url": info.get("landing_url") or cand.landing_url,
            "oa_pdf_url": info.get("pdf_url") or cand.oa_pdf_url,
        })
    _persist_papers(enriched, sink, note="已回写资源链接到本地库")
    return out


# --------------------------------------------------------------------------- #
# 主题 / 大纲驱动召回（v1.2）
#
# 策略：「快源分区打 + 慢源全局补」。
# - 每个章节用自身英文短词打 OpenAlex（1~2 次/节），按 lit_preference 决定
#   排序与被引/时间窗，保证经典综述与最新实证都能出得来；
# - PubMed / S2 只在主题层级各发 1 次短词请求，注入全局共享池补漏；
# - 总请求量 ≈ 节数 × 1~2 + 2，控制在 30~45 秒内可完成。
# --------------------------------------------------------------------------- #
RECENT_WINDOW_YEARS = 3


def _section_queries(section: Any) -> List[str]:
    """一节的检索词：主查询取前 3 个短词；短词 ≥4 时再补一次，最多 2 次请求。"""
    keywords = [str(k).strip() for k in (getattr(section, "keywords", None) or []) if str(k).strip()]
    title = str(getattr(section, "title", "") or "").strip()
    if not keywords:
        return [title] if title else []
    queries = [" ".join(keywords[:3])]
    if len(keywords) >= 4:
        extra = " ".join(keywords[3:5]).strip()
        if extra and extra != queries[0]:
            queries.append(extra)
    return queries


def _outline_oa_params(
    section: Any,
    query: str,
    filters: Optional[Dict[str, object]] = None,
    per_page: int = 30,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """按 lit_preference 拼 OpenAlex 参数（纯函数，便于单测）。"""
    preference = str(getattr(section, "lit_preference", "balanced") or "balanced")
    base = dict(filters or {})
    parts = [text for text in [_oa_filter(base)] if text]

    if preference == "recent_empirical":
        anchor = today or date.today()
        cutoff = anchor - timedelta(days=365 * RECENT_WINDOW_YEARS)
        start = cutoff.year
        if base.get("year_min"):
            try:
                start = max(start, int(base["year_min"]))
            except (TypeError, ValueError):
                pass
        parts.append(f"from_publication_date:{start}-01-01")

    # 高引经典综述按被引降序，其余一律按相关度（OpenAlex 默认按相关度，
    # 但显式写出便于诊断面板核对真实请求参数）
    sort = "cited_by_count:desc" if preference == "classic_review" else "relevance_score:desc"

    params: Dict[str, Any] = {
        "search": query,
        "per-page": max(1, min(int(per_page), OA_MAX_PER_PAGE)),
        "sort": sort,
    }
    merged = ",".join(parts)
    if merged:
        params["filter"] = merged
    return params


async def _oa_search(
    client: httpx.AsyncClient,
    oa: "OpenAlexRetriever",
    params: Dict[str, Any],
    *,
    route: str,
    label: str,
    diag: Optional[Diagnostics] = None,
) -> List[PaperCandidate]:
    """OpenAlex 通用检索（分区召回用），参数由调用方完全决定。"""
    data, rec = await oa._get(client, "/works", params, diag=diag, route=route, label=label)
    out = [parse_openalex_work(w) for w in data.get("results", [])]
    rec.returned = len(out)
    return out


async def retrieve_by_outline(
    outline_plan: Any,
    *,
    email: str,
    s2_key: str = "",
    enable_s2: bool = True,
    enable_pubmed: bool = True,
    filters: Optional[Dict[str, object]] = None,
    per_section_page: int = 30,
    global_s2: int = 10,
    global_pubmed: int = 20,
    diag: Optional[Diagnostics] = None,
) -> RetrievalBundle:
    """按大纲分区召回：OpenAlex 每节 1~2 次，PubMed/S2 主题层级各 1 次。"""
    base_filters = dict(filters or {})
    sink = diag if diag is not None else Diagnostics(secrets=[s2_key])
    sections = list(getattr(outline_plan, "sections", None) or [])
    topic = str(getattr(outline_plan, "topic", "") or "").strip()
    global_keywords = [str(k).strip() for k in (getattr(outline_plan, "global_pubmed_keywords", None) or []) if str(k).strip()]
    raw_counts: Dict[str, int] = {}

    if not sections:
        sink.note("大纲章节为空：本次只做主题层级全局补漏召回。")

    async with httpx.AsyncClient(follow_redirects=True, trust_env=True) as client:
        oa = OpenAlexRetriever(email)
        s2 = S2Retriever(s2_key)

        async def one_section(section: Any) -> List[PaperCandidate]:
            collected: List[PaperCandidate] = []
            queries = _section_queries(section)
            if not queries:
                sink.note(f"章节 {getattr(section, 'section_id', '?')} 缺少检索词，已跳过 OpenAlex 分区召回。")
                return collected
            for index, query in enumerate(queries, 1):
                params = _outline_oa_params(section, query, base_filters, per_section_page)
                label = f"OpenAlex 分区 {getattr(section, 'section_id', '?')}·{str(getattr(section, 'title', ''))[:10]}"
                if index > 1:
                    label += "（补查）"
                route = f"openalex_section_{getattr(section, 'section_id', '?')}_{index}"
                try:
                    got = await _oa_search(client, oa, params, route=route, label=label, diag=sink)
                except Exception as exc:  # noqa: BLE001 - 单节失败不影响其它节
                    logger.warning("[%s] 分区召回失败：%s: %s", route, type(exc).__name__, exc)
                    got = []
                collected.extend(got)
                raw_counts[label] = len(got)
            return collected

        section_results = await asyncio.gather(
            *(one_section(section) for section in sections), return_exceptions=True
        )

        pubmed_term = build_pubmed_term(global_keywords, topic)
        s2_query = " ".join(global_keywords[:3]).strip() or topic

        async def pubmed_call() -> List[PaperCandidate]:
            if not enable_pubmed:
                sink.skip("pubmed", "PubMed 全局补漏", "侧边栏已关闭该数据源")
                return []
            if not pubmed_term:
                sink.skip("pubmed", "PubMed 全局补漏", "主题无可用英文核心词，已跳过（中文 term 命中极低）")
                return []
            sink.note(f"PubMed 全局补漏检索式：{pubmed_term}")
            return await _safe(
                "pubmed", PubMedRetriever(retmax=global_pubmed).search(client, pubmed_term, diag=sink)
            )

        async def s2_call() -> List[PaperCandidate]:
            if not enable_s2:
                sink.skip("s2_search", "Semantic Scholar 全局补漏", "侧边栏已关闭该数据源")
                return []
            if not s2_query:
                sink.skip("s2_search", "Semantic Scholar 全局补漏", "未提供可用的主题关键词")
                return []
            return await _safe("s2_search", s2.search(client, s2_query, global_s2, diag=sink))

        pm, s2_hits = await asyncio.gather(pubmed_call(), s2_call())
        raw_counts["PubMed 全局补漏"] = len(pm) if enable_pubmed else 0
        raw_counts["Semantic Scholar 全局补漏"] = len(s2_hits) if enable_s2 else 0

    per_section: List[PaperCandidate] = []
    for result in section_results:
        if isinstance(result, BaseException):
            logger.warning("[outline] 单节召回异常：%s: %s", type(result).__name__, result)
            continue
        per_section.extend(result)

    all_raw = per_section + list(pm) + list(s2_hits)
    candidates, dedup_stats = dedupe_and_filter(all_raw, base_filters)
    _persist_papers(candidates, sink)

    failed = [r for r in sink.records if not r.ok and not r.skipped]
    if failed:
        sink.note(f"有 {len(failed)} 路接口失败，已降级使用其余数据源继续分区召回。")
    sink.note(
        f"分区召回完成：{len(sections)} 节 × 1~2 次 OpenAlex + PubMed/S2 各 1 次，"
        f"原始 {len(all_raw)} 条 → 去重过滤后 {len(candidates)} 篇。"
    )

    return RetrievalBundle(
        candidates=candidates,
        raw_counts=raw_counts,
        dedup_stats=dedup_stats,
        seed=None,
        seed_openalex_id=None,
        abstract_samples=[],
        diagnostics=sink.as_list(),
        funnel=dedup_stats.get("funnel", []),
        notes=sink.notes,
    )


# --------------------------------------------------------------------------- #
# 精准查单篇（v1.6.1）：DOI / PMID / 标题直查，**全程 0 次大模型调用**
# --------------------------------------------------------------------------- #
LOOKUP_MAX_BATCH = 5
LOOKUP_MAX_LIMIT = 10
_LOOKUP_DOI_URL = re.compile(r"^https?://(?:dx\.)?doi\.org/\s*", re.I)
_LOOKUP_DOI = re.compile(r"^(?:doi\s*[:：]\s*)?(10\.\d{4,9}/\S+)$", re.I)
_LOOKUP_PMID = re.compile(r"^(?:pmid\s*[:：]?\s*)?(\d{6,9})$", re.I)
_LOOKUP_TITLE_PREFIX = re.compile(
    r"^(?:论文标题|文章标题|文献标题|论文题目|标题|题目|题名|篇名|paper\s*title|article\s*title|title)"
    r"\s*[:：]\s*", re.I)
_LOOKUP_TITLE_SUFFIX = re.compile(
    r"(?:\s*[-—–|｜]\s*|\s*[（(\[【]\s*)(?:原文链接|原文|全文|English)\s*[)）\]】]?\s*$", re.I)
_LOOKUP_NOISE = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")


def clean_lookup_title(text: Any) -> str:
    """标题归一化：剥掉 `论文标题：` 之类前缀与 ` - 原文` / `（原文）` 之类尾巴。"""
    value = _LOOKUP_TITLE_PREFIX.sub("", str(text or "").strip()).strip()
    for _ in range(2):  # 允许「论文标题：xxx（原文）」这类前后缀叠加
        stripped = _LOOKUP_TITLE_SUFFIX.sub("", value).strip()
        if stripped == value:
            break
        value = stripped
    return re.sub(r"\s+", " ", value).strip().rstrip("。.；;，,")


def parse_lookup_query(text: Any) -> Dict[str, str]:
    """把 `https://doi.org/…`、裸 DOI、`PMID:123`、纯数字 PMID、标题统一成三元组。"""
    raw = str(text or "").strip().strip("\"'“”‘’")
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw:
        return {"kind": "empty", "value": "", "raw": ""}
    matched = _LOOKUP_DOI.match(_LOOKUP_DOI_URL.sub("", raw).rstrip(".,;)]}>"))
    if matched:
        return {"kind": "doi", "value": normalize_doi(matched.group(1)), "raw": raw}
    matched = _LOOKUP_PMID.match(raw)
    if matched:
        return {"kind": "pmid", "value": matched.group(1), "raw": raw}
    title = clean_lookup_title(raw)
    return {"kind": "title", "value": re.sub(r"\s+", " ", title), "raw": raw}


def _match_tokens(text: Any) -> List[str]:
    low = unicodedata.normalize("NFKC", str(text or "")).lower()
    return [token for token in _LOOKUP_NOISE.sub(" ", low).split() if token]


def title_similarity(query: Any, candidate: Any) -> float:
    """`0.6 * SequenceMatcher + 0.4 * token_jaccard`，均基于去标点归一化标题。"""
    left, right = " ".join(_match_tokens(query)), " ".join(_match_tokens(candidate))
    if not left or not right:
        return 0.0
    ratio = SequenceMatcher(None, left, right).ratio()
    a, b = set(left.split()), set(right.split())
    jaccard = len(a & b) / float(len(a | b) or 1)
    return round(0.6 * ratio + 0.4 * jaccard, 4)


def match_label(kind: str, score: float, verified: bool = True) -> str:
    """分档标签。PMID 必须「返回文献自证 PMID」才算精确匹配，否则只算候选。"""
    if kind == "pmid":
        return "精确匹配" if verified else "无 PMID 佐证·不作精确匹配"
    if kind == "doi":
        return "精确匹配"
    if score >= 0.85:
        return "精确匹配"
    return "高相似" if score >= 0.60 else "低相似/未精确命中"


def _lookup_store(storage: Any) -> Any:
    """显式传入优先；否则只认已初始化的单例（测试不会落盘）。"""
    if storage is not None:
        return storage
    try:
        from core.storage import peek_storage

        return peek_storage()
    except Exception:  # noqa: BLE001
        return None


def _candidate_from_row(row: Dict[str, Any]) -> PaperCandidate:
    """SQLite 行 → PaperCandidate（补齐 paper_key 作为 internal_id）。"""
    from core.storage import make_paper_key

    authors: List[str] = []
    try:
        authors = [str(a) for a in json.loads(row.get("authors_json") or "[]") if str(a).strip()]
    except (TypeError, ValueError):
        authors = []
    candidate = PaperCandidate(
        title=str(row.get("title") or ""), abstract=str(row.get("abstract") or ""),
        year=row.get("year"), authors=authors, journal=(row.get("journal") or None),
        doi=normalize_doi(row.get("doi")) or None, source=str(row.get("source") or "local"),
        landing_url=str(row.get("landing_url") or ""), oa_pdf_url=(row.get("oa_pdf_url") or None),
        cited_by_count=int(row.get("cited_by_count") or 0))
    candidate.internal_id = make_paper_key(candidate)
    return candidate


def _local_lookup_rows(kind: str, value: str, store: Any, limit: int) -> List[Dict[str, Any]]:
    """本地优先：DOI 走主键精确匹配，标题走 FTS5 候选（PMID 无本地列，直接走远程）。"""
    if store is None:
        return []
    try:
        if kind == "doi":
            return list(store.get_papers([f"doi:{value}"]).values())
        if kind == "title":
            return list(store.search_local_fts(value, limit=max(limit * 3, 10)) or [])
    except Exception as exc:  # noqa: BLE001 —— 本地库只读/锁表时静默降级
        logger.warning("[storage] 精准直查本地库降级：%s", exc)
    return []


async def _lookup_openalex(client: httpx.AsyncClient, kind: str, value: str, email: str,
                           diag: Diagnostics, limit: int) -> List[PaperCandidate]:
    oa = OpenAlexRetriever(email)
    if kind == "doi":
        params = {"filter": f"doi:{value}", "per-page": 1}
        label = "OpenAlex 精准直查（DOI）"
    elif kind == "pmid":
        # 按 PMID 过滤而不是全文 search：否则 OpenAlex 会回一堆「同数字/同主题」无关文献
        params = {"filter": f"pmids:{normalize_pmid(value) or value}", "per-page": max(1, limit)}
        label = "OpenAlex 精准直查（PMID）"
    else:
        params = {"search": value, "per-page": max(1, limit)}
        label = "OpenAlex 精准直查（标题）"
    data, rec = await oa._get(client, "/works", params, diag=diag,
                              route="lookup_openalex", label=label)
    works = data.get("results") or []
    rec.returned = len(works)
    return [parse_openalex_work(work) for work in works]


async def _lookup_pubmed(client: httpx.AsyncClient, kind: str, value: str,
                         diag: Diagnostics, limit: int) -> List[PaperCandidate]:
    pmid = PubMedRetriever(retmax=max(1, limit))
    term = f"{value}[uid]" if kind == "pmid" else f"{value}[Title]"
    return await pmid.search(client, term, diag=diag)


async def _remote_lookup(kind: str, value: str, email: str, pubmed_enabled: bool,
                         diag: Diagnostics, limit: int) -> List[PaperCandidate]:
    """OpenAlex + PubMed 并发；单路失败只记诊断，另一路照常返回。"""
    tasks = []
    async with httpx.AsyncClient(follow_redirects=True) as client:
        tasks.append(_lookup_openalex(client, kind, value, email, diag, limit))
        if pubmed_enabled:
            tasks.append(_lookup_pubmed(client, kind, value, diag, limit))
        results = await asyncio.gather(*tasks, return_exceptions=True)
    out: List[PaperCandidate] = []
    for result in results:
        if isinstance(result, BaseException):
            diag.note(f"精准直查单路降级：{type(result).__name__}")
            continue
        out.extend(result)
    return out


def _lookup_diag(diag: Diagnostics, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = {"routes": diag.as_list(), "notes": list(diag.notes),
               "llm_calls": 0, "embed_calls": 0}
    payload.update(extra or {})
    return payload


def _ensure_diag(diagnostics: Optional[Union[Diagnostics, Dict[str, Any]]]) -> Diagnostics:
    """统一 diagnostics 契约：Diagnostics 原样收下；dict / None 兼容转为 Diagnostics。

    允许调用方（如 app.py）传 dict（含 notes / warnings 键）而不抛 AttributeError；
    notes / warnings 若为 str 包成 [val]，绝不按字符迭代。
    """
    if diagnostics is None:
        return Diagnostics()
    if isinstance(diagnostics, Diagnostics):
        return diagnostics
    diag = Diagnostics()
    for key in ("notes", "warnings"):
        raw = diagnostics.get(key) or []
        items = [raw] if isinstance(raw, str) else list(raw)
        for item in items:
            diag.note(str(item))
    return diag


async def lookup_paper_exact(query: str, storage: Any = None, limit: int = 5,
                             force_online: bool = False,
                             diagnostics: Optional[Union[Diagnostics, Dict[str, Any]]] = None,
                             email: str = "", pubmed_enabled: bool = True,
                             enrich_pdf: bool = True) -> Dict[str, Any]:
    """单篇精准直查：本地命中即返回，否则并发查 OpenAlex / PubMed，按相似度门禁排序。"""
    from core.storage import make_paper_key

    limit = max(1, min(int(limit or 5), LOOKUP_MAX_LIMIT))
    diag = _ensure_diag(diagnostics)
    if not diag.notes:
        diag.note("精准直查：纯规则 + 学术 API，0 次大模型调用")
    parsed = parse_lookup_query(query)
    kind, value = parsed["kind"], parsed["value"]
    if kind == "empty":
        return dict(query="", query_type="empty", normalized="", exact_hit=False, best_score=0.0,
                    candidates=[], message="请输入 DOI / PMID / 论文标题",
                    diagnostics=_lookup_diag(diag))

    store = _lookup_store(storage)
    local_rows = _local_lookup_rows(kind, value, store, limit)
    candidates: List[PaperCandidate] = [_candidate_from_row(row) for row in local_rows]
    local_best = (1.0 if kind == "doi" else
                  max((title_similarity(value, c.title) for c in candidates), default=0.0))
    used_remote = False
    if force_online or not candidates or local_best < 0.85:
        candidates.extend(await _remote_lookup(kind, value, email, pubmed_enabled, diag, limit))
        used_remote = True

    merged: Dict[str, Dict[str, Any]] = {}
    for candidate in candidates:
        key = make_paper_key(candidate) or f"title:{candidate.title}"
        if kind == "doi":
            score, verified = 1.0, True
        elif kind == "pmid":
            # 严禁无条件 1.0：只有「返回文献自证 PMID == 目标 PMID」才算精确命中。
            # 未返回 PMID / PMID 不一致的候选一律 0 分，排到有佐证的后面。
            verified = bool(value) and normalize_pmid(candidate.pmid) == value
            score = 1.0 if verified else 0.0
        else:
            score, verified = title_similarity(value, candidate.title), True
        item = dict(candidate.model_dump(), paper_key=key, match_score=score,
                    match_label=match_label(kind, score, verified), pmid_verified=verified)
        if key not in merged or score > merged[key]["match_score"]:
            merged[key] = item
    ranked = sorted(merged.values(),
                    key=lambda row: (-row["match_score"], -int(bool(row.get("pmid_verified")))))[:limit]
    best = float(ranked[0]["match_score"]) if ranked else 0.0
    if kind == "pmid":
        exact = any(bool(item.get("pmid_verified")) for item in ranked)
    else:
        exact = bool(ranked) and (kind == "doi" or best >= 0.85)
    for item in ranked:
        if kind == "doi":
            item["exact_hit"] = True
        elif kind == "pmid":
            item["exact_hit"] = bool(item.get("pmid_verified"))
        else:
            item["exact_hit"] = item["match_score"] >= 0.85

    if enrich_pdf:  # 只对缺 PDF 的 Top 2 补 Unpaywall，控制请求数
        async with httpx.AsyncClient(follow_redirects=True) as client:
            for item in ranked[:2]:
                if item.get("oa_pdf_url") or not item.get("doi"):
                    continue
                try:
                    url = await _unpaywall_pdf(client, item["doi"], email, diag, 8.0)
                except Exception:  # noqa: BLE001 —— 补链接失败不影响命中结果
                    url = ""
                if url:
                    item["oa_pdf_url"] = url

    if store is not None and ranked:  # 真实文献自动沉淀（失败只记诊断）
        try:
            store.upsert_papers([_candidate_from_row(item) for item in ranked])
        except Exception as exc:  # noqa: BLE001
            diag.note(f"精准直查入库已降级跳过（{type(exc).__name__}）")

    if exact:
        message = ""
    elif kind == "pmid":
        message = ("未找到能自证该 PMID 的文献（返回结果未提供 PMID 或 PMID 不一致），"
                   "以下仅为最接近候选，请核对")
    else:
        message = "未找到完全匹配文献，以下为最接近候选，请核对"
    return dict(query=parsed["raw"], query_type=kind, normalized=value,
                exact_hit=exact, best_score=best, candidates=ranked,
                local_hits=len(local_rows), used_remote=used_remote,
                message=message,
                diagnostics=_lookup_diag(diag, {"local_hits": len(local_rows),
                                                "used_remote": used_remote}))


async def lookup_papers_batch(queries: Sequence[str], storage: Any = None, limit: int = 3,
                              diagnostics: Optional[Union[Diagnostics, Dict[str, Any]]] = None,
                              email: str = "", pubmed_enabled: bool = True,
                              max_items: int = LOOKUP_MAX_BATCH,
                              enrich_pdf: bool = False) -> Dict[str, Any]:
    """批量直查：硬上限 5 条（超出截断并记诊断），逐条串行以免打爆上游。"""
    diag = _ensure_diag(diagnostics)
    items = [str(q).strip() for q in (queries or []) if str(q or "").strip()]
    truncated = 0
    if len(items) > int(max_items):
        truncated = len(items) - int(max_items)
        items = items[:int(max_items)]
        diag.note(f"批量直查单次上限 {max_items} 条，已截断 {truncated} 条")
    results = [await lookup_paper_exact(item, storage=storage, limit=limit, diagnostics=diag,
                                        email=email, pubmed_enabled=pubmed_enabled,
                                        enrich_pdf=enrich_pdf)
               for item in items]
    return dict(count=len(results), truncated=truncated, queries=results,
                diagnostics=_lookup_diag(diag, {"truncated": truncated}))
