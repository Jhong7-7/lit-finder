"""SQLite 持久化与 0-Token 缓存层（M1 + M2 图谱边缓存）。

红线：① 零重型依赖，仅 sqlite3（WAL + FTS5）；② 单向分层，全项目只有这里出现 SQL；
③ URL 绝对隔离，落盘前擦 URL 与裸 DOI；④ 测试隔离，默认库在 data/，测试传临时路径或 :memory:。

M2 增量：新增 `oa_graph_cache`（引文图谱边缓存），`schema_version` 平滑升到 "2"。
M3 增量：新增 `paper_chunks` / `paper_chunks_fts` / `paper_tables`（全文切片与表格还原），
`schema_version` 升到 "3"；M1/M2 全部表与接口保持不变。

v1.6.1 增量：新增 `embedding_cache`（远程语义向量缓存，float32 BLOB，`schema_version` 升到 "4"）；
本地哈希向量与降级结果**永不写入**此表，避免把 fallback 当成真模型输出复用。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
import threading
import time
import uuid
from array import array
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SCHEMA_VERSION = "4"
DEFAULT_DB_PATH = "data/litfinder.db"
SECTIONS = ("abstract", "intro", "methods", "results", "discussion", "conclusion", "other")

_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.I)
_URL_RE = re.compile(r"https?://\S+")
_BARE_DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s,;)\]]+")
_DOI_TEXT_RE = re.compile(r"\bdoi:\s*10\.\d+/[^\s,;)\]]+", re.I)
_TITLE_NOISE = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")
_FTS_TOKEN = re.compile(r"[0-9A-Za-z\u4e00-\u9fff][0-9A-Za-z\u4e00-\u9fff\-_.]*")
_TS = "%Y-%m-%dT%H:%M:%SZ"

_DDL = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS papers(paper_key TEXT PRIMARY KEY, doi TEXT, title TEXT, year INTEGER,
  journal TEXT, authors_json TEXT, abstract TEXT, cited_by_count INTEGER DEFAULT 0,
  landing_url TEXT, oa_pdf_url TEXT, source TEXT, updated_at TEXT);
CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers(doi); CREATE INDEX IF NOT EXISTS idx_papers_updated ON papers(updated_at);
CREATE TABLE IF NOT EXISTS llm_cache(cache_key TEXT PRIMARY KEY, paper_key TEXT, task_type TEXT,
  model_name TEXT, payload_json TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS idx_llm_cache_paper ON llm_cache(paper_key); CREATE INDEX IF NOT EXISTS idx_llm_cache_created ON llm_cache(created_at);
CREATE TABLE IF NOT EXISTS user_feedback(paper_key TEXT NOT NULL, topic_tag TEXT NOT NULL
  DEFAULT 'global', label INTEGER NOT NULL, updated_at TEXT, PRIMARY KEY (paper_key, topic_tag));
CREATE VIRTUAL TABLE IF NOT EXISTS papers_fts USING fts5(paper_key UNINDEXED, title, abstract);
CREATE TABLE IF NOT EXISTS oa_graph_cache(oa_id TEXT PRIMARY KEY, doi TEXT, refs_json TEXT, updated_at TEXT);
CREATE INDEX IF NOT EXISTS idx_oa_graph_doi ON oa_graph_cache(doi);
CREATE TABLE IF NOT EXISTS paper_chunks(chunk_id TEXT PRIMARY KEY, paper_key TEXT, section TEXT,
  page_num INTEGER, para_idx INTEGER, coord_ref TEXT, text TEXT, updated_at TEXT);
CREATE INDEX IF NOT EXISTS idx_chunks_paper ON paper_chunks(paper_key);
CREATE VIRTUAL TABLE IF NOT EXISTS paper_chunks_fts USING fts5(
  chunk_id UNINDEXED, paper_key UNINDEXED, section UNINDEXED, text);
CREATE TABLE IF NOT EXISTS paper_tables(table_id TEXT PRIMARY KEY, paper_key TEXT, table_ref TEXT,
  page_num INTEGER, caption TEXT, markdown TEXT, csv_text TEXT, updated_at TEXT);
CREATE INDEX IF NOT EXISTS idx_tables_paper ON paper_tables(paper_key);
CREATE TABLE IF NOT EXISTS embedding_cache(embed_key TEXT PRIMARY KEY, model_name TEXT NOT NULL,
  dims INTEGER NOT NULL, vector_blob BLOB NOT NULL, updated_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_embedding_model ON embedding_cache(model_name);
"""
# 已有值优先：ON CONFLICT 右联的裸列名是「库里旧值」，excluded 是「本次新值」。
_UPSERT = """
INSERT INTO papers(paper_key, doi, title, year, journal, authors_json, abstract,
  cited_by_count, landing_url, oa_pdf_url, source, updated_at)
VALUES(:paper_key, :doi, :title, :year, :journal, :authors_json, :abstract,
  :cited_by_count, :landing_url, :oa_pdf_url, :source, :updated_at)
ON CONFLICT(paper_key) DO UPDATE SET
  doi = COALESCE(NULLIF(excluded.doi, ''), doi), title = COALESCE(NULLIF(excluded.title, ''), title),
  year = COALESCE(excluded.year, year), journal = COALESCE(NULLIF(excluded.journal, ''), journal),
  authors_json = CASE WHEN excluded.authors_json IN ('', '[]') THEN authors_json
    ELSE excluded.authors_json END, abstract = COALESCE(NULLIF(excluded.abstract, ''), abstract),
  cited_by_count = MAX(COALESCE(cited_by_count, 0), COALESCE(excluded.cited_by_count, 0)),
  landing_url = COALESCE(NULLIF(excluded.landing_url, ''), landing_url),
  oa_pdf_url = COALESCE(NULLIF(excluded.oa_pdf_url, ''), oa_pdf_url),
  source = COALESCE(NULLIF(excluded.source, ''), source), updated_at = excluded.updated_at
"""


class StorageError(RuntimeError):
    """存储层异常（只读 / 锁表 / 磁盘满），调用方应降级而非中断主流程。"""


def _get(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def normalize_doi(doi: Any) -> str:
    text = _DOI_PREFIX.sub("", str(doi or "").strip()).strip().lower()
    return "" if text in ("", "none", "null") else text


def normalize_title(title: Any) -> str:
    return _TITLE_NOISE.sub("", str(title or "").lower())


def make_paper_key(paper: Any) -> str:
    doi = normalize_doi(_get(paper, "doi"))
    if doi:
        return f"doi:{doi}"
    title = normalize_title(_get(paper, "title"))
    return f"title:{title}|{_get(paper, 'year') or ''}" if title else ""


def make_cache_key(task_type: str, paper_key: str, context_obj: Optional[dict],
                   model_name: str, temperature: float = 0.0) -> str:
    blob = json.dumps({"task": str(task_type), "paper": str(paper_key),
                       "context": context_obj or {}, "model": str(model_name),
                       "temperature": round(float(temperature or 0.0), 4)},
                      sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def make_embed_key(model_name: Any, text: Any) -> str:
    """向量缓存键 = SHA-256(`model_name` + "::" + 归一化文本)。

    归一化只做「去首尾空白 + 折叠连续空白」，不做小写或标点剥离 ——
    语义模型的输入大小写可能影响向量，过度归一会让不同文本共享同一向量。
    """
    norm = re.sub(r"\s+", " ", str(text or "").strip())
    return hashlib.sha256(f"{str(model_name or '')}::{norm}".encode("utf-8")).hexdigest()


def _scrub(text: Any) -> str:
    """擦除 URL、`doi:` 前缀写法与裸 DOI；宁可多擦一句，也不让标识符进缓存。"""
    cleaned = _DOI_TEXT_RE.sub("[DOI 已移除]", _URL_RE.sub("[链接已移除]", str(text)))
    return _BARE_DOI_RE.sub("[DOI 已移除]", cleaned)


def _scrub_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return _scrub(obj)
    if isinstance(obj, list):
        return [_scrub_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _scrub_obj(v) for k, v in obj.items()}
    return obj


def _fts_terms(query: str, limit: int = 6) -> List[str]:
    # 只保留字母/数字/汉字词元，天然规避 `- ( ) : " *` 等 FTS5 语法符号
    terms: List[str] = []
    for raw in _FTS_TOKEN.findall(str(query or "")):
        token = raw.strip("-._")
        if len(token) >= 2 and token not in terms:
            terms.append(token)
        if len(terms) >= limit:
            break
    return terms


def _like_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _normalize_section(section: Any) -> str:
    """章节收敛到固定枚举；脏值一律落 `other`，避免前端出现野生标签。"""
    value = str(section or "").strip().lower()
    return value if value in SECTIONS else "other"


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    data, text = dict(row), str(dict(row).get("abstract") or "")
    try:
        data["authors"] = json.loads(data.get("authors_json") or "[]")
    except json.JSONDecodeError:
        data["authors"] = []
    data["snippet"] = text[:180] + ("…" if len(text) > 180 else "")
    return data


class LitStorage:

    def __init__(self, db_path: Optional[str] = None) -> None:
        raw = (db_path or os.getenv("LITFINDER_DB_PATH", "") or DEFAULT_DB_PATH).strip()
        self.db_path = raw or DEFAULT_DB_PATH
        self._lock, self._closed = threading.RLock(), False
        if self.db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        try:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10.0)
            self._conn.row_factory = sqlite3.Row
            for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "busy_timeout=5000"):
                self._conn.execute(f"PRAGMA {pragma}")
            self._init_schema()
        except sqlite3.Error as exc:
            raise StorageError(f"本地库初始化失败（{self.db_path}）：{exc}") from exc

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_DDL)
            self._conn.execute("INSERT INTO meta(key, value) VALUES('schema_version', ?)"
                               " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                               (SCHEMA_VERSION,))
            self._conn.commit()  # 建表 + 版本戳入库

    def close(self) -> None:
        with self._lock:
            self._closed = True
            try:
                self._conn.close()
            except sqlite3.Error:
                pass  # 重复 close 直接忽略

    def upsert_papers(self, papers: Sequence[Any]) -> int:
        """批量幂等写入并同步 FTS；空值不覆盖已有值（尤其 oa_pdf_url）。"""
        rows = []
        for paper in papers or []:
            key = make_paper_key(paper)
            if not key:
                continue
            rows.append({"paper_key": key, "doi": normalize_doi(_get(paper, "doi")),
                         "title": str(_get(paper, "title") or "").strip(),
                         "year": _get(paper, "year"),
                         "journal": str(_get(paper, "journal") or "").strip(),
                         "authors_json": json.dumps(
                             [str(a) for a in (_get(paper, "authors") or [])], ensure_ascii=False),
                         "abstract": str(_get(paper, "abstract") or ""),
                         "cited_by_count": int(_get(paper, "cited_by_count") or 0),
                         "landing_url": str(_get(paper, "landing_url") or ""),
                         "oa_pdf_url": str(_get(paper, "oa_pdf_url") or ""),
                         "source": str(_get(paper, "source") or ""), "updated_at": time.strftime(_TS, time.gmtime())})
        if not rows:
            return 0
        with self._lock:
            try:
                self._conn.executemany(_UPSERT, rows)
                # 同批可能出现同一 paper_key 两次（DOI 写法不同），FTS 必须按「库内最终值」建索引
                for key in dict.fromkeys(row["paper_key"] for row in rows):
                    final = self._conn.execute(
                        "SELECT title, abstract FROM papers WHERE paper_key = ?", (key,)).fetchone()
                    self._conn.execute("DELETE FROM papers_fts WHERE paper_key = ?", (key,))
                    if final and (final["title"] or final["abstract"]):
                        self._conn.execute("INSERT INTO papers_fts(paper_key, title, abstract)"
                                           " VALUES(?, ?, ?)",
                                           (key, final["title"], final["abstract"]))
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise StorageError(f"写入 papers 失败：{exc}") from exc
        return len(rows)

    def search_local_fts(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        """0-API 本地检索；特殊符号不会抛 FTS5 语法异常（空结果先 AND 再 OR，最后 LIKE）。"""
        terms = _fts_terms(query)
        limit = max(1, min(int(limit or 20), 100))
        with self._lock:
            for join in (" AND ", " OR "):
                try:
                    cur = self._conn.execute(
                        "SELECT p.* FROM papers_fts JOIN papers p"
                        " ON p.paper_key = papers_fts.paper_key"
                        " WHERE papers_fts MATCH ? ORDER BY bm25(papers_fts) LIMIT ?",
                        (join.join(f'"{t}"' for t in terms), limit)) if terms else None
                    found = [_row_to_dict(r) for r in cur.fetchall()] if cur else []
                except sqlite3.Error:
                    break  # 分词/语法异常 → 直接落 LIKE 兜底
                if found:
                    return found
            like = f"%{_like_escape(str(query or '').strip())}%"
            cur = self._conn.execute(
                "SELECT * FROM papers WHERE title LIKE ? ESCAPE '\\'"
                " OR abstract LIKE ? ESCAPE '\\' ORDER BY cited_by_count DESC LIMIT ?",
                (like, like, limit))
            return [_row_to_dict(r) for r in cur.fetchall()]

    def get_llm_cache_batch(self, cache_keys: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        keys = [str(k) for k in cache_keys or [] if k]
        hits: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            for start in range(0, len(keys), 400):
                chunk = keys[start:start + 400]
                marks = ",".join("?" * len(chunk))
                for row in self._conn.execute(
                        f"SELECT * FROM llm_cache WHERE cache_key IN ({marks})", chunk).fetchall():
                    try:
                        payload = json.loads(row["payload_json"] or "{}")
                    except json.JSONDecodeError:
                        continue
                    hits[row["cache_key"]] = {"payload": payload, "paper_key": row["paper_key"],
                                              "task_type": row["task_type"],
                                              "model_name": row["model_name"], "created_at": row["created_at"]}
        return hits

    def set_llm_cache_batch(self, records: Sequence[Dict[str, Any]]) -> int:
        """写缓存；payload 落盘前统一擦除 URL 与裸 DOI（红线 ③）。"""
        rows = []
        for record in records or []:
            key = str(record.get("cache_key") or "")
            if not key or record.get("payload") is None:
                continue
            rows.append((key, str(record.get("paper_key") or ""),
                         str(record.get("task_type") or ""), str(record.get("model_name") or ""),
                         json.dumps(_scrub_obj(record["payload"]), ensure_ascii=False),
                         str(record.get("created_at") or time.strftime(_TS, time.gmtime()))))
        if not rows:
            return 0
        with self._lock:
            try:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO llm_cache(cache_key, paper_key, task_type,"
                    " model_name, payload_json, created_at) VALUES(?, ?, ?, ?, ?, ?)", rows)
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise StorageError(f"写入 llm_cache 失败：{exc}") from exc
        return len(rows)

    def clear_llm_cache(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM llm_cache")
            self._conn.commit()
            return int(cur.rowcount or 0)

    def purge_expired_cache(self, ttl_days: int = 90) -> int:
        cutoff = time.strftime(_TS, time.gmtime(time.time() - max(0, int(ttl_days)) * 86400))
        with self._lock:
            cur = self._conn.execute("DELETE FROM llm_cache WHERE created_at < ?", (cutoff,))
            self._conn.commit()
            return int(cur.rowcount or 0)

    # ------------------------------------------------------------------ #
    # 语义向量缓存（v1.6.1）：float32 BLOB，比 JSON 省 4~5 倍空间
    # ------------------------------------------------------------------ #
    def get_embeddings_batch(self, embed_keys: Sequence[str]) -> Dict[str, List[float]]:
        """按缓存键批量取向量；损坏/截断的 BLOB 直接跳过（当作未命中，下次重算）。"""
        keys = [str(k).strip() for k in embed_keys or [] if str(k).strip()]
        if not keys:
            return {}
        out: Dict[str, List[float]] = {}
        with self._lock:
            for start in range(0, len(keys), 300):
                chunk = keys[start:start + 300]
                marks = ",".join("?" * len(chunk))
                for row in self._conn.execute(
                        f"SELECT embed_key, vector_blob FROM embedding_cache WHERE embed_key IN ({marks})",
                        chunk):
                    blob = row["vector_blob"] or b""
                    if not blob or len(blob) % 4:  # 4 字节 = 一个 float32
                        continue
                    vec = array("f")
                    vec.frombytes(blob)
                    out[str(row["embed_key"])] = [float(x) for x in vec]
        return out

    def upsert_embeddings_batch(self, items: Sequence[Dict[str, Any]]) -> int:
        """批量写向量（幂等）；非有限浮点直接丢弃，绝不把 NaN/Inf 落盘。"""
        rows = []
        now = time.strftime(_TS, time.gmtime())
        for item in items or []:
            key = str(item.get("embed_key") or "").strip()
            vector = item.get("vector") or []
            if not key or not vector:
                continue
            floats = [float(x) for x in vector]
            if any(not math.isfinite(x) for x in floats):
                continue
            blob = array("f", floats)
            rows.append((key, str(item.get("model_name") or ""), len(blob), blob.tobytes(), now))
        if not rows:
            return 0
        with self._lock:
            try:
                self._conn.executemany(
                    "INSERT INTO embedding_cache(embed_key, model_name, dims, vector_blob, updated_at)"
                    " VALUES(?, ?, ?, ?, ?) ON CONFLICT(embed_key) DO UPDATE SET"
                    " model_name = excluded.model_name, dims = excluded.dims,"
                    " vector_blob = excluded.vector_blob, updated_at = excluded.updated_at", rows)
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise StorageError(f"写入 embedding_cache 失败：{exc}") from exc
        return len(rows)

    def clear_embedding_cache(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM embedding_cache")
            self._conn.commit()
            return int(cur.rowcount or 0)

    def clear_all_caches(self) -> Dict[str, int]:
        """清理按钮用：只清两类缓存，保留 papers / papers_fts / user_feedback。"""
        return {"llm_cache": self.clear_llm_cache(),
                "embedding_cache": self.clear_embedding_cache()}


    # ------------------------------------------------------------------ #
    # 引文图谱边缓存（M2）：同一批种子重复滚雪球时直接复用已拉取的引文边
    # ------------------------------------------------------------------ #
    def get_oa_graph_rows(self, keys: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """按 OpenAlex ID 或归一化 DOI 批量取图谱边，返回 {输入键: {oa_id, doi, refs}}。

        命中结果同时以 oa_id 与 doi 两种键回填，调用方按自己手里的键取值即可。
        """
        wanted = [str(k).strip() for k in keys or [] if str(k).strip()]
        if not wanted:
            return {}
        ids = [k for k in wanted if k.upper().startswith("W")]
        dois = [normalize_doi(k) for k in wanted if not k.upper().startswith("W")]
        found: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            select = "SELECT oa_id, doi, refs_json FROM oa_graph_cache WHERE "
            for column, values in (("oa_id", ids), ("doi", [d for d in dois if d])):
                for start in range(0, len(values), 300):
                    chunk = values[start:start + 300]
                    marks = ",".join("?" * len(chunk))
                    for row in self._conn.execute(select + f"{column} IN ({marks})", chunk):
                        try:
                            refs = json.loads(row["refs_json"] or "[]")
                        except json.JSONDecodeError:
                            refs = []
                        if not isinstance(refs, list):
                            refs = []
                        record = {"oa_id": str(row["oa_id"] or ""),
                                  "doi": normalize_doi(row["doi"]),
                                  "refs": [str(r) for r in refs if r]}
                        found[record["oa_id"]] = record
                        if record["doi"]:
                            found[record["doi"]] = record
        # 按「调用方手里的键」回填：原始写法（含 URL 前缀/大小写）也能取到同一条边
        hits: Dict[str, Dict[str, Any]] = {}
        for key in dict.fromkeys(wanted):
            record = found.get(key) or found.get(normalize_doi(key))
            if record:
                hits[key] = record
        return hits

    def get_oa_refs_batch(self, oa_ids: Sequence[str]) -> Dict[str, List[str]]:
        """{键: referenced_works 列表}；键可以是 OpenAlex ID，也可以是归一化 DOI。"""
        return {k: list(v["refs"]) for k, v in self.get_oa_graph_rows(oa_ids).items()}

    def set_oa_refs_batch(self, records: Sequence[Dict[str, Any]]) -> int:
        """批量写图谱边（幂等 upsert）；空引用列表不覆盖已有边，避免抖动丢数据。"""
        rows = []
        now = time.strftime(_TS, time.gmtime())
        for record in records or []:
            oa_id = str(record.get("oa_id") or "").strip()
            if not oa_id:
                continue
            refs = record.get("refs")
            if refs is None:
                refs = record.get("referenced_works") or []
            rows.append((oa_id, normalize_doi(record.get("doi")),
                         json.dumps([str(r) for r in refs if r], ensure_ascii=False), now))
        if not rows:
            return 0
        with self._lock:
            try:
                self._conn.executemany(
                    "INSERT INTO oa_graph_cache(oa_id, doi, refs_json, updated_at)"
                    " VALUES(?, ?, ?, ?) ON CONFLICT(oa_id) DO UPDATE SET"
                    " doi = COALESCE(NULLIF(excluded.doi, ''), doi),"
                    " refs_json = CASE WHEN excluded.refs_json IN ('', '[]') THEN refs_json"
                    " ELSE excluded.refs_json END, updated_at = excluded.updated_at", rows)
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise StorageError(f"写入 oa_graph_cache 失败：{exc}") from exc
        return len(rows)

    # ------------------------------------------------------------------ #
    # 全文切片与表格（M3）：句级坐标 p4#2 / T1 是溯源唯一凭据
    # ------------------------------------------------------------------ #
    def upsert_paper_fulltext(self, paper_key: str, chunks: Sequence[Dict[str, Any]],
                              tables: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        """原子替换该篇的旧切片与旧表格，并同步 `paper_chunks_fts`。

        同一篇重解析（force=True）时旧坐标整批作废，避免同一 `p4#2` 指向两段不同原文。
        """
        key = str(paper_key or "").strip()
        if not key:
            return {"chunks": 0, "tables": 0}
        now = time.strftime(_TS, time.gmtime())
        chunk_rows, table_rows = [], []
        for chunk in chunks or []:
            coord = str(chunk.get("coord_ref") or "").strip()
            text = str(chunk.get("text") or "").strip()
            if not coord or not text:
                continue
            chunk_rows.append((str(chunk.get("chunk_id") or f"{key}::{coord}"), key,
                               _normalize_section(chunk.get("section")),
                               int(chunk.get("page_num") or 0), int(chunk.get("para_idx") or 0),
                               coord, text, now))
        for table in tables or []:
            ref = str(table.get("table_ref") or "").strip()
            if not ref:
                continue
            table_rows.append((str(table.get("table_id") or f"{key}::{ref}"), key, ref,
                               int(table.get("page_num") or 0), str(table.get("caption") or ""),
                               str(table.get("markdown") or ""), str(table.get("csv_text") or ""),
                               now))
        with self._lock:
            try:
                self._conn.execute("DELETE FROM paper_chunks WHERE paper_key = ?", (key,))
                self._conn.execute("DELETE FROM paper_chunks_fts WHERE paper_key = ?", (key,))
                self._conn.execute("DELETE FROM paper_tables WHERE paper_key = ?", (key,))
                if chunk_rows:
                    self._conn.executemany(
                        "INSERT OR REPLACE INTO paper_chunks(chunk_id, paper_key, section, page_num,"
                        " para_idx, coord_ref, text, updated_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                        chunk_rows)
                    self._conn.executemany(
                        "INSERT INTO paper_chunks_fts(chunk_id, paper_key, section, text)"
                        " VALUES(?, ?, ?, ?)",
                        [(r[0], r[1], r[2], r[6]) for r in chunk_rows])
                if table_rows:
                    self._conn.executemany(
                        "INSERT OR REPLACE INTO paper_tables(table_id, paper_key, table_ref, page_num,"
                        " caption, markdown, csv_text, updated_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                        table_rows)
                self._conn.commit()
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise StorageError(f"写入全文切片失败：{exc}") from exc
        return {"chunks": len(chunk_rows), "tables": len(table_rows)}

    def has_fulltext(self, paper_key: str) -> bool:
        key = str(paper_key or "").strip()
        if not key:
            return False
        with self._lock:
            return bool(self._scalar_params(
                "SELECT COUNT(*) FROM paper_chunks WHERE paper_key = ?", (key,)))

    def get_paper_chunks(self, paper_key: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM paper_chunks WHERE paper_key = ? ORDER BY page_num, para_idx",
                (str(paper_key or ""),)).fetchall()
        return [dict(row) for row in rows]

    def get_paper_tables(self, paper_key: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM paper_tables WHERE paper_key = ? ORDER BY page_num, table_ref",
                (str(paper_key or ""),)).fetchall()
        return [dict(row) for row in rows]

    def get_evidence_by_ref(self, paper_key: str, ref: str) -> Optional[Dict[str, Any]]:
        """按坐标回查原文：`p4#2` 段落 / `T1` 表格 / `abstract#1` 摘要。

        这是「防模型编造页码」的唯一裁决口：查不到就返回 None，调用方必须清空引用。
        """
        key, ref = str(paper_key or "").strip(), str(ref or "").strip()
        if not key or not ref:
            return None
        with self._lock:
            if ref.upper().startswith("T"):
                row = self._conn.execute(
                    "SELECT * FROM paper_tables WHERE paper_key = ? AND table_ref = ?",
                    (key, ref)).fetchone()
                if row:
                    data = dict(row)
                    return {"kind": "table", "ref": ref, "text": data.get("markdown") or "",
                            "markdown": data.get("markdown") or "", "csv_text": data.get("csv_text") or "",
                            "caption": data.get("caption") or "", "section": "table",
                            "page_num": int(data.get("page_num") or 0)}
                return None
            if ref == "abstract#1":
                row = self._conn.execute(
                    "SELECT abstract FROM papers WHERE paper_key = ?", (key,)).fetchone()
                text = str(row["abstract"] or "") if row else ""
                return ({"kind": "abstract", "ref": ref, "text": text, "section": "abstract",
                         "page_num": 1} if text else None)
            row = self._conn.execute(
                "SELECT * FROM paper_chunks WHERE paper_key = ? AND coord_ref = ?"
                " ORDER BY page_num LIMIT 1", (key, ref)).fetchone()
            if not row:
                return None
            data = dict(row)
            return {"kind": "chunk", "ref": ref, "text": data.get("text") or "",
                    "section": data.get("section") or "other",
                    "page_num": int(data.get("page_num") or 0)}

    def search_paper_chunks_fts(self, paper_key: str, query: str,
                                limit: int = 8) -> List[Dict[str, Any]]:
        """单篇切片检索：特殊符号不抛 FTS5 语法异常，空结果自动回落 LIKE。"""
        key, terms = str(paper_key or "").strip(), _fts_terms(query)
        if not key or not str(query or "").strip():
            return []
        limit = max(1, min(int(limit or 8), 50))
        with self._lock:
            for join in (" AND ", " OR "):
                if not terms:
                    break
                try:
                    rows = self._conn.execute(
                        "SELECT c.chunk_id, c.section, c.coord_ref, c.page_num, c.text,"
                        " bm25(paper_chunks_fts) AS score FROM paper_chunks_fts"
                        " JOIN paper_chunks c ON c.chunk_id = paper_chunks_fts.chunk_id"
                        " WHERE paper_chunks_fts MATCH ? AND paper_chunks_fts.paper_key = ?"
                        " ORDER BY score LIMIT ?",
                        (join.join(f'"{t}"' for t in terms), key, limit)).fetchall()
                except sqlite3.Error:
                    break  # 语法/分词异常 → LIKE 兜底
                if rows:
                    return [dict(row) for row in rows]
            like = f"%{_like_escape(str(query or '').strip())}%"
            rows = self._conn.execute(
                "SELECT chunk_id, section, coord_ref, page_num, text, 0.0 AS score FROM paper_chunks"
                " WHERE paper_key = ? AND text LIKE ? ESCAPE '\\' ORDER BY page_num, para_idx LIMIT ?",
                (key, like, limit)).fetchall()
            return [dict(row) for row in rows]

    def get_papers(self, paper_keys: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """按 paper_key 批量取文献元数据（M3 深度抽表需要 oa_pdf_url / abstract）。"""
        keys = [str(k) for k in paper_keys or [] if str(k).strip()]
        found: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            for start in range(0, len(keys), 400):
                chunk = keys[start:start + 400]
                marks = ",".join("?" * len(chunk))
                for row in self._conn.execute(
                        f"SELECT * FROM papers WHERE paper_key IN ({marks})", chunk).fetchall():
                    found[row["paper_key"]] = _row_to_dict(row)
        return found

    def set_feedback(self, paper_key: str, label: int, topic_tag: str = "global") -> None:
        key, tag = str(paper_key or ""), str(topic_tag or "global").strip() or "global"
        if not key:
            return
        with self._lock:
            if int(label) == 0:  # 0 = 取消标记
                self._conn.execute("DELETE FROM user_feedback WHERE paper_key = ? AND topic_tag = ?",
                                   (key, tag))
            else:
                self._conn.execute(
                    "INSERT INTO user_feedback(paper_key, topic_tag, label, updated_at)"
                    " VALUES(?, ?, ?, ?) ON CONFLICT(paper_key, topic_tag) DO UPDATE SET"
                    " label = excluded.label, updated_at = excluded.updated_at",
                    (key, tag, 1 if int(label) > 0 else -1, time.strftime(_TS, time.gmtime())))
            self._conn.commit()

    def get_all_feedback(self, topic_tag: Optional[str] = None) -> Dict[str, int]:
        sql, args = ("SELECT paper_key, label FROM user_feedback", ())
        if topic_tag:
            sql, args = (sql + " WHERE topic_tag = ?", (topic_tag,))
        with self._lock:
            return {r["paper_key"]: int(r["label"]) for r in self._conn.execute(sql, args).fetchall()}

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            papers = self._scalar("SELECT COUNT(*) FROM papers")
            cached = self._scalar("SELECT COUNT(*) FROM llm_cache")
            accepted = self._scalar("SELECT COUNT(*) FROM user_feedback WHERE label > 0")
            rejected = self._scalar("SELECT COUNT(*) FROM user_feedback WHERE label < 0")
            size = round(self._scalar("PRAGMA page_count") * self._scalar("PRAGMA page_size") / 1024, 1)
            if self.db_path != ":memory:":
                size = 0.0
                for suffix in ("", "-wal", "-shm"):
                    try:
                        size += os.path.getsize(self.db_path + suffix)
                    except OSError:
                        continue
                size = round(size / 1024, 1)
            return {"papers_count": papers, "llm_cache_count": cached, "liked_count": accepted,
                    "disliked_count": rejected, "db_size_kb": size,
                    "oa_graph_count": self._scalar("SELECT COUNT(*) FROM oa_graph_cache"),
                    "embedding_cache_count": self._scalar("SELECT COUNT(*) FROM embedding_cache"),
                    "fulltext_papers_count": self._scalar(
                        "SELECT COUNT(DISTINCT paper_key) FROM paper_chunks"),
                    "tables_count": self._scalar("SELECT COUNT(*) FROM paper_tables"),
                    "schema_version": SCHEMA_VERSION, "db_path": self.db_path}

    def _scalar(self, sql: str) -> int:
        row = self._conn.execute(sql).fetchone()
        return int(row[0]) if row else 0  # 空表返回 0

    def _scalar_params(self, sql: str, args: Sequence[Any]) -> int:
        row = self._conn.execute(sql, args).fetchone()
        return int(row[0]) if row else 0


_SINGLETON: Optional[LitStorage] = None
_SINGLETON_LOCK = threading.Lock()


def get_storage(db_path: Optional[str] = None) -> LitStorage:
    """进程级单例；传入路径（含 :memory:）时不走单例，便于测试隔离。"""
    global _SINGLETON
    if db_path is not None:
        return LitStorage(db_path)
    with _SINGLETON_LOCK:
        if _SINGLETON is None or _SINGLETON._closed:
            _SINGLETON = LitStorage()
        return _SINGLETON


def peek_storage() -> Optional[LitStorage]:
    """只返回「上层已初始化」的单例，绝不建库 —— 测试与冷启动都不会落盘。"""
    store = _SINGLETON
    return None if store is None or store._closed else store


def reset_storage_singleton() -> None:
    """测试用：丢弃单例（下次 get_storage() 重新打开）。"""
    global _SINGLETON
    with _SINGLETON_LOCK:
        if _SINGLETON is not None:
            _SINGLETON.close()
        _SINGLETON = None


# --------------------------------------------------------------------------- #
# v2.0 Phase A：多访客会话隔离（每会话独立临时 SQLite，默认系统临时目录）
# --------------------------------------------------------------------------- #
def get_session_db_path(session_id: str, base_dir: Optional[Path] = None) -> Path:
    """把一个会话映射到独立临时库：<base>/litfinder_sessions/<安全化 sid>.db。

    sid 只保留字母数字与 -_（最长 64 位），非法输入回落随机 sid 防碰撞；
    仅生成路径，不建库不写盘（目录惰性创建在 cleanup / 上层打开时进行）。
    """
    sid = re.sub(r"[^0-9A-Za-z_-]", "", str(session_id or "").strip())[:64]
    if not sid:
        sid = uuid.uuid4().hex[:16]
    base = Path(base_dir) if base_dir else Path(tempfile.gettempdir()) / "litfinder_sessions"
    return base / f"{sid}.db"


def cleanup_stale_session_dbs(max_age_seconds: int = 7200,
                              base_dir: Optional[Path] = None) -> int:
    """清理超时未修改的会话库（.db / -wal / -shm），返回删除文件数。"""
    base = Path(base_dir) if base_dir else Path(tempfile.gettempdir()) / "litfinder_sessions"
    if not base.exists():
        return 0
    now = time.time()
    removed = 0
    try:
        candidates = list(base.iterdir())
    except OSError:
        return 0
    for item in candidates:
        if not item.is_file():
            continue
        if not (item.name.endswith(".db") or item.name.endswith("-wal")
                or item.name.endswith("-shm")):
            continue
        try:
            if now - item.stat().st_mtime > max_age_seconds:
                item.unlink()
                removed += 1
        except OSError:
            pass  # 被占用 / 权限不足：跳过，不影响其他文件
    return removed
