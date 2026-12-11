"""本地能力层（M1）：SQLite 持久化 + FTS5 本地检索 + 0-Token LLM 缓存。

分层约定：本包是唯一允许出现 SQL 的地方；`app.py` / `retrievers.py` / `ranker.py`
只调用这里的函数。零重型依赖：仅用 Python 内置 `sqlite3`（WAL + FTS5），
不引入 ORM、不引入外部数据库服务。
"""

from .storage import (  # noqa: F401
    DEFAULT_DB_PATH,
    SCHEMA_VERSION,
    LitStorage,
    StorageError,
    get_storage,
    make_cache_key,
    make_paper_key,
    normalize_doi,
    normalize_title,
    peek_storage,
    reset_storage_singleton,
)

__all__ = [
    "DEFAULT_DB_PATH",
    "SCHEMA_VERSION",
    "LitStorage",
    "StorageError",
    "get_storage",
    "make_cache_key",
    "make_paper_key",
    "normalize_doi",
    "normalize_title",
    "peek_storage",
    "reset_storage_singleton",
]
