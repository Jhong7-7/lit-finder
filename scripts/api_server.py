"""对外出口 1：FastAPI 服务（默认 127.0.0.1:8502）。

设计原则
--------
- **主逻辑零复制**：本文件只做「参数适配 + 结果序列化」，检索、粗排、精排、
  分区配文献、引文导出全部调用 `retrievers.py` / `ranker.py` / `exporters.py`，
  与 Streamlit 页面走的是同一条链路。
- **URL 红线不变**：真实地址（DOI 落地页、OA PDF）只从 `PaperCandidate` 经
  `backfill_urls` 回填进结果行，模型全程看不到；本文件也从不把 URL 塞进 prompt。
- **鉴权**：`LITFINDER_API_TOKEN` 非空时校验 `Authorization: Bearer <token>`；
  留空则只允许本机调用（127.0.0.1 / ::1），避免误暴露到局域网。

启动：
    python api_server.py                 # 127.0.0.1:8502
    LITFINDER_API_TOKEN=xxx python api_server.py
"""

from __future__ import annotations

import hmac
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent.parent  # 仓库根（脚本已移入 scripts/）
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
load_dotenv(BASE / ".env")

from fastapi import Depends, FastAPI, HTTPException, Request  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from core.config_manager import (  # noqa: E402
    ConfigManager,
    EngineConfig,
    apply_patch,
    describe_bounds,
    format_diff,
    nl_to_config_patch,
)
from core.diagnostics import build_diagnosis  # noqa: E402
from core import graph as citation_graph  # noqa: E402  模块级引用：便于单测注入替身
from core.analyzer import analyze_consensus_and_conflicts, check_draft_citations  # noqa: E402
from core.storage import StorageError, get_storage, make_paper_key, normalize_doi  # noqa: E402
from core.exporters import reference_list, snowball_caption  # noqa: E402
from core.ranker import (  # noqa: E402
    Embedder,
    LLMClient,
    MockLLMClient,
    backfill_urls,
    coarse_rank,
    deep_extract_with_provenance,
    fine_rank_incremental,
    generate_topic_outline,
    rank_and_assign_sections,
)
from core.retrievers import (  # noqa: E402
    Diagnostics,
    lookup_paper_exact,
    lookup_papers_batch,
    mask_secrets,
    retrieve_all,
    retrieve_by_outline,
)
from core.schemas import OutlineSection, TopicOutlinePlan  # noqa: E402

logger = logging.getLogger("lit-finder.api")

API_VERSION = "1.7"

# 配置落盘文件与 Streamlit 共用：改动一次，两边下次启动都拿到同一份非敏感配置
CONFIG_FILE = BASE / "engine_config.json"
_PERSIST = os.getenv("LITFINDER_CONFIG_PERSIST", "1") != "0"
manager = ConfigManager(persist_path=CONFIG_FILE if _PERSIST else None)

LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient", ""}


# --------------------------------------------------------------------------- #
# 运行环境（与 app.py 的 read_config 保持同一套键名）
# --------------------------------------------------------------------------- #
def read_env() -> Dict[str, object]:
    emb_cfg_model = str(getattr(manager.config, "embedding_model", "") or "").strip()
    emb_cfg_base = str(getattr(manager.config, "embedding_api_base", "") or "").strip().rstrip("/")
    return {
        "llm_key": os.getenv("LLM_API_KEY", "").strip(),
        "llm_base": os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip(),
        "llm_model": os.getenv("LLM_MODEL", "deepseek-chat").strip(),
        "structured": os.getenv("LLM_STRUCTURED_MODE", "json_object").strip(),
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0") or "0"),
        "emb_model": (emb_cfg_model or os.getenv("EMBEDDING_MODEL", "local-hash-v1")).strip(),
        "emb_base": (emb_cfg_base or os.getenv("EMBEDDING_API_BASE", "")
                     or os.getenv("EMBEDDING_BASE_URL", "")).strip().rstrip("/"),
        "emb_key": (os.getenv("EMBEDDING_API_KEY", "") or os.getenv("LLM_API_KEY", "")).strip(),
        "emb_force": os.getenv("EMBEDDING_FORCE_LOCAL", "0") == "1",
        "email": os.getenv("OPENALEX_EMAIL", "anonymous@example.com").strip(),
        "s2_key": os.getenv("S2_API_KEY", "").strip(),
    }


def make_llm(cfg: Dict[str, object]):
    if cfg["llm_key"]:
        return LLMClient(
            api_key=str(cfg["llm_key"]),
            base_url=str(cfg["llm_base"]),
            model=str(cfg["llm_model"]),
            structured_mode=str(cfg["structured"]),
            temperature=float(cfg["temperature"]),
        )
    return MockLLMClient()


def make_embedder(cfg: Dict[str, object]) -> Embedder:
    try:
        store = get_storage()
    except Exception:  # noqa: BLE001 - 库不可用时 Embedder 自动退化为无缓存模式
        store = None
    return Embedder(
        model=str(cfg["emb_model"]),
        api_key=str(cfg["emb_key"]),
        base_url=str(cfg["emb_base"]),
        force_local=bool(cfg["emb_force"]),
        storage=store,
    )


def secret_list(cfg: Dict[str, object]) -> List[str]:
    return [str(cfg.get(k) or "") for k in ("llm_key", "s2_key", "emb_key")]


# --------------------------------------------------------------------------- #
# 鉴权
# --------------------------------------------------------------------------- #
async def require_auth(request: Request) -> None:
    token = os.getenv("LITFINDER_API_TOKEN", "").strip()
    if token:
        header = str(request.headers.get("authorization") or "").strip()
        if not hmac.compare_digest(header, f"Bearer {token}"):
            raise HTTPException(
                status_code=401,
                detail="未授权：请在 Authorization 头里携带 Bearer <LITFINDER_API_TOKEN>",
            )
        return
    host = (request.client.host if request.client else "") or ""
    if host not in LOCAL_HOSTS and not host.startswith("127."):
        raise HTTPException(
            status_code=401,
            detail="未配置 LITFINDER_API_TOKEN 时仅允许本机（127.0.0.1）调用；"
            "如需远程访问，请在 .env 中设置该变量并使用 Bearer 鉴权。",
        )


app = FastAPI(
    title="lit-finder API",
    version=API_VERSION,
    description="以文找文 + 分区配文献的对外接口（与网页端共用同一检索链路）",
)


# --------------------------------------------------------------------------- #
# 请求模型
# --------------------------------------------------------------------------- #
class ConfigPatchRequest(BaseModel):
    """两种模式二选一：精确 patch，或自然语言 instruction。"""

    patch: Optional[Dict[str, Any]] = Field(default=None, description="精确字段补丁")
    instruction: Optional[str] = Field(default=None, description="自然语言调参指令")


class SeedSearchRequest(BaseModel):
    seed_doi: str = ""
    seed_title: str = ""
    query: str = ""
    requirement: str = ""
    keywords: List[str] = Field(default_factory=list)
    reference_directions: List[str] = Field(default_factory=list)
    extract_columns: Optional[List[str]] = None
    top_n: Optional[int] = Field(default=None, description="本次覆盖 Top N（仍受 5~50 钳位）")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="额外硬条件，如 min_citations")


class OutlineSearchRequest(BaseModel):
    topic: str = ""
    paper_type: str = "学术综述"
    split_by_outline: bool = True
    target_per_section: Optional[int] = Field(default=None, description="覆盖每节目标数（1~15）")
    sections: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="可选：直接给大纲章节，跳过 LLM 生成"
    )
    cite_styles: List[str] = Field(default_factory=lambda: ["gbt7714", "apa"])


class SnowballRequest(BaseModel):
    """引文滚雪球入参：`dois` 或 `seeds` 至少给一个（0 次 LLM 调用，纯 OpenAlex 图谱）。"""

    dois: List[str] = Field(default_factory=list, description="种子 DOI 列表（超过 10 篇自动截断）")
    seeds: List[Dict[str, Any]] = Field(
        default_factory=list, description="或种子对象列表，每项含 doi / title / oa_id 之一")
    max_backward: int = Field(default=15, description="后向共被引返回上限")
    max_forward: int = Field(default=15, description="前向施引返回上限")
    recent_years: int = Field(default=3, description="前向追踪的最近年份窗口")


class AnalyzeConflictsRequest(BaseModel):
    """共识/冲突雷达入参：`papers` 或 `paper_keys` / `dois` 至少给一个；单批最多 8 篇。"""

    papers: List[Dict[str, Any]] = Field(default_factory=list, description="文献对象列表（顺序即编号）")
    paper_keys: List[str] = Field(default_factory=list, description="形如 doi:10.1038/xxx 或 title:...")
    dois: List[str] = Field(default_factory=list)
    topic: str = ""
    max_papers: int = Field(default=8, description="单批上限，硬保护 ≤8")


class FactCheckRequest(BaseModel):
    """草稿引文体检入参：`draft_text` + 参考文献顺序（`papers` 或 `paper_keys` / `dois`）。"""

    draft_text: str = ""
    papers: List[Dict[str, Any]] = Field(default_factory=list, description="参考文献，顺序即 [1]..[N]")
    paper_keys: List[str] = Field(default_factory=list)
    dois: List[str] = Field(default_factory=list)
    max_claims: int = Field(default=15, description="单次核验论断上限，硬保护 ≤15")


class LookupRequest(BaseModel):
    """精准查单篇入参：`query` 或 `queries` 至少一个；单批最多 5 条（0 次 LLM 调用）。"""

    query: str = ""
    queries: List[str] = Field(default_factory=list, description="批量：一行一条 DOI/PMID/标题")
    limit: int = Field(default=5, ge=1, le=10, description="每条返回候选数")
    force_online: bool = Field(default=False, description="跳过本地库直接查远端")


class FulltextExtractRequest(BaseModel):
    """深挖已入库文献：`paper_keys` 或 `dois` 至少给一个；单批最多 5 篇。"""

    paper_keys: List[str] = Field(default_factory=list, description="形如 doi:10.1038/xxx 或 title:...")
    dois: List[str] = Field(default_factory=list, description="也可以用 DOI 列表")
    columns: List[str] = Field(default_factory=list, description="抽取列；为空则用当前配置")
    queries: List[str] = Field(default_factory=list, description="额外检索语义（可选）")
    max_words: int = Field(default=700, description="单篇证据预算（词），硬截断")
    max_papers: int = Field(default=5, description="单批上限，硬保护 ≤5")


# --------------------------------------------------------------------------- #
# 序列化助手
# --------------------------------------------------------------------------- #
def _row_payload(row: Any) -> Dict[str, Any]:
    """结果行 -> JSON。真实链接在出口处才出现（代码层回填的结果）。"""
    data = row.model_dump() if hasattr(row, "model_dump") else dict(row)
    return data


def _diag_payload(bundle: Any, llm_errors: Optional[List[Dict[str, Any]]], cfg: Dict[str, object]) -> Dict[str, Any]:
    diag = build_diagnosis(bundle=bundle, llm_errors=llm_errors)
    return {
        "severity": diag.get("severity"),
        "summary": diag.get("summary"),
        "suggestions": diag.get("suggestions") or [],
        "counts": diag.get("counts") or {},
        "notes": [mask_secrets(n, secret_list(cfg)) for n in (diag.get("notes") or [])],
        "routes": diag.get("routes") or [],
    }


def _outline_payload(plan: TopicOutlinePlan) -> Dict[str, Any]:
    return {
        "topic": plan.topic,
        "paper_type": plan.paper_type,
        "split_by_outline": plan.split_by_outline,
        "global_pubmed_keywords": plan.global_pubmed_keywords,
        "sections": [
            {
                "section_id": s.section_id,
                "title": s.title,
                "writing_points": s.writing_points,
                "lit_preference": s.lit_preference,
                "keywords": s.keywords,
                "target_count": s.target_count,
            }
            for s in plan.sections
        ],
    }


# --------------------------------------------------------------------------- #
# 端点：健康 / 配置
# --------------------------------------------------------------------------- #
@app.get("/health")
async def health() -> Dict[str, Any]:
    config = manager.config
    return {
        "status": "ok",
        "app": "lit-finder",
        "version": API_VERSION,
        "auth_mode": "token" if os.getenv("LITFINDER_API_TOKEN", "").strip() else "local-only",
        "config_summary": config.summary_line(),
        "undo_depth": manager.undo_depth(),
    }


@app.get("/config", dependencies=[Depends(require_auth)])
async def get_config() -> Dict[str, Any]:
    config = manager.config
    return {
        "config": config.model_dump(),
        "summary": config.summary_line(),
        "bounds": describe_bounds(),
        "fields": list(describe_bounds().keys()),
        "undo_depth": manager.undo_depth(),
        "persist": str(CONFIG_FILE) if _PERSIST else None,
    }


@app.patch("/config", dependencies=[Depends(require_auth)])
async def patch_config(body: ConfigPatchRequest) -> Dict[str, Any]:
    if body.patch is None and not (body.instruction or "").strip():
        raise HTTPException(status_code=400, detail="请提供 patch 或 instruction 之一")

    source = "patch"
    notes: List[str] = []
    if body.patch is not None:
        patch_obj = body.patch
    else:
        cfg = read_env()
        try:
            patch_obj, notes, source = await nl_to_config_patch(
                str(body.instruction or ""), manager.config, llm=make_llm(cfg)
            )
        except Exception as exc:  # noqa: BLE001 - 兜底后仍失败才报错，且不泄露内部细节
            raise HTTPException(
                status_code=500, detail=mask_secrets(f"自然语言解析失败：{type(exc).__name__}", secret_list(cfg))
            ) from exc

    try:
        config, diff, warnings = manager.apply_patch(patch_obj)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"补丁格式不合法：{exc}") from exc

    return {
        "ok": bool(diff),
        "source": source,
        "config": config.model_dump(),
        "diff": diff,
        "summary": format_diff(diff),
        "warnings": list(warnings) + list(notes),
        "undo_depth": manager.undo_depth(),
    }


@app.post("/config/undo", dependencies=[Depends(require_auth)])
async def undo_config() -> Dict[str, Any]:
    config, diff, warnings = manager.undo()
    return {
        "ok": bool(diff),
        "config": config.model_dump(),
        "diff": diff,
        "summary": format_diff(diff),
        "warnings": warnings,
        "undo_depth": manager.undo_depth(),
    }


@app.get("/storage/stats", dependencies=[Depends(require_auth)])
async def storage_stats() -> Dict[str, Any]:
    """本地库只读统计；库不可用时返回 available=false 而不是 500。"""
    try:
        store = get_storage()
        stats = store.get_stats()
    except StorageError as exc:
        return {"available": False, "reason": str(exc)}
    return {"available": True, **stats}


# --------------------------------------------------------------------------- #
# 检索链路（供 HTTP 与 MCP 共用）
# --------------------------------------------------------------------------- #
def _ensure_storage() -> None:
    """初始化本地库单例；retrievers / ranker 通过 peek_storage() 复用它。

    库不可用（只读目录、磁盘满）时静默降级：检索照常返回，只是不入库、不缓存。
    """
    try:
        get_storage()
    except StorageError as exc:
        logger.warning("[storage] 本地库不可用，入库与 0-Token 缓存已跳过：%s", exc)


async def run_seed_search(
    payload: SeedSearchRequest, config: Optional[EngineConfig] = None
) -> Dict[str, Any]:
    """种子驱动检索：召回 -> 粗排 -> LLM 结构化精排 -> URL 回填。"""
    cfg = read_env()
    _ensure_storage()
    effective = config or manager.config
    override_warnings: List[str] = []
    if payload.top_n is not None:
        effective, _diff, override_warnings = apply_patch(effective, {"top_n": payload.top_n})

    query = (
        payload.query.strip()
        or " ".join(str(k) for k in payload.keywords[:5]).strip()
        or payload.seed_title.strip()
        or payload.requirement.strip()
    )
    if not (payload.seed_doi.strip() or payload.seed_title.strip() or query):
        raise HTTPException(
            status_code=400, detail="至少提供 seed_doi / seed_title / query / requirement 之一"
        )

    columns = effective.effective_columns(payload.extract_columns)
    filters = effective.hard_filters()
    if payload.filters:
        filters.update({k: v for k, v in payload.filters.items() if v not in (None, "", 0)})

    diag = Diagnostics(secrets=secret_list(cfg))
    try:
        bundle = await retrieve_all(
            query=query,
            filters=filters,
            email=str(cfg["email"]),
            s2_key=str(cfg["s2_key"]),
            enable_s2=bool(effective.enable_s2),
            enable_pubmed=bool(effective.enable_pubmed),
            seed_doi=payload.seed_doi.strip() or None,
            seed_title=payload.seed_title.strip() or None,
            reference_directions=payload.reference_directions,
            keywords=payload.keywords,
            s2_query=" ".join(str(k) for k in payload.keywords[:3]).strip() or query,
            limits={"keyword": 100, "citations": 25, "references": 25, "title": 5, "s2": 10, "pubmed": 20},
            keyword_per_page=int(effective.openalex_per_page),
            diag=diag,
        )
        embedder = make_embedder(cfg)
        # 粗排只用「英文语义信号」：检索词 / 种子标题 / 种子摘要。
        # 中文需求不参与向量计算（本地向量对纯中文几乎没有区分度，会把中文噪声
        # 顶到最前）；需求仍然会完整传给精排，作为判断相关性的口径。
        coarse_parts = [payload.query, " ".join(str(k) for k in payload.keywords)]
        seed_obj = getattr(bundle, "seed", None)
        if seed_obj is not None:
            coarse_parts.append(str(getattr(seed_obj, "title", "") or ""))
            coarse_parts.append(str(getattr(seed_obj, "abstract", "") or "")[:600])
        coarse_parts.append(payload.seed_title)
        coarse_text = " ".join(p.strip() for p in coarse_parts if p and p.strip())
        coarse_text = coarse_text or payload.requirement.strip() or query
        ranking = await coarse_rank(bundle.candidates, coarse_text, embedder)
        llm_errors: List[Dict[str, Any]] = []
        cache_stats: Dict[str, int] = {}
        rows = await fine_rank_incremental(
            ranking,
            payload.requirement or query,
            columns,
            make_llm(cfg),
            {},
            int(effective.top_n),
            error_log=llm_errors,
            reference_directions=payload.reference_directions,
            cache_stats=cache_stats,
        )
        backfill_urls(rows, bundle.candidates)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - 出口统一脱敏，不把栈泄露给调用方
        logger.exception("seed 检索失败")
        raise HTTPException(
            status_code=502,
            detail=mask_secrets(f"检索失败：{type(exc).__name__}: {exc}", secret_list(cfg)),
        ) from exc

    return {
        "ok": True,
        "query": query,
        "config": effective.model_dump(),
        "filters": filters,
        "columns": columns,
        "counts": bundle.raw_counts,
        "candidates": len(bundle.candidates),
        "returned": len(rows),
        "results": [_row_payload(r) for r in rows],
        "cache": {"hits": cache_stats.get("hits", 0), "misses": cache_stats.get("misses", 0)},
        "diagnostics": _diag_payload(bundle, llm_errors, cfg),
        "warnings": override_warnings,
    }


async def run_outline_search(
    payload: OutlineSearchRequest, config: Optional[EngineConfig] = None
) -> Dict[str, Any]:
    """主题/大纲驱动：生成（或接收）大纲 -> 分区召回 -> 分区精排 -> 标准引文。"""
    cfg = read_env()
    _ensure_storage()
    effective = config or manager.config
    target = payload.target_per_section
    override_warnings: List[str] = []
    if target is not None:
        effective, _diff, override_warnings = apply_patch(
            effective, {"target_per_section": target}
        )
    target = int(effective.target_per_section)

    topic = str(payload.topic or "").strip()
    if not topic and not payload.sections:
        raise HTTPException(status_code=400, detail="请提供 topic，或直接给出 sections")

    try:
        if payload.sections:
            plan = TopicOutlinePlan(
                topic=topic or "（自定义大纲）",
                paper_type=str(payload.paper_type or "学术综述"),
                split_by_outline=bool(payload.split_by_outline),
                sections=[OutlineSection(**s) for s in payload.sections],
                global_pubmed_keywords=list(
                    {k for s in payload.sections for k in (s.get("keywords") or [])}
                )[:6],
            )
        else:
            plan = await generate_topic_outline(
                topic,
                str(payload.paper_type or "学术综述"),
                bool(payload.split_by_outline),
                target,
                llm=make_llm(cfg),
            )
        for section in plan.sections:
            if not section.target_count:
                section.target_count = target

        diag = Diagnostics(secrets=secret_list(cfg))
        bundle = await retrieve_by_outline(
            plan,
            email=str(cfg["email"]),
            s2_key=str(cfg["s2_key"]),
            enable_s2=bool(effective.enable_s2),
            enable_pubmed=bool(effective.enable_pubmed),
            filters=effective.hard_filters(),
            per_section_page=int(effective.openalex_per_page),
            global_s2=10,
            global_pubmed=20,
            diag=diag,
        )
        embedder = make_embedder(cfg)
        llm_errors: List[Dict[str, Any]] = []
        cache_stats = {}
        rows = await rank_and_assign_sections(
            plan,
            bundle.candidates,
            embedder=embedder,
            llm=make_llm(cfg),
            total_limit=max(45, int(effective.top_n)),
            error_log=llm_errors,
            cache_stats=cache_stats,
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("outline 检索失败")
        raise HTTPException(
            status_code=502,
            detail=mask_secrets(f"分区配文献失败：{type(exc).__name__}: {exc}", secret_list(cfg)),
        ) from exc

    style_keys = [s for s in payload.cite_styles if s] or ["gbt7714", "apa"]
    references: Dict[str, str] = {}
    for style in style_keys:
        try:
            references[style] = reference_list(rows, style, number_by_global=True)
        except KeyError:
            references[style] = ""

    grouped: List[Dict[str, Any]] = []
    for order, section in enumerate(plan.sections, 1):
        mine = [r for r in rows if str(getattr(r, "section_id", "")) == section.section_id]
        grouped.append(
            {
                "order": order,
                "section_id": section.section_id,
                "title": section.title,
                "writing_points": section.writing_points,
                "target_count": section.target_count,
                "papers": [_row_payload(r) for r in mine],
            }
        )

    return {
        "ok": True,
        "config": effective.model_dump(),
        "outline": _outline_payload(plan),
        "counts": bundle.raw_counts,
        "candidates": len(bundle.candidates),
        "returned": len(rows),
        "sections": grouped,
        "results": [_row_payload(r) for r in rows],
        "references": references,
        "cache": {"hits": cache_stats.get("hits", 0), "misses": cache_stats.get("misses", 0)},
        "diagnostics": _diag_payload(bundle, llm_errors, cfg),
        "warnings": override_warnings,
    }


# --------------------------------------------------------------------------- #
# 端点：检索
# --------------------------------------------------------------------------- #
@app.post("/search/seed", dependencies=[Depends(require_auth)])
async def search_seed(body: SeedSearchRequest) -> Dict[str, Any]:
    return await run_seed_search(body)


@app.post("/search/outline", dependencies=[Depends(require_auth)])
async def search_outline(body: OutlineSearchRequest) -> Dict[str, Any]:
    return await run_outline_search(body)


@app.post("/graph/snowball", dependencies=[Depends(require_auth)])
async def graph_snowball(body: SnowballRequest) -> Dict[str, Any]:
    """1 跳引文滚雪球：后向共被引经典 + 前向最新施引，全链路 0 次大模型调用。"""
    seeds: List[Any] = [str(d).strip() for d in body.dois if str(d).strip()]
    seeds += [dict(s) for s in body.seeds if isinstance(s, dict)]
    if not seeds:
        raise HTTPException(status_code=400, detail="请提供 dois 或 seeds 之一作为种子")
    _ensure_storage()  # 图谱边缓存与入库复用同一个本地库单例
    cfg = read_env()
    try:
        result = await citation_graph.run_citation_snowball(
            seeds,
            max_backward=max(1, min(int(body.max_backward), 50)),
            max_forward=max(1, min(int(body.max_forward), 50)),
            recent_years=max(1, min(int(body.recent_years), 20)),
            email=str(cfg["email"]),
        )
    except Exception as exc:  # noqa: BLE001 - 出口统一脱敏
        logger.exception("引文滚雪球失败")
        raise HTTPException(
            status_code=502,
            detail=mask_secrets(f"滚雪球失败：{type(exc).__name__}: {exc}", secret_list(cfg)),
        ) from exc
    return {"ok": True, **result.model_dump(), "summary": snowball_caption(result)}


@app.post("/search/lookup", dependencies=[Depends(require_auth)])
async def search_lookup(body: LookupRequest) -> Dict[str, Any]:
    """精准查单篇（v1.6.1）：DOI / PMID / 标题直查，严格 0 次 LLM 调用。"""
    queries = [str(q).strip() for q in ([body.query] + list(body.queries)) if str(q or "").strip()]
    if not queries:
        raise HTTPException(status_code=400, detail="请提供 query 或 queries 之一")
    _ensure_storage()
    cfg = read_env()
    try:
        store = get_storage()
    except StorageError as exc:
        raise HTTPException(status_code=503, detail=f"本地库不可用：{exc}") from exc
    diag = Diagnostics(secrets=secret_list(cfg))
    try:
        if len(queries) == 1:
            result = await lookup_paper_exact(
                queries[0], storage=store, limit=int(body.limit), force_online=bool(body.force_online),
                diagnostics=diag, email=str(cfg.get("email") or ""),
                pubmed_enabled=bool(manager.config.enable_pubmed), enrich_pdf=True)
            result["mode"] = "single"
        else:
            result = await lookup_papers_batch(
                queries, storage=store, limit=int(body.limit), diagnostics=diag,
                email=str(cfg.get("email") or ""), pubmed_enabled=bool(manager.config.enable_pubmed),
                enrich_pdf=True)
            result["mode"] = "batch"
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - 出口统一脱敏
        logger.exception("精准直查失败")
        raise HTTPException(
            status_code=502, detail=mask_secrets(f"精准直查失败：{type(exc).__name__}: {exc}", secret_list(cfg)),
        ) from exc
    result["diagnostics"] = {**{k: v for k, v in (result.get("diagnostics") or {}).items()},
                             "notes": [mask_secrets(str(n), secret_list(cfg))
                                       for n in (diag.notes or [])]}
    result["api_version"] = API_VERSION
    return result


@app.post("/fulltext/extract", dependencies=[Depends(require_auth)])
async def fulltext_extract(body: FulltextExtractRequest) -> Dict[str, Any]:
    """Tier-2 深度抽表：本地解析 + 证据路由（0 LLM）+ 一次模型抽表 + 坐标回查。"""
    keys: List[str] = [str(k).strip() for k in body.paper_keys if str(k).strip()]
    keys += [f"doi:{normalize_doi(d)}" for d in body.dois if normalize_doi(d)]
    keys = list(dict.fromkeys(keys))
    if not keys:
        raise HTTPException(status_code=400, detail="请提供 paper_keys 或 dois 之一")
    _ensure_storage()
    cfg = read_env()
    try:
        store = get_storage()
    except StorageError as exc:
        raise HTTPException(status_code=503, detail=f"本地库不可用：{exc}") from exc
    cols = [str(c) for c in body.columns if str(c).strip()] or list(manager.config.extract_columns)
    diag: Dict[str, Any] = {"warnings": []}
    papers = [{"paper_key": key} for key in keys[:5]]  # 元数据由 storage.get_papers 补齐
    try:
        results = await deep_extract_with_provenance(
            papers, cols, store, diagnostics=diag, llm=make_llm(cfg),
            queries=body.queries, max_words=max(120, min(int(body.max_words), 4000)),
            max_papers=max(1, min(int(body.max_papers), 5)),
        )
    except Exception as exc:  # noqa: BLE001 - 出口统一脱敏
        logger.exception("全文深度抽表失败")
        raise HTTPException(
            status_code=502,
            detail=mask_secrets(f"深度抽表失败：{type(exc).__name__}: {exc}", secret_list(cfg)),
        ) from exc
    payload = [{"paper_key": item["paper_key"], "title": item["title"],
                "source_type": item["source_type"], "cells": item["cells"],
                "verified_count": item["verified_count"], "cell_count": item["cell_count"],
                "total_words": item["total_words"],
                "tables": [{"table_ref": t.get("table_ref"), "page_num": t.get("page_num"),
                            "caption": t.get("caption"), "markdown": t.get("markdown"),
                            "csv_text": t.get("csv_text")} for t in item.get("tables") or []]}
               for item in results]
    return {"ok": True, "columns": cols, "results": payload,
            "warnings": [mask_secrets(str(w), secret_list(cfg)) for w in diag.get("warnings") or []][:8],
            "diagnostics": {k: diag.get(k, 0) for k in
                            ("llm_calls", "cache_hits", "parsed_fulltext", "abstract_fallbacks",
                             "hallucinated_refs", "truncated")}}


def _resolve_papers(papers: List[Dict[str, Any]], paper_keys: List[str],
                    dois: List[str]) -> List[Dict[str, Any]]:
    """`papers` 优先（顺序即编号），否则按 paper_keys / dois 组条目、元数据由本地库补齐。"""
    items = [dict(item) for item in papers or [] if isinstance(item, dict)]
    keys = [str(k).strip() for k in paper_keys or [] if str(k).strip()]
    keys += [f"doi:{normalize_doi(d)}" for d in dois or [] if normalize_doi(d)]
    items += [{"paper_key": key} for key in dict.fromkeys(keys) if key]
    return items


@app.post("/analyze/conflicts", dependencies=[Depends(require_auth)])
async def analyze_conflicts(body: AnalyzeConflictsRequest) -> Dict[str, Any]:
    """共识/冲突雷达：≤8 篇 × ≤150 词证据合并为 1 次模型调用，编号回填真实元数据。"""
    papers = _resolve_papers(body.papers, body.paper_keys, body.dois)
    if not papers:
        raise HTTPException(status_code=400, detail="请提供 papers 或 paper_keys / dois 之一")
    _ensure_storage()
    cfg = read_env()
    try:
        store = get_storage()
    except StorageError as exc:
        raise HTTPException(status_code=503, detail=f"本地库不可用：{exc}") from exc
    diag: Dict[str, Any] = {"warnings": []}
    try:
        result = await analyze_consensus_and_conflicts(
            papers, store, topic=body.topic, diagnostics=diag, llm=make_llm(cfg),
            max_papers=max(2, min(int(body.max_papers), 8)))
    except Exception as exc:  # noqa: BLE001 - 出口统一脱敏
        logger.exception("共识/冲突雷达失败")
        raise HTTPException(status_code=502, detail=mask_secrets(
            f"共识雷达失败：{type(exc).__name__}: {exc}", secret_list(cfg))) from exc
    return {"ok": True, "mode": result["mode"], "topic": result.get("topic", ""),
            "papers": result["papers"], "consensus_points": result["consensus_points"],
            "conflict_points": result["conflict_points"], "research_gaps": result["research_gaps"],
            "message": result.get("message", ""), "markdown": result.get("markdown", ""),
            "warnings": [mask_secrets(str(w), secret_list(cfg)) for w in diag.get("warnings") or []][:8],
            "diagnostics": result.get("diagnostics") or {}}


@app.post("/analyze/factcheck", dependencies=[Depends(require_auth)])
async def analyze_factcheck(body: FactCheckRequest) -> Dict[str, Any]:
    """草稿引文体检：正则越界判定 0 LLM，合法引用合并 1 次批量核验 + 坐标回查原文。"""
    if not str(body.draft_text or "").strip():
        raise HTTPException(status_code=400, detail="请提供 draft_text 草稿正文")
    papers = _resolve_papers(body.papers, body.paper_keys, body.dois)
    if not papers:
        raise HTTPException(status_code=400, detail="请提供 papers 或 paper_keys / dois 作为参考文献")
    _ensure_storage()
    cfg = read_env()
    try:
        store = get_storage()
    except StorageError as exc:
        raise HTTPException(status_code=503, detail=f"本地库不可用：{exc}") from exc
    diag: Dict[str, Any] = {"warnings": []}
    try:
        result = await check_draft_citations(
            body.draft_text, papers, store, max_claims=max(1, min(int(body.max_claims), 15)),
            diagnostics=diag, llm=make_llm(cfg))
    except Exception as exc:  # noqa: BLE001 - 出口统一脱敏
        logger.exception("草稿引文体检失败")
        raise HTTPException(status_code=502, detail=mask_secrets(
            f"引文体检失败：{type(exc).__name__}: {exc}", secret_list(cfg))) from exc
    return {"ok": True, "mode": result["mode"], "ref_map": result["ref_map"],
            "claims": result["claims"], "stats": result["stats"], "markdown": result.get("markdown", ""),
            "warnings": [mask_secrets(str(w), secret_list(cfg)) for w in diag.get("warnings") or []][:8],
            "diagnostics": result.get("diagnostics") or {}}


def main() -> None:
    import uvicorn

    host = os.getenv("LITFINDER_API_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = int(os.getenv("LITFINDER_API_PORT", "8502") or "8502")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if not os.getenv("LITFINDER_API_TOKEN", "").strip():
        logger.info("未配置 LITFINDER_API_TOKEN：接口仅允许本机调用。")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
