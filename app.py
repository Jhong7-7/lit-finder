"""lit-finder —— 以文找文 + 个性化方法/数据精准筛选（Streamlit UI）。

三步漏斗：Step 1 种子与需求 -> Step 2 人工确认检索式 -> Step 3 结构化对比表。
所有 URL 只由代码层按 internal_id 回填，LLM 全程接触不到。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
BUILD_TAG = "v2.3.4"  # 侧边栏可见：每次改动递增，用于确认云端跑的是哪次构建
sys.path.insert(0, str(BASE))
if os.getenv("LITFINDER_SKIP_DOTENV") != "1":  # 置 1 可跳过 .env，用于模拟云端冷启动自检
    load_dotenv(BASE / ".env")

# 避免 httpx 的 INFO 日志刷屏界面
logging.getLogger("httpx").setLevel(logging.WARNING)

from core.ranker import (  # noqa: E402
    Embedder,
    LLMClient,
    MockLLMClient,
    backfill_urls,
    coarse_rank,
    fine_rank_incremental,
    resolve_coarse_query,
    rows_to_dataframe,
    to_bibtex,
)
from core.diagnostics import build_diagnosis, diagnose_text  # noqa: E402
from core.storage import (  # noqa: E402
    StorageError,
    cleanup_stale_session_dbs,
    get_session_db_path,
    get_storage,
    make_paper_key,
)
from core.cloud_guard import (  # noqa: E402  v2.0：云端双模式鉴权与配额（纯逻辑）
    RuntimeAuth,
    check_pdf_quota,
    evict_pdf_uploads,
    get_online_pool,
    is_cloud_mode,
    pdf_session_quota,
    pdf_slot_busy_message,
    resolve_runtime_auth,
    run_in_pdf_slot,
    validate_public_api_base,
    verify_owner_passcode,
)
from core.vip_auth import (  # noqa: E402  v2.2：特邀账户 / 邀请码 / 每日配额
    INVITE_PRESETS,
    QuotaLLM,
    VipAccount,
    build_invite_link,
    generate_invite_token,
    invite_secret_hint,
    public_base_url,
    quota_message,
    quota_status,
    session_quota_status,
    verify_vip_access,
)
from core import analyzer as academic  # noqa: E402  模块级引用：便于单测替换雷达/体检入口
from core.translate import translate_academic  # noqa: E402  v2.0：按需学术翻译（缓存复用）
from core.glossary import render_glossary_sheet, term_popover  # noqa: E402  v2.1：可点术语释义
import importlib as _importlib  # noqa: E402
import core.ui_theme as _ui_theme_mod  # noqa: E402
if not hasattr(_ui_theme_mod, "invite_summary_card_html"):
    _importlib.reload(_ui_theme_mod)
from core.ui_theme import (  # noqa: E402  v2.1：星辉纸感主题 + 吉祥物安全加载
    AI_MARK,
    brand_identity_card,
    get_mascot_asset,
    inject_theme_css,
    invite_summary_card_html,
    kv_row_html,
    lobby_pills_html,
    meta_pills_html,
    owner_unlocked_banner_html,
    render_mascot,
    vip_badge_html,
)
from core.parser import ParsedDocument, parse_document  # noqa: E402
from core.report import (  # noqa: E402
    NO_LINK_TIP,
    build_report_markdown,
    count_links,
    data_source_text,
)
from core.exporters import (  # noqa: E402
    STYLE_KEYS,
    STYLE_LABELS,
    apa_entry,
    build_outline_markdown,
    gbt7714_entry,
    outline_stats,
    reference_list,
    snowball_caption,
    snowball_strength,
    to_bibtex_aligned,
)
from core.retrievers import Diagnostics, retrieve_all  # noqa: E402
from core import ranker as rk  # noqa: E402  模块级引用：便于单测替换 fetch/summarize
from core import retrievers as rv  # noqa: E402
from core import graph as citation_graph  # noqa: E402  M2 零 LLM 引文滚雪球
from core import basket as basket_lib  # noqa: E402  v2.3.4 跨检索文献篮子 / 双轨下载
from core.config_manager import (  # noqa: E402
    ConfigManager,
    EngineConfig,
    format_diff,
)
from core.schemas import (  # noqa: E402
    DIRECTION_COLUMN,
    DIRECTION_LABELS,
    LIT_PREFERENCES,
    PAPER_TYPES,
    PERSPECTIVES,
    OutlineSection,
    PaperEvaluation,
    ResultRow,
    TopicOutlinePlan,
    get_preset,
    normalize_language,
    with_direction_column,
)

_favicon_path = get_mascot_asset("favicon")  # v2.1：favicon 缺失时回退 Emoji 图标
st.set_page_config(
    page_title="lit-finder · 以文找文",
    page_icon=str(_favicon_path) if _favicon_path else "📚",
    layout="wide",
)
# 星辉纸感主题 CSS（v2.1 / v2.3.4）：浅色纸感默认，自动同步系统暗色与 Streamlit 暗色主题
_st_theme_type = None
try:
    _st_theme_type = getattr(getattr(st, "context", None), "theme", None)
    _st_theme_type = getattr(_st_theme_type, "type", None) if _st_theme_type is not None else None
except Exception:  # noqa: BLE001 - 旧版或无上下文测试回退默认浅色
    _st_theme_type = None
st.markdown(inject_theme_css(_st_theme_type), unsafe_allow_html=True)

# 配置中心落盘位置（非敏感运行配置；已在 .gitignore 排除）
CONFIG_FILE = BASE / "engine_config.json"

# 会话状态版本：改动 SearchPlan / ResultRow 结构时必须 +1，
# 否则旧会话里的旧类实例会让新代码直接抛 AttributeError。
APP_STATE_VERSION = "2026-12-11.12"
# 版本不一致时需要丢弃的状态键（含控件键，避免旧输入串到新流程）
_VERSIONED_KEYS = (
    "plan", "bundle", "ranking", "rows", "eval_cache", "feedback", "last_counts",
    "diag", "parsed", "parsed_src", "eval_columns", "rerank_notice",
    "submitted_doi", "submitted_title", "submitted_req", "stage",
    "plan_query", "plan_anchor", "plan_ignore", "plan_hyde",
    "f_ymin", "f_ymax", "f_abs", "f_lang", "f_minc",
    "summary_report", "summary_diag",
    "mode", "outline_plan", "outline_draft", "outline_rows", "outline_bundle",
    "outline_diag", "outline_counts", "topic_in", "paper_type_in", "split_in", "target_in",
    "cite_style_outline", "cite_style_seed", "of_ymin", "of_ymax", "of_abs",
    # v1.3：配置中心与会话内的 AI 调参状态
    "config_manager", "engine_config", "ai_instr", "ai_pending", "ai_result",
    "cfg_top_n", "cfg_s2", "cfg_pubmed", "cfg_per_page",
    # M2：滚雪球结果与提示语
    "snowball_result", "snowball_note",
    # M3：全文深度抽表结果与用户补传的 PDF
    "deep_extract_result", "deep_extract_note", "pdf_uploads", "pdf_pick",
    # M4：共识/冲突雷达与草稿引文体检
    "conflict_radar", "factcheck_result", "draft_seed", "draft_outline",
    # v1.6.1：精准查单篇
    "lookup_result", "lookup_note",
    # v2.3.4：跨检索文献篮子（会话级选择，仅「清空篮子」/「重置会话」才清）
    "paper_basket", "basket_zip", "basket_bundle", "basket_style",
)


def _plan_get(plan: Any, name: str, default: Any = "") -> Any:
    """读取计划字段：兼容旧版 SearchPlan（字段不存在时回落到默认值，不抛异常）。"""
    value = getattr(plan, name, None)
    return default if value is None else value


def _plan_set(plan: Any, name: str, value: Any) -> None:
    """写入计划字段：旧版对象没有该字段时直接跳过，避免 pydantic 报 no field。"""
    if not hasattr(plan, name):
        return
    try:
        setattr(plan, name, value)
    except (AttributeError, ValueError, TypeError):
        pass


def draft_of(section: Any) -> Dict[str, Any]:
    """把 OutlineSection 转成可编辑的会话草稿（纯 dict，便于 widget 双向绑定）。"""
    keywords = list(getattr(section, "keywords", None) or [])
    return {
        "section_id": str(getattr(section, "section_id", "") or "S1"),
        "title": str(getattr(section, "title", "") or ""),
        "writing_points": str(getattr(section, "writing_points", "") or ""),
        "lit_preference": str(getattr(section, "lit_preference", "") or "balanced"),
        "keywords": ", ".join(keywords),
        "hyde_anchor_text": str(getattr(section, "hyde_anchor_text", "") or ""),
        "target_count": int(getattr(section, "target_count", 5) or 5),
    }


def seed_widget(key: str, default: Any) -> None:
    """先写入 session_state 再创建控件：避免 value= 与 key= 冲突告警。"""
    if key not in st.session_state:
        st.session_state[key] = default


def clear_outline_widgets() -> None:
    """清掉全部 os_* 控件键（章节标题 / 要点 / 倾向 / 检索词 / 锚点 / 目标数）。

    v2.3.3：大纲章节编号恒为 S1..S5（见 ranker._normalise_outline），换主题重新生成时
    键名必然重合，而 seed_widget 只在键不存在时播种 → 不清就会沿用上一主题的控件值。
    """
    for key in [k for k in list(st.session_state.keys()) if str(k).startswith("os_")]:
        st.session_state.pop(key, None)


def clear_downstream_results() -> None:
    """清掉 M2/M3/M4 与摘要的历史结果（换种子 / 换主题时防止旧结论复活）。

    pdf_uploads 故意保留：它按 paper_key 内容寻址，不会错配到别的文献。
    """
    for key in (
        "snowball_result", "snowball_note",
        "deep_extract_result", "deep_extract_note",
        "conflict_radar", "factcheck_result",
        "summary_report", "summary_diag",
    ):
        st.session_state.pop(key, None)


def basket() -> Dict[str, Dict[str, Any]]:
    """会话篮子（dict 保序）：paper_key → 规范条目，多入口加入自动去重。"""
    current = st.session_state.get("paper_basket")
    if not isinstance(current, dict):
        current = {}
        st.session_state["paper_basket"] = current
    return current


def basket_add(rows: Any, *, rerun: bool = True, source: str = "") -> int:
    """把行对象 / 字典（可单个或列表）加进篮子，返回新增篇数。"""
    if rows is None:
        return 0
    if isinstance(rows, (dict,)) or not isinstance(rows, (list, tuple, set)):
        rows = [rows]
    added = basket_lib.merge_into_basket(basket(), list(rows))
    if added:
        st.session_state["basket_note"] = (f"🧺 已加入 {added} 篇"
                                           + (f"（{source}）" if source else "")
                                           + "，重复篇目已自动跳过")
        if rerun:
            st.rerun()
    return added


def basket_remove(paper_key: str) -> None:
    basket().pop(str(paper_key), None)
    st.rerun()


def basket_fingerprint(items: List[Dict[str, Any]], mode: str) -> str:
    """篮子内容指纹：增删条目即失效，避免重复打包/重复下载。"""
    raw = "|".join(f"{it.get('paper_key')}@{it.get('oa_pdf_url')}" for it in items)
    return hashlib.sha1(f"{mode}::{raw}".encode("utf-8")).hexdigest()[:12]


def basket_summary_text(summary: Dict[str, Any]) -> str:
    """把下载统计翻成人话（成功/需权限/失败/超出上限）。"""
    parts = [f"✅ 已下载 {int(summary.get('downloaded') or 0)} 篇"]
    if summary.get("no_oa"):
        parts.append(f"🔒 {int(summary['no_oa'])} 篇无 OA 全文（需机构权限）")
    if summary.get("failed"):
        parts.append(f"⚠️ {int(summary['failed'])} 篇失败/超时")
    if summary.get("skipped"):
        parts.append(f"⏭️ {int(summary['skipped'])} 篇超出单批上限未尝试")
    size_mb = float(summary.get("bytes") or 0) / (1024 * 1024)
    parts.append(f"共 {size_mb:.1f} MB")
    return " ｜ ".join(parts)


def parse_keywords(text: str) -> List[str]:
    """把「逗号 / 顿号 / 分号」分隔的检索词串拆成列表。"""
    raw = str(text or "").replace("，", ",").replace("、", ",").replace("；", ",")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _s2_core_query(plan: Any, query: str, max_words: int = 5) -> str:
    """S2 无种子兜底：只发 1 条精炼核心词查询，不并发多查（控制延迟）。"""
    keywords = [str(k).strip() for k in (getattr(plan, "keywords", None) or []) if str(k).strip()]
    if keywords:
        return " ".join(keywords[:3])
    return " ".join(str(query).split()[:max_words]).strip()


# --------------------------------------------------------------------------- #
# 配置（Embedding 与 LLM 完全解耦）
# --------------------------------------------------------------------------- #
def read_config(engine_cfg: Any = None) -> Dict[str, object]:
    """环境变量 + 引擎配置合成运行时配置；**密钥只从环境变量读，绝不落 engine_config.json**。"""
    emb_cfg_model = str(getattr(engine_cfg, "embedding_model", "") or "").strip()
    emb_cfg_base = str(getattr(engine_cfg, "embedding_api_base", "") or "").strip().rstrip("/")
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
        "pubmed": os.getenv("ENABLE_PUBMED", "1") != "0",
    }


def apply_auth_to_config(cfg: Dict[str, object], auth: RuntimeAuth) -> Dict[str, object]:
    """v2.0：把鉴权结果显式合入运行时配置（Key 仅存本会话内存，绝不写 os.environ）。

    本地模式零改动（Key 仍来自 .env）；云端 owner / guest_byok 用 auth 里的 Key
    覆盖；guest_free 的 Key 保持为空串，LLM 功能走 llm_gate() 友好拦截。
    """
    if auth.role == "local":
        return cfg
    if auth.llm_api_key:
        cfg["llm_key"] = auth.llm_api_key
        cfg["llm_base"] = (auth.llm_api_base or str(cfg.get("llm_base") or "")
                           or "https://api.deepseek.com").rstrip("/")
    if auth.embedding_api_key:
        cfg["emb_key"] = auth.embedding_api_key
        cfg["emb_base"] = (auth.embedding_api_base or str(cfg.get("emb_base") or "")).rstrip("/")
    return cfg


def _vip_session_id() -> str:
    """当前浏览器会话 ID（v2.3.1 单会话防刷的计数键；本地模式可能为空）。"""
    return str(st.session_state.get("session_id") or "")


def llm_gate(feature: str) -> bool:
    """云端 guest_free 模式拦截付费 LLM 功能并渲染解锁提示；返回 True = 放行。

    v2.2：特邀账户在功能入口做一次额度前置检查（剩余 0 次直接拦下，避免白跑流程）。
    v2.3.1：同时检查单会话防刷额度，两类上限给不同提示。
    """
    if not (CLOUD_MODE and auth.role == "guest_free"):
        _acct = _vip_account()
        if _acct is not None:
            _psl = int(getattr(_acct, "per_session_limit", 0) or 0)
            if _psl > 0:
                _sess = session_quota_status(_acct.account_id, _psl, _vip_session_id())
                if _sess["enforced"] and _sess["remaining"] <= 0:
                    st.warning("⚠️ " + quota_message(_acct, _sess, "session"))
                    return False
            _status = quota_status(_acct.account_id, _acct.daily_limit)
            if _status["remaining"] <= 0:
                st.warning("⚠️ " + quota_message(_acct, _status))
                return False
        return True
    st.warning(
        f"🔒 **{feature}** 需要 LLM Key，当前为 🆓 免费直查模式。\n\n"
        "解锁方式（三选一）：① 站长在左侧「🔑 站长 / 特邀通道」输入口令；"
        "② 用带 `?invite=` 的免输链接进入；"
        "③ 在左侧「🧩 访客自备 API Key」填入自己的 Key。\n\n"
        "0-LLM 功能不受影响：🔎 精准查单篇、🕸️ 引文滚雪球、📚 本地库检索均可正常使用。"
    )
    return False


def _vip_account() -> Optional[VipAccount]:
    """当前会话的特邀账户（无则 None）。只读取会话对象，绝不触发网络/密钥读取。"""
    account = st.session_state.get("vip_account")
    return account if isinstance(account, VipAccount) else None


def make_llm(cfg: Dict[str, object]):
    if cfg["llm_key"]:
        client: Any = LLMClient(
            api_key=str(cfg["llm_key"]),
            base_url=str(cfg["llm_base"]),
            model=str(cfg["llm_model"]),
            structured_mode=str(cfg["structured"]),
            temperature=float(cfg["temperature"]),
        )
        _acct = _vip_account()
        # v2.2：特邀账户的每次真实外呼在此结算配额（缓存命中不经过这里）
        # v2.3.1：一并带上会话 ID，命中「单会话防刷」上限时也在这里拦下
        return QuotaLLM(client, _acct, session_id=_vip_session_id()) if _acct is not None else client
    return MockLLMClient()


def make_embedder(cfg: Dict[str, object]) -> Embedder:
    return Embedder(
        model=str(cfg["emb_model"]),
        api_key=str(cfg["emb_key"]),
        base_url=str(cfg["emb_base"]),
        force_local=bool(cfg["emb_force"]),
        storage=storage,  # embedding_cache 命中即 0 远程请求
    )


def secret_list(cfg: Dict[str, object]) -> List[str]:
    """诊断输出前要抹掉的敏感串。"""
    return [str(cfg.get(k) or "") for k in ("llm_key", "s2_key", "emb_key")]


def render_cloud_lobby(pool_status: Dict[str, Any]) -> None:
    """☁️ 云端排队候客厅：满员时只渲染这一屏（随后 st.stop()），不加载任何重组件。

    站长口令与特邀邀请码都在这里可解锁：验证通过即写会话状态，下一次 rerun 直接放行。
    """
    st.markdown(
        f'<div class="lf-lobby-title">{AI_MARK} 云端排队候客厅</div>',
        unsafe_allow_html=True,
    )
    # v2.2.1：候客厅在 st.stop() 之前渲染，侧边栏尚未加载，
    # 因此「邀请链接无效 / 身份已验证但需等位」这类提示必须在这里补上，
    # 否则用户会以为点了没反应（沙盒实测发现）。
    _lobby_note = str(st.session_state.get("vip_notice") or "")
    if _lobby_note:
        (st.warning if _lobby_note.startswith("⚠️") else st.info)(_lobby_note)
    with st.container(border=True):
        left, right = st.columns([1, 2.3])
        with left:
            render_mascot("empty", 136)
        with right:
            st.markdown("**当前云端席位已满，学士猫正抱着书在门外等你。**")
            _normal = int(pool_status.get("normal_online", pool_status.get("online", 0)) or 0)
            _cap = int(pool_status.get("capacity", 0) or 0)
            _vip_on = int(pool_status.get("vip_online", 0) or 0)
            _ttl = float(pool_status.get("ttl_min", 10) or 10)
            st.markdown(lobby_pills_html(_normal, _cap, _vip_on, _ttl), unsafe_allow_html=True)
            if st.button("🔄 刷新看看有没有空位", type="primary", key="btn_lobby_refresh", width="stretch"):
                st.rerun()
    with st.expander("💡 关于排队与 0-LLM 免费功能说明", expanded=False):
        st.caption(
            f"空位会在约 {float(pool_status.get('ttl_min', 10) or 10):.0f} 分钟无操作后自动让出。"
            "0-LLM 功能（精准查单篇 / 引文滚雪球 / 本地库检索）全程不消耗大模型额度，拿到席位后即可免费使用。"
        )
    with st.expander("🔑 站长 / 特邀通道"):
        st.caption("站长口令或特邀邀请码都填这里；验证通过后本会话直接放行，不再占用普通席位。")
        _lobby_code = st.text_input("口令 / 邀请码", type="password", key="lobby_code_in")
        if st.button("验证并进入", key="btn_lobby_unlock", width="stretch"):
            _vip_try = verify_vip_access(_lobby_code)
            if _vip_try is not None:
                st.session_state["vip_account"] = _vip_try
                if _vip_try.bypass_queue:
                    st.session_state["vip_notice"] = f"✦ 已通过特邀通道进入：{_vip_try.label}"
                else:
                    # v2.2.1：非直通特邀仍受普通席位限制；必须说清楚「已验证，需等位」，
                    # 否则 rerun 后又回到候客厅，用户会误判为验证失败（沙盒实测发现）。
                    st.session_state["vip_notice"] = (
                        f"✦ 身份已验证（{_vip_try.label}），但当前普通席位已满："
                        "空位释放后点「刷新看看有没有空位」即可进入；急用可联系站长开通直通。"
                    )
                st.rerun()
            elif verify_owner_passcode(st.session_state, _lobby_code):
                st.success("已解锁站长通道，正在进入…")
                st.rerun()
            elif st.session_state.get("owner_locked_out"):
                st.error("口令错误次数过多，已锁定 30 秒，请稍后再试。")
            else:
                st.error("口令 / 邀请码不正确，或该邀请码已过期、已被吊销。")


def render_pool_left_screen() -> None:
    """🚪 主动让位后的停留页：不再自动占位，需本人点「重新排队」才回来。"""
    st.info("🚪 你已离开云端席位，其他同学可以使用这个位置。"
            "重新检索时点下面的按钮即可重新排队。")
    if st.button("↩️ 重新排队进入", key="btn_pool_rejoin", width="stretch"):
        st.session_state["pool_released"] = False
        st.rerun()


@st.cache_data(show_spinner=False)
def cached_parse(filename: str, data: bytes) -> ParsedDocument:
    """按文件字节流缓存解析结果，交互重跑时不再重复解析 PDF。"""
    return parse_document(data, filename)


def _parse_uploaded(filename: str, data: bytes) -> Optional[ParsedDocument]:
    """上传解析的 UI 兜底封装：解析异常不拖垮整页（v2.0 Phase B 提取复用）。

    v2.2：云端走 PDF 并发槽位（非阻塞），槽位满时只提示稍后重试，不踢出用户。
    """
    _ok, parsed, _exc = run_in_pdf_slot(lambda: cached_parse(filename, data))
    if not _ok:
        st.warning("⏳ " + pdf_slot_busy_message())
        return None
    if _exc is not None:
        st.session_state["parsed"] = None
        st.error(f"解析失败：{type(_exc).__name__}: {_exc}")
        return None
    return parsed


def display_frame(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """把诊断记录转成纯字符串表。

    route 记录里有 dict 参数、HTTP 状态又是 int/'-' 混合，直接交给
    st.dataframe 会触发 pyarrow 的类型推断失败，所以统一转成字符串。
    """
    rows = []
    for rec in records:
        item: Dict[str, str] = {}
        for key, value in rec.items():
            if isinstance(value, (dict, list, tuple)):
                item[key] = json.dumps(value, ensure_ascii=False)
            elif value is None:
                item[key] = ""
            else:
                item[key] = str(value)
        rows.append(item)
    return pd.DataFrame(rows)


def _card_meta(row: Any) -> str:
    """卡片头部的元信息串：年份 · 期刊 · 被引徽章。"""
    year = getattr(row, "year", None) or "年份未标注"
    journal = str(getattr(row, "journal", "") or "")
    cited = int(getattr(row, "cited_by_count", 0) or 0)
    bits = [str(year)]
    if journal:
        bits.append(journal[:40])
    line = " · ".join(bits)
    if cited > 0:
        line += f" · 📊 被引 {cited}"
    return line


def _outline_selected_ids() -> Optional[set]:
    """主题大纲卡片模式下收集「纳入」勾选的 internal_id；未勾选返回 None（自动 Top 5）。"""
    ids = {
        str(key).split("_sel_", 1)[1]
        for key in st.session_state
        if str(key).startswith("card_out_") and "_sel_" in str(key)
        and bool(st.session_state[key])
    }
    return ids or None


def render_paper_cards(rows_shown: List[Any], display_columns: List[str], key_prefix: str,
                       selectable: bool = True) -> Any:
    """📱 手机卡片视图（v2.0）：窄屏友好的逐篇卡片渲染。

    selectable=True（以文找文模式）：每卡带 导出/👍/👎 勾选框，返回与桌面表格
    同构的 DataFrame（internal_id + 三列 bool），下游导出与 M2/M3/M4 联动零改动。
    selectable=False（主题大纲模式）：每卡带「纳入」勾选框，返回勾选的 internal_id 集合
    （联动 M2/M3/M4 的 selected_ids）。每卡含前 4 项非空抽取结论（其余折叠）、
    真实 DOI / OA PDF 直链、单篇 GB/T 7714 引文复制。
    """
    from core.ranker import NOT_MENTIONED  # 局部导入避免顶层循环依赖

    picked_ids: set = set()
    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows_shown, 1):
        iid = str(row.internal_id)
        with st.container(border=True):
            st.markdown(f"**{idx}. {row.title}**")
            st.markdown(meta_pills_html(row), unsafe_allow_html=True)  # v2.1：胶囊徽章行
            ext: Dict[str, str] = dict(getattr(row, "extracted", {}) or {})
            items = [
                (col, str(val)) for col, val in ext.items()
                if str(val).strip() and str(val) != NOT_MENTIONED and col in display_columns
            ] or [
                (col, str(ext.get(col, ""))) for col in display_columns
                if str(ext.get(col, "")).strip() and str(ext.get(col, "")) != NOT_MENTIONED
            ]
            for col, val in items[:4]:
                st.markdown(kv_row_html(col, val), unsafe_allow_html=True)
            if len(items) > 4:
                with st.expander(f"其余 {len(items) - 4} 项结论"):
                    for col, val in items[4:]:
                        st.markdown(kv_row_html(col, val), unsafe_allow_html=True)
            links: List[str] = []
            if getattr(row, "oa_pdf_url", None):
                links.append(f"📄 [原文 PDF]({row.oa_pdf_url})")
            doi = str(getattr(row, "doi", "") or "")
            landing = str(getattr(row, "landing_url", "") or "")
            if doi:
                links.append(f"🔗 [DOI:{doi}](https://doi.org/{doi})")
            elif landing:
                links.append(f"🔗 [落地页]({landing})")
            if links:
                st.markdown("　".join(links))
            with st.expander("📎 引文（GB/T 7714）"):
                st.code(gbt7714_entry(row, idx), language=None)
            if selectable:
                ec1, ec2, ec3 = st.columns(3)
                with ec1:
                    exp = st.checkbox("导出", key=f"{key_prefix}_exp_{iid}")
                with ec2:
                    up = st.checkbox("👍", key=f"{key_prefix}_up_{iid}")
                with ec3:
                    down = st.checkbox("👎", key=f"{key_prefix}_dn_{iid}")
                records.append({"internal_id": iid, "导出": bool(exp), "👍": bool(up), "👎": bool(down)})
                if exp:
                    picked_ids.add(iid)
            else:
                if st.checkbox("✅ 纳入下方 M2/M3/M4 分析", key=f"{key_prefix}_sel_{iid}"):
                    picked_ids.add(iid)
    if selectable:
        import pandas as _pd

        frame = _pd.DataFrame(
            records or [{"internal_id": "", "导出": False, "👍": False, "👎": False}]
        )
        for box in ("导出", "👍", "👎"):
            frame[box] = frame[box].astype(bool)
        return frame
    return picked_ids


def render_summary_report(state: Dict[str, Any], user_need: str) -> None:
    """渲染「选中文献综合报告」：Part 1 总结 / Part 2 链接清单 / Part 3 导出。"""
    rows: List[Any] = list(state.get("rows") or [])
    resources: Dict[str, Dict[str, Any]] = state.get("resources") or {}
    summary = str(state.get("summary") or "")

    st.markdown("---")
    st.subheader("📄 选中文献综合报告")
    if state.get("error"):
        st.error(f"生成失败：{state['error']}")
        return

    counts = count_links(resources)
    st.caption(
        f"共 {len(rows)} 篇；开放获取 PDF {counts['pdf']} 篇、关联数据/代码直链 {counts['links']} 条。"
        "链接均由检索层按 DOI / 登录号抓取，模型未参与生成。"
    )

    st.markdown("#### Part 1 · 跨篇智能总结")
    st.markdown(summary or "（未生成）")

    st.markdown("#### Part 2 · 文献全文与关联数据下载清单")
    for index, row in enumerate(rows, 1):
        internal_id = str(getattr(row, "internal_id", "") or "")
        res = resources.get(internal_id) or {}
        title = str(getattr(row, "title", "") or "未命名文献")
        year = getattr(row, "year", None)
        st.markdown(f"**{index}. {title}**（{year or '年份未标注'}）")

        pdf = str(res.get("pdf_url") or getattr(row, "oa_pdf_url", "") or "")
        landing = str(res.get("landing_url") or getattr(row, "landing_url", "") or "")
        if pdf:
            st.markdown(f"📄 [原文 PDF]({pdf})")
        elif landing:
            st.markdown(f"📄 未找到开放获取版本（需机构权限）｜[DOI 跳转]({landing})")
        else:
            st.markdown("📄 未找到可用链接")

        links = [link for link in (res.get("data_links") or []) if link.get("url")]
        if links:
            for link in links:
                label = str(link.get("label") or link.get("source") or "直链")
                st.markdown(f"💾 [{label}]({link['url']})")
        else:
            source = data_source_text(row)
            tip = NO_LINK_TIP + (f"（摘要已提取 {source}）" if source else "")
            st.caption("💾 " + tip)
        st.markdown("")

    st.markdown("#### Part 3 · 一键打包导出")
    report_md = build_report_markdown(summary, rows, resources, user_need=user_need)
    c_dl, c_clr = st.columns([3, 1])
    with c_dl:
        st.download_button(
            "⬇️ 下载完整报告 (.md)",
            data=report_md.encode("utf-8"),
            file_name="lit_finder_report.md",
            mime="text/markdown",
            key="dl_summary_report",
        )
    with c_clr:
        if st.button("清空报告", key="btn_clear_summary"):
            st.session_state["summary_report"] = None
            st.session_state["summary_diag"] = {}
            st.rerun()

    res_diag = state.get("diag") or {}
    if res_diag:
        with st.expander("资源抓取诊断（Unpaywall / Europe PMC）"):
            if res_diag.get("routes"):
                st.dataframe(display_frame(res_diag["routes"]), hide_index=True, width="stretch")
            for note in res_diag.get("notes") or []:
                st.markdown(f"- {note}")


def render_diagnosis(diag: Optional[Dict[str, Any]], expand: bool = False) -> None:
    """顶部人话摘要 + 折叠的精准诊断详情（已脱敏，可一键复制）。"""
    if not diag:
        return
    message = str(diag.get("summary") or "诊断信息")
    if diag.get("severity") == "error":
        st.error(message)
    else:
        st.warning(message)

    suggestions = diag.get("suggestions") or []
    if suggestions:
        st.markdown("**排查建议**")
        for item in suggestions:
            st.markdown(f"- {item}")

    with st.expander("查看精准诊断详情", expanded=expand):
        counts = diag.get("counts") or {}
        if counts:
            st.markdown("**各路返回条数**")
            st.dataframe(
                pd.DataFrame([{"数据源": k, "条数": v} for k, v in counts.items()]),
                hide_index=True,
                width="stretch",
            )
        if diag.get("funnel"):
            st.markdown("**召回漏斗（每一步剩多少、剔除多少）**")
            st.dataframe(pd.DataFrame(diag["funnel"]), hide_index=True, width="stretch")
        if diag.get("routes"):
            st.markdown("**接口状态（请求参数已脱敏）**")
            st.dataframe(display_frame(diag["routes"]), hide_index=True, width="stretch")
        if diag.get("llm"):
            st.markdown("**LLM 异常分类**")
            st.dataframe(display_frame(diag["llm"]), hide_index=True, width="stretch")
        if diag.get("notes"):
            st.markdown("**过程说明**")
            for note in diag["notes"]:
                st.markdown(f"- {note}")

        st.caption("以下内容已自动脱敏（API Key / 邮箱已抹除），可直接全选复制反馈。")
        st.code(diagnose_text(diag, secret_list(cfg)), language="json")


# --------------------------------------------------------------------------- #
# session_state：所有状态集中初始化，避免 widget / 状态冲突
# --------------------------------------------------------------------------- #
def render_snowball_papers(papers: List[Any], empty_tip: str, scope: str = "snow") -> None:
    """滚雪球子标签页内的逐篇展示：角色标签 / 关联强度 / 年份 / 被引 / 真实链接。"""
    if not papers:
        st.caption(empty_tip)
        return
    for idx, paper in enumerate(papers, 1):
        year = getattr(paper, "year", None) or "年份未标注"
        cited = int(getattr(paper, "cited_by_count", 0) or 0)
        role = str(getattr(paper, "graph_role", "") or "")
        journal = str(getattr(paper, "journal", "") or "")
        st.markdown(
            f"**{getattr(paper, 'title', '') or '未命名文献'}**　{year}"
            + (f"　·　{journal}" if journal else "")
            + f"　·　被引 {cited}" + (f"　·　`{role}`" if role else "")
            + f"　·　{snowball_strength(paper)}")
        related = [str(s) for s in (getattr(paper, "connected_seeds", None) or []) if str(s)]
        if related:
            st.caption("关联种子：" + " ｜ ".join(related[:3]))
        links: List[str] = []
        pdf = str(getattr(paper, "oa_pdf_url", "") or "")
        landing = str(getattr(paper, "landing_url", "") or "")
        if pdf:
            links.append(f"📄 [原文 PDF]({pdf})")
        if landing:
            links.append(f"🔗 [DOI 跳转]({landing})")
        if links:
            st.markdown("　".join(links))
        _snow_key = f"bk_add_snow_{scope}_{idx}"
        if st.button("🧺 加入篮子", key=_snow_key):
            basket_add(paper, source="引文滚雪球")
        st.markdown("")


def render_snowball_block(rows: List[Any], selected_ids: Optional[set], key_prefix: str) -> None:
    """Step 3 的零成本滚雪球操作区：结果存 session_state，不随页面交互丢失。"""
    st.markdown("---")
    st.subheader("🕸️ 零成本引文滚雪球")
    sb1, sb2 = st.columns([1, 4])
    with sb1:
        render_mascot("search", 110)
    with sb2:
        st.caption("纯算法 + OpenAlex 免费接口：后向捞共被引经典，前向追最新施引。全链路 0 次大模型调用。")
        term_popover("snowball", "❓ 引文滚雪球 / 共被引")
    picked = [r for r in rows if getattr(r, "internal_id", "") in (selected_ids or set())]
    auto_pick = not picked
    seeds_source = list(rows)[:5] if auto_pick else picked[:10]
    clicked = st.button(
        "🕸️ 零成本引文滚雪球（挖共被引经典 & 最新追踪）",
        key=f"btn_snowball_{key_prefix}", width="stretch",
        help="以勾选的文献为种子（最多 10 篇）；未勾选时自动取当前结果 Top 5。不调用任何大模型。",
    )
    if clicked:
        if not seeds_source:
            st.warning("当前没有可用文献作为种子：请先跑出结果，或在表格里勾选几篇。")
        else:
            seeds = [{"doi": str(getattr(r, "doi", "") or ""),
                      "title": str(getattr(r, "title", "") or "")} for r in seeds_source]
            try:
                with st.spinner("沿引文网络滚动（0 次 LLM 调用）…"):
                    result = asyncio.run(citation_graph.run_citation_snowball(seeds, storage=storage))
            except Exception as exc:  # noqa: BLE001 - UI 层兜底，失败不污染旧结果
                st.session_state["snowball_result"] = None
                st.session_state["snowball_note"] = ""
                st.error(f"滚雪球失败：{type(exc).__name__}: {exc}")
            else:
                st.session_state["snowball_result"] = result
                st.session_state["snowball_note"] = (
                    f"未勾选文献，已自动取当前结果 Top {len(seeds_source)} 作为种子。"
                    if auto_pick else f"以勾选的 {len(seeds_source)} 篇为种子。")
                st.rerun()

    result = st.session_state.get("snowball_result")
    if result is None:
        return
    note = str(st.session_state.get("snowball_note") or "")
    if note:
        st.caption(note)
    st.caption(snowball_caption(result))
    for warning in (getattr(result, "diagnostics", {}) or {}).get("warnings") or []:
        st.warning(str(warning))
    tab_back, tab_fwd = st.tabs(["🏛️ 共被引经典（后向参考）", "🚀 最新前沿（前向施引）"])
    with tab_back:
        render_snowball_papers(result.backward_papers,
                               "没有挖到共被引文献：种子可能缺少 references 或全被过滤。",
                               scope=f"back_{key_prefix}")
    with tab_fwd:
        render_snowball_papers(result.forward_papers,
                               "没有挖到近年前沿文献：可放宽 recent_years 或改用有 DOI 的种子。",
                               scope=f"fwd_{key_prefix}")
    mined = list(result.backward_papers) + list(result.forward_papers)
    if mined:
        st.markdown("**滚雪球文献标准引文（可直接复制）**")
        style = st.radio("引文样式", STYLE_KEYS, format_func=lambda k: STYLE_LABELS.get(k, k),
                         horizontal=True, key=f"cite_style_snow_{key_prefix}")
        st.code(reference_list(mined, style, number_by_global=False), language="text")
        st.download_button("⬇️ 下载滚雪球 .bib", data=to_bibtex_aligned(mined).encode("utf-8"),
                           file_name="lit_finder_snowball.bib", mime="application/x-bibtex",
                           key=f"dl_snow_{key_prefix}")
        st.caption("引文由代码按 OpenAlex 真实元数据拼装，模型未参与；链接均来自接口原始字段。")


def _row_paper_payload(row: Any) -> Dict[str, Any]:
    """结果行 -> 深度抽表白名单（只给 DOI/标题/OA 链接，摘要由本地库补齐）。"""
    return {"doi": str(getattr(row, "doi", "") or ""),
            "title": str(getattr(row, "title", "") or ""),
            "oa_pdf_url": str(getattr(row, "oa_pdf_url", "") or "")}


def render_deep_extract_block(rows: List[Any], selected_ids: Optional[set], key_prefix: str) -> None:
    """M3：全文深度抽表 + 句级溯源。本地解析/路由 0 LLM，仅最后一跳按需抽表。"""
    st.markdown("---")
    st.subheader("🔬 全文深度抽表与句级溯源")
    de1, de2 = st.columns([1, 4])
    with de1:
        render_mascot("reading", 110)
    with de2:
        st.caption(
            "PDF 解析、表格还原与证据路由全部在本地完成（0 次模型调用）；只有最后一步抽表按需调用 1 次，"
            "且每条结论都附带可回查 SQLite 原文的坐标（如 p4#2 / T1）。"
        )
        term_popover("provenance", "❓ 句级溯源")
    picked = [r for r in rows if getattr(r, "internal_id", "") in (selected_ids or set())]
    auto_pick = not picked
    target_rows = (list(rows)[:5] if auto_pick else picked)[:5]
    if not target_rows:
        st.caption("当前没有可用文献：请先跑出结果，或在表格里勾选几篇。")
        return
    if len(picked) > 5:
        st.caption(f"已勾选 {len(picked)} 篇，本功能单批上限 5 篇，只处理前 5 篇。")

    with st.expander("📎 为没有 OA 全文的文献补传本地 PDF（可选）"):
        labels = {str(getattr(r, "internal_id", "")): (str(getattr(r, "title", ""))[:60] or "未命名")
                  for r in target_rows}
        target_id = st.selectbox("挂载到哪篇文献", list(labels),
                                 format_func=lambda i: labels.get(i, i),
                                 key=f"pdf_pick_{key_prefix}")
        if CLOUD_MODE:
            _local_max = None
            _cq = pdf_session_quota(cloud=True)
            st.caption(f"🔒 云端模式上限已锁死：单份 ≤ {_cq['max_file_mb']:.0f}MB、"
                       f"会话 ≤ {_cq['max_files']:.0f} 份且累计 ≤ {_cq['max_total_mb']:.0f}MB"
                       "（任何输入都无法调大）。")
        else:
            seed_widget("local_pdf_max_mb", 50.0)
            _local_max = float(st.slider("本地单份 PDF 上限（MB）", 5.0, 50.0, step=5.0,
                                         key="local_pdf_max_mb",
                                         help="本地模式可在 5~50MB 间调节；会话累计上限固定 50MB，"
                                              "超出按 FIFO 自动淘汰最早上传的文件。"))
        upload = st.file_uploader("上传 PDF（仅本次会话使用，解析入库后临时文件即删）",
                                  type=["pdf"], key=f"pdf_up_{key_prefix}")
        if upload is not None and target_id:
            row = next((r for r in target_rows if str(getattr(r, "internal_id", "")) == target_id), None)
            if row is not None:
                paper_key = make_paper_key(_row_paper_payload(row))
                data = upload.getvalue()
                kept, dropped, notice = evict_pdf_uploads(
                    list((st.session_state.get("pdf_uploads") or {}).items()),
                    (paper_key, data),
                    cloud=CLOUD_MODE, local_max_mb=_local_max,
                )
                if not kept or (kept[-1][0] != paper_key):
                    st.error(notice)  # 单文件超限被拒：未挂载
                else:
                    st.session_state["pdf_uploads"] = dict(kept)
                    if dropped:
                        st.warning(notice)
                    else:
                        st.caption(notice)
                    st.caption(f"已挂载 → `{paper_key}`，下次点击抽表时解析。")
        uploaded = st.session_state.get("pdf_uploads") or {}
        if uploaded:
            _total_mb = sum(len(v) for v in uploaded.values()) / (1024 * 1024)
            _quota = pdf_session_quota(cloud=CLOUD_MODE, local_max_mb=_local_max)
            _files_label = f"{_quota['max_files']:.0f} 份" if _quota["max_files"] < 1e8 else "不限份数"
            st.caption(f"当前会话已补传 {len(uploaded)} 份 PDF，共 {_total_mb:.1f}MB"
                       f"（配额：{_files_label} / 累计 {_quota['max_total_mb']:.0f}MB"
                       f"，超限按 FIFO 自动淘汰）。")
            if st.button("🧹 清空已缓存 PDF", key=f"btn_clear_pdf_{key_prefix}", width="stretch"):
                st.session_state["pdf_uploads"] = {}
                st.success("已清空本次会话补传的全部 PDF 字节。")
                st.rerun()

    clicked = st.button(
        "🔬 全文深度抽表与句级溯源（限勾选 ≤5 篇）",
        key=f"btn_deep_{key_prefix}", width="stretch",
        help="本地解析 PDF → 混合证据路由 → 一次模型抽表 → 坐标回查原文；未勾选时自动取 Top 5。",
    )
    if clicked:
        cols = [str(c) for c in (st.session_state.get("eval_columns") or columns) if str(c).strip()]
        if not llm_gate("全文深度抽表与句级溯源"):
            cols = []
        if not cols:
            st.warning("抽取列为空：请先在 Step 1 配置抽取列。")
        else:
            diag: Dict[str, Any] = {"warnings": []}
            papers = [_row_paper_payload(r) for r in target_rows]
            # v2.2：PDF 重任务并发槽位（非阻塞）。槽位满只提示稍后重试，绝不把用户踢出会话。
            _pdf_job = lambda: asyncio.run(  # noqa: E731 - 一次性闭包，保持原有调用链不变
                rk.deep_extract_with_provenance(
                    papers, cols, storage,
                    pdf_bytes_map=dict(st.session_state.get("pdf_uploads") or {}),
                    diagnostics=diag, llm=make_llm(cfg),
                )
            )
            with st.spinner("本地解析 PDF → 证据路由 → 模型抽表 → 坐标核验…"):
                _slot_ok, result, _slot_exc = run_in_pdf_slot(_pdf_job)
            if not _slot_ok:
                st.warning("⏳ " + pdf_slot_busy_message())
            elif _slot_exc is not None:  # UI 兜底，失败不污染旧结果
                st.session_state["deep_extract_result"] = None
                st.session_state["deep_extract_note"] = ""
                st.error(f"深度抽表失败：{type(_slot_exc).__name__}: {_slot_exc}")
            else:
                st.session_state["deep_extract_result"] = {"papers": result, "diag": diag,
                                                           "auto": auto_pick}
                st.session_state["deep_extract_note"] = (
                    f"未勾选文献，已自动取当前结果 Top {len(target_rows)}。" if auto_pick
                    else f"以勾选的 {len(target_rows)} 篇为目标。")
                st.rerun()

    payload = st.session_state.get("deep_extract_result")
    if not payload:
        return
    note = str(st.session_state.get("deep_extract_note") or "")
    if note:
        st.caption(note)
    diag_out = payload.get("diag") or {}
    st.caption(
        f"模型调用 {int(diag_out.get('llm_calls', 0))} 次 ｜ 缓存命中 {int(diag_out.get('cache_hits', 0))} ｜ "
        f"新解析全文 {int(diag_out.get('parsed_fulltext', 0))} 篇 ｜ "
        f"摘要兜底 {int(diag_out.get('abstract_fallbacks', 0))} 篇 ｜ "
        f"拦截伪造坐标 {int(diag_out.get('hallucinated_refs', 0))} 条"
    )
    for warning in (diag_out.get("warnings") or [])[:4]:
        st.warning(str(warning))
    if not payload.get("papers"):
        st.caption("没有可展示的抽表结果。")
        return
    for entry in payload["papers"]:
        tag = "仅摘要兜底" if entry.get("source_type") == "abstract_fallback" else "全文"
        st.markdown(f"**{entry.get('title')}**　·　{tag}　·　"
                    f"核验 {entry.get('verified_count', 0)}/{entry.get('cell_count', 0)} 条")
        frame = pd.DataFrame([
            {"抽取列": cell["column"],
             "结论": cell["value"],
             "坐标": (f"[{cell['evidence_ref']}]" if cell["evidence_ref"]
                      else ("[仅摘要]" if entry.get("source_type") == "abstract_fallback" else "—")),
             "页码": cell["page_num"] or "—",
             "章节": cell["section"] or "—",
             "核验": "✅ 已回查原文" if cell["verified"] else "⚠️ 未核验"}
            for cell in entry.get("cells") or []
        ])
        st.dataframe(frame, hide_index=True, width="stretch")
        _cells = [c for c in (entry.get("cells") or []) if str(c.get("value") or "").strip()]
        if _cells:
            render_translate_block(
                "\n".join(f"{i}. [{c['column']}] {c['value']}" for i, c in enumerate(_cells, 1)),
                key=f"deep_c_{key_prefix}_{abs(hash(str(entry.get('title')))) % 99999}",
                label="🌐 翻译本篇结论为中文（按需，命中缓存 0 调用）")
        with st.expander(f"原文溯源核对：{str(entry.get('title'))[:48]}"):
            shown = 0
            for cell in entry.get("cells") or []:
                if cell["verified"]:
                    shown += 1
                    st.markdown(f"- `{cell['evidence_ref']}`（第 {cell['page_num']} 页 · "
                                f"{cell['section']}）{cell['quote_text'][:220]}")
                else:
                    st.caption(f"- {cell['column']}：未核验（无可用原文坐标，结论不引用）")
            _quotes = [c for c in (entry.get("cells") or [])
                       if c.get("verified") and str(c.get("quote_text") or "").strip()]
            if _quotes:
                render_translate_block(
                    "\n".join(f"[{c['evidence_ref']}｜第{c['page_num']}页｜{c['section']}] "
                              f"{str(c['quote_text'])[:800]}" for c in _quotes),
                    key=f"deep_q_{key_prefix}_{abs(hash(str(entry.get('title')))) % 99999}",
                    label="🌐 翻译原文段落为中文（方法/结果段落，按需触发）")
            if not shown:
                st.caption("本篇没有通过核验的原文原句。")
            for table in entry.get("tables") or []:
                st.markdown(f"**{table.get('table_ref')}**　{table.get('caption') or ''}")
                st.markdown(str(table.get("markdown") or ""))
                st.download_button(
                    f"⬇️ 下载 {table.get('table_ref')} (.csv)",
                    data=str(table.get("csv_text") or "").encode("utf-8-sig"),
                    file_name=f"{str(table.get('table_ref'))}.csv", mime="text/csv",
                    key=f"dl_tbl_{key_prefix}_{table.get('table_id')}",
                )
        st.markdown("")


def _analysis_payload(row: Any) -> Dict[str, Any]:
    """结果行 -> 分析白名单（顺序即 `[1]..[N]`；抽取结论随行带入，摘要由本地库补齐）。"""
    return {"doi": str(getattr(row, "doi", "") or ""), "title": str(getattr(row, "title", "") or ""),
            "year": getattr(row, "year", None), "landing_url": str(getattr(row, "landing_url", "") or ""),
            "oa_pdf_url": str(getattr(row, "oa_pdf_url", "") or ""),
            "extracted": dict(getattr(row, "extracted", {}) or {})}


def _ref_labels(papers: Dict[int, Dict[str, Any]], nums: List[int]) -> str:
    """`[1] 标题` 形式的文献标签（标题来自雷达结果的编号对照表，模型未参与）。"""
    return "、".join(f"[{n}] {str((papers.get(n) or {}).get('title') or '')[:30]}" for n in nums or [])


def render_conflict_radar_block(rows: List[Any], selected_ids: Optional[set], key_prefix: str) -> None:
    """M4 功能 A：共识/冲突雷达。证据压缩与编号回填全在本地，仅 1 次合并模型调用。"""
    st.markdown("---")
    st.subheader(f"{AI_MARK} ⚖️ 学术共识与冲突雷达")
    cr1, cr2 = st.columns([1, 4])
    with cr1:
        render_mascot("idea", 110)
    with cr2:
        st.caption("每篇只送 ≤150 词核心结论，合并为 1 次模型分析；模型只给局部编号，"
                   "标题 / 年份 / DOI 由代码回填，越界编号（如 [99]）直接过滤，同输入二次 0 Token。")
        term_popover("radar", "❓ 共识 / 冲突雷达")
    picked = [r for r in rows if getattr(r, "internal_id", "") in (selected_ids or set())]
    auto_pick = not picked
    targets = (picked or list(rows))[:8]
    if not targets:
        st.caption("当前没有可用文献：请先跑出结果，或在表格里勾选几篇。")
        return
    if len(picked) > 8:
        st.caption(f"已勾选 {len(picked)} 篇，本功能单批上限 8 篇，只分析前 8 篇。")
    clicked = st.button(
        "⚖️ 学术共识与冲突雷达（限勾选 ≤8 篇）", key=f"btn_radar_{key_prefix}", width="stretch",
        help="勾选文献的核心结论压缩成 ≤150 词/篇 → 1 次模型分析 → 编号回填真实元数据；未勾选自动取 Top 5。")
    if clicked:
        if not llm_gate("学术共识与冲突雷达"):
            diag = {}
        else:
            diag: Dict[str, Any] = {"warnings": []}
            topic = str(st.session_state.get("submitted_req") or st.session_state.get("topic_in") or "").strip()
            try:
                with st.spinner("压缩证据 → 单次模型分析 → 编号核验回填…"):
                    result = asyncio.run(academic.analyze_consensus_and_conflicts(
                        [_analysis_payload(row) for row in targets], storage, topic=topic,
                        diagnostics=diag, llm=make_llm(cfg)))
            except Exception as exc:  # noqa: BLE001 - UI 兜底，失败不污染旧结果
                st.session_state["conflict_radar"] = None
                st.error(f"共识雷达失败：{type(exc).__name__}: {exc}")
            else:
                st.session_state["conflict_radar"] = dict(
                    result=result, auto=auto_pick,
                    note=f"未勾选文献，已自动取当前结果 Top {len(targets)}。" if auto_pick
                    else f"以勾选的 {len(targets)} 篇为分析样本。")
                st.rerun()

    payload = st.session_state.get("conflict_radar")
    if not payload:
        return
    result = payload.get("result") or {}
    if payload.get("note"):
        st.caption(payload["note"])
    diag_out = result.get("diagnostics") or {}
    st.caption(
        f"模型调用 {int(diag_out.get('llm_calls', 0))} 次 ｜ 缓存命中 {int(diag_out.get('cache_hits', 0))} ｜ "
        f"过滤非法编号 {int(diag_out.get('filtered_refs', 0))} 个 ｜ "
        f"证据不足丢弃 {int(diag_out.get('filtered_points', 0))} 条"
    )
    for warning in (diag_out.get("warnings") or [])[:4]:
        st.warning(str(warning))
    if result.get("message"):
        st.info(str(result["message"]))
    papers = {int(p["ref"]): p for p in result.get("papers") or [] if p.get("ref")}
    if result.get("consensus_points"):
        st.markdown("**学界共识**")
        st.markdown(
            '<span class="lf-legend-dot lf-dot-green"></span>共识（结论一致）　'
            '<span class="lf-legend-dot lf-dot-amber"></span>异质性警示（样本/口径分歧，小样本强结论自动降级）　'
            '<span class="lf-legend-dot lf-dot-pink"></span>冲突（结论相左）',
            unsafe_allow_html=True,
        )
        st.dataframe(pd.DataFrame([
            {"共识结论": point["claim"], "证据强度": point["strength"],
             "异质性警示": point.get("heterogeneity_note") or "研究口径基本一致",
             "支撑文献": "、".join(f"[{r}]" for r in point["supporting_refs"]),
             "依据": point.get("summary") or "—"}
            for point in result["consensus_points"]]), hide_index=True, width="stretch")
    else:
        st.caption("未提炼出可靠共识。")
    conflicts = result.get("conflict_points") or []
    if conflicts:
        st.markdown("**学术冲突与归因**")
        for num, point in enumerate(conflicts, 1):
            with st.container(border=True):
                st.markdown(f"**{num}. {point['topic']}**　·　归因：`{point['attribution']}`")
                st.markdown(f"- 观点 A：{point['side_a']['stance']}（{_ref_labels(papers, point['side_a']['refs'])}）")
                st.markdown(f"- 观点 B：{point['side_b']['stance']}（{_ref_labels(papers, point['side_b']['refs'])}）")
                st.caption(str(point.get("explanation") or ""))
    else:
        st.caption("未发现需要标注的直接冲突。")
    if result.get("research_gaps"):
        st.markdown("**研究空白**")
        for gap in result["research_gaps"]:
            st.markdown(f"- {gap}")
    if result.get("markdown"):
        st.download_button("⬇️ 下载共识/冲突报告 (.md)", data=str(result["markdown"]).encode("utf-8"),
                           file_name="lit_finder_conflict_radar.md", mime="text/markdown",
                           key=f"dl_radar_{key_prefix}")


def render_factcheck_block(rows: List[Any], selected_ids: Optional[set], key_prefix: str) -> None:
    """M4 功能 B：草稿引文体检。正则与越界判定 0 LLM，合法引用合并为 1 次批量核验。"""
    st.markdown("---")
    with st.expander("🩺 草稿引文体检（核查 [1][2] 是否张冠李戴）", expanded=False):
        st.caption("引用编号自动绑定当前结果顺序（勾选优先，未勾选取前 10 篇）。越界编号由代码 0 Token 判错，"
                   "合法引用按篇取精准证据后合并为 1 次核验，模型给的坐标一律回查 SQLite。")
        picked = [r for r in rows if getattr(r, "internal_id", "") in (selected_ids or set())]
        bound = (picked or list(rows))[:10]
        if not bound:
            st.caption("当前没有可用参考文献：请先跑出结果，或在表格里勾选几篇。")
            return
        st.markdown("**编号对照（草稿里的 [1]..[N] 即下表顺序）**")
        st.dataframe(pd.DataFrame([
            {"编号": f"[{num}]", "标题": str(getattr(row, "title", ""))[:48],
             "年份": getattr(row, "year", None) or "—", "DOI": str(getattr(row, "doi", "") or "—")}
            for num, row in enumerate(bound, 1)]), hide_index=True, width="stretch")
        draft = st.text_area("粘贴草稿正文（支持 [1] / [1, 2] / [1-3] 引用标注）",
                             key=f"draft_{key_prefix}", height=170,
                             placeholder="例：该方法的精度在多项研究中一致[1, 2]，但样本量普遍偏小[3]。")
        clicked = st.button("🩺 开始体检", key=f"btn_factcheck_{key_prefix}", width="stretch")
        if clicked:
            if not llm_gate("草稿引文体检"):
                pass  # llm_gate 已渲染解锁提示
            elif not str(draft or "").strip():
                st.warning("请先粘贴含引用标注的草稿正文。")
            else:
                diag_fc: Dict[str, Any] = {"warnings": []}
                try:
                    with st.spinner("正则解析引用 → 精准证据 → 单次批量核验 → 坐标回查…"):
                        result_fc = asyncio.run(academic.check_draft_citations(
                            draft, [_analysis_payload(row) for row in bound], storage,
                            diagnostics=diag_fc, llm=make_llm(cfg)))
                except Exception as exc:  # noqa: BLE001 - UI 兜底
                    st.session_state["factcheck_result"] = None
                    st.error(f"引文体检失败：{type(exc).__name__}: {exc}")
                else:
                    st.session_state["factcheck_result"] = result_fc
                    st.rerun()

        report = st.session_state.get("factcheck_result")
        if not report:
            return
        stats_out = report.get("stats") or {}
        diag_fc = report.get("diagnostics") or {}
        fc1, fc2 = st.columns([1, 5])
        with fc1:
            render_mascot("done", 72)
        with fc2:
            st.caption("🩺 体检完成：以下按草稿中的论断逐条给出判定；「未核验」结论请回原文确认后再引用。")
        cols = st.columns(5)
        for column, (label, key) in zip(cols, (("论断", "claims"), ("完全支持", "完全支持"),
                                              ("过度推断", "部分支持/过度推断"),
                                              ("与原文矛盾", "与原文矛盾"), ("越界引用", "越界引用"))):
            column.metric(label, int(stats_out.get(key, 0)))
        st.caption(
            f"引用 {int(stats_out.get('citations', 0))} 处 ｜ 证据不足 {int(stats_out.get('证据不足', 0))} ｜ "
            f"模型调用 {int(diag_fc.get('llm_calls', 0))} 次 ｜ 缓存命中 {int(diag_fc.get('cache_hits', 0))} ｜ "
            f"原文坐标核验 {int(diag_fc.get('verified_refs', 0))} 条"
        )
        for warning in (diag_fc.get("warnings") or [])[:4]:
            st.warning(str(warning))
        if not report.get("claims"):
            st.caption("草稿里没有解析到任何 `[n]` 形式的引用标注。")
            return
        icons = {"完全支持": "✅", "部分支持/过度推断": "⚠️", "与原文矛盾": "❌", "证据不足": "❔", "越界引用": "🚫"}
        for group in report["claims"]:
            with st.container(border=True):
                st.markdown(f"**{group['claim_id']}　{str(group['sentence'])[:110]}**")
                if group.get("skipped"):
                    st.caption("超出单次体检上限，本条未送模型核验。")
                    continue
                for item in group.get("items") or []:
                    icon = icons.get(str(item.get("verdict")), "•")
                    st.markdown(f"- {icon} [{item['ref_num']}] **{item['verdict']}**　{item.get('reason') or ''}")
                    if item.get("supported_part"):
                        st.caption(f"✅ 原文支持片段：{item['supported_part']}")
                    if item.get("unsupported_part"):
                        st.caption(f"⚠️ 过度推断/超范围片段：{item['unsupported_part']}")
                    if item.get("quote_text"):
                        st.caption(f"原文（`{item['evidence_ref']}` · 第 {item.get('page_num')} 页 · "
                                   f"{item.get('section')}）：{str(item['quote_text'])[:220]}")
                    elif item.get("evidence_ref"):
                        st.caption(f"坐标 `{item['evidence_ref']}` 未能回查原文，已作废。")
                    if item.get("suggestion"):
                        st.caption(f"建议：{item['suggestion']}")
        if report.get("markdown"):
            st.download_button("⬇️ 下载体检报告 (.md)", data=str(report["markdown"]).encode("utf-8"),
                               file_name="lit_finder_factcheck.md", mime="text/markdown",
                               key=f"dl_factcheck_{key_prefix}")



def render_translate_block(text: str, key: str, label: str = "🌐 翻译为中文（学术保真）") -> None:
    """按需学术翻译（v2.0）：点击才调用模型，(原文哈希+目标语言+模型) 缓存命中 0 调用，
    中英对照展示；云端免 Key 模式走 llm_gate 友好提示，未配 Key 时降级提示不报错。"""
    clean = str(text or "").strip()
    if not clean:
        return
    label = str(label).strip()
    if not label.startswith(AI_MARK):  # v2.1：全站 AI 微标识统一前缀
        label = f"{AI_MARK} {label}"
    if not st.button(label, key=f"btn_tr_{key}", width="stretch"):
        return
    if not llm_gate("按需学术翻译"):
        return
    with st.spinner("翻译中…（重复查看命中缓存，0 次模型调用）"):
        res = translate_academic(clean, llm=make_llm(cfg), storage=storage)
    if res.get("ok"):
        st.markdown(f"**{AI_MARK} 中文译文（术语/统计指标保留原文）**")
        _safe_html = (
            str(res.get("translation") or "")
            .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace("\n", "<br>")
        )
        st.markdown(f'<div class="lf-translate-box">{_safe_html}</div>', unsafe_allow_html=True)
        with st.expander("🇬🇧 查看原文对照", expanded=False):
            st.write(clean)
        st.caption("✅ 缓存命中，本次 0 次模型调用" if res.get("cached")
                   else "已写入缓存：重复查看不再调用模型")
    else:
        st.warning(f"⚠️ {res.get('reason') or '翻译暂不可用'}")


def render_lookup_tab() -> None:
    """v1.6.1：精准查单篇。DOI / PMID / 标题直查，全程 0 次大模型调用。"""
    term_popover("lookup", "❓ 0-LLM 精准直查是什么")
    st.caption(
        "输入 DOI、`https://doi.org/...` 链接、PMID（`PMID:12345678` 或纯数字）或论文标题，"
        "一行一条（最多 5 条）。本地库命中直接返回；未命中并发查 OpenAlex + PubMed，"
        "标题按归一化相似度打分，< 0.60 会醒目提示「未精确命中」。全程 0 LLM 调用。"
    )
    st.info(
        "💡 **输入建议**：请直接输入**纯净的 DOI**（如 `10.1080/22221751.2024.2302837`）、"
        "PMID 或**完整论文标题**；避免夹带「EMI 2024：」「文献 3」等前缀、编号或额外备注，"
        "否则会因无法精确匹配而误报「未精确命中」。"
    )
    raw_queries = st.text_area(
        "查询列表（一行一条）", key="lookup_input", height=120,
        placeholder="例：\n10.1038/nature12373\nPMID:31641003\nNanodiamond thermometry in living cells",
    )
    lc, bc = st.columns([1, 3])
    with lc:
        limit_pick = st.slider("每条返回候选数", 1, 10, 5, key="lookup_limit")
    with bc:
        clicked = st.button("🔎 精准直查", key="btn_lookup", width="stretch")
    if clicked:
        queries = [line.strip() for line in str(raw_queries or "").splitlines() if line.strip()]
        if not queries:
            st.warning("请先输入至少一条 DOI / PMID / 标题。")
        else:
            diag_lk: Dict[str, Any] = {"warnings": []}
            try:
                with st.spinner("本地库 → OpenAlex + PubMed 并发直查（0 LLM）…"):
                    result_lk = asyncio.run(rv.lookup_papers_batch(
                        queries, storage=storage, limit=int(limit_pick), diagnostics=diag_lk,
                        email=str(cfg.get("email") or ""), pubmed_enabled=bool(ec.enable_pubmed),
                        enrich_pdf=True))
            except Exception as exc:  # noqa: BLE001 - UI 兜底
                st.session_state["lookup_result"] = None
                st.error(f"精准直查失败：{type(exc).__name__}: {exc}")
            else:
                st.session_state["lookup_result"] = result_lk

    report_lk = st.session_state.get("lookup_result")
    if not report_lk:
        return
    if int(report_lk.get("truncated") or 0):
        st.warning(f"单批上限 5 条，已截断 {report_lk['truncated']} 条。")
    diag_lk = report_lk.get("diagnostics") or {}
    st.caption(f"本次直查 0 次大模型调用 ｜ 远程检索 {'已用' if report_lk.get('used_remote') or diag_lk.get('used_remote') else '未用（本地命中）'}")
    for query_result in report_lk.get("queries") or []:
        st.markdown(f"#### 查询：`{str(query_result.get('query'))[:80]}`")
        if not query_result.get("exact_hit"):
            lk_m1, lk_m2 = st.columns([1, 5])
            with lk_m1:
                render_mascot("empty", 96)
            with lk_m2:
                st.warning(str(query_result.get("message") or "未找到完全匹配文献，请核对候选。"))
                st.caption("排查建议：直接粘贴纯净 DOI（如 `10.1038/nature12373`）或完整论文标题，"
                           "去掉「EMI 2024：」等前缀编号再试一次。")
        for num, cand in enumerate(query_result.get("candidates") or [], 1):
            score = float(cand.get("match_score") or 0)
            badge = "🟢" if str(cand.get("match_label")) == "精确匹配" else (
                "🟡" if str(cand.get("match_label")) == "高相似" else "⚪")
            title = str(cand.get("title") or "")
            meta_bits = [str(cand.get("year") or "年份未知")]
            if cand.get("journal"):
                meta_bits.append(str(cand["journal"]))
            if cand.get("authors"):
                meta_bits.append("、".join(cand["authors"][:3]) + (" 等" if len(cand["authors"]) > 3 else ""))
            meta_bits.append(f"被引 {int(cand.get('cited_by_count') or 0)}")
            with st.container(border=True):
                st.markdown(f"{badge} **{num}. {title or '（无标题）'}**　·　匹配度 `{score:.2f}` {cand.get('match_label') or ''}")
                st.caption(" · ".join(meta_bits))
                links = []
                if cand.get("doi"):
                    links.append(f"[DOI:{cand['doi']}](https://doi.org/{cand['doi']})")
                if cand.get("landing_url"):
                    links.append("[原文页面](" + str(cand["landing_url"]) + ")")
                if cand.get("oa_pdf_url"):
                    links.append("[📄 OA PDF 直链](" + str(cand["oa_pdf_url"]) + ")")
                if links:
                    st.markdown("　".join(links))
                with st.expander("摘要", expanded=False):
                    st.write(str(cand.get("abstract") or "（无摘要）"))
                    render_translate_block(str(cand.get("abstract") or ""),
                                           key=f"lk_abs_{num}_{abs(hash(title)) % 99999}",
                                           label="🌐 翻译摘要为中文（按需，命中缓存 0 调用）")
                row_cls = ResultRow(
                    internal_id=str(cand.get("paper_key") or ""),
                    title=title, year=cand.get("year"), journal=cand.get("journal"),
                    authors=list(cand.get("authors") or []), source=str(cand.get("source") or "lookup"),
                    doi=str(cand.get("doi") or "") or None,
                    landing_url=str(cand.get("landing_url") or ""),
                    oa_pdf_url=str(cand.get("oa_pdf_url") or "") or None,
                )
                btn1, btn2, btn3 = st.columns(3)
                if btn1.button("➕ 加入 Step 3 工作台", key=f"lk_add_{num}_{abs(hash(title)) % 99999}",
                               width="stretch"):
                    rows_now = list(st.session_state.get("rows") or [])
                    if any(getattr(r, "internal_id", "") == row_cls.internal_id for r in rows_now):
                        btn1.caption("已在工作台中，无需重复添加。")
                    else:
                        rows_now.append(row_cls)
                        st.session_state["rows"] = rows_now
                        btn1.success("已加入 Step 3 工作台（未精排列留空，可参与滚雪球 / 全文抽表 / 雷达 / 体检）。")
                if btn2.button("🌱 设为种子以文找文", key=f"lk_seed_{num}_{abs(hash(title)) % 99999}",
                               width="stretch"):
                    if cand.get("doi"):
                        st.session_state["seed_doi_in"] = str(cand["doi"])
                    else:
                        st.session_state["seed_title_in"] = title
                    st.session_state["submitted_doi"] = str(cand.get("doi") or "")
                    st.session_state["submitted_title"] = title
                    st.toast("已设为种子：切到「填 DOI/标题找相似」标签页发起相似扩搜。")
                if btn3.button("🧺 加入篮子", key=f"lk_basket_{num}_{abs(hash(title)) % 99999}",
                               width="stretch", help="攒进左侧篮子，最后一并导出引文或打包全文"):
                    basket_add(row_cls, source="精准直查")
                with st.expander("📎 标准引文（GB/T 7714 / APA 7）", expanded=False):
                    cc1, cc2 = st.columns(2)
                    with cc1:
                        st.caption("**GB/T 7714**")
                        st.code(gbt7714_entry(row_cls, num), language=None)
                    with cc2:
                        st.caption("**APA 7**")
                        st.code(apa_entry(row_cls, num), language=None)


def init_state() -> None:
    # 会话版本戳：schema 一改，旧会话里的 SearchPlan / ResultRow 就是「旧类实例」，
    # 新代码按新字段访问会直接 AttributeError。这里先整体丢弃旧状态再重建。
    if st.session_state.get("state_ver") != APP_STATE_VERSION:
        for key in _VERSIONED_KEYS:
            st.session_state.pop(key, None)
        # v2.3.3：os_* 是动态键，不在 _VERSIONED_KEYS 里，升级时一并清掉
        clear_outline_widgets()
        st.session_state["state_ver"] = APP_STATE_VERSION

    defaults: Dict[str, object] = {
        "stage": 1,
        "plan": None,
        "bundle": None,
        "ranking": None,
        "rows": [],
        "eval_cache": {},
        "feedback": {},
        "preset": "general",
        "cols_area": "\n".join(PERSPECTIVES["general"].extraction_columns),
        "submitted_doi": "",
        "submitted_title": "",
        "submitted_req": "",
        "last_counts": {},
        "rerank_notice": "",
        "diag": {},
        "parsed": None,
        "parsed_src": None,
        "eval_columns": [],
        "summary_report": None,
        "summary_diag": {},
        "mode": "seed",
        "outline_plan": None,
        "outline_draft": [],
        "outline_rows": [],
        "outline_bundle": None,
        "outline_diag": {},
        "outline_counts": {},
        "topic_in": "",
        "paper_type_in": PAPER_TYPES[0],
        "split_in": True,
        "target_in": 5,
        "snowball_result": None,
        "snowball_note": "",
        "deep_extract_result": None,
        "deep_extract_note": "",
        "pdf_uploads": {},
        "conflict_radar": None,
        "factcheck_result": None,
        "paper_basket": {},
        "basket_style": "gbt7714",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def on_preset_change() -> None:
    key = st.session_state["preset_sel"]
    st.session_state["preset"] = key
    st.session_state["cols_area"] = "\n".join(PERSPECTIVES[key].extraction_columns)


def get_config_manager() -> ConfigManager:
    """配置中心单例：挂在 session_state，随会话版本一起重建。"""
    mgr = st.session_state.get("config_manager")
    if not isinstance(mgr, ConfigManager):
        mgr = ConfigManager(persist_path=CONFIG_FILE)
        if not CONFIG_FILE.exists():
            # 首次创建：把 .env 的数据源开关播种进配置，保持与 v1.2 行为一致
            mgr.seed(
                {
                    "enable_pubmed": os.getenv("ENABLE_PUBMED", "1") != "0",
                    "extract_columns": list(
                        PERSPECTIVES[st.session_state.get("preset", "general")].extraction_columns
                    ),
                }
            )
        st.session_state["config_manager"] = mgr
    return mgr


def open_local_storage() -> Optional[Any]:
    """初始化本地库单例（M1）；云端模式改用会话私有临时库（v2.0 零串号）。

    retrievers / ranker 通过 `peek_storage()` 复用这个单例：只有这里建库，
    单测与冷启动都不会落盘。数据库不可用时只降级，不影响检索。
    云端：每个浏览器会话绑定独立临时 SQLite（session_id 命名），实例也挂在
    session_state 上随会话销毁；进程级单例（默认 data/litfinder.db）绝不打开。
    """
    if CLOUD_MODE:
        try:
            store = st.session_state.get("session_storage")
            if store is None or getattr(store, "_closed", True):
                path = get_session_db_path(str(st.session_state["session_id"]))
                store = get_storage(str(path))
                st.session_state["session_storage"] = store
            return store
        except StorageError as exc:
            st.session_state["storage_error"] = str(exc)
            return None
    try:
        return get_storage()
    except StorageError as exc:
        st.session_state["storage_error"] = str(exc)
        return None


def sync_feedback_to_storage(storage: Optional[Any], rows: List[Any],
                             prev: Dict[str, str], cur: Dict[str, str]) -> None:
    """把本次 👍/👎 变化落到本地库（长期记忆），存储异常静默跳过。"""
    if storage is None:
        return
    by_id = {row.internal_id: row for row in rows}
    for iid, label in cur.items():
        row = by_id.get(iid)
        if row is None or prev.get(iid) == label:
            continue
        try:
            storage.set_feedback(make_paper_key(row), 1 if label == "up" else -1)
        except Exception:  # noqa: BLE001
            return
    for iid in prev:
        if iid in cur:
            continue
        row = by_id.get(iid)
        if row is None:
            continue
        try:
            storage.set_feedback(make_paper_key(row), 0)
        except Exception:  # noqa: BLE001
            return


def sync_widgets_from_config(ec: EngineConfig) -> None:
    """AI / 撤销生效后，把新配置写回各控件键。

    必须在任何控件实例化之前调用（本函数在 init 阶段执行），否则 Streamlit 会抛
    「widget 已实例化后禁止改 session_state」。
    """
    st.session_state["cfg_top_n"] = int(ec.top_n)
    st.session_state["cfg_per_page"] = int(ec.openalex_per_page)
    st.session_state["cfg_s2"] = bool(ec.enable_s2)
    st.session_state["cfg_pubmed"] = bool(ec.enable_pubmed)
    st.session_state["cols_area"] = "\n".join(ec.extract_columns)
    st.session_state["target_in"] = int(ec.target_per_section)
    st.session_state["f_ymin"] = int(ec.year_min or 0)
    st.session_state["f_ymax"] = int(ec.year_max or 0)
    st.session_state["f_abs"] = bool(ec.require_abstract)
    st.session_state["f_lang"] = str(ec.language or "")
    st.session_state["of_ymin"] = int(ec.year_min or 0)
    st.session_state["of_ymax"] = int(ec.year_max or 0)
    st.session_state["of_abs"] = bool(ec.require_abstract)


def drain_ai_pending(manager: ConfigManager, cfg_now: Dict[str, object]) -> None:
    """在上一次点击「应用 / 撤销」后、控件创建前，把待处理动作落成新配置。"""
    pending = st.session_state.pop("ai_pending", None)
    if not pending:
        return
    kind = str(pending.get("kind") or "apply")
    if kind == "undo":
        config, diff, warnings = manager.undo()
        source = "undo"
        summary = format_diff(diff)
        ok = bool(diff)
    else:
        result = manager.apply_instruction_sync(
            str(pending.get("instruction") or ""), llm=make_llm(cfg_now)
        )
        config = manager.config
        diff = result.get("diff") or []
        warnings = result.get("warnings") or []
        summary = str(result.get("summary") or format_diff(diff))
        source = str(result.get("source") or "offline")
        ok = bool(diff)
    sync_widgets_from_config(config)
    st.session_state["ai_result"] = {
        "source": source,
        "ok": ok,
        "summary": summary,
        "warnings": list(warnings),
        "config_line": config.summary_line(),
    }


init_state()
# ---- v2.0 云端模式：会话身份 + 过期会话库清理 + 运行时鉴权 ---- #
CLOUD_MODE: bool = is_cloud_mode()
if CLOUD_MODE:
    if not st.session_state.get("session_id"):
        st.session_state["session_id"] = uuid.uuid4().hex
    try:
        cleanup_stale_session_dbs()
    except Exception:  # noqa: BLE001 - 清理失败不影响会话
        pass
    # ---- v2.2：邀请链接自动登录（校验通过即写会话，并立刻清理 URL 参数防截图外泄） ---- #
    _invite_in_url = ""
    try:
        _invite_in_url = str(st.query_params.get("invite") or "").strip()
    except Exception:  # noqa: BLE001 - 老版本 Streamlit / 无 query 上下文
        _invite_in_url = ""
    if _invite_in_url:
        if not isinstance(st.session_state.get("vip_account"), VipAccount):
            _acct_link = verify_vip_access(_invite_in_url)
            if _acct_link is not None:
                st.session_state["vip_account"] = _acct_link
                st.session_state["vip_notice"] = f"✦ 已通过邀请链接进入：{_acct_link.label}"
            else:
                _fp = hashlib.sha256(_invite_in_url.encode("utf-8")).hexdigest()[:8]
                st.session_state["vip_notice"] = (
                    f"⚠️ 邀请链接无效 / 已过期 / 已吊销（码指纹 {_fp}）："
                    f"{invite_secret_hint()}。可改用站长口令或自备 Key。"
                )
        try:  # 无论成功失败都抹掉 URL 里的码，避免被截图或转发复用
            del st.query_params["invite"]
        except Exception:  # noqa: BLE001
            pass

# ---- v2.2：云端在线名额池（仅云端生效；本地完全放行） ---- #
if CLOUD_MODE:
    if st.session_state.get("pool_released"):
        render_pool_left_screen()
        st.stop()
    _vip_for_gate = _vip_account()
    _pool = get_online_pool()
    # bypass 决定能否超限直通；vip 仅用于「特邀在线 n」展示（非直通特邀仍占普通席位）
    _bypass_queue = bool(st.session_state.get("owner_unlocked")) or bool(
        _vip_for_gate is not None and _vip_for_gate.bypass_queue)
    _is_vip = bool(st.session_state.get("owner_unlocked")) or _vip_for_gate is not None
    _admit = _pool.admit(st.session_state.get("session_id", ""),
                         bypass=_bypass_queue, vip=_is_vip)
    if not _admit.get("admitted"):
        render_cloud_lobby(_pool.status())
        st.stop()

auth: RuntimeAuth = resolve_runtime_auth(st.session_state)
ec_manager = get_config_manager()
cfg = read_config(ec_manager.config)
cfg = apply_auth_to_config(cfg, auth)  # Key 仅在本会话内存中显式透传
drain_ai_pending(ec_manager, cfg)
ec: EngineConfig = ec_manager.config
storage = open_local_storage()
stats_local: Dict[str, Any] = {}
if storage is not None:
    try:
        stats_local = storage.get_stats()
    except Exception:  # noqa: BLE001
        stats_local = {}
embedder = make_embedder(cfg)
columns: List[str] = [line.strip() for line in str(st.session_state["cols_area"]).splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# 侧边栏
# --------------------------------------------------------------------------- #
with st.sidebar:
    # ---- v2.1：紧凑品牌身份卡（头像 + 标题 + 一句话定位 + 运行模式胶囊） ---- #
    if CLOUD_MODE:
        _ROLE_BADGE = {"owner": "🔑 站长模式", "vip": "✦ 特邀通道",
                       "guest_byok": "👤 访客自备 Key", "guest_free": "🆓 云端访客"}
        _mode_pill = _ROLE_BADGE.get(auth.role, auth.role)
    elif cfg["llm_key"]:
        _mode_pill = "🏠 本地全功能"
    else:
        _mode_pill = "🧪 本地 · 离线评估"
    brand_identity_card(_mode_pill, build_tag=BUILD_TAG)

    # ---- v2.2 / v2.3.4：特邀账户柔和徽章（合并今日余量与单会话余量，绝不显示任何 Key 片段） ---- #
    _vip_side = _vip_account()
    if _vip_side is not None:
        _vip_live = quota_status(_vip_side.account_id, _vip_side.daily_limit)
        _psl_lim = int(getattr(_vip_side, "per_session_limit", 0) or 0)
        if _psl_lim > 0:
            _sess_live = session_quota_status(
                _vip_side.account_id, _psl_lim, _vip_session_id()
            )
            _vip_html = vip_badge_html(
                _vip_side.label,
                _vip_live["remaining"],
                _vip_live["limit"],
                session_remaining=_sess_live["remaining"],
                session_limit=_sess_live["limit"],
            )
        else:
            _vip_html = vip_badge_html(
                _vip_side.label, _vip_live["remaining"], _vip_live["limit"]
            )
        st.markdown(_vip_html, unsafe_allow_html=True)
        _vip_note = str(st.session_state.get("vip_notice") or "")
        if _vip_note:
            st.caption(_vip_note)
    elif CLOUD_MODE and st.session_state.get("vip_notice"):
        st.caption(str(st.session_state.get("vip_notice")))

    # ---- v2.0 / v2.3.4：云端模式鉴权与站长发码器（站长解锁后金色条+发码器置顶） ---- #
    if CLOUD_MODE:
        # ---- v2.3.1：站长发码器（仅站长口令解锁后可见，绝不显示任何密钥/口令） ---- #
        if st.session_state.get("owner_unlocked"):
            st.markdown(owner_unlocked_banner_html(), unsafe_allow_html=True)
            with st.expander("🎟️ 站长发码器（4 套场景预设）"):
                st.caption("仅站长口令解锁后出现。签出的邀请码只含「额度 + 有效期」的签名载荷，"
                           "不含任何 API Key、也不含站长口令；account_id 可用于随时吊销。")
                _preset_key = st.selectbox(
                    "场景预设",
                    list(INVITE_PRESETS.keys()),
                    format_func=lambda k: INVITE_PRESETS[k]["name"],
                    key="owner_gen_preset",
                )
                _preset = INVITE_PRESETS.get(_preset_key, INVITE_PRESETS["classmate"])
                # 切换预设时把该预设的默认值写进其余控件（必须在控件实例化之前写）
                if st.session_state.get("owner_gen_preset_seen") != _preset_key:
                    st.session_state["owner_gen_preset_seen"] = _preset_key
                    st.session_state["owner_gen_label"] = str(_preset["label"])
                    st.session_state["owner_gen_days"] = int(_preset["days"])
                    st.session_state["owner_gen_daily"] = int(_preset["daily_limit"])
                    st.session_state["owner_gen_psl"] = int(_preset["per_session_limit"])
                    st.session_state["owner_gen_bypass"] = bool(_preset["bypass_queue"])
                st.text_input("称呼 / 备注（收码人可见）", key="owner_gen_label",
                              max_chars=40)
                _c1, _c2 = st.columns(2)
                with _c1:
                    st.number_input("有效天数", min_value=1, max_value=365, step=1,
                                    key="owner_gen_days")
                with _c2:
                    st.number_input("每日共享额度", min_value=1, max_value=500, step=5,
                                    key="owner_gen_daily")
                st.number_input("单会话防刷（0 = 不限制）", min_value=0, max_value=100, step=1,
                                key="owner_gen_psl",
                                help=">0 时每个浏览器会话另算上限；命中 SQLite 缓存与 0-LLM 直查"
                                     "都不扣次。朋友圈预设默认 5，配合每日共享池防转发刷量。")
                st.checkbox("免排队直通（无视云端在线人数上限）", key="owner_gen_bypass")
                st.text_input("account_id（可选，留空随机 10 位 hex）", key="owner_gen_account",
                              max_chars=40, help="吊销时把它加进 LITFINDER_REVOKED_INVITES 即可")
                if not st.session_state.get("owner_gen_base"):
                    st.session_state["owner_gen_base"] = public_base_url()
                st.text_input("站点地址（用于拼免输链接）", key="owner_gen_base",
                              placeholder="https://xxx.streamlit.app")
                if _preset_key == "moments":
                    st.caption("🌐 朋友圈预设 = 共享池：同一个链接所有人共用每日额度，"
                               "每个会话另有 5 次上限，超了会自动提示改用 0-LLM 直查。")
                if st.button("🎟️ 生成邀请码", key="btn_owner_gen", type="primary",
                             width="stretch"):
                    try:
                        _issued = generate_invite_token(
                            str(st.session_state.get("owner_gen_label") or ""),
                            days=int(st.session_state.get("owner_gen_days") or 0),
                            daily_limit=int(st.session_state.get("owner_gen_daily") or 0),
                            per_session_limit=int(st.session_state.get("owner_gen_psl") or 0),
                            bypass_queue=bool(st.session_state.get("owner_gen_bypass")),
                            account_id=str(st.session_state.get("owner_gen_account") or "").strip()
                            or None,
                            base_url=str(st.session_state.get("owner_gen_base") or ""),
                            preset_key=_preset_key,
                        )
                        st.session_state["owner_invite_out"] = {
                            **_issued.as_dict(), "share_text": _issued.share_text,
                            "fingerprint": _issued.fingerprint,
                        }
                    except RuntimeError as exc:  # 密钥缺失 / 自检失败，只报原因不报密钥
                        st.session_state["owner_invite_out"] = {"error": str(exc)}
                _out = st.session_state.get("owner_invite_out") or {}
                if _out.get("error"):
                    st.error(f"签发失败：{_out['error']}")
                elif _out.get("token"):
                    st.markdown(invite_summary_card_html(_out), unsafe_allow_html=True)
                    _t_link, _t_share, _t_tok = st.tabs(["🔗 链接", "💬 文案", "🔑 原码"])
                    with _t_link:
                        if _out.get("link"):
                            st.caption("免输直通链接（复制后直接发给对方）")
                            st.code(str(_out["link"]), language="text")
                        else:
                            st.caption("⚠️ 未填站点地址，请切到「🔑 原码」复制原码（让对方粘进「站长 / 特邀通道」）")
                    with _t_share:
                        st.caption("可直接粘贴到微信 / 朋友圈的完整文案")
                        st.code(str(_out.get("share_text") or _out.get("token")), language="text")
                    with _t_tok:
                        st.caption(f"吊销用 account_id：`{_out.get('account_id')}`")
                        st.code(str(_out.get("token")), language="text")

        if auth.role == "guest_free":
            st.caption("0-LLM 功能可用：精准查单篇 / 引文滚雪球 / 本地库检索。")
        if auth.notes:
            for _note in auth.notes[:3]:
                st.caption("ℹ️ " + _note)
        with st.expander("🔑 站长 / 特邀通道"):
            st.caption("站长填口令；特邀同学填邀请码（或直接用带 `?invite=` 的免输链接）。"
                       "两者都只在本会话生效，且绝不显示任何服务端 Key。")
            _code_in = st.text_input("口令 / 邀请码", type="password", key="owner_code_in")
            if st.button("解锁", key="btn_owner_unlock", width="stretch"):
                _vip_try_side = verify_vip_access(_code_in)
                if _vip_try_side is not None:
                    st.session_state["vip_account"] = _vip_try_side
                    st.session_state["vip_notice"] = f"✦ 已通过特邀通道进入：{_vip_try_side.label}"
                    st.rerun()
                elif verify_owner_passcode(st.session_state, _code_in):
                    st.success("已解锁：本次会话启用服务端 Key。")
                    st.rerun()
                elif st.session_state.get("owner_locked_out"):
                    st.error("口令错误次数过多，已锁定 30 秒，请稍后再试。")
                else:
                    _left = 5 - int(st.session_state.get("owner_fail_count") or 0)
                    st.error(f"口令 / 邀请码不正确（剩余 {_left} 次尝试机会）")
        with st.expander("🧩 访客自备 API Key（BYOK）"):
            st.caption("填入你自己的 OpenAI 兼容 Key；API Base 必须是**公网 https** 地址"
                       "（内网 / 回环地址会被拦截）。Key 仅保存在本会话，绝不落盘。")
            _gk_in = st.text_input("LLM API Key", type="password", key="guest_api_key")
            _gb_in = st.text_input("LLM API Base（https）", key="guest_api_base",
                                   placeholder="https://api.deepseek.com/v1")
            _gek_in = st.text_input("Embedding API Key（可选，默认同上）", type="password",
                                    key="guest_embedding_api_key")
            _geb_in = st.text_input("Embedding API Base（可选）", key="guest_embedding_api_base")
            _probe = str(_gb_in or "").strip()
            if _probe:
                _ok, _why = validate_public_api_base(_probe)
                st.caption(("✅ api_base 校验通过" if _ok else f"❌ {_why}（将降级为免费直查模式）"))

    st.markdown("---")

    st.selectbox(
        "视角预设",
        list(PERSPECTIVES.keys()),
        format_func=lambda k: PERSPECTIVES[k].name,
        key="preset_sel",
        on_change=on_preset_change,
    )
    st.caption(PERSPECTIVES[st.session_state["preset"]].description)
    if st.session_state["preset"] == "other":
        seed_widget("custom_perspective", "")
        custom_features = st.text_area(
            "自定义视角特征（勾选「其他」后填写）",
            key="custom_perspective", height=90,
            placeholder="例：只关注真实世界中老年患者的用药依从性与停药原因，忽略临床试验入组条件。",
        )
        if not str(custom_features or "").strip():
            st.caption("⚠️ 已选「其他」：建议填写自定义特征；留空时按通用科研视角执行。")
    else:
        custom_features = ""

    with st.expander(f"📋 抽取列设置（{len(columns)} 列）", expanded=False):
        st.text_area("抽取列（每行一个）", key="cols_area", height=160)
        st.caption("增删抽取列不重新请求学术 API；只补跑需要 LLM 精排的列。")

    with st.expander(f"🗄️ 数据源与精排 · Top {int(ec.top_n)}", expanded=False):
        # v2.1：每个数据源/关键参数旁配可点击术语释义触发器（点击弹出，触控可用）
        oa_r1, oa_r2 = st.columns([4, 1])
        with oa_r1:
            st.checkbox("OpenAlex（主力，必开）", value=True, disabled=True)
        with oa_r2:
            term_popover("openalex", "❓")
        # 控件全部以 EngineConfig 为单一数据源：先播种，再由控件值回写配置
        s2_r1, s2_r2 = st.columns([4, 1])
        with s2_r1:
            seed_widget("cfg_s2", bool(ec.enable_s2))
            use_s2 = st.checkbox("Semantic Scholar 相似推荐", key="cfg_s2")
        with s2_r2:
            term_popover("s2", "❓")
        pm_r1, pm_r2 = st.columns([4, 1])
        with pm_r1:
            seed_widget("cfg_pubmed", bool(ec.enable_pubmed))
            use_pubmed = st.checkbox("PubMed 补充召回", key="cfg_pubmed")
        with pm_r2:
            term_popover("pubmed", "❓")
        tn_r1, tn_r2 = st.columns([4, 1])
        with tn_r1:
            seed_widget("cfg_top_n", int(ec.top_n))
            top_n = st.slider("精排上限 Top N", 5, 50, key="cfg_top_n", help="进入结构化表格的文献条数（安全范围 5~50）")
        with tn_r2:
            term_popover("top_n", "❓")
        pg_r1, pg_r2 = st.columns([4, 1])
        with pg_r1:
            seed_widget("cfg_per_page", int(ec.openalex_per_page))
            per_page = st.number_input(
                "OpenAlex 单页条数",
                min_value=10,
                max_value=100,
                step=10,
                key="cfg_per_page",
                help="单次请求 per-page；总数上限不变，必要时自动翻页。",
            )
        with pg_r2:
            term_popover("per_page", "❓")

        # 控件 -> 配置回写（单向同步，保证配置始终等于界面实际生效值）
        ec.enable_s2 = bool(use_s2)
        ec.enable_pubmed = bool(use_pubmed)
        ec.top_n = int(top_n)
        ec.openalex_per_page = int(per_page)
        _cols_now = [line.strip() for line in str(st.session_state.get("cols_area", "")).splitlines() if line.strip()]
        if _cols_now:
            ec.extract_columns = _cols_now
        st.caption("生效配置：" + ec.summary_line())

    ai_result = st.session_state.get("ai_result")
    with st.expander(f"{AI_MARK} AI 调参（一句话改配置）", expanded=bool(ai_result)):
        st.markdown(f"**{AI_MARK} AI 调参**")
        st.caption(
            "用一句话改配置：精排上限、每节篇数、数据源开关、年份/语言、抽取列增删。"
            "改完点「应用」，改动摘要与钳位提示会显示在下方。"
        )
        st.text_area(
            "调参指令",
            key="ai_instr",
            height=84,
            placeholder="如：精排上限改20，关掉S2，加一列开源代码",
        )
        ai_col1, ai_col2 = st.columns(2)
        with ai_col1:
            if st.button("应用", type="primary", key="btn_ai_apply", width="stretch"):
                if not llm_gate("AI 调参"):
                    pass  # llm_gate 已渲染解锁提示
                elif not str(st.session_state.get("ai_instr") or "").strip():
                    st.warning("请先写一句调参指令")
                else:
                    st.session_state["ai_pending"] = {
                        "kind": "apply",
                        "instruction": str(st.session_state["ai_instr"]).strip(),
                    }
                    st.rerun()
        with ai_col2:
            if st.button(
                "↩️ 撤销",
                key="btn_ai_undo",
                width="stretch",
                disabled=not ec_manager.can_undo(),
                help="回退上一次通过 AI 或接口生效的配置修改。",
            ):
                st.session_state["ai_pending"] = {"kind": "undo"}
                st.rerun()

        if ai_result:
            if ai_result.get("source") == "undo":
                if ai_result.get("ok"):
                    st.info("已撤销：" + (ai_result.get("summary") or "配置已还原"))
                else:
                    st.info(str((ai_result.get("warnings") or ["没有可撤销的修改"])[0]))
            elif ai_result.get("ok"):
                source = "LLM" if ai_result.get("source") == "llm" else "离线规则"
                st.success(f"已应用（{source}）：" + (ai_result.get("summary") or "配置已更新"))
            else:
                st.info("本次指令没有产生变更。")
            warnings = [w for w in (ai_result.get("warnings") or []) if w]
            if warnings:
                st.warning("提示：" + "；".join(str(item) for item in warnings))
            st.caption("当前：" + str(ai_result.get("config_line") or ec.summary_line()))

    _rt_brief = (
        f"LLM {cfg['llm_model']}" if cfg["llm_key"]
        else ("免费直查" if CLOUD_MODE and auth.role == "guest_free" else "离线评估")
    )
    with st.expander(f"⚡ 运行状态 · {_rt_brief}", expanded=False):
        if cfg["llm_key"]:
            st.success(f"LLM：{cfg['llm_model']}（{cfg['structured']}）")
        elif CLOUD_MODE and auth.role == "guest_free":
            st.info("🆓 免费直查模式：0-LLM 功能可用。站长口令解锁或访客自备 Key 后启用 AI 功能。")
        else:
            st.warning("未配置 LLM_API_KEY：当前为离线评估器（非 LLM 判定）。填 .env 后自动切换。")

        if embedder.mode == "local":
            st.info(
                "Embedding：本地离线哈希向量。\n\n"
                "未配置语义 Embedding：当前为本地哈希向量。可在 .env 配 EMBEDDING_API_BASE / EMBEDDING_API_KEY / EMBEDDING_MODEL 启用；"
                "若另有兼容 embedding 服务，在 .env 中单独配置即可提升语义召回质量。"
            )
        else:
            st.success(f"Embedding：{cfg['emb_model']} @ {cfg['emb_base']}")
        term_popover("embedding", "❓ 语义 Embedding")

    st.markdown("---")
    # ---- v2.3.4：🧺 文献篮子（跨检索批处理；置于本地库之上） ---- #
    _bk_now = basket()
    _bk_items = list(_bk_now.values())
    with st.expander(f"🧺 文献篮子（{len(_bk_items)} 篇）", expanded=bool(_bk_items)):
        _bk_note = st.session_state.pop("basket_note", "")
        if _bk_note:
            st.caption(str(_bk_note))
        if not _bk_items:
            st.caption("还没有文献。在任意结果区点「🧺 加入篮子」攒起来，"
                       "这里可一次性导出引文、打包 OA 全文或生成 0 流量直下包。")
        else:
            for _bi, _bitem in enumerate(_bk_items, 1):
                _bcol1, _bcol2 = st.columns([8, 1])
                _bflag = "🟢OA" if _bitem.get("oa_pdf_url") else (
                    "🔒DOI" if _bitem.get("doi") else "—")
                _btitle = str(_bitem.get("title") or "题名不详")
                if len(_btitle) > 34:
                    _btitle = _btitle[:34] + "…"
                _bcol1.markdown(f"{_bi}. `{_bitem.get('year') or '—'}` {_btitle}　{_bflag}")
                if _bcol2.button("×", key=f"bk_rm_{_bi}_{_bitem.get('paper_key')}",
                                 help="从篮子移出这一篇"):
                    basket_remove(str(_bitem.get("paper_key") or ""))
            if st.button("🗑 清空篮子", key="btn_basket_clear", width="stretch"):
                st.session_state["paper_basket"] = {}
                st.session_state.pop("basket_zip", None)
                st.session_state.pop("basket_bundle", None)
                st.rerun()

            _bk_style = st.radio(
                "批量引文格式",
                ["gbt7714", "apa", "bibtex"],
                format_func=lambda k: {"gbt7714": "GB/T 7714", "apa": "APA 7",
                                       "bibtex": "BibTeX"}.get(k, k),
                horizontal=True, key="basket_style",
            )
            if _bk_style == "apa":
                _bk_text = basket_lib.build_apa_text(_bk_items)
            elif _bk_style == "bibtex":
                _bk_text = basket_lib.build_bibtex_text(_bk_items)
            else:
                _bk_text = basket_lib.build_gbt7714_text(_bk_items)
            st.code(_bk_text, language="text")
            _bd1, _bd2, _bd3 = st.columns(3)
            with _bd1:
                st.download_button("⬇️ .ris", data=basket_lib.build_ris_text(_bk_items).encode("utf-8"),
                                   file_name="basket.ris", mime="application/x-research-info-systems",
                                   key="bk_dl_ris")
            with _bd2:
                st.download_button("⬇️ .bib", data=basket_lib.build_bibtex_text(_bk_items).encode("utf-8"),
                                   file_name="basket.bib", mime="application/x-bibtex", key="bk_dl_bib")
            with _bd3:
                st.download_button("⬇️ .csv",
                                   data=("\ufeff" + basket_lib.build_metadata_csv(_bk_items)).encode("utf-8"),
                                   file_name="basket.csv", mime="text/csv", key="bk_dl_csv")
            st.caption("引文与题录均由代码按真实元数据拼装，模型未参与；链接取自检索层原字段。")

            _bk_fp = basket_fingerprint(_bk_items, "pdf")
            _do_dir, _bk_dir = False, ""
            if CLOUD_MODE:
                st.caption("☁️ 云端模式：纯内存临时打包，不写入服务器磁盘。")
                _bz1, _bz2 = st.columns(2)
                with _bz1:
                    _do_zip = st.button("📦 打包下载 OA 全文与引文 (.zip)", key="btn_basket_zip",
                                        type="primary", width="stretch",
                                        help="限 15 篇 / 单篇 15MB；超出部分只进清单与引文文件。")
                with _bz2:
                    _do_bundle = st.button("⚡ 导出 0 流量本地直下包 (.zip)", key="btn_basket_bundle",
                                           width="stretch",
                                           help="含 .ris / .bib / urls.txt 与 download_pdfs.py，"
                                                "回本机（连校园网 VPN）自己下，几 KB。")
            else:
                _dir_default = str(BASE / "downloads" / "basket")
                _bk_dir = st.text_input("保存目录（PDF 落在其 pdfs/ 子目录）",
                                        value=_dir_default, key="basket_dir")
                _do_dir = st.button("💾 直接下载到本地文件夹", key="btn_basket_dir",
                                    type="primary", width="stretch",
                                    help="单篇上限 50MB、不限篇数；失败/需权限的篇目只进下载清单。")
                _do_zip = st.button("📦 另外打包一份 ZIP（便于分享）", key="btn_basket_zip",
                                    width="stretch")
                _do_bundle = st.button("⚡ 导出 0 流量本地直下包 (.zip)", key="btn_basket_bundle",
                                       width="stretch")
            if _do_zip:
                with st.spinner("并发抓取 OA 全文（严格 %PDF- 校验）…"):
                    _zbytes, _zsum = basket_lib.build_basket_zip(_bk_items, cloud=CLOUD_MODE)
                st.session_state["basket_zip"] = {"fp": _bk_fp, "bytes": _zbytes, "summary": _zsum}
            if _do_bundle:
                st.session_state["basket_bundle"] = {
                    "fp": _bk_fp, "bytes": basket_lib.build_local_downloader_bundle(_bk_items)}
            if not CLOUD_MODE and _do_dir:
                with st.spinner("并发抓取 OA 全文并写入本地目录（严格 %PDF- 校验）…"):
                    try:
                        _dsum = basket_lib.download_basket_to_dir(_bk_items, _bk_dir)
                    except Exception as exc:  # noqa: BLE001 - UI 兜底
                        st.error(f"写入失败：{type(exc).__name__}: {exc}")
                    else:
                        st.success(f"已落盘 {len(_dsum.get('written') or [])} 篇 → {_dsum.get('pdf_dir')}")
                        st.caption(basket_summary_text(_dsum))

            _zc = st.session_state.get("basket_zip") or {}
            if _zc and _zc.get("fp") == _bk_fp:
                st.download_button("⬇️ 保存全文 ZIP", data=_zc["bytes"],
                                   file_name="lit_finder_basket.zip", mime="application/zip",
                                   key="bk_dl_zip", width="stretch")
                st.caption(basket_summary_text(_zc.get("summary") or {}))
            elif _zc:
                st.caption("篮子已变化，旧的打包结果已失效（重新点打包即可）。")
            _bc = st.session_state.get("basket_bundle") or {}
            if _bc and _bc.get("fp") == _bk_fp:
                st.download_button("⬇️ 保存 0 流量直下包", data=_bc["bytes"],
                                   file_name="lit_finder_local_bundle.zip", mime="application/zip",
                                   key="bk_dl_bundle", width="stretch")

    st.markdown("---")
    with st.expander("📚 本地文献库（SQLite）", expanded=False):
        if CLOUD_MODE:
            st.caption("🔒 当前为独立临时会话库，仅自己可见，刷新或超时后自动销毁。")
        if storage is None:
            st.warning(
                "本地库不可用（"
                + str(st.session_state.get("storage_error") or "初始化失败")
                + "）：入库与 0-Token 缓存已降级跳过，其余功能不受影响。"
            )
        else:
            lc1, lc2 = st.columns(2)
            lc1.metric("文献", int(stats_local["papers_count"]))
            lc2.metric("缓存条目", int(stats_local["llm_cache_count"]))
            lc1.metric("👍 收藏", int(stats_local["liked_count"]))
            lc2.metric("👎 屏蔽", int(stats_local["disliked_count"]))
            lc1.metric("已解析全文", int(stats_local.get("fulltext_papers_count", 0)))
            lc2.metric("表格数", int(stats_local.get("tables_count", 0)))
            lc1.metric("向量缓存", int(stats_local.get("embedding_cache_count", 0)))
            lc2.metric("图谱缓存", int(stats_local.get("oa_graph_count", 0)))
            st.caption(f"库体积 {stats_local['db_size_kb']} KB ｜ {storage.db_path}")

            local_q = st.text_input(
                "本地 FTS5 检索（0 API 调用）",
                key="local_q",
                placeholder="如 nanodiamond thermometry",
            )
            if str(local_q).strip():
                hits_local = []
                try:
                    hits_local = storage.search_local_fts(str(local_q).strip(), 8)
                except Exception as exc:  # noqa: BLE001
                    st.caption(f"本地检索降级：{type(exc).__name__}")
                if not hits_local:
                    st.caption("本地库暂无匹配：换关键词，或先跑一次检索把文献入库。")
                for item in hits_local:
                    link = item.get("landing_url") or (
                        f"https://doi.org/{item['doi']}" if item.get("doi") else ""
                    )
                    meta = " · ".join(
                        part for part in (str(item.get("year") or "—"),
                                          str(item.get("journal") or "")) if part
                    )
                    title = str(item.get("title") or "")[:70]
                    st.markdown(f"- [{title}]({link})" if link else f"- {title}")
                    st.caption(meta or item.get("snippet") or "")
                    if st.button("➕ 进篮子", key=f"bk_lib_{abs(hash(str(item.get('paper_key') or title))) % 99999}"):
                        basket_add(item, source="本地库")

            if st.button("⭐ 载入历史 👍 收藏进篮子", key="btn_basket_from_liked",
                         width="stretch",
                         help="把本地库里所有标记过 👍 的文献一次性加进篮子"):
                _liked = []
                try:
                    _fb = storage.get_all_feedback() or {}
                    _liked_keys = [k for k, v in _fb.items() if int(v) == 1]
                    if _liked_keys:
                        _paper_map = storage.get_papers(_liked_keys) or {}
                        _liked = list(_paper_map.values())
                except Exception as exc:  # noqa: BLE001 - 读库失败只提示，不影响其它功能
                    st.caption(f"读取收藏失败：{type(exc).__name__}")
                if not _liked:
                    st.caption("本地库暂无 👍 收藏（在结果表里点赞后会自动入库）。")
                else:
                    basket_add(_liked, source="历史收藏")

            if st.button("清理缓存（LLM + 向量）", key="btn_clear_cache"):
                try:
                    cleared = storage.clear_all_caches()
                    st.success(f"已清理 LLM {cleared.get('llm_cache', 0)} 条、"
                               f"向量 {cleared.get('embedding_cache', 0)} 条（文献与 👍/👎 保留）")
                    stats_local = storage.get_stats()
                except Exception as exc:  # noqa: BLE001
                    st.warning(f"清理失败：{type(exc).__name__}")

    # v2.1：术语速查表集中入口（新手随时翻看全部词条）
    render_glossary_sheet()

    # ---- v2.2：云端在线微状态 + 主动让位 ---- #
    if CLOUD_MODE:
        try:
            _pool_view = get_online_pool().status()
        except Exception:  # noqa: BLE001 - 状态读取失败不影响主流程
            _pool_view = {}
        if _pool_view:
            _seat_text = f"☁️ 云端在线：{_pool_view['normal_online']} / {_pool_view['capacity']}（普通席位）"
            if _pool_view.get("vip_online"):
                _seat_text += f" ｜ ✦ 特邀 {_pool_view['vip_online']}"
            st.caption(f"{_seat_text}（{_pool_view['ttl_min']:.0f} 分钟无操作自动让位）")
            if st.button("🚪 离开并释放名额", key="btn_leave_pool", width="stretch",
                         help="把席位让给后面的同学；重新检索时点「重新排队进入」即可回来。"):
                get_online_pool().release(st.session_state.get("session_id", ""))
                st.session_state["pool_released"] = True
                st.rerun()

    if st.button("重置会话", width="stretch"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# --------------------------------------------------------------------------- #
# 手机端响应式样式（v2.0）：窄屏收窄边距、防按钮折行撑爆、消除横向滚动
# --------------------------------------------------------------------------- #
st.markdown(
    """<style>
@media (max-width: 768px) {
  .block-container { padding: 1rem 0.7rem 2rem; max-width: 100%; }
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 0.3rem; }
  [data-testid="stButton"] button,
  [data-testid="stDownloadButton"] button,
  [data-testid="baseButton-secondary"],
  [data-testid="baseButton-primary"] { white-space: normal; word-break: break-word; }
  [data-testid="stDataFrame"] { overflow-x: hidden; }
  [data-testid="stMarkdownContainer"] pre { white-space: pre-wrap; word-break: break-all; }
  [data-testid="stSidebar"] { min-width: 0; }
}
</style>""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Step 1：种子与需求（双入口：上传文件 / 输入 DOI·标题）
# --------------------------------------------------------------------------- #
st.header("Step 1 · 种子与需求")

tab_file, tab_lookup, tab_meta, tab_topic = st.tabs(
    ["📄 传全文找相似", "🎯 查指定单篇（0 LLM）", "🔗 填 DOI/标题找相似", "🧭 按主题/大纲找文献"]
)
st.markdown(
    '<div class="lf-mode-hint">'
    '<span>📥 <strong>用种子文献扩搜相似文献</strong>（📄 传全文 / 🔗 填 DOI·标题 / 🧭 主题大纲）：以一篇文献或主题为参照，扩搜同方向的相似文献并做结构化对比</span>'
    '<span>🎯 <strong>查指定单篇（0 LLM）</strong>：凭 DOI / PMID / 标题<strong>精准查出这一篇</strong>，全程不调用大模型，查到后可加入工作台或篮子</span>'
    '</div>',
    unsafe_allow_html=True,
)
with tab_file:
    upload = st.file_uploader(
        "上传样本文献（.pdf / .txt / .md）",
        type=["pdf", "txt", "md"],
        key="upload_doc",
        help="解析出 DOI 与正文：DOI 用于引文网络，正文用于提炼参考方向。扫描版 PDF 无文本层会被拦截。",
    )
    if upload is None:
        # 只清「自己设过」的状态，避免覆盖外部注入或已解析的结果
        if st.session_state.get("parsed_src") == "upload":
            st.session_state["parsed"] = None
            st.session_state["parsed_src"] = None
        with st.container(border=True):
            hm1, hm2 = st.columns([1, 3.2])
            with hm1:
                render_mascot("hero", 132)
            with hm2:
                st.markdown(
                    '<div class="lf-hero-title">🎓 你好，我是 lit 学士猫！</div>'
                    '<div class="lf-hero-desc">上传一篇样本文献（PDF / txt / md），我来帮你扩搜同方向的可借鉴文献并按列抽表；不传文件也行，切到上方标签页可直接填 DOI / 标题或按主题生成大纲。</div>'
                    '<div class="lf-hero-pills">'
                    '<span class="lf-pill lf-pill-journal">✦ 以文找文</span>'
                    '<span class="lf-pill lf-pill-oa">🎯 0-LLM 精准直查</span>'
                    '<span class="lf-pill lf-pill-score">🧺 文献篮子批导出</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
    else:
        _up_bytes = upload.getvalue()
        _is_pdf = str(upload.name or "").lower().endswith(".pdf")
        parsed_doc = None
        if _is_pdf:
            _lmax = None if CLOUD_MODE else float(st.session_state.get("local_pdf_max_mb") or 50)
            _ok_sz, _why_sz = check_pdf_quota(len(_up_bytes) / (1024 * 1024), (),
                                              cloud=CLOUD_MODE, local_max_mb=_lmax)
            if not _ok_sz:
                st.session_state["parsed"] = None
                st.error(f"{'云端模式' if CLOUD_MODE else ''}{_why_sz}。"
                         "建议：改用 OA 全文（自动下载），或上传更小的 PDF。")
            else:
                parsed_doc = _parse_uploaded(upload.name, _up_bytes)
                st.session_state["parsed"] = parsed_doc
                if not CLOUD_MODE:
                    st.session_state["parsed_src"] = "upload"
        else:
            parsed_doc = _parse_uploaded(upload.name, _up_bytes)
            st.session_state["parsed"] = parsed_doc
            st.session_state["parsed_src"] = "upload"
        if parsed_doc is not None:
            if parsed_doc.error:
                st.error(f"解析失败：{parsed_doc.error}")
            elif parsed_doc.is_scanned:
                st.error(
                    "检测到扫描版 PDF，无文本层，请改用 DOI / 标题，或先 OCR 再上传。"
                    "（已阻止后续 LLM 调用）"
                )
            else:
                st.success(parsed_doc.status_line())
                for warning in parsed_doc.warnings:
                    st.caption(f"ℹ️ {warning}")

with tab_lookup:
    render_lookup_tab()

with tab_meta:
    c1, c2 = st.columns(2)
    with c1:
        seed_doi_in = st.text_input("种子 DOI", placeholder="10.1038/nature12373", key="seed_doi_in")
    with c2:
        seed_title_in = st.text_input("种子标题（可选，用于反查 DOI）", key="seed_title_in")

with tab_topic:
    st.caption(
        "给主题或拟定题目，自动生成写作大纲；每节自带英文检索词与虚拟锚点，"
        "召回与精排都按节独立进行，最后统一编号。"
    )
    topic_in = st.text_input(
        "主题 / 拟定题目",
        key="topic_in",
        placeholder="例：纳米金刚石活细胞温度测量的方法学综述",
    )
    tc1, tc2, tc3 = st.columns([2, 1, 1])
    with tc1:
        paper_type_in = st.selectbox("论文类型", PAPER_TYPES, key="paper_type_in")
    with tc2:
        seed_widget("target_in", int(ec.target_per_section))
        target_in = st.slider("每节目标文献数", 1, 15, key="target_in")
    with tc3:
        seed_widget("split_in", True)
        split_in = st.checkbox("按论文大纲分节配文献", key="split_in")
    # 每节目标数回写配置（接口侧 /search/outline 的默认值也取这一项）
    ec.target_per_section = int(target_in)
    if st.button("🎯 生成写作大纲", type="primary", key="btn_outline_plan"):
        topic_text = str(topic_in).strip()
        _allowed = llm_gate("生成写作大纲")
        if _allowed and not topic_text:
            st.error("请先填写主题或拟定题目")
        elif _allowed:
            with st.spinner("生成写作大纲（LLM 优先，失败自动回落实体模板）…"):
                try:
                    outline = asyncio.run(
                        rk.generate_topic_outline(
                            topic_text,
                            str(paper_type_in),
                            bool(split_in),
                            int(target_in),
                            llm=make_llm(cfg),
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    diag = build_diagnosis(error=exc)
                    st.session_state["diag"] = diag
                    render_diagnosis(diag, expand=True)
                else:
                    st.session_state["mode"] = "outline"
                    st.session_state["outline_plan"] = outline
                    st.session_state["outline_draft"] = [draft_of(section) for section in outline.sections]
                    st.session_state["outline_rows"] = []
                    st.session_state["outline_bundle"] = None
                    st.session_state["outline_diag"] = {}
                    st.session_state["outline_counts"] = {}
                    st.session_state["plan"] = None
                    st.session_state["bundle"] = None
                    st.session_state["ranking"] = None
                    st.session_state["rows"] = []
                    st.session_state["diag"] = {}
                    st.session_state["stage"] = 2
                    # v2.3.3：换主题必须清掉上一份大纲的控件值与下游旧结论，
                    # 否则同名 S1..S5 键会被 seed_widget 跳过，Step 2 显示旧章节，
                    # 且「按大纲召回」会拿旧标题/旧检索词去检索。
                    clear_outline_widgets()
                    clear_downstream_results()
                    for key in ("of_ymin", "of_ymax", "of_abs"):
                        st.session_state.pop(key, None)
                    st.rerun()

req_in = st.text_area(
    "检索需求（写清方法 / 数据要求）",
    height=100,
    key="req_in",
    placeholder="例：找活细胞内纳米尺度温度测量研究，要求使用荧光纳米金刚石、报告温度分辨率、给出细胞数与对照条件。",
)

st.markdown("**参考方向（单轴对齐）**")
dir_col1, dir_col2 = st.columns([3, 2])
with dir_col1:
    picked_dirs = st.multiselect(
        "参考方向（多选：只对齐这些轴，剥离原论文背景）",
        DIRECTION_LABELS,
        key="ref_dirs",
        help="选中「研究方法与模型 / 实验与队列设计 / 数据集与特征」时，会自动提高关键词与引文配额、降低 S2 相似推荐占比。",
    )
with dir_col2:
    dir_extra = st.text_input("补充方向（可选）", key="dir_extra", placeholder="如：迁移到 ICU 连续监测")
dirs: List[str] = list(picked_dirs)
if dir_extra.strip():
    dirs.append(dir_extra.strip())
if dirs:
    st.caption(
        "定向模式：" + "、".join(dirs) + "。粗排将改用 HyDE 虚拟锚点，只按这些方向打分。"
    )

if st.button("① 生成检索计划", type="primary", key="btn_plan"):
    parsed = st.session_state.get("parsed")
    doc = parsed if isinstance(parsed, ParsedDocument) else ParsedDocument(filename="")
    if doc.error:
        st.error(f"上传文件解析失败：{doc.error}")
    elif doc.is_scanned:
        st.error("检测到扫描版 PDF，无文本层：请改用 DOI / 标题入口，或先 OCR 再上传。")
    else:
        clean_text = doc.clean_text if doc.ok else ""
        doc_doi = (doc.doi or "").strip()
        seed_doi = seed_doi_in.strip() or doc_doi
        seed_title = seed_title_in.strip() or ("" if seed_doi else (doc.title or "").strip())
        req = req_in.strip()
        # v2.0：勾选「其他（自定义视角）」时，把自定义特征并入检索需求（其余预设界面保持简洁）
        if st.session_state.get("preset") == "other":
            custom_feat = str(st.session_state.get("custom_perspective") or "").strip()
            if custom_feat:
                req = (req + "\n自定义研究视角特征：" + custom_feat).strip()
        if not req and clean_text:
            axis = "、".join(dirs) if dirs else "方法与数据要素"
            req = f"以上传的样本文献为参照，按「{axis}」方向检索可借鉴的文献。"
        if not req:
            st.error("请填写检索需求，或上传 / 填写样本文献作为参照")
        elif not (seed_doi or seed_title or clean_text):
            st.error("请至少提供一项种子信息：上传文件、DOI 或标题")
        else:
            with st.spinner("解析种子并生成检索计划…"):
                try:
                    plan = asyncio.run(
                        make_llm(cfg).generate_plan(
                            req,
                            seed_doi or None,
                            seed_title,
                            get_preset(st.session_state["preset"]),
                            columns or get_preset(st.session_state["preset"]).extraction_columns,
                            clean_text=clean_text,
                            reference_directions=dirs,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    diag = build_diagnosis(error=exc)
                    st.session_state["diag"] = diag
                    render_diagnosis(diag, expand=True)
                else:
                    st.session_state["mode"] = "seed"
                    st.session_state["plan"] = plan
                    st.session_state["submitted_doi"] = seed_doi
                    st.session_state["submitted_title"] = seed_title
                    st.session_state["submitted_req"] = req
                    st.session_state["stage"] = 2
                    st.session_state["diag"] = {}
                    st.session_state["eval_columns"] = []
                    for key in (
                        "plan_query", "plan_anchor", "plan_ignore", "plan_hyde",
                        "f_ymin", "f_ymax", "f_abs", "f_lang", "f_minc",
                    ):
                        st.session_state.pop(key, None)
                    # v2.3.3：换种子同样要清大纲控件与下游旧结论（同一缺陷的另一入口）
                    clear_outline_widgets()
                    clear_downstream_results()
                    st.rerun()


# --------------------------------------------------------------------------- #
# Step 2：人工确认检索式 / 硬条件 / 抽取列
# --------------------------------------------------------------------------- #
if st.session_state["stage"] >= 2 and st.session_state.get("plan") is not None:
    st.markdown("---")
    st.header("Step 2 · 人工确认检索式 / 硬条件 / 抽取列")
    plan = st.session_state["plan"]

    plan_query = st.text_area("检索式 query（可编辑）", value=plan.query, key="plan_query", height=80)
    st.caption("关键词：" + "、".join(plan.keywords[:12]))
    hc = plan.hard_filters
    # LLM 给的年份/语言只作为「建议」展示，不预填进控件：
    # 实测 DeepSeek 会自作主张给 2018~2025 + 英文，直接生效会静默砍掉大量文献。
    llm_ymin, llm_ymax = int(hc.get("year_min") or 0), int(hc.get("year_max") or 0)
    llm_lang = str(hc.get("language") or "")

    # v2.0：进阶口径与硬过滤整体收进折叠面板，降低 Step 2 视觉负担（读写逻辑不变）
    plan_dirs = list(_plan_get(plan, "reference_directions", []) or [])
    with st.expander("⚙️ 进阶口径与硬过滤（可选，默认不限）", expanded=bool(plan_dirs)):
        c_year, c3, c4, c5 = st.columns([2.2, 1, 1.2, 1])
        with c_year:
            st.caption("文献年份（0 = 不限）")
            y1, y2 = st.columns(2)
            with y1:
                seed_widget("f_ymin", int(ec.year_min or 0))
                f_ymin = st.number_input(
                    "从哪年开始", min_value=0, max_value=2030, step=1, key="f_ymin",
                    help="最早从哪一年开始检索（0 = 不限）",
                )
            with y2:
                seed_widget("f_ymax", int(ec.year_max or 0))
                f_ymax = st.number_input(
                    "最晚哪年发布", min_value=0, max_value=2030, step=1, key="f_ymax",
                    help="最晚到哪一年发布为止（0 = 不限）",
                )
        with c3:
            seed_widget("f_abs", bool(ec.require_abstract))
            f_abs = st.checkbox("必须有摘要", key="f_abs")
        with c4:
            seed_widget("f_lang", str(ec.language or ""))
            f_lang = st.text_input("语言(如 en，留空=不限)", key="f_lang")
        with c5:
            f_minc = st.number_input("最少被引", value=0, key="f_minc")

        # 硬条件控件 -> EngineConfig 回写（与侧边栏 AI 调参共用同一份配置）
        ec.year_min = int(f_ymin) or None
        ec.year_max = int(f_ymax) or None
        ec.require_abstract = bool(f_abs)
        ec.language = normalize_language(f_lang) if str(f_lang).strip() else None

        lang_norm = normalize_language(f_lang)
        if f_lang.strip():
            if lang_norm:
                st.caption(f"语言已归一化为 ISO-639-1：`{lang_norm}`（OpenAlex 只认两字母代码，写 English 会 0 召回）")
            else:
                st.caption("⚠️ 无法识别的语言写法，本次将忽略语言过滤；可填 en / zh。")

        # 统一走 _plan_get：即使命中旧版 SearchPlan（无这些字段），也只是取到默认值，
        # 不会把整页打成红屏。NEW-AXES
        with st.expander(
            f"定向对齐 · 保留轴 / 剥离轴 / 虚拟锚点{'（已启用）' if plan_dirs else '（未指定参考方向时为空）'}",
            expanded=bool(plan_dirs),
        ):
            plan_anchor = st.text_area(
                "保留轴（要对齐）",
                value=_plan_get(plan, "anchor_focus", ""),
                key="plan_anchor",
                height=70,
                help="严格属于参考方向的核心特征，检索与打分只对齐这里。",
            )
            plan_ignore = st.text_area(
                "剥离轴（不绑定）",
                value=_plan_get(plan, "ignore_context", ""),
                key="plan_ignore",
                height=70,
                help="样本文献中不需要对齐的背景领域 / 病种 / 研究对象。",
            )
            plan_hyde = st.text_area(
                "虚拟锚点摘要（HyDE，可微调）",
                value=_plan_get(plan, "hyde_anchor_text", ""),
                key="plan_hyde",
                height=150,
                help="非空时粗排查询向量改用它，跨领域但同方向的文献也能拿高粗排分。",
            )

    if llm_ymin or llm_ymax or llm_lang:
        st.caption(
            "ℹ️ LLM 建议（**未生效**）：年份 "
            f"{llm_ymin or '不限'}–{llm_ymax or '不限'}，语言 {llm_lang or '不限'}。"
            "这类条件会显著减少召回，需要限制时请手动在「⚙️ 进阶口径与硬过滤」中填入。"
        )

    plan_dirs = list(_plan_get(plan, "reference_directions", []) or [])
    if plan_dirs:
        st.caption("参考方向：" + "、".join(plan_dirs) + f"（抽取表会自动附加「{DIRECTION_COLUMN}」列）")
    if plan.boolean_queries:
        st.caption("建议布尔式（仅供参考）：" + " ｜ ".join(plan.boolean_queries[:3]))

    st.caption(f"抽取列（左侧可改）：{'、'.join(columns) if columns else '未设置'}")

    if st.button("② 召回并精排", type="primary", key="btn_retrieve"):
        # 硬条件统一来自 EngineConfig（上面的控件已回写），只额外补「最少被引」
        filters: Dict[str, object] = ec.hard_filters()
        if f_minc:
            filters["min_citations"] = int(f_minc)
        plan.query = plan_query
        plan.hard_filters = filters
        _plan_set(plan, "anchor_focus", plan_anchor.strip())
        _plan_set(plan, "ignore_context", plan_ignore.strip())
        _plan_set(plan, "hyde_anchor_text", plan_hyde.strip())
        base_columns = ec.effective_columns(columns or plan.extraction_columns)
        eval_columns = with_direction_column(base_columns, plan_dirs)
        plan.extraction_columns = eval_columns

        llm_errors: List[Dict[str, Any]] = []
        cache_stats: Dict[str, int] = {}
        try:
            with st.spinner("召集中（OpenAlex / S2 / PubMed，单路失败自动降级）…"):
                bundle = asyncio.run(
                    retrieve_all(
                        query=plan_query,
                        filters=filters,
                        email=str(cfg["email"]),
                        s2_key=str(cfg["s2_key"]),
                        enable_s2=bool(ec.enable_s2),
                        enable_pubmed=bool(ec.enable_pubmed),
                        seed_doi=st.session_state["submitted_doi"] or None,
                        seed_title=st.session_state["submitted_title"] or None,
                        reference_directions=plan_dirs,
                        keywords=list(getattr(plan, "keywords", []) or []),
                        s2_query=_s2_core_query(plan, plan_query),
                        limits={"keyword": 100, "citations": 25, "references": 25, "title": 5, "s2": 10, "pubmed": 20},
                        keyword_per_page=int(ec.openalex_per_page),
                    )
                )
            with st.spinner("Embedding 粗排 + LLM 结构化精排…"):
                # 有定向锚点时，粗排查询向量改用 hyde_anchor_text（不再用原种子摘要）
                coarse_text = resolve_coarse_query(
                    plan, plan_query + " " + st.session_state["submitted_req"]
                )
                ranking = asyncio.run(coarse_rank(bundle.candidates, coarse_text, embedder))
                cache: Dict[str, PaperEvaluation] = {}
                rows = asyncio.run(
                    fine_rank_incremental(
                        ranking,
                        st.session_state["submitted_req"],
                        eval_columns,
                        make_llm(cfg),
                        cache,
                        int(ec.top_n),
                        error_log=llm_errors,
                        anchor_focus=_plan_get(plan, "anchor_focus", ""),
                        ignore_context=_plan_get(plan, "ignore_context", ""),
                        reference_directions=plan_dirs,
                        cache_stats=cache_stats,
                    )
                )
            backfill_urls(rows, bundle.candidates)
        except Exception as exc:  # noqa: BLE001
            diag = build_diagnosis(error=exc)
            st.session_state["diag"] = diag
            render_diagnosis(diag, expand=True)
        else:
            st.session_state["bundle"] = bundle
            st.session_state["ranking"] = ranking
            st.session_state["rows"] = rows
            st.session_state["eval_cache"] = cache
            st.session_state["feedback"] = {}
            st.session_state["eval_columns"] = eval_columns
            st.session_state["last_counts"] = bundle.raw_counts
            diag = build_diagnosis(bundle=bundle, llm_errors=llm_errors)
            diag["llm_cache_hits"] = int(cache_stats.get("hits", 0))
            diag["llm_cache_misses"] = int(cache_stats.get("misses", 0))
            st.session_state["diag"] = diag
            st.session_state["stage"] = 3
            st.rerun()


# --------------------------------------------------------------------------- #
# Step 3：结构化对比表
# --------------------------------------------------------------------------- #
if (
    st.session_state["stage"] >= 3
    and st.session_state.get("bundle") is not None
    and st.session_state.get("ranking") is not None
):
    st.markdown("---")
    st.header("Step 3 · 结构化对比表")
    if st.session_state.get("rerank_notice"):
        st.success(st.session_state.pop("rerank_notice"))
    bundle = st.session_state["bundle"]
    counts = st.session_state["last_counts"]
    diag: Dict[str, Any] = st.session_state.get("diag") or {}
    s3c1, s3c2 = st.columns([1, 7])
    with s3c1:
        render_mascot("done", 84)
    with s3c2:
        st.caption(
            "召回：" + " · ".join(f"{k} {v}" for k, v in counts.items())
            + f" ｜ 去重后候选池 {len(bundle.candidates)} 篇"
        )

    rows = st.session_state["rows"]
    # P5：明确告知「池子多大、评估了多少」，避免把 Top N 当成总召回量
    _pool, _evaluated = len(bundle.candidates), len(rows)
    if _pool > _evaluated:
        st.caption(
            f"候选池 {_pool} 篇，已精排 {_evaluated} 篇（其余 {_pool - _evaluated} 篇仅有粗排分、未进表格）；"
            "需要更多结果可调高左侧「精排上限 Top N」。"
        )
    plan_obj = st.session_state.get("plan")
    display_columns: List[str] = (
        st.session_state.get("eval_columns")
        or with_direction_column(columns, getattr(plan_obj, "reference_directions", []) or [])
    )
    if DIRECTION_COLUMN in display_columns:
        st.caption(f"已启用定向对齐：表格末尾附加「{DIRECTION_COLUMN}」列（一句话说明与样本的共通点/差异）。")

    if not rows:
        render_diagnosis(diag, expand=True)
        ne1, ne2 = st.columns([1, 5])
        with ne1:
            render_mascot("empty", 110)
        with ne2:
            st.info(
                "没有可展示的条目，因此跳过了结果表渲染。"
                "上方的诊断详情里有每一步的损耗，能直接看出是接口 0 返回还是硬过滤筛空。"
            )
            st.caption("🔍 温和排查建议：放宽年份 / 语言硬过滤、去掉「必须有摘要」，"
                       "或调高「OpenAlex 单页条数」后再点「② 召回并精排」重试。")
    elif diag.get("severity") in ("error", "warning"):
        render_diagnosis(diag, expand=True)

    if rows:
        c_f, c_s = st.columns([2, 3])
        with c_f:
            min_score = st.slider("按相关度过滤（≥）", 0.0, 10.0, 0.0, 0.5, key="min_score")
        with c_s:
            sort_by = st.radio(
                "排序依据",
                ["相关度（LLM）", "Rocchio 重排分", "粗排分"],
                horizontal=True,
                key="sort_by",
            )
        shown = [r for r in rows if r.relevance_score >= min_score]
        # 视图切换：桌面表格 / 手机卡片（v2.0）
        view_mode = st.radio(
            "结果视图",
            ["🖥️ 桌面表格", "📱 手机卡片"],
            horizontal=True,
            key="view_mode_seed",
        )
        # 历史 👎 温和降权（-0.3 分，不改变量级，只把「你以为不相关」的往下压一格）
        history: Dict[str, int] = {}
        if storage is not None:
            try:
                history = storage.get_all_feedback()
            except Exception:  # noqa: BLE001
                history = {}
        soften = {make_paper_key(r): 1 for r in shown if history.get(make_paper_key(r)) == -1}
        if soften:
            st.caption(
                f"提示：{len(soften)} 篇你曾标记「不相关」，已按历史记忆温和降权（仍然保留在表里，可再次点赞纠正）。"
            )

        def _soft(row: Any) -> float:
            return 0.3 if make_paper_key(row) in soften else 0.0

        if sort_by.startswith("相关度"):
            shown.sort(key=lambda r: (-(r.relevance_score - _soft(r)), -r.rerank_score))
        elif sort_by.startswith("Rocchio"):
            shown.sort(key=lambda r: -(r.rerank_score - _soft(r)))
        else:
            shown.sort(key=lambda r: -(r.coarse_score - _soft(r)))

        edited = pd.DataFrame()
        new_fb: Dict[str, str] = {}
        prev_fb: Dict[str, str] = dict(st.session_state.get("feedback") or {})

        if not shown:
            st.warning(
                "当前筛选条件下 0 篇可展示：把「按相关度过滤」滑到 0，或展开下方诊断详情定位原因。"
            )
            render_diagnosis(diag, expand=True)
        else:
            if view_mode.endswith("手机卡片"):
                # 📱 卡片视图：返回与表格同构的 edited（internal_id + 导出/👍/👎），
                # 下游 👍/👎 反馈与导出联动复用桌面表格的共享逻辑。
                edited = render_paper_cards(shown, display_columns, "card_seed", selectable=True)
            else:
                df = rows_to_dataframe(shown, display_columns)

                feedback: Dict[str, str] = st.session_state["feedback"]
                # 勾选列显式构造为 bool：空列表会让 pandas 推成 float64，
                # CheckboxColumn 遇到 float 会直接抛异常。
                df.insert(0, "👎", pd.Series([feedback.get(r.internal_id) == "down" for r in shown], dtype="bool"))
                df.insert(0, "👍", pd.Series([feedback.get(r.internal_id) == "up" for r in shown], dtype="bool"))
                df.insert(0, "导出", pd.Series([True] * len(shown), dtype="bool"))
                # 历史记忆列：只读展示，不参与勾选（👍 收藏过就标出来）
                df.insert(
                    1,
                    "记忆",
                    pd.Series(
                        [
                            "⭐ 历史收藏" if history.get(make_paper_key(r)) == 1 else ""
                            for r in shown
                        ],
                        dtype="object",
                    ),
                )
                for box in ("导出", "👍", "👎"):
                    df[box] = df[box].astype(bool)

                disabled_cols = [c for c in df.columns if c not in {"👍", "👎", "导出"}]
                column_config = {
                    "internal_id": st.column_config.TextColumn("ID", disabled=True, width="small"),
                    "👍": st.column_config.CheckboxColumn("👍 相关"),
                    "👎": st.column_config.CheckboxColumn("👎 不相关"),
                    "导出": st.column_config.CheckboxColumn("导出"),
                    "落地页": st.column_config.LinkColumn("落地页", disabled=True, display_text="DOI ↗"),
                    "PDF": st.column_config.LinkColumn("PDF", disabled=True, display_text="PDF ↗"),
                    "相关度": st.column_config.NumberColumn("相关度", disabled=True, format="%.1f"),
                    "粗排分": st.column_config.NumberColumn("粗排分", disabled=True, format="%.3f"),
                    "重排分": st.column_config.NumberColumn("重排分", disabled=True, format="%.3f"),
                    DIRECTION_COLUMN: st.column_config.TextColumn(DIRECTION_COLUMN, disabled=True, width="large"),
                }
                for col in disabled_cols:
                    column_config.setdefault(col, st.column_config.TextColumn(col, disabled=True))

                edited = st.data_editor(
                    df,
                    column_config=column_config,
                    width="stretch",
                    hide_index=True,
                    height=620,
                    key="result_editor",
                )

            if len(edited):
                up_col, down_col = edited["👍"].tolist(), edited["👎"].tolist()
                for row, up, down in zip(shown, up_col, down_col):
                    if up and not down:
                        new_fb[row.internal_id] = "up"
                    elif down and not up:
                        new_fb[row.internal_id] = "down"
            st.session_state["feedback"] = new_fb
            # 长期记忆：本次 👍/👎 变化同步落本地库，下次会话仍认得这篇
            if new_fb != prev_fb:
                sync_feedback_to_storage(storage, shown, prev_fb, new_fb)
                if storage is not None:
                    try:
                        history = storage.get_all_feedback()
                    except Exception:  # noqa: BLE001
                        pass

            c1, c2 = st.columns([1, 3])
            with c1:
                if st.button(f"{AI_MARK} 语义精排 · 应用 👍/👎 纠偏重排", key="btn_rerank"):
                    pos = [i for i, v in new_fb.items() if v == "up"]
                    neg = [i for i, v in new_fb.items() if v == "down"]
                    if not pos and not neg:
                        st.warning("请先勾选 👍 或 👎")
                    else:
                        rerank_errors: List[Dict[str, Any]] = []
                        try:
                            with st.spinner("本地 Rocchio 重排 + 增量精排（不重复请求外部学术 API）…"):
                                ranking = st.session_state["ranking"]
                                ranking.rocchio(
                                    pos,
                                    neg,
                                    pos_weight=float(ec.rocchio_pos_weight),
                                    neg_weight=float(ec.rocchio_neg_weight),
                                )
                                reranked = asyncio.run(
                                    fine_rank_incremental(
                                        ranking,
                                        st.session_state["submitted_req"],
                                        display_columns,
                                        make_llm(cfg),
                                        st.session_state["eval_cache"],
                                        int(ec.top_n),
                                        error_log=rerank_errors,
                                        anchor_focus=getattr(plan_obj, "anchor_focus", "") or "",
                                        ignore_context=getattr(plan_obj, "ignore_context", "") or "",
                                        reference_directions=getattr(plan_obj, "reference_directions", []) or [],
                                    )
                                )
                                backfill_urls(reranked, bundle.candidates)
                        except Exception as exc:  # noqa: BLE001
                            rerank_diag = build_diagnosis(error=exc)
                            st.session_state["diag"] = rerank_diag
                            render_diagnosis(rerank_diag, expand=True)
                        else:
                            st.session_state["rows"] = reranked
                            if rerank_errors:
                                st.session_state["diag"] = build_diagnosis(
                                    bundle=st.session_state["bundle"], llm_errors=rerank_errors
                                )
                            st.session_state["rerank_notice"] = (
                                f"重排完成：正向 {len(pos)} 篇、负向 {len(neg)} 篇；已评估条目直接复用缓存。"
                            )
                            st.rerun()
            with c2:
                st.caption(
                    "Rocchio：q_new = q_old + "
                    f"{float(ec.rocchio_pos_weight):g} × mean(v_pos) − "
                    f"{float(ec.rocchio_neg_weight):g} × mean(v_neg)"
                    "（权重可在左侧 AI 调参中修改）。仅对『新进入 Top N 且尚未评估』的文献补跑 LLM 精排。"
                )

            st.markdown("---")
            st.subheader("导出（仅导出上表中勾选的行）")
            selected_ids = (
                set(edited.loc[edited["导出"] == True, "internal_id"].tolist())  # noqa: E712 - 显式比较 bool
                if len(edited)
                else set()
            )
            export_rows = [r for r in rows if r.internal_id in selected_ids]
            if not export_rows:
                st.caption("当前没有勾选可导出的行。")
            else:
                ex_df = rows_to_dataframe(export_rows, display_columns)
                d1, d2 = st.columns(2)
                with d1:
                    st.download_button(
                        "导出 CSV",
                        data=ex_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name="lit_finder_result.csv",
                        mime="text/csv",
                    )
                with d2:
                    st.download_button(
                        "导出 BibTeX",
                        data=to_bibtex(export_rows),
                        file_name="lit_finder_refs.bib",
                        mime="application/x-bibtex",
                    )
                st.caption(f"已选 {len(export_rows)} 篇")
                if st.button(f"🧺 将勾选的 {len(export_rows)} 篇加入左侧篮子",
                             key="btn_basket_from_seed", width="stretch"):
                    basket_add(export_rows, source="以文找文")

            # ---- 标准引文一键复制（两种模式通用）------------------------- #
            if export_rows:
                st.markdown("**标准引文一键复制**")
                seed_style = st.radio(
                    "引文样式",
                    STYLE_KEYS,
                    format_func=lambda k: STYLE_LABELS.get(k, k),
                    horizontal=True,
                    key="cite_style_seed",
                )
                st.code(
                    reference_list(export_rows, seed_style, number_by_global=False),
                    language="text",
                )
                st.caption("按当前表格勾选顺序编号；元数据与链接均来自检索层，模型未参与。")

            # ---- 选中文献：跨篇总结 + 原文/关联数据直链 ------------------- #
            st.markdown("---")
            summary_clicked = st.button(
                "📝 总结选中文献并获取数据/下载链接",
                type="primary",
                key="btn_summary",
                width="stretch",
                help="对表格里勾选的文献做跨篇总结，并按 DOI / 登录号抓取原文 PDF 与关联数据直链。",
            )
            if summary_clicked:
                if not llm_gate("跨篇总结与数据直链"):
                    pass  # llm_gate 已渲染解锁提示
                elif not selected_ids:
                    st.warning("请先在表格最左侧「导出」列勾选要总结的文献（当前 0 篇）。")
                else:
                    picked_rows = [r for r in rows if r.internal_id in selected_ids]
                    cand_map = {c.internal_id: c for c in bundle.candidates}
                    picked_cands = [cand_map[i] for i in sorted(selected_ids) if i in cand_map]
                    papers = [
                        rk.to_summary_paper(
                            row,
                            abstract=(cand_map[row.internal_id].abstract if row.internal_id in cand_map else ""),
                        )
                        for row in picked_rows
                    ]
                    res_diag = Diagnostics(secrets=[str(cfg["s2_key"])])
                    with st.spinner("抓取原文与关联数据链接 + 生成跨篇总结…"):
                        try:
                            resources = asyncio.run(
                                rv.fetch_paper_resources(
                                    picked_cands, email=str(cfg["email"]), diag=res_diag
                                )
                            )
                            summary_md = asyncio.run(
                                rk.summarize_selected(
                                    papers,
                                    st.session_state.get("submitted_req", ""),
                                    plan_obj,
                                    llm=make_llm(cfg),
                                )
                            )
                        except Exception as exc:  # noqa: BLE001
                            st.session_state["summary_report"] = {
                                "error": f"{type(exc).__name__}: {exc}",
                                "rows": picked_rows,
                                "resources": {},
                                "summary": "",
                            }
                        else:
                            st.session_state["summary_report"] = {
                                "error": "",
                                "rows": picked_rows,
                                "resources": resources,
                                "summary": summary_md,
                                "diag": {"routes": res_diag.as_list(), "notes": res_diag.notes},
                            }
                            st.session_state["summary_diag"] = {
                                "routes": res_diag.as_list(),
                                "notes": res_diag.notes,
                            }

            if st.session_state.get("summary_report"):
                render_summary_report(
                    st.session_state["summary_report"],
                    st.session_state.get("submitted_req", ""),
                )

            # ---- M2：零成本引文滚雪球（后向共被引 + 前向施引，0 次 LLM）------ #
            render_snowball_block(rows, selected_ids, "seed")

            # ---- M3：全文深度抽表 + 句级溯源（限勾选 ≤5 篇）----------------- #
            render_deep_extract_block(rows, selected_ids, "seed")

            # ---- M4：共识/冲突雷达（≤8 篇·1 次调用）+ 草稿引文体检 ---------- #
            render_conflict_radar_block(rows, selected_ids, "seed")
            render_factcheck_block(rows, selected_ids, "seed")


# --------------------------------------------------------------------------- #
# 主题模式 · Step 2：大纲人工把关（可编辑章节 / 增删 / 改检索词）
# --------------------------------------------------------------------------- #
with tab_topic:  # v2.0：大纲区块收进「按主题/大纲找文献」标签，切到其他标签自动隐藏
    if st.session_state.get("mode") == "outline" and st.session_state["stage"] >= 2:
        outline_plan = st.session_state.get("outline_plan")
        if outline_plan is not None:
            st.markdown("---")
            st.header("Step 2 · 大纲人工把关")
            st.caption(
                "每节的标题、写作要点、文献倾向与英文检索词都直接决定召回与精排结果，"
                "可以逐节修改、删除或新增后再开跑。"
            )
            draft: List[Dict[str, Any]] = list(st.session_state.get("outline_draft") or [])
            if not draft:
                st.warning("大纲章节为空：请回到 Step 1 重新生成，或在下方新增一节。")

            for item in draft:
                sid = str(item["section_id"])
                seed_widget(f"os_title_{sid}", item["title"])
                seed_widget(f"os_points_{sid}", item["writing_points"])
                seed_widget(f"os_pref_{sid}", item["lit_preference"])
                seed_widget(f"os_kw_{sid}", item["keywords"])
                seed_widget(f"os_hyde_{sid}", item["hyde_anchor_text"])
                seed_widget(f"os_count_{sid}", int(item["target_count"]))

                header = f"{sid} · {st.session_state.get(f'os_title_{sid}', item['title']) or '未命名章节'}"
                with st.expander(header, expanded=True):
                    e1, e2 = st.columns([3, 2])
                    with e1:
                        st.text_input("章节标题", key=f"os_title_{sid}")
                    with e2:
                        st.selectbox(
                            "文献倾向",
                            list(LIT_PREFERENCES.keys()),
                            format_func=lambda k: LIT_PREFERENCES.get(k, k),
                            key=f"os_pref_{sid}",
                        )
                    st.text_area("写作要点 / 论证目标", key=f"os_points_{sid}", height=68)
                    k1, k2 = st.columns([3, 1])
                    with k1:
                        st.text_input(
                            "英文检索词（逗号分隔，2~3 组短词）",
                            key=f"os_kw_{sid}",
                            help="OpenAlex 分区召回用这些短词；同时参与离线打分。",
                        )
                    with k2:
                        st.number_input("本节目标文献数", min_value=1, max_value=15, key=f"os_count_{sid}")
                    st.text_area(
                        f"虚拟锚点摘要（HyDE，{len(str(st.session_state.get(f'os_hyde_{sid}', '')).split())} 词）",
                        key=f"os_hyde_{sid}",
                        height=110,
                        help="各节用它做 Embedding 粗排，保证「同方向、不同领域」的文献也能被捞出来。",
                    )
                    # ---- ✦ 单节重生成：按最新写作要点重出检索词与锚点（只动本节两字段）---- #
                    points_now = str(st.session_state.get(f"os_points_{sid}", "") or "")
                    points_base = str(item.get("writing_points") or "")
                    if points_base and points_now != points_base and str(item.get("keywords") or "").strip():
                        st.caption("✏️ 检测到写作要点已修改：点击下方按钮可按最新要点重生成检索词与锚点。")
                    if st.button(
                        "✦ 按要点重生成关键词与锚点",
                        key=f"os_regen_{sid}",
                        help="仅更新本节检索词与锚点摘要；相同要点命中缓存，0 次模型调用。",
                    ):
                        if llm_gate("✦ 大纲单节重生成"):
                            with st.spinner("✦ 按最新写作要点重生成检索词与锚点…"):
                                res = rk.regenerate_section_queries_and_anchor(
                                    topic=str(outline_plan.topic),
                                    section_title=str(
                                        st.session_state.get(f"os_title_{sid}", "") or item["title"]
                                    ),
                                    writing_points=points_now or points_base,
                                    lit_preference=str(
                                        st.session_state.get(f"os_pref_{sid}", item["lit_preference"])
                                    ),
                                    llm=make_llm(cfg),
                                    storage=storage,
                                )
                            if res.get("ok"):
                                # 只更新本节的 keywords / anchor / 要点基线，绝不触碰其他分节
                                for d in st.session_state["outline_draft"]:
                                    if str(d["section_id"]) == sid:
                                        d["keywords"] = ", ".join(res.get("keywords") or [])
                                        d["hyde_anchor_text"] = str(res.get("anchor") or "")
                                        d["writing_points"] = points_now or points_base
                                        break
                                # 弹出旧控件值：rerun 后由 seed_widget 重新播种，避免 widget key 冲突
                                st.session_state.pop(f"os_kw_{sid}", None)
                                st.session_state.pop(f"os_hyde_{sid}", None)
                                st.success(
                                    "✦ 本节检索词与锚点已按最新要点重生成"
                                    + ("（缓存命中，0 模型调用）" if res.get("cached") else "。")
                                )
                                st.rerun()
                            else:
                                st.warning(str(res.get("reason") or "重生成失败，请稍后重试。"))
                    if st.button("🗑 删除本节", key=f"os_del_{sid}"):
                        st.session_state["outline_draft"] = [
                            d for d in draft if str(d["section_id"]) != sid
                        ]
                        for prefix in ("os_title_", "os_points_", "os_pref_", "os_kw_", "os_hyde_", "os_count_"):
                            st.session_state.pop(f"{prefix}{sid}", None)
                        st.rerun()

            add_col, filter_col = st.columns([1, 3])
            with add_col:
                if st.button("➕ 新增一节", key="btn_outline_add"):
                    existing = {str(d["section_id"]) for d in draft}
                    numbers = [int(re.sub(r"\D", "", s) or 0) for s in existing] or [0]
                    new_id = f"S{max(numbers) + 1}"
                    draft.append(
                        {
                            "section_id": new_id,
                            "title": "新增章节",
                            "writing_points": "",
                            "lit_preference": "balanced",
                            "keywords": "",
                            "hyde_anchor_text": "",
                            "target_count": 5,
                        }
                    )
                    st.session_state["outline_draft"] = draft
                    st.rerun()
            with filter_col:
                oc_year, oc3 = st.columns([2.2, 1])
                with oc_year:
                    st.caption("文献年份（0 = 不限）")
                    oy1, oy2 = st.columns(2)
                    with oy1:
                        seed_widget("of_ymin", int(ec.year_min or 0))
                        of_ymin = st.number_input(
                            "从哪年开始", min_value=0, max_value=2030, step=1, key="of_ymin",
                            help="最早从哪一年开始检索（0 = 不限）",
                        )
                    with oy2:
                        seed_widget("of_ymax", int(ec.year_max or 0))
                        of_ymax = st.number_input(
                            "最晚哪年发布", min_value=0, max_value=2030, step=1, key="of_ymax",
                            help="最晚到哪一年发布为止（0 = 不限）",
                        )
                with oc3:
                    seed_widget("of_abs", bool(ec.require_abstract))
                    of_abs = st.checkbox("必须有摘要", key="of_abs")

            if st.button("🚀 按大纲召回并配文献", type="primary", key="btn_outline_run"):
                if not draft:
                    st.error("至少保留一节才能配文献。")
                else:
                    sections: List[OutlineSection] = []
                    for item in draft:
                        sid = str(item["section_id"])
                        if not str(st.session_state.get(f"os_title_{sid}", "")).strip():
                            continue
                        sections.append(
                            OutlineSection(
                                section_id=sid,
                                title=str(st.session_state.get(f"os_title_{sid}", "")),
                                writing_points=str(st.session_state.get(f"os_points_{sid}", "")),
                                lit_preference=str(st.session_state.get(f"os_pref_{sid}", "balanced")),
                                keywords=parse_keywords(st.session_state.get(f"os_kw_{sid}", "")),
                                hyde_anchor_text=str(st.session_state.get(f"os_hyde_{sid}", "")),
                                target_count=int(st.session_state.get(f"os_count_{sid}", 5) or 5),
                            )
                        )
                    if not sections:
                        st.error("所有章节标题为空，无法开跑。")
                    else:
                        global_kw = list(getattr(outline_plan, "global_pubmed_keywords", None) or [])
                        if not global_kw:
                            global_kw = rk._ascii_tokens(str(outline_plan.topic), 5)
                        if not global_kw:
                            for section in sections:
                                global_kw.extend(section.keywords[:2])
                        run_plan = TopicOutlinePlan(
                            topic=str(outline_plan.topic),
                            paper_type=str(outline_plan.paper_type),
                            split_by_outline=bool(outline_plan.split_by_outline),
                            sections=sections,
                            global_pubmed_keywords=global_kw,
                        )
                        # 硬条件统一来自 EngineConfig（含年份 / 必须有摘要 / 语言）
                        ec.year_min = int(of_ymin) or None
                        ec.year_max = int(of_ymax) or None
                        ec.require_abstract = bool(of_abs)
                        filters: Dict[str, object] = ec.hard_filters()
                        llm_errors: List[Dict[str, Any]] = []
                        cache_stats: Dict[str, int] = {}
                        try:
                            with st.spinner("分区召回（OpenAlex 每节 1~2 次 + PubMed/S2 全局补漏）…"):
                                outline_bundle = asyncio.run(
                                    rv.retrieve_by_outline(
                                        run_plan,
                                        email=str(cfg["email"]),
                                        s2_key=str(cfg["s2_key"]),
                                        enable_s2=bool(ec.enable_s2),
                                        enable_pubmed=bool(ec.enable_pubmed),
                                        filters=filters,
                                        per_section_page=int(ec.openalex_per_page),
                                        global_s2=10,
                                        global_pubmed=20,
                                    )
                                )
                            with st.spinner("各节 Embedding 粗排 + LLM 分区精排…"):
                                outline_rows = asyncio.run(
                                    rk.rank_and_assign_sections(
                                        run_plan,
                                        outline_bundle.candidates,
                                        embedder=embedder,
                                        llm=make_llm(cfg),
                                        total_limit=45,
                                        error_log=llm_errors,
                                        cache_stats=cache_stats,
                                    )
                                )
                        except Exception as exc:  # noqa: BLE001
                            diag = build_diagnosis(error=exc)
                            st.session_state["outline_diag"] = diag
                            render_diagnosis(diag, expand=True)
                        else:
                            st.session_state["outline_plan"] = run_plan
                            st.session_state["outline_bundle"] = outline_bundle
                            st.session_state["outline_rows"] = outline_rows
                            st.session_state["outline_counts"] = outline_bundle.raw_counts
                            outline_diag = build_diagnosis(
                                bundle=outline_bundle, llm_errors=llm_errors
                            )
                            outline_diag["llm_cache_hits"] = int(cache_stats.get("hits", 0))
                            outline_diag["llm_cache_misses"] = int(cache_stats.get("misses", 0))
                            st.session_state["outline_diag"] = outline_diag
                            st.session_state["stage"] = 3
                            st.rerun()


# --------------------------------------------------------------------------- #
# 主题模式 · Step 3：分节结果 + 引文一键复制 + 大纲导出
with tab_topic:  # v2.0：大纲区块收进「按主题/大纲找文献」标签，切到其他标签自动隐藏
    if (
        st.session_state.get("mode") == "outline"
        and st.session_state["stage"] >= 3
        and st.session_state.get("outline_plan") is not None
    ):
        st.markdown("---")
        st.header("Step 3 · 分节文献配置")
        outline_plan = st.session_state["outline_plan"]
        outline_rows: List[Any] = list(st.session_state.get("outline_rows") or [])
        outline_bundle = st.session_state.get("outline_bundle")
        counts: Dict[str, Any] = st.session_state.get("outline_counts") or {}

        if counts:
            st.caption(
                "召回：" + " · ".join(f"{k} {v}" for k, v in counts.items())
                + f" ｜ 去重后候选池 {len(outline_bundle.candidates) if outline_bundle else 0} 篇"
            )
        stats = outline_stats(outline_rows)
        st.caption(
            f"共配到 {stats['total']} 篇 / {len(outline_plan.sections)} 节，"
            f"其中开放获取 PDF {stats['pdf']} 篇。序号 [1]、[2]… 为全文统一编号，可直接用于正文标注。"
        )

        outline_diag = st.session_state.get("outline_diag") or {}
        if outline_diag.get("severity") in ("error", "warning"):
            render_diagnosis(outline_diag, expand=False)

        if not outline_rows:
            st.info(
                "没有配到文献：可能是主题关键词过于生僻（可宽化英文检索词），"
                "或硬条件过严（年份/必须有摘要）。展开下方诊断可看每一步损耗。"
            )

        # 视图切换：桌面紧凑列表 / 手机卡片（v2.0，双模式均支持）
        outline_view = st.radio(
            "结果视图",
            ["🖥️ 桌面表格", "📱 手机卡片"],
            horizontal=True,
            key="view_mode_outline",
        ) if outline_rows else "🖥️ 桌面表格"

        for order, section in enumerate(outline_plan.sections, 1):
            mine = [r for r in outline_rows if str(getattr(r, "section_id", "")) == section.section_id]
            with st.expander(f"{order}. {section.title}（{len(mine)} 篇）", expanded=bool(mine)):
                if section.writing_points:
                    st.caption(f"写作要点：{section.writing_points}")
                if not mine:
                    st.caption("本节暂未配到文献，可调高每节目标数或换一组英文检索词后重跑。")
                    continue
                if st.button(f"🧺 本节 {len(mine)} 篇全部加入篮子",
                             key=f"bk_add_sec_{section.section_id}", width="stretch"):
                    basket_add(mine, source=f"大纲 {section.section_id}")
                if outline_view.endswith("手机卡片"):
                    render_paper_cards(mine, list(columns), f"card_out_{section.section_id}",
                                       selectable=False)
                    continue
                for row in mine:
                    year = getattr(row, "year", None) or "年份未标注"
                    journal = str(getattr(row, "journal", "") or "")
                    cited = int(getattr(row, "cited_by_count", 0) or 0)
                    role = str(getattr(row, "citation_role", "") or "")
                    st.markdown(
                        f"**[{row.global_index}] {row.title}**　{year}"
                        + (f"　·　{journal}" if journal else "")
                        + f"　·　被引 {cited}"
                        + (f"　·　`{role}`" if role else "")
                    )
                    usage = str(getattr(row, "citation_usage", "") or "")
                    if usage:
                        st.caption(f"本节可用论据：{usage}")
                    landing = str(getattr(row, "landing_url", "") or "")
                    pdf = str(getattr(row, "oa_pdf_url", "") or "")
                    links: List[str] = []
                    if pdf:
                        links.append(f"📄 [原文 PDF]({pdf})")
                    if landing:
                        links.append(f"🔗 [DOI 跳转]({landing})")
                    if links:
                        st.markdown("　".join(links))
                    if st.button("🧺 加入篮子",
                                 key=f"bk_add_out_{section.section_id}_{row.internal_id}"):
                        basket_add(row, source="大纲")
                    st.markdown("")

        if outline_rows:
            st.markdown("---")
            st.subheader("标准引文一键复制")
            style_key = st.radio(
                "引文样式",
                STYLE_KEYS,
                format_func=lambda k: STYLE_LABELS.get(k, k),
                horizontal=True,
                key="cite_style_outline",
            )
            st.code(reference_list(outline_rows, style_key), language="text")
            st.caption("引文由代码按 API 真实元数据拼装，模型未参与；序号与上方正文标注一致。")

            outline_md = build_outline_markdown(outline_plan, outline_rows, style=style_key)
            d1, d2, d3 = st.columns(3)
            with d1:
                st.download_button(
                    "⬇️ 下载带引文大纲 (.md)",
                    data=outline_md.encode("utf-8"),
                    file_name="lit_finder_outline.md",
                    mime="text/markdown",
                    key="dl_outline_md",
                )
            with d2:
                st.download_button(
                    "⬇️ 下载对齐 .bib",
                    data=to_bibtex_aligned(outline_rows).encode("utf-8"),
                    file_name="lit_finder_outline.bib",
                    mime="application/x-bibtex",
                    key="dl_outline_bib",
                )
            with d3:
                st.download_button(
                    "⬇️ 下载引文表 (.txt)",
                    data=reference_list(outline_rows, style_key).encode("utf-8"),
                    file_name="lit_finder_references.txt",
                    mime="text/plain",
                    key="dl_outline_txt",
                )

            # ---- M2：零成本引文滚雪球（卡片模式联动勾选；未勾选自动取 Top 5）---- #
            render_snowball_block(outline_rows, _outline_selected_ids(), "outline")

            # ---- M3：全文深度抽表 + 句级溯源（卡片模式联动勾选）----------- #
            render_deep_extract_block(outline_rows, _outline_selected_ids(), "outline")

            # ---- M4：共识/冲突雷达 + 草稿引文体检（卡片模式联动勾选）---- #
            render_conflict_radar_block(outline_rows, _outline_selected_ids(), "outline")
            render_factcheck_block(outline_rows, _outline_selected_ids(), "outline")

        if outline_diag:
            with st.expander("分区召回与精排诊断"):
                render_diagnosis(outline_diag, expand=True)
