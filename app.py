"""lit-finder —— 以文找文 + 个性化方法/数据精准筛选（Streamlit UI）。

三步漏斗：Step 1 种子与需求 -> Step 2 人工确认检索式 -> Step 3 结构化对比表。
所有 URL 只由代码层按 internal_id 回填，LLM 全程接触不到。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
load_dotenv(BASE / ".env")

# 避免 httpx 的 INFO 日志刷屏界面
logging.getLogger("httpx").setLevel(logging.WARNING)

from ranker import (  # noqa: E402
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
from diagnostics import build_diagnosis, diagnose_text  # noqa: E402
from parser import ParsedDocument, parse_document  # noqa: E402
from report import (  # noqa: E402
    NO_LINK_TIP,
    build_report_markdown,
    count_links,
    data_source_text,
)
from retrievers import Diagnostics, retrieve_all  # noqa: E402
import ranker as rk  # noqa: E402  模块级引用：便于单测替换 fetch/summarize
import retrievers as rv  # noqa: E402
from schemas import (  # noqa: E402
    DIRECTION_COLUMN,
    DIRECTION_LABELS,
    PERSPECTIVES,
    PaperEvaluation,
    get_preset,
    normalize_language,
    with_direction_column,
)

st.set_page_config(page_title="lit-finder · 以文找文", page_icon="📚", layout="wide")

# 会话状态版本：改动 SearchPlan / ResultRow 结构时必须 +1，
# 否则旧会话里的旧类实例会让新代码直接抛 AttributeError。
APP_STATE_VERSION = "2026-12-11.5"
# 版本不一致时需要丢弃的状态键（含控件键，避免旧输入串到新流程）
_VERSIONED_KEYS = (
    "plan", "bundle", "ranking", "rows", "eval_cache", "feedback", "last_counts",
    "diag", "parsed", "parsed_src", "eval_columns", "rerank_notice",
    "submitted_doi", "submitted_title", "submitted_req", "stage",
    "plan_query", "plan_anchor", "plan_ignore", "plan_hyde",
    "f_ymin", "f_ymax", "f_abs", "f_lang", "f_minc",
    "summary_report", "summary_diag",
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


def _s2_core_query(plan: Any, query: str, max_words: int = 5) -> str:
    """S2 无种子兜底：只发 1 条精炼核心词查询，不并发多查（控制延迟）。"""
    keywords = [str(k).strip() for k in (getattr(plan, "keywords", None) or []) if str(k).strip()]
    if keywords:
        return " ".join(keywords[:3])
    return " ".join(str(query).split()[:max_words]).strip()


# --------------------------------------------------------------------------- #
# 配置（Embedding 与 LLM 完全解耦）
# --------------------------------------------------------------------------- #
def read_config() -> Dict[str, object]:
    return {
        "llm_key": os.getenv("LLM_API_KEY", "").strip(),
        "llm_base": os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip(),
        "llm_model": os.getenv("LLM_MODEL", "deepseek-chat").strip(),
        "structured": os.getenv("LLM_STRUCTURED_MODE", "json_object").strip(),
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0") or "0"),
        "emb_model": os.getenv("EMBEDDING_MODEL", "local-hash-v1").strip(),
        "emb_base": os.getenv("EMBEDDING_BASE_URL", "").strip(),
        "emb_key": os.getenv("EMBEDDING_API_KEY", "").strip(),
        "emb_force": os.getenv("EMBEDDING_FORCE_LOCAL", "0") == "1",
        "email": os.getenv("OPENALEX_EMAIL", "anonymous@example.com").strip(),
        "s2_key": os.getenv("S2_API_KEY", "").strip(),
        "pubmed": os.getenv("ENABLE_PUBMED", "1") != "0",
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
    return Embedder(
        model=str(cfg["emb_model"]),
        api_key=str(cfg["emb_key"]),
        base_url=str(cfg["emb_base"]),
        force_local=bool(cfg["emb_force"]),
    )


def secret_list(cfg: Dict[str, object]) -> List[str]:
    """诊断输出前要抹掉的敏感串。"""
    return [str(cfg.get(k) or "") for k in ("llm_key", "s2_key", "emb_key")]


@st.cache_data(show_spinner=False)
def cached_parse(filename: str, data: bytes) -> ParsedDocument:
    """按文件字节流缓存解析结果，交互重跑时不再重复解析 PDF。"""
    return parse_document(data, filename)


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
def init_state() -> None:
    # 会话版本戳：schema 一改，旧会话里的 SearchPlan / ResultRow 就是「旧类实例」，
    # 新代码按新字段访问会直接 AttributeError。这里先整体丢弃旧状态再重建。
    if st.session_state.get("state_ver") != APP_STATE_VERSION:
        for key in _VERSIONED_KEYS:
            st.session_state.pop(key, None)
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
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def on_preset_change() -> None:
    key = st.session_state["preset_sel"]
    st.session_state["preset"] = key
    st.session_state["cols_area"] = "\n".join(PERSPECTIVES[key].extraction_columns)


init_state()
cfg = read_config()
embedder = make_embedder(cfg)
columns: List[str] = [line.strip() for line in str(st.session_state["cols_area"]).splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# 侧边栏
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("📚 lit-finder")
    st.caption("以文找文 · 方法/数据精准抽表")
    st.markdown("---")

    st.selectbox(
        "视角预设",
        list(PERSPECTIVES.keys()),
        format_func=lambda k: PERSPECTIVES[k].name,
        key="preset_sel",
        on_change=on_preset_change,
    )
    st.caption(PERSPECTIVES[st.session_state["preset"]].description)
    st.text_area("抽取列（每行一个）", key="cols_area", height=170)
    st.caption("增删抽取列不重新请求学术 API；只补跑需要 LLM 精排的列。")

    st.markdown("---")
    st.subheader("数据源")
    st.checkbox("OpenAlex（主力，必开）", value=True, disabled=True)
    use_s2 = st.checkbox("Semantic Scholar 相似推荐", value=True)
    use_pubmed = st.checkbox("PubMed 补充召回", value=bool(cfg["pubmed"]))
    top_n = st.slider("精排上限 Top N", 3, 30, 10)

    st.markdown("---")
    st.subheader("运行状态")
    if cfg["llm_key"]:
        st.success(f"LLM：{cfg['llm_model']}（{cfg['structured']}）")
    else:
        st.warning("未配置 LLM_API_KEY：当前为离线评估器（非 LLM 判定）。填 .env 后自动切换。")

    if embedder.mode == "local":
        st.info(
            "Embedding：本地离线哈希向量。\n\n"
            "DeepSeek 官方无 /embeddings 端点，请保持 EMBEDDING_BASE_URL / EMBEDDING_API_KEY 留空；"
            "若另有兼容 embedding 服务，在 .env 中单独配置即可提升语义召回质量。"
        )
    else:
        st.success(f"Embedding：{cfg['emb_model']} @ {cfg['emb_base']}")

    if st.button("重置会话"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# --------------------------------------------------------------------------- #
# Step 1：种子与需求（双入口：上传文件 / 输入 DOI·标题）
# --------------------------------------------------------------------------- #
st.header("Step 1 · 种子与需求")

tab_file, tab_meta = st.tabs(["📄 上传文献文件", "🔍 输入 DOI / 标题"])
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
        st.caption("不传文件也行：切到右侧标签页直接填 DOI / 标题。")
    else:
        try:
            parsed_doc = cached_parse(upload.name, upload.getvalue())
        except Exception as exc:  # noqa: BLE001 - 解析失败不能拖垮页面
            st.session_state["parsed"] = None
            st.error(f"解析失败：{type(exc).__name__}: {exc}")
        else:
            st.session_state["parsed"] = parsed_doc
            st.session_state["parsed_src"] = "upload"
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

with tab_meta:
    c1, c2 = st.columns(2)
    with c1:
        seed_doi_in = st.text_input("种子 DOI", placeholder="10.1038/nature12373", key="seed_doi_in")
    with c2:
        seed_title_in = st.text_input("种子标题（可选，用于反查 DOI）", key="seed_title_in")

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
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        f_ymin = st.number_input("年份下限(0=不限)", value=0, key="f_ymin")
    with c2:
        f_ymax = st.number_input("年份上限(0=不限)", value=0, key="f_ymax")
    with c3:
        f_abs = st.checkbox("必须有摘要", value=True, key="f_abs")
    with c4:
        f_lang = st.text_input("语言(如 en，留空=不限)", value="", key="f_lang")
    with c5:
        f_minc = st.number_input("最少被引", value=0, key="f_minc")

    if llm_ymin or llm_ymax or llm_lang:
        st.caption(
            "ℹ️ LLM 建议（**未生效**）：年份 "
            f"{llm_ymin or '不限'}–{llm_ymax or '不限'}，语言 {llm_lang or '不限'}。"
            "这类条件会显著减少召回，需要限制时请手动填入上面的控件。"
        )

    lang_norm = normalize_language(f_lang)
    if f_lang.strip():
        if lang_norm:
            st.caption(f"语言已归一化为 ISO-639-1：`{lang_norm}`（OpenAlex 只认两字母代码，写 English 会 0 召回）")
        else:
            st.caption("⚠️ 无法识别的语言写法，本次将忽略语言过滤；可填 en / zh。")

    # 统一走 _plan_get：即使命中旧版 SearchPlan（无这些字段），也只是取到默认值，
    # 不会把整页打成红屏。NEW-AXES
    plan_dirs = list(_plan_get(plan, "reference_directions", []) or [])
    if plan_dirs:
        st.caption("参考方向：" + "、".join(plan_dirs) + f"（抽取表会自动附加「{DIRECTION_COLUMN}」列）")
    if plan.boolean_queries:
        st.caption("建议布尔式（仅供参考）：" + " ｜ ".join(plan.boolean_queries[:3]))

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

    st.caption(f"抽取列（左侧可改）：{'、'.join(columns) if columns else '未设置'}")

    if st.button("② 召回并精排", type="primary", key="btn_retrieve"):
        filters: Dict[str, object] = {"require_abstract": f_abs}
        if f_ymin:
            filters["year_min"] = f_ymin
        if f_ymax:
            filters["year_max"] = f_ymax
        if f_lang.strip():
            filters["language"] = f_lang.strip()
        if f_minc:
            filters["min_citations"] = f_minc
        plan.query = plan_query
        plan.hard_filters = filters
        _plan_set(plan, "anchor_focus", plan_anchor.strip())
        _plan_set(plan, "ignore_context", plan_ignore.strip())
        _plan_set(plan, "hyde_anchor_text", plan_hyde.strip())
        base_columns = columns or plan.extraction_columns
        eval_columns = with_direction_column(base_columns, plan_dirs)
        plan.extraction_columns = eval_columns

        llm_errors: List[Dict[str, Any]] = []
        try:
            with st.spinner("召集中（OpenAlex / S2 / PubMed，单路失败自动降级）…"):
                bundle = asyncio.run(
                    retrieve_all(
                        query=plan_query,
                        filters=filters,
                        email=str(cfg["email"]),
                        s2_key=str(cfg["s2_key"]),
                        enable_s2=bool(use_s2),
                        enable_pubmed=bool(use_pubmed),
                        seed_doi=st.session_state["submitted_doi"] or None,
                        seed_title=st.session_state["submitted_title"] or None,
                        reference_directions=plan_dirs,
                        keywords=list(getattr(plan, "keywords", []) or []),
                        s2_query=_s2_core_query(plan, plan_query),
                        limits={"keyword": 100, "citations": 25, "references": 25, "title": 5, "s2": 10, "pubmed": 20},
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
                        int(top_n),
                        error_log=llm_errors,
                        anchor_focus=_plan_get(plan, "anchor_focus", ""),
                        ignore_context=_plan_get(plan, "ignore_context", ""),
                        reference_directions=plan_dirs,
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
            st.session_state["diag"] = build_diagnosis(bundle=bundle, llm_errors=llm_errors)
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
        st.info(
            "没有可展示的条目，因此跳过了结果表渲染。"
            "上方的诊断详情里有每一步的损耗，能直接看出是接口 0 返回还是硬过滤筛空。"
        )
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
        if sort_by.startswith("相关度"):
            shown.sort(key=lambda r: (-r.relevance_score, -r.rerank_score))
        elif sort_by.startswith("Rocchio"):
            shown.sort(key=lambda r: -r.rerank_score)
        else:
            shown.sort(key=lambda r: -r.coarse_score)

        edited = pd.DataFrame()
        new_fb: Dict[str, str] = {}

        if not shown:
            st.warning(
                "当前筛选条件下 0 篇可展示：把「按相关度过滤」滑到 0，或展开下方诊断详情定位原因。"
            )
            render_diagnosis(diag, expand=True)
        else:
            df = rows_to_dataframe(shown, display_columns)

            feedback: Dict[str, str] = st.session_state["feedback"]
            # 勾选列显式构造为 bool：空列表会让 pandas 推成 float64，
            # CheckboxColumn 遇到 float 会直接抛异常。
            df.insert(0, "👎", pd.Series([feedback.get(r.internal_id) == "down" for r in shown], dtype="bool"))
            df.insert(0, "👍", pd.Series([feedback.get(r.internal_id) == "up" for r in shown], dtype="bool"))
            df.insert(0, "导出", pd.Series([True] * len(shown), dtype="bool"))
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

            c1, c2 = st.columns([1, 3])
            with c1:
                if st.button("应用 👍/👎 纠偏重排", key="btn_rerank"):
                    pos = [i for i, v in new_fb.items() if v == "up"]
                    neg = [i for i, v in new_fb.items() if v == "down"]
                    if not pos and not neg:
                        st.warning("请先勾选 👍 或 👎")
                    else:
                        rerank_errors: List[Dict[str, Any]] = []
                        try:
                            with st.spinner("本地 Rocchio 重排 + 增量精排（不重复请求外部学术 API）…"):
                                ranking = st.session_state["ranking"]
                                ranking.rocchio(pos, neg)
                                reranked = asyncio.run(
                                    fine_rank_incremental(
                                        ranking,
                                        st.session_state["submitted_req"],
                                        display_columns,
                                        make_llm(cfg),
                                        st.session_state["eval_cache"],
                                        int(top_n),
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
                    "Rocchio：q_new = q_old + 0.7 × mean(v_pos) − 0.5 × mean(v_neg)。"
                    "仅对『新进入 Top N 且尚未评估』的文献补跑 LLM 精排。"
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
                if not selected_ids:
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
