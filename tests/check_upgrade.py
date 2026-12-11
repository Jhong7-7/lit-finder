"""增量升级的验证脚本：文件上传入口 + 指定「参考方向」定向检索。

覆盖：
A. 文档解析层：DOI 正则与清洗、PDF 文本提取、参考文献截断、扫描版拦截、标题兜底。
B. 无线上种子 ID 的本地草稿降级：引文 / 参考文献记「跳过」，S2 改关键词兜底，PubMed 配额补偿。
C. 定向检索：SearchPlan 产出 anchor_focus / ignore_context / hyde_anchor_text，粗排查询切换到锚点。
D. UI：上传入口与参考方向多选、Step 2 保留轴/剥离轴/锚点编辑、Step 3「方向对标点」列渲染。

用法：cd <仓库根目录> && ./.venv/Scripts/python.exe tests/check_upgrade.py
（全部离线，不请求任何外部接口）
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

ROOT = _Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import asyncio
import json
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from core import retrievers as rv
from core.parser import ParsedDocument, extract_doi, guess_title, parse_document, strip_references
from core.ranker import MockLLMClient, resolve_coarse_query
from core.retrievers import retrieve_all
from core.schemas import (
    DIRECTION_COLUMN,
    PaperCandidate,
    ResultRow,
    SearchPlan,
    get_preset,
    with_direction_column,
)

RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


def make_pdf(pages: list[str], meta: dict | None = None) -> bytes:
    """用 pymupdf 现造一个 PDF（纯 ASCII，避免字体缺字）。"""
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 780), text, fontsize=9)
    if meta:
        doc.set_metadata(meta)
    data = doc.tobytes()
    doc.close()
    return data


# --------------------------------------------------------------------------- #
# A. 文档解析层
# --------------------------------------------------------------------------- #
print("[A] 文档解析层")

check("DOI 尾随句号被清洗", extract_doi("see doi:10.1038/nature12373.") == "10.1038/nature12373")
check("DOI 被括号包裹", extract_doi("(10.1016/j.cell.2020.01.001)") == "10.1016/j.cell.2020.01.001")
check("DOI url 形式", extract_doi("https://doi.org/10.1000/xyz123,") == "10.1000/xyz123")
check("无 DOI 文本返回 None", extract_doi("no identifier here at all") is None)
check("位数不足不算 DOI", extract_doi("10.1/abc") is None)
check("多 DOI 取第一个", extract_doi("A 10.1000/aa.1 b 10.2000/bb.2").startswith("10.1000/aa"))

refs = (
    "Title: A study of things\nAbstract: we do things.\nMethods: lots.\n"
    "References\n1. Smith J. Something. 2019.\n2. Doe A. Other. 2020.\n"
)
body = strip_references(refs)
check("切成参考文献前正文", "References" not in body and "Smith J" not in body)
check("正文部分保留", "Abstract: we do things." in body)
check("无参考文献标题时原样返回", strip_references("just body text") == "just body text")

pdf_pages = [
    "Deep Learning for Cross-Domain Tabular Data Modeling\n\n"
    "Abstract: We propose a framework that couples gradient boosting with\n"
    "self-supervised pretraining for tabular data.\n\n"
    "DOI: 10.1234/upgrade.test.2020.001\n",
    "1 Introduction\n" + ("We describe the experimental protocol and the datasets used. " * 10),
    "References\n[1] Smith J. 10.9999/fake.ref.2019.999 Another paper about nothing.\n"
    "[2] Doe A. Yet another reference entry.\n",
]
pdf_doc = parse_document(make_pdf(pdf_pages), "upgrade_sample.pdf")
check("PDF 识别为 pdf", pdf_doc.kind == "pdf")
check("PDF 页数正确", pdf_doc.page_count == 3, str(pdf_doc.page_count))
check("PDF 有文本层", pdf_doc.has_text_layer and not pdf_doc.is_scanned)
check("PDF DOI 取正文而非参考文献", pdf_doc.doi == "10.1234/upgrade.test.2020.001", str(pdf_doc.doi))
check("PDF 参考文献已切掉", pdf_doc.references_cut and "10.9999" not in pdf_doc.clean_text)
check("PDF 标题取自首行", pdf_doc.title.startswith("Deep Learning for Cross-Domain"), pdf_doc.title)
check("正文截断 <= 8000", len(pdf_doc.clean_text) <= 8000, str(len(pdf_doc.clean_text)))
check("状态栏含 DOI 与引文网络", "10.1234/upgrade.test.2020.001" in pdf_doc.status_line())

scan_doc = parse_document(make_pdf(["   "]), "scanned.pdf")
check("扫描版标记 is_scanned", scan_doc.is_scanned is True)
check("扫描版无正文", not scan_doc.clean_text)
check("扫描版不可用", scan_doc.ok is False)
check("扫描版状态栏提示", "扫描件" in scan_doc.status_line())

bad_doc = parse_document(b"", "empty.pdf")
check("空文件给出错误", bool(bad_doc.error) and not bad_doc.ok)

# 本地草稿：txt 无 DOI
draft_txt = (
    "# Cross-Domain Transfer of Gradient Boosting Pipelines\n\n"
    "Abstract: This local draft describes a transferable modeling pipeline.\n"
    + ("We discuss feature engineering, calibration and evaluation in detail. " * 6)
    + "\n\nReferences\n[1] internal note\n"
)
txt_bytes = draft_txt.encode("utf-8")
txt_doc = parse_document(txt_bytes, "local_draft.md")
check("md 视为文本", txt_doc.kind == "text")
check("md 未命中 DOI", txt_doc.doi is None)
check("md 标题取自首行", txt_doc.title.startswith("Cross-Domain Transfer"), txt_doc.title)
check("md 正文非空", len(txt_doc.clean_text) > 200)

gbk_bytes = "中文草稿标题\n\n摘要：这是一段中文正文。".encode("gb18030")
gbk_doc = parse_document(gbk_bytes, "中文草稿.txt")
check("GBK 文本可解码", "中文草稿标题" in (gbk_doc.clean_text + gbk_doc.title), gbk_doc.title)

check("标题兜底用文件名", guess_title("", "", "some_file_name.pdf") == "some_file_name")

# --------------------------------------------------------------------------- #
# B. 无线上种子 ID 的降级（打桩，不联网）
# --------------------------------------------------------------------------- #
print("[B] 无种子降级")

CAPTURED: dict = {}


def fake_abs(n: int, tag: str) -> list[PaperCandidate]:
    return [
        PaperCandidate(
            title=f"{tag} paper {i}",
            abstract=("We present a transferable pipeline with calibration. " * 6),
            year=2021,
            doi=f"10.5555/{tag}.{i}",
            source="openalex",
            landing_url=f"https://doi.org/10.5555/{tag}.{i}",
        )
        for i in range(n)
    ]


class FakeOA:
    def __init__(self, email: str, timeout: float = 20.0) -> None:
        self.email = email

    async def resolve_seed(self, client, doi, title, diag=None):
        return None, None

    async def by_keyword(self, client, query, filters, limit, diag=None, per_page_cap=None):
        CAPTURED["kw_limit"] = limit
        CAPTURED["kw_per_page_cap"] = per_page_cap
        return fake_abs(3, "kw")

    async def by_title(self, client, title, filters, limit, diag=None):
        return []

    async def by_citations(self, client, seed_id, filters, limit, diag=None):
        if not seed_id:
            return []
        raise AssertionError("无种子时不应请求引文路")

    async def by_references(self, client, seed_id, filters, limit, diag=None):
        if not seed_id:
            return []
        raise AssertionError("无种子时不应请求参考文献路")


class FakeS2:
    def __init__(self, api_key: str = "") -> None:
        self.api_key = api_key

    async def resolve_paper_id(self, client, doi, title, diag=None):
        raise AssertionError("无种子时不应解析 S2 paperId")

    async def search(self, client, query, limit, diag=None):
        # 无种子时改为「一条精炼核心词」兜底，不再整路跳过
        CAPTURED["s2_query"] = query
        return []


class FakePM:
    def __init__(self, retmax: int = 10, timeout: float = 20.0) -> None:
        self.retmax = retmax

    async def search(self, client, term, diag=None):
        CAPTURED["pm_limit"] = self.retmax
        return []


_orig = (rv.OpenAlexRetriever, rv.S2Retriever, rv.PubMedRetriever)
rv.OpenAlexRetriever, rv.S2Retriever, rv.PubMedRetriever = FakeOA, FakeS2, FakePM
try:
    bundle = asyncio.run(
        retrieve_all(
            query="gradient boosting transfer",
            filters={"require_abstract": True},
            email="t@example.com",
            enable_s2=True,
            enable_pubmed=True,
            seed_doi=None,
            seed_title=txt_doc.title,
            limits={"keyword": 15, "citations": 12, "references": 12, "title": 5, "s2": 10, "pubmed": 10},
        )
    )
    error = None
except Exception as exc:  # noqa: BLE001
    bundle, error = None, exc
finally:
    rv.OpenAlexRetriever, rv.S2Retriever, rv.PubMedRetriever = _orig

check("降级链路 0 异常", error is None, f"{type(error).__name__}: {error}" if error else "")
if bundle is not None:
    states = {r["路由"]: r for r in bundle.diagnostics}
    check("关键词路正常召回", len(bundle.candidates) == 3, str(len(bundle.candidates)))
    # P3 之后：关键词按 per-page 满额取，不再因无种子翻倍
    check("无种子时关键词配额不再翻倍", CAPTURED.get("kw_limit") == 15, str(CAPTURED.get("kw_limit")))
    check("PubMed 配额补偿为 1.5 倍", CAPTURED.get("pm_limit") == 15, str(CAPTURED.get("pm_limit")))
    for route in ("OpenAlex 引文(citations)", "OpenAlex 参考文献(references)"):
        rec = states.get(route, {})
        check(f"{route} 记为跳过", rec.get("状态") == "跳过", str(rec.get("状态")))
        check(f"{route} 原因含无线上种子", "无线上种子" in str(rec.get("备注", "")), str(rec.get("备注", ""))[:60])
    # P1 之后：S2 不再整路跳过，改走 1 条精炼核心词查询
    check(
        "S2 改为关键词兜底（不再整路跳过）",
        any("关键词" in k for k in bundle.raw_counts),
        str(list(bundle.raw_counts)),
    )
    check("S2 兜底查询为精炼核心词", CAPTURED.get("s2_query") == "gradient boosting transfer", str(CAPTURED.get("s2_query")))
    check("没有任何路由被记成失败", all(r["状态"] != "失败" for r in bundle.diagnostics))
    check("补偿说明已记录", any("配额补偿" in n for n in bundle.notes), str(bundle.notes)[:80])

# --------------------------------------------------------------------------- #
# C. 定向参考：锚点生成 + 粗排查询切换
# --------------------------------------------------------------------------- #
print("[C] 定向参考")

DIRS = ["研究方法与模型", "数据集与特征"]
mock = MockLLMClient()


async def _plan(directions: list[str]) -> SearchPlan:
    return await mock.generate_plan(
        "找可迁移的表格数据建模流程，要求报告校准与外部验证。",
        None,
        txt_doc.title,
        get_preset("general"),
        ["研究方法", "数据来源"],
        clean_text=txt_doc.clean_text,
        reference_directions=directions,
    )


plan_on = asyncio.run(_plan(DIRS))
check("anchor_focus 非空", bool(plan_on.anchor_focus.strip()), plan_on.anchor_focus[:60])
check("ignore_context 非空", bool(plan_on.ignore_context.strip()))
check("hyde_anchor_text 非空", len(plan_on.hyde_anchor_text) > 120, str(len(plan_on.hyde_anchor_text)))
check("anchor 含方向英文短语", "methodology" in plan_on.anchor_focus.lower(), plan_on.anchor_focus[:80])
check("reference_directions 已回填", plan_on.reference_directions == DIRS, str(plan_on.reference_directions))
check("boolean_queries 非空", bool(plan_on.boolean_queries))

fallback = "原始种子摘要关键词串"
check("粗排查询切换为锚点", resolve_coarse_query(plan_on, fallback) == plan_on.hyde_anchor_text)
check("锚点不含端点 URL", "http" not in plan_on.hyde_anchor_text.lower())

plan_off = asyncio.run(_plan([]))
check("无方向时 anchor 为空", not plan_off.anchor_focus and not plan_off.hyde_anchor_text)
check("无方向时回退原文", resolve_coarse_query(plan_off, fallback) == fallback)

check(
    "自动附加方向对标点列",
    with_direction_column(["研究方法", "数据来源"], DIRS) == ["研究方法", "数据来源", DIRECTION_COLUMN],
)
check("无方向时不加列", with_direction_column(["研究方法"], []) == ["研究方法"])
check(
    "不重复附加方向列",
    with_direction_column(["研究方法", DIRECTION_COLUMN], DIRS) == ["研究方法", DIRECTION_COLUMN],
)

evals = asyncio.run(
    mock.evaluate(
        fake_abs(2, "dir"),
        ["研究方法", DIRECTION_COLUMN],
        "找可迁移的表格数据建模流程",
        anchor_focus=plan_on.anchor_focus,
        ignore_context=plan_on.ignore_context,
        reference_directions=DIRS,
    )
)
check("抽表含方向对标点", all(DIRECTION_COLUMN in e.extracted for e in evals))
check("抽表含普通列", all("研究方法" in e.extracted for e in evals))

# --------------------------------------------------------------------------- #
# D. UI
# --------------------------------------------------------------------------- #
print("[D] UI")


def new_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()


def texts(elements) -> str:
    return "\n".join(str(getattr(e, "value", "")) for e in elements)


def tables(at) -> str:
    chunks = []
    for frame in at.get("dataframe"):
        value = frame.value
        try:
            chunks.append(value.to_csv(index=False))
        except Exception:  # noqa: BLE001
            chunks.append(str(value))
    return "\n".join(chunks)


at = new_app()
check("首屏 0 异常", len(at.exception) == 0, "; ".join(e.message[:120] for e in at.exception))
check("存在上传控件", len(at.get("file_uploader")) >= 1, str(len(at.get("file_uploader"))))
check("存在双入口标签页", len(at.get("tabs")) >= 1 or len(at.get("tab")) >= 1)
check("存在参考方向多选", any("参考方向" in m.label for m in at.multiselect), str([m.label for m in at.multiselect]))
check("多选含预设方向", "研究方法与模型" in list(getattr(at.multiselect[0], "options", []) or []))
check("存在补充方向输入", any("补充方向" in t.label for t in at.text_input))

# D1. 扫描版拦截（注入解析结果，不触发 LLM）
at = new_app()
at.session_state["parsed"] = ParsedDocument(filename="scan.pdf", kind="pdf", is_scanned=True, has_text_layer=False, page_count=2)
at.text_area(key="req_in").set_value("随便找个方向")
at.run()
at.button(key="btn_plan").click().run()
check("扫描版拦截 0 异常", len(at.exception) == 0, "; ".join(e.message[:150] for e in at.exception))
check("扫描版被阻止", "扫描版" in texts(at.error), texts(at.error)[:100])
check("未进入 Step 2", at.session_state["stage"] == 1)

# D2. Step 2：保留轴 / 剥离轴 / 锚点可编辑
at = new_app()
at.session_state["stage"] = 2
at.session_state["plan"] = SearchPlan(
    query="transferable tabular pipeline",
    extraction_columns=["研究方法"],
    reference_directions=DIRS,
    anchor_focus="gradient boosting + self-supervised pretraining pipeline",
    ignore_context="clinical ICU vital-sign monitoring",
    hyde_anchor_text="We present a transferable tabular modeling pipeline ...",
)
at.session_state["cols_area"] = "研究方法"
at.session_state["submitted_req"] = "x"
at.run()
check("Step2 0 异常", len(at.exception) == 0, "; ".join(e.message[:150] for e in at.exception))
check("保留轴回显", at.text_area(key="plan_anchor").value == "gradient boosting + self-supervised pretraining pipeline")
check("剥离轴回显", at.text_area(key="plan_ignore").value == "clinical ICU vital-sign monitoring")
check("锚点回显", at.text_area(key="plan_hyde").value.startswith("We present a transferable"))
check("方向列提示出现", DIRECTION_COLUMN in texts(at.caption), texts(at.caption)[:120])
at.text_area(key="plan_hyde").set_value("edited anchor text")
at.run()
check("锚点可编辑", at.text_area(key="plan_hyde").value == "edited anchor text")
check("编辑后仍 0 异常", len(at.exception) == 0)

# D3. Step 3：方向对标点列渲染
row = ResultRow(
    internal_id="C0001",
    title="Transferable Tabular Modeling",
    year=2021,
    journal="J",
    authors=["A"],
    source="openalex",
    doi="10.1000/x",
    landing_url="https://doi.org/10.1000/x",
    relevance_score=8.0,
    relevance_reason="same pipeline",
    extracted={"研究方法": "gradient boosting", DIRECTION_COLUMN: "与样本同为集成树 + 自监督预训练，差异在数据模态。"},
)
one_bundle = SimpleNamespace(
    candidates=[
        PaperCandidate(
            internal_id="C0001",
            title="Transferable Tabular Modeling",
            abstract="a",
            source="openalex",
            landing_url="https://doi.org/10.1000/x",
        )
    ],
    raw_counts={"OpenAlex 关键词": 1},
    diagnostics=[],
    funnel=[],
    notes=[],
)
at = new_app()
at.session_state["stage"] = 3
at.session_state["plan"] = SearchPlan(query="q", extraction_columns=["研究方法"], reference_directions=DIRS)
at.session_state["bundle"] = one_bundle
at.session_state["ranking"] = SimpleNamespace()
at.session_state["rows"] = [row]
at.session_state["eval_columns"] = ["研究方法", DIRECTION_COLUMN]
at.session_state["last_counts"] = {"OpenAlex 关键词": 1}
at.session_state["cols_area"] = "研究方法"
at.session_state["submitted_req"] = "x"
at.run()
frames = tables(at)
check("Step3 0 异常", len(at.exception) == 0, "; ".join(e.message[:150] for e in at.exception))
check("结果表渲染方向对标点列", DIRECTION_COLUMN in frames)
check("方向对标点内容可见", "自监督预训练" in frames)
check("定向提示可见", "已启用定向对齐" in texts(at.caption), texts(at.caption)[:120])
check("导出按钮仍在", len(at.get("download_button")) == 2, str(len(at.get("download_button"))))

# --------------------------------------------------------------------------- #
# E. 本轮修复回归：P0 会话兼容 / P2 PubMed 短词 / P4 work_type 清理 / P5 池规模提示
# --------------------------------------------------------------------------- #
print("[E] P0/P2/P4/P5 修复回归")

# E1 —— PubMed 检索式压缩
term = rv.build_pubmed_term(
    ["deep learning", "protein structure prediction", "AlphaFold", "training dataset"]
)
check("PubMed 检索式压缩为短词组合", term.count('"') >= 4 and len(term) < 160, term)
check(
    "PubMed 不再整句透传",
    term != "deep learning protein structure prediction AlphaFold training dataset",
    term,
)
check(
    "中文关键词构不出检索式时返回空串（由调用方跳过）",
    rv.build_pubmed_term(["深度学习"], "用深度学习做预测") == "",
    repr(rv.build_pubmed_term(["深度学习"], "用深度学习做预测")),
)
check(
    "无关键词时退化为前 4 个英文词 AND",
    rv.build_pubmed_term([], "deep learning protein structure prediction model architecture")
    == '"deep" AND "learning" AND "protein" AND "structure"',
    rv.build_pubmed_term([], "deep learning protein structure prediction model architecture"),
)

_e1_count = -1
try:
    import httpx

    _resp = httpx.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={"db": "pubmed", "term": term, "retmode": "json", "retmax": 5},
        timeout=25,
    )
    _e1_count = int((_resp.json().get("esearchresult") or {}).get("count") or 0)
except Exception as exc:  # noqa: BLE001
    check("PubMed 短词查询真实命中 > 0", False, f"{type(exc).__name__}: {exc}")
else:
    check("PubMed 短词查询真实命中 > 0", _e1_count > 0, f"count={_e1_count}")

# E2 —— work_type 清理
_plan_wt = SearchPlan(query="q", hard_filters={"work_type": "article", "year_min": 2018})
check("work_type 已从 hard_filters 清除", "work_type" not in _plan_wt.hard_filters, str(_plan_wt.hard_filters))
check("清洁 work_type 时未误删 year_min", _plan_wt.hard_filters.get("year_min") == 2018, str(_plan_wt.hard_filters))

# E3 —— 旧版 SearchPlan（缺 4 个新字段）不得把页面打红
old_plan = SimpleNamespace(
    perspective="general",
    seed_doi=None,
    seed_title="",
    query="old query",
    keywords=["k1", "k2"],
    hard_filters={"year_min": 2018, "language": "en"},
    extraction_columns=["研究方法"],
    rationale="",
    boolean_queries=["a AND b"],
)
at_old = new_app()
at_old.session_state["plan"] = old_plan
at_old.session_state["stage"] = 2
at_old.session_state["submitted_req"] = "x"
at_old.run()
check(
    "旧版 SearchPlan 进入 Step2 不红屏",
    len(at_old.exception) == 0,
    "; ".join(e.message[:150] for e in at_old.exception),
)
check("旧版 plan 的保留轴空值回显不崩溃", at_old.text_area(key="plan_anchor").value == "", repr(at_old.text_area(key="plan_anchor").value))
check("LLM 建议的年份/语言默认不生效", "未生效" in texts(at_old.caption), texts(at_old.caption)[:110])

# E4 —— APP_STATE_VERSION 触发自动清理
at_ver = new_app()
at_ver.session_state["state_ver"] = "ancient-version"
at_ver.session_state["plan"] = old_plan
at_ver.session_state["stage"] = 2
at_ver.run()
check(
    "版本戳不一致时自动清理会话",
    len(at_ver.exception) == 0 and int(at_ver.session_state["stage"]) == 1,
    f"stage={at_ver.session_state['stage']}, exc={len(at_ver.exception)}",
)
check("清理后 plan 已置空", at_ver.session_state["plan"] is None, str(at_ver.session_state["plan"]))

# E5 —— 候选池 > 已精排时给出规模提示
pool_bundle = SimpleNamespace(
    candidates=[
        PaperCandidate(internal_id=f"C{i:04d}", title=f"Paper {i}", abstract="a", source="openalex")
        for i in range(1, 4)
    ],
    raw_counts={"OpenAlex 关键词": 3},
    diagnostics=[],
    funnel=[],
    notes=[],
)
at_pool = new_app()
at_pool.session_state["stage"] = 3
at_pool.session_state["plan"] = SearchPlan(query="q", extraction_columns=["研究方法"])
at_pool.session_state["bundle"] = pool_bundle
at_pool.session_state["ranking"] = SimpleNamespace()
at_pool.session_state["rows"] = [row]
at_pool.session_state["eval_columns"] = ["研究方法"]
at_pool.session_state["last_counts"] = {"OpenAlex 关键词": 3}
at_pool.session_state["cols_area"] = "研究方法"
at_pool.session_state["submitted_req"] = "x"
at_pool.run()
check("候选池/已精排篇数提示可见", "其余 2 篇" in texts(at_pool.caption), texts(at_pool.caption)[:140])

# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
failed = [name for ok, name, _ in RESULTS if not ok]
print("\n" + "=" * 60)
print(f"共 {len(RESULTS)} 项，通过 {len(RESULTS) - len(failed)} 项，失败 {len(failed)} 项")
if failed:
    for name in failed:
        print("  FAILED:", name)
print("=" * 60)
raise SystemExit(1 if failed else 0)
