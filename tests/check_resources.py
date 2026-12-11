"""增量功能验证：选中文献跨篇总结 + 原文/关联数据直链。

覆盖：
A. 确定性提取：仓库 URL 正则（含末尾标点清洗）+ 登录号拼接官方链接 + 去重。
B. 报告兜底：无公开直链时的提示文案、缺 PDF 时的机构权限文案、.md 拼装含真实链接。
C. 白名单核验：总结入参 0 URL 泄露（摘要/抽取字段里的网址也被替换）。
D. 离线兜底总结：四个小节 + Markdown 表格。
E. UI：Step 3 勾选 2 篇 → 点击总结 → 渲染报告 + 下载清单 + .md 导出按钮，0 异常。

用法：cd <仓库根目录> && ./.venv/Scripts/python.exe tests/check_resources.py
（提取/兜底/白名单为纯离线；UI 段用桩替换抓取与总结，不请求外部接口）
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

from core import ranker as rk
from core import retrievers as rv
from core.report import NO_LINK_TIP, build_report_markdown, count_links, resource_lines
from core.schemas import DIRECTION_COLUMN, PaperCandidate, ResultRow, SearchPlan

RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


def texts(elements) -> str:
    return "\n".join(str(getattr(e, "value", "")) for e in elements)


def new_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()


# --------------------------------------------------------------------------- #
# A. 确定性提取
# --------------------------------------------------------------------------- #
print("[A] URL / 登录号提取")

sample = (
    "Code available at https://github.com/DeepFold/protein-net. "
    "Data: https://zenodo.org/records/7654321), "
    "and mirror (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE123456). "
    "See also https://figshare.com/articles/dataset/x/999.,"
)
links = rv.extract_repo_links(sample)
urls = [link["url"] for link in links]
check("GitHub 直链被提取", any("github.com/DeepFold/protein-net" in u for u in urls), str(urls)[:120])
check("Zenodo 直链被提取", any("zenodo.org/records/7654321" in u for u in urls), str(urls)[:120])
check("Figshare 直链被提取", any(u.startswith("https://figshare.com") for u in urls), str(urls)[:120])
check("末尾括号/标点已清洗", not any(u.endswith((")", ".", ",")) for u in urls), str(urls)[:120])
check("非仓库域名不收录", rv.extract_repo_links("https://example.com/paper") == [], str(links)[:80])
check(
    "同一 URL 只保留一次",
    len(urls) == len(set(u.lower() for u in urls)),
    str(len(urls)),
)

acc = rv.extract_accession_links(
    "BioProject PRJNA123456; ENA PRJEB9999; GEO GSE123456; trial NCT01234567; "
    "dataset DOI 10.5281/zenodo.7654321"
)
acc_map = {link["label"].split("（")[0]: link["url"] for link in acc}
check(
    "PRJNA → NCBI BioProject",
    acc_map.get("PRJNA123456") == "https://www.ncbi.nlm.nih.gov/bioproject/PRJNA123456",
    str(acc_map),
)
check(
    "PRJEB → ENA",
    acc_map.get("PRJEB9999") == "https://www.ebi.ac.uk/ena/browser/view/PRJEB9999",
    str(acc_map),
)
check(
    "GSE → NCBI GEO",
    acc_map.get("GSE123456") == "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE123456",
    str(acc_map),
)
check(
    "NCT → ClinicalTrials.gov",
    acc_map.get("NCT01234567") == "https://clinicaltrials.gov/study/NCT01234567",
    str(acc_map),
)
check(
    "Zenodo DOI → doi.org 直达",
    acc_map.get("10.5281/zenodo.7654321") == "https://doi.org/10.5281/zenodo.7654321",
    str(acc_map),
)
check("无登录号时返回空列表", rv.extract_accession_links("nothing here") == [])

mixed = rv.extract_data_links("GSE123456 and https://github.com/a/b.")
check("混合提取仓库+登录号", len(mixed) == 2, str([m["url"] for m in mixed]))
check("Data Availability 片段可切出", "GSE99999" in rv.extract_data_availability(
    "<sec><title>Data Availability</title><p>Data at GSE99999.</p></sec>"
))
check("无该章节返回空串", rv.extract_data_availability("<p>hello</p>") == "")

# --------------------------------------------------------------------------- #
# A2. 抓取编排（桩替换网络函数，验证合并/去重/降级）
# --------------------------------------------------------------------------- #
print("[A2] 抓取编排")


class _Resp:
    def __init__(self, payload=None, text="", status=200):
        self._payload = payload or {}
        self.text = text
        self.status_code = status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _StubClient:
    def __init__(self):
        self.calls = []

    async def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        if "search" in url:
            return _Resp({
                "resultList": {"result": [{
                    "pmcid": "PMC123",
                    "fullTextUrlList": {"fullTextUrl": [
                        {"url": "https://europepmc.org/articles/PMC123", "documentStyle": "html"},
                        {"url": "https://europepmc.org/articles/PMC123?pdf=render", "documentStyle": "pdf"},
                    ]},
                }]}
            })
        return _Resp(text=(
            "<sec><title>Data Availability</title><p>Code https://github.com/x/y), "
            "data GSE12345 and https://github.com/x/y again.</p></sec>"
        ))


async def _run_epmc():
    diag = rv.Diagnostics()
    return await rv._europepmc_data(_StubClient(), "10.1000/abc", diag, 5.0)


_da_text, _official = asyncio.run(_run_epmc())
check("Europe PMC 官方全文地址被收录", len(_official) == 2, str([o["url"] for o in _official]))
check("Europe PMC PDF 样式被识别", any("pdf" in o["label"].lower() for o in _official), str([o["label"] for o in _official]))
check("Data Availability 文本被切出", "GSE12345" in _da_text, _da_text[:100])


async def _stub_unpaywall(client, doi, email, diag, timeout):
    return "https://repo.example/oa.pdf" if doi else ""


async def _stub_epmc(client, doi, diag, timeout):
    return "Code https://github.com/x/y and GSE12345.", [
        {"label": "Europe PMC 全文（html）", "url": "https://europepmc.org/articles/PMC1", "source": "europepmc"}
    ]


async def _run_fetch():
    diag = rv.Diagnostics()
    return await rv.fetch_paper_resources(
        [
            PaperCandidate(internal_id="C1", title="with doi", doi="10.1000/abc", source="openalex"),
            PaperCandidate(internal_id="C2", title="no doi", doi=None, source="openalex"),
        ],
        email="t@example.com",
        diag=diag,
    )


_orig_u, _orig_e = rv._unpaywall_pdf, rv._europepmc_data
rv._unpaywall_pdf, rv._europepmc_data = _stub_unpaywall, _stub_epmc
try:
    _resources = asyncio.run(_run_fetch())
finally:
    rv._unpaywall_pdf, rv._europepmc_data = _orig_u, _orig_e

_urls_c1 = [link["url"] for link in _resources["C1"]["data_links"]]
check("Unpaywall 结果写入 pdf_url", _resources["C1"]["pdf_url"] == "https://repo.example/oa.pdf", _resources["C1"]["pdf_url"])
check("官方全文 + 正则直链合并", "https://europepmc.org/articles/PMC1" in _urls_c1 and "https://github.com/x/y" in _urls_c1, str(_urls_c1))
check("登录号链接被拼接进结果", any("GSE12345" in u for u in _urls_c1), str(_urls_c1))
check("重复 URL 只保留一条", len(_urls_c1) == len(set(u.lower() for u in _urls_c1)), str(len(_urls_c1)))
check("无 DOI 篇记录降级备注", any("无 DOI" in n for n in _resources["C2"]["notes"]), str(_resources["C2"]["notes"]))
check("无链接时记录兜底备注", any("未检测到公开数据/代码直链" in n for n in _resources["C2"]["notes"]), str(_resources["C2"]["notes"]))
check("landing_url 由代码按 DOI 回填", _resources["C1"]["landing_url"] == "https://doi.org/10.1000/abc", _resources["C1"]["landing_url"])


# --------------------------------------------------------------------------- #
# B. 报告与兜底文案
# --------------------------------------------------------------------------- #
print("[B] 报告拼装与兜底")

row_with = ResultRow(
    internal_id="C0001",
    title="Protein folding with deep nets",
    year=2021,
    landing_url="https://doi.org/10.1000/abc",
    oa_pdf_url="https://example.org/paper.pdf",
    extracted={"数据来源": "GEO GSE123456"},
)
res_with = {
    "C0001": {
        "pdf_url": "https://example.org/paper.pdf",
        "landing_url": "https://doi.org/10.1000/abc",
        "data_links": [{"label": "GitHub（代码仓库）", "url": "https://github.com/a/b", "source": "regex:github.com"}],
        "notes": [],
    }
}
lines_with = "\n".join(resource_lines(row_with, res_with["C0001"]))
check("有 PDF 时输出原文链接", "原文 PDF：https://example.org/paper.pdf" in lines_with, lines_with[:120])
check("关联直链被渲染", "https://github.com/a/b" in lines_with, lines_with[:160])

row_without = ResultRow(
    internal_id="C0002",
    title="No data paper",
    year=2019,
    doi="10.1000/xyz",
    landing_url="https://doi.org/10.1000/xyz",
    extracted={"数据来源": "内部队列 120 例"},
)
lines_without = "\n".join(resource_lines(row_without, {"C0002": {"pdf_url": "", "landing_url": "https://doi.org/10.1000/xyz", "data_links": [], "notes": []}}))
check("无公开直链时给兜底文案", NO_LINK_TIP in lines_without, lines_without[:160])
check("兜底时回显已抽取的数据来源", "内部队列 120 例" in lines_without, lines_without[:200])
check("无 PDF 时提示机构权限 + DOI 跳转", "需机构权限" in lines_without and "https://doi.org/10.1000/xyz" in lines_without)

md = build_report_markdown(
    "## 一、综合结论与共性脉络\n- 测试总结",
    [row_with, row_without],
    {"C0001": res_with["C0001"], "C0002": {"pdf_url": "", "landing_url": "https://doi.org/10.1000/xyz", "data_links": [], "notes": []}},
    user_need="蛋白质折叠",
)
check("报告含总结正文", "测试总结" in md)
check("报告含真实直链", "https://github.com/a/b" in md)
check("报告含兜底文案", NO_LINK_TIP in md)
check("报告头含需求与篇数", "蛋白质折叠" in md and "文献篇数：2" in md)
check("count_links 统计正确", count_links({"C0001": res_with["C0001"]}) == {"pdf": 1, "links": 1}, str(count_links({"C0001": res_with["C0001"]})))

# --------------------------------------------------------------------------- #
# C. 总结入参白名单（0 URL 泄露）
# --------------------------------------------------------------------------- #
print("[C] 总结入参白名单")

papers = [
    rk.SummaryPaper(
        internal_id="C0001",
        title="Paper https://evil.example/title",
        year=2021,
        journal="Nature",
        abstract="Full text at https://evil.example/abs and code at https://github.com/x/y.",
        extracted={
            "研究方法": "transformer",
            "数据来源": "see https://evil.example/data",
            DIRECTION_COLUMN: "与样本同为序列建模",
        },
    ),
    rk.SummaryPaper(internal_id="C0002", title="Second", year=2018, abstract="plain", extracted={}),
]
plan = SearchPlan(
    query="q",
    extraction_columns=["研究方法", "数据来源"],
    reference_directions=["研究方法与模型"],
    anchor_focus="序列建模",
)
payload = rk._summary_payload(papers, "需求 http://evil.example/need", plan)
blob = json.dumps(payload, ensure_ascii=False)
check("payload 不含 http", "http" not in blob.lower(), blob[:160])
check("payload 不含 doi 字段", '"doi"' not in blob)
check("payload 不含落地页字段", "landing_url" not in blob and "oa_pdf_url" not in blob)
check("每篇只保留白名单键", all(set(p) == {"id", "internal_id", "title", "year", "journal", "abstract", "extracted", "direction_note"} for p in payload["papers"]), str(list(payload["papers"][0])))
check("方向对标点被单列携带", payload["papers"][0]["direction_note"] == "与样本同为序列建模", payload["papers"][0]["direction_note"])

# --------------------------------------------------------------------------- #
# D. 离线兜底总结
# --------------------------------------------------------------------------- #
print("[D] 离线兜底总结")

offline = asyncio.run(rk.summarize_selected(papers, "蛋白质折叠", plan, llm=None))
check("离线总结含四节", all(h in offline for h in ("## 一、", "## 二、", "## 三、", "## 四、")), offline[:80])
check("离线总结含对比表格", offline.count("|") >= 8, str(offline.count("|")))
check("离线总结无 URL", "http" not in offline.lower(), "")
check("空选中返回空串", asyncio.run(rk.summarize_selected([], "x", plan, llm=None)) == "")

# --------------------------------------------------------------------------- #
# E. UI 全流程（桩替换外部调用）
# --------------------------------------------------------------------------- #
print("[E] UI 全流程")

rows = [
    ResultRow(
        internal_id="C0001",
        title="Deep learning for protein structure",
        year=2021,
        journal="Nature",
        doi="10.1000/abc",
        landing_url="https://doi.org/10.1000/abc",
        relevance_score=9.0,
        extracted={"研究方法": "transformer", "数据来源": "GEO GSE123456"},
    ),
    ResultRow(
        internal_id="C0002",
        title="Classical folding baseline",
        year=2017,
        journal="Bioinformatics",
        doi="10.1000/def",
        landing_url="https://doi.org/10.1000/def",
        relevance_score=7.5,
        extracted={"研究方法": "Rosetta", "数据来源": "摘要未提及"},
    ),
]
bundle = SimpleNamespace(
    candidates=[
        PaperCandidate(internal_id="C0001", title=rows[0].title, abstract="abs1", doi="10.1000/abc"),
        PaperCandidate(internal_id="C0002", title=rows[1].title, abstract="abs2", doi="10.1000/def"),
    ],
    raw_counts={"OpenAlex 关键词": 2},
    diagnostics=[],
    funnel=[],
    notes=[],
)


async def fake_fetch(candidates, **kwargs):
    return {
        "C0001": {
            "pdf_url": "https://example.org/c1.pdf",
            "landing_url": "https://doi.org/10.1000/abc",
            "data_links": [{"label": "GitHub（代码仓库）", "url": "https://github.com/deep/protein", "source": "regex:github.com"}],
            "notes": [],
            "doi": "10.1000/abc",
        },
        "C0002": {
            "pdf_url": "",
            "landing_url": "https://doi.org/10.1000/def",
            "data_links": [],
            "notes": ["未检测到公开数据/代码直链"],
            "doi": "10.1000/def",
        },
    }


async def fake_summary(papers, user_need, plan_obj=None, llm=None):
    return "## 一、综合结论与共性脉络\n两篇均为结构预测工作。\n\n## 二、方法与数据横向对比\n\n| 编号 | 文献 |\n| --- | --- |\n| P1 | x |"


_orig_fetch, _orig_sum = rv.fetch_paper_resources, rk.summarize_selected
rv.fetch_paper_resources, rk.summarize_selected = fake_fetch, fake_summary
try:
    at = new_app()
    at.session_state["stage"] = 3
    at.session_state["plan"] = SearchPlan(query="q", extraction_columns=["研究方法", "数据来源"])
    at.session_state["bundle"] = bundle
    at.session_state["ranking"] = SimpleNamespace()
    at.session_state["rows"] = rows
    at.session_state["eval_columns"] = ["研究方法", "数据来源"]
    at.session_state["last_counts"] = {"OpenAlex 关键词": 2}
    at.session_state["cols_area"] = "研究方法\n数据来源"
    at.session_state["submitted_req"] = "蛋白质折叠"
    at.run()
    check("Step3 0 异常", len(at.exception) == 0, "; ".join(e.message[:150] for e in at.exception))
    check("总结按钮存在", at.button(key="btn_summary") is not None, str(len(at.get("button"))))

    at.button(key="btn_summary").click().run()
    page = texts(at.markdown) + texts(at.caption) + texts(at.subheader)
    check("点击后 0 异常", len(at.exception) == 0, "; ".join(e.message[:150] for e in at.exception))
    check("报告区域标题出现", "选中文献综合报告" in page, page[:120])
    check("Part1 总结渲染", "两篇均为结构预测工作" in page, "")
    check("原文 PDF 链接渲染", "https://example.org/c1.pdf" in page, "")
    check("关联数据直链渲染", "github.com/deep/protein" in page, "")
    check("无直链篇给出兜底文案", NO_LINK_TIP in page, "")
    check("需机构权限提示出现", "需机构权限" in page, "")
    dls = at.get("download_button")
    check("导出按钮 3 个（CSV/BibTeX/.md）", len(dls) == 3, str(len(dls)))
    check("报告 Markdown 已缓存", bool(at.session_state["summary_report"].get("summary")), "")
finally:
    rv.fetch_paper_resources, rk.summarize_selected = _orig_fetch, _orig_sum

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
