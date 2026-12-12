"""v1.2 增量验收：主题/大纲驱动配文献 + 标准引文。

覆盖：
A. Schema 校验（空值兜底、编号、分节/不分节）
B. 分区召回参数（lit_preference → sort / 时间窗）与全局补漏
C. 分区精排、跨节去重、全局连续编号、URL 泄露 0、45 篇上限
D. GB/T 7714 与 APA 格式（含缺年份 / 多作者 / 无作者边界）
E. 大纲 Markdown 与对齐 .bib
F. AppTest：第三个 Tab 完整三步流转 + 导出渲染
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
import sys
from datetime import date
from types import SimpleNamespace
from typing import Any, Dict, List

from streamlit.testing.v1 import AppTest

from core import exporters as ex
from core import ranker as rk
from core import retrievers as rv
from core.schemas import (
    OutlineSection,
    PaperCandidate,
    SectionEvalBatch,
    SectionPaperEval,
    SectionPaperRow,
    TopicOutlinePlan,
)

RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


def texts(elements) -> str:
    return "\n".join(str(getattr(e, "value", "")) for e in elements)


def new_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()


def cand(i: str, title: str, year: int = 2021, **extra: Any) -> PaperCandidate:
    base = dict(
        internal_id=i,
        title=title,
        abstract="fluorescent nanodiamond temperature measurement in living cells",
        year=year,
        authors=["John R. Smith", "Kai Lee"],
        journal="Nature Nanotechnology",
        cited_by_count=120,
        doi=f"10.1038/test.{i}",
        landing_url=f"https://doi.org/10.1038/test.{i}",
        oa_pdf_url=f"https://example.org/{i}.pdf",
        source="openalex",
    )
    base.update(extra)
    return PaperCandidate(**base)


# --------------------------------------------------------------------------- #
# A. Schema
# --------------------------------------------------------------------------- #
print("[A] Schema 校验")

s = OutlineSection(
    section_id=None,
    title=None,
    writing_points=None,
    lit_preference="nonsense",
    keywords=["deep learning", None, "deep learning", "x"],
    hyde_anchor_text=None,
    target_count=99,
)
check("section_id 空值兜底为空串", s.section_id == "", repr(s.section_id))
check("title 空值兜底为空串", s.title == "", repr(s.title))
check("非法 lit_preference 归一为 balanced", s.lit_preference == "balanced", s.lit_preference)
check("大小写/下划线写法归一", OutlineSection(title="x", lit_preference="Classic_Review").lit_preference == "classic_review", "")
check("keywords 去空去重", s.keywords == ["deep learning", "x"], str(s.keywords))
check("target_count 上界夹到 15", s.target_count == 15, str(s.target_count))

s2 = OutlineSection(title="方法", target_count="abc")
check("target_count 非法值回落 5", s2.target_count == 5, str(s2.target_count))

plan = TopicOutlinePlan(
    topic="纳米金刚石测温",
    sections=[{"title": "背景"}, {"title": "方法"}, {"title": "数据"}, {"title": "结论"}],
)
check("分节模式保留 4 节", len(plan.sections) == 4, str(len(plan.sections)))
check("section_id 自动编号 S1~S4", [x.section_id for x in plan.sections] == ["S1", "S2", "S3", "S4"],
      str([x.section_id for x in plan.sections]))

flat = TopicOutlinePlan(topic="t", split_by_outline=False, sections=[{"title": "A"}, {"title": "B"}])
check("不分节模式只留 1 节", len(flat.sections) == 1, str(len(flat.sections)))
check("不分节模式编号为 S1", flat.sections[0].section_id == "S1", flat.sections[0].section_id)

ev = SectionPaperEval(internal_id=None, section_id=None, relevance_score="12.5", citation_role="最近综述", citation_usage=None)
check("评分上界夹到 10", ev.relevance_score == 10.0, str(ev.relevance_score))
check("角色别名归一为权威综述", ev.citation_role == "权威综述", ev.citation_role)
check("citation_usage 空值兜底", ev.citation_usage == "", repr(ev.citation_usage))

ev2 = SectionPaperEval(internal_id="x", relevance_score=None, citation_role="无法判断的类别")
check("评分空值回落 0", ev2.relevance_score == 0.0, str(ev2.relevance_score))
check("未知角色回落默认枚举", ev2.citation_role == "方法/数据支撑", ev2.citation_role)

# --------------------------------------------------------------------------- #
# B. 分区召回参数
# --------------------------------------------------------------------------- #
print("[B] 分区召回参数与全局补漏")

classic = OutlineSection(title="背景", lit_preference="classic_review", keywords=["seminal review", "theory"])
recent = OutlineSection(title="最新", lit_preference="recent_empirical", keywords=["recent study"])
balanced = OutlineSection(title="均衡", lit_preference="balanced", keywords=["k1", "k2"])
method = OutlineSection(title="方法", lit_preference="method_data", keywords=["k1", "k2"])

p_classic = rv._outline_oa_params(classic, "q", {"year_min": 2010}, 30, today=date(2026, 12, 11))
check("classic_review 按被引降序", p_classic.get("sort") == "cited_by_count:desc", str(p_classic.get("sort")))
check("classic_review 不加时间窗", "from_publication_date" not in str(p_classic.get("filter", "")), str(p_classic.get("filter")))
check("classic_review 仍保留年份下限", "publication_year:>2009" in str(p_classic.get("filter", "")), str(p_classic.get("filter")))

p_recent = rv._outline_oa_params(recent, "q", {"year_min": 2010}, 30, today=date(2026, 12, 11))
check("recent_empirical 按相关度", p_recent.get("sort") == "relevance_score:desc", str(p_recent.get("sort")))
check("recent_empirical 加近 3 年窗口", "from_publication_date:2023-01-01" in str(p_recent.get("filter", "")), str(p_recent.get("filter")))

p_recent2 = rv._outline_oa_params(recent, "q", {"year_min": 2024}, 30, today=date(2026, 12, 11))
check("时间窗取 year_min 与 3 年窗口的较大者", "from_publication_date:2024-01-01" in str(p_recent2.get("filter", "")), str(p_recent2.get("filter")))

check("balanced 按相关度", rv._outline_oa_params(balanced, "q")["sort"] == "relevance_score:desc")
check("method_data 按相关度", rv._outline_oa_params(method, "q")["sort"] == "relevance_score:desc")
check("per-page 不超过 200", rv._outline_oa_params(balanced, "q", per_page=500)["per-page"] == 200,
      str(rv._outline_oa_params(balanced, "q", per_page=500)["per-page"]))

check("≤3 个短词只发 1 次查询", len(rv._section_queries(classic)) == 1, str(rv._section_queries(classic)))
four = OutlineSection(title="多词", keywords=["a", "b", "c", "d"])
check("≥4 个短词补发第 2 次查询", len(rv._section_queries(four)) == 2, str(rv._section_queries(four)))
check("无关键词时回落章节标题", rv._section_queries(OutlineSection(title="只有标题")) == ["只有标题"])

# 桩掉网络，验证 retrieve_by_outline 的请求次数与参数
CAPTURED: List[Dict[str, Any]] = []


def _work(i: int, doi: str) -> Dict[str, Any]:
    return {
        "id": f"https://openalex.org/W{i}",
        "doi": doi,
        "title": f"Section paper {doi}",
        "publication_year": 2022,
        "cited_by_count": i,
        "language": "en",
        "type": "article",
        "authorships": [{"author": {"display_name": "A B"}}],
        "primary_location": {"source": {"display_name": "J"}},
        "open_access": {"is_oa": False},
        "best_oa_location": None,
        "abstract_inverted_index": {"temperature": [0], "cell": [1]},
    }


async def fake_get(self, client, path, params, **kwargs):
    CAPTURED.append(dict(params))
    diag = kwargs.get("diag")
    rec = rv.RouteRecord(route=kwargs.get("route", "x"), label=kwargs.get("label", "x"))
    if diag is not None:
        with diag.track(kwargs.get("route", "x"), kwargs.get("label", "x"), params) as tracked:
            tracked.status = 200
            tracked.returned = 2
    return {"results": [_work(1, "10.1/a"), _work(2, "10.1/b")]}, rec


async def fake_s2_search(self, client, query, limit, diag=None):
    return [cand("S2-1", "s2 paper", doi="10.1/s2", landing_url="https://doi.org/10.1/s2")]


async def fake_pubmed_search(self, client, term, diag=None):
    return [cand("PM-1", "pubmed paper", doi="10.1/pm", landing_url="https://doi.org/10.1/pm")]


_orig_get = rv.OpenAlexRetriever._get
_orig_s2 = rv.S2Retriever.search
_orig_pm = rv.PubMedRetriever.search
rv.OpenAlexRetriever._get = fake_get
rv.S2Retriever.search = fake_s2_search
rv.PubMedRetriever.search = fake_pubmed_search
try:
    outline_plan = TopicOutlinePlan(
        topic="nanodiamond thermometry",
        sections=[
            OutlineSection(section_id="S1", title="背景", lit_preference="classic_review",
                           keywords=["seminal review", "nanodiamond"], target_count=2),
            OutlineSection(section_id="S2", title="最新", lit_preference="recent_empirical",
                           keywords=["a1", "a2", "a3", "a4"], target_count=2),
            OutlineSection(section_id="S3", title="方法", lit_preference="method_data",
                           keywords=["method", "benchmark"], target_count=2),
        ],
        global_pubmed_keywords=["nanodiamond", "thermometry"],
    )
    bundle = asyncio.run(
        rv.retrieve_by_outline(
            outline_plan, email="t@example.com", enable_s2=True, enable_pubmed=True,
            filters={"require_abstract": True}, per_section_page=30,
        )
    )
    check("分区召回 0 异常", bundle is not None and len(bundle.candidates) > 0, str(len(bundle.candidates)))
    # S1:1 次 + S2:2 次 + S3:1 次 = 4 次 OpenAlex
    check("OpenAlex 每节 1~2 次（合计 4 次）", len(CAPTURED) == 4, str(len(CAPTURED)))
    sorts = [p.get("sort") for p in CAPTURED]
    check("请求带上被引排序", "cited_by_count:desc" in sorts, str(sorts))
    check("请求带上相关度排序", "relevance_score:desc" in sorts, str(sorts))
    check("recent 节带上时间窗", any("from_publication_date" in str(p.get("filter", "")) for p in CAPTURED),
          str([p.get("filter") for p in CAPTURED])[:160])
    check("每节 per-page=30", all(p.get("per-page") == 30 for p in CAPTURED), str([p.get("per-page") for p in CAPTURED]))
    keys = " ".join(bundle.raw_counts.keys())
    check("诊断计数含分区标签", "OpenAlex 分区 S1" in keys and "OpenAlex 分区 S2" in keys, keys[:120])
    check("全局补漏计数存在", "PubMed 全局补漏" in bundle.raw_counts and "Semantic Scholar 全局补漏" in bundle.raw_counts,
          str(list(bundle.raw_counts)))
    check("S2 全局补漏并入候选池", any(c.doi == "10.1/s2" for c in bundle.candidates),
          str([c.doi for c in bundle.candidates]))
    check("PubMed 全局补漏并入候选池", any(c.doi == "10.1/pm" for c in bundle.candidates),
          str([c.doi for c in bundle.candidates]))
    dois = [c.doi for c in bundle.candidates]
    check("DOI 去重生效（10.1/a 只出现一次）", dois.count("10.1/a") <= 1, str(dois))
    check("路由状态写入诊断", len(bundle.diagnostics) >= 4, str(len(bundle.diagnostics)))
finally:
    rv.OpenAlexRetriever._get = _orig_get
    rv.S2Retriever.search = _orig_s2
    rv.PubMedRetriever.search = _orig_pm

# --------------------------------------------------------------------------- #
# C. 分区精排 / 跨节去重 / 全局编号 / URL 隔离
# --------------------------------------------------------------------------- #
print("[C] 分区精排与全局编号")


class FakeSectionLLM:
    """受控分区精排桩：按 (section, internal_id) 返回指定分数，并记录 payload 供泄露检查。"""

    mode = "llm"

    def __init__(self, scores: Dict[tuple, float]) -> None:
        self.scores = scores
        self.payloads: List[Dict[str, Any]] = []

    async def _structured(self, system, user, schema, max_retries: int = 3):
        payload = json.loads(user)
        self.payloads.append(payload)
        sid = payload["section"]["section_id"]
        evals = []
        for paper in payload["papers"]:
            iid = paper["internal_id"]
            evals.append(
                {
                    "internal_id": iid,
                    "section_id": sid,
                    "relevance_score": self.scores.get((sid, iid), 2.0),
                    "citation_role": "方法/数据支撑",
                    "citation_usage": f"{sid} 使用 {iid}",
                }
            )
        return SectionEvalBatch(evaluations=evals)


small_plan = TopicOutlinePlan(
    topic="nanodiamond",
    sections=[
        OutlineSection(section_id="S1", title="背景", keywords=["nanodiamond"], target_count=1),
        OutlineSection(section_id="S2", title="方法", keywords=["nanodiamond"], target_count=1),
    ],
)
small = [cand("C1", "alpha nanodiamond"), cand("C2", "beta nanodiamond"), cand("C3", "gamma nanodiamond")]
llm = FakeSectionLLM({("S1", "C1"): 3.0, ("S1", "C2"): 6.0, ("S2", "C1"): 9.0, ("S2", "C2"): 4.0, ("S3", "C3"): 1.0})
rows = asyncio.run(
    rk.rank_and_assign_sections(small_plan, small, embedder=rk.Embedder(force_local=True), llm=llm)
)
check("分区精排 0 异常", len(rows) >= 1, str(len(rows)))
ids = [r.internal_id for r in rows]
check("跨节去重：同一篇只出现一次", len(ids) == len(set(ids)), str(ids))
section_of = {r.internal_id: r.section_id for r in rows}
check("高分章节优先：C1 归 S2", section_of.get("C1") == "S2", str(section_of))
check("次高分章节得 C2：归 S1", section_of.get("C2") == "S1", str(section_of))
check("全局编号从 1 连续", [r.global_index for r in rows] == list(range(1, len(rows) + 1)),
      str([r.global_index for r in rows]))
check("链接按 internal_id 回填", all(r.landing_url.startswith("https://doi.org/") for r in rows),
      str([r.landing_url for r in rows])[:80])

# 摘要正文夹带网址 / 裸 DOI 时也必须被擦除
dirty = cand("D1", "dirty abstract paper",
             abstract="Data are at https://evil.example.org/x and doi 10.1038/xyz.123.")
clean_payload = rk._llm_paper(dirty)
check("摘要内网址被擦除", "http" not in clean_payload["abstract"] and "[链接已移除]" in clean_payload["abstract"],
      clean_payload["abstract"][:90])
check("摘要内裸 DOI 被擦除", "10.1038/xyz" not in clean_payload["abstract"], clean_payload["abstract"][:90])
check("擦除后仍保留白名单键", set(clean_payload) == {"internal_id", "title", "abstract", "year",
                                                     "journal", "authors", "cited_by_count"},
      str(sorted(clean_payload)))

payload_text = json.dumps(llm.payloads, ensure_ascii=False)
check("精排入参 0 URL 泄露", "http" not in payload_text, payload_text[:120])
check("精排入参不含 DOI", "10.1038/test" not in payload_text, payload_text[:120])
check("精排入参只含白名单字段",
      all(set(p) == {"internal_id", "title", "abstract", "year", "journal", "authors", "cited_by_count"}
          for payload in llm.payloads for p in payload["papers"]),
      str({k for payload in llm.payloads for p in payload["papers"] for k in p}))

# 总精排上限 45
big_plan = TopicOutlinePlan(
    topic="big",
    sections=[
        OutlineSection(section_id=f"S{i}", title=f"节{i}", keywords=["nanodiamond"], target_count=5)
        for i in range(1, 6)
    ],
)
big_pool = [cand(f"B{i}", f"paper {i} nanodiamond") for i in range(60)]
big_llm = FakeSectionLLM({})
big_rows = asyncio.run(
    rk.rank_and_assign_sections(big_plan, big_pool, embedder=rk.Embedder(force_local=True), llm=big_llm, total_limit=45)
)
evaluated = sum(len(p["papers"]) for p in big_llm.payloads)
check("总精排不超过 45 篇", evaluated <= 45, str(evaluated))
check("每节入选不超过目标数", len(big_rows) <= 25, str(len(big_rows)))
check("大会话编号仍连续", [r.global_index for r in big_rows] == list(range(1, len(big_rows) + 1)))

# 离线模式可复现
off1 = asyncio.run(rk.rank_and_assign_sections(small_plan, small, embedder=rk.Embedder(force_local=True), llm=None))
off2 = asyncio.run(rk.rank_and_assign_sections(small_plan, small, embedder=rk.Embedder(force_local=True), llm=None))
sig = lambda rs: [(r.internal_id, r.section_id, r.relevance_score) for r in rs]
check("离线模式结果可复现", sig(off1) == sig(off2), f"{sig(off1)} vs {sig(off2)}")

# --------------------------------------------------------------------------- #
# D. 引文格式
# --------------------------------------------------------------------------- #
print("[D] GB/T 7714 与 APA")

r1 = SectionPaperRow(
    internal_id="a", title="Nanodiamond thermometry in living cells", year=2020,
    journal="Nature Nanotechnology", authors=["John R. Smith", "Kai Lee", "Maria Garcia", "Wei Zhang"],
    doi="10.1038/s41565-020-1", landing_url="https://doi.org/10.1038/s41565-020-1", global_index=1,
    section_id="S1", citation_role="经典奠基", citation_usage="可作为背景段的核心证据。",
)
r2 = SectionPaperRow(internal_id="b", title="A review of quantum sensing", year=None, journal=None,
                     authors=["Anna Bell"], doi=None, landing_url="https://doi.org/10.1/b", global_index=2,
                     section_id="S2")
r3 = SectionPaperRow(internal_id="c", title="Method X", year=2019, journal="J Test", authors=[], global_index=3,
                     section_id="S2")

gbt = ex.gbt7714_entry(r1, 1)
check("GB/T 含文献类型标识 [J]", "[J]" in gbt, gbt[:80])
check("GB/T 含年份与刊名", "Nature Nanotechnology, 2020" in gbt, gbt[:120])
check("GB/T 含 DOI", "DOI: 10.1038/s41565-020-1" in gbt, gbt[:140])
check("GB/T 多作者取前 3 加等", "Maria Garcia, 等" in gbt and "Wei Zhang" not in gbt, gbt[:120])
check("GB/T 缺年份写出版年不详", "出版年不详" in ex.gbt7714_entry(r2, 2), ex.gbt7714_entry(r2, 2))
check("GB/T 无作者写佚名", ex.gbt7714_entry(r3, 3).startswith("[3] 佚名."), ex.gbt7714_entry(r3, 3)[:40])

apa = ex.apa_entry(r1, 1)
check("APA 含年份括号", "(2020)." in apa, apa[:80])
check("APA 姓名转 Last, I.", "Smith, J. R." in apa, apa[:100])
check("APA 多作者用 & 连接末位", "& Zhang, W." in apa, apa[:160])
check("APA 附 DOI 链接", "https://doi.org/10.1038/s41565-020-1" in apa, apa[-80:])
check("APA 缺年份写 n.d.", "(n.d.)" in ex.apa_entry(r2, 2), ex.apa_entry(r2, 2))
check("APA 无作者时题名顶位", ex.apa_entry(r3, 3).startswith("[3] Method X. (2019)."), ex.apa_entry(r3, 3)[:60])

rl = ex.reference_list([r1, r2, r3], "gbt7714")
check("引文表按序号排列", rl.splitlines()[0].startswith("[1]") and rl.splitlines()[2].startswith("[3]"), rl[:60])
check("引文表行数等于篇数", len(rl.splitlines()) == 3, str(len(rl.splitlines())))
check("未知样式回落 GB/T", ex.format_reference(r1, "unknown", 1) == gbt, "")

bib = ex.to_bibtex_aligned([r1, r2])
check("bib key 与序号对齐", bib.count("@article{Ref01") == 1 and bib.count("@article{Ref02") == 1, bib[:60])
check("bib 字段用逗号分隔", ",\n  title =" in bib, bib[:120])
check("bib 记录序号", "note = {[1]" in bib, "")

# --------------------------------------------------------------------------- #
# E. 大纲 Markdown
# --------------------------------------------------------------------------- #
print("[E] 带引文大纲")

md_plan = TopicOutlinePlan(
    topic="纳米金刚石测温",
    paper_type="学术综述",
    sections=[
        OutlineSection(section_id="S1", title="研究背景", writing_points="交代现状与缺口", target_count=1),
        OutlineSection(section_id="S2", title="关键方法", target_count=1),
    ],
)
md_rows = [r1, r2]
md = ex.build_outline_markdown(md_plan, md_rows)
check("大纲含主题标题", md.startswith("# 纳米金刚石测温"), md[:40])
check("大纲含章节标题", "## 1. 研究背景" in md, "")
check("大纲含写作要点", "**写作要点**：交代现状与缺口" in md, "")
check("大纲含内嵌序号标注", "**建议引用**：[1]" in md, "")
check("大纲含可用论据", "本节可用论据" in md, "")
check("大纲含 GB/T 与 APA 两套参考文献", "GB/T 7714" in md and "APA" in md, "")
check("大纲含真实链接", "https://doi.org/10.1038/s41565-020-1" in md, "")
empty_md = ex.build_outline_markdown(md_plan, [])
check("全部空节时给出提示", empty_md.count("本节暂未配到文献") == 2, str(empty_md.count("本节暂未配到文献")))

stats = ex.outline_stats(md_rows)
check("统计按节计数", stats["by_section"] == {"S1": 1, "S2": 1}, str(stats))

# --------------------------------------------------------------------------- #
# F. AppTest：第三个 Tab 三步流转
# --------------------------------------------------------------------------- #
print("[F] AppTest 主题模式")

_orig_outline = rk.generate_topic_outline
_orig_rank = rk.rank_and_assign_sections
_orig_retrieve_outline = rv.retrieve_by_outline


async def fake_outline(topic, paper_type="学术综述", split_by_outline=True, target_per_section=5, llm=None):
    return await _orig_outline(topic, paper_type, split_by_outline, target_per_section, llm=None)


async def fake_rank(plan, candidates, *, embedder, llm=None, **kwargs):
    return await _orig_rank(plan, candidates, embedder=embedder, llm=None, **kwargs)


async def fake_retrieve(plan, **kwargs):
    pool = [cand(f"F{i}", f"federal nanodiamond paper {i}", year=2018 + i) for i in range(10)]
    return SimpleNamespace(
        candidates=pool,
        raw_counts={"OpenAlex 分区 S1·研究背景": 10, "PubMed 全局补漏": 2},
        dedup_stats={"funnel": []},
        diagnostics=[],
        funnel=[],
        notes=["测试桩"],
    )


rk.generate_topic_outline = fake_outline
rk.rank_and_assign_sections = fake_rank
rv.retrieve_by_outline = fake_retrieve
try:
    at = new_app()
    check("Step1 标签页不少于 3 个（v1.6.1 起为 4 个）", len(at.tabs) >= 3, str(len(at.tabs)))

    at.text_input(key="topic_in").input("纳米金刚石活细胞温度测量综述")
    at.button(key="btn_outline_plan").click().run()
    check("生成大纲 0 异常", len(at.exception) == 0, "; ".join(e.message[:160] for e in at.exception))
    check("进入 Step2", at.session_state["stage"] == 2, str(at.session_state.get("stage")))
    check("大纲已缓存", at.session_state["outline_plan"] is not None, "")
    check("切到主题模式", at.session_state["mode"] == "outline", str(at.session_state.get("mode")))
    check("Step2 出现章节编辑控件", at.text_input(key="os_title_S1") is not None, "")
    check("Step2 出现文献倾向选择", at.selectbox(key="os_pref_S1") is not None, "")
    check("Step2 出现召回按钮", at.button(key="btn_outline_run") is not None, "")

    at.button(key="btn_outline_run").click().run()
    check("召回配文献 0 异常", len(at.exception) == 0, "; ".join(e.message[:160] for e in at.exception))
    check("进入 Step3", at.session_state["stage"] == 3, str(at.session_state.get("stage")))
    outline_rows = at.session_state["outline_rows"]
    check("配到文献", len(outline_rows) > 0, str(len(outline_rows)))

    page = texts(at.markdown) + texts(at.caption) + texts(at.subheader) + texts(at.code)
    check("Step3 呈现全局序号 [1]", "[1]" in page, page[:150])
    check("Step3 呈现引文角色", "经典奠基" in page or "方法/数据支撑" in page or "权威综述" in page, "")
    check("Step3 呈现可用论据", "本节可用论据" in page, "")
    check("引文复制区存在", at.radio(key="cite_style_outline") is not None, "")
    citation_text = texts(at.code)
    check("GB/T 引文已渲染 [J]", "[J]" in citation_text, citation_text[:120])
    dls = at.get("download_button")
    check("导出按钮 3 个（md/bib/txt）", len(dls) == 3, str(len(dls)))

    at.radio(key="cite_style_outline").set_value("apa").run()
    check("切 APA 后 0 异常", len(at.exception) == 0, "; ".join(e.message[:160] for e in at.exception))
    apa_text = texts(at.code)
    check("APA 引文已渲染 (年)", "(" in apa_text and ")." in apa_text, apa_text[:120])
finally:
    rk.generate_topic_outline = _orig_outline
    rk.rank_and_assign_sections = _orig_rank
    rv.retrieve_by_outline = _orig_retrieve_outline

# --------------------------------------------------------------------------- #
# G. v2.3.3：同一会话换主题重新生成 → Step 2 控件与下游旧结论必须全部刷新
# --------------------------------------------------------------------------- #
print("\n[G] v2.3.3 换主题重新生成大纲（os_* 控件 / 下游状态不残留）")

_seen_topics: List[str] = []
_captured_plans: List[Any] = []


async def outline_by_topic(topic, paper_type="学术综述", split_by_outline=True,
                           target_per_section=5, llm=None):
    """按 topic 返回不同章节：A/B 两套字段全部可区分，才能证明控件真的刷新了。"""
    _seen_topics.append(topic)
    tag = "B" if "脓毒症" in topic else "A"
    secs = [
        OutlineSection(
            section_id=f"S{i}",
            title=f"{tag}节{i}",
            writing_points=f"{tag}要点{i}",
            lit_preference="balanced" if tag == "B" else "classic_review",
            keywords=[f"{tag}kw{i}"],
            hyde_anchor_text=f"{tag} anchor text for section {i}",
            target_count=4 if tag == "B" else 6,
        )
        for i in (1, 2, 3)
    ]
    return TopicOutlinePlan(topic=topic, paper_type=paper_type, split_by_outline=True,
                            sections=secs, global_pubmed_keywords=[f"{tag}global"])


async def capture_retrieve(plan, **kwargs):
    """只记录真正传给召回的 plan，然后中断流程（异常由 UI 层兜底，不影响断言）。"""
    _captured_plans.append(plan)
    raise RuntimeError("stop-after-capture")


_orig_outline_g = rk.generate_topic_outline
_orig_retrieve_g = rv.retrieve_by_outline
rk.generate_topic_outline = outline_by_topic
rv.retrieve_by_outline = capture_retrieve
try:
    at2 = new_app()
    at2.text_input(key="topic_in").input("主题A 纳米金刚石活细胞测温")
    at2.button(key="btn_outline_plan").click().run()
    check("A：Step2 显示 A 的章节标题",
          str(at2.text_input(key="os_title_S1").value) == "A节1",
          str(at2.text_input(key="os_title_S1").value))
    check("A：文献倾向为 A 的值",
          str(at2.selectbox(key="os_pref_S1").value) == "classic_review",
          str(at2.selectbox(key="os_pref_S1").value))

    # 预置「上一轮遗留」的下游结论与硬过滤，验证换主题时会被清掉
    at2.session_state["conflict_radar"] = {"rows": [1], "fake": True}
    at2.session_state["snowball_result"] = "SENTINEL_SNOW"
    at2.session_state["factcheck_result"] = {"fake": True}
    at2.session_state["of_ymin"] = 1999

    at2.text_input(key="topic_in").input("主题B 脓毒症早期液体复苏")
    at2.button(key="btn_outline_plan").click().run()
    check("两次生成都被真实调用（不是靠缓存/未触发）",
          _seen_topics == ["主题A 纳米金刚石活细胞测温", "主题B 脓毒症早期液体复苏"],
          str(_seen_topics))
    check("大纲对象已换成 B", at2.session_state["outline_plan"].topic == "主题B 脓毒症早期液体复苏",
          str(at2.session_state["outline_plan"].topic))

    expect = {
        "os_title_S1": "B节1",
        "os_points_S1": "B要点1",
        "os_kw_S1": "Bkw1",
        "os_hyde_S1": "B anchor text for section 1",
    }
    for key, want in expect.items():
        got = str(at2.text_input(key=key).value if key != "os_points_S1" and key != "os_hyde_S1"
                  else at2.text_area(key=key).value)
        check(f"控件 {key} 已刷新为 B", got == want, got)
    check("控件 os_count_S1 已刷新为 B 的 4",
          int(at2.number_input(key="os_count_S1").value) == 4,
          str(at2.number_input(key="os_count_S1").value))
    check("控件 os_pref_S1 已刷新为 B 的 balanced",
          str(at2.selectbox(key="os_pref_S1").value) == "balanced",
          str(at2.selectbox(key="os_pref_S1").value))
    check("S2 / S3 也同步刷新",
          str(at2.text_input(key="os_title_S2").value) == "B节2"
          and str(at2.text_input(key="os_title_S3").value) == "B节3",
          f"{at2.text_input(key='os_title_S2').value} / {at2.text_input(key='os_title_S3').value}")

    check("下游 conflict_radar 已清空", at2.session_state.get("conflict_radar") is None,
          repr(at2.session_state.get("conflict_radar")))
    check("下游 snowball_result 已清空", at2.session_state.get("snowball_result") is None,
          repr(at2.session_state.get("snowball_result")))
    check("下游 factcheck_result 已清空", at2.session_state.get("factcheck_result") is None,
          repr(at2.session_state.get("factcheck_result")))
    check("of_ymin 旧值已被清掉（不沿用上一主题年份）",
          at2.session_state.get("of_ymin") != 1999,
          repr(at2.session_state.get("of_ymin")))

    # 关键：点「按大纲召回」时实际传给召回的章节必须是 B（而不是只改了显示）
    at2.button(key="btn_outline_run").click().run()
    check("召回被真实调用一次", len(_captured_plans) == 1, str(len(_captured_plans)))
    if _captured_plans:
        plan_sent = _captured_plans[0]
        sent_titles = [s.title for s in plan_sent.sections]
        sent_kw = [s.keywords for s in plan_sent.sections]
        check("召回入参章节标题全部来自 B", sent_titles == ["B节1", "B节2", "B节3"], str(sent_titles))
        check("召回入参检索词全部来自 B", sent_kw == [["Bkw1"], ["Bkw2"], ["Bkw3"]], str(sent_kw))
        check("召回入参主题为 B", plan_sent.topic == "主题B 脓毒症早期液体复苏", str(plan_sent.topic))
finally:
    rk.generate_topic_outline = _orig_outline_g
    rv.retrieve_by_outline = _orig_retrieve_g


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
sys.exit(1 if failed else 0)
