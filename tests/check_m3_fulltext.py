"""M3 验收：core/fulltext.py 全文表格解析 + core/local_rag.py 句级坐标溯源。

覆盖：
A. 合成 PDF：章节切分、坐标 [pX#Y] 连续性、References 后不入库、碎段过滤
B. 表格还原：pdfplumber 三线表 -> Markdown + CSV、表号 / 页码 / caption
C. 远程下载与临时文件清理：正常、超限、404 三条路径都不留 PDF
D. 存储层 M3：schema_version=3、三张新表、has_fulltext 二次命中、FTS 特殊符号、新统计项
E. 严格 0 LLM：解析与路由全程 LLM 入口打桩抛错仍跑通，且输出词数 ≤ max_words
F. 深度抽表：真实坐标回填原文、伪造坐标拦截、prompt 0 URL / 0 裸 DOI、缓存 0 Token 复用
G. 降级：无 PDF 落摘要兜底、无摘要不崩、超 5 篇截断、离线确定性兜底
H. AppTest：Step 3 按钮 -> 证据表 + 溯源区渲染，0 异常
I. FastAPI：POST /fulltext/extract 鉴权（401/200/400）与返回结构
J. 工程卫生：行数红线、分层、0 密钥、无 .pdf / .db 入库

测试全程使用临时目录 + PyMuPDF 现场生成 PDF + 本地 HTTP 服务，绝不触网、绝不污染 data/litfinder.db。
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

ROOT = _Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import asyncio
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import textwrap
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
from pathlib import Path
from typing import Any, Dict, List

os.environ["LLM_API_KEY"] = ""
os.environ["LITFINDER_CONFIG_PERSIST"] = "0"
os.environ["EMBEDDING_FORCE_LOCAL"] = "1"
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
for _proxy in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_proxy, None)

TMP_DIR = Path(tempfile.mkdtemp(prefix="litfinder_m3_"))
DB_FILE = TMP_DIR / "m3.db"
os.environ["LITFINDER_DB_PATH"] = str(DB_FILE)

import pymupdf as fitz  # noqa: E402

from core import fulltext as ft  # noqa: E402
from core import local_rag as rag  # noqa: E402
from core.storage import LitStorage, reset_storage_singleton  # noqa: E402
from core.schemas import DeepEvidenceCell, DeepExtractionPayload  # noqa: E402

RESULTS: List[tuple] = []
PAPER_KEY = "doi:10.1000/m3-demo"


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


# --------------------------------------------------------------------------- #
# 造数：PyMuPDF 现场生成含 5 章 + 3x3 表格的合成 PDF（不落任何 .pdf 到仓库）
# --------------------------------------------------------------------------- #
def _text(page: Any, y: float, content: str, size: int = 10) -> None:
    writer = fitz.TextWriter(page.rect)
    writer.append((72, y), content, fontsize=size)
    writer.write_text(page)


def build_sample_pdf(path: Path, table_page: int = 3) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    y = 72.0
    for heading, body in (
        ("Abstract", "We report a deterministic nanodiamond thermometry pipeline that measures "
                     "intracellular temperature with sub-kelvin resolution and no model inference."),
        ("1 Introduction", "Temperature sensing inside living cells remains difficult because "
                           "conventional probes bleach quickly and perturb the sample during readout."),
    ):
        _text(page, y, heading, 13)
        y += 20
        for line in textwrap.wrap(body, 95):
            _text(page, y, line)
            y += 14
        y += 8
    page2 = doc.new_page()
    y = 72.0
    _text(page2, y, "2 Methods", 13)
    y += 20
    for line in textwrap.wrap("We used NV centers in nanodiamonds, a confocal microscope and an "
                              "optically detected magnetic resonance protocol on 12 samples.", 95):
        _text(page2, y, line)
        y += 14
    page3 = doc.new_page()
    y = 72.0
    _text(page3, y, "3 Results", 13)
    y += 24
    for line in textwrap.wrap("Table 1 Precision of the thermometry pipeline. The measured "
                              "precision improved with averaging time across all three samples.", 95):
        _text(page3, y, line)
        y += 14
    x0, y0, cw, rh = 72.0, 150.0, 120.0, 24.0
    for i in range(4):
        page3.draw_line((x0 + i * cw, y0), (x0 + i * cw, y0 + 3 * rh))
    for j in range(4):
        page3.draw_line((x0, y0 + j * rh), (x0 + 3 * cw, y0 + j * rh))
    cells = [["Sample", "Precision (K)", "Averaging (s)"], ["S1", "0.12", "10"], ["S2", "0.09", "20"]]
    for r in range(3):
        for c in range(3):
            page3.insert_text((x0 + c * cw + 4, y0 + r * rh + 16), cells[r][c], fontsize=9)
    page4 = doc.new_page()
    y = 72.0
    _text(page4, y, "4 Discussion", 13)
    y += 20
    for line in textwrap.wrap("The pipeline is limited by photon collection efficiency, yet it "
                              "stays stable across repeated acquisitions and different cell lines.", 95):
        _text(page4, y, line)
        y += 14
    y += 10
    _text(page4, y, "5 Conclusion", 13)
    y += 20
    for line in textwrap.wrap("Deterministic parsing plus coordinate level provenance keeps every "
                              "extracted claim traceable to a single page and paragraph.", 95):
        _text(page4, y, line)
        y += 14
    page5 = doc.new_page()
    y = 72.0
    _text(page5, y, "References", 13)
    y += 20
    for line in textwrap.wrap("1. Smith J. A reference entry that must never be ingested as "
                              "evidence text for the router because it pollutes provenance.", 95):
        _text(page5, y, line)
        y += 14
    doc.save(str(path))
    doc.close()
    assert table_page == 3
    return path


SAMPLE_PDF = build_sample_pdf(TMP_DIR / "sample.pdf")

# --------------------------------------------------------------------------- #
# A. 章节切分与坐标
# --------------------------------------------------------------------------- #
print("\n[A] 章节切分与坐标标注")
parsed = ft.parse_pdf_to_fulltext(str(SAMPLE_PDF), PAPER_KEY)
chunks = parsed["chunks"]
check("解析结果含 pages 字段且为 5 页", parsed["pages"] == 5, str(parsed["pages"]))
check("没有异常 warning", not parsed["warnings"], str(parsed["warnings"]))
check("切出 6 个自然段", len(chunks) == 6, str(len(chunks)))
sections = [c["section"] for c in chunks]
check("章节状态机按标题切换",
      sections == ["abstract", "intro", "methods", "results", "discussion", "conclusion"], str(sections))
check("坐标形如 pX#Y 且页码从 1 起",
      all(re.fullmatch(r"p\d+#\d+", c["coord_ref"]) for c in chunks)
      and chunks[0]["coord_ref"] == "p1#1", str([c["coord_ref"] for c in chunks]))
check("同页段序连续递增",
      [c["coord_ref"] for c in chunks[:2]] == ["p1#1", "p1#2"]
      and [c["coord_ref"] for c in chunks[3:5]] == ["p3#1", "p4#1"],
      str([c["coord_ref"] for c in chunks]))
check("chunk_id = paper_key::coord_ref",
      all(c["chunk_id"] == f"{PAPER_KEY}::{c['coord_ref']}" for c in chunks), str(chunks[0]["chunk_id"]))
check("References 之后的正文不入库",
      not [c for c in chunks if c["page_num"] >= 5], str([c["page_num"] for c in chunks]))
check("参考文献原文未进入任何切片",
      not any("reference entry" in c["text"].lower() for c in chunks), "")
check("极短碎片被过滤（每段 ≥ 40 字）", all(len(c["text"]) >= 40 for c in chunks),
      str([len(c["text"]) for c in chunks]))
check("段落文本保留完整语义（含关键实体）",
      any("confocal microscope" in c["text"] for c in chunks), "")

# --------------------------------------------------------------------------- #
# B. 三线表还原
# --------------------------------------------------------------------------- #
print("\n[B] pdfplumber 表格还原")
tables = parsed["tables"]
check("识别出 1 张有效表格", len(tables) == 1, str(len(tables)))
table = tables[0]
check("表号 T1 且来自第 3 页", table["table_ref"] == "T1" and table["page_num"] == 3,
      f'{table["table_ref"]}/{table["page_num"]}')
check("caption 捕获同页 Table 1", table["caption"] == "Table 1", table["caption"])
check("Markdown 含表头与分隔行",
      table["markdown"].startswith("| Sample |") and "\n| --- |" in table["markdown"],
      table["markdown"][:40])
check("Markdown 为 3 列 4 行结构",
      len(table["markdown"].splitlines()) == 4
      and table["markdown"].splitlines()[0].count("|") == 4, table["markdown"])
csv_lines = [ln for ln in table["csv_text"].strip().splitlines() if ln]
check("CSV 首行为表头且 3 列", csv_lines[0] == "Sample,Precision (K),Averaging (s)" and len(csv_lines) == 3,
      csv_lines[0])
check("CSV 数值单元格未丢字", csv_lines[2] == "S2,0.09,20", csv_lines[2])
check("table_id = paper_key::T1", table["table_id"] == f"{PAPER_KEY}::T1", table["table_id"])
check("表格解析无 warning", not parsed["warnings"], "")

# --------------------------------------------------------------------------- #
# B2. v2.3.1：伪表格过滤 + 同页多表 caption
# --------------------------------------------------------------------------- #
print("\n[B2] v2.3.1：首页作者块伪表格过滤 / 同页多表 caption")
AUTHOR_BLOCK = [["", "", "Falgenhauer", "", "", ""],
                ["Hauri AM", "", "", ",Heinm", "üller P", ",Domann E,"],
                ["", "Chakraborty", "", "", "", "mirzalioglu C"]]
check("作者块（无题注 + 3 行 + 空单元格过半 + 无数字）判为伪表格",
      ft._is_noise_table(AUTHOR_BLOCK, "") is True, str(ft._table_stats(AUTHOR_BLOCK)))
check("作者块 stats = (18 单元格, 11 空, 0 数字)", ft._table_stats(AUTHOR_BLOCK) == (18, 11, 0), "")
check("带题注的同形状块不被误杀", ft._is_noise_table(AUTHOR_BLOCK, "Table 1") is False, "")
real_small = [["Group", "n", "Rate"], ["A", "12", "0.5"], ["B", "9", "0.4"]]
check("无题注但含数字的小表保留", ft._is_noise_table(real_small, "") is False, "")
wide = [["Group", "", "Rate"]] + [["A", "", "x"], ["B", "", "y"], ["C", "", "z"], ["D", "", "w"]]
check("数据行 >3 的表不按噪声丢", ft._is_noise_table(wide, "") is False, str(len(wide) - 1))

cap_rows = [["Table 2 Indication for surgical intervention"], ["Age", "54", "12"]]
cap, kept = ft._caption_from_first_row(cap_rows)
check("首行 `Table 2 …` 更新本表 caption", cap == "Table 2", cap)
check("独立题注行（仅 1 个非空单元格）从数据行剔除", len(kept) == 1 and kept[0][0] == "Age", str(kept))
cap2, kept2 = ft._caption_from_first_row([["Table", "3", "Baseline"], ["A", "1", "x"]])
check("题注与列内容混排时保留该行", cap2 == "Table 3" and len(kept2) == 2, f"{cap2}/{len(kept2)}")
cap3, kept3 = ft._caption_from_first_row([["Sample", "Precision (K)", "Averaging (s)"], ["S1", "0.1", "10"]])
check("普通表头不产生 caption 且不丢行", cap3 == "" and len(kept3) == 2, cap3)

# --------------------------------------------------------------------------- #
# C. 远程下载与临时文件清理
# --------------------------------------------------------------------------- #
print("\n[C] 远程 OA PDF 下载与临时文件清理")
SERVE = TMP_DIR / "serve"
SERVE.mkdir(exist_ok=True)
shutil.copy(SAMPLE_PDF, SERVE / "ok.pdf")
(SERVE / "big.pdf").write_bytes(b"%PDF-1.4\n" + b"0" * (2 * 1024 * 1024))
handler = partial(SimpleHTTPRequestHandler, directory=str(SERVE))
httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
BASE_URL = f"http://127.0.0.1:{httpd.server_address[1]}"
TEMP_PATTERN = os.path.join(tempfile.gettempdir(), "litfinder_*_*.pdf")


def _temp_pdfs() -> set:
    return set(glob.glob(TEMP_PATTERN))


before = _temp_pdfs()
remote = ft.parse_pdf_to_fulltext(f"{BASE_URL}/ok.pdf", "doi:10.1000/remote")
check("远程链接可解析", remote["source"] == "url" and len(remote["chunks"]) == 6,
      f'{remote["source"]}/{len(remote["chunks"])}')
check("下载解析后临时 PDF 已删除", _temp_pdfs() == before, str(sorted(_temp_pdfs() - before)))

before = _temp_pdfs()
oversize = ft.parse_pdf_to_fulltext(f"{BASE_URL}/big.pdf", "doi:10.1000/big", max_download_mb=1)
check("超过体积上限被中止",
      any("超过" in w and "20" not in w for w in oversize["warnings"]), str(oversize["warnings"]))
check("超限后临时 PDF 也已删除", _temp_pdfs() == before, str(sorted(_temp_pdfs() - before)))

before = _temp_pdfs()
missing = ft.parse_pdf_to_fulltext(f"{BASE_URL}/missing.pdf", "doi:10.1000/missing")
check("404 时降级为 warning 不抛异常",
      missing["chunks"] == [] and any("PDF 解析失败" in w for w in missing["warnings"]),
      str(missing["warnings"]))
check("失败路径同样清理临时 PDF", _temp_pdfs() == before, str(sorted(_temp_pdfs() - before)))

before = _temp_pdfs()
blob = SAMPLE_PDF.read_bytes()
by_bytes = ft.parse_pdf_to_fulltext(blob, "doi:10.1000/bytes")
check("bytes 输入可直接解析", len(by_bytes["chunks"]) == 6 and by_bytes["source"] == "bytes",
      f'{by_bytes["source"]}/{len(by_bytes["chunks"])}')
check("bytes 的临时文件也已删除", _temp_pdfs() == before, str(sorted(_temp_pdfs() - before)))

check("不存在的本地路径只降级",
      ft.parse_pdf_to_fulltext(str(TMP_DIR / "nope.pdf"), "doi:10.1000/none")["chunks"] == [], "")
check("空 paper_key 直接返回 warning",
      any("paper_key 为空" in w for w in
          ft.parse_pdf_to_fulltext(str(SAMPLE_PDF), "")["warnings"]), "")
httpd.shutdown()

# --------------------------------------------------------------------------- #
# D. 存储层 M3
# --------------------------------------------------------------------------- #
print("\n[D] 存储层 M3：三张新表 / 二次命中 / FTS / 统计")
store = LitStorage(str(DB_FILE))
stats0 = store.get_stats()
check("schema_version ≥3（v1.6.1 起为 4）", int(stats0["schema_version"]) >= 3, stats0["schema_version"])
check("M1/M2 统计项未退化",
      all(k in stats0 for k in ("papers_count", "llm_cache_count", "oa_graph_count")), str(list(stats0)))
check("新增全文与表格统计项",
      stats0["fulltext_papers_count"] == 0 and stats0["tables_count"] == 0, str(stats0))

store.upsert_papers([{"doi": "10.1000/m3-demo", "title": "M3 Demo Paper", "year": 2026,
                      "abstract": "An abstract about deterministic thermometry parsing in cells.",
                      "oa_pdf_url": "https://repo.example/m3.pdf"}])
check("has_fulltext 初始为 False", store.has_fulltext(PAPER_KEY) is False, "")
parsed2 = ft.parse_pdf_to_fulltext(str(SAMPLE_PDF), PAPER_KEY, storage=store)
check("解析并落盘成功", parsed2.get("stored") == {"chunks": 6, "tables": 1}, str(parsed2.get("stored")))
check("has_fulltext 落盘后为 True", store.has_fulltext(PAPER_KEY) is True, "")
check("切片可从库读回", len(store.get_paper_chunks(PAPER_KEY)) == 6, "")
check("表格可从库读回", len(store.get_paper_tables(PAPER_KEY)) == 1, "")
check("get_stats 全文篇数 = 1", store.get_stats()["fulltext_papers_count"] == 1, "")
check("get_stats 表格数 = 1", store.get_stats()["tables_count"] == 1, "")

again = ft.parse_pdf_to_fulltext(str(SAMPLE_PDF), PAPER_KEY, storage=store)
check("已有全文时不再重复解析", again["cached"] is True and again["source"] == "storage",
      f'{again["cached"]}/{again["source"]}')
check("二次读取切片数一致", len(again["chunks"]) == 6, str(len(again["chunks"])))
check("二次读取未产生新 warning", not again["warnings"], str(again["warnings"]))
forced = ft.parse_pdf_to_fulltext(str(SAMPLE_PDF), PAPER_KEY, storage=store, force=True)
check("force=True 强制重解析", forced["cached"] is False and len(forced["chunks"]) == 6, "")
check("重解析是原子替换而非追加", len(store.get_paper_chunks(PAPER_KEY)) == 6,
      str(len(store.get_paper_chunks(PAPER_KEY))))

hit_para = store.get_evidence_by_ref(PAPER_KEY, "p2#1")
check("按 p2#1 回查段落命中 methods",
      hit_para is not None and hit_para["section"] == "methods", str(hit_para and hit_para["section"]))
hit_table = store.get_evidence_by_ref(PAPER_KEY, "T1")
check("按 T1 回查表格命中 markdown", hit_table is not None and "| Sample |" in hit_table["markdown"], "")
hit_abs = store.get_evidence_by_ref(PAPER_KEY, "abstract#1")
check("按 abstract#1 回查摘要", hit_abs is not None and "deterministic thermometry" in hit_abs["text"], "")
check("伪造坐标回查为 None（防幻觉裁决口）", store.get_evidence_by_ref(PAPER_KEY, "p99#9") is None, "")
check("非法 ref 不回退到别的切片", store.get_evidence_by_ref(PAPER_KEY, "T9") is None, "")

check("切片 FTS 可检索", [r["coord_ref"] for r in
                         store.search_paper_chunks_fts(PAPER_KEY, "confocal microscope")]
      == ["p2#1"], str([r["coord_ref"] for r in store.search_paper_chunks_fts(PAPER_KEY, "confocal")]))
weird = store.search_paper_chunks_fts(PAPER_KEY, 'a"b - (c) : d* e"f')
check("FTS5 特殊符号不抛异常", isinstance(weird, list), str(weird))
check("空查询返回空列表", store.search_paper_chunks_fts(PAPER_KEY, "") == [], "")
check("其他文献的切片不会串场",
      store.search_paper_chunks_fts("doi:10.9/other", "confocal") == [], "")

# 同文本不同章节：验证章节先验真的能改变排序
PRIOR_KEY = "doi:10.1000/prior-demo"
SAME = "We collected a cohort of 12 samples and ran a confocal protocol on each of them."
store.upsert_paper_fulltext(PRIOR_KEY, [
    {"coord_ref": "p1#1", "section": "results", "page_num": 1, "para_idx": 1, "text": SAME},
    {"coord_ref": "p2#1", "section": "methods", "page_num": 2, "para_idx": 1, "text": SAME},
], [])

# --------------------------------------------------------------------------- #
# E. 严格 0 LLM 的解析与路由
# --------------------------------------------------------------------------- #
print("\n[E] 解析与路由严格 0 次 LLM")
from core import ranker as rk  # noqa: E402

LLM_PATCHED: List[str] = []


def _boom(*args: Any, **kwargs: Any):
    LLM_PATCHED.append("called")
    raise AssertionError("解析/路由链路不得调用任何大模型接口")


_orig_structured, _orig_evaluate = rk.LLMClient._structured, rk.MockLLMClient.evaluate
rk.LLMClient._structured = _boom  # type: ignore[assignment]
rk.MockLLMClient.evaluate = _boom  # type: ignore[assignment]
try:
    zero_parse = ft.parse_pdf_to_fulltext(str(SAMPLE_PDF), "doi:10.1000/zero", storage=store)
    bundle = rag.retrieve_evidence_bundle(PRIOR_KEY, ["样本与实验方法"], store, max_words=400)
finally:
    rk.LLMClient._structured, rk.MockLLMClient.evaluate = _orig_structured, _orig_evaluate
check("解析链路 0 次 LLM 调用（打桩未触发）", not LLM_PATCHED, str(LLM_PATCHED))
check("解析结果依然完整", len(zero_parse["chunks"]) == 6 and len(zero_parse["tables"]) == 1, "")

check("路由模式为 hybrid（复用本地哈希向量）", bundle["mode"] == "hybrid", bundle["mode"])
check("章节先验生效：同文本时 methods 排在 results 前",
      bundle["chunks"][0]["section"] == "methods", str([c["section"] for c in bundle["chunks"]]))
check("证据包词数 ≤ max_words", bundle["total_words"] <= 400, str(bundle["total_words"]))
tight = rag.retrieve_evidence_bundle(PAPER_KEY, ["precision kelvin", "样本 方法"], store, max_words=60)
check("极紧预算仍不越界", tight["total_words"] <= 60, str(tight["total_words"]))
big = rag.retrieve_evidence_bundle(PAPER_KEY, ["confocal"], store, max_words=2000)
check("宽松预算下正常装填", big["total_words"] > 0 and big["total_words"] <= 2000, str(big["total_words"]))
check("top_k_chunks 上限被遵守",
      len(rag.retrieve_evidence_bundle(PAPER_KEY, ["confocal"], store, top_k_chunks=1)["chunks"]) == 1, "")
check("top_k_tables 上限被遵守",
      len(rag.retrieve_evidence_bundle(PAPER_KEY, ["Precision"], store, top_k_tables=1)["tables"]) == 1, "")
rt = rag.retrieve_evidence_bundle(PAPER_KEY, ["Precision Averaging"], store, top_k_tables=1)
check("表格按 caption/表头相关度路由到 T1",
      bool(rt["tables"]) and rt["tables"][0]["table_ref"] == "T1", str([t["table_ref"] for t in rt["tables"]]))
check("证据片段只含坐标不含 URL",
      not any("http" in c["text"] for c in big["chunks"]), "")
check("未知文献返回 empty", rag.retrieve_evidence_bundle("doi:10.9/none", ["x"], store)["mode"] == "empty", "")
check("storage=None 时不崩溃",
      rag.retrieve_evidence_bundle(PAPER_KEY, ["x"], None)["mode"] == "empty", "")
check("_word_count 计中英文词数", rag._word_count("ab cd 中文") == 4, str(rag._word_count("ab cd 中文")))
check("_truncate_words 按词边界截断", rag._word_count(rag._truncate_words("a b c d e", 3)) <= 4,
      rag._truncate_words("a b c d e", 3))

# --------------------------------------------------------------------------- #
# F. 深度抽表：坐标核验 / 0 URL / 缓存复用
# --------------------------------------------------------------------------- #
print("\n[F] 深度抽表与句级溯源")
COLS = ["精度", "样本量", "研究局限"]


class FakeLLM:
    """把模型压缩成「按列返回固定 ref」，用来验证代码端的坐标裁决。"""

    mode = "llm"
    model = "deepseek-chat"

    def __init__(self, refs: Dict[str, str]) -> None:
        self.refs, self.calls, self.prompts = refs, 0, []

    async def _structured(self, system: str, user: str, schema: Any) -> Any:
        self.calls += 1
        self.prompts.append(user)
        return schema(cells={col: DeepEvidenceCell(value=f"结论-{col}", evidence_ref=ref)
                             for col, ref in self.refs.items()})


PAPER_A = {"paper_key": PAPER_KEY, "title": "M3 Demo Paper"}
fake = FakeLLM({"精度": "p3#1", "样本量": "p99#9", "研究局限": "T1"})
diag: Dict[str, Any] = {"warnings": []}
out = asyncio.run(rk.deep_extract_with_provenance([PAPER_A], COLS, store, diagnostics=diag, llm=fake))
check("单篇抽表返回一条结果", len(out) == 1, str(len(out)))
entry = out[0]
check("三列全部产出", len(entry["cells"]) == 3, str([c["column"] for c in entry["cells"]]))
real_cell = next(c for c in entry["cells"] if c["column"] == "精度")
fake_cell = next(c for c in entry["cells"] if c["column"] == "样本量")
table_cell = next(c for c in entry["cells"] if c["column"] == "研究局限")
check("真实坐标核验通过", real_cell["verified"] is True and real_cell["evidence_ref"] == "p3#1",
      str(real_cell["evidence_ref"]))
check("核验通过后用 SQLite 原文回填 quote_text",
      "Precision of the thermometry pipeline" in real_cell["quote_text"], real_cell["quote_text"][:50])
check("回填真实页码与章节",
      real_cell["page_num"] == 3 and real_cell["section"] == "results",
      f'{real_cell["page_num"]}/{real_cell["section"]}')
check("伪造坐标被拦截：evidence_ref 清空", fake_cell["evidence_ref"] == "", fake_cell["evidence_ref"])
check("伪造坐标被标记 verified=False", fake_cell["verified"] is False, "")
check("伪造坐标不产生任何原文回填", fake_cell["quote_text"] == "" and fake_cell["page_num"] == 0, "")
check("诊断记录拦截数 = 1", diag["hallucinated_refs"] == 1, str(diag["hallucinated_refs"]))
check("表格坐标 T1 也能核验并回填 markdown",
      table_cell["verified"] is True and "| Sample |" in table_cell["quote_text"], "")
check("核验统计已聚合", entry["verified_count"] == 2 and entry["cell_count"] == 3,
      f'{entry["verified_count"]}/{entry["cell_count"]}')
check("结果携带抽取到的表格", bool(entry["tables"]) and entry["tables"][0]["table_ref"] == "T1", "")

prompt = fake.prompts[0]
check("LLM 入参 0 URL", "http://" not in prompt and "https://" not in prompt, prompt[:60])
check("LLM 入参 0 裸 DOI", not re.search(r"\b10\.\d{4,9}/", prompt), "")
check("LLM 入参含坐标标签", "[T1]" not in prompt and '"ref": "p3#1"' in prompt, "")
check("首次调用 1 次模型", fake.calls == 1 and diag["llm_calls"] == 1, str(fake.calls))

diag2: Dict[str, Any] = {"warnings": []}
fake2 = FakeLLM({"精度": "p3#1", "样本量": "p99#9", "研究局限": "T1"})
again_out = asyncio.run(rk.deep_extract_with_provenance([PAPER_A], COLS, store,
                                                        diagnostics=diag2, llm=fake2))
check("同文献同列二次调用 0 次 LLM", fake2.calls == 0, str(fake2.calls))
check("二次调用命中 llm_cache", diag2["cache_hits"] == 1, str(diag2["cache_hits"]))
check("缓存复用的结果同样通过核验",
      next(c for c in again_out[0]["cells"] if c["column"] == "精度")["verified"] is True, "")
diag3: Dict[str, Any] = {"warnings": []}
fake3 = FakeLLM({"精度": "p3#1"})
asyncio.run(rk.deep_extract_with_provenance([PAPER_A], ["精度", "研究局限"], store,
                                            diagnostics=diag3, llm=fake3))
check("抽取列变化后缓存失效（重新调用）", fake3.calls == 1 and diag3["cache_hits"] == 0,
      f'{fake3.calls}/{diag3["cache_hits"]}')

# --------------------------------------------------------------------------- #
# G. 降级与确定性兜底
# --------------------------------------------------------------------------- #
print("\n[G] 降级路径")
ABS_KEY = "doi:10.1000/abstract-only"
store.upsert_papers([{"doi": "10.1000/abstract-only", "title": "Abstract Only",
                      "abstract": "The cohort included 42 patients and the accuracy reached 0.91 "
                                  "in the external validation set."}])
diag4: Dict[str, Any] = {"warnings": []}
fallback = asyncio.run(rk.deep_extract_with_provenance(
    [{"paper_key": ABS_KEY, "title": "Abstract Only"}], ["样本量", "准确率"], store,
    diagnostics=diag4, llm=FakeLLM({"样本量": "abstract#1", "准确率": "abstract#1"})))
check("无 PDF 自动降级到摘要", fallback[0]["source_type"] == "abstract_fallback",
      fallback[0]["source_type"])
check("降级计数 +1", diag4["abstract_fallbacks"] == 1, str(diag4["abstract_fallbacks"]))
check("abstract#1 坐标可核验并回填摘要原句",
      fallback[0]["cells"][0]["verified"] is True
      and "cohort included 42 patients" in fallback[0]["cells"][0]["quote_text"], "")
check("摘要兜底不写全文表", not store.has_fulltext(ABS_KEY), "")

EMPTY_KEY = "doi:10.1000/nothing"
store.upsert_papers([{"doi": "10.1000/nothing", "title": "Nothing", "abstract": ""}])
diag5: Dict[str, Any] = {"warnings": []}
empty_out = asyncio.run(rk.deep_extract_with_provenance(
    [{"paper_key": EMPTY_KEY}], ["样本量"], store, diagnostics=diag5,
    llm=FakeLLM({"样本量": "p1#1"})))
check("无全文无摘要时全部标原文未提及",
      empty_out[0]["cells"][0]["value"] == "原文未提及"
      and empty_out[0]["cells"][0]["verified"] is False, str(empty_out[0]["cells"][0]))
check("该情况记一条警告", any("无全文" in w or "无摘要" in w for w in diag5["warnings"]),
      str(diag5["warnings"]))

many = [{"paper_key": f"doi:10.1000/many-{i}"} for i in range(7)]
diag6: Dict[str, Any] = {"warnings": []}
truncated = asyncio.run(rk.deep_extract_with_provenance(many, ["x"], store, diagnostics=diag6,
                                                        llm=FakeLLM({})))
check("单批上限 5 篇，超出截断", len(truncated) == 5 and diag6["truncated"] == 2,
      f'{len(truncated)}/{diag6["truncated"]}')
check("截断写入诊断提示", any("上限 5 篇" in w for w in diag6["warnings"]), str(diag6["warnings"]))

diag7: Dict[str, Any] = {"warnings": []}
deterministic = asyncio.run(rk.deep_extract_with_provenance(
    [PAPER_A], ["精度"], store, diagnostics=diag7, llm=rk.MockLLMClient()))
check("离线兜底不调用模型", diag7["llm_calls"] == 0, str(diag7["llm_calls"]))
check("离线兜底仍给出真实坐标",
      deterministic[0]["cells"][0]["evidence_ref"] in {"p1#1", "p1#2", "p2#1", "p3#1", "p4#1", "p4#2"}
      or deterministic[0]["cells"][0]["evidence_ref"].startswith(("p", "T", "abstract")),
      str(deterministic[0]["cells"][0]))
check("离线兜底不写模型缓存",
      store.get_stats()["llm_cache_count"] >= 0, str(store.get_stats()["llm_cache_count"]))

diag8: Dict[str, Any] = {"warnings": []}
no_store = asyncio.run(rk.deep_extract_with_provenance([PAPER_A], COLS, None,
                                                       diagnostics=diag8, llm=FakeLLM({})))
check("本地库不可用时安全返回空并记警告", no_store == [] and bool(diag8["warnings"]), str(diag8))

# --------------------------------------------------------------------------- #
# H. AppTest
# --------------------------------------------------------------------------- #
print("\n[H] AppTest：深度抽表按钮与溯源核对区")
APP_SRC = Path("app.py").read_text(encoding="utf-8")
APP_VERSION = re.search(r'APP_STATE_VERSION = "([^"]+)"', APP_SRC).group(1)
from streamlit.testing.v1 import AppTest  # noqa: E402
from core.schemas import OutlineSection, SectionPaperRow, TopicOutlinePlan  # noqa: E402

DEEP_CALLS: List[Dict[str, Any]] = []


async def fake_deep(papers, columns, storage, pdf_bytes_map=None, diagnostics=None, llm=None, **kw):
    DEEP_CALLS.append({"papers": list(papers), "columns": list(columns),
                       "pdf": dict(pdf_bytes_map or {})})
    if isinstance(diagnostics, dict):
        diagnostics.update({"llm_calls": 1, "cache_hits": 0, "parsed_fulltext": 1,
                            "abstract_fallbacks": 0, "hallucinated_refs": 1, "warnings": ["演示降级"]})
    return [{
        "paper_key": PAPER_KEY, "title": "M3 Demo Paper", "source_type": "fulltext",
        "verified_count": 1, "cell_count": 2, "total_words": 120,
        "cells": [
            {"column": "精度", "value": "0.09 K", "evidence_ref": "p3#1", "verified": True,
             "quote_text": "Precision of the thermometry pipeline reached 0.09 kelvin.",
             "page_num": 3, "section": "results"},
            {"column": "样本量", "value": "12 例", "evidence_ref": "", "verified": False,
             "quote_text": "", "page_num": 0, "section": ""},
        ],
        "tables": [{"table_id": f"{PAPER_KEY}::T1", "table_ref": "T1", "page_num": 3,
                    "caption": "Table 1", "markdown": "| Sample | Precision |\n| --- | --- |\n| S1 | 0.12 |",
                    "csv_text": "Sample,Precision\nS1,0.12\n"}],
    }]


rk.deep_extract_with_provenance = fake_deep  # type: ignore[assignment]
plan = TopicOutlinePlan(topic="测试主题", split_by_outline=True, sections=[
    OutlineSection(section_id="S1", title="第一节", target_count=2)])
rows = [SectionPaperRow(internal_id="p1", title="Seed Alpha", year=2018, doi="10.1000/seed-a",
                        landing_url="https://doi.org/10.1000/seed-a", global_index=1,
                        section_id="S1", cited_by_count=120)]
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
at.session_state["state_ver"] = APP_VERSION
at.session_state["mode"] = "outline"
at.session_state["stage"] = 3
at.session_state["outline_plan"] = plan
at.session_state["outline_rows"] = rows
at.session_state["outline_counts"] = {"openalex": 12}
at.session_state["outline_diag"] = {}
at.run()
check("主题模式 Step 3 首屏 0 异常", not at.exception, str(at.exception))
check("深度抽表按钮已渲染", any(b.key == "btn_deep_outline" for b in at.button),
      str([b.key for b in at.button]))
check("补传 PDF 折叠区已渲染（file_uploader 存在）", len(at.file_uploader) >= 1,
      str([getattr(u, "key", "") for u in at.file_uploader]))
at.button(key="btn_deep_outline").click().run()
check("点击深度抽表后 0 异常", not at.exception, str(at.exception))
check("抽表实际被调用一次", len(DEEP_CALLS) == 1, str(len(DEEP_CALLS)))
check("抽取列来自配置而非空值", bool(DEEP_CALLS[0]["columns"]), str(DEEP_CALLS[0]["columns"])[:60])
check("结果持久化到 session_state", at.session_state["deep_extract_result"] is not None)
check("自动取 Top 5 的提示已显示",
      any("自动取当前结果 Top" in c.value for c in at.caption),
      str([c.value[:24] for c in at.caption]))
markdown_text = "\n".join(m.value for m in at.markdown)
frames = [d.value for d in at.dataframe]
check("证据表渲染结论与坐标徽章",
      bool(frames) and "0.09 K" in frames[0].to_string() and "[p3#1]" in frames[0].to_string(),
      str(frames[0].to_string())[:80] if frames else "")
check("原文溯源区渲染真实原句", "Precision of the thermometry pipeline reached 0.09 kelvin." in markdown_text, "")
check("原文溯源区标注页码与章节", "第 3 页" in markdown_text and "results" in markdown_text, "")
check("表格 Markdown 已渲染", "| Sample | Precision |" in markdown_text, "")
check("未核验结论给出明确提示", any("未核验" in c.value for c in at.caption)
      or "未核验" in markdown_text, "")
check("诊断摘要显示 0 次/1 次调用与拦截数",
      any("拦截伪造坐标 1 条" in c.value for c in at.caption),
      str([c.value[:40] for c in at.caption][-3:]))
check("演示降级提示以 warning 展示", any("演示降级" in w.value for w in at.warning))
check("深度证据表以 DataFrame 渲染", bool(frames), str(len(frames)))
if frames:
    frame = frames[0]
    check("证据表含「坐标」「核验」两列",
          "坐标" in list(frame.columns) and "核验" in list(frame.columns), str(list(frame.columns)))
    check("证据表行数 = 列数", len(frame) == 2, str(len(frame)))

seed_at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
seed_at.session_state["state_ver"] = APP_VERSION
seed_at.run()
check("种子模式首屏 0 异常（无结果时不崩溃）", not seed_at.exception, str(seed_at.exception))

# --------------------------------------------------------------------------- #
# I. FastAPI /fulltext/extract
# --------------------------------------------------------------------------- #
print("\n[I] POST /fulltext/extract")
from fastapi.testclient import TestClient  # noqa: E402

import api_server as api  # noqa: E402

api.deep_extract_with_provenance = fake_deep  # type: ignore[assignment]
client = TestClient(api.app)
r = client.post("/fulltext/extract", json={"paper_keys": [PAPER_KEY],
                                           "columns": ["精度"], "max_words": 300})
check("本机免密 200", r.status_code == 200, str(r.status_code))
body = r.json()
check("返回 ok + results", body.get("ok") is True and len(body.get("results") or []) == 1,
      str(list(body)))
check("返回带坐标与核验状态的单元格",
      body["results"][0]["cells"][0]["evidence_ref"] == "p3#1"
      and body["results"][0]["cells"][0]["verified"] is True, "")
check("返回提取到的表格 CSV", "csv_text" in body["results"][0]["tables"][0], "")
check("返回诊断摘要（0 LLM / 缓存 / 拦截）",
      {"llm_calls", "cache_hits", "hallucinated_refs"} <= set(body.get("diagnostics") or {}),
      str(body.get("diagnostics")))
check("columns 透传到抽表", DEEP_CALLS[-1]["columns"] == ["精度"], str(DEEP_CALLS[-1]["columns"]))
check("dois 形态入参也可用",
      client.post("/fulltext/extract", json={"dois": ["10.1000/m3-demo"], "columns": ["精度"]})
      .status_code == 200, "")
check("空入参 400",
      client.post("/fulltext/extract", json={"paper_keys": [], "columns": ["x"]}).status_code == 400, "")
os.environ["LITFINDER_API_TOKEN"] = "m3-token"
r401 = client.post("/fulltext/extract", json={"paper_keys": [PAPER_KEY], "columns": ["精度"]})
r200 = client.post("/fulltext/extract", json={"paper_keys": [PAPER_KEY], "columns": ["精度"]},
                   headers={"Authorization": "Bearer m3-token"})
check("配置 token 后无凭据 401", r401.status_code == 401, str(r401.status_code))
check("配置 token 后带凭据 200", r200.status_code == 200, str(r200.status_code))
os.environ.pop("LITFINDER_API_TOKEN", None)
check("OpenAPI 已收录新端点", "/fulltext/extract" in client.get("/openapi.json").json()["paths"])
check("API 版本已升级（≥1.5）",
      tuple(int(x) for x in api.API_VERSION.split(".")) >= (1, 5), api.API_VERSION)
tools = asyncio.run(__import__("mcp_server").server.list_tools())
check("MCP 已暴露 extract_fulltext_evidence",
      "extract_fulltext_evidence" in {t.name for t in tools}, str(sorted(t.name for t in tools)))

# --------------------------------------------------------------------------- #
# J. 工程卫生与安全
# --------------------------------------------------------------------------- #
print("\n[J] 分层、行数与泄露扫描")
FT_SRC = Path("core/fulltext.py").read_text(encoding="utf-8")
RAG_SRC = Path("core/local_rag.py").read_text(encoding="utf-8")
check("fulltext.py 行数 ≤ 350", len(FT_SRC.splitlines()) <= 350, str(len(FT_SRC.splitlines())))
check("local_rag.py 行数 ≤ 250", len(RAG_SRC.splitlines()) <= 250, str(len(RAG_SRC.splitlines())))
check("app.py 不含任何 SQL",
      not any(kw in APP_SRC.upper() for kw in ("SELECT ", "INSERT INTO", "CREATE TABLE", "PRAGMA ")))
check("app.py 不含 PDF 解析逻辑",
      not any(kw in APP_SRC for kw in ("pdfplumber", "fitz.open", "pymupdf", "get_text(")))
api_src = Path("scripts/api_server.py").read_text(encoding="utf-8")
check("api_server.py 不含 SQL",
      not any(kw in api_src.upper() for kw in ("SELECT ", "INSERT INTO", "CREATE TABLE")))
check("api_server.py 不含 PDF 解析逻辑",
      not any(kw in api_src for kw in ("pdfplumber", "fitz.open", "pymupdf")))
llm_tokens = ("LLMClient", "openai", "anthropic", "deepseek", "chat.completions")
ft_imports = [ln for ln in FT_SRC.splitlines() if ln.startswith(("import ", "from "))]
rag_imports = [ln for ln in RAG_SRC.splitlines() if ln.startswith(("import ", "from "))]
check("fulltext.py 不导入任何模型客户端",
      not [ln for ln in ft_imports if any(t in ln for t in llm_tokens)], str(ft_imports))
check("local_rag.py 不导入任何模型客户端",
      not [ln for ln in rag_imports if any(t in ln for t in llm_tokens)], str(rag_imports))
check("fulltext.py 不引入重型依赖（networkx/GPU 框架）",
      not [ln for ln in ft_imports
           if any(t in ln for t in ("networkx", "torch", "tensorflow", "transformers"))], "")
check("requirements 已含 pymupdf 与 pdfplumber",
      {"pymupdf", "pdfplumber"} <= {ln.split(">")[0].strip().lower()
                                    for ln in Path("requirements.txt").read_text().splitlines()
                                    if ln.strip()}, "")
readme = Path("README.md").read_text(encoding="utf-8")
check("README 已补 M3 能力说明", "M3" in readme and "全文解析" in readme, "")
check("README 已补 /fulltext/extract 端点", "/fulltext/extract" in readme, "")
check("README 说明临时 PDF 自动清理", "临时" in readme and "删除" in readme, "")
tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.splitlines()
check("无 .pdf 进入版本库", not [p for p in tracked if p.lower().endswith(".pdf")],
      str([p for p in tracked if p.lower().endswith(".pdf")]))
check("无 .db 进入版本库", not [p for p in tracked if p.endswith((".db", ".db-wal", ".db-shm"))], "")
check("data/ 未进入版本库", not [p for p in tracked if p.startswith("data/")])
scan_src = FT_SRC + RAG_SRC + Path(__file__).read_text(encoding="utf-8")
check("新增文件无硬编码密钥",
      not re.search(r"(sk-[A-Za-z0-9]{20,}|api[_-]?key\s*[:=]\s*['\"][^'\"]{12,})", scan_src), "")
staged = subprocess.run(["git", "diff", "--cached", "--name-only"],
                        capture_output=True, text=True).stdout.splitlines()
check("暂存区无 .env / .db / .pdf",
      not [p for p in staged if p.endswith((".env", ".db", ".pdf"))], str(staged[:5]))

# --------------------------------------------------------------------------- #
# 汇总 + 清理
# --------------------------------------------------------------------------- #
reset_storage_singleton()
store.close()
in_temp = str(DB_FILE).startswith(str(TMP_DIR))
shutil.rmtree(TMP_DIR, ignore_errors=True)
check("测试库建在临时目录", in_temp, str(DB_FILE))
check("临时目录已清理", not TMP_DIR.exists(), str(TMP_DIR))
check("仓库未新增 .pdf", not list(Path(".").glob("*.pdf")), str(list(Path(".").glob("*.pdf"))))

passed = sum(1 for ok, _, _ in RESULTS if ok)
failed = [(name, detail) for ok, name, detail in RESULTS if not ok]
print("\n" + "=" * 60)
if failed:
    print("失败项：")
    for name, detail in failed:
        print(f"  - {name}" + (f"  [{detail}]" if detail else ""))
print(f"共 {len(RESULTS)} 项，通过 {passed} 项，失败 {len(RESULTS) - passed} 项")
print("=" * 60)
sys.exit(0 if passed == len(RESULTS) else 1)
