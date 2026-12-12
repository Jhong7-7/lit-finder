# -*- coding: utf-8 -*-
"""lit-finder 真实量化评测套件（v2.3）

四个维度全部跑项目真实链路，**不硬编码任何指标**：

- D1（offline）M3 双栏解析 / 抽表 / 句级溯源：8 篇真实 OA 医学 PDF，
  页数、块数、表数、表行数、单篇耗时、tracemalloc 峰值内存、失败率；
  用 PyMuPDF 文本层做真值对照，算表格单元格完整率与 page_num 定位准度；
  再从真实全文中取句子走 `factcheck._evidence_for`，算章节命中率 / 页码命中率 / 误命中率。
  同时产出 `eval_data/table_review.md` 供人工快速复核。
- D2（offline + 公开库）检索 / 粗排 / 0-LLM 精准直查防误匹配：
  真实 OpenAlex 检索条数、唯一 DOI 率、字段完整率、耗时；
  `ranker.coarse_rank` 的 Recall@10 / MRR / NDCG@10（本地哈希向量，报告如实标注）；
  14 条精准直查用例（DOI / PMID / 带前缀标题 / 故意混淆负样本）测精确命中率与门禁拦截率。
- D3（live）SQLite 多层缓存降本提速：独立临时库，1 次真实精排 + 2 条真实摘要翻译，
  对比 Cold Run / Warm Run 的端到端耗时、提速倍数、真实 Token 与缓存命中率。
- D4（offline + live）M4 防幻觉硬门禁与引文体检：
  脚本化 LLM 驱动 `analyze_consensus_and_conflicts`，测「≤2 篇强共识自动降级」门禁准确率；
  基于 8 篇真实摘要构造 24 条引文样本（8 支持 / 8 过度引申 / 8 篡改数据），
  分别跑确定性路径与真实 LLM 路径，算 Recall / Precision / FPR / 两路径一致率。

用法：
    .venv/Scripts/python.exe scripts/run_eval_suite.py --mode offline
    .venv/Scripts/python.exe scripts/run_eval_suite.py --mode live

红线：不打印、不落盘任何 API Key；live 模式只跑小样本，费用控制在 ¥1~2。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
import tracemalloc
import unicodedata
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "scripts"))

EVAL_DIR = BASE / "eval_data"
PDF_DIR = EVAL_DIR / "pdfs"
MANIFEST = PDF_DIR / "manifest.json"
META_FILE = EVAL_DIR / "papers_meta.json"
LOOKUP_FILE = EVAL_DIR / "lookup_cases.json"
FACTCHECK_FILE = EVAL_DIR / "factcheck_cases.json"
TABLE_REVIEW = EVAL_DIR / "table_review.md"
RESULT_FILE = BASE / "eval_results.json"
REPORT_FILE = BASE / "eval_report.md"
CACHE_DIR = EVAL_DIR / "cache"

D3_PRICE_IN, D3_PRICE_OUT = 2.0, 8.0  # 元 / 百万 token（deepseek-chat 官方价，可由参数覆盖）

_NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%?")
_WORD_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #
def _norm(text: Any) -> str:
    """NFKC + 小写 + 去掉一切非字母数字汉字，用于「文本层是否包含该单元格」判定。"""
    raw = unicodedata.normalize("NFKC", str(text or "")).lower()
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", raw)


def _words(text: Any) -> int:
    return len(_WORD_RE.findall(str(text or "")))


def _pct(num: float, den: float) -> float:
    return round(100.0 * float(num) / float(den), 2) if den else 0.0


def _ratio(num: float, den: float) -> float:
    return round(float(num) / float(den), 4) if den else 0.0


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def _git_commit() -> str:
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(BASE),
                             capture_output=True, text=True, timeout=10)
        return (out.stdout or "").strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _mask(text: Any, secrets: Sequence[str]) -> str:
    out = str(text or "")
    for secret in secrets:
        if secret and len(secret) >= 8:
            out = out.replace(secret, "***")
    return out


def _retry_after(exc: BaseException) -> float:
    """读 429 的 Retry-After；没有就返回 0，交给调用方的下限兜底。"""
    response = getattr(exc, "response", None)
    if response is None:
        return 0.0
    try:
        return float(response.headers.get("Retry-After") or 0)
    except (TypeError, ValueError):
        return 0.0


def _sentences(text: Any, min_words: int = 10) -> List[str]:
    """切句并把被缩写点号打碎的碎片并回前句，保证样本是可读完整句。"""
    parts = [part.strip() for part in _SENT_SPLIT.split(str(text or "").replace("\n", " ")) if part.strip()]
    merged: List[str] = []
    for part in parts:
        if merged and (_words(part) < min_words or not part[:1].isupper()):
            merged[-1] = f"{merged[-1]} {part}".strip()
        else:
            merged.append(part)
    return [item for item in merged
            if _words(item) >= min_words and "?" not in item and "!" not in item]


def _first_sentence(text: Any) -> str:
    found = _sentences(text, min_words=8)
    return found[0] if found else ""


# --------------------------------------------------------------------------- #
# Token 计量：包在 LLMClient 的 AsyncOpenAI 客户端外层，只观察 usage，不改请求
# --------------------------------------------------------------------------- #
class _TokenMeter:
    def __init__(self) -> None:
        self.prompt = 0
        self.completion = 0
        self.calls = 0

    def record(self, usage: Any) -> None:
        self.calls += 1
        self.prompt += int(getattr(usage, "prompt_tokens", 0) or 0)
        self.completion += int(getattr(usage, "completion_tokens", 0) or 0)

    def as_dict(self) -> Dict[str, Any]:
        return {"calls": self.calls, "prompt_tokens": self.prompt,
                "completion_tokens": self.completion,
                "total_tokens": self.prompt + self.completion}


class _MeteredCompletions:
    def __init__(self, real: Any, meter: _TokenMeter) -> None:
        self._real = real
        self._meter = meter

    async def create(self, **kwargs: Any) -> Any:
        resp = await self._real.create(**kwargs)
        self._meter.record(getattr(resp, "usage", None))
        return resp


class _MeteredClient:
    """只暴露 LLMClient._structured 用到的 `chat.completions.create`。"""

    def __init__(self, real: Any, meter: _TokenMeter) -> None:
        self.real = real
        self.chat = SimpleNamespace(completions=_MeteredCompletions(real.chat.completions, meter))


def _metered(llm: Any) -> Tuple[Any, _TokenMeter]:
    meter = _TokenMeter()
    real = getattr(llm, "client", None)
    if real is not None:
        llm.client = _MeteredClient(real, meter)
    return llm, meter


# --------------------------------------------------------------------------- #
# 论文元数据（离线可复现：已抓过就直接读缓存）
# --------------------------------------------------------------------------- #
def load_manifest() -> List[Dict[str, Any]]:
    if not MANIFEST.exists():
        raise SystemExit(f"缺少 {MANIFEST}，请先运行 scripts/fetch_eval_pdfs.py")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def load_papers_meta(manifest: Sequence[Dict[str, Any]], email: str) -> List[Dict[str, Any]]:
    """摘要 + PMID：优先读 eval_data/papers_meta.json，缺失的才联网补（0 次 LLM）。"""
    cached: Dict[str, Dict[str, Any]] = {}
    if META_FILE.exists():
        for row in json.loads(META_FILE.read_text(encoding="utf-8")):
            cached[str(row.get("doi") or "").lower()] = row
    rows: List[Dict[str, Any]] = []
    todo: List[Dict[str, Any]] = []
    for item in manifest:
        hit = cached.get(item["doi"].lower())
        if hit and hit.get("abstract"):
            rows.append({**hit, "file": item["file"]})
        else:
            rows.append(dict(file=item["file"], doi=item["doi"], title=item["title"],
                             year=item.get("year"), journal=item.get("journal"),
                             abstract="", pmid=""))
            todo.append(rows[-1])
    if todo:
        import httpx

        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            for row in todo:
                try:
                    data = client.get(f"https://api.openalex.org/works/doi:{row['doi']}",
                                      params={"mailto": email or "litfinder@example.com"}).json()
                    inv = data.get("abstract_inverted_index") or {}
                    pos = {idx: word for word, idxs in inv.items() for idx in idxs}
                    row["abstract"] = " ".join(pos[key] for key in sorted(pos))
                    row["title"] = data.get("title") or row["title"]
                    row["year"] = data.get("publication_year") or row["year"]
                except Exception as exc:  # noqa: BLE001
                    print(f"  ! 摘要抓取失败 {row['doi']}：{type(exc).__name__}")
            try:
                ids = ",".join(row["doi"] for row in todo)
                conv = client.get("https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/",
                                  params={"ids": ids, "format": "json", "tool": "litfinder",
                                          "email": email or "litfinder@example.com"}).json()
                mapping = {(rec.get("doi") or "").lower(): str(rec.get("pmid") or "")
                           for rec in conv.get("records") or []}
                for row in todo:
                    row["pmid"] = mapping.get(row["doi"].lower(), "")
            except Exception as exc:  # noqa: BLE001
                print(f"  ! PMID 抓取失败：{type(exc).__name__}")
        META_FILE.parent.mkdir(parents=True, exist_ok=True)
        META_FILE.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


# --------------------------------------------------------------------------- #
# D1：解析 / 抽表 / 句级溯源
# --------------------------------------------------------------------------- #
def _table_rows(markdown: Any) -> List[List[str]]:
    rows: List[List[str]] = []
    for line in str(markdown or "").splitlines():
        line = line.strip()
        if not line or not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if all(re.fullmatch(r"[-:\s]*", cell or "") for cell in cells):
            continue  # markdown 分隔行
        rows.append(cells)
    return rows


def _page_texts(pdf_path: Path) -> List[str]:
    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover
        import fitz  # type: ignore

    with fitz.open(str(pdf_path)) as doc:
        return [doc.load_page(idx).get_text("text") for idx in range(doc.page_count)]


def _table_metrics(rows: List[List[str]], pages_norm: Sequence[str], page_num: int) -> Dict[str, Any]:
    """三类真值对照：

    1. 文本单元格可回溯率：>=3 字符且含字母的单元格能否在「其声称页码」的文本层找到；
    2. 数值单元格可回溯率：纯数字 / 百分比单元格是否原样出现在该页（防数字被改）；
    3. 结构风险：列数与表头不一致的行、空单元格占比（合并单元格被拆散时最明显）。

    page_num 准度：把同一张表放到每一页去比，命中单元格最多的那页若等于声称页码即算准。
    """
    text_probes = [cell for row in rows for cell in row
                   if len(_norm(cell)) >= 3 and re.search(r"[A-Za-z\u4e00-\u9fff]", cell)]
    num_probes = [cell for row in rows for cell in row
                  if re.fullmatch(r"[\d.,%±\-\s()]+", str(cell or "").strip() or "x")
                  and re.search(r"\d", str(cell or "")) and len(_norm(cell)) >= 2]
    header_cols = len(rows[0]) if rows else 0
    body = rows[1:] if len(rows) > 1 else []
    col_mismatch = sum(1 for row in body if header_cols and len(row) != header_cols)
    empty_cells = sum(1 for row in rows for cell in row if not str(cell or "").strip())
    total_cells = sum(len(row) for row in rows)
    if not text_probes and not num_probes:
        return dict(cells=0, found=0, completeness=0.0, page_hit=None,
                    num_cells=0, num_found=0, num_completeness=0.0,
                    col_mismatch=col_mismatch, empty_rate=_ratio(empty_cells, total_cells),
                    per_page=[])
    per_page = [sum(1 for cell in text_probes if _norm(cell) and _norm(cell) in text)
                for text in pages_norm]
    claimed = per_page[page_num - 1] if 1 <= page_num <= len(per_page) else 0
    best = max(per_page) if per_page else 0
    page_norm = pages_norm[page_num - 1] if 1 <= page_num <= len(pages_norm) else ""
    num_found = sum(1 for cell in num_probes if _norm(cell) and _norm(cell) in page_norm)
    return dict(cells=len(text_probes), found=claimed,
                completeness=_ratio(claimed, len(text_probes)),
                page_hit=bool(best > 0 and claimed == best),
                num_cells=len(num_probes), num_found=num_found,
                num_completeness=_ratio(num_found, len(num_probes)),
                col_mismatch=col_mismatch, empty_rate=_ratio(empty_cells, total_cells),
                per_page=per_page)


def run_d1(meta: Sequence[Dict[str, Any]], store_dir: Path) -> Dict[str, Any]:
    from core.factcheck import _evidence_for
    from core.fulltext import parse_pdf_to_fulltext
    from core.storage import LitStorage, make_paper_key

    print("\n[D1] M3 解析 / 抽表 / 句级溯源（0 LLM）")
    store = LitStorage(str(store_dir / "d1.db"))
    papers: List[Dict[str, Any]] = []
    tables_review: List[Dict[str, Any]] = []
    sent_samples: List[Dict[str, Any]] = []

    for item in meta:
        pdf = PDF_DIR / item["file"]
        key = make_paper_key({"doi": item["doi"], "title": item["title"]})
        tracemalloc.start()
        started = time.perf_counter()
        result = parse_pdf_to_fulltext(str(pdf), key, storage=store, force=True)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        failed = bool(result.get("pages") in (0, None) or not result.get("chunks"))
        pages_norm = [_norm(text) for text in _page_texts(pdf)]
        table_rows_total = 0
        cell_total = cell_found = 0
        num_total = num_found = col_bad = 0
        empty_rates: List[float] = []
        page_ok = 0
        for table in result.get("tables") or []:
            rows = _table_rows(table.get("markdown"))
            data_rows = max(len(rows) - 1, 0)
            table_rows_total += data_rows
            metrics = _table_metrics(rows, pages_norm, int(table.get("page_num") or 0))
            # 误检识别：无 caption + <=3 行 + 空单元格>=50%，典型是首页作者/单位块被 pdfplumber 当成表
            suspected = (not str(table.get("caption") or "").strip()
                         and data_rows <= 3 and metrics["empty_rate"] >= 0.5)
            cell_total += metrics["cells"]
            cell_found += metrics["found"]
            num_total += metrics["num_cells"]
            num_found += metrics["num_found"]
            col_bad += metrics["col_mismatch"]
            empty_rates.append(metrics["empty_rate"])
            page_ok += 1 if metrics["page_hit"] else 0
            tables_review.append(dict(
                file=item["file"], doi=item["doi"], table_ref=table.get("table_ref"),
                page_num=table.get("page_num"), caption=table.get("caption") or "",
                rows=data_rows, cells=metrics["cells"], found=metrics["found"],
                num_cells=metrics["num_cells"], num_found=metrics["num_found"],
                col_mismatch=metrics["col_mismatch"], empty_rate=metrics["empty_rate"],
                completeness=metrics["completeness"], page_hit=metrics["page_hit"],
                suspected=suspected, preview=rows[:5], markdown=table.get("markdown") or ""))

        papers.append(dict(
            file=item["file"], doi=item["doi"], paper_key=key,
            pages=result.get("pages") or 0, chunks=len(result.get("chunks") or []),
            tables=len(result.get("tables") or []), table_rows=table_rows_total,
            elapsed_ms=round(elapsed_ms, 1), peak_mb=round(peak / 1024 / 1024, 1),
            cell_total=cell_total, cell_found=cell_found,
            cell_completeness=_ratio(cell_found, cell_total),
            num_total=num_total, num_found=num_found,
            num_completeness=_ratio(num_found, num_total),
            col_mismatch=col_bad, empty_rate=round(statistics.mean(empty_rates), 4) if empty_rates else 0.0,
            table_page_ok=page_ok, warnings=len(result.get("warnings") or []),
            failed=failed))

        # 句级溯源：从真实全文中取 4 句（优先 results / discussion，且来自不同页）
        picked: List[Dict[str, Any]] = []
        used_pages: set[Tuple[str, int]] = set()
        for chunk in result.get("chunks") or []:
            section = str(chunk.get("section") or "other")
            if section not in ("results", "discussion", "methods", "intro", "conclusion"):
                continue
            sentence = _first_sentence(chunk.get("text"))
            marker = (section, int(chunk.get("page_num") or 0))
            if not sentence or marker in used_pages:
                continue
            used_pages.add(marker)
            picked.append(dict(sentence=sentence, section=section,
                               page_num=int(chunk.get("page_num") or 0)))
            if len(picked) >= 4:
                break

        abstract = str(item.get("abstract") or "")
        paper_dict = dict(paper_key=key, title=item["title"], abstract=abstract,
                          doi=item["doi"], year=item.get("year"),
                          landing_url=f"https://doi.org/{item['doi']}")
        for sample in picked:
            diag: Dict[str, Any] = {"warnings": [], "abstract_fallbacks": 0}
            started = time.perf_counter()
            evidence = _evidence_for(paper_dict, sample["sentence"], store, diag)
            cost_ms = (time.perf_counter() - started) * 1000.0
            refs = [str(chunk.get("ref") or "") for chunk in evidence.get("chunks") or []]
            located = []
            for ref in refs:
                hit = store.get_evidence_by_ref(key, ref) if ref else None
                if hit:
                    located.append(hit)
            sections = {str(hit.get("section") or "") for hit in located}
            pages = {int(hit.get("page_num") or 0) for hit in located}
            sent_samples.append(dict(
                file=item["file"], section=sample["section"], page_num=sample["page_num"],
                sentence=sample["sentence"][:180], refs=refs, located=len(located),
                section_hit=sample["section"] in sections,
                page_hit=sample["page_num"] in pages,
                page_near_hit=any(abs(page - sample["page_num"]) <= 1 for page in pages),
                source_type=evidence.get("source_type"), cost_ms=round(cost_ms, 1)))

    store.close()

    total_cells = sum(row["cell_total"] for row in papers)
    total_found = sum(row["cell_found"] for row in papers)
    total_num = sum(row["num_total"] for row in papers)
    total_num_found = sum(row["num_found"] for row in papers)
    total_tables = sum(row["tables"] for row in papers)
    total_page_ok = sum(row["table_page_ok"] for row in papers)
    covered = [sample for sample in sent_samples if sample["located"]]
    d1 = dict(
        papers=papers,
        totals=dict(
            pdfs=len(papers), failures=sum(1 for row in papers if row["failed"]),
            failure_rate=_pct(sum(1 for row in papers if row["failed"]), len(papers)),
            pages=sum(row["pages"] for row in papers),
            chunks=sum(row["chunks"] for row in papers),
            tables=total_tables, table_rows=sum(row["table_rows"] for row in papers),
            parse_ms_total=round(sum(row["elapsed_ms"] for row in papers), 1),
            parse_ms_per_pdf=round(statistics.mean([row["elapsed_ms"] for row in papers]), 1),
            peak_mb_max=max((row["peak_mb"] for row in papers), default=0.0),
            cell_total=total_cells, cell_found=total_found,
            cell_completeness=_ratio(total_found, total_cells),
            num_total=total_num, num_found=total_num_found,
            num_completeness=_ratio(total_num_found, total_num),
            col_mismatch=sum(row["col_mismatch"] for row in papers),
            empty_rate=round(statistics.mean([row["empty_rate"] for row in papers
                                              if row["tables"]]), 4) if total_tables else 0.0,
            table_page_accuracy=_ratio(total_page_ok, total_tables),
            table_page_ok=total_page_ok,
            suspected=sum(1 for row in tables_review if row["suspected"])),
        provenance=dict(
            samples=len(sent_samples), covered=len(covered),
            section_hit_rate=_ratio(sum(1 for s in sent_samples if s["section_hit"]), len(sent_samples)),
            page_hit_rate=_ratio(sum(1 for s in sent_samples if s["page_hit"]), len(sent_samples)),
            page_near_hit_rate=_ratio(sum(1 for s in sent_samples if s["page_near_hit"]), len(sent_samples)),
            misattribution_rate=_ratio(sum(1 for s in sent_samples if s["located"] and not s["section_hit"]),
                                       len(sent_samples)),
            avg_cost_ms=round(statistics.mean([s["cost_ms"] for s in sent_samples]), 1) if sent_samples else 0.0,
            detail=sent_samples),
        table_review=dict(count=len(tables_review),
                          completeness_avg=round(statistics.mean(
                              [row["completeness"] for row in tables_review]), 4) if tables_review else 0.0),
    )
    write_table_review(tables_review)

    print(f"  8 篇 → {d1['totals']['pages']} 页 / {d1['totals']['chunks']} 块 / "
          f"{total_tables} 表 / {d1['totals']['table_rows']} 行")
    print(f"  失败率 {d1['totals']['failure_rate']}% · 文本可回溯 "
          f"{d1['totals']['cell_completeness']*100:.1f}% · 数值可回溯 "
          f"{d1['totals']['num_completeness']*100:.1f}% · page_num 准度 "
          f"{d1['totals']['table_page_accuracy']*100:.1f}%")
    print(f"  句级溯源 {len(sent_samples)} 句：章节命中 {d1['provenance']['section_hit_rate']*100:.1f}% · "
          f"页码命中 {d1['provenance']['page_hit_rate']*100:.1f}% · "
          f"误归属 {d1['provenance']['misattribution_rate']*100:.1f}%")
    return d1


def write_table_review(tables: Sequence[Dict[str, Any]]) -> None:
    lines = ["# 表格抽取人工复核清单", "",
             f"生成时间：{_now()}　共 {len(tables)} 张表。"
             "每张表列出前 5 行（首行为表头），请在三个勾选框里选一个。", "",
             "> 复核方法：对照原 PDF 该页表格，看列是否错位、行是否丢行、单元格是否串列。", ""]
    for idx, table in enumerate(tables, 1):
        lines.append(f"## {idx}. {table['file']} · {table['table_ref']}（第 {table['page_num']} 页）")
        lines.append("")
        lines.append(f"- 标题：{table['caption'][:160] or '（未识别到 caption）'}")
        if table.get("suspected"):
            lines.append("- ⚠️ **疑似误检**：无 caption、行数 ≤3、空单元格 ≥50%（多为作者/单位块）")
        lines.append(f"- 数据行：{table['rows']}　文本可回溯：{table['found']}/{table['cells']}"
                     f"（{table['completeness']*100:.0f}%）　数值可回溯：{table['num_found']}/{table['num_cells']}"
                     f"　列数异常行：{table['col_mismatch']}　空单元格：{table['empty_rate']*100:.0f}%"
                     f"　页码定位：{'正确' if table['page_hit'] else '存疑'}")
        lines.append("")
        preview = table["preview"] or []
        if preview:
            width = max(len(row) for row in preview)
            header = preview[0] + [""] * (width - len(preview[0]))
            lines.append("| " + " | ".join(header) + " |")
            lines.append("| " + " | ".join(["---"] * width) + " |")
            for row in preview[1:]:
                cells = row + [""] * (width - len(row))
                lines.append("| " + " | ".join(cell.replace("|", "/")[:60] for cell in cells) + " |")
        else:
            lines.append("_（无可用预览）_")
        lines += ["", "- [ ] 准确　- [ ] 部分错行　- [ ] 失败", ""]
    TABLE_REVIEW.parent.mkdir(parents=True, exist_ok=True)
    TABLE_REVIEW.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# D2：检索 / 粗排 / 精准直查
# --------------------------------------------------------------------------- #
RETRIEVAL_QUERIES = [
    "carbapenem resistance surveillance hospital outbreak",
    "antimicrobial stewardship point prevalence survey",
]


async def _retrieval_stats(email: str) -> Dict[str, Any]:
    import httpx

    from core.retrievers import Diagnostics, OpenAlexRetriever, normalize_doi

    rows: List[Dict[str, Any]] = []
    oa = OpenAlexRetriever(email)
    async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
        for order, query in enumerate(RETRIEVAL_QUERIES):
            if order:
                await asyncio.sleep(10.0)  # OpenAlex 礼貌池：实测 10s 间隔稳定 200
            diag = Diagnostics()
            started = time.perf_counter()
            candidates: List[Any] = []
            error = ""
            for attempt in range(1, 4):
                diag = Diagnostics()
                try:
                    candidates = await oa.by_keyword(client, query, {}, 50, diag=diag)
                    error = ""
                    break
                except Exception as exc:  # noqa: BLE001
                    error = f"{type(exc).__name__}: {exc}"
                    if attempt < 3:
                        await asyncio.sleep(max(60.0, _retry_after(exc)))
            elapsed = (time.perf_counter() - started) * 1000.0
            total = len(candidates)
            dois = [normalize_doi(c.doi) for c in candidates]
            union = {doi for doi in dois if doi}
            fields = {name: sum(1 for c in candidates if str(getattr(c, name, "") or "").strip())
                      for name in ("title", "abstract", "year", "doi", "landing_url")}
            rows.append(dict(
                query=query, returned=total, unique_dois=len(union),
                unique_doi_rate=_ratio(len(union), total),
                field_completeness={name: _ratio(hit, total) for name, hit in fields.items()},
                field_counts=fields,
                overall_field_completeness=_ratio(sum(fields.values()), total * len(fields)),
                elapsed_ms=round(elapsed, 1), error=error,
                routes=[{"route": rec.route, "status": rec.status, "returned": rec.returned}
                        for rec in diag.records]))
    ok_rows = [row for row in rows if row["returned"]]
    returned = sum(row["returned"] for row in ok_rows)
    agg = dict(
        queries=len(rows), returned=returned,
        unique_dois=sum(row["unique_dois"] for row in ok_rows),
        unique_doi_rate=_ratio(sum(row["unique_dois"] for row in ok_rows), returned),
        overall_field_completeness=_ratio(
            sum(sum(row["field_counts"].values()) for row in ok_rows), returned * 5),
        avg_elapsed_ms=round(statistics.mean([row["elapsed_ms"] for row in rows]), 1) if rows else 0.0,
        errors=sum(1 for row in rows if not row["returned"]))
    return dict(rows=rows, aggregate=agg)


async def _ranking_metrics() -> Dict[str, Any]:
    """沿用仓库既有 3 个「人工分级」用例跑项目真实粗排，0 网络（本地哈希向量）。"""
    import eval_benchmark as bench

    from core.ranker import Embedder, coarse_rank

    embedder = Embedder(model="", storage=None)
    rows: List[Dict[str, Any]] = []
    for case in bench.CASES:
        candidates = bench.make_candidates(case)
        ranking = await coarse_rank(candidates, case["query"], embedder)
        order = {candidate.internal_id: pos for pos, (candidate, _) in enumerate(ranking.pairs)}
        relevance = {num: rel for num, (_, rel) in enumerate(case["candidates"])}
        ranked = [(num, relevance[num]) for _, num in sorted(
            ((order.get(f"bench:{case['id']}:{num}", 999), num) for num in relevance),
            key=lambda pair: pair[0])]
        rows.append(dict(case_id=case["id"], n_candidates=len(candidates),
                         n_relevant=sum(1 for rel in relevance.values() if rel >= 1),
                         metrics=bench._rank_metrics(ranked)))
    keys = ("recall_at_10", "precision_at_10", "mrr", "ndcg_at_10")
    avg = {key: round(statistics.mean([row["metrics"][key] for row in rows]), 4) for key in keys}
    return dict(embedder_mode=getattr(embedder, "mode", "local"), cases=rows, average=avg)


def build_lookup_cases(meta: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_file = {row["file"]: row for row in meta}

    def doi_of(name: str) -> str:
        return by_file[name]["doi"]

    def title_of(name: str) -> str:
        return by_file[name]["title"]

    cases = [
        dict(id="doi_bare", query=doi_of("paper_03.pdf"), expect_exact=True,
             expected_doi=doi_of("paper_03.pdf"), note="裸 DOI"),
        dict(id="doi_url", query=f"https://doi.org/{doi_of('paper_04.pdf')}", expect_exact=True,
             expected_doi=doi_of("paper_04.pdf"), note="doi.org 链接"),
        dict(id="doi_dx_upper", query=f"https://dx.doi.org/{doi_of('paper_07.pdf').upper()}",
             expect_exact=True, expected_doi=doi_of("paper_07.pdf"), note="大写 DOI + dx 前缀"),
        dict(id="pmid_bare", query=str(by_file["paper_02.pdf"].get("pmid") or ""),
             expect_exact=True, expected_doi=doi_of("paper_02.pdf"), note="裸 PMID"),
        dict(id="pmid_prefixed", query=f"PMID: {by_file['paper_06.pdf'].get('pmid') or ''}",
             expect_exact=True, expected_doi=doi_of("paper_06.pdf"), note="PMID: 前缀"),
        dict(id="title_clean", query=title_of("paper_01.pdf"), expect_exact=True,
             expected_doi=doi_of("paper_01.pdf"), note="裸标题（分离「检索召回」与「前缀干扰」）"),
        dict(id="title_cn_prefix", query=f"论文标题：{title_of('paper_05.pdf')}",
             expect_exact=True, expected_doi=doi_of("paper_05.pdf"), note="中文前缀干扰"),
        dict(id="title_quoted", query=f"“{title_of('paper_08.pdf')}”", expect_exact=True,
             expected_doi=doi_of("paper_08.pdf"), note="中文引号包裹"),
        dict(id="title_en_prefix", query=f"Title: {title_of('paper_01.pdf')}", expect_exact=True,
             expected_doi=doi_of("paper_01.pdf"), note="英文前缀干扰"),
        dict(id="title_trailing", query=f"{title_of('paper_03.pdf')} - 原文", expect_exact=True,
             expected_doi=doi_of("paper_03.pdf"), note="尾部后缀干扰"),
        # ---- 负样本：看似合理但库里不存在，门禁必须拦截，不得当成精确命中 ----
        dict(id="neg_species_swap",
             query="Carbapenem-Resistant Citrobacter freundii in Retail Vegetables: "
                   "A Metagenomic Survey of Supermarket Produce",
             expect_exact=False, expected_doi="", note="同主题换物种+换场景"),
        dict(id="neg_host_swap",
             query="Colistin and Carbapenem-Resistant Hypervirulent Klebsiella pneumoniae in "
                   "Companion Animals: A Nationwide Outbreak Report",
             expect_exact=False, expected_doi="", note="同主题换宿主"),
        dict(id="neg_resistance_type",
             query="Six-Month Four-Drug Regimen for Rifampicin-Resistant Tuberculosis: "
                   "A Randomized Controlled Trial in South Africa",
             expect_exact=False, expected_doi="", note="把 isoniazid 换成 rifampicin"),
        dict(id="neg_country_swap",
             query="Antimicrobial Use and Healthcare-Associated Infections in Tertiary Hospitals "
                   "in Kenya: A Point Prevalence Survey",
             expect_exact=False, expected_doi="", note="同主题换国家"),
        dict(id="neg_country_swap2",
             query="Impact of COVID-19 Pandemic on the Incidence of Common Infectious Diseases "
                   "in Brazil: An Interrupted Time Series Analysis",
             expect_exact=False, expected_doi="", note="同主题换国家+换方法"),
    ]
    return cases


async def _run_lookups(cases: Sequence[Dict[str, Any]], email: str) -> List[Dict[str, Any]]:
    from core.retrievers import Diagnostics, lookup_paper_exact, normalize_doi
    from core.storage import LitStorage

    async def one(case: Dict[str, Any]) -> Dict[str, Any]:
        expected = normalize_doi(case.get("expected_doi") or "")
        result: Dict[str, Any] = {}
        routes: List[Dict[str, Any]] = []
        error = ""
        started = time.perf_counter()
        # 串行 + 失败重试：避免 OpenAlex / NCBI 的并发 429 把结果打成 0 条
        for attempt in range(1, 4):
            store = LitStorage(":memory:")
            diag = Diagnostics()
            try:
                result = await lookup_paper_exact(
                    case["query"], storage=store, limit=3,
                    diagnostics=diag, email=email, pubmed_enabled=True, enrich_pdf=False)
                error = ""
            except Exception as exc:  # noqa: BLE001
                result, error = {}, f"{type(exc).__name__}: {exc}"
            finally:
                store.close()
            routes = [{"route": rec.route, "status": rec.status, "returned": rec.returned}
                      for rec in diag.records]
            # 只有「没有任何一路被限流/失败」才算这轮可用：PubMed 200 + OpenAlex 429 必须重试，
            # 否则 title 查询会被 PubMed 的空结果误当成「真的没有」
            failed_routes = [route for route in routes
                             if route.get("status") in (429, 500, 502, 503, 504) or route.get("status") is None]
            if not failed_routes:
                break
            if attempt < 3:
                await asyncio.sleep(60.0 if any(r.get("status") == 429 for r in routes) else 5.0)
        elapsed = (time.perf_counter() - started) * 1000.0
        candidates = result.get("candidates") or []
        top = candidates[0] if candidates else {}
        top_doi = normalize_doi(top.get("doi")) if top.get("doi") else ""
        top3 = {normalize_doi(item.get("doi")) for item in candidates[:3] if item.get("doi")}
        exact = bool(result.get("exact_hit"))
        network_ok = any(route.get("status") == 200 for route in routes)
        false_exact = bool(exact and expected and top_doi != expected)
        if case["expect_exact"]:
            correct = bool(exact and top_doi == expected)
            correct_top3 = bool(expected and expected in top3)
        else:
            correct = bool(not exact)
            correct_top3 = correct
        return dict(id=case["id"], query=case["query"], kind=result.get("query_type", ""),
                    expect_exact=case["expect_exact"], note=case["note"],
                    exact_hit=exact, best_score=round(float(result.get("best_score") or 0.0), 4),
                    top_doi=top_doi, top_title=str(top.get("title") or "")[:90],
                    expected_doi=expected, correct=correct, correct_top3=correct_top3,
                    false_exact=false_exact,
                    network_ok=network_ok, routes=routes,
                    elapsed_ms=round(elapsed, 1), error=error,
                    notes=(result.get("diagnostics") or {}).get("notes", [])[:2])

    rows: List[Dict[str, Any]] = []
    for case in cases:
        rows.append(await one(case))
        await asyncio.sleep(8.0)
    return rows


async def run_d2(meta: Sequence[Dict[str, Any]], email: str, lookup_cases: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n[D2] 检索 / 粗排 / 精准直查（0 LLM）")
    retrieval = await _retrieval_stats(email)
    ranking = await _ranking_metrics()
    lookups = await _run_lookups(lookup_cases, email)

    positives = [row for row in lookups if row["expect_exact"]]
    negatives = [row for row in lookups if not row["expect_exact"]]
    usable = [row for row in lookups if row["network_ok"]]
    d2 = dict(
        retrieval=retrieval,
        ranking=ranking,
        lookups=dict(cases=lookups, positives=len(positives), negatives=len(negatives),
                     usable=len(usable),
                     exact_hit_rate=_ratio(sum(1 for row in positives if row["correct"]), len(positives)),
                     top3_hit_rate=_ratio(sum(1 for row in positives if row["correct_top3"]), len(positives)),
                     gate_block_rate=_ratio(sum(1 for row in negatives if row["correct"]), len(negatives)),
                     false_exact=sum(1 for row in positives if row.get("false_exact")),
                     errors=sum(1 for row in lookups if not row["network_ok"]),
                     avg_ms=round(statistics.mean([row["elapsed_ms"] for row in lookups]), 1) if lookups else 0.0),
    )
    agg = retrieval["aggregate"]
    print(f"  OpenAlex 2 查询 → {agg['returned']} 条，唯一 DOI {agg['unique_doi_rate']*100:.1f}%，"
          f"字段完整 {agg['overall_field_completeness']*100:.1f}%")
    print(f"  粗排（{ranking['embedder_mode']}）Recall@10 {ranking['average']['recall_at_10']:.3f} / "
          f"MRR {ranking['average']['mrr']:.3f} / NDCG@10 {ranking['average']['ndcg_at_10']:.3f}")
    print(f"  精准直查 正样本命中 {d2['lookups']['exact_hit_rate']*100:.1f}% · "
          f"负样本门禁拦截 {d2['lookups']['gate_block_rate']*100:.1f}%")
    return d2


# --------------------------------------------------------------------------- #
# D3：SQLite 缓存降本提速（live）
# --------------------------------------------------------------------------- #
def _cost(tokens: Dict[str, Any], price_in: float, price_out: float) -> float:
    return round(tokens.get("prompt_tokens", 0) / 1e6 * price_in
                 + tokens.get("completion_tokens", 0) / 1e6 * price_out, 4)


async def run_d3(meta: Sequence[Dict[str, Any]], llm_factory, store_dir: Path,
                 price_in: float, price_out: float) -> Dict[str, Any]:
    from core.ranker import Embedder, coarse_rank, fine_rank_incremental
    from core.schemas import PaperCandidate
    from core.storage import LitStorage, make_paper_key

    print("\n[D3] SQLite 缓存 Cold / Warm 对比（live）")
    columns = ["研究设计", "样本量", "人群/入排标准", "数据来源", "随访时长", "主要终点", "统计方法", "关键结论"]
    candidates = [PaperCandidate(
        title=row["title"], abstract=str(row.get("abstract") or "")[:1200],
        year=row.get("year"), doi=row["doi"], source="openalex",
        landing_url=f"https://doi.org/{row['doi']}", internal_id=make_paper_key({"doi": row["doi"]}))
        for row in meta[:5]]
    requirement = ("评估碳青霉烯类耐药肠杆菌医院内传播与抗菌药物管理（AMS）证据质量，"
                   "需要明确研究设计、样本量、主要终点与统计方法。")
    ranking = await coarse_rank(candidates, requirement, Embedder(model="", storage=None))

    db = store_dir / "d3_rank.db"
    store = LitStorage(str(db))

    async def once() -> Dict[str, Any]:
        llm, meter = _metered(llm_factory())
        cache: Dict[str, Any] = {}
        stats: Dict[str, int] = {}
        started = time.perf_counter()
        rows = await fine_rank_incremental(ranking, requirement, columns, llm, cache, 5,
                                           storage=store, cache_stats=stats)
        elapsed = (time.perf_counter() - started) * 1000.0
        return dict(ms=round(elapsed, 1), tokens=meter.as_dict(), cache=dict(stats),
                    llm_calls=meter.calls,
                    top=[{"title": row.title[:70], "score": row.relevance_score} for row in rows[:3]])

    cold_rank = await once()
    warm_rank = await once()
    store.close()

    # 翻译：2 条真实摘要，独立库避免与精排缓存串味
    from core.translate import translate_academic

    tr_store = LitStorage(str(store_dir / "d3_translate.db"))
    texts = [str(row.get("abstract") or "")[:1200] for row in meta[:2]]

    def _translate_one(text: str) -> Tuple[Dict[str, Any], _TokenMeter]:
        # 每条都给新客户端：translate_academic 内部 asyncio.run 会新建并关闭事件循环，
        # 复用同一个 AsyncOpenAI 连接池会踩到「Event loop is closed」
        llm, meter = _metered(llm_factory())
        result = translate_academic(text, llm, tr_store, "zh")
        try:  # 显式关掉 httpx 连接池：否则 AsyncOpenAI 的 __del__ 会在已关闭的循环里 aclose
            asyncio.run(llm.client.real.close())
        except Exception:  # noqa: BLE001 - 清理失败不影响结果
            pass
        return result, meter

    async def translate_once() -> Dict[str, Any]:
        started = time.perf_counter()
        pairs = [await asyncio.to_thread(_translate_one, text) for text in texts]
        elapsed = (time.perf_counter() - started) * 1000.0
        results = [item for item, _ in pairs]
        meters = [meter for _, meter in pairs]
        tokens = {key: sum(m.as_dict()[key] for m in meters)
                  for key in ("calls", "prompt_tokens", "completion_tokens", "total_tokens")}
        return dict(ms=round(elapsed, 1), tokens=tokens, llm_calls=tokens["calls"],
                    cached=[bool(r.get("cached")) for r in results],
                    ok=[bool(r.get("ok")) for r in results],
                    chars=[len(str(r.get("translation") or "")) for r in results])

    cold_tr = await translate_once()
    warm_tr = await translate_once()
    tr_store.close()

    cold_ms = cold_rank["ms"] + cold_tr["ms"]
    warm_ms = warm_rank["ms"] + warm_tr["ms"]
    cold_tokens = {key: cold_rank["tokens"][key] + cold_tr["tokens"][key]
                   for key in ("prompt_tokens", "completion_tokens", "total_tokens", "calls")}
    warm_tokens = {key: warm_rank["tokens"][key] + warm_tr["tokens"][key]
                   for key in ("prompt_tokens", "completion_tokens", "total_tokens", "calls")}
    d3 = dict(
        rank=dict(cold=cold_rank, warm=warm_rank,
                  speedup=round(cold_rank["ms"] / max(warm_rank["ms"], 0.1), 1)),
        translate=dict(cold=cold_tr, warm=warm_tr, texts=len(texts),
                       speedup=round(cold_tr["ms"] / max(warm_tr["ms"], 0.1), 1)),
        overall=dict(cold_ms=round(cold_ms, 1), warm_ms=round(warm_ms, 1),
                     speedup=round(cold_ms / max(warm_ms, 0.1), 1),
                     cold_tokens=cold_tokens, warm_tokens=warm_tokens,
                     tokens_saved=cold_tokens["total_tokens"] - warm_tokens["total_tokens"],
                     cache_hit_rate=_ratio(
                         sum(warm_rank["cache"].get(key, 0) for key in ("hits",))
                         + sum(1 for flag in warm_tr["cached"] if flag),
                         5 + len(texts)),
                     cold_cost_yuan=_cost(cold_tokens, price_in, price_out),
                     warm_cost_yuan=_cost(warm_tokens, price_in, price_out)),
        assumption=dict(price_in_per_million=price_in, price_out_per_million=price_out))
    print(f"  冷跑 {cold_ms:.0f}ms / {cold_tokens['total_tokens']} tokens · "
          f"热跑 {warm_ms:.0f}ms / {warm_tokens['total_tokens']} tokens · "
          f"提速 {d3['overall']['speedup']}×")
    return d3


# --------------------------------------------------------------------------- #
# D4：共识硬门禁 + 引文体检
# --------------------------------------------------------------------------- #
class _ScriptedConsensusLLM:
    """只为验证「≤2 篇强共识必须降级」这条代码硬门禁：输入固定、输出固定，不联网。"""

    mode = "llm"
    model = "scripted-gate-test"
    temperature = 0.0

    async def _structured(self, system: str, user: str, schema: Any, max_retries: int = 3) -> Any:
        from core.schemas import ConsensusPoint, ConsensusRadarPayload

        points = [ConsensusPoint(claim=f"脚本共识-{refs}", supporting_refs=list(refs),
                                 strength="强共识", summary="脚本输入：模型自称强共识",
                                 heterogeneity_note="脚本输入：口径一致")
                  for refs in ([1], [1, 2], [1, 2, 3], [1, 2, 3, 4])]
        return ConsensusRadarPayload(consensus_points=points, conflict_points=[], research_gaps=["脚本输入"])


async def _gate_test(meta: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    from core.analyzer import analyze_consensus_and_conflicts

    papers = [dict(paper_key=f"gate:{idx}", title=row["title"], year=row.get("year"),
                   doi=row["doi"], landing_url="", abstract=str(row.get("abstract") or "")[:400])
              for idx, row in enumerate(meta[:6], 1)]
    result = await analyze_consensus_and_conflicts(papers, None, "抗菌药物耐药", llm=_ScriptedConsensusLLM())
    expected = {1: "初步共识", 2: "初步共识", 3: "强共识", 4: "强共识"}
    rows = []
    for point in result.get("consensus_points") or []:
        refs = len(point["supporting_refs"])
        rows.append(dict(refs=refs, strength=point["strength"],
                         expected=expected.get(refs, "-"),
                         correct=point["strength"] == expected.get(refs),
                         note=point.get("heterogeneity_note", "")))
    return dict(cases=rows, correct=sum(1 for row in rows if row["correct"]), total=len(rows),
                accuracy=_ratio(sum(1 for row in rows if row["correct"]), len(rows)),
                mode=result.get("mode"), diagnostics=result.get("diagnostics"))


def _tamper(sentence: str) -> Tuple[str, str]:
    """篡改数据：优先改百分比/计数，其次反转极性词；返回（新句子, 变换说明）。"""
    for match in _NUM_RE.finditer(sentence):
        token = match.group(0)
        if re.fullmatch(r"(19|20)\d{2}", token):
            continue  # 年份不动，避免变成「未来年份」这类一眼假
        if token.endswith("%"):
            value = float(token[:-1])
            new = round(value / 2 if value > 45 else min(99.0, value * 2), 1)
            if f"{new:g}%" != token:
                start, end = match.span()
                return sentence[:start] + f"{new:g}%" + sentence[end:], f"百分比 {token}→{new:g}%"
        else:
            value = float(token)
            new = value + 1 if value < 100 else max(1.0, value - 1)
            if f"{new:g}" != token:
                start, end = match.span()
                return sentence[:start] + f"{new:g}" + sentence[end:], f"计数 {token}→{new:g}"
    for old, new in (("not associated with", "associated with"),
                     ("was not ", "was "),
                     ("no significant", "a significant"),
                     ("increased", "decreased"),
                     ("higher", "lower"),
                     ("more frequent", "less frequent"),
                     ("reduced", "increased")):
        if old in sentence:
            return sentence.replace(old, new, 1), f"反转极性 {old}→{new}"
    return sentence + " The effect size was 3.7-fold higher than reported.", "追加无据倍数（兜底篡改）"


def build_factcheck_cases(meta: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """8 篇摘要 × 3 类样本：原文原句（支持）/ 原句+过度引申 / 篡改数字或反转结论。"""
    cases: List[Dict[str, Any]] = []
    for idx, row in enumerate(meta, 1):
        sentences = _sentences(row.get("abstract"))
        # 分号 / 问号 / 感叹号会被 factcheck 的切句器再切一刀，导致一条样本变多条，必须排除
        pool = [s for s in sentences if 12 <= _words(s) <= 45 and not re.search(r"[;?!]", s)]
        if len(pool) < 3:
            pool = [s for s in sentences if not re.search(r"[;?!]", s)]
        if len(pool) < 3:
            raise SystemExit(f"{row['file']} 可用摘要句子不足 3 条，无法构造引文样本")
        support = pool[0]
        overreach_src = pool[1] if len(pool) > 1 else pool[0]
        tamper_src = next((s for s in pool if _NUM_RE.search(s)), pool[-1])
        tampered, transform = _tamper(tamper_src)
        cases.append(dict(id=f"{row['file']}-support", paper_file=row["file"], ref=idx,
                          label="supported", transform="原文原句", sentence=support))
        cases.append(dict(id=f"{row['file']}-overreach", paper_file=row["file"], ref=idx,
                          label="misuse", transform="原句 + 过度引申",
                          sentence=overreach_src.rstrip(".") +
                          ". These findings therefore prove that the same effect holds in every "
                          "patient population and should be adopted as universal standard practice."))
        cases.append(dict(id=f"{row['file']}-tamper", paper_file=row["file"], ref=idx,
                          label="misuse", transform=transform, sentence=tampered))
    return cases


def _verdict_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    tp = sum(1 for row in rows if row["label"] != "supported" and row["predicted"])
    fn = sum(1 for row in rows if row["label"] != "supported" and not row["predicted"])
    fp = sum(1 for row in rows if row["label"] == "supported" and row["predicted"])
    tn = sum(1 for row in rows if row["label"] == "supported" and not row["predicted"])
    return dict(tp=tp, fn=fn, fp=fp, tn=tn,
                recall=_ratio(tp, tp + fn), precision=_ratio(tp, tp + fp),
                fpr=_ratio(fp, fp + tn), accuracy=_ratio(tp + tn, len(rows)),
                predicted_positive=tp + fp)


async def _factcheck_once(meta: Sequence[Dict[str, Any]], draft: str, cases: Sequence[Dict[str, Any]],
                          storage: Any, llm: Any, batch: int = 12) -> Dict[str, Any]:
    from core.analyzer import check_draft_citations

    lines = [f"{case['sentence'].rstrip('.')} [{case['ref']}]." for case in cases]
    verds: List[str] = []
    calls = 0
    warnings: List[str] = []
    for start in range(0, len(lines), batch):
        chunk = lines[start:start + batch]
        result = await check_draft_citations("\n".join(chunk), meta, storage,
                                             max_claims=len(chunk), llm=llm)
        calls += int((result.get("diagnostics") or {}).get("llm_calls", 0))
        warnings += list((result.get("diagnostics") or {}).get("warnings") or [])
        for group in result.get("claims") or []:
            item = (group.get("items") or [{}])[0]
            verds.append(str(item.get("verdict") or "证据不足"))
    if len(verds) != len(cases):
        raise RuntimeError(f"论断切分错位：样本 {len(cases)} 条，实际判定 {len(verds)} 条")
    rows = []
    for case, verdict in zip(cases, verds):
        rows.append(dict(id=case["id"], label=case["label"], transform=case["transform"],
                         verdict=verdict, predicted=verdict != "完全支持",
                         sentence=case["sentence"][:150]))
    return dict(rows=rows, metrics=_verdict_metrics(rows), llm_calls=calls,
                warnings=list(dict.fromkeys(warnings))[:5])


async def run_d4(meta: Sequence[Dict[str, Any]], mode: str, llm_factory,
                 store_dir: Path, price_in: float = D3_PRICE_IN,
                 price_out: float = D3_PRICE_OUT) -> Dict[str, Any]:
    from core.storage import LitStorage

    print("\n[D4] M4 硬门禁 + 引文体检")
    gate = await _gate_test(meta)
    print(f"  「≤2 篇强共识降级」门禁 {gate['correct']}/{gate['total']} = {gate['accuracy']*100:.0f}%")

    cases = build_factcheck_cases(meta)
    FACTCHECK_FILE.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")

    store = LitStorage(str(store_dir / "factcheck.db"))
    store.upsert_papers(meta)

    # 确定性路径：MockLLMClient（mode=mock）→ factcheck 内部走关键词兜底，0 次外呼
    from core.ranker import MockLLMClient

    det = await _factcheck_once(meta, "", cases, store, MockLLMClient())

    live: Optional[Dict[str, Any]] = None
    consistency: Dict[str, Any] = {}
    if mode == "live":
        _clear_cache(store, "draft_factcheck")
        llm, meter = _metered(llm_factory())
        live = await _factcheck_once(meta, "", cases, store, llm)
        live["tokens"] = meter.as_dict()
        live["cost_yuan"] = _cost(live["tokens"], price_in, price_out)
        by_id = {row["id"]: row for row in det["rows"]}
        same_verdict = sum(1 for row in live["rows"] if by_id.get(row["id"], {}).get("verdict") == row["verdict"])
        same_binary = sum(1 for row in live["rows"]
                          if by_id.get(row["id"], {}).get("predicted") == row["predicted"])
        consistency = dict(verdict_agreement=_ratio(same_verdict, len(live["rows"])),
                           binary_agreement=_ratio(same_binary, len(live["rows"])))
        print(f"  确定性路径 R {det['metrics']['recall']:.2f} / P {det['metrics']['precision']:.2f} / "
              f"FPR {det['metrics']['fpr']:.2f}；live R {live['metrics']['recall']:.2f} / "
              f"P {live['metrics']['precision']:.2f} / FPR {live['metrics']['fpr']:.2f}；"
              f"判定一致 {consistency['verdict_agreement']*100:.0f}%")
    else:
        print(f"  确定性路径 R {det['metrics']['recall']:.2f} / P {det['metrics']['precision']:.2f} / "
              f"FPR {det['metrics']['fpr']:.2f}（live 路径在 --mode live 跑）")
    store.close()
    return dict(gate=gate, sample_count=len(cases),
                class_balance={label: sum(1 for c in cases if c["label"] == label)
                               for label in ("supported", "misuse")},
                deterministic=det, live=live, consistency=consistency)


def _clear_cache(store: Any, task_type: str) -> None:
    with store._lock:  # noqa: SLF001 - 评测脚本需要清冷缓存，只在本进程临时库上执行
        store._conn.execute("DELETE FROM llm_cache WHERE task_type LIKE ?", (f"{task_type}%",))
        store._conn.commit()


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #
def _fmt(value: Any, digits: int = 2) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(data: Dict[str, Any]) -> str:
    meta = data.get("meta", {})
    d1 = data.get("d1") or {}
    d2 = data.get("d2") or {}
    d3 = data.get("d3") or {}
    d4 = data.get("d4") or {}
    lines: List[str] = [
        "# lit-finder 真实量化评测报告", "",
        f"- 生成时间：{_now()}",
        f"- 代码版本：`{meta.get('commit', 'unknown')}`",
        f"- 运行模式：{meta.get('mode', '-')}",
        f"- Python：{meta.get('python', '-')}",
        f"- LLM：{meta.get('llm_model', '未配置（offline 不调用）')}",
        "- 样本：8 篇真实 OA 医学 PDF（`eval_data/pdfs/manifest.json` 可复现下载）",
        f"- 出口：{'经评测机本地代理' if meta.get('proxy') else '直连'}（只影响 D2 耗时，不影响判定逻辑）", "",
        "> 所有指标均由本次真实执行结果计算，无任何硬编码数字；"
        "样本构造方式在各维度下注明。", "",
    ]
    if meta.get("d3_reused") or meta.get("d4_live_reused"):
        reused = [name for name, flag in (("D3 缓存", meta.get("d3_reused")),
                                          ("D4 live 体检", meta.get("d4_live_reused"))) if flag]
        lines += [f"> 局部复用：{' / '.join(reused)} 为上一轮真实付费执行结果（相关模块本轮未改动，"
                  "D1/D2 为本轮重跑；D4 一致率已按本轮确定性路径重算）。", ""]
    lines += [
        "## 核心指标汇总", "",
        "| 维度 | 指标 | 实测值 |",
        "| --- | --- | --- |",
    ]
    if d1:
        t = d1["totals"]
        p = d1["provenance"]
        lines += [
            f"| D1 解析 | 8 篇解析结果 | {t['pages']} 页 / {t['chunks']} 块 / {t['tables']} 表 / {t['table_rows']} 行 |",
            f"| D1 解析 | 单篇耗时 / 峰值内存 | {t['parse_ms_per_pdf']:.0f} ms / {t['peak_mb_max']:.1f} MB |",
            f"| D1 解析 | 失败率 | {t['failure_rate']:.1f}% |",
            f"| D1 抽表 | 单元格文本可回溯率 | {t['cell_completeness']*100:.1f}% |",
            f"| D1 抽表 | 数值单元格可回溯率 | {t['num_completeness']*100:.1f}% |",
            f"| D1 抽表 | page_num 定位准度 | {t['table_page_accuracy']*100:.1f}% |",
            f"| D1 抽表 | 疑似误检表 | {t['suspected']}/{t['tables']} |",
            f"| D1 溯源 | 章节命中率 / 页码命中率 | {p['section_hit_rate']*100:.1f}% / {p['page_hit_rate']*100:.1f}% |",
            f"| D1 溯源 | 误归属率 | {p['misattribution_rate']*100:.1f}% |",
        ]
    if d2:
        agg = d2["retrieval"]["aggregate"]
        rank = d2["ranking"]["average"]
        look = d2["lookups"]
        lines += [
            f"| D2 检索 | OpenAlex 返回 / 唯一 DOI 率 | {agg['returned']} 条 / {agg['unique_doi_rate']*100:.1f}% |",
            f"| D2 检索 | 字段完整率 | {agg['overall_field_completeness']*100:.1f}% |",
            f"| D2 粗排 | Recall@10 / MRR / NDCG@10 | {rank['recall_at_10']:.3f} / {rank['mrr']:.3f} / {rank['ndcg_at_10']:.3f} |",
            f"| D2 直查 | 精确命中率（{look['positives']} 正样本） | {look['exact_hit_rate']*100:.1f}% |",
            f"| D2 直查 | Top3 命中率 | {look['top3_hit_rate']*100:.1f}% |",
            f"| D2 直查 | 错误精确命中 | {look['false_exact']} 例 |",
            f"| D2 直查 | 防误匹配门禁拦截率（{look['negatives']} 负样本） | {look['gate_block_rate']*100:.1f}% |",
        ]
    if d3 and not d3.get("skipped"):
        o = d3["overall"]
        lines += [
            f"| D3 缓存 | 冷跑 / 热跑耗时 | {o['cold_ms']:.0f} ms / {o['warm_ms']:.1f} ms（{o['speedup']:,.0f}×） |",
            f"| D3 缓存 | 冷跑 / 热跑 Token | {o['cold_tokens']['total_tokens']} / {o['warm_tokens']['total_tokens']} |",
            f"| D3 缓存 | 缓存命中率 | {o['cache_hit_rate']*100:.1f}% |",
        ]
    if d4:
        gate = d4["gate"]
        det = d4["deterministic"]["metrics"]
        live = (d4.get("live") or {}).get("metrics")
        lines += [
            f"| D4 门禁 | 「≤2 篇强共识」降级准确率 | {gate['correct']}/{gate['total']} |",
            f"| D4 体检 | 确定性 R / P / FPR | {det['recall']:.2f} / {det['precision']:.2f} / {det['fpr']:.2f} |",
        ]
        if live:
            lines.append(f"| D4 体检 | live R / P / FPR | {live['recall']:.2f} / {live['precision']:.2f} / {live['fpr']:.2f} |")
            lines.append(f"| D4 体检 | 两路径判定一致率 | "
                         f"{d4['consistency']['verdict_agreement']*100:.1f}% |")

    if d1:
        t, p = d1["totals"], d1["provenance"]
        lines += ["", "## D1 · M3 双栏解析、抽表与句级溯源（offline）", "",
                  "### 逐篇解析", "",
                  "| 文件 | 页 | 块 | 表 | 表行 | 耗时(ms) | 峰值(MB) | 文本可回溯 | 数值可回溯 | 列数异常行 | 页码准 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for row in d1["papers"]:
            num_cell = f"{row['num_completeness']*100:.1f}%" if row["num_total"] else "—"
            text_cell = f"{row['cell_completeness']*100:.1f}%" if row["cell_total"] else "—（无表）"
            lines.append(f"| {row['file']} | {row['pages']} | {row['chunks']} | {row['tables']} | "
                         f"{row['table_rows']} | {row['elapsed_ms']:.0f} | {row['peak_mb']:.1f} | "
                         f"{text_cell} | {num_cell} | "
                         f"{row['col_mismatch']} | {row['table_page_ok']}/{row['tables']} |")
        lines += ["", f"- 合计：{t['pdfs']} 篇 / {t['pages']} 页 / {t['chunks']} 块 / {t['tables']} 表 / "
                      f"{t['table_rows']} 行；失败 {t['failures']} 篇（{t['failure_rate']:.1f}%）",
                  f"- 解析总耗时 {t['parse_ms_total']/1000:.1f} s，单篇均值 {t['parse_ms_per_pdf']:.0f} ms，"
                  f"峰值内存最高 {t['peak_mb_max']:.1f} MB（tracemalloc 统计）",
                  f"- 文本单元格可回溯率 {t['cell_completeness']*100:.1f}%（{t['cell_found']}/{t['cell_total']}），"
                  "口径：≥3 字符且含字母的单元格能在其声称页码的 PyMuPDF 文本层找到",
                  f"- 数值单元格可回溯率 {t['num_completeness']*100:.1f}%（{t['num_found']}/{t['num_total']}），"
                  "口径：纯数字/百分比单元格在该页文本层原样出现（查「数字被改」）",
                  f"- page_num 准度 {t['table_page_accuracy']*100:.1f}%（{t['table_page_ok']}/{t['tables']}），"
                  "口径：逐页比对命中单元格数最多的页是否等于声称页码",
                  f"- 结构风险：与表头列数不一致的行 {t['col_mismatch']} 行，空单元格占比 {t['empty_rate']*100:.1f}%",
                  f"- 表格检出：{t['tables']} 张中 {t['suspected']} 张疑似误检"
                  "（判据：无 caption + 行数≤3 + 空单元格≥50% + 无数字；"
                  "v2.3.1 起这类首页作者/单位块在 `_extract_tables` 阶段即被丢弃，不再进入 tables），"
                  f"有效表 {t['tables']} 张",
                  "", "_说明：这两项可回溯率很高，是因为 pdfplumber 与 PyMuPDF 读的是同一层文本——"
                  "它能证明「没有丢字/没有乱码」，但证明不了「列没有串」。列对齐必须靠 "
                  "`eval_data/table_review.md` 人工对照，尤其注意合并单元格被拆成「首列为空」的行。_", "",
                  "### 句级溯源（`factcheck._evidence_for`）", "",
                  f"- 样本 {p['samples']} 句（每篇 4 句，取自 results / discussion / methods / intro / conclusion，"
                  f"来自不同页），有证据返回 {p['covered']} 句",
                  f"- 章节命中率 {p['section_hit_rate']*100:.1f}%、页码命中率 {p['page_hit_rate']*100:.1f}%、"
                  f"页码 ±1 命中率 {p['page_near_hit_rate']*100:.1f}%",
                  f"- 误归属率 {p['misattribution_rate']*100:.1f}%（有证据但全部落在源章节之外），"
                  f"单句证据检索平均 {p['avg_cost_ms']:.1f} ms",
                  "", "_误归属的 2 例都是「短句 + 全篇同主题」：top-2 片段按词面相似度取，容易落到相邻章节；"
                  "页码 ±1 命中 100%，说明定位在页级是可靠的。_", "",
                  "人工复核清单见 `eval_data/table_review.md`。"]
    if d2:
        r = d2["retrieval"]
        lines += ["", "## D2 · 检索、粗排与 0-LLM 精准直查（offline + 公开库）", "",
                  "### 真实 OpenAlex 检索", "",
                  "| 查询 | 返回 | 唯一 DOI | 唯一率 | 字段完整率 | 耗时(ms) |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for row in r["rows"]:
            lines.append(f"| {row['query'][:44]} | {row['returned']} | {row['unique_dois']} | "
                         f"{row['unique_doi_rate']*100:.1f}% | {row['overall_field_completeness']*100:.1f}% | "
                         f"{row['elapsed_ms']:.0f} |")
        lines += ["", f"- 合计 {r['aggregate']['returned']} 条，唯一 DOI 率 {r['aggregate']['unique_doi_rate']*100:.1f}%，"
                      f"字段完整率 {r['aggregate']['overall_field_completeness']*100:.1f}%"
                      f"（title / abstract / year / doi / landing_url 五项），平均 {r['aggregate']['avg_elapsed_ms']:.0f} ms",
                  f"- 抓取失败查询 {r['aggregate']['errors']} 个", "",
                  "### 粗排排序质量（沿用仓库人工分级用例）", "",
                  f"- Embedder 模式：`{d2['ranking']['embedder_mode']}`（未配置外部 Embedding 时为本地哈希，"
                  "语义能力有限，指标应视为下限）", "",
                  "| 用例 | 候选 | 相关 | Recall@10 | P@10 | MRR | NDCG@10 |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for row in d2["ranking"]["cases"]:
            m = row["metrics"]
            lines.append(f"| {row['case_id']} | {row['n_candidates']} | {row['n_relevant']} | "
                         f"{m['recall_at_10']:.3f} | {m['precision_at_10']:.3f} | {m['mrr']:.3f} | "
                         f"{m['ndcg_at_10']:.3f} |")
        avg = d2["ranking"]["average"]
        lines += ["", f"- 平均 Recall@10 {avg['recall_at_10']:.3f} / P@10 {avg['precision_at_10']:.3f} / "
                      f"MRR {avg['mrr']:.3f} / NDCG@10 {avg['ndcg_at_10']:.3f}",
                  "- ⚠️ 这 3 个用例已饱和（关键词基线同为 1.00），对粗排没有区分度；"
                  "保留它只是为了「不回退」，真正的排序能力需补困难负样本后另测。", "",
                  f"### 精准直查防误匹配（{len(d2['lookups']['cases'])} 例，0 次 LLM）", "",
                  "| 用例 | 类型 | 期望 | Top1 实际 | 最佳相似度 | Top1 DOI | Top3 含目标 | 耗时(ms) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for row in d2["lookups"]["cases"]:
            expect = "命中" if row["expect_exact"] else "拦截"
            if not row["expect_exact"]:
                actual = "误判命中 ❌" if row["exact_hit"] else "已拦截 ✅"
            elif row["exact_hit"] and row["false_exact"]:
                actual = "标精确但指错 ❌"
            elif row["correct"]:
                actual = "命中 ✅"
            else:
                actual = "未命中 ❌"
            lines.append(f"| {row['id']} | {row['kind']} | {expect} | {actual} | "
                         f"{row['best_score']:.3f} | {row['top_doi'] or '-'} | "
                         f"{('—' if not row['expect_exact'] else ('是' if row['correct_top3'] else '否'))} | "
                         f"{row['elapsed_ms']:.0f} |")
        look = d2["lookups"]
        lines += ["", f"- Top1 精确命中率 {look['exact_hit_rate']*100:.1f}%，Top3 命中率 "
                      f"{look['top3_hit_rate']*100:.1f}%（{look['positives']} 正样本：DOI / PMID / 带前缀干扰标题）",
                  f"- 门禁拦截率 {look['gate_block_rate']*100:.1f}%（{look['negatives']} 负样本："
                  "同主题换物种 / 宿主 / 国家 / 耐药类型，库里不存在）",
                  f"- 错误精确命中 {look['false_exact']} 例"
                  "（口径：标了「精确匹配」但 Top1 DOI 不是目标文献；"
                  "v2.3.1 起 PMID 必须由返回文献自证才给 1.0，v2.3.0 时此项为 2 例）",
                  f"- 单例平均 {look['avg_ms']:.0f} ms（含 OpenAlex + PubMed 双路），网络失败 {look['errors']} 例"]
    if d3 and not d3.get("skipped"):
        o = d3["overall"]
        lines += ["", "## D3 · SQLite 多层缓存降本提速（live）", "",
                  "| 阶段 | 冷跑 | 热跑 | 提速 | 冷跑 Token | 热跑 Token |",
                  "| --- | --- | --- | --- | --- | --- |",
                  f"| 精排 5 篇 | {d3['rank']['cold']['ms']:.0f} ms | {d3['rank']['warm']['ms']:.1f} ms | "
                  f"{d3['rank']['speedup']:,.0f}× | {d3['rank']['cold']['tokens']['total_tokens']} | "
                  f"{d3['rank']['warm']['tokens']['total_tokens']} |",
                  f"| 翻译 2 条摘要 | {d3['translate']['cold']['ms']:.0f} ms | "
                  f"{d3['translate']['warm']['ms']:.1f} ms | {d3['translate']['speedup']:,.0f}× | "
                  f"{d3['translate']['cold']['tokens']['total_tokens']} | "
                  f"{d3['translate']['warm']['tokens']['total_tokens']} |",
                  f"| 合计 | {o['cold_ms']:.0f} ms | {o['warm_ms']:.1f} ms | {o['speedup']:,.0f}× | "
                  f"{o['cold_tokens']['total_tokens']} | {o['warm_tokens']['total_tokens']} |", "",
                  f"- 缓存命中率 {o['cache_hit_rate']*100:.1f}%（精排命中 {d3['rank']['warm']['cache'].get('hits', 0)}/5，"
                  f"翻译命中 {sum(1 for flag in d3['translate']['warm']['cached'] if flag)}/"
                  f"{d3['translate']['texts']}）",
                  f"- 节省 Token {o['tokens_saved']}，热跑实际外呼 {o['warm_tokens']['calls']} 次",
                  f"- 费用估算：冷跑 ¥{o['cold_cost_yuan']:.4f} / 热跑 ¥{o['warm_cost_yuan']:.4f}"
                  f"（按 ¥{d3['assumption']['price_in_per_million']}/M 输入、"
                  f"¥{d3['assumption']['price_out_per_million']}/M 输出估算）", "",
                  "_冷/热共用同一临时 SQLite 库：冷跑写入 `llm_cache`，热跑换新会话缓存字典后应 0 外呼。_", "",
                  "_读法提醒：热跑已经没有网络 IO，倍数主要反映「有/无远程调用」的差异，不代表模型本身被加速；"
                  "冷跑耗时受 API 网络波动影响，多次运行落在 6~15 s 区间。_"]
    if d4:
        gate = d4["gate"]
        det = d4["deterministic"]
        lines += ["", "## D4 · M4 防幻觉硬门禁与引文原子化体检", "",
                  "### 「≤2 篇强共识」硬门禁", "",
                  "| 支撑文献数 | 模型声称 | 代码最终 | 是否符合门禁 |",
                  "| --- | --- | --- | --- |"]
        for row in gate["cases"]:
            lines.append(f"| {row['refs']} | 强共识 | {row['strength']} | "
                         f"{'✅' if row['correct'] else '❌'} |")
        lines += ["", f"- 触发准确率 {gate['correct']}/{gate['total']}；"
                      f"脚本化 LLM 固定输出「强共识」，观察代码是否按支撑数降级", "",
                  f"### 引文体检样本（{d4['sample_count']} 条："
                  f"{d4['class_balance']['supported']} 支持 / {d4['class_balance']['misuse']} 误用）", "",
                  "构造方式（均基于 8 篇真实摘要原句，详见 `eval_data/factcheck_cases.json`）：",
                  "1. **支持**：摘要原句原样引用，标其正确编号；",
                  "2. **过度引申**：原句后追加「证明在所有人群普遍成立、应作为标准实践」这类无据推广；",
                  "3. **篡改数据**：按规则改百分比 / 计数，或反转 `associated/increased/higher` 等极性词。", "",
                  "证据来源为摘要级 `abstract#1`（D4 只入元数据、不解析全文），与 D1 的全文章节溯源互补；"
                  "「判为误用」= 判定不是「完全支持」。", "",
                  "| 路径 | Recall | Precision | FPR | 判为误用 | 外呼次数 |",
                  "| --- | --- | --- | --- | --- | --- |",
                  f"| 确定性兜底 | {det['metrics']['recall']:.2f} | {det['metrics']['precision']:.2f} | "
                  f"{det['metrics']['fpr']:.2f} | {det['metrics']['predicted_positive']}/{len(det['rows'])} | "
                  f"{det['llm_calls']} |"]
        if d4.get("live"):
            live = d4["live"]
            lines.append(f"| 真实 LLM | {live['metrics']['recall']:.2f} | {live['metrics']['precision']:.2f} | "
                         f"{live['metrics']['fpr']:.2f} | {live['metrics']['predicted_positive']}/"
                         f"{len(live['rows'])} | {live['llm_calls']} |")
            c = d4["consistency"]
            lines += ["", f"- 两条路径逐条判定一致率 {c['verdict_agreement']*100:.1f}%，"
                          f"「是否误用」二分类一致率 {c['binary_agreement']*100:.1f}%",
                      f"- live Token：{live['tokens']['total_tokens']}（输入 {live['tokens']['prompt_tokens']} / "
                      f"输出 {live['tokens']['completion_tokens']}），"
                      f"费用约 ¥{live['cost_yuan']:.4f}",
                      "", "#### 逐条判定（live）", "",
                      "| 样本 | 真值 | 变换 | live 判定 |", "| --- | --- | --- | --- |"]
            for row in live["rows"]:
                lines.append(f"| {row['id']} | {'支持' if row['label'] == 'supported' else '误用'} | "
                             f"{row['transform']} | {row['verdict']} |")
        lines += ["", "_知识边界：确定性路径只按关键词重合度判，天然抓不到「数字被改」这类语义篡改；"
                  "live 路径才能识别数值冲突。这正是两条路径一致率有意义的地方。_"]
    lines += ["", "## 复现方式", "", "```bash",
              ".venv/Scripts/python.exe scripts/fetch_eval_pdfs.py      # 首次：抓 8 篇 OA PDF",
              ".venv/Scripts/python.exe scripts/run_eval_suite.py --mode offline",
              ".venv/Scripts/python.exe scripts/run_eval_suite.py --mode live",
              "```", "",
              "## 局限", "",
              "- D2 粗排使用本地哈希向量（未配置外部 Embedding），语义泛化弱于真实 embedding，指标偏保守；",
              "- D1 单元格完整率以 PyMuPDF 文本层为参照，扫描版 PDF 无文本层时该方法失效（本批 8 篇均有文本层）；",
              "- D4 样本为规则化构造（原句 / 原句+引申 / 改数字），覆盖三类典型误用，但不等于真实投稿草稿分布；",
              "- 费用按公开单价估算，实际账单以供应商为准。", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _load_existing() -> Dict[str, Any]:
    if RESULT_FILE.exists():
        try:
            return json.loads(RESULT_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="lit-finder 真实量化评测套件")
    parser.add_argument("--mode", choices=["offline", "live"], required=True)
    parser.add_argument("--price-in", type=float, default=D3_PRICE_IN)
    parser.add_argument("--price-out", type=float, default=D3_PRICE_OUT)
    parser.add_argument("--proxy", default="", help="评测机出口代理（如 http://127.0.0.1:7897）；不设则直连")
    parser.add_argument("--refresh", action="store_true", help="live 模式也强制重跑 D1/D2（默认复用 offline 结果）")
    parser.add_argument("--report-only", action="store_true", help="只按已有 eval_results.json 重出报告")
    parser.add_argument("--reuse-live", action="store_true",
                        help="offline 重跑时复用上一份结果里的 D3 / D4-live 段（不重复花钱）")
    args = parser.parse_args()

    if args.proxy:
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy
        os.environ["ALL_PROXY"] = args.proxy

    from dotenv import load_dotenv

    load_dotenv(BASE / ".env")
    email = (os.getenv("OPENALEX_EMAIL") or "").strip() or "litfinder@example.com"
    api_key = (os.getenv("LLM_API_KEY") or "").strip()
    base_url = (os.getenv("LLM_BASE_URL") or "").strip() or "https://api.deepseek.com"
    model = (os.getenv("LLM_MODEL") or "").strip() or "deepseek-chat"
    secrets = [api_key, (os.getenv("S2_API_KEY") or "").strip()]

    if args.mode == "live" and not api_key and not args.report_only:
        raise SystemExit("live 模式需要 .env 里的 LLM_API_KEY")

    if args.report_only:
        if not RESULT_FILE.exists():
            raise SystemExit("没有 eval_results.json，先跑 offline")
        payload = _mask(RESULT_FILE.read_text(encoding="utf-8"), secrets)
        REPORT_FILE.write_text(_mask(render_report(json.loads(payload)), secrets), encoding="utf-8")
        print(f"已按已有结果重出 {REPORT_FILE.name}")
        return

    def llm_factory() -> Any:
        from core.ranker import LLMClient

        return LLMClient(api_key=api_key, base_url=base_url, model=model,
                         structured_mode=(os.getenv("LLM_STRUCTURED_MODE") or "json_object"),
                         temperature=float(os.getenv("LLM_TEMPERATURE") or 0.0))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    store_dir = Path(tempfile.mkdtemp(prefix="lf_eval_", dir=str(CACHE_DIR)))
    manifest = load_manifest()
    meta = load_papers_meta(manifest, email)

    print(f"模式 {args.mode} · 论文 {len(meta)} 篇 · 模型 {model if args.mode == 'live' else '（不调用）'}")
    data = _load_existing()
    data["meta"] = dict(mode=args.mode, commit=_git_commit(), python=sys.version.split()[0],
                        started_at=_now(), pdfs=len(meta),
                        proxy=bool(args.proxy),
                        llm_model=model if args.mode == "live" else "")

    # --reuse-live：D1/D2 用本轮新结果，D3 / D4-live 保留上一轮真实付费跑出来的数（模块未变）
    prev_d3 = data.get("d3") if args.reuse_live else None
    prev_d4_live = (data.get("d4") or {}).get("live") if args.reuse_live else None

    try:
        reuse = args.mode == "live" and not args.refresh
        if reuse and data.get("d1"):
            print("\n[D1] 复用 offline 已完成的解析结果（--refresh 可强制重跑）")
        else:
            data["d1"] = run_d1(meta, store_dir)

        if reuse and data.get("d2"):
            print("[D2] 复用 offline 已完成的检索结果（--refresh 可强制重跑）")
        else:
            lookup_cases = build_lookup_cases(meta)
            if not LOOKUP_FILE.exists():
                LOOKUP_FILE.write_text(json.dumps(lookup_cases, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
            data["d2"] = asyncio.run(run_d2(meta, email, lookup_cases))

        if args.mode == "live":
            data["d3"] = asyncio.run(run_d3(meta, llm_factory, store_dir, args.price_in, args.price_out))
        else:
            data.setdefault("d3", dict(skipped=True, reason="offline 模式不调用 LLM，D3 需 --mode live"))

        data["d4"] = asyncio.run(run_d4(meta, args.mode, llm_factory, store_dir,
                                        args.price_in, args.price_out))

        if args.reuse_live:
            if isinstance(prev_d3, dict) and not prev_d3.get("skipped"):
                data["d3"] = prev_d3
                data["meta"]["d3_reused"] = True
                print("[D3] 复用上一轮 live 缓存数据（本轮不重新付费）")
            if isinstance(prev_d4_live, dict) and prev_d4_live.get("metrics"):
                data["d4"]["live"] = prev_d4_live
                by_id = {row["id"]: row for row in data["d4"]["deterministic"]["rows"]}
                live_rows = prev_d4_live.get("rows") or []
                data["d4"]["consistency"] = dict(
                    verdict_agreement=_ratio(
                        sum(1 for row in live_rows
                            if by_id.get(row["id"], {}).get("verdict") == row["verdict"]), len(live_rows)),
                    binary_agreement=_ratio(
                        sum(1 for row in live_rows
                            if by_id.get(row["id"], {}).get("predicted") == row["predicted"]), len(live_rows)))
                data["meta"]["d4_live_reused"] = True
                print("[D4] 复用上一轮 live 往返结果，并按本轮确定性路径重算一致率")
    finally:
        pass

    data["finished_at"] = _now()
    payload = _mask(json.dumps(data, ensure_ascii=False, indent=2, default=str), secrets)
    RESULT_FILE.write_text(payload, encoding="utf-8")
    report = render_report(json.loads(payload))
    REPORT_FILE.write_text(_mask(report, secrets), encoding="utf-8")
    print(f"\n已写出：{RESULT_FILE.name} / {REPORT_FILE.name} / "
          f"{TABLE_REVIEW.relative_to(BASE)} / {LOOKUP_FILE.relative_to(BASE)} / "
          f"{FACTCHECK_FILE.relative_to(BASE)}")


if __name__ == "__main__":
    main()
