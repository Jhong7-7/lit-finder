"""确定性全文与表格解析（M3）：PyMuPDF 抽正文 + pdfplumber 还原三线表。

红线：① 严格 0 LLM，纯本地 CPU 算法，不触网做任何推断；② 远程 OA PDF 只在内存/临时文件里
存在，解析入库后必删（含失败路径）；③ 输出只留文本与坐标，URL 不写入任何切片字段；
④ 单页/单表异常只降级并记 warning，绝不把异常抛给 UI。
"""

from __future__ import annotations

import csv
import gc
import io
import os
import re
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

try:  # PyMuPDF 1.24+ 主推 import pymupdf；fitz 为兼容别名
    import pymupdf as fitz
except ImportError:  # pragma: no cover - 旧版本无 pymupdf 模块名
    import fitz  # type: ignore

SECTION_RULES: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("abstract", re.compile(r"^(?:abstract|summary|摘\s*要)\b", re.I)),
    ("intro", re.compile(r"^(?:\d+[.、\s]*)?(?:introduction|background|引\s*言|前\s*言)\b", re.I)),
    ("methods", re.compile(
        r"^(?:\d+[.、\s]*)?(?:materials? and methods?|methods?|methodology|experimental"
        r"(?: section)?|patients? and methods?|方法|材料与方法|研究方法)\b", re.I)),
    ("results", re.compile(
        r"^(?:\d+[.、\s]*)?(?:results?(?: and discussion)?|findings?|结\s*果)\b", re.I)),
    ("discussion", re.compile(r"^(?:\d+[.、\s]*)?(?:discussion|limitations?|讨\s*论)\b", re.I)),
    ("conclusion", re.compile(r"^(?:\d+[.、\s]*)?(?:conclusions?|concluding remarks|结\s*论)\b", re.I)),
)
STOP_RE = re.compile(r"^(?:\d+[.、\s]*)?(?:references?|bibliography|works cited|参考文献)\b", re.I)
CAPTION_RE = re.compile(r"(?:table|表)\s*([0-9]+[A-Za-z]?)", re.I)
_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
_SPACES = re.compile(r"[ \t\u00a0]+")
_PAGE_NO = re.compile(r"^(?:page\s*)?\d{1,4}(?:\s*/\s*\d{1,4})?$", re.I)
MIN_CHARS = 40
_UA = {"User-Agent": "lit-finder/1.0 (fulltext parser; +https://openalex.org)"}


def _clean(text: Any) -> str:
    """清洗断词连字符、缩进与不可见空白；不改动任何语义字符。"""
    raw = str(text or "").replace("\r", "")
    return _SPACES.sub(" ", _HYPHEN_BREAK.sub(r"\1\2", raw)).strip()


def _safe_unlink(path: Optional[str]) -> None:
    if not path:
        return
    try:
        os.remove(path)
    except OSError:
        pass  # 已删 / 无权限：清理失败不影响主流程


def _match_section(line: str) -> Optional[str]:
    probe = _clean(line)[:80]
    if not probe or len(probe) > 60:
        return None
    for name, pattern in SECTION_RULES:
        if pattern.match(probe):
            return name
    return None


def _is_url(source: Any) -> bool:
    text = str(source or "").strip().lower()
    return text.startswith(("http://", "https://"))


def _download_pdf(url: str, max_download_mb: int, timeout: int) -> str:
    """流式下载到临时文件；超限/超时立刻中止并删掉半成品。"""
    import httpx

    limit = max(1, int(max_download_mb)) * 1024 * 1024
    fd, path = tempfile.mkstemp(prefix="litfinder_oa_", suffix=".pdf")
    os.close(fd)
    try:
        with httpx.stream("GET", url, headers=_UA, timeout=float(timeout),
                          follow_redirects=True) as resp:
            resp.raise_for_status()
            total = 0
            with open(path, "wb") as handle:
                for piece in resp.iter_bytes(65536):
                    total += len(piece)
                    if total > limit:
                        raise ValueError(f"PDF 超过 {max_download_mb} MB 上限，已中止下载")
                    handle.write(piece)
        if total == 0:
            raise ValueError("下载得到空文件")
        return path
    except Exception:
        _safe_unlink(path)
        raise


def _header_noise(pages_blocks: List[List[Any]]) -> set:
    """跨页重复出现的短行（页码/期刊名/作者栏）视作页眉页脚，剔除。"""
    seen: Dict[str, int] = {}
    for blocks in pages_blocks:
        for *_, text, _no, _kind in blocks:
            line = _clean(str(text or "")).splitlines()
            probe = _clean(line[0]) if line else ""
            if probe and len(probe) <= 80:
                seen[probe] = seen.get(probe, 0) + 1
    threshold = max(3, len(pages_blocks) // 2)
    return {line for line, count in seen.items() if count >= threshold}


def _extract_chunks(doc: Any, warnings: List[str]) -> Tuple[List[Dict[str, Any]], int, int]:
    """逐页切段 + 章节状态机；返回 (chunks, stop_page, page_count)。

    stop_page 是首次出现 References 的页码（1 起）；表格扫描只做它之前的页。
    """
    pages_blocks: List[List[Any]] = []
    for page in doc:
        try:
            blocks = [b for b in page.get_text("blocks") if len(b) > 6 and b[6] == 0]
            pages_blocks.append(sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1))))
        except Exception as exc:  # noqa: BLE001 - 单页崩溃只降级
            warnings.append(f"第 {len(pages_blocks) + 1} 页正文抽取降级：{type(exc).__name__}")
            pages_blocks.append([])
    noise = _header_noise(pages_blocks)
    chunks: List[Dict[str, Any]] = []
    section, stop_page = "other", 0
    for page_no, blocks in enumerate(pages_blocks, 1):
        if stop_page:
            break
        para_idx = 0
        for *_, raw, _no, _kind in blocks:
            lines = [ln for ln in str(raw or "").splitlines()]
            head = _clean(lines[0]) if lines else ""
            if head and STOP_RE.match(head):
                stop_page = page_no
                break
            matched = _match_section(head)
            if matched:
                section = matched
                lines = lines[1:]  # 标题行本身不入正文
            text = _clean("\n".join(lines))
            if len(text) < MIN_CHARS or text in noise or _PAGE_NO.match(text):
                continue
            para_idx += 1
            chunks.append({"chunk_id": f"{{KEY}}::p{page_no}#{para_idx}",
                           "section": section, "page_num": page_no, "para_idx": para_idx,
                           "coord_ref": f"p{page_no}#{para_idx}", "text": text})
    return chunks, stop_page, len(pages_blocks)


def _cell(value: Any) -> str:
    return _SPACES.sub(" ", str(value or "").replace("\r", " ").replace("\n", " ")).strip()


def _to_markdown(rows: List[List[str]]) -> str:
    head, body = rows[0], rows[1:]
    width = len(head)
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def _to_csv(rows: List[List[str]]) -> str:
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# 表格清洗（v2.3.1）：伪表格过滤 + 同页多表 caption 归属
# --------------------------------------------------------------------------- #
_TABLE_ROW_CAPTION = re.compile(r"^\s*(?:table|表)\s*(\d+[a-z]?)", re.I)
_HAS_DIGIT = re.compile(r"\d")
NOISE_MAX_DATA_ROWS = 3
NOISE_MIN_EMPTY_RATIO = 0.5


def _table_stats(rows: List[List[str]]) -> Tuple[int, int, int]:
    """返回 (单元格总数, 空单元格数, 含数字单元格数)。"""
    cells = [cell for row in rows for cell in row]
    empty = sum(1 for cell in cells if not cell.strip())
    numeric = sum(1 for cell in cells if _HAS_DIGIT.search(cell))
    return len(cells), empty, numeric


def _is_noise_table(rows: List[List[str]], caption: str) -> bool:
    """首页作者/单位块常被 pdfplumber 误检成「表格」。

    判据（四条同时成立才丢，避免误杀真表）：无 caption、数据行 ≤3、
    空单元格占比 ≥50%、全表没有任何数字。
    """
    if str(caption or "").strip():
        return False
    total, empty, numeric = _table_stats(rows)
    if not total or numeric:
        return False
    return (len(rows) - 1 <= NOISE_MAX_DATA_ROWS
            and (empty / float(total)) >= NOISE_MIN_EMPTY_RATIO)


def _caption_from_first_row(rows: List[List[str]]) -> Tuple[str, List[List[str]]]:
    """首行若形如 `Table 2 Indication...`，用它当本表 caption（不再继承上一张表的 Table 1）。

    该行只有一个非空单元格时说明它是独立题注行，同时从数据行里剔除，避免污染表头。
    """
    if not rows:
        return "", rows
    first = rows[0]
    joined = " ".join(cell for cell in first if cell.strip())
    matched = _TABLE_ROW_CAPTION.match(joined)
    if not matched:
        return "", rows
    caption = f"Table {matched.group(1)}"
    filled = sum(1 for cell in first if cell.strip())
    return caption, (rows[1:] if filled <= 1 else rows)


def _extract_tables(pdf_path: str, stop_page: int,
                    warnings: List[str]) -> List[Dict[str, Any]]:
    """pdfplumber 串行扫表：只保留 ≥2 行且 ≥2 列的有效表，编号 T1、T2 …

    v2.3.1：① 无 caption + ≤3 行 + 空单元格≥50% + 无数字的作者/单位块直接丢弃；
    ② 同页多表时，首行 `Table N …` 优先于整页首个 Table 命中，避免误继承 Table 1。
    """
    tables: List[Dict[str, Any]] = []
    try:
        import pdfplumber

        with pdfplumber.open(pdf_path) as pdf:
            for page_no, page in enumerate(pdf.pages, 1):
                if stop_page and page_no >= stop_page:
                    break
                try:
                    raw_tables = page.extract_tables() or []
                    page_text = page.extract_text() or ""
                except Exception as exc:  # noqa: BLE001 - 单页失败保留正文
                    warnings.append(f"第 {page_no} 页表格解析降级：{type(exc).__name__}")
                    continue
                caption = ""
                found = CAPTION_RE.search(_clean(page_text).replace("\n", " "))
                if found:
                    caption = f"Table {found.group(1)}"
                for raw in raw_tables:
                    rows = [[_cell(c) for c in row] for row in raw or []]
                    rows = [row for row in rows if any(row)]
                    if len(rows) < 2 or max((len(r) for r in rows), default=0) < 2:
                        continue  # 碎表/单列表格对证据无用
                    row_caption, rows = _caption_from_first_row(rows)
                    table_caption = row_caption or caption
                    if len(rows) < 2 or max((len(r) for r in rows), default=0) < 2:
                        continue  # 题注行被剔除后不再成表
                    if _is_noise_table(rows, table_caption):
                        continue  # 首页作者/单位块伪表格
                    width = max(len(r) for r in rows)
                    rows = [r + [""] * (width - len(r)) for r in rows]
                    ref = f"T{len(tables) + 1}"
                    tables.append({"table_id": f"{{KEY}}::{ref}", "table_ref": ref,
                                   "page_num": page_no, "caption": table_caption,
                                   "markdown": _to_markdown(rows), "csv_text": _to_csv(rows)})
    except Exception as exc:  # noqa: BLE001 - pdfplumber 缺失/损坏时保留正文切片
        warnings.append(f"表格解析整体降级：{type(exc).__name__}: {exc}")
    finally:
        gc.collect()
    return tables


def _cloud_cap_mb(max_download_mb: int) -> int:
    """v2.0：云端模式把远程 PDF 下载硬上限收紧到 10MB（本地保持原值）。"""
    try:
        from core.cloud_guard import PDF_MAX_MB_CLOUD, is_cloud_mode

        if is_cloud_mode():
            return max(1, min(int(max_download_mb), int(PDF_MAX_MB_CLOUD)))
    except ImportError:
        pass
    return int(max_download_mb)


def parse_pdf_to_fulltext(pdf_source: Any, paper_key: str, storage: Any = None,
                          force: bool = False, max_download_mb: int = 20,
                          timeout: int = 15) -> Dict[str, Any]:
    """解析入口：本地路径 / bytes / OA PDF 链接三选一；已入库且未 force 时 0 重复解析。"""
    started = time.time()
    max_download_mb = _cloud_cap_mb(max_download_mb)
    key = str(paper_key or "").strip()
    result: Dict[str, Any] = {"paper_key": key, "chunks": [], "tables": [], "warnings": [],
                              "cached": False, "pages": 0, "source": "", "elapsed_ms": 0}
    if not key:
        result["warnings"].append("paper_key 为空，跳过解析")
        return result
    if storage is not None and not force:
        try:
            if storage.has_fulltext(key):
                result.update(cached=True, source="storage",
                              chunks=storage.get_paper_chunks(key),
                              tables=storage.get_paper_tables(key),
                              elapsed_ms=int((time.time() - started) * 1000))
                return result
        except Exception as exc:  # noqa: BLE001 - 读库异常降级为重新解析
            result["warnings"].append(f"本地全文读取降级：{type(exc).__name__}")
    path, owned = None, False
    try:
        if isinstance(pdf_source, (bytes, bytearray)):
            fd, path = tempfile.mkstemp(prefix="litfinder_upload_", suffix=".pdf")
            with os.fdopen(fd, "wb") as handle:
                handle.write(bytes(pdf_source))
            owned, source_kind = True, "bytes"
        elif _is_url(pdf_source):
            path, owned, source_kind = _download_pdf(str(pdf_source), max_download_mb, timeout), True, "url"
        else:
            path, source_kind = str(pdf_source or ""), "path"
            if not path or not os.path.isfile(path):
                raise FileNotFoundError(f"PDF 不存在或不可读：{path or '<空>'}")
        result["source"] = source_kind
        doc = fitz.open(path)
        try:
            chunks, stop_page, pages = _extract_chunks(doc, result["warnings"])
        finally:
            doc.close()
        tables = _extract_tables(path, stop_page, result["warnings"])
        for item in chunks:
            item["chunk_id"] = item["chunk_id"].replace("{KEY}", key)
        for item in tables:
            item["table_id"] = item["table_id"].replace("{KEY}", key)
        result.update(chunks=chunks, tables=tables, pages=pages)
        if storage is not None and chunks:
            try:
                counts = storage.upsert_paper_fulltext(key, chunks, tables)
                result["stored"] = counts
            except Exception as exc:  # noqa: BLE001 - 入库失败不影响本次返回
                result["warnings"].append(f"全文入库降级：{type(exc).__name__}")
    except Exception as exc:  # noqa: BLE001 - 统一收敛成 warnings，UI 不崩
        result["warnings"].append(f"PDF 解析失败：{type(exc).__name__}: {exc}")
    finally:
        if owned:
            _safe_unlink(path)  # 红线：临时 PDF 必删（成功/失败/超限都走到这里）
        gc.collect()
        result["elapsed_ms"] = int((time.time() - started) * 1000)
    return result
