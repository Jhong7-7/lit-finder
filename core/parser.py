"""文档解析层：把上传的 PDF / TXT / MD 变成「种子身份」+「干净正文」。

不依赖 Streamlit 与 LLM，可被 CLI / 单元测试直接调用。

双轨解析：
- 轨道 A（身份反查）：扫描前 2 页文本与 PDF 元数据，正则提取 DOI；未命中则给出
  疑似标题，交给 retrievers.py 反查 OpenAlex 拿标准元数据。
- 轨道 B（正文去噪）：抽取全文后切掉末尾 References / Bibliography / 参考文献
  章节，只保留前部核心正文，截断到 MAX_TEXT_CHARS 以内。

扫描版 PDF（有效字符 < 200）标记 is_scanned=True，由 UI 拦截，不继续调 LLM。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# 正文截断上限：够 LLM 提炼锚点，又不至于撑爆上下文
MAX_TEXT_CHARS = 8000
# 少于这个有效字符数视为无文本层（扫描件）
MIN_TEXT_CHARS = 200
# 只扫前 2 页找 DOI（避免把参考文献里引用的 DOI 误当成种子）
HEAD_PAGES = 2
# 解析页数上限，避免超大 PDF 拖死交互
MAX_PAGES = 60

SUPPORTED_SUFFIXES = (".pdf", ".txt", ".md")

# 按需求给的正则：10.\d{4,9}/[^\s"<>]+（这里把点转义以保证只匹配真 DOI）
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+")

# DOI 常见的包裹/尾随标点
_LEAD_CHARS = "([<{【（"
_TRAIL_CHARS = ".,;:!?)]}>'\"”’»、。，；】）"

# 参考文献章节标题（单独成行，允许前置编号）
REF_HEADING_RE = re.compile(
    r"(?im)^[ \t]*(?:\d{1,2}[.)]?[ \t]*)?"
    r"(references|bibliography|literature cited|works cited|reference list|参考文献|參考文獻)"
    r"[ \t]*(?:and notes|& notes)?[ \t]*:?[ \t]*$"
)

_SECTION_WORDS = {
    "abstract", "introduction", "background", "methods", "method", "results",
    "discussion", "conclusion", "conclusions", "keywords", "acknowledgements",
    "acknowledgments", "摘要", "引言", "前言", "方法", "结果", "讨论", "结论", "关键词",
}


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class ParsedDocument:
    """一次解析的结果。全部字段都可安全序列化，便于 st.cache_data 缓存。"""

    filename: str
    kind: str = "text"  # pdf / text
    raw_chars: int = 0
    effective_chars: int = 0  # 去掉空白后的字符数
    clean_text: str = ""
    doi: Optional[str] = None
    title: str = ""
    is_scanned: bool = False
    has_text_layer: bool = True
    page_count: int = 0
    references_cut: bool = False
    warnings: List[str] = field(default_factory=list)
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and not self.is_scanned and bool(self.clean_text.strip())

    @property
    def usable_as_seed(self) -> bool:
        """能否作为「引用网络」的线上种子（需要 DOI 或可反查的标题）。"""
        return bool(self.doi or self.title)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "kind": self.kind,
            "raw_chars": self.raw_chars,
            "effective_chars": self.effective_chars,
            "clean_text": self.clean_text,
            "doi": self.doi,
            "title": self.title,
            "is_scanned": self.is_scanned,
            "has_text_layer": self.has_text_layer,
            "page_count": self.page_count,
            "references_cut": self.references_cut,
            "warnings": list(self.warnings),
            "error": self.error,
        }

    def status_line(self) -> str:
        """给 UI 用的一行解析状态（纯字符串，便于单测断言）。"""
        if self.error:
            return f"解析失败：{self.error}"
        head = "PDF" if self.kind == "pdf" else self.filename.rsplit(".", 1)[-1].upper()
        if self.page_count:
            head += f" · {self.page_count} 页"
        parts = [
            head,
            f"原文 {self.raw_chars} 字 / 去除空白 {self.effective_chars} 字",
            f"正文保留 {len(self.clean_text)} 字"
            + ("（已切掉参考文献）" if self.references_cut else ""),
        ]
        if self.is_scanned:
            parts.append("无文本层：扫描件")
        elif self.doi:
            parts.append(f"DOI {self.doi} → 已启用引文网络")
        elif self.title:
            parts.append("未命中 DOI → 用标题反查，引文网络可能跳过")
        else:
            parts.append("未命中 DOI / 标题 → 跳过引文网络，关键词配额翻倍")
        return " · ".join(parts)


# --------------------------------------------------------------------------- #
# 轨道 A：DOI 与标题
# --------------------------------------------------------------------------- #
def extract_doi(text: Optional[str]) -> Optional[str]:
    """从任意文本里抽第一个合法 DOI，并清洗包裹字符与尾随标点。

    覆盖 "doi:10.x/y"、"https://doi.org/10.x/y"、"（10.x/y）"、"10.x/y." 等写法。
    """
    if not text:
        return None
    for match in DOI_RE.finditer(str(text)):
        cand = match.group(0).lstrip(_LEAD_CHARS)
        # 反复剥掉尾随标点（"10.1/abc)." 需要剥两次）
        while cand and cand[-1] in _TRAIL_CHARS:
            cand = cand[:-1]
        cand = cand.rstrip()
        if re.fullmatch(r"10\.\d{4,9}/\S{2,}", cand):
            return cand
    return None


def _clean_line(line: str) -> str:
    s = (line or "").strip()
    s = re.sub(r"^#{1,6}\s*", "", s)  # markdown 标题
    s = re.sub(r"^[-*+•]\s+", "", s)  # 列表符号
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _plausible_title(line: str) -> bool:
    s = _clean_line(line)
    if not (12 <= len(s) <= 300):
        return False
    low = s.lower()
    if low.startswith(("doi", "http", "www.", "arxiv", "issn", "vol.", "received", "accepted")):
        return False
    if re.fullmatch(r"[\d\W]+", s):
        return False
    if low.strip(" :.") in _SECTION_WORDS:
        return False
    letters = sum(1 for ch in s if ch.isalpha())
    return letters / max(len(s), 1) >= 0.5


_SUSPICIOUS_META = ("microsoft", "untitled", ".doc", ".pdf", ".tex", ".dvi", "latex", "printer")


def _meta_title_ok(meta_title: str, filename: str) -> bool:
    """PDF 元数据标题常是文件名或 "Microsoft Word - xxx.docx"，不可直接信。"""
    if not _plausible_title(meta_title):
        return False
    low = _clean_line(meta_title).lower()
    if any(token in low for token in _SUSPICIOUS_META):
        return False
    stem = re.sub(r"\.(pdf|txt|md)$", "", filename or "", flags=re.IGNORECASE).lower().strip()
    return not (stem and low == stem)


def guess_title(text: str, meta_title: str = "", filename: str = "") -> str:
    """优先可用的 PDF 元数据标题，其次首页第一条像标题的行，最后退回文件名。"""
    if _meta_title_ok(meta_title, filename):
        return _clean_line(meta_title)
    lines = [_clean_line(l) for l in (text or "")[:3000].split("\n")]
    for line in lines[:10]:
        if _plausible_title(line):
            return line
    stem = re.sub(r"\.(pdf|txt|md)$", "", filename or "", flags=re.IGNORECASE)
    return _clean_line(stem)


# --------------------------------------------------------------------------- #
# 轨道 B：正文去噪
# --------------------------------------------------------------------------- #
def strip_references(text: str) -> str:
    """切掉末尾的 References / Bibliography / 参考文献 章节。

    只认「单独成行」的标题，避免正文里 "see the References section" 这类误伤；
    取最后一个位置足够靠后的匹配（防止目录页抢先命中）。
    """
    if not text:
        return ""
    matches = list(REF_HEADING_RE.finditer(text))
    if not matches:
        return text
    total = len(text)
    cut: Optional[int] = None
    for match in reversed(matches):
        if match.start() >= total * 0.15:
            cut = match.start()
            break
    if cut is None:
        return text
    return text[:cut].rstrip()


def _normalize(text: str) -> str:
    s = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    s = "".join(ch if (ch in "\n\t" or ch >= " ") else " " for ch in s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return "\n".join(line.strip() for line in s.split("\n")).strip()


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "big5", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# 解析入口
# --------------------------------------------------------------------------- #
def _fill_pdf(doc: ParsedDocument, data: bytes) -> None:
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24 的推荐导入名
    except ImportError:  # pragma: no cover - 老版本只有 fitz
        try:
            import fitz
        except ImportError as exc:
            raise RuntimeError("未安装 pymupdf，请先执行 pip install -r requirements.txt") from exc

    pdf = fitz.open(stream=data, filetype="pdf")
    try:
        if getattr(pdf, "needs_pass", False):
            doc.error = "PDF 已加密，请先解密后再上传"
            doc.has_text_layer = False
            return
        doc.page_count = int(getattr(pdf, "page_count", 0) or 0)
        meta = dict(getattr(pdf, "metadata", None) or {})
        head_parts: List[str] = []
        all_parts: List[str] = []
        for index in range(min(doc.page_count, MAX_PAGES)):
            text = pdf.load_page(index).get_text("text") or ""
            all_parts.append(text)
            if index < HEAD_PAGES:
                head_parts.append(text)
    finally:
        pdf.close()

    head = "\n".join(head_parts)
    full = "\n".join(all_parts)
    doc.raw_chars = len(full)
    doc.effective_chars = len(re.sub(r"\s+", "", full))
    doc.has_text_layer = doc.effective_chars >= MIN_TEXT_CHARS
    if not doc.has_text_layer:
        doc.is_scanned = True
        doc.warnings.append("PDF 无文本层（扫描件），无法提取正文")
        return

    meta_text = " ".join(str(v) for v in meta.values() if v)
    doc.doi = extract_doi(head) or extract_doi(meta_text)
    doc.title = guess_title(head or full, str(meta.get("title") or ""), doc.filename)
    _fill_body(doc, full)


def _fill_text(doc: ParsedDocument, data: bytes) -> None:
    text = _decode(data)
    doc.raw_chars = len(text)
    doc.effective_chars = len(re.sub(r"\s+", "", text))
    doc.has_text_layer = doc.effective_chars > 0
    if doc.effective_chars < MIN_TEXT_CHARS:
        doc.warnings.append(f"文本仅 {doc.effective_chars} 个有效字符，可能不是完整文献")
    doc.doi = extract_doi(text)
    doc.title = guess_title(text, "", doc.filename)
    _fill_body(doc, text)


def _fill_body(doc: ParsedDocument, full: str) -> None:
    body = strip_references(full)
    doc.references_cut = len(body) < len(full)
    clean = _normalize(body)
    if len(clean) > MAX_TEXT_CHARS:
        clean = clean[:MAX_TEXT_CHARS].rstrip()
        doc.warnings.append(f"正文超过 {MAX_TEXT_CHARS} 字，已截断供 LLM 使用")
    doc.clean_text = clean
    if len(clean) < MIN_TEXT_CHARS:
        doc.warnings.append(f"正文仅 {len(clean)} 字，LLM 提炼方向特征可能不稳定")


def parse_document(data: bytes, filename: str = "uploaded") -> ParsedDocument:
    """解析上传文件。任何异常都收敛进 ParsedDocument.error，不向外抛。"""
    name = (filename or "uploaded").strip()
    is_pdf = name.lower().endswith(".pdf") or data[:5] == b"%PDF-"
    doc = ParsedDocument(filename=name, kind="pdf" if is_pdf else "text")
    if not data:
        doc.error = "文件为空（0 字节）"
        doc.has_text_layer = False
        return doc
    try:
        if is_pdf:
            _fill_pdf(doc, data)
        else:
            _fill_text(doc, data)
    except Exception as exc:  # noqa: BLE001 - 解析失败不能拖垮整个页面
        doc.error = f"{type(exc).__name__}: {exc}"
        doc.has_text_layer = False
        doc.clean_text = ""
        return doc
    return doc
