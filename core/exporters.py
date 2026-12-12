"""确定性引文格式化与导出（GB/T 7714 / APA 7 / BibTeX / 大纲 Markdown）。

红线：这里只读 ResultRow / SectionPaperRow 上已经回填好的真实元数据，
纯字符串拼装，不调用 LLM，也不改写任何 URL —— 链接原样取自检索层。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

STYLE_LABELS: Dict[str, str] = {
    "gbt7714": "GB/T 7714（国标）",
    "apa": "APA（第 7 版简化）",
}
STYLE_KEYS: List[str] = list(STYLE_LABELS.keys())


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _authors(row: Any) -> List[str]:
    raw = getattr(row, "authors", None) or []
    return [_clean(a) for a in raw if _clean(a)]


def _index_of(row: Any, fallback: int) -> int:
    index = getattr(row, "global_index", 0) or 0
    try:
        index = int(index)
    except (TypeError, ValueError):
        index = 0
    return index or fallback


# --------------------------------------------------------------------------- #
# GB/T 7714-2015（简化：无卷期页码时只到年份）
# --------------------------------------------------------------------------- #
def _gbt_authors(authors: Sequence[str]) -> str:
    if not authors:
        return "佚名"
    head = list(authors[:3])
    text = ", ".join(head)
    if len(authors) > 3:
        text += ", 等"
    return text


def gbt7714_entry(row: Any, index: int) -> str:
    """[2] 作者1, 作者2, 作者3, 等. 题名[J]. 刊名, 年份. DOI: xxx."""
    title = _clean(getattr(row, "title", "")) or "题名不详"
    journal = _clean(getattr(row, "journal", ""))
    year = getattr(row, "year", None)
    year_text = str(year) if year else "出版年不详"
    tail = [part for part in (journal, year_text) if part]
    entry = f"[{index}] {_gbt_authors(_authors(row))}. {title}[J]. " + ", ".join(tail) + "."
    doi = _clean(getattr(row, "doi", ""))
    if doi:
        entry += f" DOI: {doi}."
    return entry


# --------------------------------------------------------------------------- #
# APA 7（简化：作者、年份、题名、刊名、DOI）
# --------------------------------------------------------------------------- #
def _apa_person(name: str) -> str:
    """'John R. Smith' -> 'Smith, J. R.'；单名保持原样。"""
    text = _clean(name).replace("　", " ")
    if not text:
        return ""
    tokens = [tok for tok in re.split(r"\s+", text) if tok]
    if len(tokens) == 1:
        return tokens[0]
    surname = tokens[-1]
    initials = []
    for token in tokens[:-1]:
        letters = [ch for ch in token if ch.isalpha()]
        if letters:
            initials.append(f"{letters[0].upper()}.")
    return f"{surname}, {' '.join(initials)}".strip().rstrip(",")


def _apa_authors(authors: Sequence[str]) -> str:
    people = [_apa_person(a) for a in authors if _apa_person(a)]
    if not people:
        return ""
    if len(people) == 1:
        return people[0]
    if len(people) <= 6:
        return ", ".join(people[:-1]) + f", & {people[-1]}"
    return ", ".join(people[:6]) + ", et al."


def apa_entry(row: Any, index: int) -> str:
    """[2] Smith, J., & Lee, K. (2020). Title. Journal. https://doi.org/xxx"""
    title = _clean(getattr(row, "title", "")) or "Untitled"
    year = getattr(row, "year", None)
    year_text = f"({year})" if year else "(n.d.)"
    authors = _apa_authors(_authors(row))
    if authors:
        entry = f"[{index}] {authors} {year_text}. {title}."
    else:
        # APA：无作者时以题名顶到作者位
        entry = f"[{index}] {title}. {year_text}."
    journal = _clean(getattr(row, "journal", ""))
    if journal:
        entry += f" {journal}."
    doi = _clean(getattr(row, "doi", ""))
    if doi:
        entry += f" https://doi.org/{doi}"
    return entry


def format_reference(row: Any, style: str = "gbt7714", index: int = 1) -> str:
    """按样式生成单条带序号引文。未知样式回落 GB/T 7714。"""
    if str(style).lower() in {"apa", "apa7", "apa-7"}:
        return apa_entry(row, index)
    return gbt7714_entry(row, index)


def reference_list(rows: Sequence[Any], style: str = "gbt7714", number_by_global: bool = True) -> str:
    """按序号排好的纯文本参考文献表（可直接复制进 Word）。"""
    lines: List[str] = []
    for position, row in enumerate(rows, 1):
        index = _index_of(row, position) if number_by_global else position
        lines.append(format_reference(row, style, index))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 与序号对齐的 BibTeX
# --------------------------------------------------------------------------- #
def _bib_key(row: Any, index: int) -> str:
    authors = _authors(row)
    surname = ""
    if authors:
        surname = re.sub(r"[^A-Za-z]", "", authors[0].split()[-1]) or ""
    year = _clean(getattr(row, "year", "")) or "nd"
    word = ""
    title = _clean(getattr(row, "title", ""))
    if title:
        for token in title.split():
            cleaned = re.sub(r"[^A-Za-z]", "", token)
            if len(cleaned) >= 4:
                word = cleaned[:8].lower()
                break
    return f"Ref{index:02d}{surname.capitalize() or 'Paper'}{year}{word}"


def to_bibtex_aligned(rows: Sequence[Any], style_key: str = "ref") -> str:
    """序号对齐的 .bib：key 前缀 Ref01/Ref02…，并用 note 字段记录序号。"""
    entries: List[str] = []
    for position, row in enumerate(rows, 1):
        index = _index_of(row, position)
        authors = " and ".join(_authors(row)[:10]) or "Unknown"
        fields = [
            ("author", authors),
            ("title", _clean(getattr(row, "title", ""))),
            ("journal", _clean(getattr(row, "journal", ""))),
            ("year", _clean(getattr(row, "year", ""))),
            ("doi", _clean(getattr(row, "doi", ""))),
            ("url", _clean(getattr(row, "landing_url", ""))),
            ("note", f"[{index}] {style_key}".strip()),
        ]
        pairs = [(key, value) for key, value in fields if value]
        body = ",\n".join(f"  {key} = {{{value}}}" for key, value in pairs)
        entries.append(f"@article{{{_bib_key(row, index)},\n{body}\n}}")
    return "\n\n".join(entries)


# --------------------------------------------------------------------------- #
# 带引文大纲
# --------------------------------------------------------------------------- #
def _links_line(row: Any) -> str:
    landing = _clean(getattr(row, "landing_url", ""))
    pdf = _clean(getattr(row, "oa_pdf_url", "") or "")
    parts: List[str] = []
    if landing:
        parts.append(f"[DOI 落地页]({landing})")
    if pdf:
        parts.append(f"[开放获取 PDF]({pdf})")
    return " ｜ ".join(parts)


def build_outline_markdown(
    outline_plan: Any,
    rows: Sequence[Any],
    *,
    style: str = "gbt7714",
) -> str:
    """按章节输出标题、写作要点、内嵌 [n] 标注、可用论据，文末附参考文献与链接。"""
    topic = _clean(getattr(outline_plan, "topic", "")) or "未命名主题"
    paper_type = _clean(getattr(outline_plan, "paper_type", ""))
    sections = list(getattr(outline_plan, "sections", None) or [])
    by_section: Dict[str, List[Any]] = {}
    for row in rows:
        by_section.setdefault(_clean(getattr(row, "section_id", "")), []).append(row)

    lines: List[str] = [f"# {topic}", ""]
    meta = [part for part in (f"论文类型：{paper_type}" if paper_type else "", f"文献 {len(rows)} 篇") if part]
    lines.append("> " + " ｜ ".join(meta))
    lines.append("")

    for order, section in enumerate(sections, 1):
        section_id = _clean(getattr(section, "section_id", ""))
        title = _clean(getattr(section, "title", "")) or f"第 {order} 节"
        lines.append(f"## {order}. {title}")
        lines.append("")
        points = _clean(getattr(section, "writing_points", ""))
        if points:
            lines.append(f"**写作要点**：{points}")
            lines.append("")
        if not by_section.get(section_id):
            lines.append("_本节暂未配到文献，可提高每节目标数或调整检索词后重跑。_")
            lines.append("")
            continue
        markers = "".join(f"[{_index_of(row, i)}]" for i, row in enumerate(by_section[section_id], 1))
        lines.append(f"**建议引用**：{markers}")
        lines.append("")
        for position, row in enumerate(by_section[section_id], 1):
            index = _index_of(row, position)
            year = _clean(getattr(row, "year", "")) or "年份未标注"
            role = _clean(getattr(row, "citation_role", ""))
            usage = _clean(getattr(row, "citation_usage", ""))
            title_text = _clean(getattr(row, "title", "")) or "未命名文献"
            lines.append(f"- **[{index}]** {title_text}（{year}）" + (f" · `{role}`" if role else ""))
            if usage:
                lines.append(f"  - 本节可用论据：{usage}")
            links = _links_line(row)
            if links:
                lines.append(f"  - 链接：{links}")
        lines.append("")

    lines.append("## 参考文献")
    lines.append("")
    lines.append(f"### {STYLE_LABELS.get(style, STYLE_LABELS['gbt7714'])}")
    lines.append("")
    lines.append(reference_list(rows, style) or "_（无）_")
    lines.append("")
    other = "apa" if style != "apa" else "gbt7714"
    lines.append(f"### {STYLE_LABELS[other]}")
    lines.append("")
    lines.append(reference_list(rows, other) or "_（无）_")
    lines.append("")

    lines.append("## 逐篇真实链接")
    lines.append("")
    for position, row in enumerate(rows, 1):
        index = _index_of(row, position)
        title_text = _clean(getattr(row, "title", "")) or "未命名文献"
        links = _links_line(row)
        lines.append(f"- **[{index}]** {title_text}" + (f" — {links}" if links else " — 未找到公开链接"))
    lines.append("")
    lines.append("> 链接与元数据均由检索层按 internal_id 回填，模型未参与生成或改写。")
    return "\n".join(lines)


def outline_stats(rows: Sequence[Any]) -> Dict[str, Any]:
    """给 UI 用的统计：总篇数、按节计数、有 PDF 的篇数。"""
    by_section: Dict[str, int] = {}
    pdf = 0
    for row in rows:
        sid = _clean(getattr(row, "section_id", "")) or "未分节"
        by_section[sid] = by_section.get(sid, 0) + 1
        if _clean(getattr(row, "oa_pdf_url", "")):
            pdf += 1
    return {"total": len(rows), "by_section": by_section, "pdf": pdf}


# --------------------------------------------------------------------------- #
# 引文滚雪球（M2）：诊断摘要与关联强度文案
# --------------------------------------------------------------------------- #
def snowball_caption(result: Any) -> str:
    """一行诊断摘要：种子数 / 后向 / 前向 / 请求次数 / 缓存命中 / 耗时 / LLM 0 次。"""
    diag = getattr(result, "diagnostics", None) or {}
    return (
        f"解析种子 {getattr(result, 'resolved_seeds_count', 0)} 篇 ｜ "
        f"后向 {len(getattr(result, 'backward_papers', []) or [])} 篇 ｜ "
        f"前向 {len(getattr(result, 'forward_papers', []) or [])} 篇 ｜ "
        f"OpenAlex 请求 {diag.get('openalex_requests', 0)} 次 ｜ "
        f"缓存命中 {diag.get('cache_hits', 0)} ｜ 耗时 {diag.get('elapsed_ms', 0)} ms ｜ LLM 调用 0 次"
    )


def snowball_strength(paper: Any) -> str:
    """关联强度文案：后向「被 N/M 篇种子共引」，前向「引用 N/M 篇种子」。"""
    overlap = int(getattr(paper, "overlap_count", 0) or 0)
    total = int(getattr(paper, "seed_total", 0) or 0)
    backward = str(getattr(paper, "direction", "backward") or "backward") == "backward"
    return (f"被 {overlap}/{total} 篇种子共引" if backward else f"引用 {overlap}/{total} 篇种子")


# --------------------------------------------------------------------------- #
# 共识/冲突雷达与引文体检（M4）：两份 Markdown 报告只在出口层拼装
# --------------------------------------------------------------------------- #
VERDICT_ORDER = ("完全支持", "部分支持/过度推断", "与原文矛盾", "证据不足", "越界引用")


def _refs_text(refs: Any) -> str:
    return "、".join(f"[{r}]" for r in refs or [])


def build_conflict_radar_markdown(result: Dict[str, Any]) -> str:
    """雷达报告：共识表 / 冲突归因卡片 / 研究空白 / 编号对照。"""
    diag = result.get("diagnostics") or {}
    mode = {"llm": "模型单次分析", "cached": "缓存复用（0 Token）"}.get(
        str(result.get("mode")), "离线确定性兜底")
    lines = [
        "# 学术共识与冲突雷达", "",
        f"- 主题：{result.get('topic') or '未指定'}",
        f"- 参与文献：{int(result.get('paper_count', 0))} 篇",
        f"- 生成方式：{mode}",
        f"- 模型调用 {int(diag.get('llm_calls', 0))} 次 ｜ 缓存命中 {int(diag.get('cache_hits', 0))} ｜ "
        f"过滤非法编号 {int(diag.get('filtered_refs', 0))} 个",
        "", "## 一、学界共识", "",
    ]
    points = result.get("consensus_points") or []
    if points:
        lines += ["| 共识结论 | 证据强度 | 异质性警示 | 支撑文献 | 依据 |", "| --- | --- | --- | --- | --- |"]
        lines += [f"| {p.get('claim')} | {p.get('strength')} | {p.get('heterogeneity_note') or '研究口径基本一致'} | "
                  f"{_refs_text(p.get('supporting_refs'))} | {p.get('summary')} |" for p in points]
    else:
        lines.append("_未提炼出可靠共识。_")
    conflicts = result.get("conflict_points") or []
    lines += ["", "## 二、学术冲突与归因", ""]
    if not conflicts:
        lines.append("_未发现需要标注的直接冲突。_")
    for num, point in enumerate(conflicts, 1):
        lines.append(f"### {num}. {point.get('topic')}")
        for label, key in (("A", "side_a"), ("B", "side_b")):
            side = point.get(key) or {}
            lines.append(f"- 观点{label}：{side.get('stance')}（{_refs_text(side.get('refs'))}）")
        lines += [f"- 归因：**{point.get('attribution')}** — {point.get('explanation')}", ""]
    lines += ["## 三、研究空白", ""] + [f"- {g}" for g in result.get("research_gaps") or []]
    lines += ["", "## 附：参与文献编号对照", ""]
    for paper in result.get("papers") or []:
        tail = f" · DOI: {paper.get('doi')}" if paper.get("doi") else (paper.get("landing_url") or "")
        lines.append(f"{paper.get('ref')}. {paper.get('title')}（{paper.get('year') or '年份未标注'}）{tail}")
    return "\n".join(lines).strip() + "\n"


def build_factcheck_markdown(result: Dict[str, Any]) -> str:
    """体检报告：统计摘要 → 逐条核查（结论 / 理由 / 核验后的原文原句 / 改写建议）。"""
    stats, diag = result.get("stats") or {}, result.get("diagnostics") or {}
    tally = " ｜ ".join(f"{k} {int(stats.get(k, 0))}" for k in VERDICT_ORDER)
    lines = [
        "# 草稿引文体检报告", "",
        f"- 论断 {int(stats.get('claims', 0))} 条 ｜ 引用 {int(stats.get('citations', 0))} 处",
        f"- {tally}",
        f"- 模型调用 {int(diag.get('llm_calls', 0))} 次 ｜ 缓存命中 {int(diag.get('cache_hits', 0))} ｜ "
        f"原文坐标核验通过 {int(diag.get('verified_refs', 0))} 条",
        "", "## 逐条核查", "",
    ]
    for claim in result.get("claims") or []:
        lines.append(f"### [{claim.get('claim_id')}] {claim.get('sentence')}")
        if claim.get("skipped"):
            lines += ["_超出单次体检上限，本条未送模型核验。_", ""]
            continue
        for item in claim.get("items") or []:
            lines.append(f"- 引用 [{item.get('ref_num')}] → **{item.get('verdict')}**　{item.get('reason')}")
            if item.get("supported_part"):
                lines.append(f"  - ✅ 原文支持片段：{item['supported_part']}")
            if item.get("unsupported_part"):
                lines.append(f"  - ⚠️ 过度推断/超范围片段：{item['unsupported_part']}")
            if item.get("quote_text"):
                quote = str(item["quote_text"]).replace("\n", " ")[:160]
                lines.append(f"  - 原文（`{item['evidence_ref']}` · 第 {item.get('page_num')} 页 · "
                             f"{item.get('section')}）：{quote}")
            elif item.get("evidence_ref"):
                lines.append(f"  - 坐标 `{item['evidence_ref']}` 未能回查原文，已作废。")
            if item.get("suggestion"):
                lines.append(f"  - 建议：{item['suggestion']}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


# --------------------------------------------------------------------------- #
# RIS 题录（v2.3.4 文献篮子）：兼容 Zotero / EndNote / NoteExpress
# --------------------------------------------------------------------------- #
def _ris_line(tag: str, value: Any) -> str:
    text = _clean(value).replace("\r", " ").replace("\n", " ")
    return f"{tag}  - {text}" if text else ""


def to_ris(rows: Sequence[Any]) -> str:
    """输出标准 RIS（TY  - JOUR … ER  - ），只写已核验的真实元数据。

    空字段整行省略（RIS 解析器对空标签更敏感）；行尾统一 \\r\\n，兼容老版 EndNote。
    """
    blocks: List[str] = []
    for row in rows:
        lines: List[str] = ["TY  - JOUR"]
        title = _clean(getattr(row, "title", "")) or "Untitled"
        lines.append(_ris_line("TI", title))
        for author in _authors(row)[:20]:
            lines.append(_ris_line("AU", author))
        year = getattr(row, "year", None)
        if year:
            lines.append(_ris_line("PY", year))
        lines.append(_ris_line("JO", getattr(row, "journal", "")))
        doi = _clean(getattr(row, "doi", ""))
        if doi:
            lines.append(_ris_line("DO", doi))
        abstract = _clean(getattr(row, "abstract", ""))
        if abstract:
            lines.append(_ris_line("AB", abstract[:1200]))
        landing = _clean(getattr(row, "landing_url", ""))
        if landing:
            lines.append(_ris_line("UR", landing))
        elif doi:
            lines.append(_ris_line("UR", f"https://doi.org/{doi}"))
        lines = [line for line in lines if line]
        lines.append("ER  - ")
        blocks.append("\r\n".join(lines))
    return "\r\n\r\n".join(blocks) + ("\r\n" if blocks else "")
