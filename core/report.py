"""把「跨篇总结」与「真实链接清单」拼装成可下载的 Markdown 报告。

纯文本逻辑，不依赖 Streamlit / LLM：
- 链接全部来自 `fetch_paper_resources()` 的代码层结果，不含模型产出；
- 缺链接时给出明确兜底文案，而不是留空或编造。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

NO_LINK_TIP = "未检测到公开直链，请查原文 Data Availability"


def _attr(obj: Any, name: str, default: Any = "") -> Any:
    if isinstance(obj, dict):
        value = obj.get(name, default)
    else:
        value = getattr(obj, name, default)
    return default if value is None else value


def data_source_text(row: Any) -> str:
    """取已抽取的「数据来源」类字段，作为无直链时的线索。"""
    extracted = _attr(row, "extracted", {}) or {}
    if not isinstance(extracted, dict):
        return ""
    for key in ("数据来源", "数据集", "数据", "样本量"):
        value = str(extracted.get(key, "") or "").strip()
        if value and value != "摘要未提及":
            return f"{key}：{value}"
    for key, value in extracted.items():
        if "数据" in str(key):
            text = str(value or "").strip()
            if text and text != "摘要未提及":
                return f"{key}：{text}"
    return ""


def resource_lines(row: Any, res: Optional[Dict[str, Any]], *, heading_level: int = 3) -> List[str]:
    """单篇文献的「原文 + 关联数据」Markdown 行。"""
    title = str(_attr(row, "title", "") or "未命名文献")
    year = _attr(row, "year", None)
    label = f"{title}（{year}）" if year else title
    lines = [f"{'#' * heading_level} {label}", ""]

    landing = str((res or {}).get("landing_url") or _attr(row, "landing_url", "") or "")
    pdf = str((res or {}).get("pdf_url") or _attr(row, "oa_pdf_url", "") or "")

    if pdf:
        lines.append(f"- 原文 PDF：{pdf}")
        if landing:
            lines.append(f"- 落地页：{landing}")
    elif landing:
        lines.append(f"- 原文 PDF：未找到开放获取版本（需机构权限）")
        lines.append(f"- DOI 跳转：{landing}")
    else:
        lines.append("- 原文 PDF：未找到可用链接")

    links = [link for link in ((res or {}).get("data_links") or []) if link.get("url")]
    if links:
        lines.append("- 关联数据/代码：")
        for link in links:
            name = str(link.get("label") or link.get("source") or "直链")
            lines.append(f"  - [{name}]({link['url']})")
    else:
        source_text = data_source_text(row)
        tip = NO_LINK_TIP
        if source_text:
            tip += f"（摘要已提取 {source_text}）"
        lines.append(f"- 关联数据/代码：{tip}")

    notes = [str(n) for n in ((res or {}).get("notes") or []) if n]
    if notes:
        lines.append("- 抓取备注：" + "；".join(notes))

    lines.append("")
    return lines


def build_report_markdown(
    summary_md: str,
    rows: Sequence[Any],
    resources: Dict[str, Dict[str, Any]],
    *,
    user_need: str = "",
    generated_at: Optional[datetime] = None,
) -> str:
    """拼装完整 .md 报告：Part 1 总结 + Part 2 真实链接清单。"""
    stamp = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M")
    lines: List[str] = [
        "# 选中文献综合报告",
        "",
        f"- 生成时间：{stamp}",
        f"- 文献篇数：{len(rows)}",
    ]
    if user_need.strip():
        lines.append(f"- 研究需求：{user_need.strip()}")
    lines.append("")

    lines.append("## 一、跨篇智能总结")
    lines.append("")
    lines.append((summary_md or "").strip() or "（未生成总结）")
    lines.append("")

    lines.append("## 二、文献全文与关联数据下载清单")
    lines.append("")
    for index, row in enumerate(rows, 1):
        internal_id = str(_attr(row, "internal_id", ""))
        res = resources.get(internal_id) or {}
        lines.append(f"### {index}. {str(_attr(row, 'title', '')).strip()}")
        lines.append("")
        lines.extend(resource_lines(row, res, heading_level=4)[2:])
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def count_links(resources: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    """统计：有 PDF 的篇数、关联直链总数（用于 UI 摘要行）。"""
    pdf_count = 0
    link_count = 0
    for res in (resources or {}).values():
        if str(res.get("pdf_url") or "").strip():
            pdf_count += 1
        link_count += len([link for link in (res.get("data_links") or []) if link.get("url")])
    return {"pdf": pdf_count, "links": link_count}
