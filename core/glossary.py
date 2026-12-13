# -*- coding: utf-8 -*-
"""轻量术语词典（v2.1）：科研流程专有名词的点击式通俗解释。

每个词条三段：
- term  ：术语名
- plain ：一句话通俗解释（给完全没接触过的新手看）
- tip   ：在 lit-finder 里怎么用 / 调大调小的实际影响

前端交互：term_popover() 用 st.popover 点击弹出（绝不用纯鼠标 hover，
手机端触控同样可用）；Streamlit 版本过旧不支持 popover 时自动回退
st.expander。render_glossary_sheet() 是侧边栏「✦ 术语速查表」集中入口。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

GLOSSARY: Dict[str, Dict[str, str]] = {
    "openalex": {
        "term": "OpenAlex",
        "plain": "免费开放的全球学术文献大库，覆盖面广、元数据全。",
        "tip": "这里作为主力底盘负责抓取候选文献，无法关闭；其他数据源都是它的补充。",
    },
    "s2": {
        "term": "Semantic Scholar",
        "plain": "偏 AI 与交叉学科的文献库，擅长计算「相似论文」与引文网络。",
        "tip": "开启后用于补足相似推荐（云端高峰期若触发限流会自动降级，不影响主流程）。",
    },
    "pubmed": {
        "term": "PubMed",
        "plain": "生物医学与公共卫生权威库。",
        "tip": "临床、流病、病原耐药类课题开启它补漏最稳；纯工科课题可关掉提速。",
    },
    "top_n": {
        "term": "精排上限 Top N",
        "plain": "初筛抓回大量候选文献后，交给模型细致打分并保留前 N 篇。",
        "tip": "调大看得更全，但耗时与 Token 消耗会增加；安全范围 5~50。",
    },
    "per_page": {
        "term": "OpenAlex 单页条数",
        "plain": "每次向 OpenAlex 拉取一页的候选数量。",
        "tip": "调大能减少翻页请求，但单次等待稍久、噪音略多；总数上限不变。",
    },
    "lookup": {
        "term": "0-LLM 精准直查",
        "plain": "不消耗大模型额度，直接按 DOI / PMID / 标题精确查出指定文献。",
        "tip": "查到后点「加入工作台追引」查看引用关系，或加入文献篮子批量导出。",
    },
    "embedding": {
        "term": "语义 Embedding",
        "plain": "把标题和摘要转成语义向量做粗排。",
        "tip": "即使关键词字面不同，也能捞出意思相近的论文；未配置时降级为本地哈希向量。",
    },
    "oa": {
        "term": "OA（开放获取）",
        "plain": "Open Access，可免费合法阅读或下载全文的文献。",
        "tip": "带 OA 标记的条目可直接点「原文 PDF」下载全文，无需机构权限。",
    },
    "snowball": {
        "term": "引文滚雪球 / 共被引",
        "plain": "顺着参考文献往前找奠基经典、往后追最新跟进研究。",
        "tip": "零 LLM 消耗挖出遗漏高价值论文；种子有 DOI 时效果最好。",
    },
    "radar": {
        "term": "共识 / 冲突雷达",
        "plain": "汇总多篇入选文献结论，自动标注哪类结论一致、哪类存在分歧。",
        "tip": "并对小样本强结论做异质性降级警示，防止被单一研究带偏。",
    },
    "provenance": {
        "term": "句级溯源",
        "plain": "给解析出的结论或表格标注原文 [页码#段落] 坐标。",
        "tip": "方便一键回查防幻觉；无坐标的结论会被标记「未核验」，引用前请回原文确认。",
    },
}


def get_term(key: str) -> Optional[Dict[str, str]]:
    """按 key 取词条；不存在的 key 返回 None（不抛异常）。"""
    return GLOSSARY.get(str(key))


def all_terms() -> List[Dict[str, str]]:
    """全部词条列表（保持定义顺序），供速查表渲染。"""
    return [dict(entry, key=key) for key, entry in GLOSSARY.items()]


def _has_popover() -> bool:
    """当前 Streamlit 是否支持 st.popover（1.31+ 引入）。"""
    return hasattr(st, "popover")


def term_popover(key: str, question_label: str = "❓") -> None:
    """可点击的术语释义触发器：点击弹出带流金细边解释卡（支持触控，非 hover）。

    不支持的旧版本 Streamlit 优雅回退为 st.expander。未知 key 静默跳过。
    """
    entry = get_term(key)
    if not entry:
        return
    body = (
        f"**{entry['term']}**\n\n"
        f"{entry['plain']}\n\n"
        f"💡 *{entry['tip']}*"
    )
    if _has_popover():
        with st.popover(question_label, help=entry["term"]):
            st.markdown(body)
    else:  # pragma: no cover - 旧版回退路径
        with st.expander(f"{question_label} {entry['term']}"):
            st.markdown(body)


def render_glossary_sheet() -> None:
    """「✦ 术语速查表」集中入口：一键展开翻看全部词条。"""
    with st.expander("✦ 术语速查表"):
        st.caption("科研流程与 lit-finder 里的专有名词，一句话看懂；对应位置都有 ❓ 小按钮可即时查看。")
        for entry in all_terms():
            st.markdown(
                f'<div class="lf-glossary-item">'
                f'<div class="lf-glossary-term">{entry["term"]}</div>'
                f'<div class="lf-glossary-plain">{entry["plain"]}</div>'
                f'<div class="lf-glossary-tip">💡 {entry["tip"]}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
