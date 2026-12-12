# -*- coding: utf-8 -*-
"""「星辉纸感 Starlight Paper」UI 主题模块（v2.1）。

职责：
1. 色板与 CSS 变量：薰衣草紫蓝 + 流金 + 学士袍炭灰；浅色纸感为默认，
   用户手动切暗色（Streamlit 设置或系统 prefers-color-scheme）时自动切换和谐暗色板。
2. 安全加载吉祥物素材：get_mascot_asset / render_mascot，文件缺失或读取失败
   优雅降级为 Emoji 文案，绝不抛异常打断页面。
3. 侧边栏品牌身份卡与文献卡片胶囊徽章的 HTML 渲染辅助。

纯静态函数模块：不持有状态、不做网络/磁盘写操作，测试可离线直接断言。
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

# ---- 星辉纸感色板 --------------------------------------------------------- #
LIGHT_PALETTE: Dict[str, str] = {
    "primary": "#6D5BD0",       # 薰衣草紫蓝（主按钮 / 链接）
    "primary_hover": "#5846B8",
    "bg": "#FAF9FC",            # 纸感底
    "bg2": "#F3F1F8",           # 侧边栏 / 次级底
    "card": "#FFFFFF",          # 纯白卡片
    "border": "#E8E4F3",
    "text": "#262335",
    "muted": "#6B6580",
    "gold": "#EAB34B",          # 流金
    "gold_deep": "#D99B26",
    "gold_bg": "#FEF7E6",
    "lav_bg": "#F3F0FF",        # 期刊/数据源浅紫
    "parchment": "#FDFBF7",     # 翻译对照淡羊皮纸
    "green": "#16A34A",         # 共识绿
    "amber": "#D99B26",         # 异质性琥珀金
    "pink": "#D9468F",          # 冲突樱莓粉
    "oa_bg": "#EAF6EF",
    "oa_text": "#15803D",
}

DARK_PALETTE: Dict[str, str] = {
    "primary": "#8B7AE8",
    "primary_hover": "#9C8CF0",
    "bg": "#181622",
    "bg2": "#1F1D2C",
    "card": "#252236",
    "border": "#3A3550",
    "text": "#ECE9F7",
    "muted": "#A29CC0",
    "gold": "#EAB34B",
    "gold_deep": "#EAB34B",
    "gold_bg": "#3A3222",
    "lav_bg": "#2C2748",
    "parchment": "#2A2538",
    "green": "#3ECF74",
    "amber": "#EAB34B",
    "pink": "#F472B6",
    "oa_bg": "#233A2D",
    "oa_text": "#7BD8A0",
}

AI_MARK = "✦"  # 全站统一的「AI / 智能增强」微标识


def get_mascot_asset(name: str) -> Optional[Path]:
    """安全解析吉祥物资产路径；文件缺失或任何异常返回 None（调用方降级），绝不抛异常。"""
    allowed = {"hero", "empty", "done", "reading", "search", "idea", "avatar", "favicon"}
    if name not in allowed:
        return None
    suffix = ".png" if name in ("avatar", "favicon") else ".webp"
    prefix = "mascot_" if name != "favicon" else ""
    try:
        path = Path(ASSETS_DIR) / f"{prefix}{name}{suffix}"
        if path.exists() and path.stat().st_size > 0:
            return path
    except Exception:  # noqa: BLE001 - 无头/异常环境一律优雅降级
        return None
    return None


_MASCOT_EMOJI = {
    "hero": "🎓", "empty": "🔍", "done": "🌟",
    "reading": "📖", "search": "🧭", "idea": "💡",
}


def render_mascot(name: str, width: int = 130, caption: str = "") -> None:
    """渲染吉祥物图片；缺失/失败时降级为轻量 Emoji 提示，不影响页面与测试。"""
    path = get_mascot_asset(name)
    if path is not None:
        try:
            st.image(str(path), width=width)
            if caption:
                st.caption(caption)
            return
        except Exception:  # noqa: BLE001 - 无头环境/坏文件一律降级
            pass
    emoji = _MASCOT_EMOJI.get(name, "🎓")
    if caption:
        st.caption(f"{emoji} {caption}")
    else:
        st.caption(emoji)


def _avatar_data_uri() -> str:
    """读 avatar PNG 转 base64 data URI；失败返回空串（模板里降级为 Emoji 头像）。"""
    path = get_mascot_asset("avatar")
    if path is None:
        return ""
    try:
        return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    except Exception:  # noqa: BLE001
        return ""


def brand_identity_card(mode_label: str) -> None:
    """侧边栏顶部紧凑品牌身份卡：48px 圆形头像 + 标题 + 一句话定位 + 运行模式胶囊。"""
    uri = _avatar_data_uri()
    avatar_html = (
        f'<img class="lf-brand-avatar" src="{uri}" alt="lit-finder 吉祥物"/>'
        if uri
        else '<div class="lf-brand-avatar lf-brand-avatar-fallback">🎓</div>'
    )
    st.markdown(
        f"""<div class="lf-brand">
  {avatar_html}
  <div class="lf-brand-text">
    <div class="lf-brand-name">lit-finder</div>
    <div class="lf-brand-tag">以文找文 · 方法/数据精准抽表</div>
    <span class="lf-pill lf-pill-mode">{mode_label}</span>
  </div>
</div>""",
        unsafe_allow_html=True,
    )


def vip_badge_html(label: str, remaining: int, limit: int) -> str:
    """v2.2：侧边栏特邀通道柔和徽章（称呼 + 今日余量，不含任何密钥信息）。"""
    safe_label = (str(label or "特邀用户")
                  .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                  .replace('"', "&quot;"))[:20]
    return (f'<div class="lf-vip-pill">✦ {safe_label}专属通道 · '
            f'今日余量 {int(remaining)}/{int(limit)}</div>')


def meta_pills_html(row: Any) -> str:
    """文献卡片顶行胶囊徽章：年份 / 期刊·数据源 / OA 免费全文 / 被引 / 高相关。"""
    year = getattr(row, "year", None) or "年份未标注"
    journal = str(getattr(row, "journal", "") or "")
    oa_url = str(getattr(row, "oa_pdf_url", "") or "")
    score = float(getattr(row, "relevance_score", 0) or 0)
    pills = [f'<span class="lf-pill lf-pill-year">{year}</span>']
    if journal:
        pills.append(f'<span class="lf-pill lf-pill-journal">{journal[:36]}</span>')
    if oa_url:
        pills.append('<span class="lf-pill lf-pill-oa">OA 免费全文</span>')
    if score >= 8.0:
        pills.append(f'<span class="lf-pill lf-pill-score">高相关 {score:.1f}</span>')
    cited = int(getattr(row, "cited_by_count", 0) or 0)
    if cited > 0:
        pills.append(f'<span class="lf-pill lf-pill-cited">📊 被引 {cited}</span>')
    return "&nbsp;".join(pills)


def inject_theme_css() -> str:
    """返回全站主题 CSS。浅色纸感为默认；prefers-color-scheme: dark 时切暗色板。

    关键选择器全部带 !important 防被 Streamlit 内联样式覆盖；不会触碰布局结构与
    组件 key，只做视觉层微调。
    """
    l = LIGHT_PALETTE
    d = DARK_PALETTE
    css = f"""
<style>
:root {{
  --lf-primary:{l["primary"]}; --lf-primary-hover:{l["primary_hover"]};
  --lf-bg:{l["bg"]}; --lf-bg2:{l["bg2"]}; --lf-card:{l["card"]};
  --lf-border:{l["border"]}; --lf-text:{l["text"]}; --lf-muted:{l["muted"]};
  --lf-gold:{l["gold"]}; --lf-gold-deep:{l["gold_deep"]}; --lf-gold-bg:{l["gold_bg"]};
  --lf-lav-bg:{l["lav_bg"]}; --lf-parchment:{l["parchment"]};
  --lf-green:{l["green"]}; --lf-amber:{l["amber"]}; --lf-pink:{l["pink"]};
  --lf-oa-bg:{l["oa_bg"]}; --lf-oa-text:{l["oa_text"]};
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --lf-primary:{d["primary"]}; --lf-primary-hover:{d["primary_hover"]};
    --lf-bg:{d["bg"]}; --lf-bg2:{d["bg2"]}; --lf-card:{d["card"]};
    --lf-border:{d["border"]}; --lf-text:{d["text"]}; --lf-muted:{d["muted"]};
    --lf-gold-bg:{d["gold_bg"]}; --lf-lav-bg:{d["lav_bg"]};
    --lf-parchment:{d["parchment"]}; --lf-green:{d["green"]};
    --lf-amber:{d["amber"]}; --lf-pink:{d["pink"]};
    --lf-oa-bg:{d["oa_bg"]}; --lf-oa-text:{d["oa_text"]};
  }}
}}

/* ---- 主按钮：薰衣草紫蓝，悬停加深 ---- */
[data-testid="baseButton-primary"],
[data-testid="stButton"] button[kind="primary"],
[data-testid="stDownloadButton"] button[kind="primary"] {{
  background-color: var(--lf-primary) !important;
  border-color: var(--lf-primary) !important;
  color: #FFFFFF !important;
  border-radius: 10px;
}}
[data-testid="baseButton-primary"]:hover,
[data-testid="stButton"] button[kind="primary"]:hover {{
  background-color: var(--lf-primary-hover) !important;
  border-color: var(--lf-primary-hover) !important;
}}
[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button,
[data-testid="baseButton-secondary"] {{ border-radius: 10px; }}

/* ---- 卡片：纯白 + 细描边 + 轻柔阴影 ---- */
[data-testid="stVerticalBlockBorderWrapper"] {{
  background: var(--lf-card) !important;
  border: 1px solid var(--lf-border) !important;
  border-radius: 12px;
  box-shadow: 0 1px 4px rgba(60, 50, 110, 0.06);
}}

/* ---- 术语释义触发器：薰衣草紫虚线胶囊按钮 ---- */
[data-testid="stPopover"] button {{
  border: 1px dashed var(--lf-primary) !important;
  color: var(--lf-primary) !important;
  border-radius: 999px;
  padding: 0px 10px;
  font-size: 12px;
}}
[data-testid="stPopover"] [data-testid="stPopoverBody"] {{
  border: 1px solid var(--lf-gold);
  border-radius: 10px;
}}

/* ---- 胶囊徽章 ---- */
.lf-pill {{
  display: inline-block; padding: 2px 10px; border-radius: 999px;
  font-size: 12px; line-height: 1.6; font-weight: 500;
}}
.lf-pill-year {{ background: var(--lf-bg2); color: var(--lf-muted); }}
.lf-pill-journal {{ background: var(--lf-lav-bg); color: var(--lf-primary); }}
.lf-pill-oa {{ background: var(--lf-oa-bg); color: var(--lf-oa-text); }}
.lf-pill-score {{ background: var(--lf-gold-bg); color: var(--lf-gold-deep); font-weight: 600; }}
.lf-pill-cited {{ background: var(--lf-bg2); color: var(--lf-muted); }}
.lf-pill-mode {{ background: var(--lf-lav-bg); color: var(--lf-primary); font-weight: 600; }}

/* ---- 侧边栏品牌身份卡 ---- */
.lf-brand {{ display: flex; align-items: center; gap: 10px; margin-bottom: 4px; }}
.lf-brand-avatar {{
  width: 48px; height: 48px; border-radius: 50%;
  border: 2px solid var(--lf-border); background: var(--lf-card);
  object-fit: cover; flex-shrink: 0;
}}
.lf-brand-avatar-fallback {{
  display: flex; align-items: center; justify-content: center; font-size: 26px;
}}
.lf-brand-name {{ font-size: 20px; font-weight: 700; color: var(--lf-text); line-height: 1.2; }}
.lf-brand-tag {{ font-size: 12px; color: var(--lf-muted); margin: 1px 0 3px; }}

/* ---- ✦ 翻译结果淡羊皮纸内嵌框 ---- */
.lf-translate-box {{
  background: var(--lf-parchment); border: 1px solid var(--lf-border);
  border-radius: 10px; padding: 10px 14px;
}}

/* ---- M4 雷达语义色图例 ---- */
.lf-legend-dot {{
  display: inline-block; width: 10px; height: 10px; border-radius: 50%;
  margin-right: 4px; vertical-align: middle;
}}
.lf-dot-green {{ background: var(--lf-green); }}
.lf-dot-amber {{ background: var(--lf-amber); }}
.lf-dot-pink {{ background: var(--lf-pink); }}

/* ---- v2.2：特邀通道徽章 + 云端候客厅标题 ---- */
.lf-vip-pill {{
  display: block; margin: 6px 0 2px; padding: 4px 10px;
  background: var(--lf-gold-bg); color: var(--lf-gold-deep);
  border: 1px solid var(--lf-gold); border-radius: 8px;
  font-size: 12px; font-weight: 600; line-height: 1.6;
}}
.lf-lobby-title {{
  font-size: 20px; font-weight: 700; color: var(--lf-primary);
  margin: 8px 0 6px; letter-spacing: 0.5px;
}}

/* ---- Markdown 三线表轻斑马纹 ---- */
[data-testid="stMarkdownContainer"] table {{
  border-collapse: collapse;
}}
[data-testid="stMarkdownContainer"] table th {{
  border-top: 2px solid var(--lf-text); border-bottom: 1px solid var(--lf-text);
}}
[data-testid="stMarkdownContainer"] table tbody tr:nth-child(even) {{
  background: color-mix(in srgb, var(--lf-bg2) 55%, transparent);
}}

/* ---- 手机端：吉祥物图不溢出 ---- */
@media (max-width: 768px) {{
  .lf-brand-avatar {{ width: 40px; height: 40px; }}
  .lf-brand-name {{ font-size: 17px; }}
  [data-testid="stImage"] img {{ max-width: 100%; height: auto; }}
}}
</style>
"""
    return css
