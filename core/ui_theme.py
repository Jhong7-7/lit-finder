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
from typing import Any, Dict, List, Optional

import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def _esc(text: Any) -> str:
    """基础 HTML 转义，防止标题/称呼里的特殊字符破坏卡片结构。"""
    return (
        str(text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )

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


def brand_identity_card(mode_label: str, build_tag: str = "") -> None:
    """侧边栏顶部紧凑品牌身份卡：48px 圆形头像 + 标题 + 一句话定位 + 运行模式胶囊。"""
    uri = _avatar_data_uri()
    avatar_html = (
        f'<img class="lf-brand-avatar" src="{uri}" alt="lit-finder 吉祥物"/>'
        if uri
        else '<div class="lf-brand-avatar lf-brand-avatar-fallback">🎓</div>'
    )
    ver_html = (
        f'<span class="lf-brand-ver">{_esc(build_tag)}</span>' if build_tag else ""
    )
    st.markdown(
        f"""<div class="lf-brand">
  {avatar_html}
  <div class="lf-brand-text">
    <div class="lf-brand-head"><span class="lf-brand-name">lit-finder</span>{ver_html}</div>
    <div class="lf-brand-tag">以文找文 · 方法/数据精准抽表</div>
    <span class="lf-pill lf-pill-mode">{_esc(mode_label)}</span>
  </div>
</div>""",
        unsafe_allow_html=True,
    )


def vip_badge_html(
    label: str,
    remaining: int,
    limit: int,
    session_remaining: Optional[int] = None,
    session_limit: Optional[int] = None,
) -> str:
    """v2.2 / v2.3.4：侧边栏特邀通道柔和徽章（称呼 + 今日余量 [+ 本会话余量]，不含任何密钥）。"""
    safe_label = _esc(str(label or "特邀用户"))[:20]
    if session_limit is not None and int(session_limit) > 0:
        s_rem = max(0, int(session_remaining if session_remaining is not None else 0))
        s_lim = int(session_limit)
        return (
            f'<div class="lf-vip-pill">'
            f'<div class="lf-vip-main">✦ {safe_label}专属通道 · 今日 {int(remaining)}/{int(limit)}'
            f' · 本会话 {s_rem}/{s_lim}</div>'
            f'<div class="lf-vip-sub">0-LLM 精准直查与命中缓存不扣次</div>'
            f"</div>"
        )
    return (
        f'<div class="lf-vip-pill">✦ {safe_label}专属通道 · '
        f'今日余量 {int(remaining)}/{int(limit)}</div>'
    )


def owner_unlocked_banner_html() -> str:
    """v2.3.4：站长口令解锁后的专属金色状态条（仅 owner_unlocked 为真时调用，绝不含任何密钥）。"""
    return (
        '<div class="lf-owner-banner">'
        '<span class="lf-owner-title">🔑 站长已解锁 · 可签发邀请码</span>'
        '<span class="lf-owner-sub">服务端 Key 仅在当前会话生效 · 共享屏幕时请折叠发码器</span>'
        "</div>"
    )


def invite_summary_card_html(out: Dict[str, Any]) -> str:
    """v2.3.4：站长发码器签发结果紧凑摘要卡（只展示公开参数与指纹，绝不含密钥）。"""
    label = _esc(out.get("label") or "未命名")
    days = int(out.get("days") or 0)
    daily = int(out.get("daily_limit") or 0)
    psl = int(out.get("per_session_limit") or 0)
    psl_txt = f"单会话 {psl} 次" if psl > 0 else "单会话不限"
    bypass_pill = (
        '<span class="lf-pill lf-pill-score">免排队直通</span>'
        if out.get("bypass_queue")
        else '<span class="lf-pill lf-pill-year">共享排队</span>'
    )
    fp = _esc(out.get("fingerprint") or "—")
    acc = _esc(out.get("account_id") or "—")
    return (
        '<div class="lf-invite-card">'
        f'<div class="lf-invite-head">🎟️ {label} {bypass_pill}</div>'
        '<div class="lf-invite-pills">'
        f'<span class="lf-pill lf-pill-journal">{days} 天有效</span>'
        f'<span class="lf-pill lf-pill-oa">每日 {daily} 次</span>'
        f'<span class="lf-pill lf-pill-year">{psl_txt}</span>'
        "</div>"
        f'<div class="lf-invite-meta">指纹 <code>{fp}</code> · 吊销 ID <code>{acc}</code></div>'
        '<div class="lf-invite-foot">✱ 对应上一次点击生成时的参数；改参数后请重新点击生成</div>'
        "</div>"
    )


def lobby_pills_html(
    normal_online: int,
    capacity: int,
    vip_online: int = 0,
    ttl_min: float = 10.0,
) -> str:
    """v2.3.4：云端候客厅紧凑席位胶囊行（适配移动端一屏展示）。"""
    pills: List[str] = [
        f'<span class="lf-pill lf-pill-journal">🪑 普通席位 {int(normal_online)} / {int(capacity)}</span>'
    ]
    if int(vip_online) > 0:
        pills.append(
            f'<span class="lf-pill lf-pill-score">✦ 特邀在线 {int(vip_online)}（不占普通席位）</span>'
        )
    pills.append(
        f'<span class="lf-pill lf-pill-year">⏱️ 约 {float(ttl_min or 10):.0f} 分钟无操作自动让位</span>'
    )
    return '<div class="lf-lobby-pills">' + " ".join(pills) + "</div>"


def kv_row_html(col: str, val: str, max_len: int = 120) -> str:
    """文献卡片内安全转义的「字段：结论」行。"""
    return (
        '<div class="lf-kv-row">'
        f'<span class="lf-kv-key">{_esc(col)}</span>'
        f'<span class="lf-kv-val">{_esc(str(val or "")[:max_len])}</span>'
        "</div>"
    )


def meta_pills_html(row: Any) -> str:
    """文献卡片顶行胶囊徽章：年份 / 期刊·数据源 / OA 免费全文 / 被引 / 高相关。"""
    year = getattr(row, "year", None) or "年份未标注"
    journal = str(getattr(row, "journal", "") or "")
    oa_url = str(getattr(row, "oa_pdf_url", "") or "")
    score = float(getattr(row, "relevance_score", 0) or 0)
    pills = [f'<span class="lf-pill lf-pill-year">{_esc(year)}</span>']
    if journal:
        pills.append(f'<span class="lf-pill lf-pill-journal">{_esc(journal[:36])}</span>')
    if oa_url:
        pills.append('<span class="lf-pill lf-pill-oa">OA 免费全文</span>')
    if score >= 8.0:
        pills.append(f'<span class="lf-pill lf-pill-score">高相关 {score:.1f}</span>')
    cited = int(getattr(row, "cited_by_count", 0) or 0)
    if cited > 0:
        pills.append(f'<span class="lf-pill lf-pill-cited">📊 被引 {cited}</span>')
    return '<div class="lf-meta-row">' + " ".join(pills) + "</div>"


def inject_theme_css(theme_type: Optional[str] = None) -> str:
    """返回全站主题 CSS。浅色纸感为默认；prefers-color-scheme: dark 或 Streamlit 暗色主题时切暗色板。

    关键选择器全部带 !important 防被 Streamlit 内联样式覆盖；不会触碰布局结构与
    组件 key，只做视觉层与触控/换行微调。
    """
    l = LIGHT_PALETTE
    d = DARK_PALETTE
    dark_vars = (
        f"--lf-primary:{d['primary']}; --lf-primary-hover:{d['primary_hover']};"
        f" --lf-bg:{d['bg']}; --lf-bg2:{d['bg2']}; --lf-card:{d['card']};"
        f" --lf-border:{d['border']}; --lf-text:{d['text']}; --lf-muted:{d['muted']};"
        f" --lf-gold:{d['gold']}; --lf-gold-deep:#F6C96E; --lf-gold-bg:{d['gold_bg']};"
        f" --lf-lav-bg:{d['lav_bg']}; --lf-parchment:{d['parchment']};"
        f" --lf-green:{d['green']}; --lf-amber:{d['amber']}; --lf-pink:{d['pink']};"
        f" --lf-oa-bg:{d['oa_bg']}; --lf-oa-text:{d['oa_text']};"
        " --lf-shadow:0 2px 10px rgba(0, 0, 0, 0.28);"
        " --lf-code-bg:#1D1A2B;"
    )
    light_vars = (
        f"--lf-primary:{l['primary']}; --lf-primary-hover:{l['primary_hover']};"
        f" --lf-bg:{l['bg']}; --lf-bg2:{l['bg2']}; --lf-card:{l['card']};"
        f" --lf-border:{l['border']}; --lf-text:{l['text']}; --lf-muted:{l['muted']};"
        f" --lf-gold:{l['gold']}; --lf-gold-deep:{l['gold_deep']}; --lf-gold-bg:{l['gold_bg']};"
        f" --lf-lav-bg:{l['lav_bg']}; --lf-parchment:{l['parchment']};"
        f" --lf-green:{l['green']}; --lf-amber:{l['amber']}; --lf-pink:{l['pink']};"
        f" --lf-oa-bg:{l['oa_bg']}; --lf-oa-text:{l['oa_text']};"
        " --lf-shadow:0 1px 4px rgba(60, 50, 110, 0.06);"
        " --lf-code-bg:#F6F4FB;"
    )
    dark_chrome_rules = """
  .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background-color: var(--lf-bg) !important;
    color: var(--lf-text) !important;
  }
  [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
    background-color: var(--lf-bg2) !important;
    color: var(--lf-text) !important;
  }
  [data-testid="stExpander"] {
    background: var(--lf-card) !important;
  }
  [data-testid="stExpander"] summary,
  [data-testid="stMarkdownContainer"],
  [data-testid="stMarkdownContainer"] p,
  [data-testid="stMarkdownContainer"] li,
  [data-baseweb="tab"],
  label {
    color: var(--lf-text) !important;
  }
  [data-testid="stCaptionContainer"], .stCaption {
    color: var(--lf-muted) !important;
  }
  [data-testid="stCodeBlock"] pre, [data-testid="stCode"] pre,
  [data-testid="stCodeBlock"] code, [data-testid="stCode"] code {
    background: var(--lf-code-bg) !important;
    color: var(--lf-text) !important;
  }
  [data-baseweb="input"] input,
  [data-baseweb="textarea"] textarea,
  [data-baseweb="select"] > div {
    background-color: var(--lf-card) !important;
    color: var(--lf-text) !important;
    border-color: var(--lf-border) !important;
  }
  [data-testid="stButton"] button[kind="secondary"],
  [data-testid="stDownloadButton"] button[kind="secondary"],
  [data-testid="baseButton-secondary"] {
    background-color: var(--lf-card) !important;
    color: var(--lf-text) !important;
    border-color: var(--lf-border) !important;
  }
"""
    is_forced_dark = str(theme_type or "").lower() == "dark"
    root_vars = dark_vars if is_forced_dark else light_vars
    forced_dark_block = dark_chrome_rules if is_forced_dark else ""
    css = f"""
<style>
:root {{
  {root_vars}
}}
{forced_dark_block}
@media (prefers-color-scheme: dark) {{
  :root {{
    {dark_vars}
  }}
{dark_chrome_rules}
}}
/* 兼容 Streamlit 显式 data-theme 属性 */
[data-theme="dark"], .stApp[data-theme="dark"] {{
  {dark_vars}
}}
[data-theme="light"], .stApp[data-theme="light"] {{
  {light_vars}
}}

/* ---- 顶部主区呼吸感与步骤标题层级 ---- */
.block-container {{
  padding-top: 2.2rem;
  padding-bottom: 3rem;
}}
[data-testid="stHeadingWithActionElements"] h2 {{
  letter-spacing: 0.2px;
  padding-bottom: 4px;
  border-bottom: 1px solid var(--lf-border);
}}

/* ---- 主按钮：薰衣草紫蓝，悬停加深 + 柔和动效 ---- */
[data-testid="baseButton-primary"],
[data-testid="stButton"] button[kind="primary"],
[data-testid="stDownloadButton"] button[kind="primary"] {{
  background-color: var(--lf-primary) !important;
  border-color: var(--lf-primary) !important;
  color: #FFFFFF !important;
  border-radius: 10px;
  transition: background-color 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
}}
[data-testid="baseButton-primary"]:hover,
[data-testid="stButton"] button[kind="primary"]:hover,
[data-testid="stDownloadButton"] button[kind="primary"]:hover {{
  background-color: var(--lf-primary-hover) !important;
  border-color: var(--lf-primary-hover) !important;
  box-shadow: 0 2px 8px rgba(109, 91, 208, 0.24);
}}
[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button,
[data-testid="baseButton-secondary"] {{
  border-radius: 10px;
  min-height: 36px;
  transition: border-color 0.15s ease, background-color 0.15s ease;
}}

/* ---- 卡片：纯白纸感 / 暗夜深紫 + 细描边 + 轻柔阴影 ---- */
[data-testid="stVerticalBlockBorderWrapper"] {{
  background: var(--lf-card) !important;
  border: 1px solid var(--lf-border) !important;
  border-radius: 12px;
  box-shadow: var(--lf-shadow);
}}

/* ---- 折叠面板：侧边栏与主区统一圆角卡片感 ---- */
[data-testid="stExpander"] {{
  border: 1px solid var(--lf-border) !important;
  border-radius: 10px !important;
  background: var(--lf-card);
  margin-bottom: 6px;
  overflow: hidden;
}}
[data-testid="stExpander"] summary {{
  padding-top: 0.45rem;
  padding-bottom: 0.45rem;
  font-weight: 500;
}}

/* ---- 标签页栏：清晰主色下划线 + 窄屏横向可滚 ---- */
[data-baseweb="tab-list"] {{
  gap: 6px;
  overflow-x: auto;
  scrollbar-width: none;
}}
[data-baseweb="tab-list"]::-webkit-scrollbar {{ display: none; }}
[data-baseweb="tab"] {{
  white-space: nowrap;
  padding-left: 12px;
  padding-right: 12px;
  min-height: 38px;
}}
[data-testid="stSidebar"] [data-baseweb="tab-list"] {{
  gap: 2px;
}}
[data-testid="stSidebar"] [data-baseweb="tab"] {{
  padding-left: 6px;
  padding-right: 6px;
  font-size: 12.5px;
  min-height: 34px;
}}

/* ---- 术语释义触发器：薰衣草紫虚线胶囊，放大触控目标 ---- */
[data-testid="stPopover"] button {{
  border: 1px dashed var(--lf-primary) !important;
  color: var(--lf-primary) !important;
  border-radius: 999px;
  min-width: 34px;
  min-height: 34px;
  padding: 2px 10px;
  font-size: 12px;
  line-height: 1.2;
}}
[data-testid="stPopover"] button:hover {{
  background: var(--lf-lav-bg) !important;
}}
[data-testid="stPopover"] [data-testid="stPopoverBody"] {{
  border: 1px solid var(--lf-gold);
  border-radius: 10px;
}}

/* ---- 侧边栏长链接 / 邀请码 / 篮子引文自动换行不撑破容器 ---- */
[data-testid="stSidebar"] [data-testid="stCodeBlock"] pre,
[data-testid="stSidebar"] [data-testid="stCode"] pre {{
  background: var(--lf-code-bg) !important;
  border: 1px solid var(--lf-border);
  border-radius: 8px;
  white-space: pre-wrap !important;
  overflow-wrap: anywhere !important;
  word-break: break-word !important;
}}
[data-testid="stSidebar"] [data-testid="stCodeBlock"] code,
[data-testid="stSidebar"] [data-testid="stCode"] code {{
  white-space: pre-wrap !important;
  overflow-wrap: anywhere !important;
  word-break: break-word !important;
  font-size: 12px !important;
  line-height: 1.45 !important;
}}
[data-testid="stSidebar"] [data-testid="stExpander"] {{
  margin-bottom: 4px;
}}

/* ---- 胶囊徽章 ---- */
.lf-meta-row {{
  display: flex; flex-wrap: wrap; gap: 5px; align-items: center; margin: 4px 0 8px;
}}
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
.lf-brand {{ display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }}
.lf-brand-avatar {{
  width: 48px; height: 48px; border-radius: 50%;
  border: 2px solid var(--lf-border); background: var(--lf-card);
  object-fit: cover; flex-shrink: 0;
}}
.lf-brand-avatar-fallback {{
  display: flex; align-items: center; justify-content: center; font-size: 26px;
}}
.lf-brand-head {{ display: flex; align-items: baseline; gap: 6px; flex-wrap: wrap; }}
.lf-brand-name {{ font-size: 20px; font-weight: 700; color: var(--lf-text); line-height: 1.2; }}
.lf-brand-ver {{
  font-size: 11px; font-weight: 500; color: var(--lf-muted);
  background: var(--lf-bg2); border: 1px solid var(--lf-border);
  border-radius: 6px; padding: 0 5px; line-height: 1.5;
}}
.lf-brand-tag {{ font-size: 12px; color: var(--lf-muted); margin: 2px 0 4px; }}

/* ---- ✦ 翻译结果淡羊皮纸内嵌框 ---- */
.lf-translate-box {{
  background: var(--lf-parchment); border: 1px solid var(--lf-border);
  color: var(--lf-text); border-radius: 10px; padding: 10px 14px; line-height: 1.65;
}}

/* ---- M4 雷达语义色图例 ---- */
.lf-legend-dot {{
  display: inline-block; width: 10px; height: 10px; border-radius: 50%;
  margin-right: 4px; vertical-align: middle;
}}
.lf-dot-green {{ background: var(--lf-green); }}
.lf-dot-amber {{ background: var(--lf-amber); }}
.lf-dot-pink {{ background: var(--lf-pink); }}

/* ---- v2.2 / v2.3.4：特邀徽章 + 站长解锁金色条 + 发码摘要卡 ---- */
.lf-vip-pill {{
  display: block; margin: 6px 0 4px; padding: 6px 10px;
  background: var(--lf-gold-bg); color: var(--lf-gold-deep);
  border: 1px solid var(--lf-gold); border-radius: 9px;
  font-size: 12px; font-weight: 600; line-height: 1.5;
}}
.lf-vip-main {{ font-weight: 600; }}
.lf-vip-sub {{ font-size: 11px; font-weight: 400; opacity: 0.85; margin-top: 2px; }}

.lf-owner-banner {{
  display: flex; flex-direction: column; gap: 2px;
  margin: 6px 0 6px; padding: 7px 10px;
  background: linear-gradient(135deg, var(--lf-gold-bg) 0%, var(--lf-card) 100%);
  border: 1px solid var(--lf-gold); border-left: 4px solid var(--lf-gold);
  border-radius: 9px;
}}
.lf-owner-title {{ font-size: 12.5px; font-weight: 700; color: var(--lf-gold-deep); line-height: 1.4; }}
.lf-owner-sub {{ font-size: 11px; color: var(--lf-muted); line-height: 1.35; }}

.lf-invite-card {{
  margin: 8px 0 6px; padding: 9px 10px;
  background: var(--lf-bg2); border: 1px solid var(--lf-border);
  border-left: 3px solid var(--lf-primary); border-radius: 9px;
}}
.lf-invite-head {{
  display: flex; align-items: center; justify-content: space-between; gap: 6px;
  font-size: 13px; font-weight: 600; color: var(--lf-text); margin-bottom: 5px;
}}
.lf-invite-pills {{ display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 5px; }}
.lf-invite-meta {{ font-size: 11.5px; color: var(--lf-muted); line-height: 1.5; }}
.lf-invite-meta code {{
  background: var(--lf-card); border: 1px solid var(--lf-border);
  border-radius: 4px; padding: 0 4px; font-size: 11px; color: var(--lf-text);
}}
.lf-invite-foot {{ font-size: 11px; color: var(--lf-muted); margin-top: 4px; opacity: 0.9; }}

/* ---- 云端候客厅 ---- */
.lf-lobby-title {{
  font-size: 21px; font-weight: 700; color: var(--lf-primary);
  margin: 4px 0 8px; letter-spacing: 0.4px;
}}
.lf-lobby-pills {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 12px; }}

/* ---- 主区导引条 / 欢迎卡 / 文献键值行 / 术语词条 ---- */
.lf-mode-hint {{
  display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center;
  margin: 2px 0 12px; padding: 8px 12px;
  background: var(--lf-bg2); border: 1px solid var(--lf-border);
  border-radius: 10px; font-size: 12.5px; color: var(--lf-muted); line-height: 1.55;
}}
.lf-mode-hint strong {{ color: var(--lf-text); }}

.lf-hero-title {{ font-size: 16px; font-weight: 700; color: var(--lf-text); margin-bottom: 4px; }}
.lf-hero-desc {{ font-size: 13px; color: var(--lf-muted); line-height: 1.6; margin-bottom: 8px; }}
.lf-hero-pills {{ display: flex; flex-wrap: wrap; gap: 6px; }}

.lf-kv-row {{
  display: flex; gap: 8px; align-items: baseline;
  padding: 3px 0; font-size: 12.5px; line-height: 1.5;
  border-bottom: 1px dashed var(--lf-border);
}}
.lf-kv-row:last-of-type {{ border-bottom: none; }}
.lf-kv-key {{
  flex-shrink: 0; font-weight: 600; color: var(--lf-primary);
  min-width: 72px;
}}
.lf-kv-val {{ color: var(--lf-text); word-break: break-word; }}

.lf-glossary-item {{
  padding: 7px 0; border-bottom: 1px dashed var(--lf-border);
}}
.lf-glossary-item:last-child {{ border-bottom: none; }}
.lf-glossary-term {{ font-size: 13px; font-weight: 600; color: var(--lf-text); }}
.lf-glossary-plain {{ font-size: 12px; color: var(--lf-text); opacity: 0.9; margin: 2px 0; line-height: 1.45; }}
.lf-glossary-tip {{ font-size: 11.5px; color: var(--lf-muted); line-height: 1.4; }}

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

/* ---- 手机端：吉祥物图不溢出、触控面积放大、长代码不撑破 ---- */
@media (max-width: 768px) {{
  .block-container {{ padding-top: 1.1rem; }}
  .lf-brand-avatar {{ width: 40px; height: 40px; }}
  .lf-brand-name {{ font-size: 17px; }}
  [data-testid="stImage"] img {{ max-width: 100%; height: auto; }}
  [data-testid="stPopover"] button {{ min-width: 36px; min-height: 36px; padding: 4px 10px; }}
  [data-testid="stButton"] button,
  [data-testid="stDownloadButton"] button {{ min-height: 38px; }}
  [data-testid="stCodeBlock"] pre,
  [data-testid="stCode"] pre {{
    white-space: pre-wrap !important;
    overflow-wrap: anywhere !important;
  }}
  .lf-kv-row {{ flex-direction: column; gap: 2px; }}
  .lf-kv-key {{ min-width: 0; }}
}}
</style>
"""
    return css
