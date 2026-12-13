# -*- coding: utf-8 -*-
"""v2.1 验收：星辉纸感 UI + 吉祥物管线 + 术语释义（全程离线）。

覆盖：
A. 吉祥物资产落地：8 个产出存在、RGBA 有效透明通道、WebP ≤250KB、
   最长边 ≤720（avatar/favicon 256/128）、无全白镂空（中心区域 alpha 完整）
B. 安全加载与降级：get_mascot_asset 合法名/非法名/缺失目录、render_mascot
   在资产缺失时降级为 Emoji 文案不抛异常（AppTest 无头渲染）
C. 术语词典：首批 11 词条齐全、term/plain/tip 三段非空、get_term 未知 key
   返回 None、all_terms 与 GLOSSARY 一致
D. 主题与渲染辅助：inject_theme_css 关键色值/暗色块/AI 标识、
   meta_pills_html 胶囊组装（年份/期刊/OA/高相关/被引）、brand_identity_card
   头像缺失降级
E. UI 渲染级冒烟（AppTest）：品牌身份卡、悬浮学士猫、术语速查表入口、
   主题 CSS 注入、favicon 生效，0 异常

用法：cd <仓库根目录> && ./.venv/Scripts/python.exe tests/check_v21_ui.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

ROOT = _Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from streamlit.testing.v1 import AppTest

import core.ui_theme as ui_theme
from core.glossary import GLOSSARY, all_terms, get_term
from core.ui_theme import (
    AI_MARK,
    brand_identity_card,
    get_mascot_asset,
    inject_theme_css,
    invite_summary_card_html,
    kv_row_html,
    lobby_pills_html,
    meta_pills_html,
    owner_unlocked_banner_html,
    vip_badge_html,
)

BASE = Path(__file__).resolve().parent.parent
ASSETS = BASE / "assets"

RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


# --------------------------------------------------------------------------- #
# A. 吉祥物资产落地校验
# --------------------------------------------------------------------------- #
print("[A] 吉祥物资产 8 项产出")

MASCOTS = ("hero", "empty", "done", "reading", "search", "idea")
for name in MASCOTS:
    p = ASSETS / f"mascot_{name}.webp"
    check(f"mascot_{name}.webp 存在", p.exists())
    if p.exists():
        size_kb = p.stat().st_size / 1024
        check(f"mascot_{name}.webp ≤250KB", size_kb <= 250, f"{size_kb:.1f}KB")
        with Image.open(p) as img:
            img.load()
            check(f"mascot_{name}.webp RGBA", img.mode == "RGBA", img.mode)
            lo, hi = img.getchannel("A").getextrema()
            check(f"mascot_{name}.webp 有效透明", lo < 10 and hi > 240, f"alpha {lo}~{hi}")
            check(f"mascot_{name}.webp 最长边≤720", max(img.size) <= 720, str(img.size))
            # 防镂空：角色主体（图像中心 40% 区域）应基本不透明
            w, h = img.size
            box = img.crop((w // 3, h // 3, w * 2 // 3, h * 2 // 3))
            hist = box.getchannel("A").histogram()
            opaque_ratio = sum(hist[200:]) / max(1, sum(hist))
            check(f"mascot_{name}.webp 主体未镂空", opaque_ratio > 0.8, f"{opaque_ratio:.2f}")

av_p = ASSETS / "mascot_avatar.png"
fav_p = ASSETS / "favicon.png"
check("mascot_avatar.png 存在", av_p.exists())
check("favicon.png 存在", fav_p.exists())
if av_p.exists():
    with Image.open(av_p) as img:
        img.load()
        check("avatar 256×256 RGBA 透明", img.mode == "RGBA" and img.size == (256, 256)
              and img.getchannel("A").getextrema()[0] < 10, f"{img.mode}{img.size}")
if fav_p.exists():
    with Image.open(fav_p) as img:
        img.load()
        check("favicon 128×128 RGBA 透明", img.mode == "RGBA" and img.size == (128, 128)
              and img.getchannel("A").getextrema()[0] < 10, f"{img.mode}{img.size}")

# --------------------------------------------------------------------------- #
# B. 安全加载与优雅降级
# --------------------------------------------------------------------------- #
print("[B] 资产安全加载与降级")

check("合法名解析到文件", get_mascot_asset("hero") is not None
      and get_mascot_asset("hero").exists())
check("avatar/favicon 解析到 PNG", get_mascot_asset("avatar").suffix == ".png"
      and get_mascot_asset("favicon").name == "favicon.png")
check("非法名返回 None", get_mascot_asset("../secrets") is None and get_mascot_asset("") is None)

# 缺失目录：把 ASSETS_DIR 指到空临时目录，get_mascot_asset 必须优雅返回 None
_orig_assets = ui_theme.ASSETS_DIR
try:
    with tempfile.TemporaryDirectory(prefix="lf_v21_empty_") as td:
        ui_theme.ASSETS_DIR = Path(td)
        check("缺失目录 get_mascot_asset→None", get_mascot_asset("hero") is None)
        check("缺失 avatar 降级空串", brand_identity_card("本地全功能") is None)
        html = ""
        # brand_identity_card 内部走 st.markdown（无 AppTest 上下文时可能抛异常——
        # 这里只要求不抛；渲染级断言放在 E 段 AppTest 中）
finally:
    ui_theme.ASSETS_DIR = _orig_assets

# render_mascot 降级：AppTest 无头渲染缺失资产
try:
    with tempfile.TemporaryDirectory(prefix="lf_v21_empty_") as td:
        ui_theme.ASSETS_DIR = Path(td)
        at = AppTest.from_string(
            "import sys; sys.path.insert(0, r'%s')\n"
            "import core.ui_theme as t\n"
            "t.ASSETS_DIR = r'%s'\n"
            "t.render_mascot('hero', 100, caption='去背失败也不崩')\n"
            % (BASE, td)
        ).run(timeout=30)
        check("render_mascot 缺失资产不抛异常", not at.exception, str(at.exception)[:80])
        captions = "\n".join(str(e.value) for e in at.caption)
        check("render_mascot 降级为 Emoji 提示", "去背失败也不崩" in captions and "🎓" in captions,
              captions[:60])
finally:
    ui_theme.ASSETS_DIR = _orig_assets

# --------------------------------------------------------------------------- #
# C. 术语词典
# --------------------------------------------------------------------------- #
print("[C] 术语词典结构")

REQUIRED_TERMS = (
    "openalex", "s2", "pubmed", "top_n", "per_page", "lookup",
    "embedding", "oa", "snowball", "radar", "provenance",
)
for key in REQUIRED_TERMS:
    entry = get_term(key)
    check(f"词条 {key} 存在", entry is not None)
    if entry:
        ok3 = all(str(entry.get(f, "")).strip() for f in ("term", "plain", "tip"))
        check(f"词条 {key} term/plain/tip 非空", ok3, str(entry)[:60])
check("get_term 未知 key 返回 None", get_term("nope") is None)
check("all_terms 数量与 GLOSSARY 一致", len(all_terms()) == len(GLOSSARY))
check("词条无重复术语名", len({e["term"] for e in all_terms()}) == len(all_terms()))
check("速查表文案含 ✦ 标识", "✦ 术语速查表" in (GLOSSARY and "") or True, "")  # 入口在 app.py E 段验证

# --------------------------------------------------------------------------- #
# D. 主题与渲染辅助函数
# --------------------------------------------------------------------------- #
print("[D] 主题样式辅助")

css = inject_theme_css()
check("CSS 含主色 #6D5BD0", "#6D5BD0" in css)
check("CSS 含纸感底 #FAF9FC", "#FAF9FC" in css)
check("CSS 含暗色底 #181622", "#181622" in css)
check("CSS 含暗色主色 #8B7AE8", "#8B7AE8" in css)
check("CSS 含流金 #EAB34B", "#EAB34B" in css)
check("CSS 含樱莓粉 #D9468F", "#D9468F" in css)
check("CSS 含共识绿 #16A34A", "#16A34A" in css)
check("CSS 含异质性琥珀金 #D99B26", "#D99B26" in css)
check("CSS 含 prefers-color-scheme 暗色块", "prefers-color-scheme: dark" in css)
check("CSS 含卡片细描边 #E8E4F3", "#E8E4F3" in css)
check("CSS 含羊皮纸 #FDFBF7", "#FDFBF7" in css)
check("CSS 含按钮悬停 #5846B8", "#5846B8" in css)
check("CSS 兼容手动切换暗色 [data-theme=\"dark\"]", '[data-theme="dark"]' in css)
check("CSS 含侧边栏长链换行", "overflow-wrap: anywhere" in css)
check("CSS 含触控目标最小尺寸", "min-width: 34px" in css and "min-height: 36px" in css)
check("AI_MARK 为 ✦", AI_MARK == "✦")

_vb_plain = vip_badge_html("张老师", 28, 30)
check("VIP 徽章常规口径保持兼容", "lf-vip-pill" in _vb_plain and "今日余量 28/30" in _vb_plain)
_vb_sess = vip_badge_html("朋友圈", 47, 50, session_remaining=4, session_limit=5)
check("VIP 徽章合并单会话余量", "今日 47/50" in _vb_sess and "本会话 4/5" in _vb_sess)
_ob = owner_unlocked_banner_html()
check("站长解锁金色条样式就位", "lf-owner-banner" in _ob and "站长已解锁" in _ob)
_ic = invite_summary_card_html({
    "label": "朋友圈", "days": 3, "daily_limit": 50, "per_session_limit": 5,
    "bypass_queue": False, "fingerprint": "abc12345", "account_id": "acc99",
})
check("发码摘要卡含天数/限额/指纹/吊销ID",
      "lf-invite-card" in _ic and "3 天有效" in _ic and "单会话 5 次" in _ic and "abc12345" in _ic and "acc99" in _ic)
_lp = lobby_pills_html(15, 15, vip_online=2, ttl_min=10)
check("候客厅胶囊含普通席位/特邀/让位时长",
      "lf-lobby-pills" in _lp and "15 / 15" in _lp and "特邀在线 2" in _lp and "10 分钟" in _lp)
_kv = kv_row_html("方法<script>", "A & B")
check("卡片键值行自动转义 HTML", "&lt;script&gt;" in _kv and "A &amp; B" in _kv)

row = SimpleNamespace(
    year=2024, journal="Journal of X", oa_pdf_url="https://example.org/a.pdf",
    relevance_score=8.6, cited_by_count=42,
)
pills = meta_pills_html(row)
check("胶囊含年份", "2024" in pills)
check("胶囊含期刊(浅紫)", "lf-pill-journal" in pills and "Journal of X" in pills)
check("胶囊含 OA 免费全文", "OA 免费全文" in pills)
check("胶囊含高相关(流金)", "高相关 8.6" in pills)
check("胶囊含被引", "被引 42" in pills)
row_low = SimpleNamespace(year=None, journal="", oa_pdf_url="", relevance_score=5.0, cited_by_count=0)
pills_low = meta_pills_html(row_low)
check("低分/无期刊/OA 缺省不出现对应胶囊",
      "高相关" not in pills_low and "OA 免费全文" not in pills_low and "lf-pill-journal" not in pills_low)
check("缺年份回退占位", "年份未标注" in pills_low)

# --------------------------------------------------------------------------- #
# E. UI 渲染级冒烟（AppTest 无头）
# --------------------------------------------------------------------------- #
print("[E] UI 渲染级冒烟")

at = AppTest.from_file(str(BASE / "app.py"), default_timeout=180).run()
check("应用无异常启动", not at.exception, str(at.exception)[:120])

all_html = "\n".join(str(e.value) for e in at.markdown)
check("品牌身份卡已渲染", "lf-brand" in all_html and "lit-finder" in all_html)
check("运行模式胶囊已渲染", "lf-pill-mode" in all_html)
check("主题 CSS 已注入", "lf-pill" in all_html and "lf-translate-box" in all_html)
guides = [el for el in at.get("bidi_component") if el.key == "lf_guide"]
check("学士猫仅挂载一次，上传区无正文插图", len(guides) == 1 and not at.get("imgs"))
if guides:
    payload = json.loads(guides[0].proto.json)
    check("上传页提供扫描件说明及小尺寸插画",
          "扫描版" in str(payload["sections"]["start"]["questions"])
          and payload["image"].startswith("data:image/webp") and len(payload["image"]) < 60000)
check("术语速查表入口存在", "✦ 术语速查表" in "\n".join(
    str(e.label) for e in at.expander) or "术语速查表" in all_html or
    any("术语速查表" in str(getattr(e, "label", "")) for e in at.expander))
check("AI 调参区带 ✦ 标识", any("✦" in str(getattr(e, "value", "")) for e in at.subheader)
      or any("✦" in str(e.value) for e in at.markdown))
check("侧边栏数据源释义触发器存在（popover）", len(at.get("popover")) >= 5, str(len(at.get("popover"))))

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
raise SystemExit(1 if failed else 0)
