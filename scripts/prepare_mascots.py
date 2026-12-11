# -*- coding: utf-8 -*-
"""吉祥物素材预处理管线：外围泛洪去白底 + 边缘羽化 + 统一缩放 + 头像/图标派生。

用法：
    python scripts/prepare_mascots.py

输入：assets/raw/{hero,empty,done,reading,search,idea}.webp
输出：assets/mascot_{name}.webp ×6（最长边 ≤720、真透明、单张 ≤250KB）
      assets/mascot_avatar.png（256×256，hero 上半身头像）
      assets/favicon.png（128×128）

去背防误伤约束（任务包硬性要求）：
- 严禁全图颜色阈值直接抠白（会把白衬衫衣领、眼神高光、书页、放大镜反光全部镂空）。
- 必须从图像边缘向内做「外围泛洪填充」：只有与图像边界连通的近白区域才判为背景。
  角色内部白色细节与边界不连通，因此天然保留。
- hero.webp 原图已带完整 Alpha 透明通道（四角 alpha=0），直通不做二次抠图。
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

BASE = Path(__file__).resolve().parent.parent
RAW_DIR = BASE / "assets" / "raw"
OUT_DIR = BASE / "assets"

MASCOTS = ("hero", "empty", "done", "reading", "search", "idea")

MAX_SIDE = 720          # 输出最长边
WEBP_MAX_BYTES = 250 * 1024   # 单张 WebP 体积上限
WEBP_QUALITY = 88
FEATHER_ERODE = 3       # 边缘先腐蚀 1px（MinFilter 核大小），吃掉白边
FEATHER_BLUR = 1.1      # 再高斯羽化，柔化轮廓
WHITE_TOLERANCE = 30    # 泛洪阈值：与种子点色差 ≤ 该值视为背景近白

# 泛洪哨兵色：品红。填前先确认原图不含该色（含则换备用哨兵）。
_SENTINELS = [(255, 0, 255), (0, 255, 1), (1, 0, 254)]


def _pick_sentinel(img: Image.Image) -> tuple:
    """选一个原图中不存在的哨兵色，避免误标记角色像素。"""
    import numpy as np

    rgb = img.convert("RGB")
    # 只需采样粗缩略图即可判断哨兵色是否冲突（省内存）
    small = np.asarray(rgb.resize((256, 256)), dtype=np.int16)
    for cand in _SENTINELS:
        diff = np.abs(small - np.asarray(cand, dtype=np.int16)).max(axis=2)
        if int(diff.min()) > WHITE_TOLERANCE:
            return cand
    raise RuntimeError("未找到安全哨兵色")


def _diff(a: tuple, b: tuple) -> int:
    return max(abs(x - y) for x, y in zip(a, b))


def _edge_seeds(w: int, h: int) -> list:
    """四角 + 四边中点：确保任何与边界连通的白色区域都能被泛洪覆盖。"""
    return [
        (0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1),
        (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2),
    ]


def remove_background_exterior(img: Image.Image) -> Image.Image:
    """外围泛洪去白底：仅清除与图像边界连通的近白区域，返回 RGBA。"""
    rgb = img.convert("RGB")
    w, h = rgb.size
    sentinel = _pick_sentinel(rgb)
    work = rgb.copy()
    fill_kwargs = {"value": sentinel, "thresh": WHITE_TOLERANCE}
    filled_any = False
    for seed in _edge_seeds(w, h):
        seed_px = work.getpixel(seed)
        if _diff(seed_px, (255, 255, 255)) <= WHITE_TOLERANCE:
            ImageDraw.floodfill(work, seed, **fill_kwargs)
            filled_any = True
    if not filled_any:
        # 边界全非白色（异常输入）：保守起见原图直通为不透明
        return img.convert("RGBA")

    px = work.load()
    alpha = Image.new("L", (w, h), 255)
    alpha_px = alpha.load()
    # 哨兵色 → 透明；其余一律不透明（内部白色细节零接触）
    for y in range(h):
        for x in range(w):
            if px[x, y] == sentinel:
                alpha_px[x, y] = 0

    # 边缘柔化：先腐蚀 1px 吃掉残余白边，再高斯羽化
    alpha = alpha.filter(ImageFilter.MinFilter(FEATHER_ERODE))
    alpha = alpha.filter(ImageFilter.GaussianBlur(FEATHER_BLUR))

    out = img.convert("RGBA")
    out.putalpha(alpha)
    return out


def load_with_alpha(path: Path) -> Image.Image:
    """读取原图并判定是否需要去背：已带有效透明通道的直通（hero）。"""
    img = Image.open(path)
    img.load()
    if img.mode == "RGBA":
        alpha = img.getchannel("A")
        lo, hi = alpha.getextrema()
        if lo < 10 and hi > 240:  # 已有真透明（背景 alpha≈0）
            return img
    return remove_background_exterior(img)


def _solid_bbox(img: Image.Image, min_alpha: int = 128) -> tuple:
    """按有效 alpha（≥128）取角色真实外接框；羽化产生的微弱透明不参与统计。"""
    solid = img.getchannel("A").point(lambda a: 255 if a >= min_alpha else 0)
    return solid.getbbox() or (0, 0, img.width, img.height)


def trim_and_scale(img: Image.Image, max_side: int = MAX_SIDE, pad: int = 8) -> Image.Image:
    """按 Alpha 外接框裁切（留 8px 呼吸边）并等比缩放到最长边 ≤ max_side。"""
    bbox = _solid_bbox(img)
    if bbox:
        x0, y0, x1, y1 = bbox
        x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
        x1 = min(img.width, x1 + pad); y1 = min(img.height, y1 + pad)
        img = img.crop((x0, y0, x1, y1))
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1.0:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    return img


def make_avatar(hero: Image.Image, size: int = 256) -> Image.Image:
    """从去背 hero 自动裁上半身头像：水平居中于角色，自顶部取正方形（保留猫耳、学士帽与笑脸）。"""
    bbox = _solid_bbox(hero)
    if not bbox:
        bbox = (0, 0, hero.width, hero.height)
    bx0, by0, bx1, by1 = bbox
    char_w = bx1 - bx0
    char_h = by1 - by0
    # 头部区域：Q 版角色顶部约 58% 高度正方形，恰好框住学士帽 + 猫耳 + 完整笑脸
    side = min(char_w, max(1, int(char_h * 0.58)))
    cx = (bx0 + bx1) // 2
    left = max(0, min(hero.width - side, cx - side // 2))
    top = max(0, by0 - int(side * 0.03))  # 微上移，保住帽顶
    top = min(top, max(0, hero.height - side))
    crop = hero.crop((left, top, left + side, top + side))

    # 缩放铺满画布（留 3% 边距），贴到 size×size 透明画布居中
    inner = round(size * 0.97)
    scale = inner / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.alpha_composite(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
    return canvas


def save_webp_under_limit(img: Image.Image, path: Path) -> int:
    """保存 WebP；若超 250KB 逐级降质重存（保透明），返回最终字节数。"""
    quality = WEBP_QUALITY
    while True:
        img.save(path, format="WEBP", quality=quality, method=6, exact=False)
        size = path.stat().st_size
        if size <= WEBP_MAX_BYTES or quality <= 50:
            return size
        quality -= 6


def main() -> int:
    if not RAW_DIR.exists():
        print(f"[FAIL] 原图目录不存在：{RAW_DIR}")
        return 1
    results = []
    outputs = {}
    for name in MASCOTS:
        src = RAW_DIR / f"{name}.webp"
        if not src.exists():
            print(f"[FAIL] 缺少原图：{src}")
            return 1
        img = load_with_alpha(src)
        out = trim_and_scale(img)
        dest = OUT_DIR / f"mascot_{name}.webp"
        nbytes = save_webp_under_limit(out, dest)
        outputs[name] = out
        results.append((dest.name, out.size, nbytes))
        print(f"[OK] {dest.name}: {out.size[0]}x{out.size[1]}  {nbytes / 1024:.1f} KB")

    # 派生：上半身头像 + favicon（都源自去背 hero）
    avatar = make_avatar(outputs["hero"], 256)
    avatar_path = OUT_DIR / "mascot_avatar.png"
    avatar.save(avatar_path, format="PNG", optimize=True)
    results.append((avatar_path.name, avatar.size, avatar_path.stat().st_size))
    print(f"[OK] mascot_avatar.png: 256x256  {avatar_path.stat().st_size / 1024:.1f} KB")

    fav = avatar.resize((128, 128), Image.LANCZOS)
    fav_path = OUT_DIR / "favicon.png"
    fav.save(fav_path, format="PNG", optimize=True)
    results.append((fav_path.name, fav.size, fav_path.stat().st_size))
    print(f"[OK] favicon.png: 128x128  {fav_path.stat().st_size / 1024:.1f} KB")

    # 落地校验：8 个产出、有效 Alpha、体积达标
    ok = True
    for fname, size, nbytes in results:
        path = OUT_DIR / fname
        if not path.exists():
            print(f"[FAIL] 产出缺失：{path}")
            ok = False
            continue
        with Image.open(path) as check:
            check.load()
            if check.mode != "RGBA" or check.getchannel("A").getextrema()[0] > 10:
                print(f"[FAIL] {fname}: 无有效透明通道（mode={check.mode}）")
                ok = False
        if fname.endswith(".webp") and nbytes > WEBP_MAX_BYTES:
            print(f"[FAIL] {fname}: {nbytes} 字节超 250KB 上限")
            ok = False
    print("[PASS] 全部 8 个产出校验通过" if ok else "[FAIL] 存在校验失败项")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
