#!/usr/bin/env python
"""v2.3.1：本地签发特邀邀请码（纯标准库，不依赖 Streamlit / 第三方包）。

用法：
    python scripts/gen_invite.py --preset teacher --label "张老师"
    python scripts/gen_invite.py --preset moments --label "朋友圈体验"
    python scripts/gen_invite.py --label "李同学" --days 7 --daily-limit 10 --no-bypass
    python scripts/gen_invite.py --label "会议群" --per-session-limit 3 --daily-limit 60

密钥来源（按优先级）：环境变量 LITFINDER_INVITE_SECRET → 仓库根 .env 同名键 →
由 OWNER_PASSCODE 派生（与线上服务端同一套派生规则）。两者都没有则拒绝签发。
站点地址默认读 LITFINDER_PUBLIC_URL（可用 --base-url 覆盖）。
输出的 account_id 就是吊销用的 ID：把它加进 LITFINDER_REVOKED_INVITES 即可立即失效。

签名口径与网页端「站长发码器」完全一致：两边都只调 core.vip_auth.generate_invite_token()。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_dotenv(path: Path) -> None:
    """极简 .env 载入（只补未设置的键，不覆盖已有环境变量）。"""
    import os

    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, _, value = text.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def main() -> int:
    from core import vip_auth

    parser = argparse.ArgumentParser(description="签发 lit-finder 特邀邀请码")
    parser.add_argument("--preset", default="", choices=[""] + list(vip_auth.PRESET_KEYS),
                        help="场景预设（teacher/interviewer/classmate/moments）；不给则用下面的手填参数")
    parser.add_argument("--label", default="", help="称呼/备注，如「张老师」")
    parser.add_argument("--days", type=int, default=None, help="有效期天数（默认 30，或取预设值）")
    parser.add_argument("--daily-limit", type=int, default=None,
                        help="每日共享模型调用上限（默认 30，或取预设值）")
    parser.add_argument("--per-session-limit", type=int, default=None,
                        help="单会话防刷上限：0=不限制（默认取预设值；朋友圈预设为 5）")
    parser.add_argument("--bypass-queue", dest="bypass_queue", action="store_true", default=None,
                        help="无视云端在线人数上限直接放行（默认取预设值）")
    parser.add_argument("--no-bypass", dest="bypass_queue", action="store_false",
                        help="不享受直通，和普通访客一起排队")
    parser.add_argument("--base-url", default="",
                        help="站点地址，用于拼接免输直通链接（缺省读 LITFINDER_PUBLIC_URL）")
    parser.add_argument("--account-id", default="", help="自定义 account_id（默认随机 10 位 hex）")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")

    if not vip_auth.invite_secret():
        print("❌ 未找到签名密钥：请在 .env 配置 LITFINDER_INVITE_SECRET，"
              "或至少配置 OWNER_PASSCODE（将按其派生密钥）。", file=sys.stderr)
        return 2

    try:
        issued = vip_auth.generate_invite_token(
            args.label, days=args.days, daily_limit=args.daily_limit,
            per_session_limit=args.per_session_limit, bypass_queue=args.bypass_queue,
            account_id=args.account_id or None, base_url=args.base_url,
            preset_key=args.preset or "custom",
        )
    except RuntimeError as exc:
        print(f"❌ 签发失败：{exc}", file=sys.stderr)
        return 2

    src_text = {
        "env": "显式 LITFINDER_INVITE_SECRET（云端必须配同一串）",
        "derived": "由 OWNER_PASSCODE 派生（! 云端若另配了 LITFINDER_INVITE_SECRET 会验签失败）",
    }.get(vip_auth.invite_secret_source(), "未知")
    psl_text = (f"{issued.per_session_limit} 次/会话（防刷）"
                if issued.per_session_limit else "不限制（每个会话共用每日额度）")

    print("=" * 66)
    print("  lit-finder 特邀邀请码已签发")
    print("=" * 66)
    print(f"场景预设    : {issued.preset_key}")
    print(f"称呼        : {issued.label}")
    print(f"account_id  : {issued.account_id}   ← 吊销时填进 LITFINDER_REVOKED_INVITES")
    print(f"有效期      : {issued.days} 天（至 {time_text(issued.account.expires_at)}）")
    print(f"每日额度    : {issued.daily_limit} 次模型调用（缓存命中与 0-LLM 直查不扣次）")
    print(f"单会话限额  : {psl_text}")
    print(f"直通排队    : {'是（无视在线上限）' if issued.bypass_queue else '否'}")
    print(f"签发密钥    : {src_text}")
    print("-" * 66)
    print(f"邀请码      : {issued.token}")
    if issued.link:
        print(f"免输直通链接: {issued.link}")
    else:
        print("免输直通链接: （配 LITFINDER_PUBLIC_URL 或加 --base-url 可自动生成，"
              "形如 https://站点/?invite=<code>）")
    print("-" * 66)
    print("分享文案    :")
    print(issued.share_text)
    print("-" * 66)
    print(f"链接指纹    : {issued.fingerprint}（核对用，勿公开）")
    print("=" * 66)
    return 0


def time_text(epoch: int) -> str:
    import time

    return time.strftime("%Y-%m-%d %H:%M", time.localtime(epoch)) if epoch else "长期"


if __name__ == "__main__":
    raise SystemExit(main())
