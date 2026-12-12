#!/usr/bin/env python
"""v2.2：本地签发特邀邀请码（纯标准库，不依赖 Streamlit / 第三方包）。

用法：
    python scripts/gen_invite.py --label "张老师" --days 30 --daily-limit 30
    python scripts/gen_invite.py --label "李同学" --days 7 --daily-limit 10 --no-bypass
    python scripts/gen_invite.py --label "王老师" --base-url https://xxx.streamlit.app/

密钥来源（按优先级）：环境变量 LITFINDER_INVITE_SECRET → 仓库根 .env 同名键 →
由 OWNER_PASSCODE 派生（与线上服务端同一套派生规则）。两者都没有则拒绝签发。
输出的 account_id 就是吊销用的 ID：把它加进 LITFINDER_REVOKED_INVITES 即可立即失效。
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
    parser = argparse.ArgumentParser(description="签发 lit-finder 特邀邀请码")
    parser.add_argument("--label", default="特邀用户", help="称呼/备注，如「张老师」")
    parser.add_argument("--days", type=int, default=30, help="有效期天数（默认 30）")
    parser.add_argument("--daily-limit", type=int, default=30, help="每日模型调用上限（默认 30）")
    parser.add_argument("--bypass-queue", dest="bypass_queue", action="store_true", default=True,
                        help="无视云端在线人数上限直接放行（默认开启）")
    parser.add_argument("--no-bypass", dest="bypass_queue", action="store_false",
                        help="不享受直通，和普通访客一起排队")
    parser.add_argument("--base-url", default="", help="站点地址，用于拼接免输直通链接")
    parser.add_argument("--account-id", default="", help="自定义 account_id（默认随机 10 位 hex）")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")

    import hashlib

    from core import vip_auth

    if not vip_auth.invite_secret():
        print("❌ 未找到签名密钥：请在 .env 配置 LITFINDER_INVITE_SECRET，"
              "或至少配置 OWNER_PASSCODE（将按其派生密钥）。", file=sys.stderr)
        return 2

    try:
        token = vip_auth.issue_invite(
            args.label, days=args.days, daily_limit=args.daily_limit,
            bypass_queue=args.bypass_queue, account_id=args.account_id or None,
        )
    except RuntimeError as exc:
        print(f"❌ 签发失败：{exc}", file=sys.stderr)
        return 2

    account = vip_auth.verify_vip_access(token)
    if account is None:  # 自检：签出来就要能验回，否则说明密钥/时钟异常
        print("❌ 自检失败：刚签发的邀请码无法通过验签，请检查 LITFINDER_INVITE_SECRET。", file=sys.stderr)
        return 3

    base = str(args.base_url or "").strip().rstrip("/")
    link = f"{base}/?invite={token}" if base else ""
    src_text = {
        "env": "显式 LITFINDER_INVITE_SECRET（云端必须配同一串）",
        "derived": "由 OWNER_PASSCODE 派生（! 云端若另配了 LITFINDER_INVITE_SECRET 会验签失败）",
    }.get(vip_auth.invite_secret_source(), "未知")

    print("=" * 66)
    print("  lit-finder 特邀邀请码已签发")
    print("=" * 66)
    print(f"称呼        : {account.label}")
    print(f"account_id  : {account.account_id}   ← 吊销时填进 LITFINDER_REVOKED_INVITES")
    print(f"有效期      : {args.days} 天（至 {time_text(account.expires_at)}）")
    print(f"每日额度    : {account.daily_limit} 次模型调用（缓存命中与 0-LLM 直查不扣次）")
    print(f"直通排队    : {'是（无视在线上限）' if account.bypass_queue else '否'}")
    print(f"签发密钥    : {src_text}")
    print("-" * 66)
    print(f"邀请码      : {token}")
    if link:
        print(f"免输直通链接: {link}")
    else:
        print("免输直通链接: （加 --base-url 可自动生成，形如 https://站点/?invite=<code>）")
    print("-" * 66)
    print(f"链接指纹    : {hashlib.sha256(token.encode()).hexdigest()[:16]}（核对用，勿公开）")
    print("=" * 66)
    return 0


def time_text(epoch: int) -> str:
    import time

    return time.strftime("%Y-%m-%d %H:%M", time.localtime(epoch)) if epoch else "长期"


if __name__ == "__main__":
    raise SystemExit(main())
