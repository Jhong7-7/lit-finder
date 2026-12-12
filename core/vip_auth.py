"""v2.2：特邀账户（VIP）授权 —— HMAC 邀请码 / 白名单 / 吊销 / 每日 LLM 配额（纯逻辑，无 UI）。

红线：
① 绝不返回或记录明文 API Key：本模块只回答「谁能用站长额度 + 今天还剩几次」，
   Key 仍由调用方从 Secrets 显式取出并只在 RuntimeAuth 内流转；
② 签名密钥不硬编码：优先 LITFINDER_INVITE_SECRET，缺失时从 OWNER_PASSCODE 经 SHA-256
   派生（两者都没有 = 不签发也不验签，直接拒绝，绝无「默认密钥」兜底）；
③ 校验码 / 过期时间 / 白名单比对一律 hmac.compare_digest + 恒定时间，异常一律判失败；
④ 每日配额按 (account_id, YYYY-MM-DD) 进程级计数 + threading.Lock，结算点只在
   「真正发起外部 LLM 请求」处（缓存命中 / 0-LLM 直查不扣次）。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets as _secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

TOKEN_PREFIX = "LF1"
DEFAULT_DAILY_LIMIT = 30
DEFAULT_VALID_DAYS = 30
_SIG_BYTES = 9  # 9 字节 → base64url 12 字符（短码，兼顾可读与抗暴力）


# --------------------------------------------------------------------------- #
# 签名密钥
# --------------------------------------------------------------------------- #
def invite_secret() -> bytes:
    """邀请码签名密钥：显式密钥优先，否则从站长口令派生；两者皆无返回 b""（拒绝签发/验签）。"""
    from core.cloud_guard import get_secret  # 延迟导入，避免与 cloud_guard 循环

    explicit = str(get_secret("LITFINDER_INVITE_SECRET") or "").strip()
    if explicit:
        return hashlib.sha256(explicit.encode("utf-8")).digest()
    passcode = str(get_secret("OWNER_PASSCODE") or "").strip()
    if passcode:
        # 派生而非复用：不同用途不同密钥，站长口令泄露不等于邀请码可伪造（反之亦然）
        return hashlib.sha256(("litfinder:invite:v1:" + passcode).encode("utf-8")).digest()
    return b""


def invite_secret_source() -> str:
    """签名密钥来源：env（显式配置）/ derived（按 OWNER_PASSCODE 派生）/ missing（都没有）。

    用于把「邀请码验签失败」定位到具体原因——云端的密钥来源与签发端不一致时，
    光说「链接无效」会让人误以为是过期或吊销。
    """
    from core.cloud_guard import get_secret

    if str(get_secret("LITFINDER_INVITE_SECRET") or "").strip():
        return "env"
    if str(get_secret("OWNER_PASSCODE") or "").strip():
        return "derived"
    return "missing"


def invite_secret_hint(source: str = "") -> str:
    """把密钥来源翻译成一句排查提示（绝不含任何密钥片段）。"""
    source = source or invite_secret_source()
    return {
        "env": "本端已配置 LITFINDER_INVITE_SECRET，但与签发端不一致（两端必须完全一致）",
        "derived": "本端未配置 LITFINDER_INVITE_SECRET，当前按 OWNER_PASSCODE 派生密钥，"
                   "与签发端不一致",
        "missing": "本端既无 LITFINDER_INVITE_SECRET 也无 OWNER_PASSCODE，无法验签",
    }.get(source, "签名密钥状态未知")


# --------------------------------------------------------------------------- #
# base64url / 签名
# --------------------------------------------------------------------------- #
def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64d(text: str) -> Optional[bytes]:
    padded = text + "=" * (-len(text) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except (ValueError, TypeError):
        return None


def _sign(payload_b64: str, key: bytes) -> str:
    return _b64e(hmac.new(key, payload_b64.encode("ascii"), hashlib.sha256).digest()[:_SIG_BYTES])


def _to_epoch(value: Any, *, end_of_day: bool = False) -> Optional[int]:
    """把纪元秒 / YYYY-MM-DD / ISO 时间统一成 int 纪元秒；无法解析返回 None。"""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    try:
        if len(text) == 10:  # YYYY-MM-DD
            day = datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            day = day + timedelta(days=1) if end_of_day else day
            return int(day.timestamp())
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return int(parsed.timestamp())
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# 账户
# --------------------------------------------------------------------------- #
@dataclass
class VipAccount:
    """一次特邀码校验通过后的账户视图（不含任何密钥）。"""

    account_id: str
    label: str = "特邀用户"
    daily_limit: int = DEFAULT_DAILY_LIMIT
    bypass_queue: bool = True
    expires_at: int = 0
    source: str = "token"  # token | whitelist
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "account_id": self.account_id, "label": self.label,
            "daily_limit": int(self.daily_limit), "bypass_queue": bool(self.bypass_queue),
            "expires_at": int(self.expires_at), "source": self.source,
        }


def _revoked_ids() -> set:
    from core.cloud_guard import get_secret

    raw = str(get_secret("LITFINDER_REVOKED_INVITES") or "")
    return {part.strip() for part in raw.replace(";", ",").split(",") if part.strip()}


def issue_invite(label: str, days: int = DEFAULT_VALID_DAYS, daily_limit: int = DEFAULT_DAILY_LIMIT,
                 bypass_queue: bool = True, account_id: Optional[str] = None,
                 now: Optional[float] = None, secret: Optional[bytes] = None) -> str:
    """签发邀请码：LF1.<base64url_payload>.<short_hmac_sig>。密钥缺失时抛 RuntimeError。"""
    key = invite_secret() if secret is None else secret
    if not key:
        raise RuntimeError("未配置 LITFINDER_INVITE_SECRET 且无 OWNER_PASSCODE，无法签发邀请码")
    now_ts = int(now if now is not None else time.time())
    days = max(1, int(days or DEFAULT_VALID_DAYS))
    payload = {
        "a": str(account_id or _secrets.token_hex(5)),  # 10 位 hex：吊销用
        "l": str(label or "特邀用户")[:40],
        "d": max(1, int(daily_limit or DEFAULT_DAILY_LIMIT)),
        "q": 1 if bypass_queue else 0,
        "e": now_ts + days * 86400,
        "i": now_ts,
    }
    body = _b64e(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return f"{TOKEN_PREFIX}.{body}.{_sign(body, key)}"


def parse_invite(token: str, *, now: Optional[float] = None,
                 secret: Optional[bytes] = None) -> Tuple[Optional[Dict[str, Any]], str]:
    """验签 + 解 payload：返回 (payload, 失败原因)。任何异常都归为失败，绝不抛。"""
    text = str(token or "").strip()
    if not text:
        return None, "邀请码为空"
    parts = text.split(".")
    if len(parts) != 3 or parts[0] != TOKEN_PREFIX:
        return None, "邀请码格式不正确"
    body, sig = parts[1], parts[2]
    key = invite_secret() if secret is None else secret
    if not key:
        return None, "服务端未配置邀请签名密钥"
    if not hmac.compare_digest(_sign(body, key), sig):
        return None, "邀请码签名校验未通过"
    raw = _b64d(body)
    if raw is None:
        return None, "邀请码内容无法解码"
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, "邀请码内容已损坏"
    if not isinstance(payload, dict) or not str(payload.get("a") or "").strip():
        return None, "邀请码内容不完整"
    exp = _to_epoch(payload.get("e"))
    now_ts = int(now if now is not None else time.time())
    if exp is None or now_ts >= exp:
        return None, "邀请码已过期"
    payload["e"] = exp
    return payload, ""


def _payload_to_account(payload: Dict[str, Any], source: str) -> VipAccount:
    return VipAccount(
        account_id=str(payload.get("a") or payload.get("account_id") or "").strip(),
        label=str(payload.get("l") or payload.get("label") or "特邀用户")[:40],
        daily_limit=max(1, int(payload.get("d") or payload.get("daily_limit") or DEFAULT_DAILY_LIMIT)),
        bypass_queue=bool(payload.get("q", payload.get("bypass_queue", True))),
        expires_at=int(_to_epoch(payload.get("e") or payload.get("expires")) or 0),
        source=source,
    )


# --------------------------------------------------------------------------- #
# 白名单（Secrets 表 / JSON 环境变量）
# --------------------------------------------------------------------------- #
def _secrets_section(name: str) -> Any:
    try:
        import streamlit as st  # 延迟导入：CLI / 单测不强依赖

        section = st.secrets.get(name, None)  # type: ignore[union-attr]
        return section
    except Exception:  # noqa: BLE001 —— 无 secrets.toml 时静默
        return None


def load_whitelist() -> List[Dict[str, Any]]:
    """读取白名单：优先 Secrets 的 [vip_accounts]，否则 LITFINDER_VIP_ACCOUNTS JSON。

    支持两种写法：{"<code>": {expires: ...}} 与 [{"code": "...", "expires": ...}]。
    任何解析失败都返回空表（宁可拒绝也不误放）。
    """
    entries: List[Dict[str, Any]] = []
    section = _secrets_section("vip_accounts")
    if section:
        try:
            data = dict(section.items()) if hasattr(section, "items") else section
        except Exception:  # noqa: BLE001
            data = None
        if isinstance(data, dict):
            for code, meta in data.items():
                item = dict(meta) if isinstance(meta, dict) else {"expires": meta}
                item.setdefault("code", str(code))
                entries.append(item)
        elif isinstance(data, (list, tuple)):
            entries.extend(dict(x) for x in data if isinstance(x, dict))
    raw_env = str(os.environ.get("LITFINDER_VIP_ACCOUNTS") or "").strip()
    if raw_env:
        try:
            parsed = json.loads(raw_env)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            for code, meta in parsed.items():
                item = dict(meta) if isinstance(meta, dict) else {"expires": meta}
                item.setdefault("code", str(code))
                entries.append(item)
        elif isinstance(parsed, list):
            entries.extend(dict(x) for x in parsed if isinstance(x, dict))
    return [e for e in entries if str(e.get("code") or "").strip()]


def _match_whitelist(code: str, entries: Iterable[Dict[str, Any]], now_ts: int) -> Optional[Dict[str, Any]]:
    """恒定时间比对全部条目（不提前 return，避免通过响应时间探测命中的位置）。"""
    hit: Optional[Dict[str, Any]] = None
    for entry in entries:
        if hmac.compare_digest(str(entry.get("code") or ""), code):
            hit = entry  # 继续跑完，保持遍历长度恒定
    return hit


def verify_vip_access(code: Any, *, now: Optional[float] = None,
                      whitelist: Optional[Sequence[Dict[str, Any]]] = None) -> Optional[VipAccount]:
    """双来源校验邀请码：A 白名单（Secrets / JSON）先试，B HMAC 短码。全部失败返回 None。"""
    text = str(code or "").strip()
    if not text:
        return None
    now_ts = int(now if now is not None else time.time())
    revoked = _revoked_ids()

    # ---- 来源 A：白名单 ---- #
    entries = list(whitelist) if whitelist is not None else load_whitelist()
    hit = _match_whitelist(text, entries, now_ts)
    if hit is not None:
        account_id = str(hit.get("account_id") or hit.get("id") or "").strip() \
            or hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
        if account_id in revoked:
            return None
        exp = _to_epoch(hit.get("expires") or hit.get("expires_at") or hit.get("exp"), end_of_day=True)
        if exp is not None and now_ts >= exp:
            return None
        return VipAccount(
            account_id=account_id,
            label=str(hit.get("label") or hit.get("name") or "特邀用户")[:40],
            daily_limit=max(1, int(hit.get("daily_limit") or DEFAULT_DAILY_LIMIT)),
            bypass_queue=bool(hit.get("bypass_queue", True)),
            expires_at=int(exp or 0),
            source="whitelist",
        )

    # ---- 来源 B：HMAC 短码 ---- #
    payload, _reason = parse_invite(text, now=now_ts)
    if not payload:
        return None
    if str(payload.get("a") or "") in revoked:
        return None
    return _payload_to_account(payload, "token")


# --------------------------------------------------------------------------- #
# 每日 LLM 调用配额（进程级单例 + Lock）
# --------------------------------------------------------------------------- #
class QuotaExceeded(RuntimeError):
    """当日特邀额度用尽：上层捕获后展示温和提示即可。"""


_COUNTS: Dict[str, Dict[str, int]] = {}
_COUNTS_LOCK = threading.Lock()


def today_key(now: Optional[float] = None) -> str:
    ts = time.time() if now is None else float(now)
    return time.strftime("%Y-%m-%d", time.localtime(ts))


def quota_status(account_id: str, daily_limit: int, *, now: Optional[float] = None) -> Dict[str, int]:
    """(已用, 上限, 剩余)；跨日自动归零，不保留历史日期键。"""
    day = today_key(now)
    with _COUNTS_LOCK:
        for stale in [k for k in _COUNTS if k != day]:
            _COUNTS.pop(stale, None)
        used = int((_COUNTS.get(day) or {}).get(str(account_id), 0))
    limit = max(1, int(daily_limit))
    return {"used": used, "limit": limit, "remaining": max(0, limit - used)}


def claim_llm_call(account_id: str, daily_limit: int, *, now: Optional[float] = None) -> Tuple[bool, Dict[str, int]]:
    """结算一次真实外呼：返回 (是否放行, 最新状态)。超限时不递增（不虚增用量）。"""
    status = quota_status(account_id, daily_limit, now=now)
    if status["remaining"] <= 0:
        return False, status
    day = today_key(now)
    with _COUNTS_LOCK:
        bucket = _COUNTS.setdefault(day, {})
        bucket[str(account_id)] = int(bucket.get(str(account_id), 0)) + 1
        used = bucket[str(account_id)]
    limit = status["limit"]
    return True, {"used": used, "limit": limit, "remaining": max(0, limit - used)}


def reset_quota(account_id: Optional[str] = None) -> None:
    """清空计数（单测 / 站长手动重置用；不暴露给前端）。"""
    with _COUNTS_LOCK:
        if account_id is None:
            _COUNTS.clear()
        else:
            for bucket in _COUNTS.values():
                bucket.pop(str(account_id), None)


def quota_message(account: VipAccount, status: Dict[str, int]) -> str:
    """超限时的人话提示。"""
    return (f"今日特邀额度已用完（{status['used']}/{status['limit']} 次模型调用）。"
            "明日 0 点自动恢复；如需继续，可在左侧「🧩 访客自备 API Key」填入自己的 Key，"
            "或使用无需模型的 0-LLM 功能（精准查单篇 / 引文滚雪球 / 本地库检索）。")


class QuotaLLM:
    """把 LLM 客户端包一层：只在真正外呼时结算 1 次每日配额。

    缓存命中 / 0-LLM 直查 / MockLLMClient 都不会经过 _structured，天然 0 扣次；
    其余所有功能都经由同一个 _structured，因此扣点唯一、不会重复计数。
    """

    def __init__(self, inner: Any, account: VipAccount) -> None:
        self._inner = inner
        self._account = account

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def _structured(self, *args: Any, **kwargs: Any) -> Any:
        allowed, status = claim_llm_call(self._account.account_id, self._account.daily_limit)
        if not allowed:
            raise QuotaExceeded(quota_message(self._account, status))
        return await self._inner._structured(*args, **kwargs)
