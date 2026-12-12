"""v2.2：特邀账户（VIP）授权 —— HMAC 邀请码 / 白名单 / 吊销 / 每日 LLM 配额（纯逻辑，无 UI）。

红线：
① 绝不返回或记录明文 API Key：本模块只回答「谁能用站长额度 + 今天还剩几次」，
   Key 仍由调用方从 Secrets 显式取出并只在 RuntimeAuth 内流转；
② 签名密钥不硬编码：优先 LITFINDER_INVITE_SECRET，缺失时从 OWNER_PASSCODE 经 SHA-256
   派生（两者都没有 = 不签发也不验签，直接拒绝，绝无「默认密钥」兜底）；
③ 校验码 / 过期时间 / 白名单比对一律 hmac.compare_digest + 恒定时间，异常一律判失败；
④ 每日配额按 (account_id, YYYY-MM-DD) 进程级计数 + threading.Lock，结算点只在
   「真正发起外部 LLM 请求」处（缓存命中 / 0-LLM 直查不扣次）。

v2.3.1 追加（站长发码器）：
⑤ 签发口径唯一：命令行 scripts/gen_invite.py 与网页端「站长发码器」都只调
   generate_invite_token()，不可能出现两套签名/字段规则；
⑥ 可选单会话防刷 per_session_limit（payload 键 psl，缺省 0 = 不限制）：
   payload 里没有 psl 的旧邀请码一律按 0 解析，行为与 v2.2 完全一致（向后兼容）；
   计数键为 (account_id, session_id)，与每日共享额度分开计，两条线都不影响
   「缓存命中 / 0-LLM 直查不扣次」的既有结算点。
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
# v2.3.1：站长发码器的场景预设与分享文案（纯数据 + 纯函数，便于单测）
# --------------------------------------------------------------------------- #
INVITE_PRESETS: Dict[str, Dict[str, Any]] = {
    "teacher": {
        "name": "👨‍🏫 老师",
        "label": "老师专属",
        "days": 30,
        "daily_limit": 30,
        "per_session_limit": 0,
        "bypass_queue": True,
    },
    "interviewer": {
        "name": "💼 面试官",
        "label": "面试官体验",
        "days": 14,
        "daily_limit": 20,
        "per_session_limit": 0,
        "bypass_queue": True,
    },
    "classmate": {
        "name": "🎓 同学",
        "label": "同学试用",
        "days": 7,
        "daily_limit": 15,
        "per_session_limit": 0,
        "bypass_queue": False,
    },
    "moments": {
        "name": "🌐 朋友圈体验",
        "label": "朋友圈体验",
        "days": 3,
        "daily_limit": 50,       # 全池每日总熔断（同一链接的所有访问者共用一个 account_id）
        "per_session_limit": 5,  # 单会话防刷（每个浏览器会话各自计数）
        "bypass_queue": False,   # 遵守云端 15 人限流
    },
}
PRESET_KEYS = tuple(INVITE_PRESETS.keys())


def build_share_message(preset_key: str, label: str, days: int, daily_limit: int,
                        per_session_limit: int, url_or_code: str) -> str:
    """按场景生成可直接粘贴的分享文案（只含链接/邀请码，绝不含任何密钥或口令）。"""
    text = str(url_or_code or "").strip()
    days_i, daily_i, psl_i = int(days or 0), int(daily_limit or 0), int(per_session_limit or 0)
    if preset_key == "moments":
        return (
            "最近做了个医学文献检索与循证核验小工具 lit-finder，支持多库去重、双栏 PDF 抽三线表、"
            "中英对照翻译和引文防幻觉体检。\n"
            f"开了个 {days_i} 天限免体验入口（每人可免 Key 体验 {psl_i} 次 AI 功能，"
            f"0-LLM 精准查单篇不限次），欢迎点开试试、提提建议：\n{text}"
        )
    if preset_key == "teacher":
        return (
            f"老师您好，这是我做的医学文献检索与核验工具 lit-finder 的专属免密体验链接"
            f"（{days_i} 天有效，每日 {daily_i} 次，已开免排队通道），点开即可直接使用：\n{text}"
        )
    if preset_key == "interviewer":
        return (
            "您好，这是个人项目 lit-finder（医学文献检索与循证核验工作台）的专属免 Key 体验链接"
            f"（{days_i} 天有效，已开免排队通道），欢迎直接体验：\n{text}"
        )
    return (
        f"分享一个我做的医学文献检索小工具 lit-finder，点这个专属链接免输 Key 就能用"
        f"（{days_i} 天有效，每日 {daily_i} 次，命中缓存不扣次）：\n{text}"
    )


def public_base_url() -> str:
    """站点公开地址：读 LITFINDER_PUBLIC_URL（Secrets / 环境变量），非法或缺失返回 ""。"""
    from core.cloud_guard import get_secret

    return _normalize_base_url(get_secret("LITFINDER_PUBLIC_URL"))


def _normalize_base_url(base_url: Any) -> str:
    """把站点地址归一成 https://host[/path]（去空格、去末尾斜杠、缺协议补 https）。"""
    text = str(base_url or "").strip().rstrip("/")
    if not text:
        return ""
    if "://" not in text:
        text = "https://" + text
    return text


def build_invite_link(token: str, base_url: Any = "") -> str:
    """拼免输直通链接：优先入参，其次 LITFINDER_PUBLIC_URL；都没有则返回 ""。"""
    base = _normalize_base_url(base_url) or public_base_url()
    code = str(token or "").strip()
    if not base or not code:
        return ""
    return f"{base}/?invite={code}"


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
    per_session_limit: int = 0  # v2.3.1：单会话防刷上限，0 = 不限制（旧码即此值）
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "account_id": self.account_id, "label": self.label,
            "daily_limit": int(self.daily_limit), "bypass_queue": bool(self.bypass_queue),
            "expires_at": int(self.expires_at), "source": self.source,
            "per_session_limit": int(self.per_session_limit),
        }


def _revoked_ids() -> set:
    from core.cloud_guard import get_secret

    raw = str(get_secret("LITFINDER_REVOKED_INVITES") or "")
    return {part.strip() for part in raw.replace(";", ",").split(",") if part.strip()}


def issue_invite(label: str, days: int = DEFAULT_VALID_DAYS, daily_limit: int = DEFAULT_DAILY_LIMIT,
                 bypass_queue: bool = True, account_id: Optional[str] = None,
                 now: Optional[float] = None, secret: Optional[bytes] = None,
                 per_session_limit: int = 0) -> str:
    """签发邀请码：LF1.<base64url_payload>.<short_hmac_sig>。密钥缺失时抛 RuntimeError。

    per_session_limit > 0 时 payload 追加 "psl" 键；为 0 时不写该键，签出的字节与
    v2.2 完全一致（旧码新码同一套解析规则，任何一端升级都不影响已发出去的码）。
    """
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
    psl = max(0, int(per_session_limit or 0))
    if psl:  # 只在需要时写键：没有任何旧码会因为多一个键而改变验签结果
        payload["psl"] = psl
    body = _b64e(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return f"{TOKEN_PREFIX}.{body}.{_sign(body, key)}"


@dataclass
class IssuedInvite:
    """一次签发的完整结果（供命令行 / 网页发码器共用，绝不含密钥）。"""

    token: str
    account: VipAccount
    label: str
    days: int
    daily_limit: int
    per_session_limit: int
    bypass_queue: bool
    preset_key: str = "custom"
    link: str = ""
    share_text: str = ""
    account_id: str = ""
    fingerprint: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "token": self.token, "account_id": self.account_id, "label": self.label,
            "days": self.days, "daily_limit": self.daily_limit,
            "per_session_limit": self.per_session_limit, "bypass_queue": self.bypass_queue,
            "preset_key": self.preset_key, "link": self.link,
            "expires_at": self.account.expires_at,
        }


def generate_invite_token(label: str, days: Optional[int] = None,
                          daily_limit: Optional[int] = None,
                          per_session_limit: Optional[int] = None,
                          bypass_queue: Optional[bool] = None,
                          account_id: Optional[str] = None, base_url: str = "",
                          preset_key: str = "custom", now: Optional[float] = None,
                          secret: Optional[bytes] = None) -> IssuedInvite:
    """统一签发入口：命令行与网页发码器都走这里，签名/字段/文案口径只此一份。

    参数为 None 时取 preset_key 对应预设值，再回落到全局默认；显式传值优先
    （发码器里用户改过的数字就是显式值）。自动自检，签不出来能验回就抛 RuntimeError。
    """
    preset = INVITE_PRESETS.get(str(preset_key or ""), {})
    label_final = str(label or preset.get("label") or "特邀用户")[:40]
    days_i = max(1, int(days if days is not None else preset.get("days") or DEFAULT_VALID_DAYS))
    daily_i = max(1, int(daily_limit if daily_limit is not None
                         else preset.get("daily_limit") or DEFAULT_DAILY_LIMIT))
    psl_i = max(0, int(per_session_limit if per_session_limit is not None
                       else preset.get("per_session_limit") or 0))
    bypass = bool(bypass_queue if bypass_queue is not None
                  else preset.get("bypass_queue", True))

    token = issue_invite(label_final, days=days_i, daily_limit=daily_i,
                         bypass_queue=bypass, account_id=account_id, now=now, secret=secret,
                         per_session_limit=psl_i)
    account = verify_vip_access(token, now=now, whitelist=[], secret=secret)
    if account is None:  # 自检：密钥 / 时钟异常时宁可报错，也不把废码发出去
        raise RuntimeError("自检失败：刚签发的邀请码无法通过验签，请检查签名密钥与系统时间")
    link = build_invite_link(token, base_url)
    share = build_share_message(preset_key, label_final, days_i, daily_i, psl_i, link or token)
    return IssuedInvite(
        token=token, account=account, label=label_final, days=days_i, daily_limit=daily_i,
        per_session_limit=psl_i, bypass_queue=bypass, preset_key=str(preset_key or "custom"),
        link=link, share_text=share, account_id=account.account_id,
        fingerprint=hashlib.sha256(token.encode("utf-8")).hexdigest()[:16],
    )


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
        # v2.3.1：旧码没有 psl 键 → 0（不限制），与 v2.2 行为完全一致
        per_session_limit=max(0, int(payload.get("psl") or 0)),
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
                      whitelist: Optional[Sequence[Dict[str, Any]]] = None,
                      secret: Optional[bytes] = None) -> Optional[VipAccount]:
    """双来源校验邀请码：A 白名单（Secrets / JSON）先试，B HMAC 短码。全部失败返回 None。

    secret 仅给单测 / 签发自检注入用；正常调用走 invite_secret()，绝不从前端传入。
    """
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
            per_session_limit=max(0, int(hit.get("per_session_limit") or 0)),
        )

    # ---- 来源 B：HMAC 短码 ---- #
    payload, _reason = parse_invite(text, now=now_ts, secret=secret)
    if not payload:
        return None
    if str(payload.get("a") or "") in revoked:
        return None
    return _payload_to_account(payload, "token")


# --------------------------------------------------------------------------- #
# LLM 调用配额（进程级单例 + Lock）：每日共享额度 + v2.3.1 单会话防刷
# --------------------------------------------------------------------------- #
class QuotaExceeded(RuntimeError):
    """额度用尽（今日共享额度 / 本次会话体验额度）：上层捕获后展示温和提示即可。"""


_COUNTS: Dict[str, Dict[str, int]] = {}          # day -> {account_id: 已用}
_SESSION_COUNTS: Dict[str, Dict[str, int]] = {}  # day -> {account_id\x1fsession_id: 已用}
_COUNTS_LOCK = threading.Lock()


def today_key(now: Optional[float] = None) -> str:
    ts = time.time() if now is None else float(now)
    return time.strftime("%Y-%m-%d", time.localtime(ts))


def _session_bucket_key(account_id: str, session_id: str) -> str:
    """(account_id, session_id) 复合键：同一账号的不同浏览器会话各算一份。"""
    return f"{account_id}\x1f{session_id}"


def _purge_stale_days_locked(day: str) -> None:
    for stale in [k for k in _COUNTS if k != day]:
        _COUNTS.pop(stale, None)
    for stale in [k for k in _SESSION_COUNTS if k != day]:
        _SESSION_COUNTS.pop(stale, None)


def quota_status(account_id: str, daily_limit: int, *, now: Optional[float] = None) -> Dict[str, int]:
    """(已用, 上限, 剩余)；跨日自动归零，不保留历史日期键。"""
    day = today_key(now)
    with _COUNTS_LOCK:
        _purge_stale_days_locked(day)
        used = int((_COUNTS.get(day) or {}).get(str(account_id), 0))
    limit = max(1, int(daily_limit))
    return {"used": used, "limit": limit, "remaining": max(0, limit - used)}


def session_quota_status(account_id: str, per_session_limit: int, session_id: str,
                         *, now: Optional[float] = None) -> Dict[str, int]:
    """单会话已用/上限/剩余；per_session_limit=0 或 session_id 为空时返回 enforced=False。"""
    psl = max(0, int(per_session_limit or 0))
    sid = str(session_id or "").strip()
    enforced = bool(psl) and bool(sid)
    used = 0
    if enforced:
        day = today_key(now)
        with _COUNTS_LOCK:
            _purge_stale_days_locked(day)
            used = int((_SESSION_COUNTS.get(day) or {}).get(
                _session_bucket_key(str(account_id), sid), 0))
    remaining = max(0, psl - used) if enforced else 0
    # used/limit/remaining 与 session_* 同义并列：quota_message 两种取法都能读到
    return {"used": used, "limit": psl, "remaining": remaining,
            "session_used": used, "session_limit": psl, "session_remaining": remaining,
            "enforced": 1 if enforced else 0}


def claim_llm_call_detailed(account_id: str, daily_limit: int, *, session_id: str = "",
                            per_session_limit: int = 0,
                            now: Optional[float] = None) -> Tuple[bool, Dict[str, int], str]:
    """结算一次真实外呼：返回 (是否放行, 最新状态, 触发原因)。

    原因取值："daily"（今日共享额度已满）/ "session"（本次会话体验额度用完）/ ""（放行）。
    检查与自增在同一把锁内完成，多线程也不会超发；超限时不递增（不虚增用量）。
    """
    day = today_key(now)
    limit = max(1, int(daily_limit))
    psl = max(0, int(per_session_limit or 0))
    sid = str(session_id or "").strip()
    enforce_session = bool(psl) and bool(sid)
    with _COUNTS_LOCK:
        _purge_stale_days_locked(day)
        daily_bucket = _COUNTS.setdefault(day, {})
        used = int(daily_bucket.get(str(account_id), 0))
        sess_bucket = _SESSION_COUNTS.setdefault(day, {})
        skey = _session_bucket_key(str(account_id), sid) if enforce_session else ""
        sess_used = int(sess_bucket.get(skey, 0)) if skey else 0
        status = {
            "used": used, "limit": limit, "remaining": max(0, limit - used),
            "session_used": sess_used, "session_limit": psl if enforce_session else 0,
            "session_remaining": max(0, psl - sess_used) if enforce_session else 0,
        }
        if used >= limit:  # 共享额度是硬熔断：池见底时对所有人一律拦下
            return False, status, "daily"
        if enforce_session and sess_used >= psl:
            return False, status, "session"
        used += 1
        daily_bucket[str(account_id)] = used
        if skey:
            sess_used += 1
            sess_bucket[skey] = sess_used
        status.update({
            "used": used, "remaining": max(0, limit - used),
            "session_used": sess_used,
            "session_remaining": max(0, psl - sess_used) if enforce_session else 0,
        })
    return True, status, ""


def claim_llm_call(account_id: str, daily_limit: int,
                   *, now: Optional[float] = None) -> Tuple[bool, Dict[str, int]]:
    """v2.2 兼容签名：只结算每日共享额度，返回 (是否放行, 最新状态)。"""
    allowed, status, _reason = claim_llm_call_detailed(account_id, daily_limit, now=now)
    return allowed, {"used": status["used"], "limit": status["limit"],
                     "remaining": status["remaining"]}


def reset_quota(account_id: Optional[str] = None) -> None:
    """清空计数（单测 / 站长手动重置用；不暴露给前端）。"""
    with _COUNTS_LOCK:
        if account_id is None:
            _COUNTS.clear()
            _SESSION_COUNTS.clear()
        else:
            for bucket in list(_COUNTS.values()) + list(_SESSION_COUNTS.values()):
                bucket.pop(str(account_id), None)
            for day_bucket in _SESSION_COUNTS.values():
                for key in [k for k in day_bucket if k.startswith(f"{account_id}\x1f")]:
                    day_bucket.pop(key, None)


def quota_message(account: VipAccount, status: Dict[str, int], reason: str = "daily") -> str:
    """超限时的人话提示：区分「今日共享额度已满」与「本次体验额度用完」。"""
    if reason == "session":
        used = int(status.get("session_used", 0) or 0)
        limit = int(status.get("session_limit", 0) or getattr(account, "per_session_limit", 0) or 0)
        return (f"您本次体验额度已用完（本会话 {used}/{limit} 次 AI 调用）。"
                "0-LLM 精准直查（查单篇不限次）、引文滚雪球、本地库检索仍可免费使用；"
                "如需继续用 AI 功能，可在左侧「🧩 访客自备 API Key」填入自己的 Key。")
    if int(getattr(account, "per_session_limit", 0) or 0) > 0:
        return (f"今日共享体验额度已满（{status['used']}/{status['limit']} 次，所有体验者共用这一池）。"
                "明日 0 点自动恢复；0-LLM 精准直查与引文滚雪球不受影响，"
                "也可在左侧「🧩 访客自备 API Key」填入自己的 Key 继续使用 AI 功能。")
    return (f"今日特邀额度已用完（{status['used']}/{status['limit']} 次模型调用）。"
            "明日 0 点自动恢复；如需继续，可在左侧「🧩 访客自备 API Key」填入自己的 Key，"
            "或使用无需模型的 0-LLM 功能（精准查单篇 / 引文滚雪球 / 本地库检索）。")


class QuotaLLM:
    """把 LLM 客户端包一层：只在真正外呼时结算 1 次配额（每日共享 + 单会话可选）。

    缓存命中 / 0-LLM 直查 / MockLLMClient 都不会经过 _structured，天然 0 扣次；
    其余所有功能都经由同一个 _structured，因此扣点唯一、不会重复计数。
    """

    def __init__(self, inner: Any, account: VipAccount, session_id: str = "") -> None:
        self._inner = inner
        self._account = account
        self._session_id = str(session_id or "")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def _structured(self, *args: Any, **kwargs: Any) -> Any:
        allowed, status, reason = claim_llm_call_detailed(
            self._account.account_id, self._account.daily_limit,
            session_id=self._session_id,
            per_session_limit=getattr(self._account, "per_session_limit", 0) or 0,
        )
        if not allowed:
            raise QuotaExceeded(quota_message(self._account, status, reason))
        return await self._inner._structured(*args, **kwargs)
