"""v2.0：云端双模式鉴权、SSRF 防护、资源配额（纯逻辑，无 UI）。

红线：① 访客 BYOK Key 只在 RuntimeAuth 中流转，绝不写 os.environ / engine_config.json /
SQLite / 全局单例；② 云端未过 OWNER_PASSCODE 绝不读部署方 Key（hmac.compare_digest，
连错 5 次锁 30 秒）；③ 访客 api_base 仅放行公网 https；④ PDF 配额：云端锁死单文件 10MB、
会话 5 份且 <=25MB（任何参数不可突破），本地单文件/累计最高 50MB（单文件可调、硬顶 50）。
v2.2 追加：⑤ 云端在线名额池（TTL 回收 / 满员拦截 / 站长·特邀直通 / 主动释放）；
⑥ PDF 重任务非阻塞信号量（异常安全释放，绝不把用户踢出会话）。
"""
from __future__ import annotations

import hmac
import ipaddress
import os
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

PDF_MAX_MB_CLOUD, PDF_MAX_MB_LOCAL = 10, 50
PDF_SESSION_MAX_FILES_CLOUD = 5
PDF_SESSION_MAX_TOTAL_MB_CLOUD, PDF_SESSION_MAX_TOTAL_MB_LOCAL = 25.0, 50.0
PDF_LOCAL_MAX_MB_LIMIT = 50  # 本地单文件上限的硬顶：任何调节通道不得超过此值


def pdf_session_quota(cloud: Optional[bool] = None,
                      local_max_mb: Optional[float] = None) -> Dict[str, float]:
    """当前模式的 PDF 配额：单文件上限 MB / 会话文件数上限 / 会话累计 MB 上限。

    云端模式强制锁死保守上限：local_max_mb 等任何外部参数一律忽略，不可被
    客户端输入、会话状态或调参参数突破；仅本地模式允许在 [1, PDF_LOCAL_MAX_MB_LIMIT]
    内调节单文件上限（None = 默认 50MB）。
    """
    if cloud is None:
        cloud = is_cloud_mode()
    if cloud:
        return {"max_file_mb": float(PDF_MAX_MB_CLOUD), "max_files": float(PDF_SESSION_MAX_FILES_CLOUD),
                "max_total_mb": PDF_SESSION_MAX_TOTAL_MB_CLOUD}
    file_mb = float(PDF_MAX_MB_LOCAL) if local_max_mb is None \
        else min(max(float(local_max_mb or 0), 1.0), float(PDF_LOCAL_MAX_MB_LIMIT))
    return {"max_file_mb": file_mb, "max_files": 1e9, "max_total_mb": PDF_SESSION_MAX_TOTAL_MB_LOCAL}


def check_pdf_quota(new_size_mb: float, existing_sizes_mb: Sequence[float] = (),
                    cloud: Optional[bool] = None,
                    local_max_mb: Optional[float] = None) -> Tuple[bool, str]:
    """校验「再挂载一份 PDF」是否越配额；返回 (ok, 人话原因)。"""
    q = pdf_session_quota(cloud, local_max_mb)
    size = float(new_size_mb or 0)
    if size <= 0:
        return False, "PDF 大小非法（0 或未知）"
    if size > q["max_file_mb"]:
        return False, f"单份 PDF 超过 {q['max_file_mb']:.0f}MB 上限（当前 {size:.1f}MB）"
    existing = [float(v or 0) for v in (existing_sizes_mb or ())]
    total = size + sum(existing)
    if total > q["max_total_mb"]:
        return False, f"会话累计 PDF 达 {total:.1f}MB，超过 {q['max_total_mb']:.0f}MB 配额"
    if 1 + len(existing) > q["max_files"]:
        return False, f"会话最多挂载 {q['max_files']:.0f} 份 PDF（已 {len(existing)} 份）"
    return True, ""


def evict_pdf_uploads(existing: Sequence[Tuple[str, bytes]], new: Tuple[str, bytes],
                      cloud: Optional[bool] = None,
                      local_max_mb: Optional[float] = None) -> Tuple[List[Tuple[str, bytes]], List[str], str]:
    """PDF 会话配额决策（纯函数）：返回 (保留列表, 淘汰 key 列表, 人话提示)。

    单文件超限直接拒绝（new 不入列）；总量/份数越限按 FIFO 淘汰最旧直到放下新文件
    （本地与云端一致严格执行）；同 key 重复挂载视为替换。
    """
    q = pdf_session_quota(cloud, local_max_mb)
    kept = [it for it in (existing or ()) if isinstance(it, tuple) and len(it) == 2]
    new_key, new_bytes = new
    kept = [(k, b) for k, b in kept if k != new_key]  # 同 key 重复挂载 = 替换
    new_mb = len(new_bytes or b"") / (1024 * 1024)
    if new_mb > q["max_file_mb"]:
        return kept, [], f"❌ 单份 PDF 超过 {q['max_file_mb']:.0f}MB 上限（当前 {new_mb:.1f}MB），未挂载"
    dropped: List[str] = []
    while kept and not check_pdf_quota(new_mb, [len(b) / (1024 * 1024) for _, b in kept],
                                       cloud, local_max_mb)[0]:
        dropped.append(kept.pop(0)[0])
    kept.append((new_key, new_bytes))
    notice = (f"为控制内存占用，已按 FIFO 自动淘汰最早上传的 {len(dropped)} 份 PDF："
              + "、".join(dropped[:3]) + ("…" if len(dropped) > 3 else "")) if dropped \
        else f"已挂载（{new_mb:.1f}MB）"
    return kept, dropped, notice


# ---- 密钥读取与模式判定 ---- #
def get_secret(key: str, default: str = "") -> str:
    """优先 os.environ，为空时安全尝试 st.secrets（无 secrets.toml / 无 streamlit 不崩溃）。"""
    value = os.environ.get(key)
    if value and str(value).strip(): return str(value)
    try:
        import streamlit as st  # 延迟导入：CLI / 单测环境不强依赖 Streamlit
        raw = st.secrets.get(key, None)
        if raw is not None and str(raw).strip(): return str(raw)
    except Exception:  # noqa: BLE001 —— 一律静默回退
        pass
    return default


# ---- SSRF 防护：访客自定义 api_base 只放行公网 https ---- #
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa", ".lan")


def _default_resolver(host: str) -> List[str]:
    """DNS 解析（离线 / 解析失败返回空列表 = 跳过该层校验，不阻断公网域名）。"""
    try:
        return [info[4][0] for info in socket.getaddrinfo(host, None)]
    except OSError:
        return []


def is_cloud_mode() -> bool:
    """云端模式判定：环境变量显式开启 / 配置了 OWNER_PASSCODE / 运行在 /mount/src。"""
    if str(os.environ.get("LITFINDER_CLOUD_MODE", "")).strip() == "1": return True
    if get_secret("OWNER_PASSCODE"): return True
    try:
        return Path.cwd().resolve().is_relative_to(Path("/mount/src"))
    except (OSError, ValueError):
        return False


def validate_public_api_base(url: str, resolver: Any = None) -> Tuple[bool, str]:
    """校验访客 api_base：必须 https 且解析结果不含回环 / 内网 / 链路本地 / 保留地址。"""
    text = str(url or "").strip()
    if not text: return False, "api_base 为空"
    parsed = urlparse(text)
    if parsed.scheme != "https": return False, "仅允许 https:// 地址"
    if parsed.username or parsed.password: return False, "不允许携带用户名/密码"
    host = str(parsed.hostname or "").strip().lower()
    if not host: return False, "缺少主机名"
    try:  # IPv4 / IPv6 字面量
        addr = ipaddress.ip_address(host)
    except ValueError:
        addr = None
    if addr is not None:
        return (True, "") if addr.is_global else (False, f"禁止回环 / 内网 / 保留地址：{host}")
    if host == "localhost" or host.endswith(_BLOCKED_HOST_SUFFIXES):
        return False, f"禁止内网主机名：{host}"
    resolve = resolver if resolver is not None else _default_resolver
    for ip_text in resolve(host):
        try:
            ip = ipaddress.ip_address(str(ip_text))
        except ValueError:
            continue
        if not ip.is_global:
            return False, f"域名解析到内网 / 保留地址：{ip}"
    return True, ""


# ---- 双模式鉴权 ---- #
_OWNER_MAX_FAILS, _OWNER_COOLDOWN_SECONDS = 5, 30.0


@dataclass
class RuntimeAuth:
    """一次会话解析出的运行时鉴权结果（密钥只存在于该实例，由调用方显式传递）。"""

    role: str = "guest_free"  # local | owner | vip | guest_byok | guest_free
    llm_api_key: str = ""
    embedding_api_key: str = ""
    llm_api_base: str = ""
    embedding_api_base: str = ""
    notes: List[str] = field(default_factory=list)


def verify_owner_passcode(session_state: Dict[str, Any], input_code: Any) -> bool:
    """站长口令校验：hmac.compare_digest 比对；连错 5 次锁 30 秒（冷却期内正确口令也拒绝）。"""
    expected = get_secret("OWNER_PASSCODE")
    if not expected: return False
    now = time.time()
    if now < float(session_state.get("owner_cooldown_until") or 0): return False
    if hmac.compare_digest(str(input_code or ""), str(expected)):
        session_state.update({"owner_fail_count": 0, "owner_cooldown_until": 0, "owner_unlocked": True})
        return True
    fails = int(session_state.get("owner_fail_count") or 0) + 1
    session_state["owner_fail_count"] = fails
    if fails >= _OWNER_MAX_FAILS:
        session_state["owner_cooldown_until"] = now + _OWNER_COOLDOWN_SECONDS
        session_state["owner_fail_count"] = 0
        session_state["owner_locked_out"] = True
    return False


def _vip_view(session_state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """读取会话里的特邀账户（兼容 VipAccount 对象与纯 dict，二者都只取非敏感字段）。"""
    raw = session_state.get("vip_account")
    if raw is None:
        return None
    if isinstance(raw, dict):
        return {
            "account_id": str(raw.get("account_id") or ""),
            "label": str(raw.get("label") or "特邀用户"),
            "daily_limit": int(raw.get("daily_limit") or 0),
        }
    return {
        "account_id": str(getattr(raw, "account_id", "") or ""),
        "label": str(getattr(raw, "label", "") or "特邀用户"),
        "daily_limit": int(getattr(raw, "daily_limit", 0) or 0),
    }


def _server_auth(auth: RuntimeAuth, session_state: Dict[str, Any]) -> RuntimeAuth:
    """owner：解锁服务端 Key；vip：站长额度但受限；guest_byok：只用访客 Key。"""
    if session_state.get("owner_unlocked"):
        auth.role = "owner"
        auth.llm_api_key = get_secret("LLM_API_KEY")
        auth.embedding_api_key = get_secret("EMBEDDING_API_KEY") or get_secret("LLM_API_KEY")
        auth.llm_api_base = get_secret("LLM_API_BASE")
        auth.embedding_api_base = get_secret("EMBEDDING_API_BASE")
        return auth
    vip = _vip_view(session_state)
    if vip is not None and vip["account_id"]:
        # 特邀：底层用站长 Key，但只在本进程内存中流转，前端与日志均无明文；
        # 额度由 vip_auth.claim_llm_call 在外呼点扣减，站长专属管理项一律不开放。
        auth.role = "vip"
        auth.llm_api_key = get_secret("LLM_API_KEY")
        auth.embedding_api_key = get_secret("EMBEDDING_API_KEY") or get_secret("LLM_API_KEY")
        auth.llm_api_base = get_secret("LLM_API_BASE")
        auth.embedding_api_base = get_secret("EMBEDDING_API_BASE")
        auth.notes.append(f"特邀通道：{vip['label']}（站长额度，按日限额，密钥不下发前端）")
        return auth
    llm_base = str(session_state.get("guest_api_base") or "").strip()
    emb_base = str(session_state.get("guest_embedding_api_base") or "").strip()
    for label, base in (("api_base", llm_base), ("embedding api_base", emb_base)):
        if base:
            ok, reason = validate_public_api_base(base)
            if not ok:
                auth.role = "guest_free"
                auth.notes.append(f"访客自定义 {label} 被拒绝（{reason}），降级为免 Key 模式")
                return auth
    key = str(session_state.get("guest_api_key") or "").strip()
    auth.role = "guest_byok"
    auth.llm_api_key = key
    auth.embedding_api_key = str(session_state.get("guest_embedding_api_key") or "").strip() or key
    auth.llm_api_base = llm_base.rstrip("/")
    auth.embedding_api_base = emb_base.rstrip("/")
    auth.notes.append("访客 BYOK：仅使用访客自带 Key，绝不回退站长 Key")
    return auth


def resolve_runtime_auth(session_state: Dict[str, Any]) -> RuntimeAuth:
    """按「本地 / 云端站长 / 云端访客 BYOK / 云端免 Key」四态解析本次会话鉴权。"""
    auth = RuntimeAuth()
    if not is_cloud_mode():
        auth.role = "local"
        auth.llm_api_key = get_secret("LLM_API_KEY")
        auth.embedding_api_key = get_secret("EMBEDDING_API_KEY") or get_secret("LLM_API_KEY")
        auth.llm_api_base = get_secret("LLM_API_BASE")
        auth.embedding_api_base = get_secret("EMBEDDING_API_BASE")
        return auth
    if (session_state.get("owner_unlocked") or _vip_view(session_state) is not None
            or str(session_state.get("guest_api_key") or "").strip()):
        return _server_auth(auth, session_state)
    auth.notes.append("可免费查论文、追踪引用和导出引文。AI 分析需邀请码或自己的 API Key。")
    return auth


# --------------------------------------------------------------------------- #
# v2.2：云端在线人数名额池（TTL）与 PDF 重任务并发锁
# 仅在 is_cloud_mode() 为 True 时由调用方启用；本地模式完全放行、零干扰。
# --------------------------------------------------------------------------- #
DEFAULT_MAX_ONLINE_USERS = 15
DEFAULT_SESSION_TTL_MIN = 10.0
DEFAULT_MAX_CONCURRENT_PDF = 2


def _env_positive_number(key: str, default: float, cast: Any = int) -> Any:
    """读正整数/正浮点配置：非法、缺失、<=0 一律回退默认值（绝不因配置错误放宽限制）。"""
    raw = str(get_secret(key) or "").strip()
    if not raw:
        return cast(default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return cast(default)
    if value <= 0:
        return cast(default)
    return cast(value)


def max_online_users() -> int:
    return max(1, int(_env_positive_number("LITFINDER_MAX_ONLINE_USERS", DEFAULT_MAX_ONLINE_USERS, int)))


def session_ttl_min() -> float:
    return float(max(1, int(_env_positive_number("LITFINDER_SESSION_TTL_MIN", DEFAULT_SESSION_TTL_MIN, int))))


def max_concurrent_pdf() -> int:
    return max(1, int(_env_positive_number("LITFINDER_MAX_CONCURRENT_PDF", DEFAULT_MAX_CONCURRENT_PDF, int)))


class OnlinePool:
    """会话 UUID 的 TTL 名额池：过期自动清退、满员拒绝、VIP/站长直通。

    线程安全：所有读写都在 self._lock 内完成，可在 Streamlit 的多线程脚本运行器下复用。
    """

    def __init__(self, capacity: Optional[int] = None, ttl_min: Optional[float] = None) -> None:
        self.capacity = max(1, int(capacity if capacity is not None else max_online_users()))
        self.ttl_min = float(ttl_min if ttl_min is not None else session_ttl_min())
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    # ---- 内部：清退过期会话 ---- #
    def _prune_locked(self, now: float) -> List[str]:
        deadline = now - self.ttl_min * 60.0
        stale = [sid for sid, meta in self._sessions.items() if float(meta.get("ts") or 0) < deadline]
        for sid in stale:
            self._sessions.pop(sid, None)
        return stale

    def _counts_locked(self) -> Tuple[int, int, int]:
        """返回 (在线总数, 特邀在线数, 直通在线数)。

        特权维度拆成两个标记，避免混用（沙盒实测发现非直通特邀被漏计）：
        - vip    = 本站特邀或站长（用于展示「特邀在线 n」）；
        - bypass = 无视普通席位上限直通（站长 / bypass_queue=True 的邀请码）。
        非直通特邀占普通席位、但必须算进特邀展示数。
        """
        online = len(self._sessions)
        vip = sum(1 for meta in self._sessions.values() if meta.get("vip"))
        bypass = sum(1 for meta in self._sessions.values() if meta.get("bypass"))
        return online, vip, bypass

    # ---- 对外 ---- #
    def admit(self, session_id: str, bypass: bool = False, vip: bool = False,
              now: Optional[float] = None) -> Dict[str, Any]:
        """登记 / 续期一个会话。返回 {admitted, online, capacity, vip_online, evicted, reason}。

        bypass=True 不看普通席位上限；vip=True 只影响统计，不改变席位限制。
        """
        sid = str(session_id or "").strip()
        ts = float(time.time() if now is None else now)
        flag_vip = bool(vip or bypass)
        if not sid:
            return {"admitted": False, "online": 0, "capacity": self.capacity,
                    "vip_online": 0, "evicted": [], "reason": "会话标识缺失"}
        with self._lock:
            evicted = self._prune_locked(ts)
            existing = self._sessions.get(sid)
            if existing is not None:  # 已在池中：续期（特权标记只升不降）
                existing["ts"] = ts
                existing["bypass"] = bool(existing.get("bypass")) or bool(bypass)
                existing["vip"] = bool(existing.get("vip")) or flag_vip
                online, vip_count, _ = self._counts_locked()
                return {"admitted": True, "online": online, "capacity": self.capacity,
                        "vip_online": vip_count, "evicted": evicted, "reason": ""}
            normal = sum(1 for meta in self._sessions.values() if not meta.get("bypass"))
            if bypass or normal < self.capacity:
                self._sessions[sid] = {"ts": ts, "bypass": bool(bypass), "vip": flag_vip}
                online, vip_count, _ = self._counts_locked()
                return {"admitted": True, "online": online, "capacity": self.capacity,
                        "vip_online": vip_count, "evicted": evicted, "reason": ""}
            online, vip_count, _ = self._counts_locked()
            return {"admitted": False, "online": online, "capacity": self.capacity,
                    "vip_online": vip_count, "evicted": evicted, "reason": "名额已满"}

    def release(self, session_id: str) -> bool:
        """主动离开并释放名额；返回是否真的释放了一个占位。"""
        with self._lock:
            return self._sessions.pop(str(session_id or "").strip(), None) is not None

    def status(self, now: Optional[float] = None) -> Dict[str, Any]:
        ts = float(time.time() if now is None else now)
        with self._lock:
            evicted = self._prune_locked(ts)
            online, vip, bypass = self._counts_locked()
        # 普通席位口径 = 所有未直通会话（含非直通特邀）→ 决定是否满员
        normal_online = online - bypass
        return {"online": online, "capacity": self.capacity, "vip_online": vip,
                "bypass_online": bypass, "normal_online": normal_online, "ttl_min": self.ttl_min,
                "full": normal_online >= self.capacity, "evicted": evicted}

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()


_POOL_SINGLETON: Optional[OnlinePool] = None
_POOL_SINGLETON_LOCK = threading.Lock()


def get_online_pool() -> OnlinePool:
    """进程级单例（threading.Lock 保护）：同一进程内所有会话共用一份名额池。"""
    global _POOL_SINGLETON
    with _POOL_SINGLETON_LOCK:
        if _POOL_SINGLETON is None:
            _POOL_SINGLETON = OnlinePool()
        return _POOL_SINGLETON


def reset_online_pool() -> None:
    """测试 / 配置变更后重建单例（不暴露给前端）。"""
    global _POOL_SINGLETON
    with _POOL_SINGLETON_LOCK:
        _POOL_SINGLETON = None


# ---- PDF 重任务并发锁：非阻塞信号量，异常安全释放 ---- #
_PDF_SEMS: Dict[int, threading.Semaphore] = {}
_PDF_SEMS_LOCK = threading.Lock()


def pdf_semaphore(limit: Optional[int] = None) -> threading.Semaphore:
    """按并发上限复用进程级信号量；上限变化时重建。"""
    cap = max(1, int(limit if limit is not None else max_concurrent_pdf()))
    with _PDF_SEMS_LOCK:
        sem = _PDF_SEMS.get(cap)
        if sem is None:
            sem = threading.Semaphore(cap)
            _PDF_SEMS[cap] = sem
        return sem


@contextmanager
def acquire_pdf_slot(limit: Optional[int] = None):
    """非阻塞获取 PDF 解析槽位：yield True=拿到 / False=已满；无论异常与否都安全释放。"""
    sem = pdf_semaphore(limit)
    acquired = bool(sem.acquire(blocking=False))
    try:
        yield acquired
    finally:
        if acquired:
            sem.release()


def pdf_slot_busy_message(wait_seconds: int = 10) -> str:
    """槽位满时的人话提示（不踢出用户，只让稍后重试）。"""
    return (f"当前有其他用户正在解析 PDF，为避免云端内存溢出，请约 {int(wait_seconds)} 秒后重试。"
            "0-LLM 功能（精准查单篇 / 引文滚雪球 / 本地库检索）不受影响。")


def run_in_pdf_slot(func: Any, limit: Optional[int] = None) -> Tuple[bool, Any, Any]:
    """在 PDF 槽位内执行 func：返回 (是否拿到槽位, 返回值, 异常)。

    槽位忙 → (False, None, None)；func 抛错 → (True, None, exc) 且槽位已释放；
    正常 → (True, value, None)。异常安全：finally 一定 release。
    """
    with acquire_pdf_slot(limit) as acquired:
        if not acquired:
            return False, None, None
        try:
            return True, func(), None
        except Exception as exc:  # noqa: BLE001 —— 交由调用方决定如何展示
            return True, None, exc
