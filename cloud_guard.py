"""v2.0：云端双模式鉴权、SSRF 防护、资源配额（纯逻辑，无 UI）。

红线：① 访客 BYOK Key 只在 RuntimeAuth 中流转，绝不写 os.environ / engine_config.json /
SQLite / 全局单例；② 云端未过 OWNER_PASSCODE 绝不读部署方 Key（hmac.compare_digest，
连错 5 次锁 30 秒）；③ 访客 api_base 仅放行公网 https；④ PDF 配额：云端锁死单文件 10MB、
会话 5 份且 <=25MB（任何参数不可突破），本地单文件/累计最高 50MB（单文件可调、硬顶 50）。
"""
from __future__ import annotations

import hmac
import ipaddress
import os
import socket
import time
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

    role: str = "guest_free"  # local | owner | guest_byok | guest_free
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


def _server_auth(auth: RuntimeAuth, session_state: Dict[str, Any]) -> RuntimeAuth:
    """owner：解锁服务端 Key；guest_byok：只用访客 Key（api_base 不过关即降级 guest_free）。"""
    if session_state.get("owner_unlocked"):
        auth.role = "owner"
        auth.llm_api_key = get_secret("LLM_API_KEY")
        auth.embedding_api_key = get_secret("EMBEDDING_API_KEY") or get_secret("LLM_API_KEY")
        auth.llm_api_base = get_secret("LLM_API_BASE")
        auth.embedding_api_base = get_secret("EMBEDDING_API_BASE")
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
    if session_state.get("owner_unlocked") or str(session_state.get("guest_api_key") or "").strip():
        return _server_auth(auth, session_state)
    auth.notes.append("云端免 Key 模式：0-LLM 功能可用，付费 LLM 调用被拦截")
    return auth
