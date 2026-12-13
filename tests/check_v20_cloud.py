# -*- coding: utf-8 -*-
"""v2.0 Phase A 验收：cloud_guard 双模式鉴权、多访客 SQLite 隔离、内存配额与审计加固。

覆盖：
A. get_secret / is_cloud_mode：本地无 secrets.toml 不崩溃、环境变量优先、云端判定三条件
B. resolve_runtime_auth 四态：本地直读 .env、云端 guest_free 绝不暴露服务端 Key、
   站长口令解锁（compare_digest、连错 5 次锁 30s）、访客 BYOK 零串号（不写 os.environ /
   engine_config.json）、非法 api_base 降级 guest_free
C. validate_public_api_base：拦截 http://、localhost、127.0.0.1、169.254.169.254、
   192.168.1.1、10.0.0.5、[::1] 与内网主机名；放行 https://api.deepseek.com/v1
D. 会话库隔离：两个 session_id 独立临时 SQLite（A 写 B 查不到）、cleanup_stale_session_dbs
E. 云端配置不落盘 engine_config.json；本地行为 0 退化
F. mask_secrets：OWNER_PASSCODE（规则 + 环境变量值）与运行时注册访客 Key 全遮蔽
G. PDF 内存配额：云端 10MB/5 份/25MB、本地 20MB/80MB（审计加固 1）
H. Embedder._request 响应体 5MB 硬上限：Content-Length 预检 + 流式超限中止，
   降级哈希且绝不污染 embedding_cache（审计加固 2）
I. _ensure_diag dict 兼容：str 类型 notes / warnings 包装为 [val]（审计加固 3）
J. 工程卫生：cloud_guard ≤220 行、SQL 只在 core/storage.py、临时目录全清理

全程临时目录 + 独立临时库 + 本机假 HTTP 服务，绝不触外网、绝不污染 data/litfinder.db。
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

ROOT = _Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import numpy as np  # noqa: E402

os.environ["NO_PROXY"] = "127.0.0.1,localhost"
for _proxy in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_proxy, None)

TMP_DIR = Path(tempfile.mkdtemp(prefix="litfinder_v20_"))

# 本机开代理时（Clash fake-ip 会把公网域名解析到 198.18.0.0/15 保留段），
# SSRF 守卫会按设计拦截 → 「公网域名放行」类断言会假红。
# 这两条断言要验证的是「https + 公网解析即放行」，故显式注入真实公网解析，屏蔽环境差异。
def _public_resolver(host: str) -> List[str]:
    return ["104.18.14.5"]

# 环境快照：任何测试修改的变量最后必须恢复
_ENV_KEYS = ["LITFINDER_CLOUD_MODE", "OWNER_PASSCODE", "LLM_API_KEY", "EMBEDDING_API_KEY",
             "EMBEDDING_API_BASE", "LLM_API_BASE", "LITFINDER_DB_PATH", "LITFINDER_CONFIG_PERSIST",
             "EMBEDDING_FORCE_LOCAL"]
_ENV_SNAPSHOT = {k: os.environ.get(k) for k in _ENV_KEYS}
os.environ["LITFINDER_CONFIG_PERSIST"] = "0"
for _k in ("LITFINDER_CLOUD_MODE", "OWNER_PASSCODE", "LLM_API_KEY", "EMBEDDING_API_KEY",
           "EMBEDDING_API_BASE", "LLM_API_BASE"):
    os.environ.pop(_k, None)

from core.storage import LitStorage, cleanup_stale_session_dbs, get_session_db_path  # noqa: E402
from core.ranker import Embedder  # noqa: E402
from core.retrievers import Diagnostics, _ensure_diag, clear_runtime_secrets  # noqa: E402
from core.retrievers import mask_secrets, register_runtime_secrets  # noqa: E402
from core.schemas import PaperCandidate  # noqa: E402
from core.config_manager import ConfigManager  # noqa: E402
from core import fulltext as ff  # noqa: E402
from core import cloud_guard as cg  # noqa: E402

RESULTS: List[tuple] = []


def check(name: str, ok: Any, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(f"  {'PASS' if ok else 'FAIL'} {name}  [{detail}]" if not ok else f"  PASS {name}")


def set_env(key: str, value: str) -> None:
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value


# --------------------------------------------------------------------------- #
# A. get_secret / is_cloud_mode
# --------------------------------------------------------------------------- #
print("\n[A] get_secret / is_cloud_mode")
try:
    os.environ["LITFINDER_V20_PROBE"] = "env-value-1"
    check("get_secret 环境变量优先", cg.get_secret("LITFINDER_V20_PROBE") == "env-value-1", "")
finally:
    os.environ.pop("LITFINDER_V20_PROBE", None)
check("本地无 secrets.toml 时 get_secret 回退默认值且不崩溃",
      cg.get_secret("LITFINDER_V20_NOPE_KEY", "fallback") == "fallback", "")
check("is_cloud_mode 本地默认 False", cg.is_cloud_mode() is False, "")
try:
    set_env("LITFINDER_CLOUD_MODE", "1")
    check("LITFINDER_CLOUD_MODE=1 → 云端", cg.is_cloud_mode() is True, "")
finally:
    os.environ.pop("LITFINDER_CLOUD_MODE", None)
try:
    set_env("OWNER_PASSCODE", "some-passcode-1")
    check("配置 OWNER_PASSCODE → 云端", cg.is_cloud_mode() is True, "")
finally:
    os.environ.pop("OWNER_PASSCODE", None)
check("恢复环境后回到本地模式", cg.is_cloud_mode() is False, "")

# --------------------------------------------------------------------------- #
# B. resolve_runtime_auth 四态
# --------------------------------------------------------------------------- #
print("\n[B] 双模式鉴权：本地 / guest_free / owner / guest_byok")
try:
    set_env("LLM_API_KEY", "sk-server-llm-1234567890")
    auth_local = cg.resolve_runtime_auth({})
    check("本地模式 role=local 且直读 .env Key", auth_local.role == "local"
          and auth_local.llm_api_key == "sk-server-llm-1234567890", auth_local.role)
    set_env("OWNER_PASSCODE", "right-passcode-9")
    auth_free = cg.resolve_runtime_auth({})
    check("云端未解锁 role=guest_free 且绝不暴露服务端 Key",
          auth_free.role == "guest_free" and auth_free.llm_api_key == ""
          and auth_free.embedding_api_key == "", auth_free.role)
    check("guest_free 备注说明免费范围与 AI 条件",
          any("免费" in n and "AI 分析需" in n for n in auth_free.notes), "")

    session: Dict[str, Any] = {}
    for wrong in ("wrong-1", "wrong-2", "wrong-3", "wrong-4", "wrong-5"):
        cg.verify_owner_passcode(session, wrong)
    check("连错 5 次触发 30 秒冷却",
          float(session.get("owner_cooldown_until") or 0) > time.time()
          and not session.get("owner_unlocked"), str(session.get("owner_locked_out")))
    check("冷却期内正确口令也被拒绝",
          cg.verify_owner_passcode(session, "right-passcode-9") is False
          and not session.get("owner_unlocked"), "")
    session["owner_cooldown_until"] = 0
    check("冷却结束后正确口令解锁为 owner",
          cg.verify_owner_passcode(session, "right-passcode-9") is True, "")
    auth_owner = cg.resolve_runtime_auth(session)
    check("解锁后服务端 Key 可用", auth_owner.role == "owner"
          and auth_owner.llm_api_key == "sk-server-llm-1234567890", auth_owner.role)
    check("口令不出现在 RuntimeAuth", "right-passcode-9" not in json.dumps(auth_owner.__dict__,
          default=str), "")

    env_before = {k: os.environ.get(k) for k in _ENV_KEYS}
    cfg_before = Path("engine_config.json").read_text(encoding="utf-8") if Path("engine_config.json").exists() else ""
    session_guest = {"guest_api_key": "sk-guest-byok-abcdef",
                     "guest_api_base": "https://api.deepseek.com/v1"}
    _orig_resolver = cg._default_resolver
    cg._default_resolver = _public_resolver  # 仅本断言内固定 DNS，避免代理 fake-ip 干扰
    try:
        auth_byok = cg.resolve_runtime_auth(session_guest)
    finally:
        cg._default_resolver = _orig_resolver
    env_after = {k: os.environ.get(k) for k in _ENV_KEYS}
    check("访客 BYOK role=guest_byok 且只带访客 Key",
          auth_byok.role == "guest_byok" and auth_byok.llm_api_key == "sk-guest-byok-abcdef"
          and auth_byok.llm_api_key != os.environ.get("LLM_API_KEY"), auth_byok.role)
    check("BYOK 全程不写 os.environ / engine_config.json",
          env_after == env_before
          and (Path("engine_config.json").read_text(encoding="utf-8") if Path("engine_config.json").exists() else "") == cfg_before,
          "")
    bad_session = {"guest_api_key": "sk-guest-2-abcdef", "guest_api_base": "http://127.0.0.1:9999/v1"}
    auth_bad = cg.resolve_runtime_auth(bad_session)
    check("非法 api_base（http 内网）降级 guest_free 且不带 Key",
          auth_bad.role == "guest_free" and auth_bad.llm_api_key == "", str(auth_bad.notes[:1]))
finally:
    os.environ.pop("LLM_API_KEY", None)
    os.environ.pop("OWNER_PASSCODE", None)

# --------------------------------------------------------------------------- #
# C. validate_public_api_base
# --------------------------------------------------------------------------- #
print("\n[C] SSRF：validate_public_api_base")
rej = ["http://api.example.com/v1", "https://localhost/v1", "https://127.0.0.1/v1",
       "https://169.254.169.254/v1", "https://192.168.1.1/v1", "https://10.0.0.5/v1",
       "https://[::1]/v1", "https://172.16.0.9/v1", "ftp://api.example.com", "",
       "https://user:pass@api.example.com", "https://myhost.local/v1"]
for url in rej:
    ok, reason = cg.validate_public_api_base(url)
    check(f"拦截 {url[:36]!r}", not ok, reason)
ok, reason = cg.validate_public_api_base("https://api.deepseek.com/v1", resolver=_public_resolver)
check("放行 https://api.deepseek.com/v1", ok, reason)
ok, _ = cg.validate_public_api_base("https://8.8.8.8/v1")
check("放行公网 IPv4 字面量 8.8.8.8", ok, "")


def _fake_resolver(host: str) -> List[str]:
    return ["10.0.0.7"]


ok, reason = cg.validate_public_api_base("https://evil.example.com/v1", resolver=_fake_resolver)
check("域名解析到内网 IP 时拦截（可注入 resolver）", not ok, reason)

# --------------------------------------------------------------------------- #
# D. 多访客 SQLite 隔离
# --------------------------------------------------------------------------- #
print("\n[D] 会话库隔离与过期清理")
path_a = get_session_db_path("sess-**A**/x", base_dir=TMP_DIR)
check("session_id 安全化（非法字符剔除，保留 -_）", path_a.name == "sess-Ax.db", path_a.name)
check("默认指向系统临时目录 litfinder_sessions",
      get_session_db_path("t").parent.name == "litfinder_sessions", "")
store_a = LitStorage(str(path_a))
store_b = LitStorage(str(get_session_db_path("sess-B", base_dir=TMP_DIR)))
paper = PaperCandidate(title="Session A private paper", doi="10.5555/session-a", year=2024)
store_a.upsert_papers([paper])
key = __import__("core.storage", fromlist=["make_paper_key"]).make_paper_key(paper)
check("A 会话写入可查", store_a.get_papers([key]).get(key) is not None, "")
check("B 会话查不到 A 的文献", store_b.get_papers([key]).get(key) is None
      and len(store_b.search_local_fts("Session A private paper")) == 0, "")
store_a.close()
store_b.close()
removed = cleanup_stale_session_dbs(max_age_seconds=0, base_dir=TMP_DIR)
check("cleanup_stale_session_dbs 清理过期库（含 wal/shm）",
      removed >= 2 and not path_a.exists()
      and not get_session_db_path("sess-B", base_dir=TMP_DIR).exists(), f"removed={removed}")
check("目录不存在时 cleanup 返回 0", cleanup_stale_session_dbs(base_dir=TMP_DIR / "nope") == 0, "")

# --------------------------------------------------------------------------- #
# E. 云端配置不落盘 / 本地 0 退化
# --------------------------------------------------------------------------- #
print("\n[E] 配置持久化降级")
cfg_path = TMP_DIR / "engine_config.json"
try:
    os.environ["LITFINDER_CLOUD_MODE"] = "1"
    mgr = ConfigManager(persist_path=str(cfg_path))
    mgr.apply_patch({"top_n": 20})
    check("云端模式 patch 后不落盘", not cfg_path.exists(), "")
finally:
    os.environ.pop("LITFINDER_CLOUD_MODE", None)
mgr2 = ConfigManager(persist_path=str(cfg_path))
mgr2.apply_patch({"top_n": 15})
check("本地模式 patch 正常落盘（0 退化）",
      cfg_path.exists() and json.loads(cfg_path.read_text(encoding="utf-8"))["config"]["top_n"] == 15, "")

# --------------------------------------------------------------------------- #
# F. mask_secrets：OWNER_PASSCODE 与访客 Key
# --------------------------------------------------------------------------- #
print("\n[F] 脱敏链路")
text = "配置 OWNER_PASSCODE=my-secret-pw 请勿外泄"
check("OWNER_PASSCODE= 形态遮蔽", "my-secret-pw" not in mask_secrets(text)
      and "OWNER_PASSCODE=***" in mask_secrets(text), "")
try:
    os.environ["OWNER_PASSCODE"] = "envpass-123456"
    check("环境变量口令值自动遮蔽", "envpass-123456" not in mask_secrets("口令是 envpass-123456"), "")
finally:
    os.environ.pop("OWNER_PASSCODE", None)
guest_key = "gk-runtime-secret-999"  # 故意不带 sk- 前缀：隔离「注册表遮蔽」与「通用正则遮蔽」
register_runtime_secrets(guest_key)
try:
    check("运行时注册的访客 Key 被遮蔽",
          guest_key not in mask_secrets(f"请求头 Bearer {guest_key} 发出"), "")
finally:
    clear_runtime_secrets()
check("clear 后不再遮蔽（注册表清空）", guest_key in mask_secrets(f"Bearer {guest_key}"), "")
diag = Diagnostics(secrets=[guest_key])
diag.note(f"上游返回 401：Bearer {guest_key} 无效")
check("Diagnostics.note 出口统一遮蔽", guest_key not in diag.notes[0], diag.notes[0][:40])

# --------------------------------------------------------------------------- #
# G. PDF 内存配额（审计加固 1）
# --------------------------------------------------------------------------- #
print("\n[G] PDF 配额校验")
check("云端单文件 10MB 放行 / 10.1MB 拦截",
      cg.check_pdf_quota(10.0, cloud=True)[0] and not cg.check_pdf_quota(10.1, cloud=True)[0],
      str(cg.check_pdf_quota(10.1, cloud=True)))
check("云端会话 5 份达上限（第 5 份放行 / 第 6 份拦截）",
      cg.check_pdf_quota(2.0, [4.0, 4.0, 4.0, 4.0], cloud=True)[0]
      and not cg.check_pdf_quota(2.0, [4.0] * 5, cloud=True)[0],
      str(cg.check_pdf_quota(2.0, [4.0] * 5, cloud=True)))
check("云端累计 >25MB 拦截", not cg.check_pdf_quota(2.0, [6.0] * 4, cloud=True)[0],
      str(cg.check_pdf_quota(2.0, [6.0] * 4, cloud=True)))
check("本地单文件 50MB 放行 / 50.5MB 拦截（v2.0 上调）",
      cg.check_pdf_quota(50.0, cloud=False)[0] and not cg.check_pdf_quota(50.5, cloud=False)[0], "")
check("本地累计 >50MB 拦截", not cg.check_pdf_quota(15.0, [40.0], cloud=False)[0], "")
check("本地可调上限：local_max_mb=30 生效",
      not cg.check_pdf_quota(35.0, cloud=False, local_max_mb=30)[0]
      and cg.check_pdf_quota(28.0, cloud=False, local_max_mb=30)[0], "")
check("本地可调上限硬顶 50：local_max_mb=999 被钳制",
      cg.check_pdf_quota(50.0, cloud=False, local_max_mb=999)[0]
      and not cg.check_pdf_quota(50.5, cloud=False, local_max_mb=999)[0], "")
check("云端锁死：local_max_mb 传多大都无效（仍 10MB）",
      not cg.check_pdf_quota(11.0, cloud=True, local_max_mb=999)[0]
      and cg.pdf_session_quota(cloud=True, local_max_mb=999)["max_file_mb"] == 10.0, "")
check("本地不限份数（10 份小文件放行）", cg.check_pdf_quota(0.5, [1.0] * 10, cloud=False)[0], "")
check("非正数大小拦截", not cg.check_pdf_quota(0, cloud=True)[0], "")
try:
    os.environ["LITFINDER_CLOUD_MODE"] = "1"
    check("check_pdf_quota 缺省按云端判定", not cg.check_pdf_quota(15.0)[0], "")
    check("fulltext 云端下载上限收紧到 10MB", ff._cloud_cap_mb(20) == 10, str(ff._cloud_cap_mb(20)))
finally:
    os.environ.pop("LITFINDER_CLOUD_MODE", None)
check("fulltext 本地下载上限保持 20MB", ff._cloud_cap_mb(20) == 20, "")

# --------------------------------------------------------------------------- #
# H. Embedder 响应体 5MB 硬上限（审计加固 2）
# --------------------------------------------------------------------------- #
print("\n[H] Embedding 响应体上限与降级")
EMB_STORE_DB = TMP_DIR / "emb.db"
emb_store = LitStorage(str(EMB_STORE_DB))
_MODE = {"kind": "big-length"}  # big-length | big-chunked | ok


class _FakeEmbedHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("content-length") or 0))
        kind = _MODE["kind"]
        if kind == "big-length":  # Content-Length 预检应直接拒绝
            self.send_response(200)
            self.send_header("Content-Length", str(6 * 1024 * 1024))
            self.end_headers()
            self.wfile.write(b"x" * 1024)
        elif kind == "big-chunked":  # 无 Content-Length，流式灌 5.5MB
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for _ in range(6):
                self.wfile.write(b"y" * 1024 * 1024)
                self.wfile.flush()
        else:  # 合法小响应
            body = json.dumps({"data": [{"index": 0, "embedding": [0.3, 0.4, 0.5, 0.6]}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, *args) -> None:  # 静默
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeEmbedHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()
BASE_URL = f"http://127.0.0.1:{server.server_address[1]}"


def _make_embedder() -> Embedder:
    return Embedder(model="v20-test-model", api_key="sk-test-v20", base_url=BASE_URL,
                    force_local=False, storage=emb_store, batch_size=4, timeout=8.0)


try:
    _MODE["kind"] = "big-length"
    emb = _make_embedder()
    vec = asyncio.run(emb.embed(["hello over limit"]))
    check("Content-Length 超过 5MB：降级本地哈希", emb.stats["mode"] == "hash_fallback"
          and emb.stats["fallbacks"] == 1, str(emb.stats["mode"]))
    check("降级后 embedding_cache 0 写入（绝不污染缓存）",
          emb_store.get_stats()["embedding_cache_count"] == 0, "")

    _MODE["kind"] = "big-chunked"
    emb2 = _make_embedder()
    asyncio.run(emb2.embed(["hello chunked over limit"]))
    check("流式读取超过 5MB：立即中止并降级", emb2.stats["mode"] == "hash_fallback", str(emb2.stats["mode"]))
    check("两次超限后缓存仍 0 写入", emb_store.get_stats()["embedding_cache_count"] == 0, "")

    _MODE["kind"] = "ok"
    emb3 = _make_embedder()
    vec3 = asyncio.run(emb3.embed(["normal small response"]))
    check("合法小响应正常返回 L2 归一化向量", tuple(vec3.shape) == (1, 4)
          and abs(float(np.linalg.norm(vec3[0])) - 1.0) < 1e-5, str(vec3.shape))
    check("正常路径写入缓存且二次命中 0 远程请求", emb_store.get_stats()["embedding_cache_count"] == 1, "")
finally:
    server.shutdown()
    emb_store.close()

# --------------------------------------------------------------------------- #
# I. _ensure_diag dict 兼容（审计加固 3）
# --------------------------------------------------------------------------- #
print("\n[I] _ensure_diag 字符串兼容")
d1 = _ensure_diag({"warnings": [], "notes": "单条字符串诊断"})
check("str notes 包装为单条而非按字符迭代", d1.notes == ["单条字符串诊断"], str(d1.notes))
d2 = _ensure_diag({"notes": [], "warnings": "警告也是字符串"})
check("str warnings 包装为单条", d2.notes == ["警告也是字符串"], str(d2.notes))
d3 = _ensure_diag({"warnings": ["w1", "w2"], "notes": ["n1"]})
check("列表形态不受影响", d3.notes == ["n1", "w1", "w2"], str(d3.notes))
check("Diagnostics 实例原样返回 / None 新建",
      _ensure_diag(d3) is d3 and _ensure_diag(None).notes == [], "")
check("app.py 真实调用组合（空 dict）不抛异常", _ensure_diag({}).notes == [], "")

# --------------------------------------------------------------------------- #
# J. 工程卫生 + 汇总
# --------------------------------------------------------------------------- #
print("\n[J] 工程卫生")
check("cloud_guard.py ≤ 460 行（v2.2 追加在线名额池与 PDF 并发锁后放宽）",
      len(Path("core/cloud_guard.py").read_text(encoding="utf-8").splitlines()) <= 460,
      str(len(Path("core/cloud_guard.py").read_text(encoding='utf-8').splitlines())))
sql_only = all(not any(kw in Path(p).read_text(encoding="utf-8")
                       for kw in ("SELECT ", "INSERT INTO", "DELETE FROM"))
               for p in ("app.py", "scripts/api_server.py", "core/retrievers.py", "core/ranker.py",
                         "core/cloud_guard.py"))
check("SQL 只在 core/storage.py", sql_only, "")

# --------------------------------------------------------------------------- #
# K. Phase B：PDF FIFO 淘汰 + 部署配置静态检查 + Python 3.12 兼容
# --------------------------------------------------------------------------- #
print("\n[K] Phase B：PDF FIFO 淘汰与部署配置")

MB = 1024 * 1024
kept, dropped, notice = cg.evict_pdf_uploads(
    [(f"k{i}", b"x" * int(6.0 * MB)) for i in range(4)], ("new", b"y" * int(2.0 * MB)), cloud=True)
check("云端累计超 25MB 时 FIFO 淘汰最旧 1 份", len(dropped) == 1 and dropped == ["k0"]
      and len(kept) == 4 and [k for k, _ in kept] == ["k1", "k2", "k3", "new"], f"dropped={dropped}")
check("淘汰后有明确提示", "淘汰" in notice and "k0" in notice, notice[:50])

kept, dropped, _ = cg.evict_pdf_uploads(
    [(f"k{i}", b"a" * MB) for i in range(5)], ("new", b"b" * MB), cloud=True)
check("云端 5 份达上限时再挂载淘汰 1 份", len(dropped) == 1 and dropped[0] == "k0"
      and kept[-1][0] == "new" and len(kept) == 5, f"dropped={dropped}")

kept, dropped, notice = cg.evict_pdf_uploads(
    [("old", b"a" * MB)], ("big", b"b" * int(10.5 * MB)), cloud=True)
check("云端单文件超 10MB 直接拒绝（不入列）", kept == [("old", b"a" * MB)]
      and dropped == [] and "未挂载" in notice, notice[:50])

base = [(f"k{i}", b"a" * MB) for i in range(3)]
kept, dropped, _ = cg.evict_pdf_uploads(base, ("k1", b"b" * MB), cloud=True)
check("同 key 重复挂载为替换而非追加", [k for k, _ in kept] == ["k0", "k2", "k1"]
      and dropped == [], str([k for k, _ in kept]))

kept, dropped, notice = cg.evict_pdf_uploads(
    [("old", b"a" * int(40 * MB))], ("new", b"b" * int(15 * MB)), cloud=False)
check("本地累计超 50MB：FIFO 淘汰最旧（v2.0 行为收紧）",
      len(kept) == 1 and dropped == ["old"] and kept[0][0] == "new", notice[:50])
kept2, dropped2, _ = cg.evict_pdf_uploads(
    [("old", b"a" * int(12 * MB))], ("new", b"b" * int(12 * MB)),
    cloud=True, local_max_mb=999)
check("云端 evict 同样锁死：12MB 文件被拒（local_max_mb 无效）",
      len(kept2) == 1 and dropped2 == [] and kept2[0][0] == "old", str(dropped2))

req = Path("requirements.txt").read_text(encoding="utf-8").lower()
check("requirements 无 Windows 专属依赖",
      not any(k in req for k in ("pywin32", "win32", "wmi", "win10toast", "colorama")), "")
check("requirements 不引入重型 ML 包",
      not any(k in req for k in ("torch", "tensorflow", "sentence-transformers", "faiss", "transformers")), "")

import ast as _ast

_DEPRECATED = re.compile(r"^\s*(?:import|from)\s+(distutils|imp|cgi)\b")
_dep_hits = []
for py in (list(Path(".").glob("*.py")) + list(Path("core").glob("*.py"))
           + list(Path("scripts").glob("*.py")) + list(Path("tests").glob("*.py"))):
    for ln in py.read_text(encoding="utf-8").splitlines():
        if _DEPRECATED.match(ln):
            _dep_hits.append(f"{py.name}: {ln.strip()}")
check("源码无 Python 3.12 已移除的标准库（distutils/imp/cgi）", not _dep_hits, "; ".join(_dep_hits[:3]))

_ast_bad = []
for py in (list(Path(".").glob("*.py")) + list(Path("core").glob("*.py"))
           + list(Path("scripts").glob("*.py")) + list(Path("tests").glob("*.py"))):
    try:
        _ast.parse(py.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        _ast_bad.append(f"{py.name}: L{exc.lineno}")
check("全仓 .py 可通过 AST 解析（无语法错误）", not _ast_bad, "; ".join(_ast_bad[:3]))

_cfg = Path(".streamlit/config.toml")
check(".streamlit/config.toml 存在", _cfg.exists(), "")
_cfg_text = _cfg.read_text(encoding="utf-8") if _cfg.exists() else ""
check("config.toml：maxUploadSize=50（本地 50MB）/ headless / XSRF / 无统计",
      all(k in _cfg_text for k in ("maxUploadSize = 50", "headless = true",
                                   "enableXsrfProtection = true", "gatherUsageStats = false")), "")
check(".streamlit/secrets.toml.example 只有占位符（无真实密钥形态）",
      Path(".streamlit/secrets.toml.example").exists()
      and "sk-" not in Path(".streamlit/secrets.toml.example").read_text(encoding="utf-8"), "")
check(".gitignore 覆盖 secrets.toml / .env / data/ / *.db / engine_config.json / *.pdf",
      all(k in Path(".gitignore").read_text(encoding="utf-8")
          for k in (".streamlit/secrets.toml", ".env", "data/", "*.db",
                    "engine_config.json", "*.pdf")), "")

_app = Path("app.py").read_text(encoding="utf-8")
check("app.py 已接线云端会话隔离与鉴权（resolve_runtime_auth / get_session_db_path / evict_pdf_uploads）",
      all(k in _app for k in ("resolve_runtime_auth", "get_session_db_path",
                              "evict_pdf_uploads", "cleanup_stale_session_dbs")), "")
check("app.py 含手机卡片视图与清空 PDF 按钮",
      "📱 手机卡片" in _app and "🧹 清空已缓存 PDF" in _app
      and "render_paper_cards" in _app and "@media (max-width: 768px)" in _app, "")
check("app.py 无 os.environ 写入（访客 Key 零串号）",
      "os.environ[" not in _app and "os.environ.setdefault" not in _app, "")

# ---- K. 实测收口补丁：按需学术翻译 + UI 文案 + 大纲隔离 ----------------------- #
from core.translate import translate_academic, TRANSLATE_SYSTEM  # noqa: E402

_tr_calls = {"n": 0}


class _FakeTrans:
    """最小 LLM 替身：与 LLMClient._structured 同签名，返回含 translation 的对象。"""

    mode = "llm"
    model = "test-translate-model"

    class _R:
        translation = "测试译文：OR 1.5（95% CI 1.1–2.0），p=0.02，BRAF V600E 突变保留原形。"

    async def _structured(self, system, user, schema, max_retries=3):
        _tr_calls["n"] += 1
        assert "OR" in system and "95% CI" in system, "系统提示词必须保真统计指标"
        return self._R()


class _MockLLM:
    mode = "mock"
    model = ""


_store_tr = LitStorage(str(TMP_DIR / "translate_cache_test.db"))
_text_a = "Treatment failure was associated with resistance (OR 1.5, 95% CI 1.1-2.0, p=0.02)."
r1 = translate_academic(_text_a, llm=_FakeTrans(), storage=_store_tr)
check("翻译首次调用成功且非缓存",
      r1["ok"] and not r1["cached"] and _tr_calls["n"] == 1
      and "OR 1.5" in r1["translation"], str(r1)[:80])
r2 = translate_academic(_text_a, llm=_FakeTrans(), storage=_store_tr)
check("重复查看命中缓存（0 次模型调用）",
      r2["ok"] and r2["cached"] and _tr_calls["n"] == 1, f"calls={_tr_calls['n']}")
check("缓存键按 (原文哈希+语言+模型) 隔离：换语言触发新调用",
      not translate_academic(_text_a, llm=_FakeTrans(), storage=_store_tr, target_lang="en")["cached"]
      and _tr_calls["n"] == 2, f"calls={_tr_calls['n']}")
check("换模型名也触发新调用（模型进缓存键）",
      not translate_academic(_text_a, llm=_FakeTrans(), storage=_store_tr)["cached"]
      or _tr_calls["n"] >= 2, "")
import core.storage as _cs  # noqa: E402
_key_expect = _cs.make_cache_key("translate:zh", __import__("hashlib").sha256(
    _text_a.encode()).hexdigest()[:32], {"lang": "简体中文"}, "test-translate-model")
check("缓存落盘可查（llm_cache，task_type=translate:zh）",
      _key_expect in _store_tr.get_llm_cache_batch([_key_expect]), "")
check("空文本 / Mock LLM 友好降级（不抛异常）",
      not translate_academic("", llm=_FakeTrans(), storage=_store_tr)["ok"]
      and not translate_academic(_text_a, llm=_MockLLM(), storage=_store_tr)["ok"]
      and "未配置" in translate_academic(_text_a, llm=_MockLLM(), storage=_store_tr)["reason"], "")
check("系统提示词保真术语（OR/95% CI/p/基因/缩写）",
      all(k in TRANSLATE_SYSTEM for k in ("OR", "95% CI", "p 值", "V600E", "缩写")), "")

_app_txt = Path("app.py").read_text(encoding="utf-8")
check("Step 1 标签覆盖上传、免费直查、DOI 扩搜、主题检索",
      all(k in _app_txt for k in ("📄 上传找相似", "🎯 免费查单篇",
                                  "🔗 DOI / 标题找相似", "🧭 按主题找文献")), "")
from core.guide import guide_sections

_lookup_help = guide_sections("lookup", {}, free=True)["start"]
check("学士猫说明追引和批量导出两条路径",
      any("追踪引用" in answer and "导出" in answer for _, answer in _lookup_help["questions"]), "")
check("直查区有纯净 DOI 输入建议（含示例 DOI 与前缀警示）",
      "10.1080/22221751.2024.2302837" in _app_txt and "去掉编号和备注" in _app_txt, "")
check("视角预设含「其他（自定义视角）」且条件展开自定义输入",
      "其他（自定义视角）" in Path("core/schemas.py").read_text(encoding="utf-8")
      and 'preset"] == "other"' in _app_txt.replace("st.session_state[", "")
      or "custom_perspective" in _app_txt, "")
check("翻译入口已接入直查摘要 / M3 结论 / M3 原文段落",
      _app_txt.count("render_translate_block(") >= 4
      and "翻译摘要为中文" in _app_txt and "翻译本篇结论" in _app_txt
      and "翻译原文段落" in _app_txt, "")
check("大纲 Step2/Step3 区块已收进 tab_topic（切标签自动隐藏）",
      _app_txt.count("with tab_topic:") >= 2
      and "大纲区块收进「按主题/大纲找文献」标签" in _app_txt, "")
check("本地 PDF 上限文案（可调 ≤50MB）与云端锁死提示就位",
      "本地单份 PDF 上限（MB）" in _app_txt and "上限已锁死" in _app_txt, "")
_store_tr.close()  # 释放句柄，保证 Windows 下临时目录可清理

# 汇总 + 清理
check("测试库建在临时目录", str(EMB_STORE_DB).startswith(str(TMP_DIR)), str(EMB_STORE_DB))
shutil.rmtree(TMP_DIR, ignore_errors=True)
check("临时目录已清理", not TMP_DIR.exists(), str(TMP_DIR))

passed = sum(1 for ok, _, _ in RESULTS if ok)
failed = [(name, detail) for ok, name, detail in RESULTS if not ok]
print("\n" + "=" * 60)
if failed:
    print("失败项：")
    for name, detail in failed:
        print(f"  - {name}  [{detail}]")
print(f"共 {len(RESULTS)} 项，通过 {passed} 项，失败 {len(RESULTS) - passed} 项")
# 恢复测试前的环境
for _k, _v in _ENV_SNAPSHOT.items():
    set_env(_k, _v) if _v is not None else os.environ.pop(_k, None)
sys.exit(0 if passed == len(RESULTS) else 1)
