"""v2.2 本地沙盒实测（真实云端环境变量 + 多会话 AppTest + 真实 HTTP LLM + 真实线程 + 真实进程）。

阶段一：名额池 / 候客厅 / VIP 直通 / 主动让位 / PDF 并发锁（AppTest 多会话，共享进程级单例）
阶段二：特邀每日配额 —— 真实 LLMClient 打本地 mock HTTP 服务，验证缓存命中 0 外呼 0 扣次
阶段三：真实 streamlit 进程以云端环境变量启动，验证部署路径健康
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # scripts/ 的上一级 = 仓库根
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

TMP = Path(tempfile.mkdtemp(prefix="lf_sandbox_"))
os.environ["LITFINDER_CLOUD_MODE"] = "1"
os.environ["OWNER_PASSCODE"] = "sandbox-owner-2026"
os.environ["LITFINDER_INVITE_SECRET"] = "sandbox-invite-secret-7f3a"
os.environ["LITFINDER_MAX_ONLINE_USERS"] = "2"
os.environ["LITFINDER_SESSION_TTL_MIN"] = "10"
os.environ["LITFINDER_MAX_CONCURRENT_PDF"] = "2"
os.environ["LITFINDER_DB_PATH"] = str(TMP / "sandbox.db")
os.environ["LLM_API_KEY"] = "sk-sandbox-fake-key-for-live-test"
os.environ["EMBEDDING_API_KEY"] = "sk-sandbox-fake-key-for-live-test"

PASS, FAIL = [], []


def ok(name: str, cond: bool, detail: str = "") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail[:220]}]" if detail and not cond else ""))


class _MockLLM(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        type(self).calls += 1
        body = json.dumps({
            "id": "chatcmpl-sandbox", "object": "chat.completion", "created": 0,
            "model": "sandbox-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant",
                                     "content": json.dumps({"translation": "沙盒译文：OR 1.85（95% CI 1.20-2.84）"})}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


server = HTTPServer(("127.0.0.1", 0), _MockLLM)
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ["LLM_API_BASE"] = f"http://127.0.0.1:{server.server_port}/v1"

import core.cloud_guard as cg  # noqa: E402
import core.vip_auth as va  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(ROOT / "app.py")


def new_session(sid: str, query: dict | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["session_id"] = sid
    for k, v in (query or {}).items():
        at.query_params[k] = v
    return at


def texts(at: AppTest) -> str:
    chunks = []
    for bucket in ("markdown", "caption", "warning", "error", "info", "success", "title"):
        for item in getattr(at, bucket, []) or []:
            chunks.append(str(getattr(item, "value", "") or ""))
    return "\n".join(chunks)


print("\n=== 阶段 0：沙盒环境 ===")
print("cloud_mode:", cg.is_cloud_mode(), "| capacity:", cg.max_online_users(),
      "| ttl:", cg.session_ttl_min(), "| pdf:", cg.max_concurrent_pdf(), "| mock:", os.environ["LLM_API_BASE"])
ok("沙盒跑在云端模式", cg.is_cloud_mode() is True)
ok("容量/并发参数取自环境变量", cg.max_online_users() == 2 and cg.max_concurrent_pdf() == 2)

# --------------------------------------------------------------------------- #
print("\n=== 阶段 1：名额池 / 候客厅 / 邀请码 / PDF 锁 ===")
cg.reset_online_pool()

at1 = new_session("sandbox-s1").run()
ok("S1 普通会话1 渲染 0 异常", len(at1.exception) == 0, str([e.message for e in at1.exception[:2]]))
ok("S1 占位成功 online=1", cg.get_online_pool().status()["online"] == 1)
ok("S1 未出现候客厅", "云端排队候客厅" not in texts(at1))

at2 = new_session("sandbox-s2").run()
ok("S2 普通会话2 占满（online=2, full）",
   cg.get_online_pool().status()["online"] == 2 and cg.get_online_pool().status()["full"])

at3 = new_session("sandbox-s3").run()
t3 = texts(at3)
ok("S3 满员进候客厅", "云端排队候客厅" in t3)
ok("S3 候客厅显示普通席位口径（2 / 2）", "普通席位 2 / 2" in t3, t3[:400])
ok("S3 满员未占位（仍 online=2）", cg.get_online_pool().status()["online"] == 2)
ok("S3 未渲染主界面", not any("搭提纲" in str(m.value) for m in at3.markdown))
ok("S3 页面 0 异常", len(at3.exception) == 0, str([e.message for e in at3.exception[:2]]))

# 非直通特邀：满员时验证通过 ≠ 立刻进站，必须明确告知需等位
vip_limited = va.issue_invite("李同学", days=3, daily_limit=1, bypass_queue=False)
at3.text_input(key="lobby_code_in").set_value(vip_limited)
at3.button(key="btn_lobby_unlock").click().run()
t3b = texts(at3)
ok("S4 非直通特邀满员时仍在候客厅", "云端排队候客厅" in t3b)
ok("S4 但明确提示「身份已验证，需等位」", "身份已验证" in t3b and "普通席位已满" in t3b, t3b[:300])
ok("S4 未被误占普通席位", cg.get_online_pool().status()["online"] == 2)

# 真有人离开 → 候客厅刷新即可进站（验证文案承诺的闭环）
cg.get_online_pool().release("sandbox-s2")
at3.button(key="btn_lobby_refresh").click().run()
t3c = texts(at3)
ok("S4b 空位释放后点刷新成功进站", "云端排队候客厅" not in t3c)
ok("S4b 进站后显示特邀徽章", "专属通道" in t3c, t3c[:300])
st4 = cg.get_online_pool().status()
ok("S4b 非直通特邀占普通席位并单列计数", st4["vip_online"] == 1 and st4["normal_online"] == 2, str(st4))

# 补回一个普通会话，再次满员
at2b = new_session("sandbox-s2b").run()
ok("S4c 普通会话补位后再次满员", cg.get_online_pool().status()["full"] is True)

# bypass 特邀：满员也能直通，且不占普通席位
vip_bypass = va.issue_invite("张老师", days=30, daily_limit=30, bypass_queue=True)
at5 = new_session("sandbox-s5", query={"invite": vip_bypass}).run()
ok("S5 免输链接绕过满员直通", "云端排队候客厅" not in texts(at5))
ok("S5 免输登录提示出现", "已通过邀请链接进入" in texts(at5), texts(at5)[:300])
ok("S5 URL 邀请码已被清理", not str(at5.query_params.get("invite") or ""))
st5 = cg.get_online_pool().status()
ok("S5 bypass 计入特邀且超容放行（online>capacity）",
   st5["online"] == 3 and st5["vip_online"] == 2 and st5["normal_online"] == 2
   and st5["bypass_online"] == 1, str(st5))
ok("S5 普通席位仍判定为满（full=True，新普通用户仍排队）", st5["full"] is True)

at6 = new_session("sandbox-s6").run()
ok("S5b 满员下新普通会话仍被拦", "云端排队候客厅" in texts(at6))

at5b = new_session("sandbox-s5b", query={"invite": vip_bypass[:-2] + "XY"}).run()
t5b = texts(at5b)
ok("S5c 篡改邀请码被拒且候客厅可见原因", "云端排队候客厅" in t5b and "邀请链接无效" in t5b, t5b[:300])

# 主动让位 → 释放 → 候客厅的人进来
before = cg.get_online_pool().status()["online"]
rel = next((b for b in at1.button if "离开并释放" in str(b.label)), None)
ok("S6 侧边栏存在「离开并释放名额」", rel is not None)
if rel is not None:
    rel.click().run()
    after = cg.get_online_pool().status()["online"]
    ok("S6 点击后名额立即释放", after == before - 1, f"{before}->{after}")
    ok("S6 显示已离开停留页", "你已离开云端席位" in texts(at1))
    rejoin = next((b for b in at1.button if "重新排队" in str(b.label)), None)
    ok("S6 提供「重新排队进入」", rejoin is not None)
    at6.button(key="btn_lobby_refresh").click().run()
    ok("S6b 让位后候客厅的人成功补位", "云端排队候客厅" not in texts(at6))
    if rejoin is not None:
        rejoin.click().run()
        ok("S6c 重新排队后恢复占位", "你已离开云端席位" not in texts(at1))

# PDF 并发锁：真实线程抢占
from core.cloud_guard import acquire_pdf_slot  # noqa: E402

peak, cur, guard, results = 0, 0, threading.Lock(), []


def worker(i: int, boom: bool = False):
    global peak, cur
    with acquire_pdf_slot() as got:
        if not got:
            results.append((i, "busy"))
            return
        with guard:
            cur += 1
            peak = max(peak, cur)
        time.sleep(0.25)
        with guard:
            cur -= 1
        results.append((i, "boom" if boom else "ok"))
        if boom:
            raise RuntimeError("故意失败，验证 finally 释放")


ts = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
for t in ts:
    t.start()
for t in ts:
    t.join()
ok("S7 4 线程抢 2 槽：峰值并发恰好 2", peak == 2, f"peak={peak}")
ok("S7 2 完成 + 2 判忙，无人被踢", len(results) == 4 and
   sum(1 for _, r in results if r == "ok") == 2 and sum(1 for _, r in results if r == "busy") == 2,
   str(results))
try:
    worker(99, boom=True)
except RuntimeError:
    pass
with acquire_pdf_slot() as a, acquire_pdf_slot() as b:
    ok("S8 异常退出后槽位安全归还", bool(a) and bool(b))

print("\n=== 阶段 2：特邀每日配额（真实 HTTP 外呼） ===")
from core.ranker import LLMClient  # noqa: E402
from core.storage import LitStorage  # noqa: E402
from core.translate import translate_academic  # noqa: E402
from core.vip_auth import QuotaExceeded, QuotaLLM, claim_llm_call, quota_status  # noqa: E402

quota_db = TMP / "quota.db"
store = LitStorage(str(quota_db))
acct = va.verify_vip_access(va.issue_invite("配额测试", days=2, daily_limit=2, bypass_queue=True))
ok("配额沙盒账户签发可用", acct is not None and acct.daily_limit == 2)
client = LLMClient(api_key="sk-sandbox", base_url=os.environ["LLM_API_BASE"],
                   model="sandbox-model", structured_mode="json_object")
llm = QuotaLLM(client, acct)
base_calls = _MockLLM.calls

r1 = translate_academic("Baseline OR 1.85 (95% CI 1.20-2.84), p=0.005.", llm=llm, storage=store)
st_a = quota_status(acct.account_id, acct.daily_limit)
ok("S9 首次翻译真实外呼成功", r1["ok"] and not r1["cached"], str(r1)[:200])
ok("S9 首次真实外呼计数 +1", _MockLLM.calls == base_calls + 1, f"{base_calls}->{_MockLLM.calls}")
ok("S9 首次扣减 1 次配额（used=1）", st_a["used"] == 1, str(st_a))
ok("S9 译文保留统计指标原形", "OR 1.85" in r1["translation"] and "95% CI" in r1["translation"], r1["translation"])

r2 = translate_academic("Baseline OR 1.85 (95% CI 1.20-2.84), p=0.005.", llm=llm, storage=store)
st_b = quota_status(acct.account_id, acct.daily_limit)
ok("S10 同文本二次命中 SQLite 缓存", r2["ok"] and r2["cached"], str(r2)[:200])
ok("S10 缓存命中 0 次真实外呼", _MockLLM.calls == base_calls + 1, f"calls={_MockLLM.calls}")
ok("S10 缓存命中不扣特邀配额（仍 used=1）", st_b["used"] == 1, str(st_b))

r3 = translate_academic("Second abstract text for quota test.", llm=llm, storage=store)
st_c = quota_status(acct.account_id, acct.daily_limit)
ok("S11 新文本再外呼并扣到顶（used=2/2）", r3["ok"] and st_c["used"] == 2 and st_c["remaining"] == 0, str(st_c))
ok("S11 真实外呼共 2 次", _MockLLM.calls == base_calls + 2, f"calls={_MockLLM.calls}")

r4 = translate_academic("Third abstract should hit daily limit.", llm=llm, storage=store)
ok("S12 超限时翻译层优雅降级不崩溃", r4["ok"] is False, str(r4)[:250])
ok("S12 降级原因说明额度已用完", "今日特邀额度已用完" in str(r4.get("reason") or ""), str(r4.get("reason")))
ok("S12 超限未产生新的真实外呼", _MockLLM.calls == base_calls + 2, f"calls={_MockLLM.calls}")
_allowed, _st = claim_llm_call(acct.account_id, acct.daily_limit)
ok("S12 结算点明确拒绝且不虚增用量", _allowed is False and _st["used"] == 2 and _st["remaining"] == 0, str(_st))
try:
    asyncio.run(llm._structured("system", "user", object()))
    raised = False
except QuotaExceeded:
    raised = True
ok("S12 QuotaLLM 外呼点抛 QuotaExceeded", raised)

# 跨日自动恢复（不依赖系统时间，直接改日期键无法访问；改用独立账户验证隔离）
acct2 = va.verify_vip_access(va.issue_invite("另一账户", days=2, daily_limit=1, bypass_queue=True))
ok("S13 不同特邀账户配额互不影响",
   quota_status(acct2.account_id, acct2.daily_limit)["used"] == 0 and
   quota_status(acct.account_id, acct.daily_limit)["used"] == 2)

print("\n=== 阶段 3：真实进程启动（云端环境变量） ===")
port = 8502
try:
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))
except OSError:
    port = 8512
proc = subprocess.Popen(
    [str(ROOT / ".venv/Scripts/python.exe"), "-m", "streamlit", "run", "app.py",
     "--server.port", str(port), "--server.headless", "true"],
    cwd=str(ROOT), env=dict(os.environ), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
)
code, body = 0, ""
for _ in range(30):
    time.sleep(1)
    try:
        import urllib.request
        with urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=3) as resp:
            code = resp.status
        break
    except Exception:
        continue
ok(f"S14 真实云端实例 {port} 起得来", code == 200, f"code={code}")
time.sleep(2)
proc.terminate()
try:
    out = proc.communicate(timeout=10)[0] or ""
except subprocess.TimeoutExpired:
    proc.kill()
    out = ""
ok("S14 启动日志无 Traceback", "Traceback" not in out, out[-400:])

print("\n=== 沙盒结果 ===")
print(f"pass={len(PASS)} fail={len(FAIL)}")
if FAIL:
    print("失败项:", FAIL)

server.shutdown()
shutil.rmtree(TMP, ignore_errors=True)
sys.exit(1 if FAIL else 0)
