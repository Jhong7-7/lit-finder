# -*- coding: utf-8 -*-
"""v2.2 验收：特邀账户（邀请码/白名单/吊销/每日配额）+ 云端名额池 + PDF 并发锁（全程离线）。

覆盖：
A. 邀请码签发与验签：结构化 payload、签名篡改/内容篡改/前缀错误/空码、
   过期、吊销、密钥缺失（签发拒绝 + 验签失败）、显式密钥优先、口令派生确定性
B. 白名单双来源：Secrets 风格字典、环境变量 JSON、过期、吊销、恒定时间比对（错误码一律 None）
C. 每日配额：计数递增/超限不虚增/多账号隔离/跨日归零/重置/多线程恰好用满
D. 在线名额池：容量/满员/续期/TTL 回收/站长·特邀直通/主动释放/状态字段/并发恰满
E. PDF 并发锁：正常返回、异常安全释放、槽位忙、并发上限、复用同一信号量
F. 前端接线与不漏 Key：app.py 关键词接线、URL 邀请码清理、候客厅、VIP 徽章、
   无任何把 llm_api_key 渲染到页面的语句；AppTest 本地模式 0 异常、云端满员进候客厅、
   特邀 bypass 直接放行

用法：cd <仓库根目录> && ./.venv/Scripts/python.exe tests/check_v22_vip.py
"""

from __future__ import annotations

import sys as _sys
import threading
import time
from pathlib import Path as _Path

ROOT = _Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import os
import subprocess
import threading as _threading
from pathlib import Path

import core.cloud_guard as cg
import core.vip_auth as va

BASE = Path(__file__).resolve().parent.parent
RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


def _set_env(**kwargs) -> None:
    for key, value in kwargs.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)


PASSCODE = "unit-test-passcode-2f8b"
SECRET = "unit-test-invite-secret-91ae"
NOW = 1_800_000_000.0  # 固定时间，避免跨日/时区抖动

# --------------------------------------------------------------------------- #
# A. 邀请码签发与验签
# --------------------------------------------------------------------------- #
print("[A] 邀请码签发 / 验签 / 过期 / 吊销")

_set_env(OWNER_PASSCODE=PASSCODE, LITFINDER_INVITE_SECRET=None,
         LITFINDER_REVOKED_INVITES=None, LITFINDER_VIP_ACCOUNTS=None)

derived = va.invite_secret()
check("口令可派生签名密钥", len(derived) == 32, f"{len(derived)}B")
check("派生密钥不等于口令明文", derived != PASSCODE.encode())
check("派生确定性（同口令同密钥）", va.invite_secret() == derived)

_set_env(LITFINDER_INVITE_SECRET=SECRET)
check("显式密钥优先于口令派生", va.invite_secret() == __import__("hashlib").sha256(SECRET.encode()).digest())

token = va.issue_invite("张老师", days=7, daily_limit=3, bypass_queue=True,
                        account_id="acc0001", now=NOW)
check("邀请码前缀 LF1", token.startswith("LF1."), token[:12])
check("邀请码三段式", len(token.split(".")) == 3, str(len(token.split("."))))

acct = va.verify_vip_access(token, now=NOW, whitelist=[])
check("验签通过并返回账户", acct is not None)
if acct:
    check("account_id 正确", acct.account_id == "acc0001", acct.account_id)
    check("称呼保留", acct.label == "张老师", acct.label)
    check("每日上限解析", acct.daily_limit == 3, str(acct.daily_limit))
    check("直通标记", acct.bypass_queue is True)
    check("过期时间 = now + 7d", acct.expires_at == int(NOW) + 7 * 86400, str(acct.expires_at))

check("签名篡改被拒", va.verify_vip_access(token[:-1] + ("A" if token[-1] != "A" else "B"),
                                          now=NOW, whitelist=[]) is None)
body = token.split(".")[1]
tampered = "LF1." + body[:-2] + ("aa" if body[-2:] != "aa" else "bb") + "." + token.split(".")[2]
check("payload 篡改被拒", va.verify_vip_access(tampered, now=NOW, whitelist=[]) is None)
check("前缀错误被拒", va.verify_vip_access("LF9." + token[4:], now=NOW, whitelist=[]) is None)
check("空码被拒", va.verify_vip_access("", now=NOW, whitelist=[]) is None)
check("乱码不抛异常", va.verify_vip_access("LF1.!!!.???", now=NOW, whitelist=[]) is None)
check("过期码被拒", va.verify_vip_access(token, now=NOW + 8 * 86400, whitelist=[]) is None)
check("边界前一秒仍有效", va.verify_vip_access(token, now=NOW + 7 * 86400 - 1, whitelist=[]) is not None)

_set_env(LITFINDER_REVOKED_INVITES="acc0001,acc9999")
check("吊销名单生效", va.verify_vip_access(token, now=NOW, whitelist=[]) is None)
_set_env(LITFINDER_REVOKED_INVITES="acc9999")
check("未吊销的 account_id 仍通过", va.verify_vip_access(token, now=NOW, whitelist=[]) is not None)
_set_env(LITFINDER_REVOKED_INVITES=None)

check("空邀请码不签出", va.verify_vip_access("", now=NOW, whitelist=[]) is None)
_set_env(LITFINDER_INVITE_SECRET=None, OWNER_PASSCODE=None)
try:
    va.issue_invite("x", days=1)
    _no_key_raised = False
except RuntimeError:
    _no_key_raised = True
check("无任何密钥时签发抛 RuntimeError（绝不退化为默认密钥）", _no_key_raised)
check("无密钥时验签一律失败", va.verify_vip_access(token, now=NOW, whitelist=[]) is None)

# --------------------------------------------------------------------------- #
# B. 白名单双来源
# --------------------------------------------------------------------------- #
print("[B] 白名单（Secrets 风格 / 环境变量 JSON）")

_set_env(OWNER_PASSCODE=PASSCODE, LITFINDER_INVITE_SECRET=SECRET)
WL = [
    {"code": "zhang-fixed-code", "expires": "2027-01-31", "label": "张老师",
     "daily_limit": 12, "bypass_queue": True, "account_id": "wl001"},
    {"code": "lab-shared-code", "expires": 1_800_000_000 + 3600, "label": "课题组",
     "daily_limit": 5, "bypass_queue": False},
]
w = va.verify_vip_access("zhang-fixed-code", now=NOW, whitelist=WL)
check("白名单命中返回账户", w is not None)
if w:
    check("白名单 source 标记", w.source == "whitelist", w.source)
    check("白名单 account_id", w.account_id == "wl001", w.account_id)
    check("白名单日限额", w.daily_limit == 12, str(w.daily_limit))
    check("白名单 bypass 可关闭", va.verify_vip_access("lab-shared-code", now=NOW, whitelist=WL).bypass_queue is False)
check("白名单码错误 → None", va.verify_vip_access("nope", now=NOW, whitelist=WL) is None)
check("白名单过期（YYYY-MM-DD 当日有效、次日失效）",
      va.verify_vip_access("zhang-fixed-code", now=1_810_000_000, whitelist=WL) is None)
_set_env(LITFINDER_REVOKED_INVITES="wl001")
check("白名单也可被吊销", va.verify_vip_access("zhang-fixed-code", now=NOW, whitelist=WL) is None)
_set_env(LITFINDER_REVOKED_INVITES=None)

_set_env(LITFINDER_VIP_ACCOUNTS=json.dumps({
    "env-code-1": {"expires": "2027-06-30", "label": "环境变量同学", "daily_limit": 9},
}))
wl_env = va.load_whitelist()
check("环境变量 JSON 可解析", len(wl_env) == 1, str(len(wl_env)))
e = va.verify_vip_access("env-code-1", now=NOW, whitelist=wl_env)
check("环境变量白名单可验", e is not None and e.daily_limit == 9,
      f"{getattr(e, 'daily_limit', None)}")
_set_env(LITFINDER_VIP_ACCOUNTS="{非法 JSON", LITFINDER_INVITE_SECRET=SECRET)
check("非法 JSON 白名单 → 空表（不误放行）", va.load_whitelist() == [])
_set_env(LITFINDER_VIP_ACCOUNTS=json.dumps(["not-a-dict", 3, {"no_code": 1}]))
check("白名单过滤无 code 条目", va.load_whitelist() == [])
_set_env(LITFINDER_VIP_ACCOUNTS=None)

# --------------------------------------------------------------------------- #
# C. 每日配额
# --------------------------------------------------------------------------- #
print("[C] 特邀账户每日 LLM 配额")


class _FakeInner:
    """最小 LLM 替身：只提供 _structured 与 mode。"""

    mode = "llm"

    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    async def _structured(self, *args, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("模拟上游故障")
        return {"ok": True}


def _run(coro):
    import asyncio

    return asyncio.run(coro)


va.reset_quota()
account = va.VipAccount(account_id="acc-quota", label="配额测试", daily_limit=3)
inner = _FakeInner()
llm = va.QuotaLLM(inner, account)
check("QuotaLLM 透传属性", llm.mode == "llm")
for i in range(3):
    _run(llm._structured("s", "u", object()))
st = va.quota_status("acc-quota", 3)
check("外呼 3 次后用量到顶", st["used"] == 3 and st["remaining"] == 0, str(st))
try:
    _run(llm._structured("s", "u", object()))
    raised = False
except va.QuotaExceeded:
    raised = True
check("超限外呼抛 QuotaExceeded", raised)
check("超限不虚增用量", va.quota_status("acc-quota", 3)["used"] == 3,
      str(va.quota_status("acc-quota", 3)))
check("超限提示含次日恢复与 BYOK 出路",
      "明日" in va.quota_message(account, st) and "Key" in va.quota_message(account, st))
check("缓存命中/0-LLM 不经过 _structured（扣点唯一）",
      va.quota_status("acc-quota", 3)["used"] == inner.calls == 3, str(inner.calls))

other = va.VipAccount(account_id="acc-other", label="另一个", daily_limit=1)
check("多账号用量隔离", va.quota_status("acc-other", 1)["used"] == 0)
ok1, _ = va.claim_llm_call("acc-other", 1)
ok2, st2 = va.claim_llm_call("acc-other", 1)
check("另一账号独立额度", ok1 and not ok2 and st2["used"] == 1, str(st2))

tomorrow = int(NOW) + 86400
check("跨日自动归零（新日期键）", va.quota_status("acc-quota", 3, now=tomorrow)["used"] == 0)
va.reset_quota()
check("reset_quota 清空", va.quota_status("acc-quota", 3)["used"] == 0)

# 多线程：30 次额度被 20 线程 × 5 次争抢，恰好放行 30 次
va.reset_quota()
allowed = []
lock = threading.Lock()


def _hammer():
    for _ in range(5):
        ok, _st = va.claim_llm_call("acc-thread", 30)
        if ok:
            with lock:
                allowed.append(1)


threads = [threading.Thread(target=_hammer) for _ in range(20)]
for t in threads:
    t.start()
for t in threads:
    t.join()
check("多线程恰好放行 30 次", len(allowed) == 30, str(len(allowed)))
check("多线程用量不超限", va.quota_status("acc-thread", 30)["used"] == 30,
      str(va.quota_status("acc-thread", 30)))

# 上游故障也要扣次（真实发起过请求）
va.reset_quota()
fail_llm = va.QuotaLLM(_FakeInner(fail=True), va.VipAccount("acc-fail", "故障", 5))
try:
    _run(fail_llm._structured("s", "u", object()))
except RuntimeError:
    pass
check("上游异常仍计 1 次（真实外呼已发生）", va.quota_status("acc-fail", 5)["used"] == 1)

# --------------------------------------------------------------------------- #
# D. 在线名额池
# --------------------------------------------------------------------------- #
print("[D] 云端在线名额池（TTL / 满员 / VIP 直通 / 释放）")

pool = cg.OnlinePool(capacity=2, ttl_min=10)
a1 = pool.admit("s1", now=NOW)
a2 = pool.admit("s2", now=NOW)
a3 = pool.admit("s3", now=NOW)
check("容量内放行", a1["admitted"] and a2["admitted"])
check("满员拒绝", not a3["admitted"], a3["reason"])
check("满员时 online=2", a3["online"] == 2, str(a3["online"]))
check("已在池中重复 admit 视为续期放行", pool.admit("s1", now=NOW + 60)["admitted"])
check("续期不增加在线数", pool.status(now=NOW + 60)["online"] == 2,
      str(pool.status(now=NOW + 60)["online"]))
vip_admit = pool.admit("vip1", bypass=True, now=NOW + 60)
check("名额满时特邀/站长直通", vip_admit["admitted"])
check("直通计入 vip_online", vip_admit["vip_online"] == 1, str(vip_admit["vip_online"]))
check("普通会话仍被拒（直通不放开普通名额）",
      not pool.admit("s4", now=NOW + 60)["admitted"])
pool.release("s1")
check("主动释放后可再进人", pool.admit("s4", now=NOW + 60)["admitted"])
check("release 不存在的会话返回 False", pool.release("ghost") is False)

later = NOW + 60 + 11 * 60  # 超过 10 分钟 TTL
st_late = pool.status(now=later)
check("TTL 过期自动清退", st_late["online"] == 0, str(st_late["online"]))
check("清退后普通名额恢复", pool.admit("s5", now=later)["admitted"])
check("status 字段齐全",
      set(["online", "capacity", "vip_online", "normal_online", "ttl_min", "full"]) <= set(st_late.keys()))
pool.clear()
check("clear 清空池", pool.status(now=later)["online"] == 0)
check("空 session_id 拒绝", not pool.admit("", now=NOW)["admitted"])

# 并发抢名额：容量 5，20 线程各抢一次，恰好 5 个成功
conc = cg.OnlinePool(capacity=5, ttl_min=10)
winners = []
wlock = threading.Lock()


def _grab(i):
    res = conc.admit(f"cid-{i}", now=NOW)
    if res["admitted"]:
        with wlock:
            winners.append(i)


ts = [threading.Thread(target=_grab, args=(i,)) for i in range(20)]
for t in ts:
    t.start()
for t in ts:
    t.join()
check("并发抢位恰好 5 个", len(winners) == 5, str(len(winners)))

# ---- 沙盒实测补充：非直通特邀 = 占普通席位 + 计入「特邀在线」展示 ---- #
pool2 = cg.OnlinePool(capacity=2, ttl_min=10)
pool2.admit("n1", now=NOW)
vip_limited_admit = pool2.admit("vip-limited", vip=True, now=NOW)  # bypass=False
check("非直通特邀在容量内可进", vip_limited_admit["admitted"])
check("非直通特邀计入 vip_online", vip_limited_admit["vip_online"] == 1, str(vip_limited_admit))
_st_lim = pool2.status(now=NOW)
check("非直通特邀仍占普通席位（normal_online=2 / full）",
      _st_lim["normal_online"] == 2 and _st_lim["full"], str(_st_lim))
check("非直通特邀不被算作 bypass", _st_lim["bypass_online"] == 0, str(_st_lim))
check("满员时第二个非直通特邀被拒",
      not pool2.admit("vip-limited-2", vip=True, now=NOW)["admitted"])
_bypass_one = pool2.admit("vip-direct", bypass=True, vip=True, now=NOW)
_st_bypass = pool2.status(now=NOW)
check("直通放行后 bypass_online=1 且普通席位口径不变",
      _bypass_one["admitted"] and _st_bypass["bypass_online"] == 1
      and _st_bypass["normal_online"] == 2, str(_st_bypass))
check("并发后在线上限 5", conc.status(now=NOW)["online"] == 5, str(conc.status(now=NOW)["online"]))

# 配置读取：非法/非正回退默认
_set_env(LITFINDER_MAX_ONLINE_USERS="abc", LITFINDER_SESSION_TTL_MIN="0", LITFINDER_MAX_CONCURRENT_PDF="-3")
check("非法在线人数回退默认", cg.max_online_users() == cg.DEFAULT_MAX_ONLINE_USERS, str(cg.max_online_users()))
check("非正 TTL 回退默认", cg.session_ttl_min() == cg.DEFAULT_SESSION_TTL_MIN, str(cg.session_ttl_min()))
check("非正 PDF 并发回退默认", cg.max_concurrent_pdf() == cg.DEFAULT_MAX_CONCURRENT_PDF)
_set_env(LITFINDER_MAX_ONLINE_USERS="3", LITFINDER_SESSION_TTL_MIN="2", LITFINDER_MAX_CONCURRENT_PDF="4")
check("合法配置生效", (cg.max_online_users(), cg.session_ttl_min(), cg.max_concurrent_pdf()) == (3, 2.0, 4),
      str((cg.max_online_users(), cg.session_ttl_min(), cg.max_concurrent_pdf())))
check("单例可复用同一对象", cg.get_online_pool() is cg.get_online_pool())
cg.reset_online_pool()

# --------------------------------------------------------------------------- #
# E. PDF 并发槽位
# --------------------------------------------------------------------------- #
print("[E] PDF 重任务并发槽位")

ok, value, err = cg.run_in_pdf_slot(lambda: 42, limit=2)
check("正常执行返回值", ok and value == 42 and err is None, f"{value}")


def _boom():
    raise ValueError("解析炸了")


ok2, value2, err2 = cg.run_in_pdf_slot(_boom, limit=2)
check("异常被捕获且槽位已释放", ok2 and value2 is None and isinstance(err2, ValueError))
check("异常后仍可继续拿槽位", cg.run_in_pdf_slot(lambda: 1, limit=1)[0])

sem = cg.pdf_semaphore(1)
sem.acquire()  # 手动占满唯一槽位
try:
    busy = cg.run_in_pdf_slot(lambda: 1, limit=1)
    check("槽位忙返回 (False, None, None)", busy == (False, None, None), str(busy))
finally:
    sem.release()
check("释放后立即可用", cg.run_in_pdf_slot(lambda: 7, limit=1)[1] == 7)
check("同一上限复用同一信号量对象", cg.pdf_semaphore(3) is cg.pdf_semaphore(3))

# 并发：限 2，两线程各持槽 0.2s，第三线程必须忙
cg.pdf_semaphore(2)
hold = []


def _hold_slot():
    with cg.acquire_pdf_slot(2) as got:
        hold.append(got)
        if got:
            time.sleep(0.15)


t1 = threading.Thread(target=_hold_slot)
t2 = threading.Thread(target=_hold_slot)
t1.start()
t2.start()
time.sleep(0.05)
third = cg.run_in_pdf_slot(lambda: "third", limit=2)
t1.join()
t2.join()
check("两线程同时占用", hold.count(True) == 2, str(hold))
check("第三个请求被判忙", third[0] is False, str(third))
check("忙提示含重试秒数", "秒后重试" in cg.pdf_slot_busy_message(10))

# --------------------------------------------------------------------------- #
# F. 前端接线与不漏 Key
# --------------------------------------------------------------------------- #
print("[F] app.py 接线与密钥不下发")

app_src = (BASE / "app.py").read_text(encoding="utf-8")
check("接线邀请码校验", "verify_vip_access(" in app_src)
check("接线在线名额池", "get_online_pool()" in app_src and "admit(" in app_src)
check("接线 PDF 槽位", "run_in_pdf_slot(" in app_src and "acquire_pdf_slot" not in app_src)
check("读取并清理 URL 邀请参数", 'st.query_params.get("invite")' in app_src and 'del st.query_params["invite"]' in app_src)
check("候客厅函数存在", "def render_cloud_lobby" in app_src and "云端排队候客厅" in app_src)
check("满员后立即阻断", "st.stop()" in app_src)
check("VIP 徽章接入", "vip_badge_html(" in app_src)
check("口令框兼容特邀码", "站长 / 特邀通道" in app_src)
check("在线状态与主动让位", "云端在线：" in app_src and "离开并释放名额" in app_src)
leak_lines = [ln for ln in app_src.splitlines()
              if "llm_api_key" in ln and ("st.markdown" in ln or "st.write" in ln or "st.caption" in ln
                                          or "st.code" in ln or "st.info" in ln)]
check("页面渲染语句不含服务端 Key 字段", leak_lines == [], str(leak_lines[:2]))
check("没有硬编码 sk- 密钥", "sk-" not in app_src)
_vip_pos = app_src.find("_vip_try_side = verify_vip_access")
check("VIP 分流在 owner 判定前（避免把正确邀请码记成口令失败）",
      0 < _vip_pos < app_src.find("elif verify_owner_passcode(", _vip_pos), str(_vip_pos))

# AppTest：本地模式 0 异常（云端逻辑不打扰本地）
from streamlit.testing.v1 import AppTest  # noqa: E402

_set_env(LITFINDER_CLOUD_MODE="0", OWNER_PASSCODE=None, LITFINDER_INVITE_SECRET=None,
         LITFINDER_MAX_ONLINE_USERS="15", LITFINDER_SESSION_TTL_MIN="10",
         LITFINDER_MAX_CONCURRENT_PDF="2", LITFINDER_VIP_ACCOUNTS=None,
         LITFINDER_REVOKED_INVITES=None)
at_local = AppTest.from_file(str(BASE / "app.py"), default_timeout=180).run()
check("本地模式渲染 0 异常", len(at_local.exception) == 0,
      at_local.exception[0].message[:160] if at_local.exception else "")
check("本地模式无 VIP 徽章", not any("专属通道" in str(m.value) for m in at_local.markdown))
check("本地模式无候客厅阻断", not any("云端排队候客厅" in str(m.value) for m in at_local.markdown))

# AppTest：云端模式 + 名额已满（池内先占 1 个）→ 应进候客厅
_set_env(LITFINDER_CLOUD_MODE="1", OWNER_PASSCODE="owner-test-pass", LITFINDER_MAX_ONLINE_USERS="1")
cg.reset_online_pool()
_occupy = cg.get_online_pool().admit("someone-else-session")
check("预备：池已被占用", _occupy["admitted"], str(_occupy))
at_full = AppTest.from_file(str(BASE / "app.py"), default_timeout=180).run()
check("满员时进入候客厅", any("云端排队候客厅" in str(m.value) for m in at_full.markdown))
check("满员时学士猫提供排队帮助",
      any("空位" in json.loads(el.proto.json)["sections"]["start"]["intro"]
          for el in at_full.get("bidi_component") if el.key == "lf_guide"))
check("候客厅 0 异常", len(at_full.exception) == 0,
      at_full.exception[0].message[:160] if at_full.exception else "")
check("候客厅可见刷新按钮", any("刷新看看有没有空位" in str(b.label) for b in at_full.button))
check("满员时不渲染 Step 1（被动阻断）",
      not any("Step 1" in str(h.value) for h in at_full.header))

# AppTest：名额已满但本会话是 bypass 特邀 → 直接放行
at_vip = AppTest.from_file(str(BASE / "app.py"), default_timeout=180)
at_vip.session_state["vip_account"] = va.VipAccount(
    account_id="acc-bypass", label="张老师", daily_limit=30, bypass_queue=True,
    expires_at=int(time.time()) + 86400)
at_vip = at_vip.run()
check("特邀 bypass 越过满员直接放行", not any("云端排队候客厅" in str(m.value) for m in at_vip.markdown))
check("放行后渲染主界面（Step 1 存在）", any("Step 1" in str(h.value) for h in at_vip.header))
check("侧边栏出现 VIP 徽章", any("lf-vip-pill" in str(m.value) for m in at_vip.markdown)
      or any("专属通道" in str(c.value) for c in at_vip.caption))
check("VIP 放行后 0 异常", len(at_vip.exception) == 0,
      at_vip.exception[0].message[:160] if at_vip.exception else "")

# ---- 沙盒实测补充 1：满员候客厅里，非直通特邀验证通过后必须明说「需等位」 ---- #
cg.reset_online_pool()
cg.get_online_pool().admit("seat-holder")  # 容量 1 已被占
at_lobby = AppTest.from_file(str(BASE / "app.py"), default_timeout=180)
at_lobby.session_state["session_id"] = "lobby-sess"
at_lobby = at_lobby.run()
check("补充场景：满员进候客厅", any("云端排队候客厅" in str(m.value) for m in at_lobby.markdown))
_vip_no_bypass = va.issue_invite("等位同学", days=2, daily_limit=5, bypass_queue=False)
at_lobby.text_input(key="lobby_code_in").set_value(_vip_no_bypass)
at_lobby.button(key="btn_lobby_unlock").click().run()
_lobby_text = "\n".join(str(m.value) for m in at_lobby.markdown) + "\n".join(
    str(w.value) for w in at_lobby.warning) + "\n".join(str(i.value) for i in at_lobby.info)
check("非直通特邀验证后仍在候客厅（不静默循环）",
      any("云端排队候客厅" in str(m.value) for m in at_lobby.markdown))
check("明确提示「身份已验证，需等位」",
      "身份已验证" in _lobby_text and "普通席位已满" in _lobby_text, _lobby_text[:200])
check("等位提示可见（vip_notice 在 st.stop 前渲染）",
      "身份已验证" in _lobby_text)

# ---- 沙盒实测补充 2：无效 ?invite= 链接的原因必须在候客厅可见 ---- #
at_bad_invite = AppTest.from_file(str(BASE / "app.py"), default_timeout=180)
at_bad_invite.session_state["session_id"] = "bad-invite-sess"
at_bad_invite.query_params["invite"] = "LF1.invalid.payload"
at_bad_invite = at_bad_invite.run()
_bad_text = "\n".join(str(w.value) for w in at_bad_invite.warning) + "\n".join(
    str(m.value) for m in at_bad_invite.markdown)
check("无效邀请链接：候客厅可见「邀请链接无效」",
      "云端排队候客厅" in _bad_text and "邀请链接无效" in _bad_text, _bad_text[:220])
check("无效邀请链接不放行", any("云端排队候客厅" in str(m.value) for m in at_bad_invite.markdown))

# --------------------------------------------------------------------------- #
# G. v2.3.1 站长发码器：预设 / 统一签发口径 / 单会话防刷 / 公开地址 / 向后兼容
# --------------------------------------------------------------------------- #
print("[G] 站长发码器（预设 · psl 单会话防刷 · 旧码兼容）")

_set_env(OWNER_PASSCODE=PASSCODE, LITFINDER_INVITE_SECRET=SECRET,
         LITFINDER_PUBLIC_URL=None, LITFINDER_REVOKED_INVITES=None, LITFINDER_VIP_ACCOUNTS=None)

check("4 套场景预设齐全", set(va.PRESET_KEYS) == {"teacher", "interviewer", "classmate", "moments"},
      str(va.PRESET_KEYS))
check("朋友圈预设：共享池 50 / 单会话 5 / 不直通",
      (va.INVITE_PRESETS["moments"]["daily_limit"], va.INVITE_PRESETS["moments"]["per_session_limit"],
       va.INVITE_PRESETS["moments"]["bypass_queue"]) == (50, 5, False))
check("老师预设：30 天 / 直通", (va.INVITE_PRESETS["teacher"]["days"],
                              va.INVITE_PRESETS["teacher"]["bypass_queue"]) == (30, True))

# ---- 统一签发入口：预设默认值 + psl 落进 payload ---- #
_iss = va.generate_invite_token("朋友圈体验", preset_key="moments",
                                base_url="https://lit.example.app/", now=NOW)
check("预设默认值生效（3 天 / 50 / 5 / 不直通）",
      (_iss.days, _iss.daily_limit, _iss.per_session_limit, _iss.bypass_queue) == (3, 50, 5, False),
      f"{_iss.days}/{_iss.daily_limit}/{_iss.per_session_limit}/{_iss.bypass_queue}")
check("签发结果自带 account_id 与指纹",
      len(_iss.account_id) == 10 and len(_iss.fingerprint) == 16, _iss.account_id)
check("base_url 拼接去尾斜杠", _iss.link == f"https://lit.example.app/?invite={_iss.token}", _iss.link[:40])
check("分享文案含链接与次数",
      _iss.link in _iss.share_text and "5 次" in _iss.share_text and "3 天" in _iss.share_text)
check("分享文案绝不含口令/密钥", PASSCODE not in _iss.share_text and SECRET not in _iss.share_text)
_acct_pool = va.verify_vip_access(_iss.token, now=NOW, whitelist=[])
check("psl 可从邀请码还原", _acct_pool is not None and _acct_pool.per_session_limit == 5,
      str(getattr(_acct_pool, "per_session_limit", None)))
check("签发自检可验回（generate 内部已自检）",
      va.parse_invite(_iss.token, now=NOW)[0].get("psl") == 5)

# ---- 向后兼容：不写 psl 时 payload 与 v2.2 字节一致 ---- #
_old = va.issue_invite("旧码", days=3, daily_limit=5, secret=va.invite_secret(), now=NOW)
_old_body = json.loads(__import__("base64").urlsafe_b64decode(
    _old.split(".")[1] + "=" * (-len(_old.split(".")[1]) % 4)).decode("utf-8"))
check("psl=0 时 payload 不含 psl 键（旧码格式零变化）", "psl" not in _old_body, str(sorted(_old_body)))
check("旧码验签通过且 psl 解析为 0",
      (va.verify_vip_access(_old, now=NOW, whitelist=[]) or va.VipAccount("x")).per_session_limit == 0)
check("同一个 payload 在 psl=0 / psl=3 下签名不同",
      va.issue_invite("同一称呼", days=3, daily_limit=5, account_id="same01", now=NOW,
                      secret=va.invite_secret(), per_session_limit=0)
      != va.issue_invite("同一称呼", days=3, daily_limit=5, account_id="same01", now=NOW,
                         secret=va.invite_secret(), per_session_limit=3))

# ---- 公开地址读取 ---- #
check("未配置公开地址 → 空串且不拼链接",
      va.public_base_url() == "" and va.build_invite_link("LF1.a.b") == "")
_set_env(LITFINDER_PUBLIC_URL="lit.example.app/")
check("公开地址自动补 https 并去尾斜杠", va.public_base_url() == "https://lit.example.app",
      va.public_base_url())
check("链接优先用入参 base_url", va.build_invite_link("LF1.a.b", "https://x.io/") == "https://x.io/?invite=LF1.a.b")
check("入参为空回落公开地址",
      va.build_invite_link("LF1.a.b") == "https://lit.example.app/?invite=LF1.a.b")
check("缺 token 不拼链接", va.build_invite_link("", "https://x.io") == "")
_set_env(LITFINDER_PUBLIC_URL=None)

# ---- 单会话防刷：与每日共享额度分线计数 ---- #
va.reset_quota()
_pool_acct = va.VipAccount("acc-pool", "朋友圈", daily_limit=50, per_session_limit=2)
_ok1, _st1, _r1 = va.claim_llm_call_detailed("acc-pool", 50, session_id="sess-A", per_session_limit=2)
_ok2, _st2, _r2 = va.claim_llm_call_detailed("acc-pool", 50, session_id="sess-A", per_session_limit=2)
_ok3, _st3, _r3 = va.claim_llm_call_detailed("acc-pool", 50, session_id="sess-A", per_session_limit=2)
check("会话内前 2 次放行、第 3 次拦下", _ok1 and _ok2 and not _ok3, f"{_ok1}/{_ok2}/{_ok3}")
check("拦下原因 = session（而不是 daily）", _r3 == "session", _r3)
check("会话超限不虚增会话用量", _st3["session_used"] == 2, str(_st3))
check("换个会话仍可继续（防刷不误伤新访客）",
      va.claim_llm_call_detailed("acc-pool", 50, session_id="sess-B", per_session_limit=2)[0])
check("会话超限不影响每日共享计数继续累加",
      va.quota_status("acc-pool", 50)["used"] == 3, str(va.quota_status("acc-pool", 50)))
check("会话提示区分「本次体验额度」",
      "本次体验额度已用完" in va.quota_message(_pool_acct, _st3, "session"))
check("共享池耗尽提示说「今日共享体验额度已满」",
      "今日共享体验额度已满" in va.quota_message(_pool_acct, {"used": 50, "limit": 50}, "daily"))
check("无 psl 账户沿用 v2.2 文案（含「明日」与 BYOK）",
      "明日" in va.quota_message(va.VipAccount("acc-plain", "老师", 30), {"used": 30, "limit": 30}))

va.reset_quota()
check("psl=0 时完全不设会话上限（旧码行为不变）",
      all(va.claim_llm_call_detailed("acc-nolimit", 998, session_id="s", per_session_limit=0)[0]
          for _ in range(3)))
check("空 session_id 时不启用会话限额（本地/无会话场景不误拦）",
      va.claim_llm_call_detailed("acc-nosid", 3, session_id="", per_session_limit=1)[0])
_s0 = va.session_quota_status("acc-nosid", 0, "any")
check("psl=0 的会话状态标记 enforced=0（不参与拦人）",
      _s0["enforced"] == 0 and _s0["limit"] == 0, str(_s0))
check("会话提示能直接读 session_quota_status 的字段",
      "2/2" in va.quota_message(va.VipAccount("acc-pool", "池", 50, per_session_limit=2),
                                {"session_used": 2, "session_limit": 2}, "session"))

# ---- QuotaLLM 接线：外呼才扣、会话限额真正生效 ---- #
va.reset_quota()
_inner2 = _FakeInner()
_llm2 = va.QuotaLLM(_inner2, va.VipAccount("acc-ql", "会话", 99, per_session_limit=1),
                    session_id="sess-ql")
_run(_llm2._structured("s", "u", object()))
try:
    _run(_llm2._structured("s", "u", object()))
    _ql_blocked = False
except va.QuotaExceeded as exc:
    _ql_blocked = "本次体验额度已用完" in str(exc)
check("QuotaLLM 命中会话上限抛 QuotaExceeded 且不调上游", _ql_blocked and _inner2.calls == 1,
      f"{_ql_blocked}/{_inner2.calls}")
va.reset_quota()

# ---- 文案模板：四套预设各自的措辞 ---- #
_msgs = {k: va.build_share_message(k, va.INVITE_PRESETS[k]["label"], 3, 50, 5, "LINK")
         for k in va.PRESET_KEYS}
check("老师文案含「老师您好」与「免排队」", "老师您好" in _msgs["teacher"] and "免排队" in _msgs["teacher"])
check("面试官文案含「个人项目」", "个人项目" in _msgs["interviewer"])
check("同学文案含「命中缓存不扣次」", "命中缓存不扣次" in _msgs["classmate"])
check("朋友圈文案含「0-LLM 精准查单篇不限次」", "0-LLM 精准查单篇不限次" in _msgs["moments"])
check("四套文案都带传入的链接", all("LINK" in m for m in _msgs.values()))

# ---- 命令行与网页端同口径 ---- #
_set_env(LITFINDER_INVITE_SECRET=SECRET, OWNER_PASSCODE=PASSCODE)
_cli = subprocess.run(
    [_sys.executable, str(BASE / "scripts" / "gen_invite.py"), "--preset", "moments",
     "--label", "命令行朋友圈", "--base-url", "https://lit.example.app"],
    capture_output=True, text=True, encoding="utf-8", timeout=120)
check("命令行发码退出码 0", _cli.returncode == 0, _cli.stderr[-160:])
_cli_token = ""
for _line in _cli.stdout.splitlines():
    if _line.startswith("邀请码"):
        _cli_token = _line.split(":", 1)[1].strip()
check("命令行输出邀请码", _cli_token.startswith("LF1."), _cli_token[:12])
_cli_acct = va.verify_vip_access(_cli_token, now=time.time(), whitelist=[])
check("命令行签出的码 psl=5 且可被网页端验签",
      _cli_acct is not None and _cli_acct.per_session_limit == 5,
      str(getattr(_cli_acct, "per_session_limit", None)))
check("命令行输出含免输直通链接", "?invite=LF1." in _cli.stdout)
check("命令行输出含分享文案", "免 Key 体验 5 次" in _cli.stdout)
check("命令行输出不含口令/密钥", PASSCODE not in _cli.stdout and SECRET not in _cli.stdout)


def _raises_runtime(fn) -> bool:
    try:
        fn()
        return False
    except RuntimeError:
        return True


_set_env(OWNER_PASSCODE=None, LITFINDER_INVITE_SECRET=None)
check("无密钥时 generate_invite_token 抛 RuntimeError",
      _raises_runtime(lambda: va.generate_invite_token("x")))
_set_env(OWNER_PASSCODE=PASSCODE, LITFINDER_INVITE_SECRET=SECRET)


# ---- 前端接线：仅站长可见 + 不泄露任何密钥 ---- #
check("侧边栏存在站长发码器", "站长发码器" in app_src)
_gen_pos = app_src.find("🎟️ 站长发码器")
_gate_pos = app_src.rfind('if st.session_state.get("owner_unlocked"):', 0, _gen_pos)
check("发码器被 owner_unlocked 严格门禁", 0 < _gate_pos < _gen_pos, f"{_gate_pos}/{_gen_pos}")
check("发码器调用统一签发入口", "generate_invite_token(" in app_src)
check("发码器不读取 OWNER_PASSCODE",
      "OWNER_PASSCODE" not in app_src[_gen_pos:_gen_pos + 4000])
check("发码器渲染处不出现 llm_api_key / invite_secret",
      "llm_api_key" not in app_src[_gen_pos:_gen_pos + 4000]
      and "invite_secret(" not in app_src[_gen_pos:_gen_pos + 4000])
check("会话 ID 传入 QuotaLLM（单会话计数生效）", "session_id=_vip_session_id()" in app_src)
check("入口前置检查也看会话额度", "session_quota_status(" in app_src)

# AppTest：站长解锁后可见发码器并成功签出一枚码
cg.reset_online_pool()
_set_env(LITFINDER_CLOUD_MODE="1", OWNER_PASSCODE=PASSCODE, LITFINDER_INVITE_SECRET=SECRET,
         LITFINDER_MAX_ONLINE_USERS="15", LITFINDER_PUBLIC_URL="https://lit.example.app")
at_owner = AppTest.from_file(str(BASE / "app.py"), default_timeout=180)
at_owner.session_state["session_id"] = "owner-gen-sess"
at_owner.session_state["owner_unlocked"] = True
at_owner = at_owner.run()
check("站长模式 0 异常", len(at_owner.exception) == 0,
      at_owner.exception[0].message[:160] if at_owner.exception else "")
_gen_btn = [b for b in at_owner.button if getattr(b, "key", "") == "btn_owner_gen"]
check("站长可见「生成邀请码」按钮", len(_gen_btn) == 1, str([getattr(b, "key", "") for b in at_owner.button]))
if _gen_btn:
    at_gen = _gen_btn[0].click().run()
    check("点击生成 0 异常", len(at_gen.exception) == 0,
          at_gen.exception[0].message[:160] if at_gen.exception else "")
    _codes = [str(c.value) for c in at_gen.code]
    check("页面出现 LF1 邀请码", any(v.startswith("LF1.") for v in _codes), str(_codes)[:120])
    check("页面出现免输直链", any("?invite=LF1." in v for v in _codes))
    check("页面未泄露口令/密钥",
          not any(PASSCODE in v or SECRET in v for v in _codes))
    _gen_token = next((v.strip() for v in _codes if v.strip().startswith("LF1.")), "")
    check("页面签出的码可被独立验签（网页端=命令行同口径）",
          va.verify_vip_access(_gen_token, now=time.time(), whitelist=[]) is not None, _gen_token[:14])

# AppTest：未解锁的云端访客看不到发码器
cg.reset_online_pool()
_set_env(LITFINDER_MAX_ONLINE_USERS="15")
at_guest = AppTest.from_file(str(BASE / "app.py"), default_timeout=180)
at_guest.session_state["session_id"] = "guest-sess"
at_guest = at_guest.run()
check("未解锁访客看不到生成按钮",
      not any(getattr(b, "key", "") == "btn_owner_gen" for b in at_guest.button))
check("未解锁访客页面无「站长发码器」文字",
      not any("站长发码器" in str(m.value) for m in at_guest.markdown))
cg.reset_online_pool()

# 清理环境，避免影响后续套件
_set_env(LITFINDER_CLOUD_MODE=None, OWNER_PASSCODE=None, LITFINDER_INVITE_SECRET=None,
         LITFINDER_MAX_ONLINE_USERS=None, LITFINDER_SESSION_TTL_MIN=None,
         LITFINDER_MAX_CONCURRENT_PDF=None, LITFINDER_REVOKED_INVITES=None,
         LITFINDER_VIP_ACCOUNTS=None)
cg.reset_online_pool()
va.reset_quota()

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
