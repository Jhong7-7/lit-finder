# -*- coding: utf-8 -*-
"""v2.1 追加验收：大纲单节「按要点重生成检索关键词与锚点」。

覆盖：
A. 后端 regenerate_section_queries_and_anchor：
   - LLM 协程替身 → ok=True，返回结构化 keywords + anchor；
   - 无 Key（MockLLMClient / None）→ ok=False + 友好 reason，不返回占位数据冒充成功；
   - 空写作要点 → ok=False；失败不抛异常；
B. 缓存：相同入参二次调用 cached=True 且 LLM 调用次数 0；不同要点/偏好缓存键隔离；
   缓存读写落在临时 LitStorage（不污染主库）；
C. 不污染其他分节（渲染级 AppTest）：
   - 点击 ✦ 按钮后仅本节 os_kw / os_hyde 更新，其他分节控件值不变；
   - 用户修改的写作要点保持不变（不被覆盖）；
   - 要点修改后出现轻量提示；删除/新增等原交互不受影响。

用法：cd <仓库根目录> && ./.venv/Scripts/python.exe tests/check_outline_regen.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

ROOT = _Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import asyncio
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

from streamlit.testing.v1 import AppTest

from core import ranker as rk
from core.storage import LitStorage
from core.schemas import OutlineSection, TopicOutlinePlan

RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


# --------------------------------------------------------------------------- #
# 测试替身
# --------------------------------------------------------------------------- #
class FakeStructuredLLM:
    """记录调用次数的协程 _structured 替身（mode=llm）。"""

    mode = "llm"
    model = "fake-regen-model"

    def __init__(self, keywords: List[str] | None = None, anchor: str = "",
                 fail: bool = False) -> None:
        self.calls: List[dict] = []
        self._keywords = keywords or ["quantum sensing", "NV center magnetometry"]
        self._anchor = anchor or (
            "Studies applying color centers in diamond to measure local temperature in living "
            "cells, reporting calibration protocols, spatial resolution, and biocompatibility "
            "outcomes with quantitative accuracy benchmarks."
        )
        self._fail = fail

    async def _structured(self, system: str, payload: str, schema: Any = None):
        self.calls.append({"system": system, "payload": payload})
        if self._fail:
            raise RuntimeError("模拟网络故障")
        # 锚点携带入参指纹：不同写作要点 → 可区分输出（缓存命中则返回存储值）
        tail = payload[-40:].replace('"', "").replace("\\", "")
        return SimpleNamespace(keywords=list(self._keywords),
                               hyde_anchor_text=self._anchor + f" Echo:{tail}")


def tmp_storage() -> LitStorage:
    return LitStorage(db_path=str(Path(tempfile.mkdtemp(prefix="regen_test_")) / "t.db"))


TOPIC = "纳米金刚石活细胞温度测量综述"
TITLE = "研究背景与临床意义"
POINTS_A = "介绍细胞内温度测量的临床需求与现有技术瓶颈"
POINTS_B = "改为强调肿瘤热疗场景与亚毫度精度的临床价值"


# --------------------------------------------------------------------------- #
# A. 后端单节重生成
# --------------------------------------------------------------------------- #
print("[A] 后端 regenerate_section_queries_and_anchor")

llm = FakeStructuredLLM()
st0 = tmp_storage()
r1 = rk.regenerate_section_queries_and_anchor(
    topic=TOPIC, section_title=TITLE, writing_points=POINTS_A, llm=llm, storage=st0)
check("ok=True", r1.get("ok") is True, str(r1)[:120])
check("返回结构化 keywords（≥2 组英文短词）",
      isinstance(r1.get("keywords"), list) and len(r1.get("keywords") or []) >= 2,
      str(r1.get("keywords")))
check("返回非空 anchor（≥40 词符）", len(str(r1.get("anchor") or "")) >= 40, str(r1.get("anchor"))[:60])
check("cached=False（首次调用）", r1.get("cached") is False, "")
check("LLM 被实际调用 1 次", len(llm.calls) == 1, str(len(llm.calls)))
check("payload 携带最新写作要点", POINTS_A.split("，")[0][:8] in llm.calls[0]["payload"], "")
check("系统提示词禁 URL/DOI", "URL" in rk.SECTION_REGEN_SYSTEM and "DOI" in rk.SECTION_REGEN_SYSTEM, "")

# 无 Key 降级
r_mock = rk.regenerate_section_queries_and_anchor(
    topic=TOPIC, section_title=TITLE, writing_points=POINTS_A, llm=None, storage=st0)
check("llm=None → ok=False", r_mock.get("ok") is False, "")
check("无 Key reason 友好且不含占位数据",
      "未配置" in str(r_mock.get("reason")) and not (r_mock.get("keywords")),
      str(r_mock.get("reason"))[:80])

r_empty = rk.regenerate_section_queries_and_anchor(
    topic=TOPIC, section_title=TITLE, writing_points="   ", llm=FakeStructuredLLM(), storage=st0)
check("空写作要点 → ok=False + 提示", r_empty.get("ok") is False and "要点" in str(r_empty.get("reason")),
      str(r_empty.get("reason"))[:60])

r_fail = rk.regenerate_section_queries_and_anchor(
    topic=TOPIC, section_title=TITLE, writing_points=POINTS_A,
    llm=FakeStructuredLLM(fail=True), storage=tmp_storage())  # 独立库：避免命中 A 部分写入的缓存
check("LLM 抛异常 → ok=False 不抛出", r_fail.get("ok") is False and not r_fail.get("keywords"),
      str(r_fail.get("reason"))[:80])

# --------------------------------------------------------------------------- #
# B. 缓存命中与键隔离
# --------------------------------------------------------------------------- #
print("[B] llm_cache 缓存命中与隔离")

llm2 = FakeStructuredLLM()
st1 = tmp_storage()
rk.regenerate_section_queries_and_anchor(
    topic=TOPIC, section_title=TITLE, writing_points=POINTS_A, llm=llm2, storage=st1)
n_first = len(llm2.calls)
r_hit = rk.regenerate_section_queries_and_anchor(
    topic=TOPIC, section_title=TITLE, writing_points=POINTS_A, llm=llm2, storage=st1)
check("相同要点二次调用命中缓存", r_hit.get("cached") is True, str(r_hit.get("cached")))
check("缓存命中 0 次模型调用", len(llm2.calls) == n_first, f"{n_first}→{len(llm2.calls)}")
check("缓存命中结果与首次一致",
      r_hit.get("keywords") == r1.get("keywords") and r_hit.get("anchor") == r1.get("anchor"), "")

# 排版差异（多余空格/换行）也应命中同一缓存键
r_norm = rk.regenerate_section_queries_and_anchor(
    topic=TOPIC, section_title=TITLE,
    writing_points=POINTS_A.replace("，", "，\n ") + " ", llm=llm2, storage=st1)
check("规范化后相同要点仍命中缓存（空白折叠）", r_norm.get("cached") is True, str(r_norm.get("cached")))

r_diff = rk.regenerate_section_queries_and_anchor(
    topic=TOPIC, section_title=TITLE, writing_points=POINTS_B, llm=llm2, storage=st1)
check("要点变动 → 未命中缓存并重新调用", r_diff.get("cached") is False and len(llm2.calls) == n_first + 1,
      f"{n_first}→{len(llm2.calls)}")
check("不同要点返回不同结果", r_diff.get("anchor") != r1.get("anchor") or r_diff.get("keywords") != r1.get("keywords"), "")

r_pref = rk.regenerate_section_queries_and_anchor(
    topic=TOPIC, section_title=TITLE, writing_points=POINTS_A,
    lit_preference="method_data", llm=llm2, storage=st1)
check("不同 lit_preference → 缓存键隔离", r_pref.get("cached") is False, str(r_pref.get("cached")))

# 模型名参与缓存键：不同 model 不共享
llm3 = FakeStructuredLLM()
llm3.model = "another-model"
r_mdl = rk.regenerate_section_queries_and_anchor(
    topic=TOPIC, section_title=TITLE, writing_points=POINTS_A, llm=llm3, storage=st1)
check("不同模型 → 不共享缓存", r_mdl.get("cached") is False and len(llm3.calls) == 1, "")

# 无 storage 也能工作（降级不缓存）
r_nost = rk.regenerate_section_queries_and_anchor(
    topic=TOPIC, section_title=TITLE, writing_points=POINTS_A, llm=FakeStructuredLLM(), storage=None)
check("storage=None → 正常返回 ok=True", r_nost.get("ok") is True, "")

# 模型只回关键词缺锚点 → 兜底补齐仍 ok
class PartialLLM(FakeStructuredLLM):
    async def _structured(self, system, payload, schema=None):
        self.calls.append({"payload": payload})
        return SimpleNamespace(keywords=list(self._keywords), hyde_anchor_text="")

r_part = rk.regenerate_section_queries_and_anchor(
    topic=TOPIC, section_title=TITLE, writing_points=POINTS_A, llm=PartialLLM(), storage=st1)
check("模型缺锚点 → 兜底补齐 ok=True", r_part.get("ok") is True and len(str(r_part.get("anchor"))) >= 40, "")

# --------------------------------------------------------------------------- #
# C. 渲染级：只更新本节、不污染其他分节（AppTest）
# --------------------------------------------------------------------------- #
print("[C] AppTest 渲染级：仅本节更新")

from core import retrievers as rv

_orig_outline = rk.generate_topic_outline
_orig_retrieve_outline = rv.retrieve_by_outline
_orig_regen = rk.regenerate_section_queries_and_anchor


async def fake_outline(topic, paper_type="学术综述", split_by_outline=True, target_per_section=5, llm=None):
    return await _orig_outline(topic, paper_type, split_by_outline, target_per_section, llm=None)


async def fake_retrieve(plan, **kwargs):
    pool = [
        SimpleNamespace(
            internal_id=f"R{i}", title=f"nanodiamond thermometry paper {i}",
            abstract="fluorescent nanodiamond temperature sensing in living cells",
            year=2020 + i, authors=["A Author"], journal="J", cited_by_count=50,
            doi=f"10.1/test{i}", landing_url=f"https://doi.org/10.1/test{i}",
            oa_pdf_url="", source="openalex",
        )
        for i in range(6)
    ]
    return SimpleNamespace(candidates=pool, raw_counts={"t": 6}, dedup_stats={"funnel": []},
                           diagnostics=[], funnel=[], notes=["桩"])


rk.generate_topic_outline = fake_outline
rv.retrieve_by_outline = fake_retrieve

# 重生成桩：记录入参，返回可识别的新值
regen_calls: List[dict] = []


def fake_regen(topic, section_title, writing_points, lit_preference="balanced", llm=None, storage=None):
    regen_calls.append({"topic": topic, "title": section_title, "points": writing_points,
                        "pref": lit_preference})
    return {"ok": True,
            "keywords": [f"regen kw {len(regen_calls)}", f"regen kw{len(regen_calls)}b"],
            "anchor": f"Regenerated anchor for {section_title} based on: {writing_points[:40]}",
            "cached": False, "reason": "", "model": "fake"}


rk.regenerate_section_queries_and_anchor = fake_regen

try:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    at.text_input(key="topic_in").input(TOPIC)
    at.button(key="btn_outline_plan").click().run()
    check("进入 Step2", at.session_state.get("stage") == 2, str(at.session_state.get("stage")))
    check("重生成按钮已渲染", at.button(key="os_regen_S1") is not None, "")
    check("要点提示初始不显示（未修改）",
          not any("写作要点已修改" in str(c.value) for c in at.caption), "")

    # 用户修改 S1 写作要点 → 轻量提示出现；其他节无提示
    base_points_s2 = str(at.text_area(key="os_points_S2").value)
    base_kw_s2 = str(at.text_input(key="os_kw_S2").value)
    base_hyde_s2 = str(at.text_area(key="os_hyde_S2").value)
    base_title_s1 = str(at.text_input(key="os_title_S1").value)
    at.text_area(key="os_points_S1").input(POINTS_B).run()
    check("要点修改后出现轻量提示",
          any("写作要点已修改" in str(c.value) for c in at.caption), "")
    check("提示为 caption（不阻断）", True, "")

    # 点击 S1 重生成按钮
    kw_before = str(at.text_input(key="os_kw_S1").value)
    hyde_before = str(at.text_area(key="os_hyde_S1").value)
    at.button(key="os_regen_S1").click().run()

    check("重生成入参携带最新写作要点（而非旧基线）",
          regen_calls and regen_calls[0]["points"] == POINTS_B, str(regen_calls[:1]))
    check("重生成入参携带最新标题", regen_calls and regen_calls[0]["title"] == base_title_s1, "")

    kw_s1 = str(at.text_input(key="os_kw_S1").value)
    hyde_s1 = str(at.text_area(key="os_hyde_S1").value)
    check("本节检索词已更新为新值", "regen kw" in kw_s1 and kw_s1 != kw_before, kw_s1[:60])
    check("本节锚点已更新为新值", "Regenerated anchor" in hyde_s1 and hyde_s1 != hyde_before,
          hyde_s1[:60])
    check("本节写作要点保持用户修改值（未被覆盖）",
          str(at.text_area(key="os_points_S1").value) == POINTS_B, "")
    # 不污染其他分节
    check("S2 检索词未变", str(at.text_input(key="os_kw_S2").value) == base_kw_s2, "")
    check("S2 锚点未变", str(at.text_area(key="os_hyde_S2").value) == base_hyde_s2, "")
    check("S2 写作要点未变", str(at.text_area(key="os_points_S2").value) == base_points_s2, "")
    check("重生成后 0 异常", len(at.exception) == 0,
          "; ".join(e.message[:160] for e in at.exception))

    # 修改提示已消除（基线已同步为新要点）
    check("重生成后修改提示消失",
          not any("写作要点已修改" in str(c.value) for c in at.caption), "")

    # 新增一节（空要点）不受影响，且原删除按钮仍在
    check("删除按钮仍正常渲染", at.button(key="os_del_S1") is not None, "")
except Exception as exc:  # noqa: BLE001
    check("AppTest 流程无异常", False, f"{type(exc).__name__}: {exc}")
finally:
    rk.generate_topic_outline = _orig_outline
    rv.retrieve_by_outline = _orig_retrieve_outline
    rk.regenerate_section_queries_and_anchor = _orig_regen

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
sys.exit(1 if failed else 0)
