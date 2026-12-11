"""M4 验收：core/analyzer.py 学术共识/冲突雷达 + core/factcheck.py 草稿引文体检。

覆盖：
A. 共识/冲突雷达：JSON 解析、编号回填、伪造编号过滤、非法归因收敛、1 次合并调用、
   prompt 0 URL / 0 裸 DOI、证据 ≤150 词、同输入二次 0 Token、离线兜底不写缓存
B. 引文正则解析：`[1]` / `[1, 2]` / `[1-3]` / `[1–3]` 展开，越界 `[99]` 0-LLM 判错
C. 批量核验与坐标防幻觉：多条合并 1 次调用、有全文走 local_rag、无全文降级 abstract#1、
   真实坐标回填原文、伪造坐标清空、二次体检 0 Token、论断截断
D. AppTest：Step 3 雷达按钮 + 体检表单提交与结果渲染，0 异常
E. FastAPI `/analyze/conflicts` 与 `/analyze/factcheck`：鉴权 401/200、400 校验、返回结构
F. 工程卫生：行数红线、分层（app 无 SQL / Prompt / 正则）、0 密钥、无 PDF / DB 入库

全程临时目录 + 本地临时库 + 假模型，绝不触网、绝不污染 data/litfinder.db。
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
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

os.environ["LLM_API_KEY"] = ""
os.environ["LITFINDER_CONFIG_PERSIST"] = "0"
os.environ["EMBEDDING_FORCE_LOCAL"] = "1"
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
for _proxy in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_proxy, None)

TMP_DIR = Path(tempfile.mkdtemp(prefix="litfinder_m4_"))
DB_FILE = TMP_DIR / "m4.db"
os.environ["LITFINDER_DB_PATH"] = str(DB_FILE)

from core import analyzer as an  # noqa: E402
from core import factcheck as fcheck  # noqa: E402
from core.storage import LitStorage, make_paper_key, reset_storage_singleton  # noqa: E402
from core.ranker import MockLLMClient  # noqa: E402
from core.schemas import (  # noqa: E402
    ConflictPoint, ConflictSide, ConsensusPoint, ConsensusRadarPayload,
    FactCheckItem, FactCheckPayload,
)

RESULTS: List[tuple] = []
WORD = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


# --------------------------------------------------------------------------- #
# 造数：3 篇文献（1 篇有全文切片，1 篇只有摘要，1 篇带 URL/DOI 脏文本）
# --------------------------------------------------------------------------- #
store = LitStorage(str(DB_FILE))
LONG_ABSTRACT = ("Temperature sensing inside living cells remains difficult. " * 12) + \
    "In this cohort of 42 patients the accuracy reached 0.91 on an external validation set. " \
    "Data are available at https://example.org/leak and DOI 10.9999/leak.0001 for reuse."

SPECS = [
    ("10.1000/m4-a", "Cohort study of nanodiamond thermometry", 2019, LONG_ABSTRACT),
    ("10.1000/m4-b", "Randomized trial of intracellular sensing", 2021,
     "A randomized controlled trial with 60 subjects reported 0.87 accuracy in the primary endpoint."),
    ("10.1000/m4-c", "Simulation benchmark for thermometry pipelines", 2023,
     "Simulation benchmark shows 0.95 accuracy in silico over three synthetic cohorts."),
]
PAPERS: List[Dict[str, Any]] = []
for doi, title, year, abstract in SPECS:
    store.upsert_papers([{"doi": doi, "title": title, "year": year, "abstract": abstract,
                          "landing_url": f"https://doi.org/{doi}"}])
    PAPERS.append({"doi": doi, "title": title, "year": year, "abstract": abstract,
                   "landing_url": f"https://doi.org/{doi}",
                   "extracted": {"精度": "0.91", "样本量": "42 例"}})
KEY_A = make_paper_key({"doi": "10.1000/m4-a"})
store.upsert_paper_fulltext(KEY_A, [
    {"coord_ref": "p3#1", "section": "results", "page_num": 3, "para_idx": 1,
     "text": "In the cohort of 42 patients the accuracy reached 0.91 on the external validation set."},
    {"coord_ref": "p4#2", "section": "discussion", "page_num": 4, "para_idx": 2,
     "text": "The pipeline is limited by photon collection efficiency across cell lines."},
], [{"table_ref": "T1", "page_num": 3, "caption": "Table 1 Precision summary",
     "markdown": "| Sample | Precision |\n| --- | --- |\n| S1 | 0.12 |", "csv_text": "Sample,Precision\nS1,0.12\n"}])


class FakeRadar:
    """把模型压成「固定输出」，用来验证代码端的编号过滤与回填。"""

    mode, model, temperature = "llm", "deepseek-chat", 0.0

    def __init__(self, attribution: str = "样本差异", bad_conflict: bool = False) -> None:
        self.attribution, self.bad_conflict, self.calls, self.prompts = attribution, bad_conflict, 0, []

    async def _structured(self, system: str, user: str, schema: Any) -> Any:
        self.calls += 1
        self.prompts.append(user)
        refs = [99, 98] if self.bad_conflict else [3]
        return ConsensusRadarPayload(
            consensus_points=[ConsensusPoint(claim="测温精度普遍高于 0.85", supporting_refs=[1, 2, 99],
                                             strength="强共识", summary="三篇均报告量化精度")],
            conflict_points=[ConflictPoint(topic="样本来源", side_a=ConflictSide(stance="真实队列", refs=[1]),
                                           side_b=ConflictSide(stance="仿真数据", refs=refs),
                                           attribution=self.attribution,
                                           explanation="真实队列与仿真数据不可直接比较")],
            research_gaps=["缺统一指标口径", "缺跨领域外部验证"])


class FakeCheck:
    """把模型压成「按 (claim_id, ref_num) 返回固定坐标」。"""

    mode, model, temperature = "llm", "deepseek-chat", 0.0

    def __init__(self, mapping: Dict[tuple, Dict[str, str]]) -> None:
        self.mapping, self.calls, self.prompts = mapping, 0, []

    async def _structured(self, system: str, user: str, schema: Any) -> Any:
        self.calls += 1
        self.prompts.append(user)
        items = []
        for (claim_id, ref_num), spec in self.mapping.items():
            items.append(FactCheckItem(claim_id=claim_id, ref_num=ref_num, verdict=spec["verdict"],
                                       reason=spec.get("reason", "判定理由"),
                                       evidence_ref=spec.get("ref", ""),
                                       suggestion=spec.get("suggestion", "")))
        return FactCheckPayload(items=items)


# --------------------------------------------------------------------------- #
# A. 共识/冲突雷达
# --------------------------------------------------------------------------- #
print("\n[A] 共识/冲突雷达：单次调用、编号回填、伪造编号过滤、0-Token 复用")
fake = FakeRadar()
diag: Dict[str, Any] = {"warnings": []}
radar = asyncio.run(an.analyze_consensus_and_conflicts(PAPERS, store, topic="纳米金刚石测温",
                                                       diagnostics=diag, llm=fake))
check("返回共识 / 冲突 / 研究空白三段结构",
      {"consensus_points", "conflict_points", "research_gaps"} <= set(radar), str(sorted(radar))[:90])
check("共识点含结论 / 强度 / 依据（v1.6.1：≤2 篇支撑的「强共识」被代码降级）",
      radar["consensus_points"][0]["claim"].startswith("测温精度")
      and radar["consensus_points"][0]["strength"] == "初步共识"
      and "支撑文献不足3篇" in str(radar["consensus_points"][0].get("heterogeneity_note"))
      and bool(radar["consensus_points"][0]["summary"]), str(radar["consensus_points"][0])[:110])
check("越界编号 [99] 被过滤，只剩 1..N 内编号",
      radar["consensus_points"][0]["supporting_refs"] == [1, 2],
      str(radar["consensus_points"][0]["supporting_refs"]))
check("越界过滤计入诊断 filtered_refs=1", diag["filtered_refs"] == 1, str(diag["filtered_refs"]))
check("编号回填真实标题与年份",
      radar["papers"][0]["ref"] == 1 and radar["papers"][0]["title"] == SPECS[0][1]
      and radar["papers"][0]["year"] == 2019, str(radar["papers"][0])[:90])
check("编号回填真实 DOI 与落地页",
      radar["papers"][0]["doi"] == "10.1000/m4-a"
      and radar["papers"][0]["landing_url"] == "https://doi.org/10.1000/m4-a", "")
check("冲突两侧立场与归因齐备",
      radar["conflict_points"][0]["side_a"]["stance"] == "真实队列"
      and radar["conflict_points"][0]["side_b"]["refs"] == [3]
      and radar["conflict_points"][0]["attribution"] == "样本差异", "")
check("研究空白取 1~3 条", len(radar["research_gaps"]) == 2, str(radar["research_gaps"]))
check("首次分析只调用 1 次模型", fake.calls == 1 and diag["llm_calls"] == 1, str(fake.calls))

prompt = json.loads(fake.prompts[0])
check("LLM 入参 0 URL", "http://" not in fake.prompts[0] and "https://" not in fake.prompts[0], "")
check("LLM 入参 0 裸 DOI", not re.search(r"\b10\.\d{4,9}/", fake.prompts[0]), "")
check("每篇证据压缩到 ≤150 词",
      all(len(WORD.findall(item["evidence"])) <= 150 for item in prompt["papers"]),
      str([len(WORD.findall(i["evidence"])) for i in prompt["papers"]]))
check("入参带局部编号 1..N 与方法标签",
      [item["ref"] for item in prompt["papers"]] == [1, 2, 3]
      and prompt["papers"][1]["method"] == "随机对照试验",
      str([(i["ref"], i["method"]) for i in prompt["papers"]]))
check("入参不含真实 DOI 字段（只有编号与元数据）",
      all("doi" not in item for item in prompt["papers"]), str(list(prompt["papers"][0])))

fake2 = FakeRadar()
diag2: Dict[str, Any] = {"warnings": []}
again = asyncio.run(an.analyze_consensus_and_conflicts(PAPERS, store, topic="纳米金刚石测温",
                                                       diagnostics=diag2, llm=fake2))
check("同输入二次分析 0 次 LLM", fake2.calls == 0, str(fake2.calls))
check("二次分析命中 llm_cache", diag2["cache_hits"] == 1 and again["mode"] == "cached",
      f'{diag2["cache_hits"]}/{again["mode"]}')
check("缓存复用结果同样过滤编号并回填元数据",
      again["consensus_points"][0]["supporting_refs"] == [1, 2]
      and again["papers"][2]["doi"] == "10.1000/m4-c", "")

diag3: Dict[str, Any] = {"warnings": []}
offline = asyncio.run(an.analyze_consensus_and_conflicts(PAPERS, store, diagnostics=diag3,
                                                         llm=MockLLMClient()))
check("离线模式 0 次模型调用", diag3["llm_calls"] == 0 and offline["mode"] == "deterministic",
      f'{diag3["llm_calls"]}/{offline["mode"]}')
check("离线兜底按年份与方法分组给出结构化结论",
      bool(offline["consensus_points"]) and bool(offline["conflict_points"])
      and offline["conflict_points"][0]["attribution"] in an.ATTRIBUTIONS, "")
check("离线兜底写入降级提示", any("兜底" in w for w in diag3["warnings"]), str(diag3["warnings"])[:80])
cache_before = store.get_stats()["llm_cache_count"]
asyncio.run(an.analyze_consensus_and_conflicts(PAPERS, store, topic="离线不写缓存",
                                               diagnostics={"warnings": []}, llm=MockLLMClient()))
check("离线兜底不写真实 llm_cache",
      store.get_stats()["llm_cache_count"] == cache_before, str(store.get_stats()["llm_cache_count"]))

diag4: Dict[str, Any] = {"warnings": []}
single = asyncio.run(an.analyze_consensus_and_conflicts(PAPERS[:1], store, diagnostics=diag4,
                                                        llm=FakeRadar()))
check("<2 篇直接拦截：0 次 LLM", diag4["llm_calls"] == 0 and single["mode"] == "skipped",
      f'{diag4["llm_calls"]}/{single["mode"]}')
check("<2 篇返回友好提示", "至少 2 篇" in str(single.get("message")), str(single.get("message")))
empty = asyncio.run(an.analyze_consensus_and_conflicts([], store, diagnostics={"warnings": []},
                                                       llm=FakeRadar()))
check("0 篇不崩溃且 0 次 LLM", empty["mode"] == "skipped" and empty["paper_count"] == 0, "")

many = ([{"doi": f"10.1000/m4-many-{i}", "title": f"Many {i}", "year": 2020 + i} for i in range(10)])
diag5: Dict[str, Any] = {"warnings": []}
truncated = asyncio.run(an.analyze_consensus_and_conflicts(many, store, diagnostics=diag5,
                                                           llm=MockLLMClient()))
check("超 8 篇自动截断", truncated["paper_count"] == 8 and diag5["truncated"] == 2,
      f'{truncated["paper_count"]}/{diag5["truncated"]}')
check("截断写入诊断提示", any("上限 8 篇" in w for w in diag5["warnings"]), str(diag5["warnings"])[:80])

diag6: Dict[str, Any] = {"warnings": []}
dropped = asyncio.run(an.analyze_consensus_and_conflicts(PAPERS, store, topic="非法归因与编号",
                                                         diagnostics=diag6,
                                                         llm=FakeRadar(attribution="魔法差异",
                                                                       bad_conflict=True)))
check("两侧编号全部越界的冲突条目被丢弃", dropped["conflict_points"] == [],
      str(dropped["conflict_points"])[:80])
check("丢弃条目计入 filtered_points", diag6["filtered_points"] == 1, str(diag6["filtered_points"]))
check("丢弃不误伤共识（共识仍保留）", len(dropped["consensus_points"]) == 1, "")
diag7: Dict[str, Any] = {"warnings": []}
other = asyncio.run(an.analyze_consensus_and_conflicts(PAPERS, store, topic="归因收敛",
                                                       diagnostics=diag7, llm=FakeRadar("魔法差异")))
check("非法归因收敛为「其他」", other["conflict_points"][0]["attribution"] == "其他",
      other["conflict_points"][0]["attribution"])

md = radar["markdown"]
check("Markdown 报告含共识表 / 冲突归因 / 研究空白",
      "## 一、学界共识" in md and "## 二、学术冲突与归因" in md and "## 三、研究空白" in md, "")
check("Markdown 报告含编号对照与真实 DOI", "## 附：参与文献编号对照" in md and "10.1000/m4-a" in md, "")
check("Markdown 报告标注 1 次调用 / 0 缓存", "模型调用 1 次" in md and "缓存命中 0" in md, "")

# --------------------------------------------------------------------------- #
# B. 引文正则解析（0 LLM）
# --------------------------------------------------------------------------- #
print("\n[B] 草稿引文正则解析与越界拦截")
DRAFT = ("第一句结论[1]。\n"
         "第二句两个引用[1, 2]。\n"
         "第三句区间[1-3]。\n"
         "第四句短横线[1–3]。\n"
         "第五句不存在[99]。\n"
         "这条没有引用标注，应当被忽略。\n")
diag8: Dict[str, Any] = {"warnings": []}
parsed = asyncio.run(fcheck.check_draft_citations(DRAFT, PAPERS, store, diagnostics=diag8,
                                                  llm=MockLLMClient()))
by_sentence = {group["sentence"].split("[")[0].strip(): group for group in parsed["claims"]}
check("只保留含引用标注的句子", len(parsed["claims"]) == 5, str(len(parsed["claims"])))
check("`[1]` 解析为单编号", by_sentence["第一句结论"]["ref_indices"] == [1],
      str(by_sentence["第一句结论"]["ref_indices"]))
check("`[1, 2]` 解析为两个编号", by_sentence["第二句两个引用"]["ref_indices"] == [1, 2], "")
check("`[1-3]` 展开为 1,2,3", by_sentence["第三句区间"]["ref_indices"] == [1, 2, 3], "")
check("`[1–3]`（en dash）同样展开", by_sentence["第四句短横线"]["ref_indices"] == [1, 2, 3], "")
overflow_group = by_sentence["第五句不存在"]
check("越界编号进入 overflow_refs 且未送模型",
      overflow_group["overflow_refs"] == [99] and overflow_group["legal_refs"] == [], "")
check("越界引用 0-LLM 直接判「越界引用」",
      overflow_group["items"][0]["verdict"] == "越界引用"
      and overflow_group["items"][0]["ref_num"] == 99, str(overflow_group["items"][0])[:80])
check("越界条目给出可落地改法", "1..3" in overflow_group["items"][0]["suggestion"], "")
check("越界条目本身不核验原文",
      overflow_group["items"][0]["verified"] is False and overflow_group["items"][0]["quote_text"] == "", "")
check("越界计数记入诊断", diag8["overflow_refs"] == 1, str(diag8["overflow_refs"]))
check("离线解析 0 次模型调用（MockLLM）", diag8["llm_calls"] == 0, str(diag8["llm_calls"]))
check("统计摘要区分四档判定与越界",
      set(an.VERDICTS + (an.OVERFLOW,)) <= set(parsed["stats"]), str(sorted(parsed["stats"]))[:120])
no_cite = asyncio.run(fcheck.check_draft_citations("整段没有任何引用标注。", PAPERS, store,
                                                   diagnostics={"warnings": []}, llm=MockLLMClient()))
check("无引用标注时返回空结果而不是报错", no_cite["claims"] == [] and no_cite["stats"]["citations"] == 0, "")

# --------------------------------------------------------------------------- #
# C. 批量核验、证据路由与坐标防幻觉
# --------------------------------------------------------------------------- #
print("\n[C] 批量核验与坐标防幻觉")
CHECK_DRAFT = "精度达到 0.91[1]。\n样本量偏小[2]。\n重复验证了同一结论[1]。\n"
fake_check = FakeCheck({
    ("c1", 1): {"verdict": "完全支持", "ref": "p3#1", "reason": "原文直接给出 0.91"},
    ("c2", 2): {"verdict": "部分支持/过度推断", "ref": "abstract#1", "reason": "摘要只说 60 例",
                "suggestion": "把「偏小」改为「60 例，样本有限」"},
    ("c3", 1): {"verdict": "完全支持", "ref": "p99#9", "reason": "编造页码"},
})
diag9: Dict[str, Any] = {"warnings": []}
report = asyncio.run(fcheck.check_draft_citations(CHECK_DRAFT, [{"paper_key": KEY_A},
                                                                {"paper_key": make_paper_key({"doi": "10.1000/m4-b"})}],
                                                  store, diagnostics=diag9, llm=fake_check))
check("三条合法引用合并为 1 次模型调用", fake_check.calls == 1 and diag9["llm_calls"] == 1,
      str(fake_check.calls))
check("逐条判定条数 = 合法引用条数",
      sum(len(g["items"]) for g in report["claims"]) == 3,
      str([(g["claim_id"], len(g["items"])) for g in report["claims"]]))
items = [item for group in report["claims"] for item in group["items"]]
case1 = next(i for i in items if i["claim_id"] == "c1")
case2 = next(i for i in items if i["claim_id"] == "c2")
case3 = next(i for i in items if i["claim_id"] == "c3")
check("有全文时走 local_rag 精准证据段", case1["source_type"] == "fulltext", case1["source_type"])
check("真实坐标核验通过并回填原句",
      case1["verified"] is True and "0.91" in case1["quote_text"], case1["quote_text"][:60])
check("回填真实页码与章节", case1["page_num"] == 3 and case1["section"] == "results",
      f'{case1["page_num"]}/{case1["section"]}')
check("回填真实 DOI 与落地页",
      case1["doi"] == "10.1000/m4-a" and case1["landing_url"] == "https://doi.org/10.1000/m4-a", "")
check("无全文时降级 abstract_fallback 且坐标 abstract#1",
      case2["source_type"] == "abstract_fallback" and case2["evidence_ref"] == "abstract#1", "")
check("摘要兜底也能核验并回填原句",
      case2["verified"] is True and "60 subjects" in case2["quote_text"], case2["quote_text"][:40])
check("部分支持同时给出改写建议", "60 例" in case2["suggestion"], case2["suggestion"][:40])
check("伪造坐标 p99#9 被清空", case3["evidence_ref"] == "", repr(case3["evidence_ref"]))
check("伪造坐标标记 verified=False", case3["verified"] is False, "")
check("伪造坐标不产生任何原文回填",
      case3["quote_text"] == "" and case3["page_num"] == 0, "")
check("拦截数记入诊断 filtered_refs=1", diag9["filtered_refs"] == 1, str(diag9["filtered_refs"]))
check("核验通过数 = 2", diag9["verified_refs"] == 2, str(diag9["verified_refs"]))
# 判定与核验是两件事：模型判「完全支持」但坐标编造时仍保留判定，只把 verified 置 False
check("统计摘要判定分布正确（2 完全支持 / 1 过度推断）",
      report["stats"]["完全支持"] == 2 and report["stats"]["部分支持/过度推断"] == 1
      and report["stats"]["证据不足"] == 0, str(report["stats"]))
prompt_check = fake_check.prompts[0]
check("体检入参 0 URL", "http://" not in prompt_check and "https://" not in prompt_check, "")
check("体检入参 0 裸 DOI", not re.search(r"\b10\.\d{4,9}/", prompt_check), "")
check("体检入参带真实坐标标签", "p3#1" in prompt_check and "abstract#1" in prompt_check, "")
check("脏摘要中的 URL / 裸 DOI 在入参里被替换为占位符",
      "[链接已移除]" not in prompt_check, "本篇走抽取结论，摘要未入参（见下方专门用例）")

diag10: Dict[str, Any] = {"warnings": []}
fake_check2 = FakeCheck({("c1", 1): {"verdict": "完全支持", "ref": "p4#2"}})
again_report = asyncio.run(fcheck.check_draft_citations(CHECK_DRAFT, [{"paper_key": KEY_A},
                                                                    {"paper_key": make_paper_key({"doi": "10.1000/m4-b"})}],
                                                        store, diagnostics=diag10, llm=fake_check2))
check("同草稿二次体检 0 次 LLM", fake_check2.calls == 0, str(fake_check2.calls))
check("二次体检命中 llm_cache", diag10["cache_hits"] == 1 and again_report["mode"] == "cached",
      f'{diag10["cache_hits"]}/{again_report["mode"]}')
again_case1 = next(i for g in again_report["claims"] for i in g["items"] if i["claim_id"] == "c1")
check("缓存复用结果同样逐条核验坐标", again_case1["verified"] is True, "")

diag11: Dict[str, Any] = {"warnings": []}
cached_result = asyncio.run(fcheck.check_draft_citations(CHECK_DRAFT, [{"paper_key": KEY_A},
                                                                     {"paper_key": make_paper_key({"doi": "10.1000/m4-b"})}],
                                                         store, diagnostics=diag11, llm=MockLLMClient()))
check("离线体检即便命中缓存也 0 Token（Mock 不调模型）", diag11["llm_calls"] == 0, "")

long_draft = "".join(f"第{i}条论断引用了文献[{1 + i % 3}]。\n" for i in range(20))
diag12: Dict[str, Any] = {"warnings": []}
capped = asyncio.run(fcheck.check_draft_citations(long_draft, PAPERS, store, max_claims=15,
                                                  diagnostics=diag12, llm=fake_check))
check("单次体检最多 15 条论断", diag12["truncated_claims"] == 5, str(diag12["truncated_claims"]))
check("超出部分标 skipped 且不送模型",
      sum(1 for g in capped["claims"] if g["skipped"]) == 5
      and sum(len(g["items"]) for g in capped["claims"]) == 15, "")
check("截断写入诊断提示", any("上限 15 条" in w for w in diag12["warnings"]), "")

fmd = report["markdown"]
check("体检报告含原句与页码", "原文（`p3#1`" in fmd and "第 3 页" in fmd, "")
check("体检报告含统计摘要与建议",
      f"完全支持 {report['stats']['完全支持']}" in fmd and "60 例" in fmd, "")

print("\n[C+] 证据脱敏：无抽取结论时摘要入参也必须 0 URL / 0 裸 DOI")
DIRTY_KEY = make_paper_key({"doi": "10.9999/m4-dirty"})
store.upsert_papers([{"doi": "10.9999/m4-dirty", "title": "Dirty abstract paper", "year": 2022,
                      "abstract": "Data are available at https://example.org/leak and DOI "
                                  "10.9999/leak.0001 for reuse; accuracy reached 0.77."}])
dirty = [{"paper_key": DIRTY_KEY}, {"paper_key": KEY_A}]
diag_dirty: Dict[str, Any] = {"warnings": []}
dirty_fake = FakeRadar()
asyncio.run(an.analyze_consensus_and_conflicts(dirty, store, diagnostics=diag_dirty, llm=dirty_fake))
dirty_prompt = dirty_fake.prompts[0]
check("雷达入参中脏摘要的 URL 被擦除", "https://example.org/leak" not in dirty_prompt
      and "[链接已移除]" in dirty_prompt, "")
check("雷达入参中脏摘要的裸 DOI 被擦除", "10.9999/leak.0001" not in dirty_prompt
      and "[DOI 已移除]" in dirty_prompt, "")
diag_dirty2: Dict[str, Any] = {"warnings": []}
dirty_check = FakeCheck({("c1", 1): {"verdict": "证据不足", "ref": ""}, ("c1", 2): {"verdict": "证据不足", "ref": ""}})
asyncio.run(fcheck.check_draft_citations("脏摘要句[1]。另一句[2]。", dirty, store,
                                         diagnostics=diag_dirty2, llm=dirty_check))
dirty_prompt2 = dirty_check.prompts[0]
check("体检入参中脏摘要的 URL / DOI 同样被擦除",
      "https://example.org/leak" not in dirty_prompt2 and "10.9999/leak.0001" not in dirty_prompt2
      and "[链接已移除]" in dirty_prompt2, "")

# --------------------------------------------------------------------------- #
# D. AppTest：Step 3 雷达 + 体检
# --------------------------------------------------------------------------- #
print("\n[D] AppTest：共识雷达与草稿引文体检")
APP_SRC = Path("app.py").read_text(encoding="utf-8")
APP_VERSION = re.search(r'APP_STATE_VERSION = "([^"]+)"', APP_SRC).group(1)
from streamlit.testing.v1 import AppTest  # noqa: E402
from core.schemas import OutlineSection, SectionPaperRow, TopicOutlinePlan  # noqa: E402

RADAR_CALLS: List[Dict[str, Any]] = []
CHECK_CALLS: List[str] = []


async def fake_radar(papers, storage, topic="", diagnostics=None, llm=None, max_papers=8):
    RADAR_CALLS.append({"papers": list(papers), "topic": topic})
    if isinstance(diagnostics, dict):
        diagnostics.update({"llm_calls": 1, "cache_hits": 0, "filtered_refs": 1, "filtered_points": 0,
                            "warnings": ["雷达演示降级"]})
    return {"mode": "llm", "topic": topic, "paper_count": len(papers),
            "papers": [{"ref": num, "paper_key": f"k{num}", "title": f"演示文献 {num}",
                        "year": 2020 + num, "doi": f"10.1000/demo-{num}",
                        "landing_url": f"https://doi.org/10.1000/demo-{num}"}
                       for num in range(1, len(papers) + 1)],
            "consensus_points": [{"claim": "精度普遍高于 0.85", "supporting_refs": [1],
                                  "strength": "强共识", "summary": "三篇均报告量化精度"}],
            "conflict_points": [{"topic": "样本来源", "side_a": {"stance": "真实队列", "refs": [1]},
                                 "side_b": {"stance": "仿真数据", "refs": [2]}, "attribution": "样本差异",
                                 "explanation": "真实队列与仿真数据不可直接比较"}],
            "research_gaps": ["缺统一指标口径"],
            "diagnostics": {"llm_calls": 1, "cache_hits": 0, "filtered_refs": 1, "filtered_points": 0,
                            "warnings": ["雷达演示降级"]},
            "markdown": "# 学术共识与冲突雷达\n\n## 一、学界共识\n\n| 精度 | 强共识 |\n"}


async def fake_check(draft_text, ref_papers, storage, max_claims=15, diagnostics=None, llm=None):
    CHECK_CALLS.append(str(draft_text))
    if isinstance(diagnostics, dict):
        diagnostics.update({"llm_calls": 1, "cache_hits": 0, "truncated_claims": 0, "overflow_refs": 1,
                            "abstract_fallbacks": 0, "verified_refs": 1, "filtered_refs": 0,
                            "warnings": []})
    return {"mode": "llm",
            "ref_map": [{"ref": 1, "paper_key": "k1", "title": "演示文献 1", "year": 2021,
                         "doi": "10.1000/demo-1", "landing_url": "https://doi.org/10.1000/demo-1"}],
            "claims": [{"claim_id": "c1", "sentence": "精度 0.09 K[1]，另见[99]。", "ref_indices": [1, 99],
                        "skipped": False, "items": [
                            {"claim_id": "c1", "sentence": "精度 0.09 K[1]，另见[99]。", "ref_num": 1,
                             "verdict": "完全支持", "reason": "原文直接支持", "evidence_ref": "p3#1",
                             "verified": True, "quote_text": "Precision reached 0.09 kelvin.",
                             "page_num": 3, "section": "results", "source_type": "fulltext",
                             "suggestion": "", "title": "演示文献 1", "year": 2021,
                             "doi": "10.1000/demo-1", "landing_url": "https://doi.org/10.1000/demo-1"},
                            {"claim_id": "c1", "sentence": "精度 0.09 K[1]，另见[99]。", "ref_num": 99,
                             "verdict": "越界引用", "reason": "参考文献只有 1 篇，编号 [99] 不存在",
                             "evidence_ref": "", "verified": False, "quote_text": "", "page_num": 0,
                             "section": "", "source_type": "none", "title": "", "year": None,
                             "doi": "", "landing_url": "",
                             "suggestion": "把 [99] 改成 1..1 内的真实编号"}]}],
            "stats": {"claims": 1, "citations": 2, "完全支持": 1, "部分支持/过度推断": 0,
                      "与原文矛盾": 0, "证据不足": 0, "越界引用": 1},
            "diagnostics": {"llm_calls": 1, "cache_hits": 0, "truncated_claims": 0, "overflow_refs": 1,
                            "abstract_fallbacks": 0, "verified_refs": 1, "filtered_refs": 0,
                            "warnings": []},
            "markdown": "# 草稿引文体检报告\n\n- 越界引用 1 处\n\n- 原文（`p3#1` · 第 3 页）"}


an.analyze_consensus_and_conflicts = fake_radar  # type: ignore[assignment]
an.check_draft_citations = fake_check  # type: ignore[assignment]
plan = TopicOutlinePlan(topic="测试主题", split_by_outline=True, sections=[
    OutlineSection(section_id="S1", title="第一节", target_count=2)])
rows = [SectionPaperRow(internal_id="p1", title="Seed Alpha", year=2018, doi="10.1000/seed-a",
                        landing_url="https://doi.org/10.1000/seed-a", global_index=1,
                        section_id="S1", cited_by_count=120,
                        extracted={"精度": "0.09 K"})]
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
at.session_state["state_ver"] = APP_VERSION
at.session_state["mode"] = "outline"
at.session_state["stage"] = 3
at.session_state["outline_plan"] = plan
at.session_state["outline_rows"] = rows
at.session_state["outline_counts"] = {"openalex": 12}
at.session_state["outline_diag"] = {}
at.run()
check("主题模式 Step 3 首屏 0 异常", not at.exception, str(at.exception))
check("共识雷达按钮已渲染", any(b.key == "btn_radar_outline" for b in at.button),
      str([b.key for b in at.button]))
check("体检表单（text_area + 按钮）已渲染",
      any(t.key == "draft_outline" for t in at.text_area)
      and any(b.key == "btn_factcheck_outline" for b in at.button), "")
at.button(key="btn_radar_outline").click().run()
check("点击共识雷达后 0 异常", not at.exception, str(at.exception))
check("雷达入口被调用一次", len(RADAR_CALLS) == 1, str(len(RADAR_CALLS)))
check("雷达结果持久化到 session_state", at.session_state["conflict_radar"] is not None)
markdown_text = "\n".join(m.value for m in at.markdown)
check("共识表渲染结论与强度",
      any("精度普遍高于 0.85" in d.value.to_string() for d in at.dataframe), "")
check("冲突卡片渲染两侧立场与归因",
      "样本来源" in markdown_text and "真实队列" in markdown_text and "样本差异" in markdown_text, "")
check("研究空白区块渲染", "缺统一指标口径" in markdown_text, "")
check("雷达诊断摘要显示调用次数与过滤数",
      any("模型调用 1 次" in c.value and "过滤非法编号 1 个" in c.value for c in at.caption), "")
check("雷达降级提示以 warning 展示", any("雷达演示降级" in w.value for w in at.warning), "")

at.text_area(key="draft_outline").input("精度 0.09 K[1]，另见[99]。").run()
at.button(key="btn_factcheck_outline").click().run()
check("提交体检后 0 异常", not at.exception, str(at.exception))
check("体检入口被调用一次且收到草稿原文", len(CHECK_CALLS) == 1 and "另见" in CHECK_CALLS[0],
      str(CHECK_CALLS)[:80])
check("体检结果持久化到 session_state", at.session_state["factcheck_result"] is not None)
metrics = {m.label: m.value for m in at.metric}
check("体检统计摘要按严重程度展示",
      metrics.get("完全支持") == "1" and metrics.get("越界引用") == "1", str(metrics))
check("逐条核查卡片渲染原文与页码",
      "Precision reached 0.09 kelvin." in "\n".join(m.value for m in at.caption)
      or "Precision reached 0.09 kelvin." in "\n".join(m.value for m in at.markdown), "")
check("越界引用判定可见", any("越界引用" in m.value for m in at.markdown), "")

seed_at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
seed_at.session_state["state_ver"] = APP_VERSION
seed_at.run()
check("种子模式首屏 0 异常（无结果时不崩溃）", not seed_at.exception, str(seed_at.exception))

# --------------------------------------------------------------------------- #
# E. FastAPI 两个新端点
# --------------------------------------------------------------------------- #
print("\n[E] POST /analyze/conflicts 与 /analyze/factcheck")
from fastapi.testclient import TestClient  # noqa: E402

import api_server as api  # noqa: E402

api.analyze_consensus_and_conflicts = fake_radar  # type: ignore[assignment]
api.check_draft_citations = fake_check  # type: ignore[assignment]
client = TestClient(api.app)
payload_papers = [{"doi": "10.1000/demo-1", "title": "演示文献 1", "year": 2021}]
r = client.post("/analyze/conflicts", json={"papers": payload_papers, "topic": "演示主题"})
check("本机免密 200（conflicts）", r.status_code == 200, str(r.status_code))
body = r.json()
check("返回共识 / 冲突 / 空白 / 编号对照",
      body.get("ok") is True and body["consensus_points"] and body["conflict_points"]
      and body["research_gaps"] and body["papers"][0]["ref"] == 1, str(list(body))[:100])
check("返回诊断摘要与 Markdown 报告",
      {"llm_calls", "cache_hits", "filtered_refs"} <= set(body.get("diagnostics") or {})
      and body.get("markdown", "").startswith("# 学术共识"), "")
check("topic 透传到雷达", RADAR_CALLS[-1]["topic"] == "演示主题", RADAR_CALLS[-1]["topic"])
check("空入参 400（conflicts）",
      client.post("/analyze/conflicts", json={}).status_code == 400, "")

r2 = client.post("/analyze/factcheck", json={"draft_text": "精度 0.09 K[1]，另见[99]。",
                                             "paper_keys": ["doi:10.1000/m4-a"]})
check("本机免密 200（factcheck）", r2.status_code == 200, str(r2.status_code))
body2 = r2.json()
check("返回逐条判定 + 统计 + 编号对照",
      body2["claims"][0]["items"][0]["verdict"] == "完全支持"
      and body2["stats"]["越界引用"] == 1 and body2["ref_map"][0]["ref"] == 1, "")
check("返回核验后的原文与坐标",
      body2["claims"][0]["items"][0]["evidence_ref"] == "p3#1"
      and body2["claims"][0]["items"][0]["verified"] is True, "")
check("返回诊断摘要与 Markdown 报告",
      {"llm_calls", "verified_refs", "overflow_refs"} <= set(body2.get("diagnostics") or {})
      and body2.get("markdown", "").startswith("# 草稿引文体检"), "")
check("空草稿 400（factcheck）",
      client.post("/analyze/factcheck", json={"paper_keys": ["doi:x"]}).status_code == 400, "")
check("缺参考文献 400（factcheck）",
      client.post("/analyze/factcheck", json={"draft_text": "x[1]"}).status_code == 400, "")

os.environ["LITFINDER_API_TOKEN"] = "m4-token"
r401 = client.post("/analyze/conflicts", json={"papers": payload_papers})
r200 = client.post("/analyze/conflicts", json={"papers": payload_papers},
                   headers={"Authorization": "Bearer m4-token"})
f401 = client.post("/analyze/factcheck", json={"draft_text": "x[1]", "paper_keys": ["doi:x"]})
f200 = client.post("/analyze/factcheck", json={"draft_text": "x[1]", "paper_keys": ["doi:x"]},
                   headers={"Authorization": "Bearer m4-token"})
check("配置 token 后 conflicts 无凭据 401 / 带凭据 200",
      r401.status_code == 401 and r200.status_code == 200, f"{r401.status_code}/{r200.status_code}")
check("配置 token 后 factcheck 无凭据 401 / 带凭据 200",
      f401.status_code == 401 and f200.status_code == 200, f"{f401.status_code}/{f200.status_code}")
os.environ.pop("LITFINDER_API_TOKEN", None)
paths = client.get("/openapi.json").json()["paths"]
check("OpenAPI 已收录两个新端点",
      {"/analyze/conflicts", "/analyze/factcheck"} <= set(paths), str(sorted(paths))[:120])
check("API 版本已升级（≥1.6）",
      tuple(int(x) for x in api.API_VERSION.split(".")) >= (1, 6), api.API_VERSION)
tools = asyncio.run(__import__("mcp_server").server.list_tools())
names = {t.name for t in tools}
check("MCP 已暴露 analyze_conflicts 与 check_draft_citations",
      {"analyze_conflicts", "check_draft_citations"} <= names, str(sorted(names)))

# --------------------------------------------------------------------------- #
# F. 工程卫生与安全
# --------------------------------------------------------------------------- #
print("\n[F] 分层、行数与泄露扫描")
AN_SRC = Path("core/analyzer.py").read_text(encoding="utf-8")
FC_SRC = Path("core/factcheck.py").read_text(encoding="utf-8")
check("analyzer.py 行数 ≤ 350", len(AN_SRC.splitlines()) <= 350, str(len(AN_SRC.splitlines())))
check("analyzer/factcheck 不含任何 SQL",
      not any(kw in (AN_SRC + FC_SRC).upper()
              for kw in ("SELECT ", "INSERT INTO", "CREATE TABLE", "PRAGMA ")), "")
check("app.py 不含共识/体检 Prompt", "CONSENSUS_SYSTEM" not in APP_SRC and "FACTCHECK_SYSTEM" not in APP_SRC, "")
check("app.py 不含引文正则解析",
      "_CITE_RE" not in APP_SRC and "_RANGE_RE" not in APP_SRC and "re.compile(r\"\\[" not in APP_SRC, "")
check("app.py 不含 SQL", not any(kw in APP_SRC.upper()
                                 for kw in ("SELECT ", "INSERT INTO", "CREATE TABLE", "PRAGMA ")), "")
api_src = Path("scripts/api_server.py").read_text(encoding="utf-8")
check("api_server.py 不含 SQL",
      not any(kw in api_src.upper() for kw in ("SELECT ", "INSERT INTO", "CREATE TABLE")), "")
heavy = ("networkx", "torch", "tensorflow", "transformers", "numpy", "pandas", "sklearn")
imports = [line for line in (AN_SRC + FC_SRC).splitlines() if line.startswith(("import ", "from "))]
check("analyzer/factcheck 未引入重型依赖",
      not [line for line in imports if any(token in line for token in heavy)], str(imports)[:120])
check("analyzer/factcheck 不直接导入模型客户端",
      not [line for line in imports if any(t in line for t in ("openai", "LLMClient", "anthropic"))], "")
readme = Path("README.md").read_text(encoding="utf-8")
check("README 已补 M4 能力说明", "M4" in readme and "共识" in readme and "引文体检" in readme, "")
check("README 已补两个 /analyze 端点",
      "/analyze/conflicts" in readme and "/analyze/factcheck" in readme, "")
check("README 已补 check_m4_analyzer", "check_m4_analyzer.py" in readme, "")
tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.splitlines()
check("无 .pdf / .db 进入版本库",
      not [p for p in tracked if p.lower().endswith(".pdf") or p.endswith((".db", ".db-wal", ".db-shm"))], "")
check("data/ 未进入版本库", not [p for p in tracked if p.startswith("data/")])
scan = AN_SRC + FC_SRC + Path(__file__).read_text(encoding="utf-8") + APP_SRC
check("新增文件无硬编码密钥",
      not re.search(r"(sk-[A-Za-z0-9]{20,}|api[_-]?key\s*[:=]\s*['\"][^'\"]{12,})", scan), "")
staged = subprocess.run(["git", "diff", "--cached", "--name-only"],
                        capture_output=True, text=True).stdout.splitlines()
check("暂存区无 .env / .db / .pdf",
      not [p for p in staged if p.endswith((".env", ".db", ".pdf"))], str(staged[:5]))

# --------------------------------------------------------------------------- #
# 汇总 + 清理
# --------------------------------------------------------------------------- #
reset_storage_singleton()
store.close()
in_temp = str(DB_FILE).startswith(str(TMP_DIR))
shutil.rmtree(TMP_DIR, ignore_errors=True)
check("测试库建在临时目录", in_temp, str(DB_FILE))
check("临时目录已清理", not TMP_DIR.exists(), str(TMP_DIR))

passed = sum(1 for ok, _, _ in RESULTS if ok)
failed = [(name, detail) for ok, name, detail in RESULTS if not ok]
print("\n" + "=" * 60)
if failed:
    print("失败项：")
    for name, detail in failed:
        print(f"  - {name}" + (f"  [{detail}]" if detail else ""))
print(f"共 {len(RESULTS)} 项，通过 {passed} 项，失败 {len(RESULTS) - passed} 项")
print("=" * 60)
sys.exit(0 if passed == len(RESULTS) else 1)
