"""v1.3 增量验收：EngineConfig 配置中心 + 双通道 AI 控制接口。

覆盖：
A. EngineConfig 字段级钳位与派生（hard_filters / effective_columns）
B. apply_patch：diff / warnings / 年份互换 / 未知字段 / 非法数值
C. ConfigManager：撤销栈、落盘重载、初始化播种
D. nl_to_config_patch：离线正则兜底、模拟 LLM 增量补丁、LLM 失败降级
E. FastAPI：鉴权 401/200、GET /config、PATCH 双模式、undo、400 分支
F. /search/seed 离线全链路 + URL 泄露 0
G. /search/outline 离线全链路 + 引文 + URL 泄露 0
H. AppTest：侧边栏 AI 调参 → 控件联动 → 撤销还原
I. 工程卫生：版本戳、依赖、忽略规则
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
from types import SimpleNamespace
from typing import Any, Dict, List

# 测试全程离线：先占位空值，dotenv 不会覆盖已存在的环境变量
os.environ["LLM_API_KEY"] = ""
os.environ["LITFINDER_CONFIG_PERSIST"] = "0"
os.environ["EMBEDDING_FORCE_LOCAL"] = "1"
# M1 起 AppTest 会初始化本地库：指到临时目录，避免污染 data/litfinder.db
_DB_TMP = tempfile.mkdtemp(prefix="litfinder_v13_db_")
os.environ["LITFINDER_DB_PATH"] = os.path.join(_DB_TMP, "v13.db")

from fastapi.testclient import TestClient  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import api_server as api  # noqa: E402
from core import ranker as rk  # noqa: E402
from core import retrievers as rv  # noqa: E402
from core.config_manager import (  # noqa: E402
    ConfigManager,
    ConfigPatch,
    EngineConfig,
    DEFAULT_EXTRACT_COLUMNS,
    apply_patch,
    format_diff,
    nl_to_config_patch,
    regex_config_patch,
)
from core.schemas import (  # noqa: E402
    EvaluationBatch,
    OutlineSection,
    PaperCandidate,
    PaperEvaluation,
    SectionEvalBatch,
    SectionPaperEval,
    TopicOutlinePlan,
)

RESULTS: List[tuple[bool, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


def cand(i: str, title: str, abstract: str = "nanodiamond temperature measurement in living cells") -> PaperCandidate:
    return PaperCandidate(
        internal_id=i,
        title=title,
        abstract=abstract,
        year=2021,
        authors=["John R. Smith", "Kai Lee"],
        journal="Nature Nanotechnology",
        cited_by_count=120,
        doi=f"10.1038/test.{i}",
        landing_url=f"https://doi.org/10.1038/test.{i}",
        oa_pdf_url=f"https://example.org/{i}.pdf",
        source="openalex",
    )


URL_PATTERN = re.compile(r"https?://|10\.\d{4,9}/")


class CaptureLLM:
    """模拟真实 LLM：记录「本该发出的载荷」，并按 schema 返回确定性结构。"""

    mode = "llm"

    def __init__(self) -> None:
        self.calls: List[Dict[str, str]] = []

    async def _structured(self, system: str, payload: str, schema: Any) -> Any:
        name = getattr(schema, "__name__", "")
        self.calls.append({"system": system, "payload": payload, "schema": name})
        if name == "TopicOutlinePlan":
            return TopicOutlinePlan(
                topic="纳米金刚石活细胞温度测量",
                paper_type="学术综述",
                split_by_outline=True,
                sections=[
                    OutlineSection(
                        section_id="S1", title="测量原理与方法", keywords=["nanodiamond", "temperature"],
                        target_count=3, hyde_anchor_text="nanodiamond temperature sensing in living cells",
                    ),
                    OutlineSection(
                        section_id="S2", title="细胞实验与应用", keywords=["living cell", "measurement"],
                        target_count=3, hyde_anchor_text="living cell measurement application",
                    ),
                    OutlineSection(
                        section_id="S3", title="标定与挑战", keywords=["calibration", "resolution"],
                        target_count=3, hyde_anchor_text="calibration and resolution challenges",
                    ),
                ],
                global_pubmed_keywords=["nanodiamond", "temperature"],
            )
        if name == "SectionEvalBatch":
            papers = json.loads(payload).get("papers", [])
            return SectionEvalBatch(
                evaluations=[
                    SectionPaperEval(
                        internal_id=p["internal_id"], section_id="", relevance_score=6.0,
                        citation_role="方法/数据支撑", citation_usage="可用于本节方法对比",
                    )
                    for p in papers if p.get("internal_id")
                ]
            )
        if name == "EvaluationBatch":
            papers = json.loads(payload).get("papers", [])
            return EvaluationBatch(
                evaluations=[
                    PaperEvaluation(
                        internal_id=p["internal_id"], relevance_score=6.0,
                        relevance_reason="离线桩", extracted={},
                    )
                    for p in papers if p.get("internal_id")
                ]
            )
        if name == "ConfigPatch":
            return ConfigPatch(top_n=25)
        raise AssertionError(f"未预期的结构化 schema：{name}")

    async def evaluate(self, batch, columns, requirement, **kwargs):
        self.calls.append(
            {
                "system": "精排",
                "payload": json.dumps([rk._llm_paper(c) for c in batch], ensure_ascii=False),
                "schema": "evaluate",
            }
        )
        return [
            PaperEvaluation(
                internal_id=c.internal_id,
                relevance_score=6.0,
                relevance_reason="离线桩",
                extracted={col: "摘要未提及" for col in columns},
            )
            for c in batch
        ]

    def leaked(self) -> List[str]:
        return [c["payload"] for c in self.calls if URL_PATTERN.search(c["payload"])]


# --------------------------------------------------------------------------- #
# A. EngineConfig 钳位
# --------------------------------------------------------------------------- #
print("[A] EngineConfig 字段级钳位")

check("top_n 默认 10", EngineConfig().top_n == 10, str(EngineConfig().top_n))
check("top_n=999 钳位到 50", EngineConfig(top_n=999).top_n == 50, str(EngineConfig(top_n=999).top_n))
check("top_n=1 钳位到 5", EngineConfig(top_n=1).top_n == 5, str(EngineConfig(top_n=1).top_n))
check("target_per_section=0 → 1", EngineConfig(target_per_section=0).target_per_section == 1)
check("target_per_section=99 → 15", EngineConfig(target_per_section=99).target_per_section == 15)
check("openalex_per_page=5 → 10", EngineConfig(openalex_per_page=5).openalex_per_page == 10)
check("openalex_per_page=500 → 100", EngineConfig(openalex_per_page=500).openalex_per_page == 100)
check("rocchio_pos_weight=9 → 1.5", abs(EngineConfig(rocchio_pos_weight=9).rocchio_pos_weight - 1.5) < 1e-9)
check("rocchio_neg_weight=-1 → 0.0", abs(EngineConfig(rocchio_neg_weight=-1).rocchio_neg_weight) < 1e-9)
check("年份 1800 → 1900", EngineConfig(year_min=1800).year_min == 1900)
check("年份 3000 → 2030", EngineConfig(year_max=3000).year_max == 2030)
check("language=English → en", EngineConfig(language="English").language == "en")
check("language=中文 → zh", EngineConfig(language="中文").language == "zh")

_many = [f"列{i}" for i in range(30)]
check("抽取列超 15 个被截断", len(EngineConfig(extract_columns=_many).extract_columns) == 15)
check("抽取列空值回落默认", EngineConfig(extract_columns=[]).extract_columns == DEFAULT_EXTRACT_COLUMNS)
check("字符串布尔 'false' → False", EngineConfig(enable_s2="false").enable_s2 is False)
check("字符串布尔 '是' → True", EngineConfig(require_abstract="是").require_abstract is True)

_ec = EngineConfig(top_n=20, year_min=2020, year_max=2024, language="en", require_abstract=True)
check("hard_filters 带年份/语言/摘要", _ec.hard_filters() == {
    "require_abstract": True, "year_min": 2020, "year_max": 2024, "language": "en"
}, str(_ec.hard_filters()))
check("hard_filters 空条件不带键", EngineConfig().hard_filters() == {"require_abstract": True})
check("effective_columns 覆盖优先", _ec.effective_columns(["研究设计"]) == ["研究设计"])
check("effective_columns 回落配置", _ec.effective_columns(None) == list(_ec.extract_columns))
check("summary_line 含关键项", "TopN 20" in _ec.summary_line() and "2020–2024" in _ec.summary_line())


# --------------------------------------------------------------------------- #
# B. apply_patch
# --------------------------------------------------------------------------- #
print("\n[B] apply_patch 安全钳位与摘要")

base = EngineConfig()
new_cfg, diff, warnings = apply_patch(base, {"top_n": 500})
check("越界钳位生效", new_cfg.top_n == 50, str(new_cfg.top_n))
check("越界产生 warning", any("top_n=500" in w and "钳位" in w for w in warnings), str(warnings))
check("diff 记录 before/after", diff == [{"field": "top_n", "before": 10, "after": 50}], str(diff))
check("摘要格式 top_n: 10 → 50", format_diff(diff) == "top_n: 10 → 50", format_diff(diff))

new_cfg, diff, warnings = apply_patch(base, {"enable_s2": False, "top_n": 12})
check("多字段 diff 顺序稳定", [d["field"] for d in diff] == ["top_n", "enable_s2"], str(diff))
check("摘要用竖线拼接", "top_n: 10 → 12 | enable_s2: True → False" == format_diff(diff))

new_cfg, diff, warnings = apply_patch(base, {"top_n": "abc"})
check("非数字被忽略且不崩溃", diff == [] and any("非数字" in w for w in warnings), str(warnings))

new_cfg, diff, warnings = apply_patch(base, {"year_min": 2024, "year_max": 2018})
check("年份颠倒自动交换", (new_cfg.year_min, new_cfg.year_max) == (2018, 2024), str((new_cfg.year_min, new_cfg.year_max)))
check("年份交换有 warning", any("颠倒" in w for w in warnings), str(warnings))

new_cfg, diff, warnings = apply_patch(base, {"unknown_field": 1})
check("未知字段被忽略并提示", diff == [] and any("不参与配置" in w for w in warnings), str(warnings))

new_cfg, diff, warnings = apply_patch(base, {"language": "Klingon"})
check("无法识别语言 → 清除过滤", new_cfg.language is None and any("语言" in w for w in warnings), str(warnings))

new_cfg, diff, warnings = apply_patch(base, {"add_extract_columns": ["开源代码"]})
check("加列生效且不重复", "开源代码" in new_cfg.extract_columns and len(new_cfg.extract_columns) == len(base.extract_columns) + 1)
check("加列摘要压缩为条数", "个（+开源代码）" in format_diff(diff), format_diff(diff))

new_cfg, diff, warnings = apply_patch(new_cfg, {"remove_extract_columns": ["开源代码"]})
check("删列生效", "开源代码" not in new_cfg.extract_columns)

full = EngineConfig(extract_columns=[f"列{i}" for i in range(15)])
new_cfg, diff, warnings = apply_patch(full, {"add_extract_columns": ["额外"]})
check("列数上限提示", any("最多 15 个" in w for w in warnings), str(warnings))

new_cfg2, diff2, warnings2 = apply_patch(EngineConfig(extract_columns=["A"]), {"remove_extract_columns": ["A"]})
check("删到 0 列被拒绝", new_cfg2.extract_columns == ["A"] and any("至少要保留" in w for w in warnings2), str(warnings2))

patch_obj = ConfigPatch(top_n=30)
new_cfg, diff, warnings = apply_patch(base, patch_obj)
check("ConfigPatch 只改显式字段", new_cfg.top_n == 30 and new_cfg.target_per_section == base.target_per_section)
check("ConfigPatch 未设置字段不进 diff", [d["field"] for d in diff] == ["top_n"], str(diff))


# --------------------------------------------------------------------------- #
# C. ConfigManager
# --------------------------------------------------------------------------- #
print("\n[C] ConfigManager 撤销栈与落盘")

mgr = ConfigManager(persist_path=None)
check("初始无撤销", mgr.can_undo() is False and mgr.undo_depth() == 0)
cfg1, d1, _ = mgr.apply_patch({"top_n": 20})
check("apply 后深度 1", mgr.undo_depth() == 1 and mgr.config.top_n == 20)
cfg2, d2, _ = mgr.apply_patch({"enable_s2": False})
check("apply 后深度 2", mgr.undo_depth() == 2 and mgr.config.enable_s2 is False)
cfg3, d3, w3 = mgr.undo()
check("undo 回退一步（S2 恢复）", cfg3.enable_s2 is True and cfg3.top_n == 20, format_diff(d3))
check("undo 后深度 1", mgr.undo_depth() == 1)
cfg4, d4, _ = mgr.undo()
check("undo 回退到默认 top_n", cfg4.top_n == 10, format_diff(d4))
cfg5, d5, w5 = mgr.undo()
check("空栈 undo 有提示不崩", d5 == [] and any("没有可撤销" in w for w in w5), str(w5))

mgr2 = ConfigManager(persist_path=None)
mgr2.apply_patch({})
check("空补丁不入撤销栈", mgr2.undo_depth() == 0 and mgr2.can_undo() is False)

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "engine_config.json"
    m_write = ConfigManager(persist_path=path)
    m_write.apply_patch({"top_n": 33, "year_min": 2019})
    check("配置已落盘", path.exists())
    m_read = ConfigManager(persist_path=path)
    check("落盘后可重载", m_read.config.top_n == 33 and m_read.config.year_min == 2019,
          str((m_read.config.top_n, m_read.config.year_min)))
    path.write_text("{ 坏 JSON", encoding="utf-8")
    m_bad = ConfigManager(persist_path=path)
    check("坏文件回落默认不崩溃", m_bad.config.top_n == 10)

m_seed = ConfigManager(persist_path=None)
m_seed.seed({"enable_pubmed": False, "top_n": 40})
check("seed 生效", m_seed.config.enable_pubmed is False and m_seed.config.top_n == 40)
check("seed 不进撤销栈", m_seed.undo_depth() == 0)


# --------------------------------------------------------------------------- #
# D. 自然语言 -> 补丁
# --------------------------------------------------------------------------- #
print("\n[D] nl_to_config_patch 离线兜底与 LLM 增量")

_ec0 = EngineConfig()


def parse(text: str):
    patch, notes = regex_config_patch(text, _ec0)
    return patch.model_dump(exclude_unset=True), notes


p, notes = parse("精排上限改20，关掉S2，加一列开源代码")
check("离线：top_n 20", p.get("top_n") == 20, str(p))
check("离线：关 S2", p.get("enable_s2") is False)
check("离线：加列", p.get("add_extract_columns") == ["开源代码"], str(p.get("add_extract_columns")))

p, notes = parse("每节3篇，2020年以后，只要英文")
check("离线：每节 3 篇", p.get("target_per_section") == 3)
check("离线：年份下限 2020", p.get("year_min") == 2020)
check("离线：语言 en", p.get("language") == "en")

p, notes = parse("删掉 样本量 列，打开PubMed")
check("离线：删列", p.get("remove_extract_columns") == ["样本量"], str(p.get("remove_extract_columns")))
check("离线：开 PubMed", p.get("enable_pubmed") is True)

p, notes = parse("2015-2023 年的文献，每页 50 条")
check("离线：年份区间", (p.get("year_min"), p.get("year_max")) == (2015, 2023), str(p.get("year_min")))
check("离线：每页 50", p.get("openalex_per_page") == 50)

p, notes = parse("摘要可以为空")
check("离线：允许无摘要", p.get("require_abstract") is False)

p, notes = parse("把界面改成赛博朋克风格")
check("离线：无法解析时给示例", p == {} and any("示例" in n for n in notes), str(notes))

patch, notes, source = asyncio.run(nl_to_config_patch("精排上限改20", _ec0))
check("async 离线 source=offline", source == "offline" and patch.top_n == 20, source)

cap = CaptureLLM()
patch, notes, source = asyncio.run(nl_to_config_patch("随便怎么说都走 LLM", _ec0, llm=cap))
check("LLM 模式 source=llm", source == "llm", source)
check("LLM 返回的增量补丁被采纳", patch.model_fields_set == {"top_n"} and patch.top_n == 25, str(patch.model_dump()))
check("LLM 调参载荷不含 URL", all(not URL_PATTERN.search(c["payload"]) for c in cap.calls))


class BrokenLLM:
    mode = "llm"

    async def _structured(self, system, payload, schema):
        raise RuntimeError("upstream 500")


patch, notes, source = asyncio.run(nl_to_config_patch("关掉S2", _ec0, llm=BrokenLLM()))
check("LLM 失败降级 llm_failed", source == "llm_failed" and patch.enable_s2 is False, source)
check("降级原因写进 notes", any("LLM 解析失败" in n for n in notes), str(notes))


# --------------------------------------------------------------------------- #
# E. FastAPI：鉴权与配置端点
# --------------------------------------------------------------------------- #
print("\n[E] FastAPI 鉴权与 /config")

api.manager = ConfigManager(persist_path=None)
client = TestClient(api.app)

r = client.get("/health")
check("/health 200", r.status_code == 200, str(r.status_code))
check("/health 报告本机模式", r.json().get("auth_mode") == "local-only", str(r.json()))
check("/health 带配置摘要", "TopN" in str(r.json().get("config_summary")))

r = client.get("/config")
body = r.json()
check("/config 200 且含不少于 12 个边界（v1.6.1 起含 embedding 字段）",
      r.status_code == 200 and len(body["bounds"]) >= 12, str(len(body.get("bounds", {}))))
check("/config 边界含 top_n 5~50",
      body["bounds"]["top_n"]["min"] == 5 and body["bounds"]["top_n"]["max"] == 50,
      str(body["bounds"].get("top_n")))
check("/config 不会泄露密钥", "api_key" not in json.dumps(body).lower())

TOKEN = "v13-test-token"
os.environ["LITFINDER_API_TOKEN"] = TOKEN
check("配置 token 后 auth_mode=token", client.get("/health").json()["auth_mode"] == "token")
r = client.get("/config")
check("无 Bearer → 401", r.status_code == 401, str(r.status_code))
r = client.get("/config", headers={"Authorization": "Bearer wrong"})
check("错 token → 401", r.status_code == 401, str(r.status_code))
r = client.get("/config", headers={"Authorization": f"Bearer {TOKEN}"})
check("正确 token → 200", r.status_code == 200, str(r.status_code))
r = client.post("/config/undo", headers={"Authorization": f"Bearer {TOKEN}"})
check("配置写入端点同样放行正确 token", r.status_code in (200, 400), str(r.status_code))
r = client.post("/config/undo")
check("写端点无 Bearer → 401", r.status_code == 401, str(r.status_code))
os.environ.pop("LITFINDER_API_TOKEN", None)

r = client.patch("/config", json={"patch": {"top_n": 999}})
j = r.json()
check("PATCH 精确模式钳位", r.status_code == 200 and j["config"]["top_n"] == 50, str(j.get("config", {}).get("top_n")))
check("PATCH 返回 diff 摘要", j["summary"] == "top_n: 10 → 50", str(j.get("summary")))
check("PATCH 返回 warnings", any("钳位" in w for w in j["warnings"]), str(j.get("warnings")))
check("PATCH 后 undo_depth=1", j["undo_depth"] == 1, str(j.get("undo_depth")))

r = client.patch("/config", json={"instruction": "关掉S2，每节3篇"})
j = r.json()
check("PATCH 自然语言模式", r.status_code == 200 and j["source"] == "offline", str(j.get("source")))
check("自然语言改动生效", j["config"]["enable_s2"] is False and j["config"]["target_per_section"] == 3,
      str((j["config"]["enable_s2"], j["config"]["target_per_section"])))

r = client.post("/config/undo")
j = r.json()
check("undo 生效", r.status_code == 200 and j["config"]["enable_s2"] is True, str(j.get("summary")))

r = client.patch("/config", json={})
check("空 body → 400", r.status_code == 400, str(r.status_code))
r = client.patch("/config", json={"patch": {"top_n": "乱写"}})
check("非法数值不 500（忽略并提示）", r.status_code == 200 and any("非数字" in w for w in r.json()["warnings"]),
      str(r.status_code))


# --------------------------------------------------------------------------- #
# F. /search/seed 离线链路
# --------------------------------------------------------------------------- #
print("\n[F] /search/seed 离线链路与 URL 隔离")

api.manager = ConfigManager(persist_path=None)
seen: Dict[str, Any] = {}


def fake_bundle(n: int = 8) -> Any:
    cands = [cand(f"id{i}", f"Nanodiamond thermometry paper {i}") for i in range(n)]
    return SimpleNamespace(
        candidates=cands,
        raw_counts={"OpenAlex 关键词": n, "PubMed": 2},
        dedup_stats={"merged": 0},
        seed=None,
        seed_openalex_id=None,
        abstract_samples=[],
        diagnostics=[
            {"路由": "openalex_keyword", "状态": "成功", "HTTP": 200, "返回": n, "耗时ms": 12}
        ],
        funnel=[],
        notes=["离线桩：跳过真实网络"],
    )


async def fake_retrieve_all(**kwargs):
    seen.update(kwargs)
    return fake_bundle(8)


_orig_retrieve = api.retrieve_all
api.retrieve_all = fake_retrieve_all  # type: ignore[assignment]

cap_seed = CaptureLLM()
_orig_make_llm = api.make_llm
api.make_llm = lambda cfg: cap_seed  # type: ignore[assignment]

r = client.post("/search/seed", json={
    "seed_doi": "10.1038/nature12373",
    "requirement": "活细胞内纳米金刚石温度测量",
    "top_n": 6,
})
j = r.json()
check("seed 200", r.status_code == 200, str(r.status_code))
check("seed 返回条数受 top_n 约束", j["returned"] == 6, str(j.get("returned")))
check("seed 回填真实 DOI 落地页", all(str(x["landing_url"]).startswith("https://doi.org/") for x in j["results"]),
      str(j["results"][0]["landing_url"]))
check("seed 回填 PDF 链接", all(x["oa_pdf_url"] for x in j["results"]))
check("seed 带诊断摘要", "候选池" in str(j["diagnostics"]["summary"]), str(j["diagnostics"].get("summary")))
check("seed 计数含各数据源", j["counts"].get("OpenAlex 关键词") == 8, str(j.get("counts")))
check("seed 结果不含内部密钥", "test-token" not in json.dumps(j))

check("按配置下发 single page 条数", seen.get("keyword_per_page") == 30, str(seen.get("keyword_per_page")))
check("按配置下发数据源开关", seen.get("enable_s2") is True and seen.get("enable_pubmed") is True)
check("按配置下发硬过滤", seen.get("filters", {}).get("require_abstract") is True, str(seen.get("filters")))
check("top_n 覆盖不污染全局配置", api.manager.config.top_n == 10, str(api.manager.config.top_n))

leaks = cap_seed.leaked()
check("LLM 载荷 URL/DOI 泄露 0", leaks == [], str(leaks[:1]))
check("精排确实调用了 LLM", any(c["schema"] == "evaluate" for c in cap_seed.calls), str(len(cap_seed.calls)))

r = client.post("/search/seed", json={"query": "", "keywords": []})
check("seed 无任何检索条件 → 400", r.status_code == 400, str(r.status_code))

r = client.post("/search/seed", json={"query": "q", "filters": {"year_min": 2020}})
check("额外 filters 透传", seen.get("filters", {}).get("year_min") == 2020, str(seen.get("filters")))

api.retrieve_all = _orig_retrieve  # type: ignore[assignment]
api.make_llm = _orig_make_llm  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# G. /search/outline 离线链路
# --------------------------------------------------------------------------- #
print("\n[G] /search/outline 离线链路与引文")

api.manager = ConfigManager(persist_path=None)
cap_out = CaptureLLM()
api.make_llm = lambda cfg: cap_out  # type: ignore[assignment]

outline_seen: Dict[str, Any] = {}


async def fake_retrieve_outline(plan, **kwargs):
    outline_seen.update(kwargs)
    outline_seen["plan"] = plan
    cands = [
        cand("o1", "Nanodiamond temperature sensing in living cells", "nanodiamond temperature living cell"),
        cand("o2", "Living cell measurement with quantum sensors", "living cell measurement sensor"),
        cand("o3", "Calibration challenges for nanodiamond thermometry", "calibration nanodiamond resolution"),
        cand("o4", "Single-cell thermometry review", "living cell measurement review temperature"),
    ]
    return SimpleNamespace(
        candidates=cands,
        raw_counts={"OpenAlex 分区 S1": 2, "OpenAlex 分区 S2": 2},
        dedup_stats={},
        seed=None,
        seed_openalex_id=None,
        abstract_samples=[],
        diagnostics=[],
        funnel=[],
        notes=["离线分区桩"],
    )


_orig_outline = api.retrieve_by_outline
api.retrieve_by_outline = fake_retrieve_outline  # type: ignore[assignment]

r = client.post("/search/outline", json={"topic": "纳米金刚石活细胞温度测量", "target_per_section": 2})
j = r.json()
check("outline 200", r.status_code == 200, str(r.status_code))
check("outline 生成 3 节", len(j["outline"]["sections"]) == 3, str(len(j.get("outline", {}).get("sections", []))))
check("outline 分区返回结构", len(j["sections"]) == 3 and j["sections"][0]["papers"] is not None,
      str(len(j.get("sections", []))))
check("outline 每节不超目标数", all(len(s["papers"]) <= 2 for s in j["sections"]),
      str([len(s["papers"]) for s in j["sections"]]))
check("outline 全局编号连续", [x["global_index"] for x in j["results"]] == list(range(1, len(j["results"]) + 1)),
      str([x["global_index"] for x in j["results"]]))
check("outline 跨节不重复", len({x["internal_id"] for x in j["results"]}) == len(j["results"]))
check("outline 引文含 GB/T 与 APA", set(j["references"].keys()) >= {"gbt7714", "apa"}, str(list(j["references"].keys())))
check("GB/T 引文以 [1] 开头", j["references"]["gbt7714"].strip().startswith("[1]"), j["references"]["gbt7714"][:20])
check("APA 引文形如 (2021).", "(2021)." in j["references"]["apa"], j["references"]["apa"][:60])
check("分区召回按配置下发 page 条数", outline_seen.get("per_section_page") == 30,
      str(outline_seen.get("per_section_page")))
check("分区召回按配置下发开关", outline_seen.get("enable_s2") is True)
check("分区精排 LLM 载荷 0 泄露", cap_out.leaked() == [], str(cap_out.leaked()[:1]))
check("outline 带诊断摘要", "候选池" in str(j["diagnostics"]["summary"]))

r = client.post("/search/outline", json={"topic": "", "sections": [
    {"section_id": "S1", "title": "自定义节", "keywords": ["nanodiamond"], "target_count": 1}
]})
check("outline 可接收自定义 sections", r.status_code == 200 and r.json()["outline"]["sections"][0]["title"] == "自定义节",
      str(r.status_code))

r = client.post("/search/outline", json={})
check("outline 无 topic 无 sections → 400", r.status_code == 400, str(r.status_code))

api.retrieve_by_outline = _orig_outline  # type: ignore[assignment]
api.make_llm = _orig_make_llm  # type: ignore[assignment]

# MCP 工具壳：v1.3 注册 4 个工具，M2 追加 snowball_citations（共 5 个）
import mcp_server as mcp_mod  # noqa: E402

tools = asyncio.run(mcp_mod.server.list_tools())
check("MCP 暴露 v1.3 的 4 个核心工具 + M2 滚雪球",
      {"get_config", "update_config", "search_by_seed", "search_by_outline"} <= {t.name for t in tools}
      and "snowball_citations" in {t.name for t in tools},
      str([t.name for t in tools]))


# --------------------------------------------------------------------------- #
# H. AppTest：侧边栏 AI 调参
# --------------------------------------------------------------------------- #
print("\n[H] AppTest 侧边栏 AI 调参联动")

CONFIG_FILE = Path("engine_config.json")
if CONFIG_FILE.exists():
    CONFIG_FILE.unlink()

at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
check("首屏无异常", not list(at.exception), str(at.exception))
check("侧边栏 top_n 初值 10", at.sidebar.slider(key="cfg_top_n").value == 10, str(at.sidebar.slider(key="cfg_top_n").value))
check("侧边栏单页条数初值 30", at.sidebar.number_input(key="cfg_per_page").value == 30)
check("AI 调参区块存在", any(b.key == "btn_ai_apply" for b in at.sidebar.button))
check("初次无可撤销（按钮禁用）", at.sidebar.button(key="btn_ai_undo").disabled is True)

at.sidebar.text_area(key="ai_instr").set_value("精排上限改20，关掉S2，加一列开源代码")
at.sidebar.button(key="btn_ai_apply").click().run()
check("应用后无异常", not list(at.exception), str(at.exception))
check("top_n 联动到 20", at.sidebar.slider(key="cfg_top_n").value == 20, str(at.sidebar.slider(key="cfg_top_n").value))
check("S2 开关联动到 False", at.sidebar.checkbox(key="cfg_s2").value is False)
check("抽取列追加开源代码", at.sidebar.text_area(key="cols_area").value.splitlines()[-1] == "开源代码",
      str(at.sidebar.text_area(key="cols_area").value.splitlines()[-1]))
check("展示变更摘要", any("top_n: 10 → 20" in str(s.value) for s in at.sidebar.success),
      str([s.value for s in at.sidebar.success]))
check("撤销按钮已可用", at.sidebar.button(key="btn_ai_undo").disabled is False)

at.sidebar.button(key="btn_ai_undo").click().run()
check("撤销后无异常", not list(at.exception), str(at.exception))
check("top_n 回到 10", at.sidebar.slider(key="cfg_top_n").value == 10, str(at.sidebar.slider(key="cfg_top_n").value))
check("S2 回到 True", at.sidebar.checkbox(key="cfg_s2").value is True)
check("抽取列移除开源代码", "开源代码" not in at.sidebar.text_area(key="cols_area").value.splitlines())
check("展示撤销摘要", any("已撤销" in str(i.value) for i in at.sidebar.info),
      str([i.value for i in at.sidebar.info][:1]))

at.sidebar.text_area(key="ai_instr").set_value("来点赛博朋克")
at.sidebar.button(key="btn_ai_apply").click().run()
check("无法解析时提示但不红屏", not list(at.exception) and any("没有产生变更" in str(i.value) for i in at.sidebar.info),
      str([i.value for i in at.sidebar.info][:2]))


# --------------------------------------------------------------------------- #
# I. 工程卫生
# --------------------------------------------------------------------------- #
print("\n[I] 版本戳与工程卫生")

src = Path("app.py").read_text(encoding="utf-8")
_version_match = re.search(r'APP_STATE_VERSION = "([^"]+)"', src)
_version = _version_match.group(1) if _version_match else "?"
check("APP_STATE_VERSION 已升级（≥ v1.3 的 2026-12-11.7）",
      _version.startswith("2026-12-11.") and int(_version.rsplit(".", 1)[-1]) >= 7, _version)
check("版本化键含 config_manager", '"config_manager"' in src)
Requirement = Path("requirements.txt").read_text(encoding="utf-8")
check("requirements 含 fastapi/uvicorn/mcp",
      all(pkg in Requirement for pkg in ("fastapi", "uvicorn", "mcp")))
env_sample = Path(".env.example").read_text(encoding="utf-8")
check(".env.example 含 LITFINDER_API_TOKEN", "LITFINDER_API_TOKEN" in env_sample)
gitignore = Path(".gitignore").read_text(encoding="utf-8")
check(".gitignore 排除 engine_config.json", "engine_config.json" in gitignore)
tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.splitlines()
check("engine_config.json 未被跟踪", "engine_config.json" not in tracked)
check("app.py 未被 .env 污染", not any(p == ".env" for p in tracked), str([p for p in tracked if p.startswith(".env")]))


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
if CONFIG_FILE.exists():
    # 测试期间写入的本地配置复位为默认，避免影响后续手工验收
    ConfigManager(persist_path=CONFIG_FILE).seed({})

shutil.rmtree(_DB_TMP, ignore_errors=True)  # 清掉本次测试的临时库目录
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
