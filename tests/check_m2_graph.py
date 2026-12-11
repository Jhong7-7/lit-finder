"""M2 验收：core/graph.py 零 LLM 引文滚雪球与共被引挖掘。

覆盖：
A. 共被引计数与排序：被 3 篇共引 > 被 2 篇共引 > 单篇引用，角色标注准确
B. 前向施引交集：引用 ≥2 篇种子 -> 前沿演进，单篇施引 -> 最新追踪
C. 去重与种子排除：种子本身绝不回流，DOI 与 OpenAlex ID 双重去重
D. 严格 0 LLM：LLM 入口被打补丁后直接抛错，整条链路仍跑通且 llm_calls=0
E. 图谱边缓存：连续两次跑同批种子，第 2 次请求数下降、命中 oa_graph_cache、挖出的文献可被 FTS 搜到
F. 异常降级：前向 503/超时后向仍完整；全链路失败不崩；无 DOI 种子安全跳过；12 篇种子截断为 10
G. 存储层 M2：schema_version=2、oa_graph_cache 结构、空值不覆盖、M1 五表与接口不退化
H. AppTest：点击滚雪球按钮 -> 双标签页 + 角色标签 + 国标/APA 引文渲染，0 异常
I. FastAPI：POST /graph/snowball 鉴权（401/200/400）与返回结构

测试全程使用临时目录 + 注入 Mock HTTP，绝不触网、绝不污染 data/litfinder.db。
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
os.environ["OPENALEX_EMAIL"] = "test@example.org"

TMP_DIR = Path(tempfile.mkdtemp(prefix="litfinder_m2_"))
DB_FILE = TMP_DIR / "m2.db"
os.environ["LITFINDER_DB_PATH"] = str(DB_FILE)

import httpx  # noqa: E402

from core import graph as cg  # noqa: E402
from core.storage import (  # noqa: E402
    LitStorage,
    get_storage,
    make_paper_key,
    reset_storage_singleton,
)
from core.schemas import ROLE_CO_CITED, ROLE_FOUNDATION, ROLE_FRONTIER, ROLE_TRACKING  # noqa: E402
from core.schemas import GraphPaper, SnowballResult  # noqa: E402

RESULTS: List[tuple] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


# --------------------------------------------------------------------------- #
# 造数：OpenAlex /works 的 JSON 片段
# --------------------------------------------------------------------------- #
def work(wid: str, doi: str = "", title: str = "", year: int = 2024, cited: int = 10,
         refs: Any = (), pdf: bool = False, with_refs: bool = True) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "id": f"https://openalex.org/{wid}",
        "doi": f"https://doi.org/{doi}" if doi else None,
        "title": title or f"Work {wid}",
        "publication_year": year,
        "cited_by_count": cited,
        "primary_location": {"source": {"display_name": "Journal of Tests"}},
        "authorships": [{"author": {"display_name": "San Zhang"}}, {"author": {"display_name": "Si Li"}}],
        "abstract_inverted_index": {"unit": [0], "test": [1]},
        "open_access": {"is_oa": pdf, "oa_url": "https://repo.example/x.pdf" if pdf else ""},
        "best_oa_location": {"pdf_url": "https://repo.example/x.pdf" if pdf else None},
    }
    if with_refs:
        item["referenced_works"] = [f"https://openalex.org/{r}" for r in refs]
    return item


SEEDS = {
    "10.1000/seed-a": work("W1", "10.1000/seed-a", "Seed Alpha", 2018, 120, ["W10", "W11", "W12", "W15"]),
    "10.1000/seed-b": work("W2", "10.1000/seed-b", "Seed Beta", 2019, 90, ["W10", "W11", "W13"]),
    "10.1000/seed-c": work("W3", "10.1000/seed-c", "Seed Gamma", 2020, 60, ["W10", "W12", "W14"]),
}
PAPERS = {
    "W10": work("W10", "10.2000/cw10", "Cowork Classic Ten", 2005, 500, [], pdf=True),
    "W11": work("W11", "10.2000/cw11", "Cowork Classic Eleven", 2008, 300),
    "W12": work("W12", "10.2000/cw12", "Cowork Classic Twelve", 2010, 200),
    "W13": work("W13", "10.2000/cw13", "Foundation Thirteen", 1999, 50),
    "W14": work("W14", "10.2000/cw14", "Foundation Fourteen", 1997, 40),
    "W15": work("W15", "10.1000/SEED-A", "Mirror of seed alpha", 2018, 10),  # 种子镜像（DOI 大小写不同）
}
FORWARD = [
    work("W30", "10.3000/fw30", "Frontier Thirty", 2025, 10, ["W1", "W2", "W3"]),  # 3 篇共引
    work("W31", "10.3000/fw31", "Frontier ThirtyOne", 2024, 50, ["W1", "W2"]),     # 2 篇
    work("W32", "10.3000/fw32", "Tracking ThirtyTwo", 2025, 5, ["W1"]),            # 1 篇
    work("W33", "10.3000/fw33", "Tracking ThirtyThree", 2025, 0, with_refs=False),  # 缺 references
    work("W1", "10.1000/seed-a", "Seed Alpha", 2018, 120, []),                      # 种子回流
    work("W99", "10.1000/SEED-B", "Seed Beta mirror", 2019, 90, ["W1"]),             # DOI 重复种子
    work("W31", "10.3000/fw31", "Frontier ThirtyOne", 2024, 50, ["W1"]),             # ID 重复
]


class FakeOA:
    """OpenAlex 替身：按 filter 前缀分派，支持故障注入（不触网）。"""

    def __init__(self, seeds=None, papers=None, forward=None, fail=()) -> None:
        self.seed_by_doi = dict(seeds or {})
        self.papers = dict(papers or {})
        self.forward = list(forward or [])
        self.fail = tuple(fail)
        self.requests: List[str] = []

    async def works(self, params: Dict[str, Any]) -> Dict[str, Any]:
        filt = str(params.get("filter") or "")
        self.requests.append(dict(params))
        for prefix in self.fail:
            if filt.startswith(prefix):
                raise httpx.ConnectError(f"simulated failure: {prefix}")
        if filt.startswith("doi:"):
            found = [self.seed_by_doi[d.lower()] for d in filt[4:].split("|")
                     if d.lower() in self.seed_by_doi]
            return {"results": found}
        if filt.startswith("openalex:"):
            return {"results": [self.papers[i] for i in filt.split(":", 1)[1].split("|")
                                if i in self.papers]}
        if filt.startswith("cites:"):
            return {"results": list(self.forward)}
        return {"results": []}

    async def aclose(self) -> None:  # 与真实客户端同签名
        return None


def standard_oa(**kwargs) -> FakeOA:
    return FakeOA(seeds=SEEDS, papers=PAPERS, forward=FORWARD, **kwargs)


def run(seeds, oa, store=None, **kwargs) -> SnowballResult:
    return asyncio.run(cg.run_citation_snowball(seeds, storage=store, oa=oa, **kwargs))


SEED_DOIS = ["10.1000/seed-a", "10.1000/seed-b", "10.1000/seed-c"]
store = LitStorage(str(DB_FILE))

# --------------------------------------------------------------------------- #
# A. 共被引计数与排序
# --------------------------------------------------------------------------- #
print("\n[A] 后向共被引计数与排序")
oa = standard_oa()
res = run(SEED_DOIS, oa, store)
back_ids = [p.oa_id for p in res.backward_papers]
check("3 篇种子全部解析", res.resolved_seeds_count == 3, str(res.resolved_seeds_count))
check("后向返回条数与去重后候选一致", len(back_ids) == 5, str(back_ids))
check("被 3 篇共引排在最前", back_ids[:1] == ["W10"], str(back_ids))
check("排序满足 (共引数降序, 被引降序)",
      back_ids == ["W10", "W11", "W12", "W13", "W14"], str(back_ids))
roles = {p.oa_id: p.graph_role for p in res.backward_papers}
check("共引 ≥2 标为共被引经典", roles.get("W10") == ROLE_CO_CITED and roles.get("W11") == ROLE_CO_CITED
      and roles.get("W12") == ROLE_CO_CITED, str(roles))
check("单篇引用标为高频奠基", roles.get("W13") == ROLE_FOUNDATION and roles.get("W14") == ROLE_FOUNDATION,
      str(roles))
overlaps = {p.oa_id: p.overlap_count for p in res.backward_papers}
check("overlap_count 等于共引篇数", overlaps == {"W10": 3, "W11": 2, "W12": 2, "W13": 1, "W14": 1},
      str(overlaps))
check("seed_total 记录有效种子数", all(p.seed_total == 3 for p in res.backward_papers), "")
w10 = res.backward_papers[0]
check("connected_seeds 给出关联来源（≤3）",
      0 < len(w10.connected_seeds) <= 3 and "Seed Alpha" in w10.connected_seeds,
      str(w10.connected_seeds))
check("direction 标注为 backward", all(p.direction == "backward" for p in res.backward_papers))
check("URL 来自真实元数据（DOI 落地页 + OA PDF）",
      w10.landing_url == "https://doi.org/10.2000/cw10"
      and w10.oa_pdf_url == "https://repo.example/x.pdf",
      f"{w10.landing_url} | {w10.oa_pdf_url}")
check("无 OA 的文献不臆造 PDF 地址",
      all(p.oa_pdf_url in (None, "") for p in res.backward_papers if p.oa_id != "W10"),
      str([(p.oa_id, p.oa_pdf_url) for p in res.backward_papers]))
check("元数据字段完整（作者/刊名/摘要/被引）",
      w10.authors == ["San Zhang", "Si Li"] and w10.journal == "Journal of Tests"
      and w10.abstract == "unit test" and w10.cited_by_count == 500,
      f"{w10.authors} {w10.journal} {w10.abstract}")

# --------------------------------------------------------------------------- #
# B. 前向施引交集
# --------------------------------------------------------------------------- #
print("\n[B] 前向施引交集与角色")
fwd = res.forward_papers
fwd_ids = [p.oa_id for p in fwd]
check("前向排序满足 (共引降序, 年份降序, 被引降序)", fwd_ids == ["W30", "W31", "W32", "W33"],
      str(fwd_ids))
check("引用 ≥2 篇种子标为前沿演进",
      {p.oa_id: p.graph_role for p in fwd}.get("W30") == ROLE_FRONTIER
      and {p.oa_id: p.graph_role for p in fwd}.get("W31") == ROLE_FRONTIER,
      str({p.oa_id: p.graph_role for p in fwd}))
check("单篇施引标为最新追踪",
      {p.oa_id: p.graph_role for p in fwd}.get("W32") == ROLE_TRACKING
      and {p.oa_id: p.graph_role for p in fwd}.get("W33") == ROLE_TRACKING)
check("前向 overlap 与实际交集一致",
      {p.oa_id: p.overlap_count for p in fwd} == {"W30": 3, "W31": 2, "W32": 1, "W33": 1},
      str({p.oa_id: p.overlap_count for p in fwd}))
check("缺 referenced_works 的施引文献按 1 计",
      {p.oa_id: p.overlap_count for p in fwd}.get("W33") == 1)
check("前向 direction 标注 forward", all(p.direction == "forward" for p in fwd))
forward_params = next((q for q in oa.requests
                       if str(q.get("filter") or "").startswith("cites:")), {})
forward_filter = str(forward_params.get("filter") or "")
check("前向请求带批量 cites 与近 N 年时间窗",
      "cites:W1|W2|W3" in forward_filter and "from_publication_date:" in forward_filter,
      forward_filter)
check("前向请求按被引降序取 50 条",
      forward_params.get("sort") == "cited_by_count:desc" and forward_params.get("per-page") == 50,
      str({k: forward_params.get(k) for k in ("sort", "per-page")}))

# --------------------------------------------------------------------------- #
# C. 去重与种子排除
# --------------------------------------------------------------------------- #
print("\n[C] 去重与种子排除")
all_ids = set(back_ids) | set(fwd_ids)
check("输入种子本身绝不出现在后向", not {"W1", "W2", "W3"} & set(back_ids), str(back_ids))
check("输入种子本身绝不出现在前向", not {"W1", "W2", "W3"} & set(fwd_ids), str(fwd_ids))
check("DOI 与种子相同的镜像文献被排除", "W15" not in all_ids and "W99" not in all_ids, str(sorted(all_ids)))
check("OpenAlex ID 去重（重复返回同一篇只留一条）", fwd_ids.count("W31") == 1, str(fwd_ids))
keys = [p.paper_key for p in list(res.backward_papers) + list(fwd)]
check("paper_key 全域唯一", len(keys) == len(set(keys)), str(len(keys)))
check("后向/前向交叉去重计数记入诊断", "deduped" in res.diagnostics, str(res.diagnostics.get("deduped")))

# --------------------------------------------------------------------------- #
# D. 严格 0 LLM
# --------------------------------------------------------------------------- #
print("\n[D] 严格 0 次 LLM 调用")
from core import ranker as rk  # noqa: E402

_hits: List[str] = []


def _boom(*args, **kwargs):
    _hits.append("llm")
    raise AssertionError("M2 链路绝不允许调用大模型")


_saved = (rk.LLMClient.evaluate, rk.LLMClient._structured, rk.LLMClient.generate_plan,
          rk.MockLLMClient.evaluate)
rk.LLMClient.evaluate = rk.LLMClient._structured = rk.LLMClient.generate_plan = _boom
rk.MockLLMClient.evaluate = _boom
try:
    res_llm = run(SEED_DOIS, standard_oa(), store)
finally:
    (rk.LLMClient.evaluate, rk.LLMClient._structured, rk.LLMClient.generate_plan,
     rk.MockLLMClient.evaluate) = _saved
check("LLM 入口打桩后链路仍跑通", len(res_llm.backward_papers) == 5 and len(res_llm.forward_papers) == 4,
      f"{len(res_llm.backward_papers)}/{len(res_llm.forward_papers)}")
check("整链路 LLM 调用 = 0（打桩未被触发）", not _hits, str(_hits))
check("诊断显式声明 llm_calls=0", res_llm.diagnostics.get("llm_calls") == 0
      and res_llm.diagnostics.get("mode") == "zero-llm", str(res_llm.diagnostics.get("mode")))
graph_src = Path("core/graph.py").read_text(encoding="utf-8")
graph_imports = [line for line in graph_src.splitlines() if line.startswith(("import ", "from "))]
check("graph.py 不导入 ranker / 模型客户端",
      not [line for line in graph_imports
           if any(token in line for token in ("ranker", "openai", "anthropic", "deepseek"))],
      str(graph_imports[-3:]))
check("graph.py 不引入图数据库 / networkx",
      not [line for line in graph_imports
           if any(token in line for token in ("networkx", "neo4j", "igraph", "graph_tool"))],
      "")

# --------------------------------------------------------------------------- #
# E. 图谱边缓存复用
# --------------------------------------------------------------------------- #
print("\n[E] 图谱边缓存复用与本地沉淀")
cache_store = LitStorage(str(TMP_DIR / "cache.db"))  # 独立库：确保「第 1 次」无历史边
first_oa = standard_oa()
first = run(SEED_DOIS, first_oa, cache_store)
second_oa = standard_oa()
second = run(SEED_DOIS, second_oa, cache_store)
check("第 1 次请求数 = 种子解析 1 + 后向 1 + 前向 1",
      first.diagnostics["openalex_requests"] == 3 and len(first_oa.requests) == 3,
      str(first.diagnostics["openalex_requests"]))
check("第 1 次无缓存命中", first.diagnostics["cache_hits"] == 0, str(first.diagnostics["cache_hits"]))
check("第 1 次把 3 条引文边写入 oa_graph_cache",
      first.diagnostics["cache_writes"] == 3
      and cache_store.get_stats()["oa_graph_count"] >= 3, str(first.diagnostics["cache_writes"]))
check("第 2 次种子解析不再发请求（请求数下降）",
      second.diagnostics["openalex_requests"] < first.diagnostics["openalex_requests"]
      and second.diagnostics["openalex_requests"] == 2,
      f"{first.diagnostics['openalex_requests']} -> {second.diagnostics['openalex_requests']}")
check("第 2 次命中 oa_graph_cache 3 条", second.diagnostics["cache_hits"] == 3,
      str(second.diagnostics["cache_hits"]))
check("缓存复用后结果一致",
      [p.oa_id for p in second.backward_papers] == [p.oa_id for p in first.backward_papers]
      and [p.oa_id for p in second.forward_papers] == [p.oa_id for p in first.forward_papers])
check("第 2 次不再重复写边", second.diagnostics["cache_writes"] == 0,
      str(second.diagnostics["cache_writes"]))
hits = cache_store.search_local_fts("Cowork")
check("挖出的后向文献已落盘并可被 FTS 搜到", len(hits) >= 3, f"hits={len(hits)}")
check("落盘文献带真实链接", any(r.get("landing_url") for r in hits), "")
hit_frontier = cache_store.search_local_fts("Frontier")
check("挖出的前向文献也可被本地检索", len(hit_frontier) >= 2, f"hits={len(hit_frontier)}")

# --------------------------------------------------------------------------- #
# F. 异常降级
# --------------------------------------------------------------------------- #
print("\n[F] 异常降级与边界")
deg = run(SEED_DOIS, standard_oa(fail=("cites:",)), store)
check("前向 5xx/超时后后向仍完整", len(deg.backward_papers) == 5, str(len(deg.backward_papers)))
check("前向降级写进诊断", deg.diagnostics.get("forward_degraded") == 1
      and any("前向施引追踪降级" in w for w in deg.diagnostics["warnings"]),
      str(deg.diagnostics["warnings"]))
check("降级后前向为空但不抛错", deg.forward_papers == [])


class Status503(FakeOA):
    async def works(self, params):
        if str(params.get("filter") or "").startswith("cites:"):
            self.requests.append(dict(params))
            raise httpx.HTTPStatusError("503", request=httpx.Request("GET", "https://x"),
                                        response=httpx.Response(503))
        return await super().works(params)


deg503 = run(SEED_DOIS, Status503(seeds=SEEDS, papers=PAPERS, forward=FORWARD), store)
check("HTTP 503 也只降级不崩", len(deg503.backward_papers) == 5
      and deg503.diagnostics.get("forward_degraded") == 1, str(len(deg503.backward_papers)))

dead_store = LitStorage(str(TMP_DIR / "dead.db"))
dead = run(SEED_DOIS, standard_oa(fail=("doi:", "openalex:", "cites:")), dead_store)
check("种子解析失败时整链不崩、返回空结果", dead.backward_papers == [] and dead.forward_papers == [])
check("失败原因逐条写进 warnings", len(dead.diagnostics["warnings"]) >= 2, str(dead.diagnostics["warnings"]))
check("未解析到种子时 resolved=0", dead.resolved_seeds_count == 0)

mixed = run(["10.1000/seed-a", "A Title That Does Not Exist At All"], standard_oa(), store)
check("无 DOI/无命中标题的种子安全跳过", mixed.resolved_seeds_count == 1,
      str(mixed.resolved_seeds_count))
check("跳过原因写入诊断", any("未能" in w for w in mixed.diagnostics["warnings"]),
      str(mixed.diagnostics["warnings"]))

many = run([f"10.1000/seed-{i}" for i in range(12)], standard_oa(), store)
check("12 篇种子自动截断为 10", many.diagnostics["seeds_requested"] == 10,
      str(many.diagnostics["seeds_requested"]))

relax = run(SEED_DOIS, FakeOA(seeds=SEEDS, papers=PAPERS, forward=FORWARD[:2]), store)
check("近 N 年施引不足 5 篇时放宽时间窗补 1 次",
      relax.diagnostics.get("forward_relaxed") == 1
      and any("放宽时间窗" in w for w in relax.diagnostics["warnings"]),
      str(relax.diagnostics["warnings"]))

nofwd = run(SEED_DOIS, standard_oa(fail=("cites:", "title.search:")), store)
check("前向缺口时后向仍返回", len(nofwd.backward_papers) == 5)

reset_storage_singleton()
no_store = run(SEED_DOIS, standard_oa(), None)
check("不传 storage 时只读单例、不建库也能跑", len(no_store.backward_papers) == 5)
default_store = LitStorage()
check("默认库路径被 LITFINDER_DB_PATH 指向临时目录（不写真实库）",
      default_store.db_path == str(DB_FILE) and str(DB_FILE).startswith(str(TMP_DIR)),
      default_store.db_path)
default_store.close()

# --------------------------------------------------------------------------- #
# G. 存储层 M2 增量
# --------------------------------------------------------------------------- #
print("\n[G] 存储层 schema 升级与 M1 接口不退化")
stats = store.get_stats()
check("schema_version 已升到 ≥2", int(stats["schema_version"]) >= 2, str(stats["schema_version"]))
check("stats 新增 oa_graph_count", "oa_graph_count" in stats, str(list(stats)))
reset_storage_singleton()
fresh = LitStorage(str(TMP_DIR / "schema.db"))
tables = {row[0] for row in fresh._conn.execute(
    "SELECT name FROM sqlite_master WHERE type IN ('table','view')").fetchall()}
check("M1 五表仍在",
      {"papers", "papers_fts", "llm_cache", "user_feedback", "meta"} <= tables, str(sorted(tables)))
check("M2 oa_graph_cache 已建", "oa_graph_cache" in tables)
cols = [row[1] for row in fresh._conn.execute("PRAGMA table_info(oa_graph_cache)").fetchall()]
check("oa_graph_cache 字段齐备", cols == ["oa_id", "doi", "refs_json", "updated_at"], str(cols))
fresh.set_oa_refs_batch([{"oa_id": "W900", "doi": "10.9/x", "refs": ["W1", "W2"]}])
check("按 oa_id 取边", fresh.get_oa_refs_batch(["W900"]) == {"W900": ["W1", "W2"]})
check("按 DOI 也能取到同一条边",
      fresh.get_oa_refs_batch(["https://doi.org/10.9/X"]) == {"https://doi.org/10.9/X": ["W1", "W2"]},
      str(fresh.get_oa_refs_batch(["10.9/x"])))
fresh.set_oa_refs_batch([{"oa_id": "W900", "doi": "", "refs": []}])
check("空引用列表不覆盖已有边", fresh.get_oa_refs_batch(["W900"]) == {"W900": ["W1", "W2"]})
check("未知键返回空 map", fresh.get_oa_refs_batch(["W404"]) == {})
check("重复写入幂等（行数不变）",
      fresh.set_oa_refs_batch([{"oa_id": "W900", "doi": "10.9/x", "refs": ["W1"]}]) == 1
      and fresh.get_stats()["oa_graph_count"] == 1)
fresh.upsert_papers([{"doi": "10.9/m1check", "title": "M1 interface still works", "year": 2024,
                      "abstract": "regression"}])
check("M1 upsert/FTS 接口未退化",
      fresh.upsert_papers([{"doi": "10.9/m1check", "title": "M1 interface still works"}]) == 1
      and any("interface" in r["title"] for r in fresh.search_local_fts("interface")))
fresh.set_feedback("doi:10.9/m1check", 1)
check("M1 反馈接口未退化", fresh.get_all_feedback() == {"doi:10.9/m1check": 1})
fresh.close()

# --------------------------------------------------------------------------- #
# H. AppTest：按钮 -> 双标签页 + 引文
# --------------------------------------------------------------------------- #
print("\n[H] AppTest 滚雪球 UI")
from streamlit.testing.v1 import AppTest  # noqa: E402

from core.schemas import OutlineSection, SectionPaperRow, TopicOutlinePlan  # noqa: E402

APP_SRC_FOR_VER = Path("app.py").read_text(encoding="utf-8")
APP_VERSION = re.search(r'APP_STATE_VERSION = "([^"]+)"', APP_SRC_FOR_VER).group(1)
app_src = Path("app.py").read_text(encoding="utf-8")
check("APP_STATE_VERSION 已升级（不低于 M2 的 .9）",
      APP_VERSION.startswith("2026-12-11.") and int(APP_VERSION.rsplit(".", 1)[-1]) >= 9, APP_VERSION)


def sample_result() -> SnowballResult:
    return SnowballResult(
        resolved_seeds_count=5,
        backward_papers=[GraphPaper(
            paper_key="doi:10.2000/cw10", oa_id="W10", doi="10.2000/cw10",
            title="Cowork Classic Ten", year=2005, journal="Nature", authors=["San Zhang"],
            cited_by_count=500, landing_url="https://doi.org/10.2000/cw10",
            oa_pdf_url="https://repo.example/cw10.pdf", direction="backward",
            graph_role=ROLE_CO_CITED, overlap_count=3, seed_total=5,
            connected_seeds=["Seed Alpha", "Seed Beta"])],
        forward_papers=[GraphPaper(
            paper_key="doi:10.3000/fw30", oa_id="W30", doi="10.3000/fw30",
            title="Frontier Thirty", year=2025, journal="Nature", authors=["Yan Li"],
            cited_by_count=10, landing_url="https://doi.org/10.3000/fw30", direction="forward",
            graph_role=ROLE_FRONTIER, overlap_count=2, seed_total=5,
            connected_seeds=["Seed Alpha"])],
        diagnostics={"mode": "zero-llm", "llm_calls": 0, "openalex_requests": 3,
                     "cache_hits": 2, "elapsed_ms": 12, "warnings": ["演示用降级提示"]})


_snow_calls: List[Dict[str, Any]] = []


async def fake_snowball(seeds, **kwargs):
    _snow_calls.append({"seeds": list(seeds), **kwargs})
    return sample_result()


cg.run_citation_snowball = fake_snowball
plan = TopicOutlinePlan(topic="测试主题", split_by_outline=True, sections=[
    OutlineSection(section_id="S1", title="第一节", target_count=2)])
rows = [SectionPaperRow(internal_id="p1", title="Seed Alpha", year=2018, doi="10.1000/seed-a",
                        landing_url="https://doi.org/10.1000/seed-a", global_index=1,
                        section_id="S1", cited_by_count=120),
        SectionPaperRow(internal_id="p2", title="Seed Beta", year=2019, doi="10.1000/seed-b",
                        landing_url="https://doi.org/10.1000/seed-b", global_index=2,
                        section_id="S1", cited_by_count=90)]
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
check("滚雪球按钮已渲染（主题模式）", any(b.key == "btn_snowball_outline" for b in at.button),
      str([b.key for b in at.button]))
at.button(key="btn_snowball_outline").click().run()
check("点击滚雪球后 0 异常", not at.exception, str(at.exception))
check("滚雪球实际收到自动挑选的 Top 5 种子", len(_snow_calls) == 1
      and len(_snow_calls[0]["seeds"]) == 2
      and _snow_calls[0]["seeds"][0]["doi"] == "10.1000/seed-a", str(_snow_calls[:1]))
check("种子以 dict（doi+title）传入而非裸 DOI",
      set(_snow_calls[0]["seeds"][0]) == {"doi", "title"}, str(_snow_calls[0]["seeds"][0]))
check("结果持久化到 session_state", at.session_state["snowball_result"] is not None)
check("自动挑种子的提示已显示",
      any("自动取当前结果 Top" in c.value for c in at.caption), str([c.value[:22] for c in at.caption]))
tab_labels = [t.label for t in getattr(at, "tabs", [])]
check("双标签页渲染（后向 / 前向）",
      any("共被引经典" in label for label in tab_labels)
      and any("最新前沿" in label for label in tab_labels), str(tab_labels))
markdown_text = "\n".join(m.value for m in at.markdown)
check("后向文献与角色标签渲染", "Cowork Classic Ten" in markdown_text
      and ROLE_CO_CITED in markdown_text, "")
check("前向文献与角色标签渲染", "Frontier Thirty" in markdown_text
      and ROLE_FRONTIER in markdown_text, "")
check("关联强度显示为「被 3/5 篇种子共引」", "被 3/5 篇种子共引" in markdown_text, "")
check("前向强度显示为「引用 2/5 篇种子」", "引用 2/5 篇种子" in markdown_text, "")
check("真实链接渲染（DOI + OA PDF）",
      "https://doi.org/10.2000/cw10" in markdown_text
      and "https://repo.example/cw10.pdf" in markdown_text, "")
check("诊断摘要含 0 次 LLM 与缓存命中",
      any("LLM 调用 0 次" in c.value and "缓存命中 2" in c.value for c in at.caption),
      str([c.value[:40] for c in at.caption][-3:]))
check("降级提示以 warning 展示", any("演示用降级提示" in w.value for w in at.warning))
code_text = "\n".join(c.value for c in at.code)
check("GB/T 7714 引文可直接复制", "[1] San Zhang." in code_text and "Cowork Classic Ten" in code_text,
      code_text[:80])
check("引文样式可切换", any(r.key == "cite_style_snow_outline" for r in at.radio),
      str([r.key for r in at.radio]))
at.radio(key="cite_style_snow_outline").set_value("apa").run()
check("切到 APA 后 0 异常", not at.exception, str(at.exception))
snow_code_element = next((c.value for c in at.code if "Cowork Classic Ten" in c.value), "")
snow_blocks = [v for v in (c.value for c in at.code) if "Cowork Classic Ten" in v]
check("APA 引文重建（作者/年份/DOI）",
      bool(snow_blocks) and all(
          "Zhang, S." in v and "(2005)" in v and "https://doi.org/10.2000/cw10" in v
          for v in snow_blocks), str(snow_blocks)[:120])

seed_at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
seed_at.session_state["state_ver"] = APP_VERSION
seed_at.run()
check("种子模式首屏 0 异常（无结果时不崩溃）", not seed_at.exception, str(seed_at.exception))

# --------------------------------------------------------------------------- #
# I. FastAPI /graph/snowball
# --------------------------------------------------------------------------- #
print("\n[I] POST /graph/snowball")
from fastapi.testclient import TestClient  # noqa: E402

import api_server as api  # noqa: E402

api.citation_graph.run_citation_snowball = fake_snowball
client = TestClient(api.app)
r = client.post("/graph/snowball", json={"dois": ["10.1000/seed-a"], "max_forward": 5})
check("本机免密 200", r.status_code == 200, str(r.status_code))
body = r.json()
check("返回结构含三段核心字段",
      body.get("ok") is True and body.get("resolved_seeds_count") == 5
      and len(body.get("backward_papers") or []) == 1
      and len(body.get("forward_papers") or []) == 1, str(list(body)))
check("返回真实链接（DOI + OA PDF）",
      body["backward_papers"][0]["landing_url"] == "https://doi.org/10.2000/cw10"
      and body["backward_papers"][0]["oa_pdf_url"] == "https://repo.example/cw10.pdf")
check("返回诊断摘要", "诊断摘要" not in body and "summary" in body
      and "LLM 调用 0 次" in body["summary"], str(body.get("summary"))[:60])
check("max_forward 透传到引擎", _snow_calls[-1].get("max_forward") == 5, str(_snow_calls[-1]))
check("seeds 形态入参也接受",
      client.post("/graph/snowball", json={"seeds": [{"doi": "10.1/x"}]}).status_code == 200)
empty = client.post("/graph/snowball", json={})
check("空种子 400", empty.status_code == 400, str(empty.status_code))
os.environ["LITFINDER_API_TOKEN"] = "m2-token"
r401 = client.post("/graph/snowball", json={"dois": ["10.1000/seed-a"]})
r200 = client.post("/graph/snowball", json={"dois": ["10.1000/seed-a"]},
                   headers={"Authorization": "Bearer m2-token"})
check("配置 token 后无凭据 401", r401.status_code == 401, str(r401.status_code))
check("配置 token 后带凭据 200", r200.status_code == 200, str(r200.status_code))
os.environ.pop("LITFINDER_API_TOKEN", None)
check("OpenAPI 已收录新端点", "/graph/snowball" in client.get("/openapi.json").json()["paths"])
check("API 版本已升级（≥1.4）",
      tuple(int(x) for x in api.API_VERSION.split(".")) >= (1, 4), api.API_VERSION)

# --------------------------------------------------------------------------- #
# J. 工程卫生与安全
# --------------------------------------------------------------------------- #
print("\n[J] 分层、行数与泄露扫描")
check("graph.py 行数 ≤ 350", len(graph_src.splitlines()) <= 350, str(len(graph_src.splitlines())))
check("app.py 不含任何 SQL", not any(kw in app_src.upper() for kw in
                                 ("SELECT ", "INSERT INTO", "CREATE TABLE", "PRAGMA ")))
check("app.py 不含图谱计算逻辑",
      "Counter(" not in app_src and "overlap_count =" not in app_src
      and "referenced_works" not in app_src, "")
check("api_server.py 不含 SQL", not any(kw in Path("scripts/api_server.py").read_text(encoding="utf-8").upper()
                                         for kw in ("SELECT ", "INSERT INTO", "CREATE TABLE")))
check("MCP 已暴露 snowball_citations",
      "snowball_citations" in Path("scripts/mcp_server.py").read_text(encoding="utf-8"), "")
check("README 已补 M2 说明",
      "M2" in Path("README.md").read_text(encoding="utf-8")
      and "/graph/snowball" in Path("README.md").read_text(encoding="utf-8"), "")
tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.splitlines()
check("无 .db 进入版本库", not [p for p in tracked if p.endswith((".db", ".db-wal", ".db-shm"))],
      str([p for p in tracked if p.endswith(".db")]))
check("data/ 未进入版本库", not [p for p in tracked if p.startswith("data/")])
check("暂存区无 .env / 密钥文件",
      not [p for p in subprocess.run(["git", "diff", "--cached", "--name-only"],
                                     capture_output=True, text=True).stdout.splitlines()
           if p.endswith((".env", ".db"))], "")

# --------------------------------------------------------------------------- #
# 汇总 + 清理
# --------------------------------------------------------------------------- #
reset_storage_singleton()
for extra in (store, cache_store, dead_store):
    extra.close()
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
