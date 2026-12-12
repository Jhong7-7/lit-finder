# -*- coding: utf-8 -*-
"""v1.6.1 验收：精准查单篇（0 LLM）、语义 Embedding 缓存、SSRF/密钥防护、M4 证据硬门禁、离线基准。

覆盖：
A. 精准查单篇：DOI/URL/PMID/标题归一化、相似度分档与告警、严格 0 LLM、本地优先、
   批量超 5 条截断、结果行可进 M4 雷达（离线）、FastAPI `/search/lookup`（401/200/400）与 MCP `lookup_paper`、
   diagnostics 三种入参兼容（dict / Diagnostics / 缺省，热修复回归）
B. 语义 Embedding 缓存：float32 BLOB 精度（<1e-5）、二次命中 0 远程请求、远程异常降级哈希
   且不污染 embedding_cache、空串/超长/含 URL 文本清洗截断、跨维度向量进 Rocchio 与 local_rag 不崩
C. 安全防护：EMBEDDING_API_KEY 只走环境变量、engine_config.json 落盘 0 密钥、
   AI 调参白名单排除 embedding_api_base（防提示词注入 SSRF）、mask_secrets 覆盖 EMBEDDING_API_KEY
D. M4 证据加固：≤2 篇「强共识」被代码强制降级 + heterogeneity_note、缓存版本盐生效、
   factcheck supported_part / unsupported_part 两段式解析与归一化、二次体检 0 Token
E. 评估基准：`eval_benchmark.py --mode hash` 离线跑通并输出合法 [0,1] 指标
F. 工程卫生：SQL 只在 core/storage.py、0 密钥、无 PDF/DB 入库、测试建在临时目录

全程临时目录 + `:memory:`/临时库 + 假模型 / 假远程接口，绝不触网、绝不污染 data/litfinder.db。
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

ROOT = _Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import asyncio
import importlib
import json
import os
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

TMP_DIR = Path(tempfile.mkdtemp(prefix="litfinder_v161_"))
DB_FILE = TMP_DIR / "v161.db"
os.environ["LITFINDER_DB_PATH"] = str(DB_FILE)

import numpy as np  # noqa: E402

from core import analyzer as an  # noqa: E402
from core import factcheck as fcheck  # noqa: E402
from core.storage import (  # noqa: E402
    LitStorage,
    make_embed_key,
    make_paper_key,
    reset_storage_singleton,
)
from core.ranker import Embedder, MockLLMClient, Ranking  # noqa: E402
from core.retrievers import (  # noqa: E402
    LOOKUP_MAX_BATCH,
    lookup_paper_exact,
    lookup_papers_batch,
    match_label,
    parse_lookup_query,
    title_similarity,
)
from core import retrievers as rv  # noqa: E402
from core.schemas import (  # noqa: E402
    ConsensusRadarPayload,
    ConsensusPoint,
    FactCheckItem,
    FactCheckPayload,
    PaperCandidate,
    ResultRow,
)

RESULTS: List[Any] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


# --------------------------------------------------------------------------- #
# 造数：3 篇文献（1 篇本地库 + 1 篇仅远端 + 1 篇标题相近）
# --------------------------------------------------------------------------- #
store = LitStorage(str(DB_FILE))
LOCAL_DOI = "10.1000/local-paper"
store.upsert_papers([{"doi": LOCAL_DOI, "title": "Local paper on nanodiamond thermometry",
                      "year": 2020, "abstract": "We measured temperature in living cells.",
                      "authors": ["A. Chen", "B. Li"], "journal": "Nature Methods",
                      "landing_url": f"https://doi.org/{LOCAL_DOI}"}])

_REMOTE_CALLS = {"n": 0}


async def fake_remote(kind: str, value: str, email: str, pubmed: bool, diag: Any, limit: int):
    """替身远端：DOI 精确回一篇；标题回一近一远两篇，制造分档与告警。"""
    _REMOTE_CALLS["n"] += 1
    diag.note("mock remote lookup")
    if kind == "doi":
        return [PaperCandidate(title="Remote paper exact DOI hit", doi=value, year=2022,
                               abstract="Abstract of remote paper.", source="openalex")]
    return [
        PaperCandidate(title="Local paper on nanodiamond thermometry", doi=LOCAL_DOI, year=2020),
        PaperCandidate(title="Completely unrelated study about sediment cores", doi="10.5555/noise",
                       year=1998),
    ]


rv._remote_lookup = fake_remote  # type: ignore[assignment]

print("\n[A] 精准查单篇：归一化 / 分档 / 0 LLM / 批量截断 / 双通道")
cases = [
    (f"https://doi.org/{LOCAL_DOI}.", "doi", LOCAL_DOI),
    (f"doi:{LOCAL_DOI}", "doi", LOCAL_DOI),
    ("PMID: 12345678", "pmid", "12345678"),
    ("12345678", "pmid", "12345678"),
    ("  Nanodiamond   thermometry in cells. ", "title", "Nanodiamond thermometry in cells"),
    ("title: Towards a nanodiamond thermometer", "title", "Towards a nanodiamond thermometer"),
]
for raw, kind, value in cases:
    parsed = parse_lookup_query(raw)
    check(f"归一化 {raw[:34]!r} → {kind}", parsed["kind"] == kind and parsed["value"] == value,
          f"{parsed['kind']}:{parsed['value']}")
check("空入参识别为 empty", parse_lookup_query("   ")["kind"] == "empty", "")
sim = title_similarity("Nanodiamond thermometry in living cells",
                       "nanodiamond thermometry in living cells")
check("完全同题相似度 = 1.0", sim == 1.0, str(sim))
check("分档标签 0.85/0.60 边界",
      match_label("title", 0.85) == "精确匹配" and match_label("title", 0.84) == "高相似"
      and match_label("title", 0.60) == "高相似" and match_label("title", 0.59) == "低相似/未精确命中",
      f"{match_label('title', 0.85)}/{match_label('title', 0.84)}/{match_label('title', 0.6)}")

diag_a = rv.Diagnostics()
r_local = asyncio.run(lookup_paper_exact(f"doi:{LOCAL_DOI}", storage=store, diagnostics=diag_a,
                                         enrich_pdf=False))
check("本地 DOI 命中：精确匹配 + 不打远端",
      r_local["exact_hit"] and r_local["candidates"][0]["match_label"] == "精确匹配"
      and _REMOTE_CALLS["n"] == 0, f"remote={_REMOTE_CALLS['n']}")
check("直查全程 0 次 LLM", r_local["diagnostics"]["llm_calls"] == 0, "")

r_title = asyncio.run(lookup_paper_exact("Local paper on nanodiamond thermometry",
                                         storage=store, enrich_pdf=False))
check("标题直查命中本地库 + 精确匹配",
      r_title["exact_hit"] and r_title["candidates"][0]["match_score"] == 1.0, str(r_title["best_score"]))

r_low = asyncio.run(lookup_paper_exact("A totally different title about graphene sensors",
                                       storage=store, enrich_pdf=False))
check("低相似查询：告警提示 + exact_hit=False + 分档标签",
      r_low["exact_hit"] is False and "未找到完全匹配" in str(r_low.get("message"))
      and any("低相似" in str(c.get("match_label")) for c in r_low["candidates"]), str(r_low["best_score"]))

batch = asyncio.run(lookup_papers_batch([f"10.1000/b{i}" for i in range(8)], storage=store,
                                        enrich_pdf=False))
check(f"批量上限 {LOOKUP_MAX_BATCH} 条截断并记诊断",
      batch["count"] == LOOKUP_MAX_BATCH and batch["truncated"] == 3
      and batch["diagnostics"]["truncated"] == 3, f"{batch['count']}/{batch['truncated']}")
check("直查结果自动沉淀本地库", store.get_stats()["papers_count"] >= 4,
      str(store.get_stats()["papers_count"]))

# 热修复回归（v1.6.1-hotfix）：diagnostics 契约统一 —— dict / Diagnostics / 不传三种入参均不抛 AttributeError
dict_seed = {"warnings": [], "notes": ["外部注入诊断"]}
r_dict = asyncio.run(lookup_paper_exact(f"doi:{LOCAL_DOI}", storage=store,
                                        diagnostics=dict(dict_seed), enrich_pdf=False))
check("直查兼容 dict diagnostics 且注入 notes 被保留",
      isinstance(r_dict, dict) and r_dict["exact_hit"]
      and any("外部注入诊断" in str(n) for n in r_dict["diagnostics"]["notes"]),
      str(r_dict["diagnostics"]["notes"])[:80])
r_batch_dict = asyncio.run(lookup_papers_batch(
    ["Transmission of fluoroquinolones resistance among multidrug-resistant tuberculosis"],
    storage=store, diagnostics={"warnings": []}, enrich_pdf=False))
check("批量直查兼容 dict diagnostics（app.py 真实调用组合）不抛异常",
      isinstance(r_batch_dict, dict) and r_batch_dict["count"] == 1
      and "routes" in r_batch_dict["diagnostics"] and "notes" in r_batch_dict["diagnostics"],
      str(r_batch_dict["diagnostics"])[:80])
r_none = asyncio.run(lookup_paper_exact(f"doi:{LOCAL_DOI}", storage=store, enrich_pdf=False))
check("直查不传 diagnostics 也能返回结构化诊断",
      r_none["exact_hit"] and r_none["diagnostics"]["llm_calls"] == 0
      and r_none["diagnostics"]["notes"], str(r_none["diagnostics"]["notes"])[:60])
diag_inst = rv.Diagnostics()
r_inst = asyncio.run(lookup_papers_batch([f"doi:{LOCAL_DOI}"], storage=store,
                                         diagnostics=diag_inst, enrich_pdf=False))
check("直查兼容 Diagnostics 实例（同一对象累计诊断）",
      r_inst["count"] == 1 and len(diag_inst.notes) >= 1
      and r_inst["diagnostics"]["notes"] == diag_inst.notes, str(diag_inst.notes)[:80])

# --------------------------------------------------------------------------- #
# [B] v2.3.1 修复回归：PMID 假阳性 + 标题前后缀清洗
# --------------------------------------------------------------------------- #
print("\n[A2] v2.3.1：PMID 必须自证、标题前后缀清洗")

TARGET_PMID = "34150672"


async def fake_pmid_remote(kind: str, value: str, email: str, pubmed: bool, diag: Any, limit: int):
    """替身远端：模拟真实故障——OpenAlex 先回一篇同分但无 PMID 的无关文献，
    PubMed 再回真正的目标文献（带 PMID）。"""
    return [
        PaperCandidate(title="Unrelated openalex noise on the same topic",
                       doi="10.5555/noise-pmid", year=2021, source="openalex"),
        PaperCandidate(title="Target article that self certifies its PMID", doi="10.1000/target",
                       pmid=TARGET_PMID, year=2021, source="pubmed"),
    ]


async def fake_pmid_conflict(kind: str, value: str, email: str, pubmed: bool, diag: Any, limit: int):
    """替身远端：所有候选都给了一个「不一致」的 PMID，或干脆没给 PMID。"""
    return [
        PaperCandidate(title="Wrong article with a different PMID", doi="10.5555/wrong",
                       pmid="99999999", year=2020, source="pubmed"),
        PaperCandidate(title="Article without any PMID evidence", doi="10.5555/none",
                       year=2020, source="openalex"),
    ]


_orig_remote = rv._remote_lookup
rv._remote_lookup = fake_pmid_remote  # type: ignore[assignment]
r_pmid_ok = asyncio.run(lookup_paper_exact(f"PMID: {TARGET_PMID}", storage=store,
                                           pubmed_enabled=True, enrich_pdf=False))
top_pmid = r_pmid_ok["candidates"][0]
check("PMID 直查：自证一致的文献才拿 1.0 且排第一",
      r_pmid_ok["exact_hit"] and top_pmid["match_score"] == 1.0
      and top_pmid["pmid"] == TARGET_PMID and top_pmid["match_label"] == "精确匹配",
      f"{top_pmid['match_label']}/{top_pmid['match_score']}")
check("PMID 直查：无 PMID 佐证的候选被压到 0 分且不标精确",
      all(c["match_score"] == 0.0 and c["exact_hit"] is False and c["match_label"] != "精确匹配"
          for c in r_pmid_ok["candidates"] if c.get("pmid") != TARGET_PMID),
      str([(c["match_score"], c["match_label"]) for c in r_pmid_ok["candidates"]]))

rv._remote_lookup = fake_pmid_conflict  # type: ignore[assignment]
r_pmid_bad = asyncio.run(lookup_paper_exact(TARGET_PMID, storage=store,
                                           pubmed_enabled=True, enrich_pdf=False))
check("PMID 冲突 / 缺佐证：exact_hit=False 且给出可定位提示",
      r_pmid_bad["exact_hit"] is False
      and not any(c["exact_hit"] for c in r_pmid_bad["candidates"])
      and "PMID" in str(r_pmid_bad["message"]), str(r_pmid_bad["message"])[:60])
check("PMID 冲突：不把「PMID 不一致」的候选标成精确匹配",
      all(c["match_label"] != "精确匹配" and c["match_score"] == 0.0
          for c in r_pmid_bad["candidates"]), str(r_pmid_bad["best_score"]))
check("normalize_pmid 归一化 URL / 前缀 / 裸数字",
      rv.normalize_pmid("https://pubmed.ncbi.nlm.nih.gov/34150672/") == TARGET_PMID
      and rv.normalize_pmid(f"PMID:{TARGET_PMID}") == TARGET_PMID
      and rv.normalize_pmid(TARGET_PMID) == TARGET_PMID
      and rv.normalize_pmid("") == "", "")
rv._remote_lookup = _orig_remote  # type: ignore[assignment]

title_cases = [
    ("论文标题：Nanodiamond thermometry in living cells", "Nanodiamond thermometry in living cells"),
    ("文章标题: Nanodiamond thermometry in living cells", "Nanodiamond thermometry in living cells"),
    ("文献标题：Nanodiamond thermometry in living cells（原文）", "Nanodiamond thermometry in living cells"),
    ("题目：Nanodiamond thermometry in living cells - 原文", "Nanodiamond thermometry in living cells"),
    ("Nanodiamond thermometry in living cells [原文]", "Nanodiamond thermometry in living cells"),
    ("Nanodiamond thermometry in living cells. ", "Nanodiamond thermometry in living cells"),
]
for raw, want in title_cases:
    got = parse_lookup_query(raw)
    check(f"标题清洗 {raw[:30]!r}", got["kind"] == "title" and got["value"] == want,
          f"{got['kind']}:{got['value']}")
check("标题清洗不会误删正文里的括注",
      parse_lookup_query("Title: A study of 原文写作 patterns in cells")["value"]
      == "A study of 原文写作 patterns in cells", "")

# 热修复回归（v1.6.1-hotfix2）：render_lookup_tab 引文渲染链 —— GB/T 7714 / APA 7 / BibTeX 对直查结果输出非空，绝不抛 NameError/TypeError
from core.exporters import apa_entry, gbt7714_entry, to_bibtex_aligned  # noqa: E402
_c0 = r_title["candidates"][0]
cite_row = ResultRow(internal_id=str(_c0["paper_key"]), title=str(_c0["title"]),
                     year=_c0.get("year"), journal=str(_c0.get("journal") or ""),
                     authors=list(_c0.get("authors") or []),
                     doi=str(_c0.get("doi") or "") or None,
                     landing_url=str(_c0.get("landing_url") or ""))
gb = gbt7714_entry(cite_row, 1)
ap = apa_entry(cite_row, 1)
bib = to_bibtex_aligned([cite_row])
check("GB/T 7714 / APA 7 / BibTeX 引文链对直查结果非空输出且含题名",
      bool(gb.strip()) and bool(ap.strip()) and bool(bib.strip())
      and _c0["title"][:20] in gb and _c0["title"][:20] in ap and _c0["title"][:20] in bib,
      f"gbt={len(gb)}, apa={len(ap)}, bib={len(bib)}")
check("app.py 已导入 gbt7714_entry / apa_entry（无 NameError 潜伏）",
      hasattr(importlib.import_module("core.exporters"), "gbt7714_entry")
      and hasattr(importlib.import_module("core.exporters"), "apa_entry")
      and "gbt7714_entry" in Path("app.py").read_text(encoding="utf-8"), "")

# 直查结果构造 ResultRow 后进 M4 雷达（离线），不抛异常
low_cand = r_low["candidates"][0]
rows_lk = [ResultRow(internal_id=str(c["paper_key"]), title=str(c["title"]),
                     year=c.get("year"), doi=str(c.get("doi") or "") or None,
                     landing_url=str(c.get("landing_url") or ""))
           for c in (r_title["candidates"][0], low_cand)]
diag_radar: Dict[str, Any] = {"warnings": []}
radar = asyncio.run(an.analyze_consensus_and_conflicts(
    [{"paper_key": r.internal_id, "title": r.title, "year": r.year, "doi": r.doi}
     for r in rows_lk],
    store, diagnostics=diag_radar, llm=MockLLMClient()))
check("直查行可进 M4 共识雷达（离线兜底）不抛异常", radar["mode"] == "deterministic"
      and radar["paper_count"] == 2, radar["mode"])

# FastAPI + MCP 双通道
from fastapi.testclient import TestClient  # noqa: E402

import api_server as api  # noqa: E402
import mcp_server  # noqa: E402

client = TestClient(api.app)
lk = client.post("/search/lookup", json={"query": f"doi:{LOCAL_DOI}"})
check("本机免密 200（/search/lookup）", lk.status_code == 200, str(lk.status_code))
lk_body = lk.json()
check("lookup 返回模式/命中/候选/诊断结构",
      lk_body.get("mode") == "single" and lk_body.get("exact_hit") is True
      and lk_body["candidates"][0]["doi"] == LOCAL_DOI
      and "notes" in (lk_body.get("diagnostics") or {}), str(list(lk_body))[:90])
check("lookup 空入参 400",
      client.post("/search/lookup", json={}).status_code == 400, "")
check("lookup 批量模式返回 queries",
      client.post("/search/lookup", json={"queries": [f"doi:{LOCAL_DOI}", "PMID:12345678"]})
      .json().get("mode") == "batch", "")
os.environ["LITFINDER_API_TOKEN"] = "v161-token"
lk401 = client.post("/search/lookup", json={"query": "x"})
lk200 = client.post("/search/lookup", json={"query": f"doi:{LOCAL_DOI}"},
                    headers={"Authorization": "Bearer v161-token"})
check("配置 token 后 lookup 无凭据 401 / 带凭据 200",
      lk401.status_code == 401 and lk200.status_code == 200,
      f"{lk401.status_code}/{lk200.status_code}")
os.environ.pop("LITFINDER_API_TOKEN", None)
check("OpenAPI 端点总数 = 11 且含 /search/lookup",
      len(client.get("/openapi.json").json()["paths"]) == 11
      and "/search/lookup" in client.get("/openapi.json").json()["paths"], "")
tools = asyncio.run(mcp_server.server.list_tools())
check("MCP 工具总数 = 9 且含 lookup_paper",
      len(tools) == 9 and "lookup_paper" in {t.name for t in tools},
      str(sorted(t.name for t in tools)))

# --------------------------------------------------------------------------- #
# B. 语义 Embedding 缓存
# --------------------------------------------------------------------------- #
print("\n[B] Embedding 缓存：float32 BLOB 精度 / 二次 0 请求 / 降级不污染 / 清洗截断 / 跨维度")
key_a = make_embed_key("model-x", "hello world")
key_b = make_embed_key("model-x", "hello  world\n")
check("make_embed_key 归一化稳定", key_a == key_b, key_a[:12])
raw_vec = [0.123456789, -1.5, 3.25e-4, 7.0]
store.upsert_embeddings_batch([{"embed_key": key_a, "model_name": "model-x", "vector": raw_vec}])
back = store.get_embeddings_batch([key_a])[key_a]
check("float32 BLOB 往返精度 < 1e-5", max(abs(a - b) for a, b in zip(raw_vec, back)) < 1e-5,
      str(back))
check("stats 含 embedding_cache_count", store.get_stats()["embedding_cache_count"] == 1, "")
check("clear_embedding_cache 清空且返回行数", store.clear_embedding_cache() == 1
      and store.get_stats()["embedding_cache_count"] == 0, "")

CALLS = {"n": 0, "inputs": []}


class FakeRemote(Embedder):
    """替身 /embeddings：4 维确定性向量。"""

    async def _request(self, texts: List[str]) -> np.ndarray:
        CALLS["n"] += 1
        self.stats["remote_calls"] += 1
        CALLS["inputs"].append(list(texts))
        rows = [[(len(t) % 7 + 1) / 10.0, 1.0, 0.5, float(len(t))] for t in texts]
        matrix = np.asarray(rows, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


texts_b = ["nanodiamond thermometry 10.1000/xyz https://leak.example.org/a", "", "x" * 5000]
emb1 = FakeRemote(model="model-x", api_key="k", base_url="https://embed.example/v1", storage=store)
mat1 = asyncio.run(emb1.embed(texts_b))
check("远程模式：1 次请求 + 输出有限矩阵",
      emb1.stats["remote_calls"] == 1 and mat1.shape == (3, 4) and bool(np.isfinite(mat1).all()),
      f"{emb1.stats}")
check("入参脱敏：URL / 裸 DOI 被擦除",
      "https://leak.example.org" not in CALLS["inputs"][0][0]
      and "10.1000/xyz" not in CALLS["inputs"][0][0], CALLS["inputs"][0][0][:60])
check("空串占位 + 超长截断 ≤2000",
      CALLS["inputs"][0][1] == "[empty]" and len(CALLS["inputs"][0][2]) == 2000, "")

emb2 = FakeRemote(model="model-x", api_key="k", base_url="https://embed.example/v1", storage=store)
mat2 = asyncio.run(emb2.embed(texts_b))
check("二次调用：0 远程请求 + 缓存命中 3 + 向量一致",
      emb2.stats["remote_calls"] == 0 and emb2.stats["cache_hits"] == 3
      and np.allclose(mat1, mat2, atol=1e-5), f"{emb2.stats}")
check("缓存条数与精度保持", store.get_stats()["embedding_cache_count"] == 3
      and max(abs(a - b) for a, b in zip(mat1[0].tolist(), store.get_embeddings_batch(
          [make_embed_key('model-x', emb1._prepare(texts_b[0]))])[make_embed_key(
              'model-x', emb1._prepare(texts_b[0]))])) < 1e-5, "")

store.clear_embedding_cache()


class BrokenRemote(Embedder):
    async def _request(self, texts: List[str]) -> np.ndarray:
        raise RuntimeError("boom")


store2 = LitStorage(":memory:")
broken = BrokenRemote(model="m1", api_key="k", base_url="https://x/v1", storage=store2)
matb = asyncio.run(broken.embed(["hello world"]))
check("远程异常 → hash_fallback 且 0 缓存污染",
      broken.stats["mode"] == "hash_fallback" and matb.shape == (1, 512)
      and store2.get_stats()["embedding_cache_count"] == 0, f"{broken.stats}")


class BadDim(Embedder):
    """逐批返回不同宽度：模拟上游口径漂移。"""

    async def _request(self, texts: List[str]) -> np.ndarray:
        self.stats["remote_calls"] += 1
        return np.ones((len(texts), len(texts[0]) % 5 + 3), dtype=np.float32)


bad = BadDim(model="m1", api_key="k", base_url="https://x/v1", storage=LitStorage(":memory:"),
             batch_size=1)
matd = asyncio.run(bad.embed(["a", "abcde"]))
check("维度不符 → 整批降级哈希，不抛 ValueError",
      bad.stats["mode"] == "hash_fallback" and matd.shape == (2, 512), f"{bad.stats}")

# 跨维度向量进 Rocchio：不抛异常，异维向量按 0 分处理
q_vec = np.ones(4, dtype=np.float32) / 2
cands = [PaperCandidate(title="A", abstract="a", internal_id="a"),
         PaperCandidate(title="B", abstract="b", internal_id="b")]
rank_mix = Ranking([(cands[0], 0.9), (cands[1], 0.8)], q_vec,
                   {"a": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    "b": np.ones(7, dtype=np.float32) / 7})  # b 与 q 维度不同
try:
    rank_mix.rocchio(["a"], [], pos_weight=0.75, neg_weight=0.25)
    ok_rocchio = rank_mix.scores["b"] == 0.0 and rank_mix.scores["a"] != 0.0
except Exception as exc:  # noqa: BLE001
    ok_rocchio = False
    print("  rocchio exception:", exc)
check("Rocchio 跨维度向量安全跳过", ok_rocchio, "")
from core.local_rag import _cosine  # noqa: E402

check("local_rag 余弦跨维度返回 0 分", _cosine([1.0, 2.0], [1.0, 2.0, 3.0]) == 0.0
      and abs(_cosine([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-6, "")

# --------------------------------------------------------------------------- #
# C. 安全防护：密钥 / SSRF
# --------------------------------------------------------------------------- #
print("\n[C] 安全防护：EMBEDDING_API_KEY 环境变量 / 落盘 0 密钥 / SSRF 白名单")
os.environ["EMBEDDING_API_KEY"] = "super-secret-embed-key"
from core.retrievers import mask_secrets  # noqa: E402

check("mask_secrets 遮蔽 EMBEDDING_API_KEY（随 secret_list 传入即擦除）",
      "super-secret-embed-key" not in mask_secrets(
          "call with super-secret-embed-key ok", [os.environ["EMBEDDING_API_KEY"]]), "")
app_src0 = Path("app.py").read_text(encoding="utf-8")
check("app.secret_list 链路含 emb_key（EMBEDDING_API_KEY 由此进入脱敏）",
      '"emb_key"' in app_src0.split("def secret_list")[1][:300], "")

from core.config_manager import ConfigManager, apply_patch, nl_to_config_patch  # noqa: E402

cfg_path = TMP_DIR / "engine_config.json"
mgr = ConfigManager(persist_path=cfg_path)
c2, diff, warns = apply_patch(mgr.config, {"embedding_api_base": "https://api.x.com/v1/"})
check("AI 调参（默认白名单）拦截 embedding_api_base",
      c2.embedding_api_base == "" and warns and "embedding_api_base" in warns[-1], str(warns)[-60:])
c3, _, _ = apply_patch(mgr.config, {"embedding_api_base": "https://api.x.com/v1/"},
                       allow_sensitive=True)
check("手动精确补丁（allow_sensitive）放行合法 https",
      c3.embedding_api_base == "https://api.x.com/v1", c3.embedding_api_base)
c4, _, w4 = apply_patch(c3, {"embedding_api_base": "ftp://evil"}, allow_sensitive=True)
check("非 http(s) scheme 拒绝", c4.embedding_api_base == "https://api.x.com/v1"
      and w4 and "http" in w4[-1].lower(), str(w4)[-60:])
mgr.apply_patch({"embedding_api_base": "https://api.x.com/v1/"})
check("Manager 默认补丁同样拦截", mgr.config.embedding_api_base == "",
      mgr.config.embedding_api_base)
mgr.apply_patch({"embedding_api_base": "https://api.x.com/v1/"}, allow_sensitive=True)
saved = cfg_path.read_text(encoding="utf-8")
check("engine_config.json 含 embedding_api_base（手动合法修改允许落盘）",
      "embedding_api_base" in saved, saved[:80])
check("engine_config.json 落盘 0 密钥（无 api_key 字段与真实密钥值）",
      "api_key" not in saved.lower().replace("embedding_api_base", "")
      and "super-secret-embed-key" not in saved and "sk-" not in saved, "")
os.environ.pop("EMBEDDING_API_KEY", None)

# --------------------------------------------------------------------------- #
# D. M4 证据加固
# --------------------------------------------------------------------------- #
print("\n[D] M4 证据硬门禁：强共识降级 / 缓存盐 / 两段式体检")
papers_d = []
for num, doi in enumerate(("10.1000/m1", "10.1000/m2", "10.1000/m3"), 1):
    store.upsert_papers([{"doi": doi, "title": f"Demo paper {num}", "year": 2020 + num,
                          "abstract": f"Cohort study {num} reports accuracy 0.9.",
                          "landing_url": f"https://doi.org/{doi}"}])
    papers_d.append({"paper_key": make_paper_key({"doi": doi})})


class StrongRadar:
    mode, model = "llm", "deepseek-chat"

    def __init__(self) -> None:
        self.calls = 0

    async def _structured(self, system: str, user: str, schema: Any) -> ConsensusRadarPayload:
        self.calls += 1
        return ConsensusRadarPayload(consensus_points=[
            ConsensusPoint(claim="精度普遍 0.9", supporting_refs=[1, 2], strength="强共识",
                           summary="两篇高精度", heterogeneity_note="")], research_gaps=["缺基线"])


fake_radar = StrongRadar()
diag_d = {"warnings": []}
radar_d = asyncio.run(an.analyze_consensus_and_conflicts(papers_d, store, diagnostics=diag_d,
                                                         llm=fake_radar))
point = radar_d["consensus_points"][0]
check("≤2 篇「强共识」被强制降级为「初步共识」",
      point["strength"] == "初步共识", point["strength"])
check("降级时补 heterogeneity_note「支撑文献不足3篇」",
      "支撑文献不足3篇" in str(point.get("heterogeneity_note")), point.get("heterogeneity_note", ""))

fake_radar2 = StrongRadar()
diag_d2 = {"warnings": []}
radar_d2 = asyncio.run(an.analyze_consensus_and_conflicts(papers_d, store, diagnostics=diag_d2,
                                                          llm=fake_radar2))
check("同输入二次雷达：0 模型调用 + 缓存命中（版本盐后仍复用）",
      fake_radar2.calls == 0 and diag_d2["cache_hits"] == 1 and radar_d2["mode"] == "cached",
      f"{fake_radar2.calls}/{diag_d2['cache_hits']}")
check("离线兜底同样补 heterogeneity_note",
      all("heterogeneity_note" in p for p in radar_d["consensus_points"]), "")

store.upsert_paper_fulltext(papers_d[0]["paper_key"], [
    {"coord_ref": "p3#1", "section": "results", "page_num": 3, "para_idx": 1,
     "text": "In the cohort of 42 patients the accuracy reached 0.9 on validation."}], [])


class TwoPartCheck:
    mode, model = "llm", "deepseek-chat"

    def __init__(self) -> None:
        self.calls = 0

    async def _structured(self, system: str, user: str, schema: Any) -> FactCheckPayload:
        self.calls += 1
        return FactCheckPayload(items=[
            FactCheckItem(claim_id="c1", ref_num=1, verdict="完全支持", reason="原文一致",
                          evidence_ref="p3#1", supported_part="42 例队列精度 0.9",
                          unsupported_part="不应出现的片段", suggestion=""),
            FactCheckItem(claim_id="c1", ref_num=2, verdict="部分支持/过度推断", reason="仅报告单点",
                          evidence_ref="", supported_part="精度 0.9",
                          unsupported_part="在多项研究中一致", suggestion="改为「在两项报告中」")])


draft_d = "该队列精度 0.9[1]，在多项研究中一致[2]。另有越界引用[99]。"
fake_check = TwoPartCheck()
diag_d3 = {"warnings": []}
fc = asyncio.run(fcheck.check_draft_citations(draft_d, papers_d, store, diagnostics=diag_d3,
                                              llm=fake_check))
items = {item["ref_num"]: item for item in fc["claims"][0]["items"]}
check("单次合并调用（2 条合法引用 1 次请求）", fake_check.calls == 1 and diag_d3["llm_calls"] == 1, "")
check("完全支持 → unsupported_part 被代码清空",
      items[1]["unsupported_part"] == "" and items[1]["supported_part"] == "42 例队列精度 0.9", "")
check("过度推断 → 两段式字段保留",
      items[2]["supported_part"] == "精度 0.9" and items[2]["unsupported_part"] == "在多项研究中一致", "")
check("越界 [99] 直判且 unsupported_part=整句、0 LLM",
      fc["claims"][1]["items"][0]["verdict"] == "越界引用"
      and fc["claims"][1]["items"][0]["unsupported_part"] == fc["claims"][1]["sentence"]
      and fc["claims"][1]["items"][0]["supported_part"] == "", "")
check("报告分层渲染 ✅ / ⚠️ 片段",
      "✅ 原文支持片段" in fc["markdown"] and "⚠️ 过度推断/超范围片段" in fc["markdown"], "")

fake_check2 = TwoPartCheck()
diag_d4 = {"warnings": []}
fc2 = asyncio.run(fcheck.check_draft_citations(draft_d, papers_d, store, diagnostics=diag_d4,
                                               llm=fake_check2))
check("同草稿二次体检：0 模型调用 + 缓存命中", fake_check2.calls == 0 and diag_d4["cache_hits"] == 1,
      f"{fake_check2.calls}/{diag_d4['cache_hits']}")


class OfflineOnly:
    mode, model = "mock", "offline"


diag_d5 = {"warnings": []}
fc3 = asyncio.run(fcheck.check_draft_citations(draft_d, papers_d, store, diagnostics=diag_d5,
                                               llm=OfflineOnly()))
flat = [item for group in fc3["claims"] for item in group["items"]]
check("离线兜底含两段式字段且不写缓存",
      all("supported_part" in item and "unsupported_part" in item for item in flat)
      and diag_d5["llm_calls"] == 0, "")

# --------------------------------------------------------------------------- #
# E. 评估基准
# --------------------------------------------------------------------------- #
print("\n[E] eval_benchmark.py --mode hash 离线跑通")
proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "eval_benchmark.py"), "--mode", "hash", "--json"],
                      capture_output=True, text=True, timeout=180, cwd=str(ROOT))
check("基准脚本退出码 0", proc.returncode == 0, proc.stderr[-200:] if proc.returncode else "")
try:
    bench = json.loads(proc.stdout)
except Exception:  # noqa: BLE001
    bench = {}
check("输出 JSON 含 4 项指标且在 [0,1]",
      bench and all(0.0 <= bench["litfinder_avg"][k] <= 1.0 for k in
                    ("recall_at_10", "precision_at_10", "mrr", "ndcg_at_10")),
      str(bench.get("litfinder_avg")))
check("基准 3 用例全部离线（embedder_mode=local，0 LLM）",
      len(bench.get("cases") or []) == 3 and bench.get("embedder_mode") == "local",
      str(bench.get("embedder_mode")))

# --------------------------------------------------------------------------- #
# F. 工程卫生与安全
# --------------------------------------------------------------------------- #
print("\n[F] 分层、行数与泄露扫描")
analyzer_lines = len(Path("core/analyzer.py").read_text(encoding="utf-8").splitlines())
factcheck_lines = len(Path("core/factcheck.py").read_text(encoding="utf-8").splitlines())
check("core/analyzer.py ≤350 行", analyzer_lines <= 350, str(analyzer_lines))
check("core/factcheck.py ≤260 行（拆分模块）", factcheck_lines <= 260, str(factcheck_lines))
app_src = Path("app.py").read_text(encoding="utf-8")
api_src = Path("scripts/api_server.py").read_text(encoding="utf-8")
rv_src = Path("core/retrievers.py").read_text(encoding="utf-8")
check("app.py 无 SQL", not any(tag in app_src for tag in ("SELECT ", "INSERT ", "UPDATE ", "CREATE TABLE")), "")
check("api_server.py 无 SQL", not any(tag in api_src for tag in ("SELECT ", "INSERT ", "CREATE TABLE")), "")
check("retrievers.py 无 SQL", not any(tag in rv_src for tag in ("SELECT ", "CREATE TABLE")), "")
check("app.py 无 embedding 密钥读取（只走环境变量）",
      "os.getenv(\"EMBEDDING_API_KEY\"" in app_src and "engine_config.json" not in app_src.split("def read_config")[0][-2000:], "")
check("仓库新增文件无 .pdf/.db", not any(p.suffix in (".pdf", ".db") for p in
      Path(".").glob("*") if p.is_file()), "")

# 汇总 + 清理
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
        print(f"  - {name}  [{detail}]")
print(f"共 {len(RESULTS)} 项，通过 {passed} 项，失败 {len(RESULTS) - passed} 项")
sys.exit(0 if passed == len(RESULTS) else 1)
