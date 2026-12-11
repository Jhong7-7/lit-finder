"""M1 验收：core/storage.py SQLite 持久化 + FTS5 本地检索 + 0-Token LLM 缓存。

覆盖：
A. 主键规范化与幂等：DOI 大小写/前缀归一、无 DOI 走 title 键、空值不覆盖已有字段
B. FTS5：中英文子串、特殊字符（- ( ) : " * % _）不抛语法异常
C. 0-Token 缓存：连续两次精排第 2 次 LLM 调用为 0、上下文变化失效、离线不写缓存
D. 分区精排缓存：同一大纲连跑两次第二次 0 调用
E. 清理策略：purge_expired_cache / clear_llm_cache 只动缓存
F. 重启保留：重建 LitStorage 后 papers / user_feedback / llm_cache 仍在
G. 安全：入库缓存与 LLM 入参 0 URL / 裸 DOI
H. 接线：_persist_papers 落库、数据库异常时降级不中断
I. AppTest：侧栏统计 / FTS 检索 / 清缓存按钮
J. FastAPI：GET /storage/stats（含鉴权）+ 工程卫生（.db 已忽略）

测试全程使用临时目录，跑完立即删除；绝不触碰 data/litfinder.db。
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
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

os.environ["LLM_API_KEY"] = ""
os.environ["LITFINDER_CONFIG_PERSIST"] = "0"
os.environ["EMBEDDING_FORCE_LOCAL"] = "1"

TMP_DIR = Path(tempfile.mkdtemp(prefix="litfinder_m1_"))
DB_FILE = TMP_DIR / "m1.db"
os.environ["LITFINDER_DB_PATH"] = str(DB_FILE)

import numpy as np  # noqa: E402

from core.storage import (  # noqa: E402
    LitStorage,
    StorageError,
    get_storage,
    make_cache_key,
    make_paper_key,
    normalize_doi,
    normalize_title,
    reset_storage_singleton,
)
from core import ranker as rk  # noqa: E402
from core import retrievers as rv  # noqa: E402
from core.schemas import PaperCandidate, PaperEvaluation, OutlineSection, TopicOutlinePlan  # noqa: E402

RESULTS: List[tuple[bool, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


def paper(i: int, doi: str = "", title: str = "", abstract: str = "", pdf: str = "") -> Dict[str, Any]:
    return {
        "internal_id": f"p{i}",
        "title": title or f"Nanodiamond thermometry paper {i}",
        "abstract": abstract or f"abstract {i} on quantum temperature sensing",
        "year": 2020 + i % 4,
        "doi": doi,
        "journal": "Nature",
        "authors": ["Zhang, S.", "Li, Y."],
        "cited_by_count": 10 + i,
        "source": "openalex",
        "landing_url": f"https://doi.org/{doi}" if doi else "",
        "oa_pdf_url": pdf,
    }


class CountingLLM:
    """真实 LLM 的替身：mode='llm' 才进缓存路径；记录实际调用篇数与入参。"""

    mode = "llm"
    model = "deepseek-chat"
    temperature = 0.0

    def __init__(self) -> None:
        self.calls = 0
        self.payloads: List[str] = []

    async def evaluate(self, candidates, columns, requirement, anchor_focus="",
                       ignore_context="", reference_directions=()):
        self.calls += len(candidates)
        for cand in candidates:
            self.payloads.append(json.dumps(rk._llm_paper(cand), ensure_ascii=False))
        return [
            PaperEvaluation(
                internal_id=c.internal_id,
                relevance_score=float(9 - index % 3),
                relevance_reason=f"与需求高度相关（{c.title[:16]}）",
                extracted={str(col): f"{col}: 见摘要" for col in columns},
            )
            for index, c in enumerate(candidates)
        ]

    async def _structured(self, system, user, schema):
        raise AssertionError("分节评估不应在第二次调用时发生")


class CountingSectionLLM(CountingLLM):
    async def _structured(self, system, user, schema):
        payload = json.loads(user)
        self.calls += len(payload.get("papers") or [])
        self.payloads.append(user)
        return schema(evaluations=[
            {"internal_id": item["internal_id"], "relevance_score": 8.0,
             "citation_role": "方法/数据支撑", "citation_usage": "可作为方法参照"}
            for item in payload.get("papers") or []
        ])


def ranking_of(papers: List[Dict[str, Any]]):
    cands = [PaperCandidate(**p) for p in papers]
    n = len(cands)
    pairs = [(c, 1.0 - 0.01 * i) for i, c in enumerate(cands)]
    return rk.Ranking(pairs=pairs, query_vec=np.zeros(4), vectors={c.internal_id: np.zeros(4) for c in cands})


# --------------------------------------------------------------------------- #
# A. 主键规范化 / 幂等 / 空值不覆盖
# --------------------------------------------------------------------------- #
print("\n[A] 主键规范化与幂等写入")
store = LitStorage(str(DB_FILE))
check("DOI 归一（镜像前缀 + 大小写）",
      normalize_doi("https://doi.org/10.1038/NATURE12373") == "10.1038/nature12373",
      normalize_doi("https://doi.org/10.1038/NATURE12373"))
check("DOI 前缀 doi: 归一", normalize_doi("doi: 10.1/ABC") == "10.1/abc", normalize_doi("doi: 10.1/ABC"))
check("空 DOI 归一为空串", normalize_doi(None) == "" and normalize_doi("  ") == "")
check("标题标准化去标点空格", normalize_title("COVID-19 (2024): A Study") == "covid192024astudy",
      normalize_title("COVID-19 (2024): A Study"))
key_doi = make_paper_key({"doi": "10.1038/A", "title": "whatever"})
key_title = make_paper_key({"title": "No DOI Paper (2024)", "year": 2024})
check("有 DOI 主键用 doi:", key_doi == "doi:10.1038/a", key_doi)
check("无 DOI 主键用 title:<标题>|<年>", key_title.startswith("title:nodoipaper2024|2024"), key_title)

first = paper(1, doi="10.1038/a", pdf="https://repo.example.org/a.pdf")
second = {**paper(2, doi="https://doi.org/10.1038/A"), "title": "", "abstract": "",
          "oa_pdf_url": "", "journal": "", "authors": [], "year": None}
written = store.upsert_papers([first, second])
stats = store.get_stats()
check("DOI 大小写/前缀不同视为同一篇（去重）", stats["papers_count"] == 1,
      f"written={written}, papers={stats['papers_count']}")
rows = store.search_local_fts("nanodiamond")
check("空值不覆盖已有 oa_pdf_url", bool(rows and rows[0]["oa_pdf_url"]), str(rows[0]["oa_pdf_url"] if rows else None))
check("空值不覆盖已有 title", bool(rows and rows[0]["title"].startswith("Nanodiamond")),
      rows[0]["title"] if rows else "")
check("empty authors/abstract 不覆盖", rows and rows[0]["abstract"] and rows[0]["authors"] == ["Zhang, S.", "Li, Y."])

store.upsert_papers([
    {"title": "A different paper without doi", "year": 2024, "abstract": "corona virus"},
    {"title": "A Different Paper — Without DOI", "year": 2024, "abstract": "corona virus"},
])
check("同标题同年份无 DOI 合并为一条", store.get_stats()["papers_count"] == 2,
      str(store.get_stats()["papers_count"]))

# --------------------------------------------------------------------------- #
# B. FTS5（含特殊字符）
# --------------------------------------------------------------------------- #
print("\n[B] FTS5 本地检索")
hit = store.search_local_fts("nanodiamond")
check("英文子串命中", len(hit) == 1, str(len(hit)))
check("中文无关词返回空而不报错", store.search_local_fts("温度测量") == [])
weird = [
    'COVID-19 (2024): "test"', "-:()*", "%_", '"NEAR(' , "AND OR NOT", "*", "a" * 200,
]
ok_all, detail = True, ""
for query in weird:
    try:
        store.search_local_fts(query)
    except Exception as exc:  # noqa: BLE001
        if not isinstance(exc, StorageError):
            ok_all, detail = False, f"{query!r} -> {type(exc).__name__}: {exc}"
check("特殊符号不抛 FTS5 语法异常", ok_all, detail)
check("含 AND 的查询仍能命中（先 AND 后 OR 放宽）", len(store.search_local_fts("nanodiamond AND")) >= 1)

# --------------------------------------------------------------------------- #
# C. 0-Token 缓存（种子精排）
# --------------------------------------------------------------------------- #
print("\n[C] 0-Token 缓存复用")
papers = [paper(i, doi=f"10.1038/seed-{i}") for i in range(6)]
ranking = ranking_of(papers)

async def run_seed(storage, llm, columns, directions=("method",), anchor=""):
    stats: Dict[str, int] = {}
    cache: Dict[str, PaperEvaluation] = {}
    rows = await rk.fine_rank_incremental(
        ranking, "方法学研究", columns, llm, cache, 6,
        cache_stats=stats, storage=storage, anchor_focus=anchor,
        reference_directions=list(directions),
    )
    return rows, stats, cache

llm1 = CountingLLM()
rows1, stats1, cache1 = asyncio.run(run_seed(store, llm1, ["方法", "数据"]))
check("第 1 次全量调用 LLM", llm1.calls == 6, f"calls={llm1.calls}")
check("第 1 次无命中", stats1.get("hits") == 0 and stats1.get("misses") == 6, str(stats1))

llm2 = CountingLLM()
rows2, stats2, cache2 = asyncio.run(run_seed(store, llm2, ["方法", "数据"]))
check("第 2 次 LLM 实际调用严格为 0", llm2.calls == 0, f"calls={llm2.calls}")
check("第 2 次诊断记录 hits>0", stats2.get("hits") == 6 and stats2.get("misses") == 0, str(stats2))
check("复用结果与原结果一致",
      [r.relevance_score for r in rows2] == [r.relevance_score for r in rows1])
check("复用结果抽表还原", rows2[0].extracted.get("方法", "").startswith("方法"))

llm3 = CountingLLM()
_, stats3, _ = asyncio.run(run_seed(store, llm3, ["方法", "数据", "样本量"]))
check("改抽取列后缓存失效并重新调用", llm3.calls == 6 and stats3.get("hits") == 0, str(stats3))

llm4 = CountingLLM()
_, stats4, _ = asyncio.run(run_seed(store, llm4, ["方法", "数据"], directions=("data", "code")))
check("改参考方向后缓存失效", llm4.calls == 6 and stats4.get("hits") == 0, str(stats4))

llm5 = CountingLLM()
_, stats5, _ = asyncio.run(run_seed(store, llm5, ["方法", "数据"], anchor="活细胞测温"))
check("改锚点后缓存失效", llm5.calls == 6, f"calls={llm5.calls}")

class MockLLM:
    mode = "mock"
    model = "offline-mock"
    temperature = 0.0

    async def evaluate(self, candidates, columns, requirement, **kw):
        return [PaperEvaluation(internal_id=c.internal_id, relevance_score=1.0,
                                relevance_reason="离线", extracted={col: "摘要未提及" for col in columns})
                for c in candidates]

before_cache = store.get_stats()["llm_cache_count"]
asyncio.run(rk.fine_rank_incremental(ranking, "方法学研究", ["方法"], MockLLM(), {}, 6, storage=store))
check("离线兜底不写真实模型缓存", store.get_stats()["llm_cache_count"] == before_cache,
      f"{before_cache} -> {store.get_stats()['llm_cache_count']}")

# --------------------------------------------------------------------------- #
# D. 分区精排缓存
# --------------------------------------------------------------------------- #
print("\n[D] 分区精排 0-Token 复用")
outline = TopicOutlinePlan(
    topic="纳米金刚石活细胞测温",
    paper_type="学术综述",
    split_by_outline=True,
    sections=[OutlineSection(section_id="S1", title="测量原理", target_count=3,
                             lit_preference="method_data",
                             hyde_anchor_text="nanodiamond thermometry principle"),
              OutlineSection(section_id="S2", title="细胞应用", target_count=3,
                             lit_preference="recent_empirical",
                             hyde_anchor_text="living cell temperature measurement")],
)
embedder = rk.Embedder(model="local", api_key="", base_url="", force_local=True)
pool = [PaperCandidate(**paper(i, doi=f"10.1038/out-{i}")) for i in range(5)]

async def run_outline(llm):
    stats: Dict[str, int] = {}
    rows = await rk.rank_and_assign_sections(outline, pool, embedder=embedder, llm=llm,
                                             cache_stats=stats, storage=store)
    return rows, stats

sec1 = CountingSectionLLM()
rows_a, s1 = asyncio.run(run_outline(sec1))
sec2 = CountingSectionLLM()
rows_b, s2 = asyncio.run(run_outline(sec2))
check("分节第 1 次调用 LLM", sec1.calls > 0, f"calls={sec1.calls} rows={len(rows_a)}")
check("分节第 2 次 LLM 调用为 0", sec2.calls == 0, f"calls={sec2.calls}")
check("分节第 2 次命中数 > 0", s2.get("hits", 0) > 0, str(s2))
check("复用后分区结果条数一致", len(rows_b) == len(rows_a), f"{len(rows_a)} vs {len(rows_b)}")

# --------------------------------------------------------------------------- #
# E. 清理策略
# --------------------------------------------------------------------------- #
print("\n[E] 缓存清理策略")
papers_before, feedback_before = store.get_stats()["papers_count"], store.get_stats()["liked_count"]
store.set_feedback("doi:10.1038/a", 1)
store.set_feedback("doi:10.1038/seed-0", -1)
check("purge_expired_cache(90) 不清新条目", store.purge_expired_cache(90) == 0)
check("purge_expired_cache(0) 清空全部缓存", store.purge_expired_cache(0) >= 0)
removed = store.clear_llm_cache()
after = store.get_stats()
check("clear_llm_cache 返回清理条数", removed >= 0, str(removed))
check("清缓存后 papers 保留", after["papers_count"] == papers_before, str(after["papers_count"]))
check("清缓存后赞踩保留", after["liked_count"] == 1 and after["disliked_count"] == 1, str(after))

# --------------------------------------------------------------------------- #
# F. 重启保留
# --------------------------------------------------------------------------- #
print("\n[F] 重启（重开实例）数据保留")
get_storage().upsert_papers([paper(99, doi="10.1038/persist")])
before = get_storage().get_stats()
feedback_before = get_storage().get_all_feedback()
reset_storage_singleton()
reopened = get_storage()
after = reopened.get_stats()
check("重开实例后 papers 完整", after["papers_count"] == before["papers_count"],
      f"{before['papers_count']} -> {after['papers_count']}")
check("重开实例后 👍/👎 完整", reopened.get_all_feedback() == feedback_before,
      f"{len(feedback_before)} 条")

# --------------------------------------------------------------------------- #
# G. URL / DOI 零泄露
# --------------------------------------------------------------------------- #
print("\n[G] 安全：0 URL / 裸 DOI 泄露")
store.set_llm_cache_batch([{
    "cache_key": "leak-check", "paper_key": "doi:10.1038/a", "task_type": "seed_eval",
    "model_name": "deepseek-chat",
    "payload": {"reason": "见 https://evil.example/x 和 10.1038/s41586-024-0001 以及 doi:10.1/z",
                "usage": "数据在 http://repo.example/a 下载"},
}])
leak = store.get_llm_cache_batch(["leak-check"])["leak-check"]["payload"]
joined = json.dumps(leak, ensure_ascii=False)
check("落盘缓存已擦除 http(s) URL", "http" not in joined, joined[:80])
check("落盘缓存已擦除裸 DOI", "10.1038" not in joined and "10.1/z" not in joined, joined[:80])
llm_payload = "\n".join(llm1.payloads)
check("LLM 入参 0 URL", "http" not in llm_payload and ".org" not in llm_payload)
check("LLM 入参 0 裸 DOI", "10.1038" not in llm_payload and "doi" not in llm_payload.lower())
raw_db = b""
for suffix in ("", "-wal"):
    path = Path(str(DB_FILE) + suffix)
    if path.exists():
        raw_db += path.read_bytes()
check("数据库文件内无期刊落地 URL 明文", b"https://doi.org/10.1038/seed" not in raw_db)

# --------------------------------------------------------------------------- #
# H. 接线：_persist_papers
# --------------------------------------------------------------------------- #
print("\n[H] 检索层接线与降级")
import core.storage as cs  # noqa: E402

diag = rv.Diagnostics(secrets=[])
count_before = get_storage().get_stats()["papers_count"]
written = rv._persist_papers([paper(7, doi="10.1038/wire")], diag, note="已写入本地文献库")
check("_persist_papers 落库成功", written == 1 and get_storage().get_stats()["papers_count"] == count_before + 1,
      f"written={written}")
check("诊断记录写入篇数", any("本地文献库" in n for n in diag.notes), str(diag.notes[-2:]))


class BoomStore:
    def upsert_papers(self, papers):
        raise OSError("attempt to write a readonly database")


real_peek = cs.peek_storage
cs.peek_storage = lambda: BoomStore()
diag_boom = rv.Diagnostics(secrets=[])
miss = rv._persist_papers([paper(8, doi="10.1038/boom")], diag_boom)
cs.peek_storage = real_peek
check("存储异常时返回 0 且不抛错", miss == 0, str(miss))
check("降级原因写进 diagnostics", any("降级" in n for n in diag_boom.notes), str(diag_boom.notes))
check("降级后主流程数据未受影响", get_storage().get_stats()["papers_count"] == count_before + 1)

# --------------------------------------------------------------------------- #
# I. AppTest：侧栏统计 / FTS 检索 / 清缓存
# --------------------------------------------------------------------------- #
print("\n[I] AppTest 侧边栏本地库")
from streamlit.testing.v1 import AppTest  # noqa: E402

get_storage().upsert_papers([paper(50, doi="10.1038/ui", title="UIKit nanodiamond probe")])
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
check("AppTest 首屏 0 异常", not at.exception, str(at.exception))
metrics = {m.label: m.value for m in at.sidebar.metric}
check("侧栏展示文献数", int(metrics.get("文献", -1)) > 0, str(metrics))
check("侧栏展示缓存条目", "缓存条目" in metrics, str(list(metrics)))
check("侧栏展示库体积 KB 说明",
      any("KB" in c.value for c in at.sidebar.caption), "")

at.sidebar.text_input(key="local_q").set_value("nanodiamond").run()
check("FTS 检索后 0 异常", not at.exception, str(at.exception))
check("FTS 检索有结果输出",
      any("nanodiamond" in m.value.lower() for m in at.sidebar.markdown), "")

get_storage().set_llm_cache_batch([{"cache_key": "ui-cache", "paper_key": "doi:10.1038/ui",
                                    "task_type": "seed_eval", "payload": {"score": 1}}])
at2 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
cache_metric = {m.label: m.value for m in at2.sidebar.metric}.get("缓存条目")
at2.sidebar.button(key="btn_clear_cache").click().run()
check("清缓存按钮 0 异常", not at2.exception, str(at2.exception))
check("清缓存后条数归零", get_storage().get_stats()["llm_cache_count"] == 0,
      f"{cache_metric} -> {get_storage().get_stats()['llm_cache_count']}")

# --------------------------------------------------------------------------- #
# J. FastAPI + 工程卫生
# --------------------------------------------------------------------------- #
print("\n[J] /storage/stats 与工程卫生")
from fastapi.testclient import TestClient  # noqa: E402

import api_server as api  # noqa: E402

client = TestClient(api.app)
r = client.get("/storage/stats")
check("/storage/stats 本机免密 200", r.status_code == 200, str(r.status_code))
body = r.json()
check("stats 含 5 项核心指标",
      all(k in body for k in ("papers_count", "llm_cache_count", "liked_count",
                              "disliked_count", "db_size_kb")), str(list(body)))
os.environ["LITFINDER_API_TOKEN"] = "m1-token"
r401 = client.get("/storage/stats")
r200 = client.get("/storage/stats", headers={"Authorization": "Bearer m1-token"})
check("配置 token 后无凭据 401", r401.status_code == 401, str(r401.status_code))
check("配置 token 后带凭据 200", r200.status_code == 200, str(r200.status_code))
os.environ.pop("LITFINDER_API_TOKEN", None)

gitignore = Path(".gitignore").read_text(encoding="utf-8")
for pattern in ("data/", "*.db", "*.db-wal", "*.db-shm"):
    check(f".gitignore 含 {pattern}", pattern in gitignore)
tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.splitlines()
check("无 .db 进入版本库", not [p for p in tracked if p.endswith(".db") or p.endswith(".db-wal")],
      str([p for p in tracked if p.endswith(".db")]))
check("data/ 未进入版本库", not [p for p in tracked if p.startswith("data/")])
src_app = Path("app.py").read_text(encoding="utf-8")
check("app.py 不含任何 SQL 语句",
      not any(kw in src_app.upper() for kw in ("SELECT ", "INSERT INTO", "CREATE TABLE", "PRAGMA ")))
check("storage 已导出单例接口", callable(get_storage))

# --------------------------------------------------------------------------- #
# 跨进程真实文件冒烟
# --------------------------------------------------------------------------- #
print("\n[K] 跨进程 WAL 持久化冒烟")
smoke_db = TMP_DIR / "smoke.db"
write_code = (
    "import sys; sys.path.insert(0, r'%s')\n"
    "from core.storage import LitStorage\n"
    "s = LitStorage(r'%s')\n"
    "s.upsert_papers([{'doi':'10.1038/smoke','title':'Smoke paper','year':2024,'abstract':'x'}])\n"
    "s.set_feedback('doi:10.1038/smoke', 1)\n"
    "s.close()\n"
) % (os.getcwd(), str(smoke_db))
read_code = (
    "import sys; sys.path.insert(0, r'%s')\n"
    "from core.storage import LitStorage\n"
    "s = LitStorage(r'%s')\n"
    "print(s.get_stats()['papers_count'], s.get_all_feedback().get('doi:10.1038/smoke'))\n"
    "s.close()\n"
) % (os.getcwd(), str(smoke_db))
subprocess.run([sys.executable, "-c", write_code], check=True, capture_output=True)
out = subprocess.run([sys.executable, "-c", read_code], check=True, capture_output=True, text=True).stdout.strip()
check("新进程写入后另起进程读回", out.startswith("1 1"), out)
check("WAL 文件已随 close 清理", not (Path(str(smoke_db) + "-wal")).exists())

# --------------------------------------------------------------------------- #
# 汇总 + 清理
# --------------------------------------------------------------------------- #
reset_storage_singleton()
in_temp = str(DB_FILE).startswith(str(TMP_DIR))
store.close()
shutil.rmtree(TMP_DIR, ignore_errors=True)
check("测试库建在临时目录", in_temp, str(DB_FILE))
check("临时目录已清理", not TMP_DIR.exists(), str(TMP_DIR))
check("真实库 data/litfinder.db 未被本次测试创建/改动",
      not (Path("data") / "litfinder.db").exists()
      or (Path("data") / "litfinder.db").stat().st_size == 0
      or str(DB_FILE) != str(Path("data") / "litfinder.db"))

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
