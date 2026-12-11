"""阶段 1 CLI 冒烟测试：无 UI 跑通 召回 -> 粗排 -> 精排 -> 回填 全流程。

运行：python smoke_test.py
未配置 LLM_API_KEY 时自动使用离线评估器（会在报告中明确标注）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 仓库根

from core.ranker import (  # noqa: E402
    Embedder,
    LLMClient,
    MockLLMClient,
    backfill_urls,
    coarse_rank,
    fine_rank_incremental,
    rows_to_dataframe,
    to_bibtex,
)
from core.retrievers import retrieve_all  # noqa: E402
from core.schemas import NOT_MENTIONED, PaperEvaluation, get_preset  # noqa: E402

BASE = Path(__file__).resolve().parent.parent  # 仓库根
load_dotenv(BASE / ".env")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)

SEED_DOI = "10.1038/nature12373"
REQUIREMENT = (
    "在活细胞内进行纳米尺度温度测量。方法上要求使用荧光纳米金刚石或量子探针，"
    "并明确报告温度分辨率；数据上要求说明是活细胞实验数据、给出样本量（细胞数）与对照条件。"
    "优先 2015 年以后、有摘要的文献。"
)
COLUMNS = ["研究方法", "研究对象/材料", "样本量", "数据来源", "温度分辨率", "对照条件", "主要结论"]
TOP_N = 10


def hr(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


async def main() -> None:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    llm = (
        LLMClient(
            api_key=api_key,
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
            structured_mode=os.getenv("LLM_STRUCTURED_MODE", "json_object"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        )
        if api_key
        else MockLLMClient()
    )
    embedder = Embedder(
        model=os.getenv("EMBEDDING_MODEL", "local-hash-v1"),
        api_key=os.getenv("EMBEDDING_API_KEY", "").strip(),
        base_url=os.getenv("EMBEDDING_BASE_URL", "").strip(),
        force_local=os.getenv("EMBEDDING_FORCE_LOCAL", "0") == "1",
    )
    preset = get_preset("general")
    print(f"LLM 模式: {llm.mode} | Embedding 模式: {embedder.mode} | 视角: {preset.name}")

    hr("1. 种子解析 + 三路召回")
    bundle = await retrieve_all(
        query="intracellular nanometre scale thermometry fluorescent nanodiamond temperature resolution",
        # 放宽到 2010 以同时展示引文/参考文献两路召回；需求里的 2015 偏好交由精排相关度体现
        filters={"year_min": 2010, "require_abstract": True},
        email=os.getenv("OPENALEX_EMAIL", "anonymous@example.com"),
        s2_key=os.getenv("S2_API_KEY", "").strip(),
        enable_pubmed=os.getenv("ENABLE_PUBMED", "1") != "0",
        seed_doi=SEED_DOI,
        seed_title=None,
    )
    if bundle.seed:
        print(f"种子文献: {bundle.seed.title} ({bundle.seed.doi})")
    for name, count in bundle.raw_counts.items():
        print(f"  {name:<34} {count:>4} 篇")
    print(f"  {'→ 去重后候选池':<34} {len(bundle.candidates):>4} 篇")
    print(f"  dedup stats: {bundle.dedup_stats}")

    hr("2. OpenAlex 倒排索引还原摘要样本（2 条）")
    for i, sample in enumerate(bundle.abstract_samples, 1):
        print(f"\n[{i}] {sample['internal_id']} | {sample['title']}")
        print(f"    {sample['abstract'][:520]}{'…' if len(sample['abstract']) > 520 else ''}")

    hr("3. SearchPlan（LLM 初稿 / 离线初稿）")
    plan = await llm.generate_plan(REQUIREMENT, SEED_DOI, "", preset, COLUMNS)
    print(json.dumps(plan.model_dump(), ensure_ascii=False, indent=2))

    hr("4. 粗排 -> LLM 结构化精排")
    ranking = await coarse_rank(bundle.candidates, plan.query + " " + REQUIREMENT, embedder)
    cache: dict = {}
    rows = await fine_rank_incremental(ranking, REQUIREMENT, COLUMNS, llm, cache, TOP_N)
    backfill_urls(rows, bundle.candidates)
    print(f"Top {len(rows)} 篇已精排，评估缓存 {len(cache)} 条")

    hr("5. 三篇 PaperEvaluation 结构化抽表结果")
    for row in rows[:3]:
        print(f"\n[{row.internal_id}] {row.title}")
        print(f"  relevance_score = {row.relevance_score}")
        print(f"  判定理由       = {row.relevance_reason}")
        print("  extracted      = " + json.dumps(row.extracted, ensure_ascii=False, indent=2))

    hr("5b. 结构化输出 JSON 解析稳定性自检")
    raw_json = json.dumps(rows[0].model_dump(include={"internal_id", "relevance_score", "relevance_reason", "extracted"}), ensure_ascii=False)
    parsed = PaperEvaluation.model_validate_json(raw_json)
    bad_json = json.dumps(
        {
            "internal_id": rows[0].internal_id,
            "relevance_score": 6.0,
            "relevance_reason": "模拟 LLM 漏填/空值",
            "extracted": {"样本量": "", "数据来源": None, "主要结论": "   "},
        },
        ensure_ascii=False,
    )
    bad_parsed = PaperEvaluation.model_validate_json(bad_json)
    print(f"  正常 JSON -> 解析成功，{len(parsed.extracted)} 列")
    print(f"  空值/None/空白 -> 归一化为 '摘要未提及': {bad_parsed.extracted}")
    assert all(v == NOT_MENTIONED for v in bad_parsed.extracted.values())

    hr("6. URL 来源核验（LLM 不得接触/生成 URL）")
    payload = bundle.candidates[0].to_llm_payload()
    leaked = {"doi", "landing_url", "oa_pdf_url", "url"} & set(payload)
    print(f"  发给 LLM 的字段白名单: {list(payload.keys())}")
    print(f"  是否泄露 URL/DOI 字段: {'是 -> ' + str(leaked) if leaked else '否'}")
    allowed = (
        "https://doi.org/",
        "https://openalex.org/",
        "https://pubmed.ncbi.nlm.nih.gov/",
        "https://www.semanticscholar.org/",
        "https://arxiv.org/",
    )
    bad = [r for r in rows if r.landing_url and not r.landing_url.startswith(allowed)]
    index = {c.internal_id: c for c in bundle.candidates}
    mismatch = [r.internal_id for r in rows if r.landing_url != index[r.internal_id].landing_url]
    print(f"  结果行 landing_url 非 API 来源前缀: {len(bad)} 条")
    print(f"  回填后与原始候选池不一致: {len(mismatch)} 条")
    for r in rows[:3]:
        print(f"    {r.internal_id} landing_url = {r.landing_url}")
        print(f"    {r.internal_id} oa_pdf_url  = {r.oa_pdf_url}")

    hr("7. Rocchio 纠偏 + 增量精排（验证不重复请求外部 API）")
    if len(rows) >= 2:
        before = dict(cache)
        ranking.rocchio([rows[0].internal_id], [rows[-1].internal_id])
        rows2 = await fine_rank_incremental(ranking, REQUIREMENT, COLUMNS, llm, cache, TOP_N)
        backfill_urls(rows2, bundle.candidates)
        reused = sum(1 for r in rows2 if r.internal_id in before)
        print(f"  重排后 Top {len(rows2)} 篇；复用已评估缓存 {reused} 篇；新补跑 {len(rows2) - reused} 篇")
        print(f"  新 Top1: {rows2[0].internal_id} | {rows2[0].title[:70]}")
    else:
        print("  候选不足 2 篇，跳过")

    hr("8. 导出自检")
    df = rows_to_dataframe(rows, COLUMNS)
    bib = to_bibtex(rows)
    print(f"  DataFrame shape = {df.shape}; columns = {list(df.columns)}")
    print(f"  BibTeX 条目数 = {bib.count('@article{')}; 首条预览：\n{bib[:240]}...")

    report = {
        "mode": {"llm": llm.mode, "embedding": embedder.mode},
        "seed_doi": SEED_DOI,
        "raw_counts": bundle.raw_counts,
        "dedup_stats": bundle.dedup_stats,
        "candidate_pool": len(bundle.candidates),
        "abstract_samples": bundle.abstract_samples,
        "search_plan": plan.model_dump(),
        "url_check": {
            "llm_payload_fields": list(payload.keys()),
            "leaked_fields": sorted(leaked),
            "bad_landing_urls": len(bad),
            "backfill_mismatch": mismatch,
        },
        "evaluations": [r.model_dump() for r in rows[:3]],
        "top_rows": [r.model_dump() for r in rows],
    }
    (BASE / "smoke_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n完整报告已写入: {BASE / 'smoke_report.json'}")


if __name__ == "__main__":
    asyncio.run(main())
