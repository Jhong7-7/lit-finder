# -*- coding: utf-8 -*-
"""轻量检索质量基准（v1.6.1）：纯离线可运行，直接调用项目真实的 Embedder 与粗排链路。

用法：
    .venv/Scripts/python.exe scripts/eval_benchmark.py                # 本地哈希向量（默认，0 网络）
    .venv/Scripts/python.exe scripts/eval_benchmark.py --mode semantic  # 远程语义向量（需 .env 配置）
    .venv/Scripts/python.exe scripts/eval_benchmark.py --json          # 机器可读输出

对比两组排序：
- baseline（纯词面关键词）：查询词在 `title. abstract` 中的命中数；
- litfinder（项目粗排）：`ranker.coarse_rank` 的余弦相似度。

指标：Recall@10 / Precision@10 / MRR / NDCG@10（人工分级相关度 0/1/2）。
全程 0 次 LLM 调用；`--mode semantic` 会请求 /embeddings（有 embedding_cache 时二次 0 请求）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 仓库根

from core.ranker import Embedder, coarse_rank  # noqa: E402
from core.schemas import PaperCandidate  # noqa: E402

# --------------------------------------------------------------------------- #
# 基准用例：3 个结构化真实科研场景，候选池刻意混入「跨表达同义词」的干扰项
# relevant: {candidate_index: 0/1/2}（2 = 核心相关，1 = 部分相关，0 = 不相关）
# --------------------------------------------------------------------------- #
CASES: List[Dict[str, Any]] = [
    {
        "id": "tb_fluoroquinolone_genomic_epi",
        "title": "结核分枝杆菌氟喹诺酮耐药的基因组流行病学",
        "query": (
            "Genomic epidemiology of fluoroquinolone resistance in Mycobacterium tuberculosis: "
            "gyrA mutations, moxifloxacin minimum inhibitory concentrations, pre-extensively "
            "drug-resistant (Pre-XDR) patterns and recent transmission inferred from genomic "
            "clustering at ≤12 SNPs."
        ),
        "keywords": ["fluoroquinolone", "resistance", "tuberculosis", "genomic"],
        "candidates": [
            # 0-8：相关梯度
            ("Direct sequencing of gyrA and gyrB identifies fluoroquinolone resistance in "
             "Mycobacterium tuberculosis isolates", 2),
            ("Moxifloxacin MIC distributions correlate with gyrA mutations in pre-XDR tuberculosis "
             "cohorts", 2),
            ("Genomic clustering at ≤12 SNPs reveals recent transmission of drug-resistant "
             "Mycobacterium tuberculosis", 2),
            ("Whole-genome surveillance of fluoroquinolone resistance determinants in tuberculosis "
             "transmission chains", 2),
            ("Pre-extensively drug-resistant tuberculosis: molecular epidemiology and treatment "
             "outcomes", 1),
            ("Minimum inhibitory concentration testing for second-line anti-tuberculosis drugs: "
             "laboratory methods", 1),
            ("Whole genome sequencing to predict resistance in Mycobacterium tuberculosis: a "
             "systematic review", 1),
            ("Transmission dynamics of multidrug-resistant tuberculosis inferred from SNP distances",
             1),
            # 9-15：干扰项（词面重叠但主题偏离 / 完全无关）
            ("Fluoroquinolone antibiotics for acute uncomplicated urinary tract infection in "
             "adults", 0),
            ("Gyrase structure and catalysis in Escherichia coli revisited", 0),
            ("Moxifloxacin eye drops for bacterial conjunctivitis: a randomized trial", 0),
            ("Epidemiology of influenza-like illness in a tertiary hospital network", 0),
            ("Genomic clustering of SARS-CoV-2 lineages in a metropolitan region", 0),
            ("Snippy pipeline benchmarks for bacterial variant calling", 0),
            ("Clinical outcomes of tuberculosis treatment under directly observed therapy", 0),
        ],
    },
    {
        "id": "clinical_prediction_model_transfer",
        "title": "临床预测模型的方法迁移与外部验证",
        "query": (
            "External validation and transportability of clinical prediction models: calibration "
            "drift, sample size requirements for validation studies and temporal update strategies "
            "for logistic regression risk models."
        ),
        "keywords": ["prediction", "validation", "calibration", "model"],
        "candidates": [
            ("External validation of clinical prediction models: sample size guidance and "
             "calibration assessment", 2),
            ("Temporal validation and model updating of logistic regression risk prediction "
             "models", 2),
            ("Calibration drift in machine learning clinical prediction models deployed across "
             "hospitals", 2),
            ("Transportability of prediction models: frameworks for external and geographic "
             "validation", 2),
            ("Sample size for validation studies of clinical prediction models with binary "
             "outcomes", 1),
            ("TRIPOD statement: transparent reporting of a multivariable prediction model", 1),
            ("Prognostic model research: methodological guidance for systematic reviews", 1),
            ("Shrinkage and penalization methods for improving prediction model performance", 1),
            ("Deep learning for medical imaging classification: architecture benchmarks", 0),
            ("Cardiac biomarker reference ranges in healthy volunteers", 0),
            ("Survey weighting methods for national health interview data", 0),
            ("Electronic health record data quality audits: a scoping review", 0),
            ("Randomized controlled trial of anticoagulation monitoring apps", 0),
            ("Bayesian network models for gene regulatory pathways", 0),
            ("Cost-effectiveness analysis of screening programmes: Markov models", 0),
        ],
    },
    {
        "id": "single_cell_spatial_omics_cohort",
        "title": "单细胞 / 空间组学的队列级分析",
        "query": (
            "Single-cell and spatial transcriptomics cohort analysis: cell-type deconvolution in "
            "Visium spatial data, integration of scRNA-seq across donors and batch-corrected "
            "differential abundance testing."
        ),
        "keywords": ["single-cell", "spatial", "transcriptomics", "cohort"],
        "candidates": [
            ("Integrating single-cell RNA-seq across donors with hierarchical batch correction",
             2),
            ("Cell-type deconvolution methods for Visium spatial transcriptomics spots", 2),
            ("Differential abundance testing in single-cell cohorts: compositional pitfalls and "
             "fixes", 2),
            ("Spatial transcriptomics atlas of human tumor microenvironment across cohorts", 2),
            ("scRNA-seq quality control thresholds affect downstream clustering robustness", 1),
            ("Benchmarking integration algorithms for multi-donor single-cell atlases", 1),
            ("Seurat vs Scanpy: practical workflows for single-cell analysis", 1),
            ("Spatially resolved gene expression profiling with slide-seq", 1),
            ("Flow cytometry gating strategies for immune phenotyping", 0),
            ("Bulk RNA-seq differential expression without replicates", 0),
            ("Metagenomic binning of gut microbiome samples", 0),
            ("Proteomics mass spectrometry calibration standards", 0),
            ("Histopathology slide scanning resolution requirements", 0),
            ("ChIP-seq peak calling comparisons across tools", 0),
            ("Quantitative PCR primer design guidelines", 0),
        ],
    },
]

_TOKEN = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")


def _keyword_hits(query: str, candidate: PaperCandidate, keywords: Sequence[str]) -> int:
    """词面基线：查询关键词（含跨表达同义词的小写匹配）在 `title. abstract` 中的命中数。"""
    text = f"{candidate.title}. {candidate.abstract}".lower()
    return sum(1 for word in keywords if word.lower() in text)


def _rank_metrics(scores: Sequence[Tuple[int, int]], k: int = 10) -> Dict[str, float]:
    """输入 [(候选序号, 相关度)] 按模型排序顺序；输出四项指标。"""
    ordered = sorted(scores, key=lambda pair: -pair[1])
    top = ordered[:k]
    relevant_total = sum(1 for _, rel in scores if rel >= 1)
    hits = [rel for _, rel in top if rel >= 1]
    recall = len(hits) / float(relevant_total or 1)
    precision = len(hits) / float(len(top) or 1)
    mrr = 0.0
    for rank, (_, rel) in enumerate(top, 1):
        if rel >= 1:
            mrr = 1.0 / rank
            break
    dcg = sum((2 ** rel - 1) / math.log2(rank + 1) for rank, (_, rel) in enumerate(top, 1))
    ideal = sorted((rel for _, rel in scores), reverse=True)[:k]
    idcg = sum((2 ** rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal, 1))
    ndcg = dcg / (idcg or 1.0)
    return dict(recall_at_10=round(recall, 4), precision_at_10=round(precision, 4),
                mrr=round(mrr, 4), ndcg_at_10=round(ndcg, 4))


def _average_metrics(per_case: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ("recall_at_10", "precision_at_10", "mrr", "ndcg_at_10")
    return {key: round(sum(case[key] for case in per_case) / len(per_case or [1]), 4)
            for key in keys}


def make_candidates(case: Dict[str, Any]) -> List[PaperCandidate]:
    """候选池 → PaperCandidate（题目即摘要的浓缩，模拟真实库的最小可用字段）。"""
    out: List[PaperCandidate] = []
    for num, (title, rel) in enumerate(case["candidates"]):
        candidate = PaperCandidate(title=title, abstract=title, year=2024,
                                   source="benchmark", internal_id=f"bench:{case['id']}:{num}")
        candidate.internal_id = f"bench:{case['id']}:{num}"  # 保证可复现
        out.append(candidate)
    return out


async def run_benchmark(mode: str) -> Dict[str, Any]:
    embedder = Embedder(model="", storage=None)  # mode=hash：纯本地，0 网络
    if mode == "semantic":
        import os
        from dotenv import load_dotenv

        load_dotenv()
        base = (os.getenv("EMBEDDING_API_BASE", "") or os.getenv("EMBEDDING_BASE_URL", "")).strip()
        key = (os.getenv("EMBEDDING_API_KEY", "") or os.getenv("LLM_API_KEY", "")).strip()
        model = os.getenv("EMBEDDING_MODEL", "").strip()
        if not (base and key and model):
            raise SystemExit("semantic 模式需要 EMBEDDING_API_BASE / EMBEDDING_API_KEY / EMBEDDING_MODEL")
        embedder = Embedder(model=model, api_key=key, base_url=base, storage=None)

    rows: List[Dict[str, Any]] = []
    for case in CASES:
        candidates = make_candidates(case)
        ranking = await coarse_rank(candidates, case["query"], embedder)
        order = {candidate.internal_id: pos for pos, (candidate, _) in enumerate(ranking.pairs)}
        relevance = {num: rel for num, (_, rel) in enumerate(case["candidates"])}
        # 排序顺序即模型输出；指标一律按人工相关度 0/1/2 计算
        finder_ranked = [(num, relevance[num]) for _, num in
                         sorted(((order.get(f"bench:{case['id']}:{num}", 999), num)
                                 for num in relevance), key=lambda pair: pair[0])]
        keyword_ranked = [(num, relevance[num]) for num in
                          sorted(relevance, key=lambda num: -_keyword_hits(
                              case["query"], candidates[num], case["keywords"]))]
        rows.append(dict(
            case_id=case["id"], title=case["title"],
            n_candidates=len(candidates),
            n_relevant=sum(1 for rel in relevance.values() if rel >= 1),
            baseline=_rank_metrics(keyword_ranked),
            litfinder=_rank_metrics(finder_ranked),
        ))
    return dict(mode=mode, embedder_mode=embedder.mode, cases=rows,
                baseline_avg=_average_metrics([row["baseline"] for row in rows]),
                litfinder_avg=_average_metrics([row["litfinder"] for row in rows]))


def render_table(result: Dict[str, Any]) -> str:
    label = {"hash": "本地哈希向量", "semantic": "远程语义向量"}.get(result["mode"], result["mode"])
    lines = [
        f"检索质量基准（Embedder：{label}，0 次 LLM 调用）", "",
        "| 用例 | 基线 Recall@10 | 粗排 Recall@10 | 基线 MRR | 粗排 MRR | 基线 NDCG@10 | 粗排 NDCG@10 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in result["cases"]:
        base, ours = row["baseline"], row["litfinder"]
        lines.append(f"| {row['case_id']} | {base['recall_at_10']:.2f} | {ours['recall_at_10']:.2f} "
                     f"| {base['mrr']:.2f} | {ours['mrr']:.2f} | {base['ndcg_at_10']:.2f} | {ours['ndcg_at_10']:.2f} |")
    base, ours = result["baseline_avg"], result["litfinder_avg"]
    lines += ["", f"- 平均：基线 P@10 {base['precision_at_10']:.2f} vs 粗排 P@10 {ours['precision_at_10']:.2f}",
              f"- 平均：基线 MRR {base['mrr']:.2f} vs 粗排 MRR {ours['mrr']:.2f}",
              f"- 平均：基线 NDCG@10 {base['ndcg_at_10']:.2f} vs 粗排 NDCG@10 {ours['ndcg_at_10']:.2f}"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="lit-finder 检索质量基准（纯离线）")
    parser.add_argument("--mode", choices=["hash", "semantic"], default="hash")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = parser.parse_args()
    result = asyncio.run(run_benchmark(args.mode))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render_table(result))


if __name__ == "__main__":
    main()
