"""抓取评测用的真实 OA 医学论文 PDF（可复现，纯公开 API，无需 Key）。

用法：
    .venv/Scripts/python.exe scripts/fetch_eval_pdfs.py                 # 默认 7 篇
    .venv/Scripts/python.exe scripts/fetch_eval_pdfs.py --target 6
    .venv/Scripts/python.exe scripts/fetch_eval_pdfs.py --min-tables 0  # 放宽表格要求

流程：OpenAlex 检索（is_oa，2021 年起，带 mailto 进礼貌池）→ 取 best_oa_location.pdf_url
→ 下载 → 五道校验（HTTP 200 / %PDF- 头 / 150KB~12MB / fitz 页数 >=4 / pdfplumber 表格数）
→ 合格者落盘 eval_data/pdfs/paper_XX.pdf，并写 manifest.json 记录 DOI、标题、期刊、
页数、表格数、体积、来源链接，保证任何人重跑都能拿到同一批文献。

输出目录 eval_data/pdfs/ 已被 .gitignore 排除：测试 PDF 不进仓库。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "eval_data" / "pdfs"
MANIFEST = OUT_DIR / "manifest.json"
TMP_PDF = OUT_DIR / "_tmp_download.pdf"

OPENALEX_API = "https://api.openalex.org/works"

# 医学 / 公共卫生 / 抗菌药物耐药方向：刻意覆盖常带双栏排版与三线统计表的期刊
QUERIES = [
    "fluoroquinolone resistance epidemiology cohort table",
    "antimicrobial resistance surveillance multivariable logistic regression",
    "public health infectious disease incidence risk factors",
    "carbapenem resistant Enterobacteriaceae hospital outbreak surveillance",
    "healthcare associated infection prevalence cross-sectional survey",
]

# 偏好期刊（双栏 + 三线表出现率高）；命中者优先尝试
PREFERRED_VENUES = (
    "emerging infectious diseases",
    "plos one",
    "bmc infectious diseases",
    "frontiers in",
    "eurosurveillance",
    "bmj open",
    "scientific reports",
    "journal of antimicrobial chemotherapy",
    "antimicrobial resistance and infection control",
)

MIN_BYTES, MAX_BYTES = 150_000, 12_000_000
MIN_PAGES = 4
TABLE_SCAN_PAGES = 6  # 只扫前 6 页找表格，控制耗时


def _mailto() -> str:
    """礼貌池邮箱：优先 .env 的 OPENALEX_EMAIL（否则退化为通用占位，仍可访问）。"""
    env_path = ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            text = line.strip()
            if text.startswith("OPENALEX_EMAIL=") and "=" in text:
                value = text.split("=", 1)[1].strip().strip('"').strip("'")
                if value and "@" in value and "example.com" not in value:
                    return value
    return "lit-finder-eval@users.noreply.github.com"


def _venue_of(work: Dict[str, Any]) -> str:
    loc = work.get("best_oa_location") or {}
    return str((loc.get("source") or {}).get("display_name") or "").strip()


def _pdf_urls(work: Dict[str, Any]) -> List[str]:
    """收集该文所有可用 PDF 链接：best_oa_location 优先，其余 location 兜底。"""
    urls: List[str] = []
    for loc in [work.get("best_oa_location") or {}] + list(work.get("locations") or []):
        for key in ("pdf_url", "landing_page_url"):
            url = str((loc or {}).get(key) or "").strip()
            if not url:
                continue
            if key == "landing_page_url" and "pdf" not in url.lower():
                continue  # 落地页通常不是 PDF，跳过
            if url not in urls:
                urls.append(url)
    return urls


def _preferred(venue: str) -> bool:
    low = venue.lower()
    return any(name in low for name in PREFERRED_VENUES)


def collect_candidates(client: httpx.Client, mailto: str, per_page: int = 25) -> List[Dict[str, Any]]:
    """多查询聚合候选池，按「偏好期刊优先 + 有 PDF 链接优先」稳定排序。"""
    seen_dois: set[str] = set()
    rows: List[Dict[str, Any]] = []
    for query in QUERIES:
        try:
            resp = _get_with_retry(client, OPENALEX_API, {
                "search": query,
                "filter": "is_oa:true,type:article,publication_year:2021-2026",
                "per-page": per_page,
                "mailto": mailto,
            })
            works = resp.json().get("results", [])
        except Exception as exc:  # noqa: BLE001 —— 单查询失败不影响其余
            print(f"  ! 查询失败（{query[:40]}…）：{type(exc).__name__} {str(exc)[:60]}")
            continue
        print(f"  · 查询命中 {len(works):>2} 条：{query}")
        for work in works:
            doi = str(work.get("doi") or "").replace("https://doi.org/", "").strip().lower()
            if not doi or doi in seen_dois:
                continue
            urls = _pdf_urls(work)
            if not urls:
                continue
            seen_dois.add(doi)
            rows.append({
                "doi": doi,
                "title": str(work.get("title") or "").strip(),
                "year": work.get("publication_year"),
                "venue": _venue_of(work),
                "pdf_urls": urls,
                "query": query,
                "works_id": str(work.get("id") or ""),
                "cited_by": int(work.get("cited_by_count") or 0),
            })
        time.sleep(0.3)  # 礼貌池节流
    rows.sort(key=lambda r: (not _preferred(r["venue"]), -r["cited_by"]))
    return rows


def _head_is_pdf(content: bytes) -> bool:
    return content[:5] == b"%PDF-"


def _get_with_retry(client: httpx.Client, url: str, params: Optional[Dict[str, Any]] = None,
                    attempts: int = 4) -> httpx.Response:
    """对 429 / 5xx 做指数退避重试（OpenAlex 礼貌池限流时不会直接丢查询）。"""
    last: Optional[Exception] = None
    for num in range(1, attempts + 1):
        try:
            resp = client.get(url, params=params)
        except Exception as exc:  # noqa: BLE001 —— 连接层错误同样重试
            last = exc
            time.sleep(1.5 * num)
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            last = httpx.HTTPStatusError(f"HTTP {resp.status_code}", request=resp.request,
                                         response=resp)
            time.sleep(2.0 * num)
            continue
        resp.raise_for_status()
        return resp
    raise last or RuntimeError("请求失败")


def inspect_pdf(path: Path) -> Dict[str, Any]:
    """用项目已有依赖校验页数与表格数（PyMuPDF / pdfplumber），失败即视为不合格。"""
    try:  # PyMuPDF >= 1.24 推荐 import pymupdf，旧版仍是 fitz
        import pymupdf as fitz
    except ImportError:  # pragma: no cover
        import fitz  # type: ignore[no-redef]

    with fitz.open(str(path)) as doc:
        pages = int(doc.page_count)
    if pages < MIN_PAGES:
        return {"ok": False, "reason": f"页数 {pages} < {MIN_PAGES}", "pages": pages, "tables": 0}

    tables = 0
    try:
        import pdfplumber

        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages[:TABLE_SCAN_PAGES]:
                found = page.extract_tables() or []
                tables += len(found)
    except Exception:  # noqa: BLE001 —— pdfplumber 失败不否定整篇（表格数记 0）
        tables = 0
    return {"ok": True, "pages": pages, "tables": tables}


def fetch_one(client: httpx.Client, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """尝试下载并校验一篇；返回入库信息，不合格返回 None（reason 记录在 row 上）。"""
    for url in row["pdf_urls"][:2]:
        try:
            resp = _get_with_retry(client, url, attempts=2)
            content = resp.content
            if resp.status_code != 200:
                row["reject"] = f"HTTP {resp.status_code}"
                continue
            if not _head_is_pdf(content):
                row["reject"] = "非 PDF（前 5 字节不符）"
                continue
            if not (MIN_BYTES <= len(content) <= MAX_BYTES):
                row["reject"] = f"体积 {len(content)/1024:.0f}KB 越界"
                continue
            TMP_PDF.write_bytes(content)
            info = inspect_pdf(TMP_PDF)
            if not info["ok"]:
                row["reject"] = info["reason"]
                continue
            row.update({"ok": True, "pages": info["pages"], "tables": info["tables"],
                        "size_kb": round(len(content) / 1024, 1), "pdf_url": url})
            return row
        except Exception as exc:  # noqa: BLE001
            row["reject"] = f"{type(exc).__name__}: {str(exc)[:60]}"
            continue
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="抓取评测用 OA 医学论文 PDF")
    parser.add_argument("--target", type=int, default=7, help="目标篇数（6~8）")
    parser.add_argument("--min-tables", type=int, default=1, help="要求最少表格数（0 = 放宽）")
    parser.add_argument("--max-try", type=int, default=26, help="最多尝试下载的候选数")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stale = sorted(OUT_DIR.glob("paper_*.pdf"))
    for old in stale:  # 每次从干净目录开始，保证 manifest 与磁盘严格对应
        old.unlink()
    if stale:
        print(f"      已清理上一轮 {len(stale)} 个旧 PDF")
    if not (150_000 == MIN_BYTES):
        raise SystemExit("常量异常")
    mailto = _mailto()
    print(f"[1/3] OpenAlex 检索（礼貌池邮箱已配置：{mailto[:3]}***@{mailto.split('@')[-1]}）")
    with httpx.Client(timeout=45.0, follow_redirects=True,
                      headers={"User-Agent": "lit-finder-eval/1.0 (research; contact via email)"}) as client:
        candidates = collect_candidates(client, mailto)
        print(f"      候选池：{len(candidates)} 篇有 PDF 链接"
              f"（其中偏好期刊 {sum(1 for c in candidates if _preferred(c['venue']))} 篇）")

        print(f"[2/3] 下载与校验（目标 {args.target} 篇，表格 >= {args.min_tables}）")
        saved: List[Dict[str, Any]] = []
        deferred: List[Dict[str, Any]] = []  # 页数合格但表格数不足，留作后备
        tried = 0
        for row in candidates:
            if len(saved) >= args.target or tried >= args.max_try:
                break
            tried += 1
            result = fetch_one(client, row)
            if result is None:
                print(f"      ✗ {row['doi'][:34]:<34} {row.get('reject','未知原因')}")
                continue
            if result["tables"] < args.min_tables:
                deferred.append(result)
                print(f"      ~ {row['doi'][:34]:<34} 表格 {result['tables']} 张，暂存后备")
                continue
            _commit(result, saved)
            print(f"      ✓ paper_{len(saved):02d} {result['pages']:>3} 页 / "
                  f"{result['tables']:>2} 表 / {result['size_kb']:>6.0f}KB  {result['venue'][:34]}")
            time.sleep(0.4)

        if len(saved) < args.target and deferred:
            print(f"      放宽：用 {min(args.target - len(saved), len(deferred))} 篇 0 表格文献补位")
            for result in deferred[: args.target - len(saved)]:
                _commit(result, saved)
                print(f"      ✓ paper_{len(saved):02d} {result['pages']:>3} 页 / "
                      f"{result['tables']:>2} 表 / {result['size_kb']:>6.0f}KB（补位）")

    if TMP_PDF.exists():
        TMP_PDF.unlink()

    saved.sort(key=lambda r: r["file"])
    MANIFEST.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[3/3] 已写入 {MANIFEST.relative_to(ROOT)}")
    total_kb = sum(r["size_kb"] for r in saved)
    print(f"      共 {len(saved)} 篇 / {total_kb/1024:.1f}MB / "
          f"平均 {sum(r['pages'] for r in saved)/max(len(saved),1):.1f} 页 / "
          f"含表 {sum(1 for r in saved if r['tables'] >= 1)} 篇")
    if len(saved) < 6:
        print("      ⚠️ 不足 6 篇：可重跑（候选池会随 OpenAlex 更新）或加 --min-tables 0")
    return 0 if saved else 1


def _commit(row: Dict[str, Any], saved: List[Dict[str, Any]]) -> None:
    """把临时文件转正为 paper_XX.pdf，并把元数据补齐进 manifest 列表。"""
    name = f"paper_{len(saved) + 1:02d}.pdf"
    target = OUT_DIR / name
    TMP_PDF.replace(target)
    saved.append({
        "file": name,
        "doi": row["doi"],
        "title": row["title"],
        "journal": row["venue"],
        "year": row["year"],
        "pages": row["pages"],
        "tables": row["tables"],
        "size_kb": row["size_kb"],
        "pdf_url": row["pdf_url"],
        "openalex_id": row["works_id"],
        "query": row["query"],
        "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })


if __name__ == "__main__":
    sys.exit(main())
