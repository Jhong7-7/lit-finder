"""v2.3.4：跨检索「文献篮子」—— 数据规范化、双轨批量下载与纯文本产物（无 UI）。

红线：
① 绝不落云端硬盘：`download_basket_to_dir()` 内部强制 `is_cloud_mode()` 拦截；
   云端只走 `build_basket_zip()` 的纯内存 BytesIO 打包；
② 绝不伪造成功：只有响应以 `%PDF-` 开头且未超单篇上限才算下载成功，
   期刊反爬返回的 HTML 登录页一律判失败并写进清单；
③ 绝不泄露密钥：所有产物（ZIP / 清单 / csv / 脚本）只含公开 http(s) 链接与题录元数据；
④ 只读已核验元数据：`normalize_basket_item()` 只搬运行上已有的真实字段，不补造 DOI。
"""

from __future__ import annotations

import asyncio
import csv
import io
import re
import zipfile
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from core.cloud_guard import is_cloud_mode
from core.exporters import format_reference, to_bibtex_aligned, to_ris
from core.storage import make_paper_key

# 云端默认上限（本地轨道放宽）
CLOUD_MAX_PAPERS = 15
CLOUD_MAX_PDF_MB = 15
LOCAL_MAX_PAPERS = 80
LOCAL_MAX_PDF_MB = 50

_MANIFEST_NAME = "下载清单.md"
_ILLEGAL_PATH = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_SPACES = re.compile(r"\s+")
_MAX_TITLE_CHARS = 60


# --------------------------------------------------------------------------- #
# 规范化
# --------------------------------------------------------------------------- #
def _pick(obj: Any, name: str, default: Any = "") -> Any:
    if isinstance(obj, dict):
        value = obj.get(name, default)
    else:
        value = getattr(obj, name, default)
    return default if value is None else value


def _authors_of(obj: Any) -> List[str]:
    raw = _pick(obj, "authors", []) or []
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(";")]
    return [str(a).strip() for a in raw if str(a).strip()]


def _clean_url(value: Any) -> str:
    text = str(value or "").strip()
    return text if text.startswith(("http://", "https://")) else ""


def normalize_basket_item(row_or_dict: Any) -> Dict[str, Any]:
    """行对象 / 字典 → 篮子条目（稳定 paper_key，多入口加入可自动去重）。

    paper_key 复用 `storage.make_paper_key`：有 DOI 用 `doi:`，否则 `title:...|year`，
    两个入口拿到的同一篇文献必然得到同一个键，因此篮子天然去重且保序（dict 有序）。
    """
    item: Dict[str, Any] = {
        "paper_key": str(make_paper_key(row_or_dict) or ""),
        "title": str(_pick(row_or_dict, "title", "") or "").strip(),
        "year": _pick(row_or_dict, "year", None),
        "journal": str(_pick(row_or_dict, "journal", "") or "").strip(),
        "authors": _authors_of(row_or_dict),
        "doi": str(_pick(row_or_dict, "doi", "") or "").strip(),
        "landing_url": _clean_url(_pick(row_or_dict, "landing_url", "")),
        "oa_pdf_url": _clean_url(_pick(row_or_dict, "oa_pdf_url", "")),
        "abstract": str(_pick(row_or_dict, "abstract", "") or "").strip(),
    }
    try:
        item["year"] = int(item["year"]) if item["year"] not in (None, "") else None
    except (TypeError, ValueError):
        item["year"] = None
    if not item["paper_key"] and item["title"]:
        item["paper_key"] = str(make_paper_key({"title": item["title"], "year": item["year"]}))
    if not item["landing_url"] and item["doi"]:
        item["landing_url"] = f"https://doi.org/{item['doi']}"
    return item if item["paper_key"] else {}


def merge_into_basket(basket: Dict[str, Dict[str, Any]], rows: Iterable[Any]) -> int:
    """把多篇行加入篮子（已存在的键不覆盖，返回新增篇数）。"""
    added = 0
    for row in rows:
        item = normalize_basket_item(row)
        if not item:
            continue
        key = item["paper_key"]
        if key in basket:
            continue
        basket[key] = item
        added += 1
    return added


# --------------------------------------------------------------------------- #
# 文件名与纯文本产物
# --------------------------------------------------------------------------- #
def _safe_title(title: Any, limit: int = _MAX_TITLE_CHARS) -> str:
    text = _ILLEGAL_PATH.sub(" ", str(title or ""))
    text = _SPACES.sub(" ", text).strip(" ._-")
    text = text.replace(" ", "_")
    if len(text) > limit:
        text = text[:limit].rstrip("._-")
    return text or "untitled"


def safe_pdf_filename(idx: int, year: Any, title: Any) -> str:
    """`{idx:02d}_{year}_{safe_title}.pdf`：跨平台安全、限长防 Windows 路径超长。"""
    year_text = str(year) if year not in (None, "", 0) else "nd"
    year_text = re.sub(r"[^0-9a-zA-Z]", "", year_text)[:4] or "nd"
    return f"{int(idx):02d}_{year_text}_{_safe_title(title)}.pdf"


def _as_rows(items: Sequence[Dict[str, Any]]) -> List[SimpleNamespace]:
    """篮子条目 → 导出层可直接 getattr 的轻量对象（序号即篮子顺序）。"""
    rows: List[SimpleNamespace] = []
    for position, item in enumerate(items, 1):
        rows.append(SimpleNamespace(
            global_index=position,
            title=item.get("title") or "",
            authors=list(item.get("authors") or []),
            year=item.get("year"),
            journal=item.get("journal") or "",
            doi=item.get("doi") or "",
            landing_url=item.get("landing_url") or "",
            oa_pdf_url=item.get("oa_pdf_url") or "",
            abstract=item.get("abstract") or "",
        ))
    return rows


def build_gbt7714_text(items: Sequence[Dict[str, Any]]) -> str:
    rows = _as_rows(items)
    return "\n".join(format_reference(row, "gbt7714", i) for i, row in enumerate(rows, 1)) + (
        "\n" if rows else "")


def build_apa_text(items: Sequence[Dict[str, Any]]) -> str:
    rows = _as_rows(items)
    return "\n".join(format_reference(row, "apa", i) for i, row in enumerate(rows, 1)) + (
        "\n" if rows else "")


def build_bibtex_text(items: Sequence[Dict[str, Any]]) -> str:
    return to_bibtex_aligned(_as_rows(items), "basket")


def build_ris_text(items: Sequence[Dict[str, Any]]) -> str:
    return to_ris(_as_rows(items))


def build_metadata_csv(items: Sequence[Dict[str, Any]]) -> str:
    """题录 CSV（utf-8-sig 由调用方写盘时加 BOM，Excel 直接认中文）。"""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["序号", "paper_key", "标题", "年份", "期刊", "作者", "DOI",
                     "落地页", "OA PDF", "摘要"])
    for position, item in enumerate(items, 1):
        writer.writerow([
            position,
            item.get("paper_key") or "",
            item.get("title") or "",
            item.get("year") or "",
            item.get("journal") or "",
            "; ".join(item.get("authors") or []),
            item.get("doi") or "",
            item.get("landing_url") or "",
            item.get("oa_pdf_url") or "",
            str(item.get("abstract") or "")[:800],
        ])
    return buf.getvalue()


def build_urls_txt(items: Sequence[Dict[str, Any]]) -> str:
    """`文件名<TAB>URL`：只含公开 http(s)，供本地直下脚本逐行读取。"""
    lines: List[str] = []
    for position, item in enumerate(items, 1):
        url = _clean_url(item.get("oa_pdf_url"))
        if not url:
            continue
        lines.append(f"{safe_pdf_filename(position, item.get('year'), item.get('title'))}\t{url}")
    return "\n".join(lines) + ("\n" if lines else "")


def build_download_manifest(items: Sequence[Dict[str, Any]],
                            results: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
    """`下载清单.md`：逐篇标注 ✅ 已下载 / 🔒 非 OA 需机构权限 / ⚠️ 下载失败或超时。"""
    results = results or {}
    ok = sum(1 for r in results.values() if r.get("status") == "ok")
    no_oa = sum(1 for r in results.values() if r.get("status") == "no_oa")
    failed = sum(1 for r in results.values() if r.get("status") == "failed")
    skipped = sum(1 for r in results.values() if r.get("status") == "skipped")
    lines = [
        "# 文献篮子下载清单", "",
        f"- 共 {len(items)} 篇 ｜ ✅ 已下载 {ok} ｜ 🔒 需机构权限 {no_oa} ｜ "
        f"⚠️ 失败/超时 {failed}" + (f" ｜ ⏭️ 超出批量上限未尝试 {skipped}" if skipped else ""),
        "- 每篇都附真实 DOI / 落地页，可凭机构 VPN 或图书馆权限手动获取全文。",
        "", "| # | 状态 | 年份 | 标题 | 链接 |", "| --- | --- | --- | --- | --- |",
    ]
    for position, item in enumerate(items, 1):
        key = str(item.get("paper_key") or "")
        res = results.get(key) or {}
        status = res.get("status")
        if status == "ok":
            mark = f"✅ 已下载（{int(res.get('bytes') or 0) // 1024} KB）"
        elif status == "no_oa":
            mark = "🔒 非 OA 需机构权限"
        elif status == "skipped":
            mark = "⏭️ 超出批量上限，未尝试"
        elif status == "failed":
            mark = "⚠️ 下载失败或超时" + (f"（{res.get('reason')}）" if res.get("reason") else "")
        else:
            mark = "🔒 未下载" if not item.get("oa_pdf_url") else "—"
        doi = str(item.get("doi") or "")
        landing = str(item.get("landing_url") or "") or (f"https://doi.org/{doi}" if doi else "")
        link = f"[DOI]({landing})" if landing else "—"
        title = str(item.get("title") or "题名不详").replace("|", "／")[:110]
        lines.append(f"| {position} | {mark} | {item.get('year') or '—'} | {title} | {link} |")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 0 流量本地直下包（纯内存，几 KB）
# --------------------------------------------------------------------------- #
_DOWNLOADER_SCRIPT = '''#!/usr/bin/env python3
"""lit-finder 本地直下脚本（纯标准库，无第三方依赖）。

用法：
    1) 把本文件与 urls.txt 放进同一个文件夹（引文与清单同目录即可）；
    2) 有校园网 / 机构 VPN 时直接运行：python download_pdfs.py
    3) 只用本机网络、不想装依赖，也不需要任何 API Key。

行为：逐行读 urls.txt（`文件名<TAB>URL`），并发 4 路下载，校验 %PDF- 文件头，
已存在的同名文件自动跳过；失败的条目打印原因，绝不写半截坏文件。
"""

import concurrent.futures as futures
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URLS = os.path.join(HERE, "urls.txt")
OUT_DIR = os.path.join(HERE, "pdfs")
TIMEOUT = 15
MAX_BYTES = 50 * 1024 * 1024
UA = "Mozilla/5.0 (compatible; lit-finder local downloader)"


def read_targets(path):
    targets = []
    if not os.path.exists(path):
        return targets
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\\n")
            if not line or "\\t" not in line:
                continue
            name, url = line.split("\\t", 1)
            if url.startswith(("http://", "https://")):
                targets.append((name.strip(), url.strip()))
    return targets


def fetch(name, url):
    target = os.path.join(OUT_DIR, name)
    if os.path.exists(target) and os.path.getsize(target) > 1024:
        return "skip", name, "已存在"
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            data = response.read(MAX_BYTES + 1)
    except Exception as exc:  # noqa: BLE001 - 网络问题按失败处理，不中断其它篇
        return "fail", name, "%s: %s" % (type(exc).__name__, exc)
    if len(data) > MAX_BYTES:
        return "fail", name, "超过 50MB 上限"
    if not data.startswith(b"%PDF-"):
        return "fail", name, "响应不是 PDF（可能是登录页/反爬）"
    with open(target, "wb") as handle:
        handle.write(data)
    return "ok", name, "%d KB" % (len(data) // 1024)


def main():
    targets = read_targets(URLS)
    if not targets:
        print("urls.txt 为空或不存在：没有可下载的 OA 全文。")
        return 0
    os.makedirs(OUT_DIR, exist_ok=True)
    stats = {"ok": 0, "skip": 0, "fail": 0}
    with futures.ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(fetch, name, url) for name, url in targets]
        for job in futures.as_completed(jobs):
            status, name, detail = job.result()
            stats[status] = stats.get(status, 0) + 1
            print("[%s] %s  %s" % (status.upper(), name, detail))
    print("完成：成功 %d ｜ 跳过 %d ｜ 失败 %d" % (stats["ok"], stats["skip"], stats["fail"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def build_local_downloader_bundle(items: Sequence[Dict[str, Any]]) -> bytes:
    """云端 0 流量直下包：引文 + 元数据 + urls.txt + 纯标准库 download_pdfs.py。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("references_gbt7714.txt", build_gbt7714_text(items))
        zf.writestr("references_apa.txt", build_apa_text(items))
        zf.writestr("references.bib", build_bibtex_text(items))
        zf.writestr("references.ris", build_ris_text(items))
        zf.writestr("metadata.csv", ("\ufeff" + build_metadata_csv(items)).encode("utf-8"))
        zf.writestr("urls.txt", build_urls_txt(items))
        zf.writestr("download_pdfs.py", _DOWNLOADER_SCRIPT)
        zf.writestr(_MANIFEST_NAME, build_download_manifest(items))
        zf.writestr("README.txt",
                    "1) 打开本文件夹（可放任意位置）；2) 有校园网/机构 VPN 时运行 "
                    "python download_pdfs.py；3) PDF 会落到 pdfs/ 子目录。\n"
                    "脚本只用标准库，不需要安装任何依赖，也不需要任何 API Key。\n")
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# 双轨 PDF 下载
# --------------------------------------------------------------------------- #
async def _fetch_pdf_bytes(client: Any, url: str, *, timeout: float,
                           max_bytes: int) -> Tuple[bytes, str]:
    """流式取 PDF：超上限立刻中断（避免把大文件读进内存）。测试可直接替换本函数。"""
    async with client.stream("GET", url, timeout=timeout, follow_redirects=True) as resp:
        if resp.status_code != 200:
            return b"", f"HTTP {resp.status_code}"
        chunks: List[bytes] = []
        total = 0
        async for chunk in resp.aiter_bytes():
            total += len(chunk)
            if total > max_bytes:
                return b"", f"超过单篇上限 {max_bytes // (1024 * 1024)}MB"
            chunks.append(chunk)
        return b"".join(chunks), ""


def _enrich_missing(items: List[Dict[str, Any]], email: str, timeout: float) -> None:
    """对「缺 oa_pdf_url 但有 DOI」的条目补查一次 OA 链接（失败静默，不改动已有值）。"""
    pending = [it for it in items if not it.get("oa_pdf_url") and it.get("doi")]
    if not pending:
        return
    try:
        from core.retrievers import fetch_paper_resources
        from core.schemas import PaperCandidate

        cands = [PaperCandidate(internal_id=it["paper_key"], title=it.get("title") or "",
                                doi=it.get("doi") or "", year=it.get("year"),
                                journal=it.get("journal") or "",
                                landing_url=it.get("landing_url") or "")
                 for it in pending]
        found = asyncio.run(fetch_paper_resources(cands, email=email, timeout=timeout))
    except Exception:  # noqa: BLE001 - 补查失败不影响主流程
        return
    by_key = {it["paper_key"]: it for it in pending}
    for internal_id, payload in (found or {}).items():
        item = by_key.get(str(internal_id))
        url = _clean_url((payload or {}).get("pdf_url"))
        if item is not None and url and not item.get("oa_pdf_url"):
            item["oa_pdf_url"] = url


def _download_sync(items: Sequence[Dict[str, Any]], *, max_papers: int, max_pdf_mb: int,
                   timeout: float = 15.0, concurrency: int = 4, enrich: bool = False,
                   email: str = "") -> Dict[str, Dict[str, Any]]:
    """并发下载（同步入口）：返回 {paper_key: {status, bytes, data, reason, filename}}。"""
    import httpx

    work: List[Dict[str, Any]] = [dict(it) for it in items]
    if enrich:
        _enrich_missing(work, email, timeout)
    max_bytes = max(1, int(max_pdf_mb)) * 1024 * 1024
    results: Dict[str, Dict[str, Any]] = {}
    planned: List[Tuple[int, Dict[str, Any]]] = []
    for position, item in enumerate(work, 1):
        key = str(item.get("paper_key") or "")
        if not item.get("oa_pdf_url"):
            results[key] = {"status": "no_oa", "bytes": 0, "data": b"", "filename": "",
                            "reason": "无 OA 全文链接"}
            continue
        if len(planned) >= max_papers:
            results[key] = {"status": "skipped", "bytes": 0, "data": b"", "filename": "",
                            "reason": f"超出单批 {max_papers} 篇上限"}
            continue
        planned.append((position, item))
        results[key] = {"status": "failed", "bytes": 0, "data": b"", "filename": "",
                        "reason": "未执行"}

    async def run() -> None:
        semaphore = asyncio.Semaphore(max(1, int(concurrency)))
        async with httpx.AsyncClient(follow_redirects=True, trust_env=True) as client:
            async def one(position: int, item: Dict[str, Any]) -> None:
                key = str(item.get("paper_key") or "")
                url = str(item.get("oa_pdf_url") or "")
                filename = safe_pdf_filename(position, item.get("year"), item.get("title"))
                async with semaphore:
                    try:
                        data, why = await _fetch_pdf_bytes(client, url, timeout=timeout,
                                                           max_bytes=max_bytes)
                    except Exception as exc:  # noqa: BLE001 - 单篇失败不影响其余
                        results[key] = {"status": "failed", "bytes": 0, "data": b"",
                                        "filename": filename,
                                        "reason": f"{type(exc).__name__}"}
                        return
                if not data:
                    results[key] = {"status": "failed", "bytes": 0, "data": b"",
                                    "filename": filename, "reason": why or "空响应"}
                elif not data.startswith(b"%PDF-"):
                    results[key] = {"status": "failed", "bytes": 0, "data": b"",
                                    "filename": filename,
                                    "reason": "响应不是 PDF（疑似反爬登录页）"}
                elif len(data) > max_bytes:
                    results[key] = {"status": "failed", "bytes": 0, "data": b"",
                                    "filename": filename,
                                    "reason": f"超过单篇上限 {max_pdf_mb}MB"}
                else:
                    results[key] = {"status": "ok", "bytes": len(data), "data": data,
                                    "filename": filename, "reason": ""}

            await asyncio.gather(*[one(pos, it) for pos, it in planned])

    asyncio.run(run())
    return results


def summarize_results(results: Dict[str, Dict[str, Any]], total: int) -> Dict[str, Any]:
    ok = [r for r in results.values() if r.get("status") == "ok"]
    return {
        "total": int(total),
        "downloaded": len(ok),
        "no_oa": sum(1 for r in results.values() if r.get("status") == "no_oa"),
        "failed": sum(1 for r in results.values() if r.get("status") == "failed"),
        "skipped": sum(1 for r in results.values() if r.get("status") == "skipped"),
        "bytes": sum(int(r.get("bytes") or 0) for r in ok),
    }


# --------------------------------------------------------------------------- #
# 轨道 A：本地直接落盘（云端硬拦截）
# --------------------------------------------------------------------------- #
def download_basket_to_dir(items: Sequence[Dict[str, Any]], target_dir: Any, *,
                           max_pdf_mb: int = LOCAL_MAX_PDF_MB, max_papers: int = LOCAL_MAX_PAPERS,
                           timeout: float = 15.0, concurrency: int = 4,
                           enrich: bool = False, email: str = "") -> Dict[str, Any]:
    """把 PDF 与引文文件直接写进用户指定的本地目录。

    **云端模式一律拒绝**：服务器磁盘属于所有访客共享资源，绝不能被单个会话写入。
    """
    if is_cloud_mode():
        raise RuntimeError("云端模式禁止写入服务器磁盘：请改用「打包下载 (.zip)」")
    from pathlib import Path

    target = Path(str(target_dir or "")).expanduser()
    if not str(target).strip():
        raise RuntimeError("保存目录为空")
    target.mkdir(parents=True, exist_ok=True)
    pdf_dir = target / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    results = _download_sync(items, max_papers=max_papers, max_pdf_mb=max_pdf_mb,
                             timeout=timeout, concurrency=concurrency, enrich=enrich,
                             email=email)
    written: List[str] = []
    for key, payload in results.items():
        if payload.get("status") != "ok":
            continue
        name = payload.get("filename") or f"{key.replace(':', '_')}.pdf"
        path = pdf_dir / name
        try:
            path.write_bytes(payload.get("data") or b"")
            written.append(str(path))
        except OSError as exc:  # 磁盘满 / 权限不足：降级为失败，不抛给 UI
            payload["status"] = "failed"
            payload["reason"] = f"写盘失败：{type(exc).__name__}"

    text_files = {
        "references_gbt7714.txt": build_gbt7714_text(items),
        "references_apa.txt": build_apa_text(items),
        "references.bib": build_bibtex_text(items),
        "references.ris": build_ris_text(items),
        "metadata.csv": "\ufeff" + build_metadata_csv(items),
        _MANIFEST_NAME: build_download_manifest(items, results),
    }
    for name, text in text_files.items():
        try:
            (target / name).write_text(text, encoding="utf-8")
        except OSError:
            continue

    summary = summarize_results(results, len(items))
    summary.update({"dir": str(target), "pdf_dir": str(pdf_dir), "written": written,
                    "results": results})
    return summary


# --------------------------------------------------------------------------- #
# 轨道 B：纯内存 ZIP（云端/通用）
# --------------------------------------------------------------------------- #
def build_basket_zip(items: Sequence[Dict[str, Any]], *, cloud: bool = True,
                     max_pdf_mb: Optional[int] = None,
                     max_papers: Optional[int] = None, timeout: float = 15.0,
                     concurrency: int = 4, enrich: bool = False,
                     email: str = "") -> Tuple[bytes, Dict[str, Any]]:
    """纯内存打包 ZIP（不落云端硬盘），返回 (zip_bytes, summary)。"""
    limit_papers = int(max_papers if max_papers is not None else
                       (CLOUD_MAX_PAPERS if cloud else LOCAL_MAX_PAPERS))
    limit_mb = int(max_pdf_mb if max_pdf_mb is not None else
                   (CLOUD_MAX_PDF_MB if cloud else LOCAL_MAX_PDF_MB))
    work = [dict(it) for it in items]
    results = _download_sync(work, max_papers=limit_papers, max_pdf_mb=limit_mb,
                             timeout=timeout, concurrency=concurrency, enrich=enrich,
                             email=email)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for payload in results.values():
            if payload.get("status") != "ok":
                continue
            zf.writestr(f"pdfs/{payload.get('filename')}", payload.get("data") or b"")
        zf.writestr("references_gbt7714.txt", build_gbt7714_text(items))
        zf.writestr("references_apa.txt", build_apa_text(items))
        zf.writestr("references.bib", build_bibtex_text(items))
        zf.writestr("references.ris", build_ris_text(items))
        zf.writestr("metadata.csv", ("\ufeff" + build_metadata_csv(items)).encode("utf-8"))
        zf.writestr(_MANIFEST_NAME, build_download_manifest(items, results))
    summary = summarize_results(results, len(items))
    summary.update({"cloud": bool(cloud), "limit_papers": limit_papers,
                    "limit_mb": limit_mb, "zip_bytes": len(buf.getvalue())})
    return buf.getvalue(), summary
