"""v2.3.4 文献篮子验收：规范化去重 / RIS / 双轨下载 / 本地直下包 / 侧边栏面板。

覆盖：
A. normalize_basket_item 与多入口去重、保序
B. safe_pdf_filename 特殊字符与超长标题
C. to_ris 标准字段
D. build_basket_zip（Mock HTTP）：真实 %PDF- 入包 / 伪装 HTML 拦截 / 超时不崩 /
   云端 15 篇与单篇 15MB 上限
E. download_basket_to_dir：本地落盘成功 + 云端模式硬拦截
F. build_local_downloader_bundle：脚本可编译、无任何 Key
G. AppTest：加篮子 → 计数更新 → 云端不出现本地路径输入框 → 移出与清空
"""

from __future__ import annotations

import io
import os
import sys as _sys
import tempfile
import zipfile
from pathlib import Path as _Path
from typing import Any, Dict, List

ROOT = _Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import sys

from core import basket as bk
from core.exporters import to_ris

RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


# --------------------------------------------------------------------------- #
# A. 规范化与去重
# --------------------------------------------------------------------------- #
print("\n[A] 篮子条目规范化 / 多入口去重")
row_a = {"title": "纳米金刚石活细胞测温", "year": 2020, "journal": "Nature",
         "authors": ["张三", "李四"], "doi": "10.1000/a", "oa_pdf_url": "https://x.org/a.pdf"}
row_a2 = {"title": "纳米金刚石活细胞测温（重复入口）", "year": 2020, "doi": "10.1000/A"}
row_b = {"title": "脓毒症液体复苏", "year": 2021, "journal": "JAMA", "authors": ["王五"],
         "doi": "10.1000/b"}
row_no_doi = {"title": "无 DOI 的会议摘要", "year": 2019}

item_a = bk.normalize_basket_item(row_a)
item_a2 = bk.normalize_basket_item(row_a2)
item_b = bk.normalize_basket_item(row_b)
item_nd = bk.normalize_basket_item(row_no_doi)
check("DOI 规范化为小写 doi: 键", item_a["paper_key"] == "doi:10.1000/a", item_a["paper_key"])
check("同一篇（大小写/副标题差异）得到同一键", item_a["paper_key"] == item_a2["paper_key"],
      f"{item_a['paper_key']} vs {item_a2['paper_key']}")
check("无 DOI 回落 title:...|year 键", item_nd["paper_key"].startswith("title:") and "2019" in item_nd["paper_key"],
      item_nd["paper_key"])
check("缺失 landing_url 用 DOI 补", item_b["landing_url"] == "https://doi.org/10.1000/b",
      item_b["landing_url"])
check("空标题且无 DOI 返回空条目（拒绝入篮）", bk.normalize_basket_item({"title": ""}) == {}, "")

bag: Dict[str, Dict[str, Any]] = {}
added1 = bk.merge_into_basket(bag, [row_a, row_b])
added2 = bk.merge_into_basket(bag, [row_a2, row_no_doi])
check("首次加入 2 篇", added1 == 2, str(added1))
check("重复入口只新增 1 篇（自动去重）", added2 == 1, str(added2))
check("篮子保序：先加的在前面", list(bag.keys())[0] == "doi:10.1000/a", str(list(bag.keys())))

# --------------------------------------------------------------------------- #
# B. 文件名安全
# --------------------------------------------------------------------------- #
print("\n[B] safe_pdf_filename 跨平台安全")
danger = bk.safe_pdf_filename(3, 2021, 'Na/me: "re"<port>?*| 测 温')
check("非法字符全部被替换", not any(ch in danger for ch in '/\\:"<>?*|'), danger)
check("文件名符合 {idx:02d}_{year}_ 前缀", danger.startswith("03_2021_") and danger.endswith(".pdf"), danger)
check("无年份回落到 nd", bk.safe_pdf_filename(1, None, "x").startswith("01_nd_"), "")
long_name = bk.safe_pdf_filename(1, 2020, "很长的标题" * 40)
check("超长标题被截断（防 Windows 路径超长）", len(long_name) <= 80, str(len(long_name)))
check("空标题回落 untitled", "untitled" in bk.safe_pdf_filename(1, 2020, "   "), "")

# --------------------------------------------------------------------------- #
# C. RIS
# --------------------------------------------------------------------------- #
print("\n[C] to_ris 标准字段")
items_c = [bk.normalize_basket_item(row_a), bk.normalize_basket_item(row_b)]


def _as_obj(item: Dict[str, Any]):
    from types import SimpleNamespace
    return SimpleNamespace(**item)


ris = to_ris([_as_obj(i) for i in items_c])
check("含 TY  - JOUR", ris.count("TY  - JOUR") == 2, str(ris.count("TY  - JOUR")))
check("含 TI / AU / PY / JO / DO / UR", all(tag in ris for tag in
      ("TI  - ", "AU  - 张三", "PY  - 2020", "JO  - Nature", "DO  - 10.1000/a",
       "UR  - https://doi.org/10.1000/a")), ris[:120].replace("\r", "\\r"))
check("每条以 ER  -  收尾", ris.count("ER  - ") == 2, str(ris.count("ER  - ")))
check("行尾统一 CRLF（兼容 EndNote）", "\n" not in ris.replace("\r\n", ""), repr(ris[-20:]))
check("空行数正确（两条之间一个空行）", ris.count("\r\n\r\n") == 1, str(ris.count("\r\n\r\n")))

# --------------------------------------------------------------------------- #
# D. 双轨下载（Mock HTTP）
# --------------------------------------------------------------------------- #
print("\n[D] build_basket_zip（Mock HTTP）")
SMALL_PDF = b"%PDF-1.7\nfake pdf body\n%%EOF"


async def fake_fetch(client, url, *, timeout, max_bytes):
    if "good" in url:
        return SMALL_PDF, ""
    if "html" in url:
        return b"<!DOCTYPE html><html>login</html>", ""
    if "huge" in url:
        return b"%PDF-" + b"x" * (16 * 1024 * 1024), ""
    if "boom" in url:
        raise TimeoutError("read timeout")
    return b"", "HTTP 403"


bk._fetch_pdf_bytes = fake_fetch  # type: ignore[assignment]

mix_rows = [
    {"title": "Good One", "year": 2020, "doi": "10.1/good", "oa_pdf_url": "https://x/good.pdf"},
    {"title": "HTML Trap", "year": 2021, "doi": "10.1/html", "oa_pdf_url": "https://x/html.pdf"},
    {"title": "Timeout One", "year": 2019, "doi": "10.1/boom", "oa_pdf_url": "https://x/boom.pdf"},
    {"title": "No OA", "year": 2018, "doi": "10.1/nooa"},
    {"title": "Locked", "year": 2017, "doi": "10.1/locked", "oa_pdf_url": "https://x/forbidden.pdf"},
]
mix_items = [bk.normalize_basket_item(r) for r in mix_rows]
zbytes, summ = bk.build_basket_zip(mix_items, cloud=True)
with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
    names = zf.namelist()
    manifest = zf.read("下载清单.md").decode("utf-8")
    ris_in = zf.read("references.ris").decode("utf-8")
check("真实 %PDF- 入包", any(n.startswith("pdfs/01_2020_") for n in names), str(names[:3]))
check("伪装 HTML 被拦截（不进包）", not any("HTML_Trap" in n for n in names), str(names))
check("超时不崩溃且判失败", summ["failed"] >= 2, str(summ))
check("无 OA 判为需机构权限", summ["no_oa"] == 1, str(summ["no_oa"]))
check("清单标注三种状态", "✅ 已下载" in manifest and "🔒 非 OA" in manifest and "⚠️ 下载失败或超时" in manifest,
      manifest[:120])
check("清单含真实 DOI 链接", "https://doi.org/10.1/good" in manifest, "")
check("ZIP 内含四类引文 + csv", {"references_gbt7714.txt", "references_apa.txt",
                                "references.bib", "references.ris", "metadata.csv"} <= set(names), str(names))
check("ZIP 内 RIS 与篮子一致", ris_in.count("TY  - JOUR") == len(mix_items), "")

# 云端上限：16 篇 → 只下 15，第 16 篇 skipped
many = [bk.normalize_basket_item({"title": f"P{i}", "year": 2020, "doi": f"10.1/p{i}",
                                  "oa_pdf_url": f"https://x/good{i}.pdf"}) for i in range(16)]
zb2, s2 = bk.build_basket_zip(many, cloud=True)
with zipfile.ZipFile(io.BytesIO(zb2)) as zf2:
    pdf_count = len([n for n in zf2.namelist() if n.startswith("pdfs/")])
check("云端单批上限 15 篇生效", pdf_count == 15 and s2["skipped"] == 1, f"{pdf_count}/{s2['skipped']}")

# 单篇 15MB 上限
huge = [bk.normalize_basket_item({"title": "Huge", "year": 2020, "doi": "10.1/huge",
                                  "oa_pdf_url": "https://x/huge.pdf"})]
_, s3 = bk.build_basket_zip(huge, cloud=True)
res_huge = list(s3.get("results", {}).values()) if s3.get("results") else []
check("单篇 15MB 上限生效（超限判失败）", s3["downloaded"] == 0 and s3["failed"] == 1, str(s3["failed"]))

# --------------------------------------------------------------------------- #
# E. 本地落盘 + 云端硬拦截
# --------------------------------------------------------------------------- #
print("\n[E] download_basket_to_dir")
_env_cloud = os.environ.get("LITFINDER_CLOUD_MODE")
os.environ["LITFINDER_CLOUD_MODE"] = "0"
tmpdir = tempfile.mkdtemp(prefix="litfinder_basket_")
local = [bk.normalize_basket_item({"title": "本地落盘", "year": 2020, "doi": "10.1/local",
                                   "oa_pdf_url": "https://x/good-local.pdf"}),
         bk.normalize_basket_item({"title": "无 OA", "year": 2021, "doi": "10.1/local2"})]
summary_dir = bk.download_basket_to_dir(local, tmpdir)
target = _Path(tmpdir)
check("自动创建目录与 pdfs/ 子目录", (target / "pdfs").is_dir(), str(target))
check("PDF 按规范命名落盘", any((target / "pdfs").glob("01_2020_*.pdf")), str(list((target / "pdfs").glob("*"))))
check("引文四件套 + 清单落盘", all((target / n).exists() for n in
      ("references_gbt7714.txt", "references_apa.txt", "references.bib", "references.ris",
       "metadata.csv", "下载清单.md")), str(sorted(p.name for p in target.iterdir())))
check("统计与实际一致", summary_dir["downloaded"] == 1 and summary_dir["no_oa"] == 1, str(summary_dir["downloaded"]))
check("返回真实落盘路径", any(str(target) in p for p in summary_dir["written"]), str(summary_dir["dir"]))

os.environ["LITFINDER_CLOUD_MODE"] = "1"
blocked = False
try:
    bk.download_basket_to_dir(local, tmpdir)
except RuntimeError as exc:
    blocked = "云端" in str(exc)
finally:
    if _env_cloud is None:
        os.environ.pop("LITFINDER_CLOUD_MODE", None)
    else:
        os.environ["LITFINDER_CLOUD_MODE"] = _env_cloud
check("云端模式硬拦截（绝不写服务器磁盘）", blocked, "")

# --------------------------------------------------------------------------- #
# F. 0 流量本地直下包
# --------------------------------------------------------------------------- #
print("\n[F] build_local_downloader_bundle")
bundle = bk.build_local_downloader_bundle(mix_items)
with zipfile.ZipFile(io.BytesIO(bundle)) as zf:
    bundle_names = set(zf.namelist())
    script = zf.read("download_pdfs.py").decode("utf-8")
    urls = zf.read("urls.txt").decode("utf-8")
check("包含引文 / urls / 脚本", {"references.ris", "references.bib", "urls.txt",
                                "download_pdfs.py", "metadata.csv"} <= bundle_names, str(bundle_names))
check("体积足够小（KB 级，云端 0 流量）", len(bundle) < 100 * 1024, str(len(bundle)))
compiled = True
try:
    compile(script, "download_pdfs.py", "exec")
except SyntaxError as exc:  # pragma: no cover - 语法错说明模板坏了
    compiled = False
    print("    脚本语法错误:", exc)
check("download_pdfs.py 可编译", compiled, "")
check("脚本不含任何 API Key", "sk-" not in script and "api_key" not in script.lower(), "")
check("urls.txt 只含 http(s) 且带文件名", all(line.split("\t")[1].startswith("https://")
                                            for line in urls.strip().splitlines()), urls[:80])

# --------------------------------------------------------------------------- #
# G. AppTest：侧边栏篮子面板
# --------------------------------------------------------------------------- #
print("\n[G] AppTest 侧边栏篮子面板")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP_SRC = (ROOT / "app.py").read_text(encoding="utf-8")
import re  # noqa: E402

APP_VERSION = re.search(r'APP_STATE_VERSION = "([^"]+)"', APP_SRC).group(1)
_seed_basket = {it["paper_key"]: it for it in items_c}
_env_cloud2 = os.environ.get("LITFINDER_CLOUD_MODE")
_env_pass = os.environ.pop("OWNER_PASSCODE", None)
try:
    os.environ["LITFINDER_SKIP_DOTENV"] = "1"
    os.environ["LITFINDER_CLOUD_MODE"] = "0"
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.session_state["state_ver"] = APP_VERSION
    at.session_state["paper_basket"] = dict(_seed_basket)
    at.run()
    check("篮子面板 0 异常", not at.exception, str(at.exception))
    labels = [str(e.label) for e in at.expander]
    check("侧边栏显示动态篇数", any("文献篮子（2 篇）" in lab for lab in labels), str(labels))
    check("本地模式提供保存目录输入框", any(k.key == "basket_dir" for k in at.text_input), "")
    check("本地模式提供落盘按钮", any(b.key == "btn_basket_dir" for b in at.button), "")
    check("引文代码块已渲染", any("[1]" in str(c.value) for c in at.code), "")

    rm_buttons = [b for b in at.button if str(b.key or "").startswith("bk_rm_")]
    check("每篇一个移出按钮", len(rm_buttons) == 2, str(len(rm_buttons)))
    rm_buttons[0].click().run()
    check("移出后篮子剩 1 篇", len(at.session_state["paper_basket"]) == 1,
          str(list(at.session_state["paper_basket"].keys())))
    at.button(key="btn_basket_clear").click().run()
    check("清空篮子生效", at.session_state["paper_basket"] == {}, str(at.session_state["paper_basket"]))
    check("清空后标题回到 0 篇", any("文献篮子（0 篇）" in str(e.label) for e in at.expander), "")

    # 云端模式：不渲染本地路径输入框，提供两个打包按钮
    os.environ["LITFINDER_CLOUD_MODE"] = "1"
    at2 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at2.session_state["state_ver"] = APP_VERSION
    at2.session_state["paper_basket"] = dict(_seed_basket)
    at2.run()
    check("云端模式 0 异常", not at2.exception, str(at2.exception))
    check("云端模式不渲染本地路径输入框", not any(k.key == "basket_dir" for k in at2.text_input), "")
    keys2 = [b.key for b in at2.button]
    check("云端模式提供全文 ZIP 与直下包按钮",
          "btn_basket_zip" in keys2 and "btn_basket_bundle" in keys2, str(keys2))
    check("云端模式提示不写服务器磁盘",
          any("不写入服务器磁盘" in str(c.value) for c in at2.caption), "")

    # ---- 主界面加篮子：大纲 Step 3 每节「全部加入」→ 侧边栏计数同步 ----
    from core.schemas import OutlineSection, SectionPaperRow, TopicOutlinePlan

    _plan = TopicOutlinePlan(topic="篮子测试主题", split_by_outline=True, sections=[
        OutlineSection(section_id="S1", title="第一节", target_count=2)])
    _rows = [
        SectionPaperRow(internal_id="b1", title="Basket Paper One", year=2020,
                        doi="10.1/bk1", landing_url="https://doi.org/10.1/bk1",
                        global_index=1, section_id="S1", cited_by_count=10),
        SectionPaperRow(internal_id="b2", title="Basket Paper Two", year=2021,
                        doi="10.1/bk2", landing_url="https://doi.org/10.1/bk2",
                        global_index=2, section_id="S1", cited_by_count=5),
    ]
    os.environ["LITFINDER_CLOUD_MODE"] = "0"
    at3 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at3.session_state["state_ver"] = APP_VERSION
    at3.session_state["mode"] = "outline"
    at3.session_state["stage"] = 3
    at3.session_state["outline_plan"] = _plan
    at3.session_state["outline_rows"] = _rows
    at3.session_state["outline_draft"] = [{"section_id": "S1", "title": "第一节",
                                           "writing_points": "", "lit_preference": "balanced",
                                           "keywords": "", "hyde_anchor_text": "",
                                           "target_count": 2}]
    at3.run()
    check("大纲 Step 3 渲染 0 异常", not at3.exception, str(at3.exception))
    check("每节提供「全部加入篮子」按钮",
          any(str(b.key or "").startswith("bk_add_sec_") for b in at3.button),
          str([b.key for b in at3.button if str(b.key or "").startswith("bk_add")]))
    at3.button(key="bk_add_sec_S1").click().run()
    check("点击后篮子收到本节 2 篇", len(at3.session_state["paper_basket"]) == 2,
          str(list(at3.session_state["paper_basket"].keys())))
    check("侧边栏计数同步为 2 篇",
          any("文献篮子（2 篇）" in str(e.label) for e in at3.expander),
          str([e.label for e in at3.expander]))
    check("重复点击不会重复入篮（去重）",
          (at3.button(key="bk_add_sec_S1").click().run(), len(at3.session_state["paper_basket"]))[1] == 2,
          str(len(at3.session_state["paper_basket"])))
finally:
    if _env_cloud2 is None:
        os.environ.pop("LITFINDER_CLOUD_MODE", None)
    else:
        os.environ["LITFINDER_CLOUD_MODE"] = _env_cloud2
    if _env_pass is not None:
        os.environ["OWNER_PASSCODE"] = _env_pass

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
