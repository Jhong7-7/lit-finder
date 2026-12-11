"""定向修复的验证脚本（不启动浏览器，纯 AppTest + 纯逻辑断言）。

覆盖：
1. 空候选池边界：不渲染 st.data_editor、给出友好提示、诊断面板可展开。
2. language="English" 归一化为 en（模型层 + OpenAlex filter + UI 提示）。
3. 单路接口 400 / 超时：诊断面板出现路由明细与排查建议。
4. LLM 字段校验失败：诊断面板出现具体字段名与原始输出片段。

用法：cd <仓库根目录> && ./.venv/Scripts/python.exe tests/check_fixes.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

ROOT = _Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from core.diagnostics import build_diagnosis, diagnose_text
from core.ranker import LLMError, LLMClient, classify_llm_error
from core.retrievers import Diagnostics, _oa_filter, dedupe_and_filter
from core.schemas import EvaluationBatch, PaperCandidate, ResultRow, SearchPlan, normalize_language

RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(("  PASS " if ok else "  FAIL ") + name + (f"  [{detail}]" if detail else ""))


def make_row(rid: str = "C0001", score: float = 8.0) -> ResultRow:
    return ResultRow(
        internal_id=rid,
        title="Test paper",
        year=2020,
        journal="J",
        authors=["A"],
        source="openalex",
        doi="10.1000/x",
        landing_url="https://doi.org/10.1000/x",
        relevance_score=score,
        relevance_reason="ok",
        extracted={"研究方法": "摘要未提及"},
    )


def new_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()


def texts(elements) -> str:
    return "\n".join(str(getattr(e, "value", "")) for e in elements)


def tables(at) -> str:
    """把界面上所有表格拼成 CSV 文本（str(df) 会截断列，不能直接比对）。"""
    chunks = []
    for frame in at.get("dataframe"):
        value = frame.value
        try:
            chunks.append(value.to_csv(index=False))
        except Exception:  # noqa: BLE001 - 非 DataFrame 时退回字符串
            chunks.append(str(value))
    return "\n".join(chunks)


# --------------------------------------------------------------------------- #
# 0. 纯逻辑：语言归一化 / 漏斗 / LLM 异常分类
# --------------------------------------------------------------------------- #
print("[0] 纯逻辑")

check("English -> en", normalize_language("English") == "en")
check("英文 -> en", normalize_language("英文") == "en")
check("Chinese -> zh", normalize_language("中文") == "zh")
check("未知写法 -> None", normalize_language("Klingon") is None)
check("SearchPlan 清洗 language", SearchPlan(query="q", hard_filters={"language": "English"}).hard_filters.get("language") == "en")
check("OpenAlex filter 用 en", _oa_filter({"language": "English"}) == "language:en")
check("未知语言不下发 filter", _oa_filter({"language": "Klingon"}) == "")

raw = [PaperCandidate(title=f"p{i}", abstract="", year=2020, language="en") for i in range(5)]
kept, stats = dedupe_and_filter(raw, {"require_abstract": True})
steps = {row["步骤"]: row for row in stats["funnel"]}
check("漏斗记录无摘要剔除", steps.get("无摘要剔除", {}).get("剔除") == 5)
check("漏斗记录最终候选池", steps.get("最终候选池", {}).get("剩余") == 0)

class _Resp:
    status_code = 401
    text = '{"error":"invalid api key"}'

class _FakeAuth(Exception):
    status_code = 401
    response = _Resp()

check("401 -> auth", classify_llm_error(_FakeAuth("bad")).kind == "auth")
check("超时 -> timeout", classify_llm_error(TimeoutError("t")).kind == "timeout")

fake_resp = SimpleNamespace(
    choices=[SimpleNamespace(message=SimpleNamespace(content='{"evaluations":[{"internal_id":"C0001"}]}'))]
)
try:
    LLMClient._parse_response(fake_resp, EvaluationBatch, 1)
    check("缺字段应抛错", False)
except LLMError as exc:
    check("缺字段 -> schema", exc.kind == "schema")
    check("报出具体字段名", any("relevance_score" in f for f in exc.fields), str(exc.fields))

fake_bad_json = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="not json"))])
try:
    LLMClient._parse_response(fake_bad_json, EvaluationBatch, 1)
    check("非法 JSON 应抛错", False)
except LLMError as exc:
    check("非法 JSON -> json", exc.kind == "json")
    check("保留原始输出片段", "not json" in exc.raw_excerpt)

# --------------------------------------------------------------------------- #
# 1. 空候选池边界
# --------------------------------------------------------------------------- #
print("[1] 空候选池边界")

empty_bundle = SimpleNamespace(
    candidates=[],
    raw_counts={"OpenAlex 关键词": 0, "Semantic Scholar 相似推荐": 0},
    diagnostics=[],
    funnel=[
        {"步骤": "原始召回", "剩余": 0, "剔除": 0, "说明": "各数据源返回合计（未去重）"},
        {"步骤": "最终候选池", "剩余": 0, "剔除": 0, "说明": ""},
    ],
    notes=["未提供种子 DOI / 标题"],
)
at = new_app()
at.session_state["stage"] = 3
at.session_state["plan"] = SearchPlan(query="q", extraction_columns=["研究方法"])
at.session_state["bundle"] = empty_bundle
at.session_state["ranking"] = SimpleNamespace()
at.session_state["rows"] = []
at.session_state["last_counts"] = {"OpenAlex 关键词": 0}
at.session_state["cols_area"] = "研究方法"
at.session_state["submitted_req"] = "x"
at.session_state["diag"] = build_diagnosis(bundle=empty_bundle)
at.run()

check("0 异常", len(at.exception) == 0, "; ".join(e.message[:120] for e in at.exception))
frames_empty = tables(at)
# 1.65 的 AppTest 把 data_editor 归到 dataframe 类型；用列名区分“结果表”与“诊断表”
check("未渲染结果表", "internal_id" not in frames_empty)
check("未渲染导出按钮", len(at.get("download_button")) == 0)
check("未渲染纠偏按钮", "应用 👍/👎 纠偏重排" not in [b.label for b in at.button])
check("给出友好提示", "跳过了结果表渲染" in texts(at.info))
check("诊断面板可展开", any("查看精准诊断详情" in str(getattr(e, "label", "")) for e in at.get("expander")))
check("空态只给一句人话摘要", len(at.error) == 1)

# --------------------------------------------------------------------------- #
# 1b. 有数据但被相关度过滤到 0 篇（原崩溃路径）
# --------------------------------------------------------------------------- #
print("[1b] 过滤到 0 篇")

one_bundle_b = SimpleNamespace(
    candidates=[PaperCandidate(internal_id="C0001", title="T", abstract="a", source="openalex", landing_url="https://doi.org/10.1000/x")],
    raw_counts={"OpenAlex 关键词": 1},
    diagnostics=[],
    funnel=[],
    notes=[],
)
at = new_app()
at.session_state["stage"] = 3
at.session_state["plan"] = SearchPlan(query="q", extraction_columns=["研究方法"])
at.session_state["bundle"] = one_bundle_b
at.session_state["ranking"] = SimpleNamespace()
at.session_state["rows"] = [make_row(score=8.0)]
at.session_state["last_counts"] = {"OpenAlex 关键词": 1}
at.session_state["cols_area"] = "研究方法"
at.session_state["submitted_req"] = "x"
at.session_state["diag"] = build_diagnosis(bundle=one_bundle_b)
at.run()
at.slider(key="min_score").set_value(10.0).run()

check("过滤到 0 篇不崩溃", len(at.exception) == 0, "; ".join(e.message[:120] for e in at.exception))
check("提示把过滤调回 0", "0 篇可展示" in texts(at.warning))
check("过滤态未渲染结果表", "internal_id" not in tables(at))

# --------------------------------------------------------------------------- #
# 2. language="English" 归一化（UI 层）
# --------------------------------------------------------------------------- #
print("[2] 语言归一化 UI")

at = new_app()
at.session_state["stage"] = 2
at.session_state["plan"] = SearchPlan(query="q", hard_filters={"language": "English"}, extraction_columns=["研究方法"])
at.session_state["cols_area"] = "研究方法"
at.session_state["submitted_req"] = "x"
at.run()
check("plan 内已是 en", at.session_state["plan"].hard_filters.get("language") == "en")
# P4 之后：LLM 给的语言不再预填进输入框（避免静默砍掉中文文献），只作「未生效」提示
check(
    "输入框默认留空（语言建议仅作提示）",
    at.text_input(key="f_lang").value == "" and "未生效" in texts(at.caption),
    repr(at.text_input(key="f_lang").value),
)

at.text_input(key="f_lang").set_value("English").run()
check("手输 English 仍提示 en", "ISO-639-1：`en`" in texts(at.caption), texts(at.caption)[:160])
check("未触发异常", len(at.exception) == 0)

# --------------------------------------------------------------------------- #
# 3. 单路 400 / 超时 的诊断面板
# --------------------------------------------------------------------------- #
print("[3] 接口失败诊断")

broken_bundle = SimpleNamespace(
    candidates=[],
    raw_counts={"OpenAlex 关键词": 0, "Semantic Scholar 相似推荐": 0, "PubMed": 0},
    diagnostics=[
        {
            "路由": "OpenAlex 关键词",
            "route": "openalex_keyword",
            "状态": "失败",
            "HTTP": 400,
            "耗时(ms)": 132,
            "返回条数": 0,
            "请求次数": 1,
            "请求参数": {"search": "live cell thermometry", "mailto": "***"},
            "错误类型": "HTTPStatusError",
            "错误原因": "HTTP 400 Invalid filter: language:English key sk-abcdef123456",
            "备注": "",
        },
        {
            "路由": "Semantic Scholar 相似推荐",
            "route": "s2_recommendations",
            "状态": "失败",
            "HTTP": "-",
            "耗时(ms)": 15004,
            "返回条数": 0,
            "请求次数": 1,
            "请求参数": {"limit": 10},
            "错误类型": "ReadTimeout",
            "错误原因": "请求超时",
            "备注": "",
        },
    ],
    funnel=[
        {"步骤": "原始召回", "剩余": 12, "剔除": 0, "说明": "各数据源返回合计（未去重）"},
        {"步骤": "去重合并", "剩余": 10, "剔除": 2, "说明": "DOI 命中合并 1 次"},
        {"步骤": "无摘要剔除", "剩余": 0, "剔除": 10, "说明": "关闭该条件可显著增加召回"},
        {"步骤": "最终候选池", "剩余": 0, "剔除": 0, "说明": ""},
    ],
    notes=["有 2 路接口失败，已降级使用其余数据源继续检索。"],
)
at = new_app()
at.session_state["stage"] = 3
at.session_state["plan"] = SearchPlan(query="q", extraction_columns=["研究方法"])
at.session_state["bundle"] = broken_bundle
at.session_state["ranking"] = SimpleNamespace()
at.session_state["rows"] = []
at.session_state["last_counts"] = dict(broken_bundle.raw_counts)
at.session_state["cols_area"] = "研究方法"
at.session_state["submitted_req"] = "x"
at.session_state["diag"] = build_diagnosis(bundle=broken_bundle)
at.run()

body = texts(at.markdown) + texts(at.warning) + texts(at.error)
check("0 异常", len(at.exception) == 0)
check("摘要说明 0 篇", "本轮召回 0 篇" in texts(at.error))
check("提示 HTTP 400 路由", "HTTP 400" in body)
check("提示请求超时", "请求超时" in body)
check("指出清空候选池的那一步", "无摘要剔除" in body and "被清空" in body)
frames = tables(at)
check("漏斗表含剔除数", "无摘要剔除" in frames and "剔除" in frames)
check("接口状态表含路由", "openalex_keyword" in frames)
code_text = texts(at.get("code"))
check("诊断 JSON 已脱敏", "sk-***" in code_text and "sk-abcdef123456" not in code_text)
check("诊断 JSON 可解析", json.loads(code_text[code_text.find("{"):]) is not None if "{" in code_text else False)

# --------------------------------------------------------------------------- #
# 4. LLM 字段校验失败诊断
# --------------------------------------------------------------------------- #
print("[4] LLM 校验失败诊断")

one_bundle = SimpleNamespace(
    candidates=[PaperCandidate(internal_id="C0001", title="T", abstract="a", source="openalex", landing_url="https://doi.org/10.1000/x")],
    raw_counts={"OpenAlex 关键词": 1},
    diagnostics=[{"路由": "OpenAlex 关键词", "状态": "成功", "HTTP": 200, "耗时(ms)": 90, "返回条数": 1}],
    funnel=[
        {"步骤": "原始召回", "剩余": 1, "剔除": 0, "说明": ""},
        {"步骤": "最终候选池", "剩余": 1, "剔除": 0, "说明": ""},
    ],
    notes=[],
)
llm_errors = [
    {
        "阶段": "LLM 精排",
        "批次": ["C0001"],
        "类型": "schema",
        "说明": "输出未通过 Pydantic 字段校验",
        "HTTP": "-",
        "尝试次数": 3,
        "涉及字段": "evaluations.0.relevance_score",
        "原始输出片段": '{"evaluations":[{"internal_id":"C0001"}]}',
        "建议": "模型输出字段不合规（常见于 internal_id 被改写）；已带上错误信息重试。",
    }
]
at = new_app()
at.session_state["stage"] = 3
at.session_state["plan"] = SearchPlan(query="q", extraction_columns=["研究方法"])
at.session_state["bundle"] = one_bundle
at.session_state["ranking"] = SimpleNamespace()
at.session_state["rows"] = [make_row()]
at.session_state["last_counts"] = {"OpenAlex 关键词": 1}
at.session_state["cols_area"] = "研究方法"
at.session_state["submitted_req"] = "x"
at.session_state["diag"] = build_diagnosis(bundle=one_bundle, llm_errors=llm_errors)
at.run()

check("0 异常", len(at.exception) == 0, "; ".join(e.message[:160] for e in at.exception))
check("顶部提示精排失败", "LLM 精排批次失败" in texts(at.warning))
frames4 = tables(at)
check("诊断表含具体字段名", "relevance_score" in frames4)
check("诊断表含原始输出片段", "evaluations" in frames4)
check("结果表仍正常渲染", "internal_id" in frames4)
check("导出按钮仍在", len(at.get("download_button")) == 2)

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
raise SystemExit(1 if failed else 0)
