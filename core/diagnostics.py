"""诊断聚合：把召回路由记录、漏斗损耗、LLM 异常收敛成人话摘要与排查建议。

纯逻辑，不依赖 Streamlit，可被 CLI 冒烟测试与单元测试直接调用。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.ranker import LLMError, classify_llm_error


def build_diagnosis(
    bundle: Optional[Any] = None,
    llm_errors: Optional[List[Dict[str, Any]]] = None,
    error: Optional[BaseException] = None,
) -> Dict[str, Any]:
    """汇总一次检索/精排的诊断信息。

    - bundle：retrievers.RetrievalBundle（含 diagnostics / funnel / notes / raw_counts）
    - llm_errors：ranker.fine_rank_incremental(error_log=...) 收集到的失败记录
    - error：整条链路抛出的异常（会先做 LLM 分类）
    """
    routes: List[Dict[str, Any]] = list(getattr(bundle, "diagnostics", None) or [])
    funnel: List[Dict[str, Any]] = list(getattr(bundle, "funnel", None) or [])
    notes: List[str] = list(getattr(bundle, "notes", None) or [])
    counts: Dict[str, int] = dict(getattr(bundle, "raw_counts", None) or {})
    llm_records: List[Dict[str, Any]] = list(llm_errors or [])
    suggestions: List[str] = []

    if error is not None:
        err = error if isinstance(error, LLMError) else classify_llm_error(error)
        status = f"（HTTP {err.http_status}）" if err.http_status else ""
        llm_records.append({"阶段": "检索计划生成", **err.as_dict()})
        return {
            "severity": "error",
            "summary": f"调用失败：{err.label}{status}",
            "suggestions": [err.hint],
            "routes": routes,
            "funnel": funnel,
            "llm": llm_records,
            "notes": notes,
            "counts": counts,
        }

    kept = len(getattr(bundle, "candidates", None) or [])
    raw_total = sum(int(v) for v in counts.values()) if counts else 0

    if kept == 0:
        severity = "error"
        summary = f"本轮召回 0 篇候选（各数据源返回合计 {raw_total} 篇，去重与硬过滤后为 0）。"
    elif llm_records:
        severity = "warning"
        summary = f"召回正常（候选池 {kept} 篇），但有 {len(llm_records)} 个 LLM 精排批次失败，相关条目按 0 分处理。"
    else:
        severity = "info"
        summary = f"召回正常：候选池 {kept} 篇。"

    failed = [r for r in routes if r.get("状态") == "失败"]
    for r in failed:
        suggestions.append(
            f"『{r.get('路由')}』调用失败（HTTP {r.get('HTTP')}：{r.get('错误原因')}），"
            "该路已降级，其余数据源继续；可稍后重试或关闭该数据源。"
        )

    skipped = [r for r in routes if r.get("状态") == "跳过"]
    if skipped:
        labels = "、".join(str(r.get("路由")) for r in skipped)
        suggestions.append(f"以下路由被跳过（不影响其他数据源继续召回）：{labels}。")

    if raw_total == 0 and not failed:
        suggestions.append(
            "所有数据源都返回 0 条：先把检索式改成英文核心关键词（OpenAlex 对中文检索支持有限），"
            "再确认本机网络能访问 api.openalex.org。"
        )

    steps = [s for s in funnel if s.get("步骤") not in ("原始召回", "最终候选池")]
    worst = max(steps, key=lambda s: int(s.get("剔除", 0)), default=None)
    if worst and int(worst.get("剔除", 0)) > 0:
        suggestions.append(
            f"漏斗损耗最大的一步是『{worst.get('步骤')}』：剔除 {worst.get('剔除')} 篇（{worst.get('说明', '')}）。"
        )
        step = str(worst.get("步骤"))
        if step == "无摘要剔除":
            suggestions.append("取消 Step 2 的「必须有摘要」，或换用摘要覆盖率更高的检索式。")
        elif step == "年份范围":
            suggestions.append("放宽 Step 2 的年份上下限（设为 0 即不限）。")
        elif step == "最少被引":
            suggestions.append("把 Step 2 的「最少被引」设为 0。")
        elif step == "语言过滤":
            suggestions.append("清空 Step 2 的「语言」，或只填 ISO-639-1 代码（en / zh）。")
        elif step == "去重合并":
            suggestions.append("去重损耗属于正常现象（多路召回同一批文献），无需处理。")

    if kept == 0 and steps:
        zero_step = next((s for s in steps if int(s.get("剩余", 1)) == 0), None)
        if zero_step is not None:
            suggestions.append(f"候选池在『{zero_step.get('步骤')}』这一步被清空，建议先放宽该条件再重跑。")

    for rec in llm_records:
        hint = rec.get("建议")
        if hint and hint not in suggestions:
            suggestions.append(f"{rec.get('说明', 'LLM 异常')}：{hint}")

    seen: set = set()
    unique_suggestions: List[str] = []
    for item in suggestions:
        if item not in seen:
            seen.add(item)
            unique_suggestions.append(item)

    return {
        "severity": severity,
        "summary": summary,
        "suggestions": unique_suggestions,
        "routes": routes,
        "funnel": funnel,
        "llm": llm_records,
        "notes": notes,
        "counts": counts,
    }


def diagnose_text(diag: Dict[str, Any], secrets: Optional[List[str]] = None) -> str:
    """把诊断字典渲染成可复制的脱敏文本（JSON）。

    `secrets` 由调用方传入（LLM / S2 / **EMBEDDING** 三类 Key 都要给），
    `mask_secrets` 会逐条替换为 `***`，再做正则兜底。
    """
    import json

    from core.retrievers import mask_secrets

    payload = json.dumps(
        {
            "summary": diag.get("summary"),
            "suggestions": diag.get("suggestions"),
            "counts": diag.get("counts"),
            "funnel": diag.get("funnel"),
            "routes": diag.get("routes"),
            "llm": diag.get("llm"),
            "notes": diag.get("notes"),
            "embed": diag.get("embed"),
        },
        ensure_ascii=False,
        indent=2,
    )
    return mask_secrets(payload, secrets or [])
