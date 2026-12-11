"""对外出口 2：MCP 工具壳（stdio）。

五个工具与 FastAPI 端点一一对应，内部直接调用 `api_server.run_seed_search` /
`run_outline_search` / `graph_snowball`，所以网页、HTTP、MCP 三条入口共用同一条链路。

兼容性说明
----------
官方 `mcp` 包在 2.x 把 `FastMCP` 重命名为 `MCPServer`（路径也变成
`mcp.server.mcpserver`），1.x 则是 `mcp.server.fastmcp.FastMCP`。这里做自适应导入，
两种版本都能跑；启动方式统一为 stdio：

    python mcp_server.py

在 Claude Desktop / 其它 MCP 客户端里的配置片段：

    {
      "mcpServers": {
        "lit-finder": {
          "command": "D:/litfinder/.venv/Scripts/python.exe",
          "args": ["D:/litfinder/mcp_server.py"]
        }
      }
    }
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE = Path(__file__).resolve().parent.parent  # 仓库根（脚本已移入 scripts/）
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 同级 api_server

try:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP  # type: ignore

    MCP_FLAVOR = "1.x(FastMCP)"
except (ImportError, ModuleNotFoundError):  # mcp 2.x：FastMCP 已更名为 MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP  # type: ignore

    MCP_FLAVOR = "2.x(MCPServer)"

import api_server as api  # noqa: E402
from core.config_manager import format_diff  # noqa: E402

server = FastMCP("lit-finder")

_FIELD_HINT = (
    "可调字段：top_n(5-50)、target_per_section(1-15)、openalex_per_page(10-100)、"
    "enable_s2、enable_pubmed、rocchio_pos_weight(0.1-1.5)、rocchio_neg_weight(0.0-1.0)、"
    "extract_columns、add_extract_columns、remove_extract_columns、year_min、year_max、"
    "language(ISO-639-1)、require_abstract。越界会被自动钳位并返回 warnings。"
)


def _dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


@server.tool()
async def get_config() -> str:
    """读取当前检索配置与各字段的安全边界。"""
    config = api.manager.config
    return _dumps(
        {
            "config": config.model_dump(),
            "summary": config.summary_line(),
            "bounds": api.describe_bounds(),
            "undo_depth": api.manager.undo_depth(),
            "hint": _FIELD_HINT,
        }
    )


@server.tool()
async def update_config(
    patch: Optional[Dict[str, Any]] = None, instruction: Optional[str] = None
) -> str:
    """修改配置。`patch` 是精确字段补丁；`instruction` 是自然语言（如「精排上限改20，关掉S2」）。

    两者二选一；越界值自动钳位，返回变更摘要与 warnings。
    """
    if patch is None and not (instruction or "").strip():
        return _dumps({"ok": False, "error": "请提供 patch 或 instruction 之一"})
    if patch is not None:
        config, diff, warnings = api.manager.apply_patch(patch)
        source = "patch"
        notes: List[str] = []
    else:
        cfg = api.read_env()
        patch_obj, notes, source = await api.nl_to_config_patch(
            str(instruction), api.manager.config, llm=api.make_llm(cfg)
        )
        config, diff, warnings = api.manager.apply_patch(patch_obj)
    return _dumps(
        {
            "ok": bool(diff),
            "source": source,
            "config": config.model_dump(),
            "diff": diff,
            "summary": format_diff(diff),
            "warnings": list(warnings) + list(notes),
        }
    )


@server.tool()
async def search_by_seed(
    seed_doi: str = "",
    seed_title: str = "",
    requirement: str = "",
    query: str = "",
    keywords: Optional[List[str]] = None,
    reference_directions: Optional[List[str]] = None,
    top_n: Optional[int] = None,
) -> str:
    """以文找文：按种子 DOI/标题（或检索式）召回并结构化精排，返回真实链接与诊断摘要。"""
    payload = api.SeedSearchRequest(
        seed_doi=seed_doi,
        seed_title=seed_title,
        requirement=requirement,
        query=query,
        keywords=list(keywords or []),
        reference_directions=list(reference_directions or []),
        top_n=top_n,
    )
    return _dumps(await api.run_seed_search(payload))


@server.tool()
async def search_by_outline(
    topic: str,
    paper_type: str = "学术综述",
    split_by_outline: bool = True,
    target_per_section: Optional[int] = None,
    sections: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """主题/大纲驱动分区配文献：返回大纲、按节配好的真实文献与 GB/T 7714 / APA 引文。"""
    payload = api.OutlineSearchRequest(
        topic=topic,
        paper_type=paper_type,
        split_by_outline=split_by_outline,
        target_per_section=target_per_section,
        sections=sections,
    )
    return _dumps(await api.run_outline_search(payload))


@server.tool()
async def snowball_citations(
    dois: Optional[List[str]] = None,
    seeds: Optional[List[Dict[str, Any]]] = None,
    max_backward: int = 15,
    max_forward: int = 15,
    recent_years: int = 3,
) -> str:
    """零 LLM 引文滚雪球：后向共被引经典 + 前向最新施引，返回真实链接与诊断摘要。

    `dois` 给 DOI 列表，或 `seeds` 给 [{doi|title|oa_id}] 列表（两者可混用，超 10 篇自动截断）。
    全链路 0 次大模型调用，纯 OpenAlex 免费接口 + 本地图谱边缓存。
    """
    try:
        payload = api.SnowballRequest(
            dois=list(dois or []), seeds=list(seeds or []),
            max_backward=max_backward, max_forward=max_forward, recent_years=recent_years,
        )
        return _dumps(await api.graph_snowball(payload))
    except Exception as exc:  # noqa: BLE001 - MCP 侧返回结构化错误而不是抛栈
        detail = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc}"
        return _dumps({"ok": False, "error": str(detail)})


@server.tool()
async def extract_fulltext_evidence(
    paper_keys: Optional[List[str]] = None,
    dois: Optional[List[str]] = None,
    columns: Optional[List[str]] = None,
    queries: Optional[List[str]] = None,
) -> str:
    """全文深度抽表：每条结论都带可回查 SQLite 原文的坐标（p4#2 / T1 / abstract#1）。

    PDF 解析与证据路由在本地完成（0 次模型调用），只有最后一跳抽表按需调用 1 次。
    `paper_keys` 形如 doi:10.1038/xxx；也可直接给 `dois`。单批最多 5 篇。
    """
    try:
        payload = api.FulltextExtractRequest(
            paper_keys=list(paper_keys or []), dois=list(dois or []),
            columns=list(columns or []), queries=list(queries or []),
        )
        return _dumps(await api.fulltext_extract(payload))
    except Exception as exc:  # noqa: BLE001 - MCP 侧返回结构化错误而不是抛栈
        detail = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc}"
        return _dumps({"ok": False, "error": str(detail)})


@server.tool()
async def analyze_conflicts(
    paper_keys: Optional[List[str]] = None,
    dois: Optional[List[str]] = None,
    papers: Optional[List[Dict[str, Any]]] = None,
    topic: str = "",
) -> str:
    """学术共识/冲突雷达：≤8 篇 × ≤150 词证据合并为 1 次模型调用。

    模型只输出局部编号 1..N，标题 / 年份 / DOI 由代码回填，越界编号直接过滤；
    同输入二次调用命中本地缓存（0 Token）。返回共识点、冲突归因、研究空白与 .md 报告。
    """
    try:
        payload = api.AnalyzeConflictsRequest(
            paper_keys=list(paper_keys or []), dois=list(dois or []),
            papers=[dict(p) for p in (papers or [])], topic=topic)
        return _dumps(await api.analyze_conflicts(payload))
    except Exception as exc:  # noqa: BLE001 - MCP 侧返回结构化错误而不是抛栈
        detail = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc}"
        return _dumps({"ok": False, "error": str(detail)})


@server.tool()
async def check_draft_citations(
    draft_text: str,
    paper_keys: Optional[List[str]] = None,
    dois: Optional[List[str]] = None,
    papers: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """草稿引文体检：核查 `[1]` `[2]` 是否张冠李戴。

    越界编号（如 [99]）由代码 0 Token 判「越界引用」；合法引用按篇取精准证据后合并为 1 次核验，
    模型给的坐标一律回查 SQLite：查不到即作废，查得到则回填真实原文原句、页码与 DOI。
    `paper_keys` / `papers` 的顺序即草稿里的 [1]..[N]。
    """
    try:
        payload = api.FactCheckRequest(
            draft_text=draft_text, paper_keys=list(paper_keys or []), dois=list(dois or []),
            papers=[dict(p) for p in (papers or [])])
        return _dumps(await api.analyze_factcheck(payload))
    except Exception as exc:  # noqa: BLE001 - MCP 侧返回结构化错误而不是抛栈
        detail = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc}"
        return _dumps({"ok": False, "error": str(detail)})


@server.tool()
async def lookup_paper(
    query: str = "",
    queries: Optional[List[str]] = None,
    limit: int = 5,
    force_online: bool = False,
) -> str:
    """精准查单篇（v1.6.1）：DOI / `https://doi.org/…` / PMID / 论文标题直查，严格 0 次 LLM 调用。

    本地库命中直接返回；未命中并发查 OpenAlex + PubMed，标题按归一化相似度打分
    （≥0.85 精确匹配，0.60~0.85 高相似，<0.60 醒目提示请核对），命中自动沉淀入本地库。
    传 `queries`（最多 5 条）走批量，`query` 单条。
    """
    try:
        payload = api.LookupRequest(
            query=query, queries=[str(q) for q in (queries or [])],
            limit=max(1, min(int(limit), 10)), force_online=bool(force_online))
        return _dumps(await api.search_lookup(payload))
    except Exception as exc:  # noqa: BLE001 - MCP 侧返回结构化错误而不是抛栈
        detail = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc}"
        return _dumps({"ok": False, "error": str(detail)})


def main() -> None:
    transport = os.getenv("LITFINDER_MCP_TRANSPORT", "stdio").strip() or "stdio"
    print(f"[lit-finder] MCP {MCP_FLAVOR}，transport={transport}", file=sys.stderr)
    try:
        server.run(transport=transport)
    except TypeError:  # 某些版本 run() 不接受 transport 关键字
        server.run()


if __name__ == "__main__":
    main()
