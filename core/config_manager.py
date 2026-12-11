"""统一配置中心：把散落在 UI / 检索 / 排序里的可调系数收拢成一个对象。

设计要点
--------
1. `EngineConfig` 自带硬边界：无论来自 UI、FastAPI、MCP 还是 LLM 的建议值，
   只要越界就在字段校验层被钳位，绝不让 `top_n=999` 这类值传到召回层。
2. `apply_patch` 只改「调用方显式给出的字段」，其余保持原值；钳位过程记录
   `warnings`，返回 `(new_config, diff, warnings)`，供 UI / API 展示人话摘要。
3. `nl_to_config_patch` 把自然语言压成增量补丁：优先走 DeepSeek `json_object`
   结构化输出；离线 / LLM 失败时用确定性正则兜底（覆盖常见指令）。
4. 本模块不依赖 Streamlit，也不依赖网络：离线即可构造、钳位、撤销。

安全红线：配置里只有系数与开关，不含任何 URL / DOI / 密钥；发给 LLM 的载荷
也只有字段名与当前数值，从结构上避免把真实地址带进模型。
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.schemas import PERSPECTIVES, normalize_language

logger = logging.getLogger("lit-finder.config")

# --------------------------------------------------------------------------- #
# 安全边界
# --------------------------------------------------------------------------- #
# 默认抽取列 = 现有「通用科研」预设，保持与 v1.2 界面一致（不因配置化而变窄）
DEFAULT_EXTRACT_COLUMNS: List[str] = list(PERSPECTIVES["general"].extraction_columns)

INT_BOUNDS: Dict[str, Tuple[int, int]] = {
    "top_n": (5, 50),
    "target_per_section": (1, 15),
    "openalex_per_page": (10, 100),
}
FLOAT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "rocchio_pos_weight": (0.1, 1.5),
    "rocchio_neg_weight": (0.0, 1.0),
}
YEAR_BOUNDS: Tuple[int, int] = (1900, 2030)
COLUMN_BOUNDS: Tuple[int, int] = (1, 15)

# 供 GET /config 与侧边栏展示的字段说明（单一来源，避免文档与实现漂移）
FIELD_BOUNDS: Dict[str, Dict[str, Any]] = {
    "top_n": {
        "label": "精排上限 Top N",
        "type": "int",
        "min": INT_BOUNDS["top_n"][0],
        "max": INT_BOUNDS["top_n"][1],
        "desc": "进入结构化表格的文献条数上限",
    },
    "target_per_section": {
        "label": "每节目标文献数",
        "type": "int",
        "min": INT_BOUNDS["target_per_section"][0],
        "max": INT_BOUNDS["target_per_section"][1],
        "desc": "主题模式下每一节期望配到的文献篇数",
    },
    "openalex_per_page": {
        "label": "OpenAlex 单页条数",
        "type": "int",
        "min": INT_BOUNDS["openalex_per_page"][0],
        "max": INT_BOUNDS["openalex_per_page"][1],
        "desc": "OpenAlex 单次请求 per-page（总数上限不变，必要时自动翻页）",
    },
    "enable_s2": {"label": "Semantic Scholar", "type": "bool", "desc": "相似推荐 / 关键词召回"},
    "enable_pubmed": {"label": "PubMed", "type": "bool", "desc": "生物医学补充召回"},
    "rocchio_pos_weight": {
        "label": "Rocchio 正权重",
        "type": "float",
        "min": FLOAT_BOUNDS["rocchio_pos_weight"][0],
        "max": FLOAT_BOUNDS["rocchio_pos_weight"][1],
        "desc": "👍 文献在纠偏重排中的加成权重",
    },
    "rocchio_neg_weight": {
        "label": "Rocchio 负权重",
        "type": "float",
        "min": FLOAT_BOUNDS["rocchio_neg_weight"][0],
        "max": FLOAT_BOUNDS["rocchio_neg_weight"][1],
        "desc": "👎 文献在纠偏重排中的扣减权重",
    },
    "extract_columns": {
        "label": "抽取列",
        "type": "list",
        "min_items": COLUMN_BOUNDS[0],
        "max_items": COLUMN_BOUNDS[1],
        "desc": "LLM 逐篇抽取的列名；增删不触发学术 API 重查",
    },
    "year_min": {
        "label": "年份下限",
        "type": "int?",
        "min": YEAR_BOUNDS[0],
        "max": YEAR_BOUNDS[1],
        "desc": "null = 不限",
    },
    "year_max": {
        "label": "年份上限",
        "type": "int?",
        "min": YEAR_BOUNDS[0],
        "max": YEAR_BOUNDS[1],
        "desc": "null = 不限",
    },
    "language": {"label": "语言过滤", "type": "str?", "desc": "ISO-639-1 两字母代码，null = 不限"},
    "require_abstract": {"label": "必须有摘要", "type": "bool", "desc": "无摘要文献直接剔除"},
    "embedding_model": {
        "label": "Embedding 模型",
        "type": "str",
        "desc": "留空 = 本地哈希向量；填入 OpenAI 兼容模型名则走 /v1/embeddings 并缓存向量",
    },
}

# 配置字段全量清单（LLM 只能在这份白名单里改）
PATCHABLE_FIELDS: List[str] = list(FIELD_BOUNDS.keys())
# 敏感字段：**不**进 AI 调参白名单，只允许 .env 或精确 PATCH /config（防提示词注入 SSRF）
SENSITIVE_PATCH_FIELDS: Tuple[str, ...] = ("embedding_api_base",)
# diff 展示范围 = 可调参数 + 敏感字段（精确 PATCH 改完也要能看到变更）
DIFF_FIELDS: List[str] = PATCHABLE_FIELDS + list(SENSITIVE_PATCH_FIELDS)
LIST_OP_FIELDS: List[str] = ["add_extract_columns", "remove_extract_columns"]


# --------------------------------------------------------------------------- #
# 归一化小工具
# --------------------------------------------------------------------------- #
def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    try:
        number = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _clamp_float(value: Any, low: float, high: float, default: float) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "on", "是", "开", "开启", "启用"}:
        return True
    if text in {"false", "0", "no", "n", "off", "否", "关", "关闭", "禁用"}:
        return False
    return default


def _clean_api_base(value: Any) -> str:
    """Embedding 服务地址归一：只接受 http(s)://，去掉末尾斜杠；非法值归一为空串。"""
    text = str(value or "").strip().rstrip("/")
    if not text:
        return ""
    return text if re.match(r"^https?://[^\s]+$", text, re.I) else ""


def _clamp_year(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"none", "null", "none", "不限", "全部", "-"}:
            return None
    try:
        number = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return max(YEAR_BOUNDS[0], min(YEAR_BOUNDS[1], number))


def _clean_columns(value: Any, fallback: Sequence[str] = ()) -> List[str]:
    """列名清洗：去空白、去重、保序、截断到安全长度。"""
    if value is None:
        raw_list: List[Any] = []
    elif isinstance(value, str):
        raw_list = re.split(r"[\n,，、;；]+", value)
    elif isinstance(value, (list, tuple, set)):
        raw_list = list(value)
    else:
        raw_list = [value]
    out: List[str] = []
    for item in raw_list:
        text = str(item or "").strip()
        if text and text not in out:
            out.append(text)
    out = out[: COLUMN_BOUNDS[1]]
    if not out:
        # 空列表不合法：回落默认列（保持完整预设，而不是只留一列）
        fallback_cols = [str(c).strip() for c in (fallback or DEFAULT_EXTRACT_COLUMNS)]
        out = [c for c in fallback_cols if c][: COLUMN_BOUNDS[1]] or ["研究方法"]
    return out


# --------------------------------------------------------------------------- #
# EngineConfig
# --------------------------------------------------------------------------- #
class EngineConfig(BaseModel):
    """全部可调系数的单一数据源。字段级钳位 = 最后一道防线。"""

    model_config = ConfigDict(validate_assignment=True, extra="ignore")

    top_n: int = 10
    target_per_section: int = 5
    openalex_per_page: int = 30
    enable_s2: bool = True
    enable_pubmed: bool = True
    rocchio_pos_weight: float = 0.75
    rocchio_neg_weight: float = 0.25
    extract_columns: List[str] = Field(default_factory=lambda: list(DEFAULT_EXTRACT_COLUMNS))
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    language: Optional[str] = None
    require_abstract: bool = True
    # 语义向量（v1.6.1）：模型名非空且存在可用 Key 时走远程 /embeddings，否则本地哈希
    embedding_model: str = ""
    # 地址只允许 .env / 精确 PATCH 修改；绝不由自然语言补丁写入（防 SSRF）
    embedding_api_base: str = ""

    @field_validator("embedding_model", mode="before")
    @classmethod
    def _v_embed_model(cls, v: Any) -> str:
        return str(v or "").strip()[:120]

    @field_validator("embedding_api_base", mode="before")
    @classmethod
    def _v_embed_base(cls, v: Any) -> str:
        return _clean_api_base(v)

    # ---- 字段级钳位（mode="before"：任何来源的值都先夹到边界内） ---- #
    @field_validator("top_n", mode="before")
    @classmethod
    def _v_top_n(cls, v: Any) -> int:
        return _clamp_int(v, *INT_BOUNDS["top_n"], 10)

    @field_validator("target_per_section", mode="before")
    @classmethod
    def _v_target(cls, v: Any) -> int:
        return _clamp_int(v, *INT_BOUNDS["target_per_section"], 5)

    @field_validator("openalex_per_page", mode="before")
    @classmethod
    def _v_per_page(cls, v: Any) -> int:
        return _clamp_int(v, *INT_BOUNDS["openalex_per_page"], 30)

    @field_validator("rocchio_pos_weight", mode="before")
    @classmethod
    def _v_pos_w(cls, v: Any) -> float:
        return _clamp_float(v, *FLOAT_BOUNDS["rocchio_pos_weight"], 0.75)

    @field_validator("rocchio_neg_weight", mode="before")
    @classmethod
    def _v_neg_w(cls, v: Any) -> float:
        return _clamp_float(v, *FLOAT_BOUNDS["rocchio_neg_weight"], 0.25)

    @field_validator("enable_s2", "enable_pubmed", "require_abstract", mode="before")
    @classmethod
    def _v_bool(cls, v: Any) -> bool:
        return _as_bool(v, True)

    @field_validator("extract_columns", mode="before")
    @classmethod
    def _v_columns(cls, v: Any) -> List[str]:
        return _clean_columns(v)

    @field_validator("year_min", "year_max", mode="before")
    @classmethod
    def _v_year(cls, v: Any) -> Optional[int]:
        return _clamp_year(v)

    @field_validator("language", mode="before")
    @classmethod
    def _v_language(cls, v: Any) -> Optional[str]:
        return normalize_language(v)

    # ---- 派生视图 ---- #
    def hard_filters(self) -> Dict[str, object]:
        """转成召回层认识的 filters 字典（只带真正启用的条件）。"""
        filters: Dict[str, object] = {"require_abstract": bool(self.require_abstract)}
        if self.year_min:
            filters["year_min"] = int(self.year_min)
        if self.year_max:
            filters["year_max"] = int(self.year_max)
        if self.language:
            filters["language"] = self.language
        return filters

    def effective_columns(self, override: Optional[Sequence[str]] = None) -> List[str]:
        """抽取列：显式覆盖 > 配置值（都为空则回落默认列）。"""
        if override:
            cleaned = _clean_columns(override)
            if cleaned:
                return cleaned
        return list(self.extract_columns or DEFAULT_EXTRACT_COLUMNS)

    def summary_line(self) -> str:
        """一行式人话摘要（侧边栏 / 日志用）。"""
        years = "不限"
        if self.year_min or self.year_max:
            years = f"{self.year_min or '不限'}–{self.year_max or '不限'}"
        sources = "OpenAlex"
        if self.enable_s2:
            sources += " + S2"
        if self.enable_pubmed:
            sources += " + PubMed"
        return (
            f"TopN {self.top_n} · 每节 {self.target_per_section} 篇 · 单页 {self.openalex_per_page} 条 · "
            f"{sources} · 年份 {years} · 语言 {self.language or '不限'} · "
            f"摘要{'必需' if self.require_abstract else '可选'} · 抽取列 {len(self.extract_columns)} 个"
        )


class ConfigPatch(BaseModel):
    """增量补丁：只有调用方显式给出的字段会生效（其余保持原值）。

    `year_min` / `year_max` / `language` 允许显式传 null 表示「清除该条件」，
    因此这里用 `model_fields_set` 判断「有没有提过」，而不是判断「是不是 None」。
    """

    model_config = ConfigDict(extra="ignore")

    top_n: Optional[int] = None
    target_per_section: Optional[int] = None
    openalex_per_page: Optional[int] = None
    enable_s2: Optional[bool] = None
    enable_pubmed: Optional[bool] = None
    rocchio_pos_weight: Optional[float] = None
    rocchio_neg_weight: Optional[float] = None
    extract_columns: Optional[List[str]] = None
    add_extract_columns: Optional[List[str]] = None
    remove_extract_columns: Optional[List[str]] = None
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    language: Optional[str] = None
    require_abstract: Optional[bool] = None


# --------------------------------------------------------------------------- #
# apply_patch：安全钳位 + 变更摘要 + 警告
# --------------------------------------------------------------------------- #
def _fmt(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, list):
        return "[" + ", ".join(str(v) for v in value) + "]"
    return str(value)


def _fmt_diff_item(item: Dict[str, Any]) -> str:
    """单个字段的变更描述；列表字段用「+新增 / -删除」压缩，避免摘要过长。"""
    field = item["field"]
    before, after = item.get("before"), item.get("after")
    if isinstance(before, list) or isinstance(after, list):
        b_list, a_list = list(before or []), list(after or [])
        added = [x for x in a_list if x not in b_list]
        removed = [x for x in b_list if x not in a_list]
        if not added and not removed:
            return f"{field}: {len(b_list)} → {len(a_list)}"
        parts: List[str] = []
        if added:
            parts.append("+" + "、".join(str(x) for x in added))
        if removed:
            parts.append("-" + "、".join(str(x) for x in removed))
        return f"{field}: {len(b_list)} → {len(a_list)} 个（" + "，".join(parts) + "）"
    return f"{field}: {_fmt(before)} → {_fmt(after)}"


def format_diff(diff: Sequence[Dict[str, Any]]) -> str:
    """`top_n: 10 → 20 | enable_s2: True → False`（列表字段压缩为增删摘要）"""
    return " | ".join(_fmt_diff_item(item) for item in diff)


def _patch_raw(patch: Any) -> Dict[str, Any]:
    """把补丁统一成「字段 -> 原始值」的字典，且只保留显式给出的字段。"""
    if isinstance(patch, ConfigPatch):
        return {k: getattr(patch, k) for k in patch.model_fields_set}
    if isinstance(patch, EngineConfig):
        return patch.model_dump()
    if isinstance(patch, dict):
        return dict(patch)
    raise TypeError(f"不支持的补丁类型：{type(patch).__name__}")


def _check_int(field: str, raw: Any, warnings: List[str]) -> Optional[int]:
    """整数字段：非数字记警告并返回 None（= 不改），越界在构造时钳位。"""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    try:
        return int(float(str(raw).strip()))
    except (TypeError, ValueError):
        warnings.append(f"{field} 收到非数字值 {raw!r}，已忽略该项")
        return None


def apply_patch(
    current: EngineConfig, patch: Any, allow_sensitive: bool = False
) -> Tuple[EngineConfig, List[Dict[str, Any]], List[str]]:
    """把补丁安全地合进当前配置。

    `allow_sensitive=True` 只应由「精确 PATCH /config」传入：自然语言补丁与
    Streamlit 侧边栏一律走默认 False，`embedding_api_base` 会被拦下并记 warning。
    """
    raw = _patch_raw(patch)
    warnings: List[str] = []
    data: Dict[str, Any] = current.model_dump()

    # ---- 1) 整数字段：显式检查越界，钳位并留痕 ---- #
    for field, (low, high) in INT_BOUNDS.items():
        if field not in raw:
            continue
        value = _check_int(field, raw.pop(field), warnings)
        if value is None:
            continue
        if value < low or value > high:
            clamped = max(low, min(high, value))
            warnings.append(f"{field}={value} 超出安全范围 {low}~{high}，已钳位为 {clamped}")
            value = clamped
        data[field] = value

    # ---- 2) 浮点字段 ---- #
    for field, (low, high) in FLOAT_BOUNDS.items():
        if field not in raw:
            continue
        value = raw.pop(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        try:
            number = float(str(value).strip())
        except (TypeError, ValueError):
            warnings.append(f"{field} 收到非数字值 {value!r}，已忽略该项")
            continue
        if number < low or number > high:
            clamped = max(low, min(high, number))
            warnings.append(f"{field}={number:g} 超出安全范围 {low:g}~{high:g}，已钳位为 {clamped:g}")
            number = clamped
        data[field] = number

    # ---- 3) 布尔字段 ---- #
    for field in ("enable_s2", "enable_pubmed", "require_abstract"):
        if field not in raw:
            continue
        value = raw.pop(field)
        if isinstance(value, bool):
            data[field] = value
        elif value is None:
            continue
        else:
            text = str(value).strip().lower()
            parsed = _as_bool(text, data.get(field, True))
            if text not in {
                "true", "false", "1", "0", "yes", "no", "y", "n", "on", "off",
                "是", "否", "开", "关", "开启", "关闭", "启用", "禁用",
            }:
                warnings.append(f"{field} 无法识别布尔值 {value!r}，已忽略该项")
                continue
            data[field] = parsed

    # ---- 4) 抽取列：整体替换 / 增列 / 删列 ---- #
    columns = list(data.get("extract_columns") or DEFAULT_EXTRACT_COLUMNS)
    touched_columns = False
    if "extract_columns" in raw:
        value = raw.pop("extract_columns")
        if value is not None:
            cleaned = _clean_columns(value, fallback=columns)
            data["extract_columns"] = cleaned[: COLUMN_BOUNDS[1]]
            columns = list(data["extract_columns"])
            touched_columns = True
    if "add_extract_columns" in raw:
        value = raw.pop("add_extract_columns")
        to_add = _clean_columns(value, fallback=[]) if value else []
        # 只取纯新增项，避免把 fallback 默认列当成「要加的列」
        fresh = [c for c in to_add if c not in columns]
        if fresh:
            overflow = len(columns) + len(fresh) - COLUMN_BOUNDS[1]
            if overflow > 0:
                warnings.append(
                    f"抽取列最多 {COLUMN_BOUNDS[1]} 个，本次丢弃末尾 {overflow} 个新增项"
                )
                fresh = fresh[: max(0, len(fresh) - overflow)]
            columns.extend(fresh)
            touched_columns = True
    if "remove_extract_columns" in raw:
        value = raw.pop("remove_extract_columns")
        to_rm = [str(v).strip() for v in (value or []) if str(v or "").strip()]
        for name in to_rm:
            if name in columns:
                if len(columns) <= COLUMN_BOUNDS[0]:
                    warnings.append(f"抽取列至少要保留 {COLUMN_BOUNDS[0]} 个，无法删除「{name}」")
                    continue
                columns.remove(name)
                touched_columns = True
            else:
                warnings.append(f"抽取列里没有「{name}」，已跳过删除")
    if touched_columns:
        data["extract_columns"] = columns

    # ---- 5) 年份 / 语言 ---- #
    for field in ("year_min", "year_max"):
        if field not in raw:
            continue
        value = raw.pop(field)
        parsed = _clamp_year(value)
        if value is not None and parsed is None and str(value).strip().lower() not in {
            "", "none", "null", "不限", "全部", "-",
        }:
            warnings.append(f"{field}={value!r} 不是有效年份，已清除该条件")
        elif parsed is not None and isinstance(value, (int, float, str)):
            try:
                number = int(float(str(value).strip()))
            except (TypeError, ValueError):
                number = parsed
            if number < YEAR_BOUNDS[0] or number > YEAR_BOUNDS[1]:
                warnings.append(
                    f"{field}={number} 超出可选年份 {YEAR_BOUNDS[0]}~{YEAR_BOUNDS[1]}，已钳位为 {parsed}"
                )
        data[field] = parsed

    if "language" in raw:
        value = raw.pop("language")
        parsed_lang = normalize_language(value)
        if value not in (None, "") and parsed_lang is None:
            warnings.append(f"无法识别语言 {value!r}，已清除语言过滤（可填 en / zh / ja …）")
        data["language"] = parsed_lang

    # ---- 6) 敏感字段：只允许精确 PATCH；地址必须 http(s):// ---- #
    for field in SENSITIVE_PATCH_FIELDS:
        if field not in raw:
            continue
        value = raw.pop(field)
        if not allow_sensitive:
            warnings.append(
                f"{field} 不允许通过 AI 调参或侧边栏修改（防提示词注入引发 SSRF）；"
                f"请改用 .env 或精确 PATCH /config")
            continue
        cleaned = _clean_api_base(value)
        if str(value or "").strip() and not cleaned:
            warnings.append(f"{field}={value!r} 不是合法的 http(s):// 地址，已忽略该项")
            continue
        data[field] = cleaned

    # 年份区间顺序保护
    if data.get("year_min") and data.get("year_max") and int(data["year_min"]) > int(data["year_max"]):
        low, high = int(data["year_max"]), int(data["year_min"])
        data["year_min"], data["year_max"] = low, high
        warnings.append(f"年份区间颠倒（{high}–{low}），已自动调整为 {low}–{high}")

    # 未识别字段
    leftovers = [k for k in raw if k not in LIST_OP_FIELDS]
    if leftovers:
        warnings.append("以下字段不参与配置，已忽略：" + "、".join(sorted(leftovers)))

    new_config = EngineConfig(**data)

    diff: List[Dict[str, Any]] = []
    before = current.model_dump()
    after = new_config.model_dump()
    for field in DIFF_FIELDS:
        if before.get(field) != after.get(field):
            diff.append({"field": field, "before": before.get(field), "after": after.get(field)})
    return new_config, diff, warnings


# --------------------------------------------------------------------------- #
# ConfigManager：当前配置 + 撤销栈 + 可选落盘
# --------------------------------------------------------------------------- #
class ConfigManager:
    """轻量配置持有者。`persist_path` 非空时把非敏感配置同步到本地 JSON。"""

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        persist_path: Optional[Path | str] = None,
        max_undo: int = 20,
    ) -> None:
        self._persist_path = Path(persist_path) if persist_path else None
        self._max_undo = max(1, int(max_undo))
        self._undo: List[Dict[str, Any]] = []
        self._config = config or self._load() or EngineConfig()

    # ---- 读 ---- #
    @property
    def config(self) -> EngineConfig:
        return self._config

    def snapshot(self) -> Dict[str, Any]:
        return self._config.model_dump()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def undo_depth(self) -> int:
        return len(self._undo)

    # ---- 写 ---- #
    def apply_patch(self, patch: Any, allow_sensitive: bool = False
                    ) -> Tuple[EngineConfig, List[Dict[str, Any]], List[str]]:
        new_config, diff, warnings = apply_patch(
            self._config, patch, allow_sensitive=allow_sensitive)
        if diff:
            self._push_undo(self._config)
            self._config = new_config
            self._save()
        return self._config, diff, warnings

    async def apply_instruction(self, instruction: str, llm: Any = None) -> Dict[str, Any]:
        """自然语言 → 补丁 → 应用。返回可直接展示的结果字典。"""
        patch, notes, source = await nl_to_config_patch(instruction, self._config, llm=llm)
        config, diff, warnings = self.apply_patch(patch)
        return {
            "ok": bool(diff),
            "source": source,
            "config": config.model_dump(),
            "diff": diff,
            "summary": format_diff(diff),
            "warnings": list(warnings) + list(notes),
        }

    def apply_instruction_sync(self, instruction: str, llm: Any = None) -> Dict[str, Any]:
        """Streamlit 侧同步入口（内部跑一次事件循环）。"""
        import asyncio

        from core.ranker import LLMError  # 局部导入：避免配置模块强依赖 LLM 模块

        try:
            return asyncio.run(self.apply_instruction(instruction, llm=llm))
        except LLMError as exc:  # pragma: no cover - LLM 异常已在 nl_to_config_patch 内兜底
            logger.warning("AI 调参失败：%s", exc)
            return {
                "ok": False,
                "source": "error",
                "config": self._config.model_dump(),
                "diff": [],
                "summary": "",
                "warnings": [f"AI 调参失败：{exc}"],
            }

    def undo(self) -> Tuple[EngineConfig, List[Dict[str, Any]], List[str]]:
        """回退上一次生效的修改；撤销栈为空时原样返回并给出提示。"""
        if not self._undo:
            return self._config, [], ["没有可撤销的修改（撤销栈为空）"]
        before = self._config.model_dump()
        self._config = EngineConfig(**self._undo.pop())
        self._save()
        after = self._config.model_dump()
        diff = [
            {"field": f, "before": before.get(f), "after": after.get(f)}
            for f in DIFF_FIELDS
            if before.get(f) != after.get(f)
        ]
        warnings = [] if diff else ["撤销后配置与当前一致"]
        return self._config, diff, warnings

    def reset(self) -> EngineConfig:
        self._push_undo(self._config)
        self._config = EngineConfig()
        self._save()
        return self._config

    def seed(self, patch: Any) -> EngineConfig:
        """初始化播种：应用补丁但不入撤销栈（此时还没有「上一次」可回退）。"""
        new_config, _diff, _warnings = apply_patch(self._config, patch)
        self._config = new_config
        self._save()
        return self._config

    # ---- 内部 ---- #
    def _push_undo(self, config: EngineConfig) -> None:
        self._undo.append(config.model_dump())
        if len(self._undo) > self._max_undo:
            self._undo = self._undo[-self._max_undo :]

    def _load(self) -> Optional[EngineConfig]:
        if not self._persist_path or not self._persist_path.exists():
            return None
        try:
            payload = json.loads(self._persist_path.read_text(encoding="utf-8"))
            body = payload.get("config", payload) if isinstance(payload, dict) else payload
            return EngineConfig(**body)
        except (OSError, ValueError, TypeError) as exc:  # 损坏文件不能让页面红屏
            logger.warning("读取 %s 失败，改用默认配置：%s", self._persist_path, exc)
            return None

    def _save(self) -> None:
        if not self._persist_path:
            return
        try:  # v2.0：云端模式配置只留内存，绝不写 engine_config.json（防跨访客串配置）
            from core.cloud_guard import is_cloud_mode

            if is_cloud_mode():
                logger.info("云端模式：配置仅保留在内存，不写 %s", self._persist_path)
                return
        except ImportError:
            pass
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"version": 1, "config": self._config.model_dump()}
            self._persist_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError as exc:  # 只读目录 / 权限问题：降级为纯内存
            logger.warning("写入 %s 失败（配置仅保留在内存）：%s", self._persist_path, exc)


# --------------------------------------------------------------------------- #
# 自然语言 -> 增量补丁
# --------------------------------------------------------------------------- #
NL_SYSTEM = """你是检索配置改写器。用户用中文描述想要的调整，你只输出「需要变更的字段」。

可用字段（只能从这里选，不得发明新字段）：
top_n(int 5-50)、target_per_section(int 1-15)、openalex_per_page(int 10-100)、
enable_s2(bool)、enable_pubmed(bool)、rocchio_pos_weight(float 0.1-1.5)、
rocchio_neg_weight(float 0.0-1.0)、extract_columns(list)、
add_extract_columns(list)、remove_extract_columns(list)、
year_min(int 1900-2030 或 null)、year_max(int 1900-2030 或 null)、
language(string，ISO-639-1 两字母，或 null)、require_abstract(bool)。

规则：
1. 只输出确实要变的字段；没提到的字段不要出现（不要输出完整配置）。
2. 「加一列 XX」→ add_extract_columns；「删掉 XX 列」→ remove_extract_columns；
   整体替换才用 extract_columns。
3. 「不限年份 / 清空语言」→ year_min/year_max/language 显式输出 null。
4. 严禁输出 URL、DOI、文件名、密钥等任何非配置内容。
5. 只输出一个 JSON 对象，不要 markdown 代码块，不要解释文字。
"""


_PATCH_FIELDS_HINT = [
    "top_n", "target_per_section", "openalex_per_page", "enable_s2", "enable_pubmed",
    "rocchio_pos_weight", "rocchio_neg_weight", "extract_columns",
    "add_extract_columns", "remove_extract_columns", "year_min", "year_max",
    "language", "require_abstract",
]


def _nl_payload(instruction: str, current: EngineConfig) -> str:
    """发给 LLM 的载荷：只有字段名与当前数值，不含任何地址/密钥。"""
    return json.dumps(
        {
            "instruction": str(instruction or "").strip(),
            "current_config": current.model_dump(),
            "allowed_fields": _PATCH_FIELDS_HINT,
        },
        ensure_ascii=False,
    )


# ---- 离线正则兜底：覆盖 top_n / 每节篇数 / 开关 / 年份 / 语言 / 列增删 ---- #
_CN_NUM = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _num(text: str) -> Optional[int]:
    text = str(text or "").strip()
    if text.isdigit():
        return int(text)
    if text in _CN_NUM:
        return _CN_NUM[text]
    return None


_OFF = r"(?:关掉|关闭|关|禁用|不要|去掉|剔除|停用|取消|别用)"
_ON = r"(?:开启|打开|启用|加上|加上|开|用上|恢复)"


def regex_config_patch(instruction: str, current: EngineConfig) -> Tuple[ConfigPatch, List[str]]:
    """确定性兜底解析。返回 `(patch, notes)`，notes 说明识别到了哪些意图。"""
    text = str(instruction or "").strip()
    notes: List[str] = []
    patch: Dict[str, Any] = {}
    if not text:
        return ConfigPatch(), ["指令为空，未做任何修改"]

    lowered = text.lower()

    # top_n
    for pattern in (
        r"(?:精排上限|精排条数|精排数量|top\s*n|topn|精排)\s*(?:改|调|设|设为|改成|调整为|到|为|至)?\s*(\d{1,3})",
        r"(\d{1,3})\s*(?:条|篇)\s*(?:精排|进表|入表)",
    ):
        match = re.search(pattern, lowered)
        if match:
            value = _num(match.group(1))
            if value is not None:
                patch["top_n"] = value
                notes.append(f"识别：精排上限 → {value}")
            break

    # 每节目标数
    match = re.search(
        r"每节(?:目标|配|要|需要)?\s*(?:文献|论文|篇)?\s*(?:数|数量|篇数)?\s*(?:改|调|设|设为|改成|调整为|到|为|至)?\s*(\d{1,3}|[一二两三四五六七八九十])",
        text,
    )
    if match:
        value = _num(match.group(1))
        if value is not None:
            patch["target_per_section"] = value
            notes.append(f"识别：每节目标数 → {value}")

    # OpenAlex 单页条数
    match = re.search(
        r"(?:每页|单页|per[-\s]?page)\s*(?:改|调|设|设为|改成|到|为)?\s*(\d{1,3})", lowered
    )
    if match:
        value = _num(match.group(1))
        if value is not None:
            patch["openalex_per_page"] = value
            notes.append(f"识别：OpenAlex 单页条数 → {value}")

    # S2 / PubMed 开关
    s2_alias = r"(?:s2|semantic\s*scholar|语义学者)"
    if re.search(_OFF + r"[^，,。;；]{0,6}" + s2_alias, lowered):
        patch["enable_s2"] = False
        notes.append("识别：关闭 Semantic Scholar")
    elif re.search(_ON + r"[^，,。;；]{0,6}" + s2_alias, lowered):
        patch["enable_s2"] = True
        notes.append("识别：开启 Semantic Scholar")
    elif re.search(s2_alias + r"[^，,。;；]{0,6}" + _OFF, lowered):
        patch["enable_s2"] = False
        notes.append("识别：关闭 Semantic Scholar")

    pubmed_alias = r"(?:pubmed|pub\s*med|医学文献库)"
    if re.search(_OFF + r"[^，,。;；]{0,6}" + pubmed_alias, lowered):
        patch["enable_pubmed"] = False
        notes.append("识别：关闭 PubMed")
    elif re.search(_ON + r"[^，,。;；]{0,6}" + pubmed_alias, lowered):
        patch["enable_pubmed"] = True
        notes.append("识别：开启 PubMed")

    # 必须有摘要
    if re.search(r"(?:不要|不用|取消|允许)(?:必须)?(?:有|要求)?摘要|摘要(?:可以|能)?为空", text):
        patch["require_abstract"] = False
        notes.append("识别：允许无摘要")
    elif re.search(r"(?:必须|只保留|仅保留)(?:有)?摘要", text):
        patch["require_abstract"] = True
        notes.append("识别：必须有摘要")

    # 年份区间
    match = re.search(r"(\d{4})\s*(?:年)?\s*[-~—到至]\s*(\d{4})\s*(?:年)?", text)
    if match:
        start, end = int(match.group(1)), int(match.group(2))
        patch["year_min"], patch["year_max"] = start, end
        notes.append(f"识别：年份区间 → {start}–{end}")
    else:
        match = re.search(r"(\d{4})\s*(?:年)?\s*(?:以后|之后|起|开始|以来)", text)
        if match:
            patch["year_min"] = int(match.group(1))
            notes.append(f"识别：年份下限 → {match.group(1)}")
        match = re.search(r"(?:不早于|晚于|从)\s*(\d{4})", text)
        if match and "year_min" not in patch:
            patch["year_min"] = int(match.group(1))
            notes.append(f"识别：年份下限 → {match.group(1)}")
        match = re.search(r"(\d{4})\s*(?:年)?\s*(?:以前|之前|截止|为止)", text)
        if match:
            patch["year_max"] = int(match.group(1))
            notes.append(f"识别：年份上限 → {match.group(1)}")
        match = re.search(r"(?:近|最近)\s*(\d{1,2}|[一二三四五六七八九十])\s*年", text)
        if match:
            span = _num(match.group(1)) or 5
            patch["year_min"] = max(YEAR_BOUNDS[0], date.today().year - span)
            notes.append(f"识别：近 {span} 年 → 下限 {patch['year_min']}")
    if re.search(r"(?:年份|时间|年限)[^，,。;；]{0,4}(?:不限|不限制|取消|清空)", text):
        patch["year_min"] = None
        patch["year_max"] = None
        notes.append("识别：年份不限")

    # 语言
    lang_map = (
        (r"英文|英语|english", "en"),
        (r"中文|汉语|chinese", "zh"),
        (r"日文|日语|japanese", "ja"),
        (r"德文|德语|german", "de"),
        (r"法文|法语|french", "fr"),
    )
    for pattern, code in lang_map:
        if re.search(pattern, lowered):
            if re.search(_OFF + r"[^，,。;；]{0,6}(?:语言|语种)", text) or re.search(
                r"(?:不限|不限制)(?:语言|语种)", text
            ):
                patch["language"] = None
                notes.append("识别：语言不限")
            elif re.search(r"(?:只要|只保留|限定|限|仅要|仅)" + pattern, lowered) or re.search(
                pattern + r"(?:文献|论文|only)", lowered
            ):
                patch["language"] = code
                notes.append(f"识别：语言 → {code}")
            break
    if re.search(r"(?:不限|不限制|取消)(?:语言|语种)", text):
        patch["language"] = None
        notes.append("识别：语言不限")

    # 列增删：先删后加，避免「删掉一列」被加列规则误吃
    remove_names = re.findall(
        r"(?:删掉|删除|去掉|移除|不要)\s*(?:一|1)?\s*(?:列|个字段|个列)?\s*[：:「“\s]?\s*([^\s，,。;；、」”]{1,20})",
        text,
    )
    if remove_names:
        cleaned = [n.strip("「」“”\"'") for n in remove_names if n.strip("「」“”\"'")]
        cleaned = [n for n in cleaned if n not in {"列", "字段"}]
        if cleaned:
            patch["remove_extract_columns"] = cleaned
            notes.append("识别：删除抽取列 → " + "、".join(cleaned))

    add_names = re.findall(
        r"(?:加|添加|增加|新增|追加)\s*(?:一|1)?\s*(?:列|个字段|个列)\s*[：:「“]?\s*([^\s，,。;；、」”]{1,20})",
        text,
    )
    if add_names:
        cleaned = [n.strip("「」“”\"'") for n in add_names if n.strip("「」“”\"'")]
        cleaned = [n for n in cleaned if n not in {"列", "字段"}]
        if cleaned:
            patch["add_extract_columns"] = cleaned
            notes.append("识别：新增抽取列 → " + "、".join(cleaned))

    if not patch:
        notes.append(
            "离线兜底未能解析该指令。可用说法示例："
            "「精排上限改 20」「每节 3 篇」「关掉 S2」「2020 年以后」「只要英文」「加一列 开源代码」。"
        )
    return ConfigPatch(**patch), notes


async def nl_to_config_patch(
    instruction: str, current: EngineConfig, llm: Any = None
) -> Tuple[ConfigPatch, List[str], str]:
    """自然语言 → `ConfigPatch`。

    返回 `(patch, notes, source)`，source ∈ {"llm", "offline", "llm_failed"}。
    LLM 输出经 pydantic 校验；任何异常都回落确定性正则，绝不抛给调用方。
    """
    text = str(instruction or "").strip()
    if not text:
        return ConfigPatch(), ["指令为空，未做任何修改"], "offline"

    if llm is not None and getattr(llm, "mode", "mock") == "llm":
        try:
            patch = await llm._structured(NL_SYSTEM, _nl_payload(text, current), ConfigPatch)
            notes: List[str] = []
            if not patch.model_fields_set:
                notes.append("LLM 未给出任何需要变更的字段")
            return patch, notes, "llm"
        except Exception as exc:  # noqa: BLE001 - 结构化失败必须能降级
            logger.warning("AI 调参 LLM 解析失败，改用正则兜底：%s: %s", type(exc).__name__, exc)
            patch, notes = regex_config_patch(text, current)
            notes.insert(0, f"LLM 解析失败（{type(exc).__name__}），已改用离线规则解析")
            return patch, notes, "llm_failed"

    patch, notes = regex_config_patch(text, current)
    return patch, notes, "offline"


def describe_bounds() -> Dict[str, Dict[str, Any]]:
    """字段边界说明（GET /config 与侧边栏共用）。"""
    return {k: dict(v) for k, v in FIELD_BOUNDS.items()}


def default_config_manager(persist_path: Optional[Path | str] = None) -> ConfigManager:
    return ConfigManager(persist_path=persist_path)


__all__ = [
    "EngineConfig",
    "ConfigPatch",
    "ConfigManager",
    "apply_patch",
    "format_diff",
    "nl_to_config_patch",
    "regex_config_patch",
    "describe_bounds",
    "default_config_manager",
    "DEFAULT_EXTRACT_COLUMNS",
    "FIELD_BOUNDS",
    "INT_BOUNDS",
    "FLOAT_BOUNDS",
    "YEAR_BOUNDS",
]
