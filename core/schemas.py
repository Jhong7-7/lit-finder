"""数据模型与视角预设。

强约束：真实网络地址（DOI 落地页、开放获取 PDF 地址）只保存在
PaperCandidate 中，由代码层用 internal_id 索引；流向 LLM 的内容一律经过
PaperCandidate.to_llm_payload() 白名单，不含任何 URL / DOI 字段。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field, field_validator

NOT_MENTIONED = "摘要未提及"

# 动态抽取列里自动附加的固定列：一句话说明该文献在指定方向上与样本的共通点/差异
DIRECTION_COLUMN = "方向对标点"

# 参考方向预设（Step 1 多选框）
DIRECTION_PRESETS: List[Dict[str, str]] = [
    {"label": "研究方法与模型", "en": "research methodology and modeling"},
    {"label": "实验与队列设计", "en": "experimental and cohort design"},
    {"label": "数据集与特征", "en": "datasets and features"},
    {"label": "研究对象与场景", "en": "study subjects and application scenarios"},
    {"label": "核心科学问题", "en": "core scientific question"},
]
DIRECTION_LABELS: List[str] = [d["label"] for d in DIRECTION_PRESETS]
DIRECTION_EN: Dict[str, str] = {d["label"]: d["en"] for d in DIRECTION_PRESETS}

# 偏「跨领域借鉴」的方向：命中这些时提高 OpenAlex 关键词/引文配额、降低 S2 相似推荐占比
CROSS_DOMAIN_DIRECTIONS = {"研究方法与模型", "实验与队列设计", "数据集与特征"}


def directions_to_en(labels: Sequence[str]) -> List[str]:
    """把中文方向标签翻成英文短语（离线兜底与 HyDE 拼装用）。"""
    out: List[str] = []
    for label in labels or ():
        key = str(label).strip()
        if not key:
            continue
        out.append(DIRECTION_EN.get(key, key))
    return out


def with_direction_column(columns: Sequence[str], directions: Sequence[str]) -> List[str]:
    """定向检索时自动附加固定的『方向对标点』列（去重后放到末尾）。"""
    base = [c for c in (columns or ()) if str(c).strip() and c != DIRECTION_COLUMN]
    if not directions:
        return base
    return base + [DIRECTION_COLUMN]

# --------------------------------------------------------------------------- #
# 语言代码归一化
# --------------------------------------------------------------------------- #
# 背景：LLM 实测会输出 "English" / "英文" 而不是 ISO-639-1 的 "en"，
# 直接拼进 OpenAlex filter 会得到 0 条召回。这里统一收敛到两字母代码。
LANGUAGE_ALIASES: Dict[str, str] = {
    "en": "en", "eng": "en", "english": "en", "英文": "en", "英语": "en",
    "zh": "zh", "zho": "zh", "chi": "zh", "chinese": "zh", "中文": "zh", "汉语": "zh",
    "ja": "ja", "jpn": "ja", "japanese": "ja", "日文": "ja", "日语": "ja",
    "de": "de", "deu": "de", "ger": "de", "german": "de", "德文": "de", "德语": "de",
    "fr": "fr", "fra": "fr", "fre": "fr", "french": "fr", "法文": "fr", "法语": "fr",
    "es": "es", "spa": "es", "spanish": "es", "西班牙语": "es", "西班牙文": "es",
    "ko": "ko", "kor": "ko", "korean": "ko", "韩文": "ko", "韩语": "ko",
    "ru": "ru", "rus": "ru", "russian": "ru", "俄文": "ru", "俄语": "ru",
    "pt": "pt", "por": "pt", "portuguese": "pt", "葡萄牙语": "pt",
    "it": "it", "ita": "it", "italian": "it", "意大利语": "it",
}


def normalize_language(value: Any) -> Optional[str]:
    """任意语言写法 -> ISO-639-1 两字母代码。无法识别时返回 None（视为不启用过滤）。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    low = text.lower().replace("_", "-")
    if low in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[low]
    base = low.split("-")[0]
    if base in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[base]
    # 形如 "en (English)" / "英语/English"
    for token in re.findall(r"[a-z]{2,}", low):
        if token in LANGUAGE_ALIASES:
            return LANGUAGE_ALIASES[token]
    for token, code in LANGUAGE_ALIASES.items():
        if token and token in low:
            return code
    return None


# --------------------------------------------------------------------------- #
# 核心模型
# --------------------------------------------------------------------------- #
class SearchPlan(BaseModel):
    """人工可编辑的检索计划。由 LLM 初稿生成，Step 2 由用户确认/修改。"""

    perspective: str = "general"
    seed_doi: Optional[str] = None
    seed_title: str = ""
    query: str = Field(description="用于 OpenAlex / S2 / PubMed 关键词召回的检索式")
    keywords: List[str] = Field(default_factory=list, description="方法/数据维度的核心关键词")
    hard_filters: Dict[str, object] = Field(default_factory=dict)
    extraction_columns: List[str] = Field(default_factory=list)
    rationale: str = ""
    boolean_queries: List[str] = Field(default_factory=list, description="围绕保留轴生成的布尔式（供人工参考）")

    # ↓↓↓ 指定「参考方向」的单轴对齐（空值 = 不做定向，退回整篇匹配）↓↓↓
    reference_directions: List[str] = Field(
        default_factory=list, description="用户指定的参考方向，如 ['研究方法与模型']"
    )
    anchor_focus: str = Field(default="", description="保留轴：严格属于参考方向的核心特征")
    ignore_context: str = Field(default="", description="剥离轴：原论文中不需要对齐的背景/病种/领域")
    hyde_anchor_text: str = Field(default="", description="定向虚拟锚点：100~150 词英文理想目标摘要")
    # ↑↑↑ 指定「参考方向」的单轴对齐 ↑↑↑

    @field_validator("reference_directions", mode="before")
    @classmethod
    def _normalise_directions(cls, value: Any) -> List[str]:
        """去空、去重、限制数量，防止 LLM 或 UI 塞进脏值。"""
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            return []
        out: List[str] = []
        for item in value:
            text = str(item or "").strip()
            if text and text not in out:
                out.append(text)
        return out[:6]

    @field_validator("anchor_focus", "ignore_context", "hyde_anchor_text", mode="before")
    @classmethod
    def _normalise_axis(cls, value: Any) -> str:
        if value is None:
            return ""
        text = str(value).strip()
        return text

    @field_validator("hard_filters", mode="before")
    @classmethod
    def _normalise_filters(cls, value: Any) -> Dict[str, object]:
        """归一化硬过滤：语言代码收敛到 ISO-639-1，数值过滤清掉 0/空值。

        LLM 常输出 {"language": "English"} 或 {"year_min": ""}，直接透传会
        让 API 过滤出 0 条召回；这里在入模型前统一清洗。
        """
        if not isinstance(value, dict):
            return {}
        out: Dict[str, object] = dict(value)

        # work_type 已从检索层移除：即使 LLM / 旧会话仍塞进来，也在这里丢弃，
        # 避免出现「计划里有类型限制、实际请求没带」的幽灵条件。
        out.pop("work_type", None)

        if "language" in out:
            lang = normalize_language(out.get("language"))
            if lang:
                out["language"] = lang
            else:
                out.pop("language", None)

        for key in ("year_min", "year_max", "min_citations"):
            if key not in out:
                continue
            raw = out[key]
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                out.pop(key)
                continue
            try:
                number = int(float(raw))
            except (TypeError, ValueError):
                out.pop(key)
                continue
            if number <= 0:
                out.pop(key)
            else:
                out[key] = number

        if "require_abstract" in out and isinstance(out["require_abstract"], str):
            out["require_abstract"] = out["require_abstract"].strip().lower() in {"true", "1", "yes", "是"}

        return out


class PaperCandidate(BaseModel):
    """召回池中的一篇文献。URL 字段只允许代码层读写。"""

    internal_id: str = ""
    title: str
    abstract: str = ""
    year: Optional[int] = None
    authors: List[str] = Field(default_factory=list)
    journal: Optional[str] = None
    language: Optional[str] = None
    work_type: Optional[str] = None
    cited_by_count: int = 0
    doi: Optional[str] = None
    # v2.3.1：PubMed / OpenAlex 明确给出的 PMID（纯数字），仅用于直查精确匹配校验，
    # 不进 LLM 白名单（to_llm_payload 刻意不含），也不落 papers 表。
    pmid: Optional[str] = None
    source: str = "unknown"

    # ↓↓↓ 真实网络地址：严禁进入 LLM prompt ↓↓↓
    landing_url: str = ""
    oa_pdf_url: Optional[str] = None
    # ↑↑↑ 真实网络地址：严禁进入 LLM prompt ↑↑↑

    @field_validator("language", mode="before")
    @classmethod
    def _normalise_language(cls, value: Any) -> Optional[str]:
        """OpenAlex 给 "en"、PubMed 给 "eng"，统一成两字母代码才能正确比较。"""
        lang = normalize_language(value)
        if lang:
            return lang
        text = str(value).strip() if value is not None else ""
        return text or None

    def to_llm_payload(self) -> Dict[str, object]:
        """发给 LLM 的唯一合法载体（白名单）。

        刻意不包含 doi / landing_url / oa_pdf_url / source，
        从结构上保证 LLM 既看不到、也无从改写真实地址。
        """
        return {
            "internal_id": self.internal_id,
            "title": self.title,
            "abstract": self.abstract,
            "year": self.year,
            "journal": self.journal,
            "authors": self.authors[:8],
            "cited_by_count": self.cited_by_count,
        }


class PaperEvaluation(BaseModel):
    """LLM 结构化精排 + 动态抽表结果。"""

    internal_id: str
    relevance_score: float = Field(ge=0.0, le=10.0)
    relevance_reason: str
    extracted: Dict[str, str] = Field(default_factory=dict)

    @field_validator("extracted", mode="before")
    @classmethod
    def _normalise_extracted(cls, value: Any) -> Dict[str, str]:
        """在类型校验前归一化：LLM 常输出 null / "" / 空白，统一成 '摘要未提及'。"""
        if not isinstance(value, dict):
            return {}
        clean: Dict[str, str] = {}
        for key, val in value.items():
            text = "" if val is None else str(val).strip()
            clean[str(key)] = text or NOT_MENTIONED
        return clean


class EvaluationBatch(BaseModel):
    """每批 10 篇的结构化输出信封。"""

    evaluations: List[PaperEvaluation] = Field(default_factory=list)


class ResultRow(BaseModel):
    """最终展示/导出行。URL 由代码层按 internal_id 回填。"""

    internal_id: str
    title: str
    year: Optional[int] = None
    journal: Optional[str] = None
    authors: List[str] = Field(default_factory=list)
    source: str = ""
    doi: Optional[str] = None
    landing_url: str = ""
    oa_pdf_url: Optional[str] = None
    coarse_score: float = 0.0
    rerank_score: float = 0.0
    relevance_score: float = 0.0
    relevance_reason: str = ""
    extracted: Dict[str, str] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 视角预设
# --------------------------------------------------------------------------- #
class PerspectivePreset(BaseModel):
    key: str
    name: str
    description: str
    extraction_columns: List[str]


PERSPECTIVES: Dict[str, PerspectivePreset] = {
    "clinical_rwe": PerspectivePreset(
        key="clinical_rwe",
        name="临床 / 真实世界证据（RWE）",
        description="关注研究设计、人群、数据来源、终点与统计方法是否明确。",
        extraction_columns=[
            "研究设计",
            "样本量",
            "人群/入排标准",
            "数据来源",
            "随访时长",
            "主要终点",
            "统计方法",
            "关键结论",
        ],
    ),
    "medical_ai": PerspectivePreset(
        key="medical_ai",
        name="医疗 AI",
        description="关注任务、模型、训练/验证数据、指标与外部验证。",
        extraction_columns=[
            "任务类型",
            "模型/架构",
            "训练数据量",
            "数据来源",
            "评价指标",
            "对比基线",
            "外部验证",
            "关键结论",
        ],
    ),
    "general": PerspectivePreset(
        key="general",
        name="通用科研",
        description="不预设领域，按自定义列抽取方法与数据要素。",
        extraction_columns=[
            "研究方法",
            "研究对象/材料",
            "样本量",
            "数据来源",
            "关键指标",
            "主要结论",
            "局限性",
        ],
    ),
    "other": PerspectivePreset(
        key="other",
        name="其他（自定义视角）",
        description="勾选后展开自定义特征输入框：用自己的话描述关注视角，"
                    "会并入检索需求并辅助抽取列设计；非「其他」场景保持界面简洁。",
        extraction_columns=[
            "研究方法",
            "研究对象/材料",
            "样本量",
            "数据来源",
            "关键指标",
            "主要结论",
            "局限性",
        ],
    ),
}


def get_preset(key: str) -> PerspectivePreset:
    return PERSPECTIVES.get(key, PERSPECTIVES["general"])


# --------------------------------------------------------------------------- #
# 主题 / 大纲驱动配文献（v1.2）
# --------------------------------------------------------------------------- #
PAPER_TYPES: List[str] = ["学术综述", "实证研究论文", "开题报告", "行业/政策分析"]

# 文献倾向：决定分区召回时 OpenAlex 的排序与时间窗
LIT_PREFERENCES: Dict[str, str] = {
    "classic_review": "高引经典综述（按被引降序）",
    "recent_empirical": "近 3 年最新实证（按相关度）",
    "method_data": "方法与数据支撑（按相关度）",
    "balanced": "均衡（按相关度）",
}

CITATION_ROLES: List[str] = ["经典奠基", "权威综述", "最新实证", "方法/数据支撑", "争议/对比观点"]
DEFAULT_CITATION_ROLE = "方法/数据支撑"


class OutlineSection(BaseModel):
    """论文大纲中的一节：自带检索词与虚拟锚点，用于分区召回与分区精排。"""

    section_id: str = ""
    title: str = ""
    writing_points: str = ""
    lit_preference: Literal["classic_review", "recent_empirical", "method_data", "balanced"] = "balanced"
    keywords: List[str] = Field(default_factory=list)
    hyde_anchor_text: str = ""
    target_count: int = 5

    @field_validator("section_id", "title", "writing_points", "hyde_anchor_text", mode="before")
    @classmethod
    def _text_or_empty(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("lit_preference", mode="before")
    @classmethod
    def _normalise_pref(cls, value: Any) -> str:
        text = "" if value is None else str(value).strip().lower()
        return text if text in LIT_PREFERENCES else "balanced"

    @field_validator("keywords", mode="before")
    @classmethod
    def _normalise_keywords(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            return []
        out: List[str] = []
        for item in value:
            text = str(item or "").strip()
            if text and text not in out:
                out.append(text)
        return out[:6]

    @field_validator("target_count", mode="before")
    @classmethod
    def _normalise_count(cls, value: Any) -> int:
        if value is None or (isinstance(value, str) and not value.strip()):
            return 5
        try:
            number = int(float(value))
        except (TypeError, ValueError):
            return 5
        return max(1, min(15, number))


class TopicOutlinePlan(BaseModel):
    """主题/大纲驱动的配文献计划。分节模式 3~5 节，不分节模式仅 1 节。"""

    topic: str = ""
    paper_type: str = "学术综述"
    split_by_outline: bool = True
    sections: List[OutlineSection] = Field(default_factory=list)
    global_pubmed_keywords: List[str] = Field(default_factory=list)

    @field_validator("topic", mode="before")
    @classmethod
    def _topic_text(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("paper_type", mode="before")
    @classmethod
    def _paper_type(cls, value: Any) -> str:
        text = "" if value is None else str(value).strip()
        return text or "学术综述"

    @field_validator("split_by_outline", mode="before")
    @classmethod
    def _split_flag(cls, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return True
        return str(value).strip().lower() in {"true", "1", "yes", "是", "分节"}

    @field_validator("sections", mode="before")
    @classmethod
    def _normalise_sections(cls, value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, dict):
            value = [value]
        if not isinstance(value, (list, tuple)):
            return []
        return list(value)[:8]

    @field_validator("global_pubmed_keywords", mode="before")
    @classmethod
    def _normalise_global_keywords(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            return []
        out: List[str] = []
        for item in value:
            text = str(item or "").strip()
            if text and text not in out:
                out.append(text)
        return out[:6]

    def model_post_init(self, __context: Any) -> None:  # type: ignore[override]
        """补齐 section_id 与分节数量：LLM 偶尔漏编号或只给 2 节。"""
        seen: set = set()
        for index, section in enumerate(self.sections, 1):
            sid = section.section_id
            if not sid or sid in seen:
                sid = f"S{index}"
            section.section_id = sid
            seen.add(sid)
            if not section.title:
                section.title = f"第 {index} 节"
        if not self.split_by_outline and self.sections:
            self.sections = self.sections[:1]
            self.sections[0].section_id = "S1"


class SectionPaperEval(BaseModel):
    """分区精排结果：这篇文献在该节里扮演什么角色、可以怎么用。"""

    internal_id: str
    section_id: str = ""
    relevance_score: float = Field(default=0.0, ge=0.0, le=10.0)
    citation_role: str = DEFAULT_CITATION_ROLE
    citation_usage: str = ""

    @field_validator("internal_id", "section_id", mode="before")
    @classmethod
    def _id_text(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("relevance_score", mode="before")
    @classmethod
    def _score(cls, value: Any) -> float:
        if value is None or (isinstance(value, str) and not str(value).strip()):
            return 0.0
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(10.0, number))

    @field_validator("citation_role", mode="before")
    @classmethod
    def _role(cls, value: Any) -> str:
        text = "" if value is None else str(value).strip()
        if text in CITATION_ROLES:
            return text
        # LLM 常自造同义词：按关键词就近归一到固定枚举，避免整批校验失败
        alias = {
            "经典": "经典奠基", "奠基": "经典奠基", "开创": "经典奠基", "foundational": "经典奠基",
            "综述": "权威综述", "review": "权威综述",
            "最新": "最新实证", "近期": "最新实证", "recent": "最新实证",
            "方法": "方法/数据支撑", "数据": "方法/数据支撑", "method": "方法/数据支撑",
            "争议": "争议/对比观点", "对比": "争议/对比观点", "相反": "争议/对比观点",
        }
        for token, target in alias.items():
            if token and token in text.lower():
                return target
        return DEFAULT_CITATION_ROLE

    @field_validator("citation_usage", mode="before")
    @classmethod
    def _usage(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()


class SectionEvalBatch(BaseModel):
    """单节精排的结构化信封。"""

    evaluations: List[SectionPaperEval] = Field(default_factory=list)


class SectionPaperRow(ResultRow):
    """主题模式的结果行：在 ResultRow 之上附加章节、全局序号与引用角色。"""

    section_id: str = ""
    global_index: int = 0
    citation_role: str = ""
    citation_usage: str = ""
    section_score: float = 0.0
    cited_by_count: int = 0


# --------------------------------------------------------------------------- #
# 引文图谱（M2）：零 LLM 滚雪球挖出的文献与整次结果
# --------------------------------------------------------------------------- #
# 固定的四类图谱角色：后向两类（共被引经典 / 高频奠基）+ 前向两类（前沿演进 / 最新追踪）
GRAPH_ROLES: List[str] = ["共被引经典", "高频奠基", "前沿演进", "最新追踪"]
ROLE_CO_CITED, ROLE_FOUNDATION = GRAPH_ROLES[0], GRAPH_ROLES[1]
ROLE_FRONTIER, ROLE_TRACKING = GRAPH_ROLES[2], GRAPH_ROLES[3]


class GraphPaper(BaseModel):
    """滚雪球挖出的一篇文献：标准元数据 + 图谱归属。

    与 PaperCandidate 同一条红线：URL 字段只由代码层从 OpenAlex 真实元数据回填，
    任何情况下都不进入 LLM prompt。
    """

    paper_key: str = ""
    oa_id: str = ""
    doi: Optional[str] = None
    title: str = ""
    year: Optional[int] = None
    journal: Optional[str] = None
    authors: List[str] = Field(default_factory=list)
    abstract: str = ""
    cited_by_count: int = 0
    landing_url: str = ""
    oa_pdf_url: Optional[str] = None
    direction: str = "backward"         # backward 后向参考 / forward 前向施引
    graph_role: str = ROLE_FOUNDATION   # 四枚举之一，见 GRAPH_ROLES
    overlap_count: int = 0              # 被几篇种子共引 / 引用了几篇种子
    seed_total: int = 0
    connected_seeds: List[str] = Field(default_factory=list)  # 关联种子标题短摘（≤3）


class SnowballResult(BaseModel):
    """一次滚雪球的完整结果：解析到的种子数 + 后向/前向文献 + 诊断。"""

    resolved_seeds_count: int = 0
    backward_papers: List[GraphPaper] = Field(default_factory=list)
    forward_papers: List[GraphPaper] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 全文深度抽表（M3）：模型只输出「结论 + 坐标」，原文由代码按坐标回查
# --------------------------------------------------------------------------- #
class DeepEvidenceCell(BaseModel):
    """模型对单个抽取列的输出：值 + 坐标标签（`p4#2` / `T1` / `abstract#1`）。"""

    value: str = "原文未提及"
    evidence_ref: str = ""


class DeepExtractionPayload(BaseModel):
    """一篇文献的全部列结果；键为列名，缺列由代码补 `原文未提及`。"""

    cells: Dict[str, DeepEvidenceCell] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 学术共识/冲突雷达与草稿引文体检（M4）
# 模型只允许输出「结论 + 局部编号 1..N + 坐标」，真实标题/DOI/原文由代码回填。
# --------------------------------------------------------------------------- #
class ConsensusPoint(BaseModel):
    """一条学界共识：supporting_refs 是局部编号（1..N），越界编号由代码过滤。

    v1.6.1 起新增 `heterogeneity_note`：模型必须说明支撑文献在设计/人群/样本量/指标上的
    异质性；口径一致时填「研究口径基本一致」。合法支撑不足 3 篇却被标「强共识」时，
    由代码强制降级为「初步共识」并在此字段追加降级说明。
    """

    claim: str = ""
    supporting_refs: List[int] = Field(default_factory=list)
    strength: str = "初步共识"          # 强共识 / 初步共识 / 条件性一致
    summary: str = ""
    heterogeneity_note: str = ""


class ConflictSide(BaseModel):
    stance: str = ""
    refs: List[int] = Field(default_factory=list)


class ConflictPoint(BaseModel):
    """一条学术冲突：两侧立场 + 归因类别，归因非法时由代码收敛到「其他」。"""

    topic: str = ""
    side_a: ConflictSide = Field(default_factory=ConflictSide)
    side_b: ConflictSide = Field(default_factory=ConflictSide)
    attribution: str = "其他"
    explanation: str = ""


class ConsensusRadarPayload(BaseModel):
    """单次 json_object 调用的完整输出。"""

    consensus_points: List[ConsensusPoint] = Field(default_factory=list)
    conflict_points: List[ConflictPoint] = Field(default_factory=list)
    research_gaps: List[str] = Field(default_factory=list)


class FactCheckItem(BaseModel):
    """一条（论断, 引用序号）的核验结论；evidence_ref 必须能在 SQLite 查到。

    v1.6.1 起把「支持」与「过度推断」拆成两个可空字段（默认空串，保证旧缓存可解析）：
    `supported_part` 是原文明确支持的具体事实，`unsupported_part` 是草稿里超出原文的片段。
    """

    claim_id: str = ""
    ref_num: int = 0
    verdict: str = "证据不足"
    reason: str = ""
    evidence_ref: str = ""
    suggestion: str = ""
    supported_part: str = ""
    unsupported_part: str = ""


class FactCheckPayload(BaseModel):
    items: List[FactCheckItem] = Field(default_factory=list)
