# lit-finder · 以文找文文献搜索引擎

以一篇种子文献（DOI / 标题 / 上传 PDF）为起点，做「以文找文」召回，再按个人化的方法 / 数据口径精排，并支持指定「参考方向」做定向对齐检索。

- 前端：Streamlit（三步漏斗式交互）
- 后端：OpenAlex / Semantic Scholar / PubMed 三路并发召回 + Embedding 粗排 + LLM 结构化精排
- 模型：任意 OpenAI 兼容接口（默认 DeepSeek）
- 本地：SQLite（WAL + FTS5）持久化、0-Token 缓存、引文图谱缓存、全文证据库

> **当前状态**：M1–M4 全部交付，8 套历史回归 + 1 套 M4 验收共 **901 项自检全绿**；8501 服务健康 200；无 `.pdf` / `*.db` / `.env` 入库。

## 能力速览

| 能力 | 入口 | 模型调用 | 说明 |
|---|---|---|---|
| 以文找文召回 | Step 1 → Step 3 | 有（精排） | 种子 DOI / 标题 / PDF → 三路并发召回 + 个人化方法口径精排 |
| 参考方向对齐 | Step 1 勾选「参考方向」 | 有（精排） | 按指定方向做定向对齐，保留轴 / 剥离轴可编辑 |
| 配置中心与 AI 调参 | 侧边栏 | 有时（自然语言改配置） | 全部系数收拢 `EngineConfig`，越界自动钳位、可撤销 |
| 资源抓取 | Step 3 总结区 | 0 | OA PDF 直链 + 关联数据仓库链接，全部由代码拼接 |
| 🕸️ 引文滚雪球 | Step 3 | **0** | 后向共被引经典 + 前向最新施引，OpenAlex + 本地边缓存 |
| 🔬 全文抽表与句级溯源 | Step 3 | 仅 Tier-2（≤5 篇合并 1 次） | PyMuPDF / pdfplumber 确定性解析，坐标 `p4#2` / `T1` 回查原文 |
| ⚖️ 共识与冲突雷达 | Step 3 | ≤8 篇合并 **1 次** | 共识点 / 冲突归因 / 研究空白，编号由代码回填 |
| 🩺 草稿引文体检 | Step 3 | 合法引用合并 **1 次** | 越界编号 0 Token 直判，坐标核验后回填原文原句 |

## 设计红线

| 红线 | 实现方式 |
|---|---|
| URL / DOI 绝不经手 LLM | 检索层按 `internal_id` 保管 `landing_url` / `oa_pdf_url`，`PaperCandidate.to_llm_payload()` 走白名单剔除链接字段；精排后由 `backfill_urls()` 按 `internal_id` 回填；跨篇总结另经 `_scrub_urls()` 把正文网址替换为 `[链接已移除]` |
| 防幻觉抽表 | **两层口径分治**：Step 3 精排只依据 `title` / `abstract`，未提及字段原样输出 `摘要未提及`（`schemas.NOT_MENTIONED`）；M3 全文抽表只依据 `[p4#2]` / `[T1]` 证据片段，未提及字段输出 `原文未提及`（`ranker.DEEP_NOT_MENTIONED`），且返回的坐标必须经 `get_evidence_by_ref` 回查 SQLite 成功才回填原文 |
| 单路容错 | 任一路超时/报错被捕获、记 warning、降级使用其余源，不整次崩溃 |
| 增量精排 | Rocchio 重排（`q + 0.75*mean(pos) - 0.25*mean(neg)`，即 `EngineConfig` 默认 `rocchio_pos_weight=0.75` / `rocchio_neg_weight=0.25`，均可在侧边栏调整）后，仅对「新进入 Top N 且未评估」的文献补跑精排，复用缓存 |
| 诊断脱敏 | `Diagnostics` 统一记录路由状态/HTTP 码/失败原因，密钥经 `mask_secrets()` 遮蔽后可一键复制 |
| 配置不外泄 | `EngineConfig` 只有系数与开关；发给 LLM 的调参载荷仅含字段名与当前数值，不含 URL/DOI/密钥 |

## 里程碑与成本控制

| 里程碑 | 交付内容 | 新增文件 | 自检 | LLM 调用边界 |
|---|---|---|---|---|
| 基础版 | 三步漏斗、三路召回、增量精排、引文导出 | `app.py` / `retrievers.py` / `ranker.py` / `exporters.py` | 44 + 89 + 55 + 102 | 单篇精排 1 次（批量合并），跨篇总结 1 次 |
| v1.3 | 配置中心、AI 调参、双通道接口 | `config_manager.py` / `api_server.py` / `mcp_server.py` | 147 | 自然语言改配置 1 次 `json_object`，失败走正则兜底 |
| M1 | SQLite 持久化、FTS5 本地库、0-Token 缓存 | `core/storage.py` | 71 | 命中缓存的文献不进请求批次 |
| M2 | 零 LLM 引文滚雪球、共被引挖掘 | `core/graph.py`（349 行） | 111 | **严格 0 次**，仅 OpenAlex 免费接口 |
| M3 | 全文解析、表格还原、句级坐标溯源 | `core/fulltext.py` / `core/local_rag.py` | 154 | 解析与证据路由 0 次；Tier-2 每批 ≤5 篇合并 1 次 |
| M4 | 共识/冲突雷达、草稿引文体检 | `core/analyzer.py` / `core/factcheck.py` | 128 | 雷达 ≤8 篇 1 次；体检越界 0 次、合法合并 1 次 |

**统一约束**：所有走模型的路径都接 `llm_cache`（独立 `task_type`），同输入二次触发 **0 Token**；离线 / 模型失败时的确定性兜底结果**永不写入真实缓存**，避免污染后续命中。

## 目录结构

```
app.py              Streamlit 三步界面 + 会话状态与版本戳
schemas.py          Pydantic 模型（PaperCandidate / SearchPlan / PaperEvaluation / ResultRow / 大纲 / GraphPaper / 雷达与体检载荷）
config_manager.py   统一配置中心：EngineConfig / 钳位补丁 / 撤销栈 / 自然语言转补丁
retrievers.py       三路召回、硬过滤漏斗、诊断、分区召回、按需资源抓取
ranker.py           粗排、增量精排、跨篇总结、分区精排、BibTeX、URL 回填
exporters.py        GB/T 7714 与 APA 7 引文、对齐 .bib、带引文大纲 Markdown
parser.py           上传文档双轨解析（DOI 轨道 / 正文轨道，PyMuPDF）
report.py           选中文献报告拼装（Part1 总结 + Part2 真实链接）
core/storage.py     SQLite 持久化 + FTS5 本地检索 + 0-Token LLM 缓存 + 引文图谱边缓存（全项目唯一写 SQL 的地方）
core/graph.py       零 LLM 引文滚雪球：后向共被引 + 前向施引 + 图谱边缓存复用
core/fulltext.py    确定性全文解析：PyMuPDF 切章节段落 + pdfplumber 还原三线表（0 LLM）
core/local_rag.py   本地证据路由器：FTS5 + 哈希向量 + 章节先验，硬预算截断（0 LLM）
core/analyzer.py    学术共识/冲突雷达：≤8 篇 × ≤150 词证据合并 1 次调用 + 编号回填 + ≤2 篇强共识硬门禁
core/factcheck.py   草稿引文体检：正则越界判定（0 LLM）+ 1 次批量核验 + 坐标回查原文 + 支持/超范围两段式
diagnostics.py      诊断构建与渲染（人话摘要 + 脱敏 JSON）
api_server.py       对外 FastAPI 服务（127.0.0.1:8502，11 个端点）
mcp_server.py       对外 MCP 工具壳（stdio，9 个工具）
check_fixes.py      44 项基础回归
check_upgrade.py    89 项增量回归（上传、参考方向、版本戳）
check_resources.py  55 项资源抓取与总结回归
check_outline.py    102 项分区配文献与引文回归
check_v13.py        147 项配置中心 + 双通道接口回归
check_m1_storage.py 持久化 / FTS5 / 0-Token 缓存 / 反馈记忆回归
check_m2_graph.py   引文滚雪球：共被引排序 / 前向交集 / 0 LLM / 缓存复用 / 降级 / UI 与 API
check_m3_fulltext.py 全文解析 / 表格还原 / 句级坐标核验 / 临时 PDF 清理 / 0 LLM 路由
check_m4_analyzer.py 共识冲突雷达 / 引文正则解析 / 越界与伪造坐标拦截 / 1 次合并调用 / 0-Token 复用
check_v161_quality.py v1.6.1：精准直查 / Embedding 缓存与降级 / SSRF 门禁 / 证据硬门禁 / 离线基准
eval_benchmark.py   检索质量基准（Recall@10 / P@10 / MRR / NDCG@10，--mode hash|semantic）
```

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

copy .env.example .env          # 填入 LLM_API_KEY 与 OPENALEX_EMAIL
.venv\Scripts\python.exe -m streamlit run app.py
```

打开 http://localhost:8501 。

### 部署到 Streamlit Community Cloud（v2.0 双模式）

1. 仓库已含 `.streamlit/config.toml`（上传上限 15MB、XSRF 防护、无使用统计）；
2. 在 Streamlit Cloud 的 App 设置 → Secrets 中，参照 `.streamlit/secrets.toml.example` 填入：
   - `LITFINDER_CLOUD_MODE = "1"`（开启云端模式：会话隔离 + 身份鉴权）
   - `OWNER_PASSCODE`（站长口令，输入正确口令解锁服务端 LLM Key）
   - `LLM_API_KEY` / `LLM_API_BASE` / `LLM_MODEL` / `OPENALEX_EMAIL`（可选 `EMBEDDING_*`）
3. 三种身份：**站长**（口令解锁，享受服务端 Key）／**访客 BYOK**（自备 Key，api_base 仅放行公网 https，内网/回环地址被 SSRF 拦截）／**访客免费**（0-LLM 功能全可用：精准查单篇、引文滚雪球、本地库检索）；
4. 零串号保证：访客 Key 只存在于本人会话内存，绝不写 `os.environ` / `engine_config.json` / SQLite；每个云端会话绑定独立临时 SQLite，刷新或超时自动销毁。

## 三步流程

1. **Step 1 · 给种子**：上传 PDF（自动提 DOI/标题，扫描版会被拦截）或直接输入 DOI/标题；可勾选「参考方向」。
2. **Step 2 · 定口径**：可编辑检索式、硬条件（年份/语言/最少被引）、保留轴（要对齐）/ 剥离轴（不绑定）、HyDE 虚拟锚点。
   年份与语言控件默认留空，LLM 的建议只作「未生效」提示展示，避免静默砍掉新论文与中文文献。
3. **Step 3 · 看结果**：表格勾选 + 👍/👎 反馈可触发增量重排；可导出 CSV / BibTeX；
   「📝 总结选中文献并获取数据/下载链接」生成跨篇综述 + 原文 PDF / 关联数据直链清单，并可导出 `.md`。

## 资源抓取（仅对勾选文献按需执行）

- **PDF 补全**：`oa_pdf_url` 为空且有 DOI → Unpaywall `best_oa_location.url_for_pdf`
- **关联数据**：Europe PMC（`fullTextUrlList` + 全文 Data Availability 片段）→ 仓库 URL 正则（GitHub / GitLab / Zenodo / Figshare / Dryad / OSF / Kaggle / HuggingFace 等）→ 登录号模板拼接（`PRJNA`→BioProject、`PRJEB`→ENA、`GSE`→GEO、`NCT`→ClinicalTrials、`10.5281/zenodo.`→doi.org）
- 所有链接均由代码层从文本提取或按模板拼接，**LLM 全程不参与**；单篇失败静默降级并写入诊断明细。

## 配置中心与 AI 调参（v1.3）

所有可调系数收拢到 `config_manager.EngineConfig`，并带硬边界（越界自动钳位、不报错）：

| 字段 | 默认 | 安全范围 |
|---|---|---|
| `top_n` | 10 | 5 ~ 50 |
| `target_per_section` | 5 | 1 ~ 15 |
| `openalex_per_page` | 30 | 10 ~ 100（只改单页条数，总数上限不变、必要时自动翻页） |
| `rocchio_pos_weight` / `rocchio_neg_weight` | 0.75 / 0.25 | 0.1 ~ 1.5 / 0.0 ~ 1.0 |
| `extract_columns` | 通用科研 7 列 | 1 ~ 15 个 |
| `year_min` / `year_max` | null（不限） | 1900 ~ 2030 |
| `language` | null | ISO-639-1（`English` 会自动收敛成 `en`） |
| `enable_s2` / `enable_pubmed` / `require_abstract` | true | 布尔 |

- **单一数据源**：侧边栏与 Step 2 的年份/语言控件都读写在同一个 `EngineConfig` 上，改完立即反映到下一次召回。
- **AI 调参**：侧边栏「🤖 AI 调参」输一句话（如 `精排上限改20，关掉S2，加一列开源代码`）→ 走 DeepSeek `json_object` 生成增量补丁；离线或 LLM 失败时用确定性正则兜底。改完显示 `top_n: 10 → 20 | enable_s2: True → False` 与钳位提示，可用「↩️ 撤销」回退（撤销栈最多 20 步）。
- **落盘**：非敏感运行配置写入 `engine_config.json`（已在 `.gitignore` 排除；`LITFINDER_CONFIG_PERSIST=0` 可关闭）。

## 本地持久化与 0-Token 缓存（M1）

新增 `core/` 包，把本地能力收成一层，**全项目只有 `core/storage.py` 出现 SQL**（`app.py` 严禁写 SQL）：

- **存储**：内置 `sqlite3`，WAL 模式，文件默认 `data/litfinder.db`（`data/`、`*.db*` 已在 `.gitignore` 排除）；`LITFINDER_DB_PATH` 可覆盖，测试用 `:memory:` 或临时目录。
- **四张表 + 版本元表**：`papers`（`paper_key` 为主键：有 DOI 用 `doi:<小写>`，否则 `title:<标准化标题>|<年份>`；已有非空字段不会被空值覆盖，尤其 `oa_pdf_url`）、`papers_fts`（FTS5 全文索引，中文/英文子串都能查）、`llm_cache`（SHA-256 键 = `task_type + paper_key + 上下文哈希 + model + temperature`）、`user_feedback`（👍/👎 长期记忆，`PRIMARY KEY (paper_key, topic_tag)`）、`meta`（`schema_version`）。
- **0-Token 缓存**：精排前批量查缓存，**命中的文献不再进入 LLM 请求批次**，只把未命中项发出去，返回后再批量落盘。抽取列、参考方向、章节要点一改，上下文哈希变化 → 缓存自然失效并重新调用。离线确定性兜底结果**不写入**真实模型缓存。诊断里记录 `llm_cache_hits` / `llm_cache_misses`。
- **本地检索**：侧边栏「📚 本地文献库（SQLite）」折叠区显示文献数、缓存条数、👍/👎 数、库体积，并提供 0-API 的 FTS5 检索框（特殊符号做了安全转义，绝不抛 FTS5 语法异常）与「清理 LLM 缓存」按钮（只清缓存，保留文献与赞踩）。
- **URL 隔离**：`llm_cache.payload` 落盘前统一擦除 `http(s)://…` 与裸 DOI（`10.xxxx/…`），真实链接仍由代码层回填。
- **降级**：库只读/磁盘满时，召回与精排照常跑，只在诊断里记一条「本地库写入已降级跳过」。

## 零 LLM 引文滚雪球（M2）

新增 `core/graph.py`（≤350 行）：**全程 0 次大模型调用**，只走 OpenAlex 免费接口 + 本地缓存，1 跳「后向共被引 + 前向施引」：

- **Step A · 种子解析与边缓存**：1~10 篇种子（DOI / 标题 / OpenAlex ID / 对象均可，超 10 篇自动截断）；单次 `filter=doi:d1|d2` 批量解析，无 DOI 的按标题单查兜底（最多 5 次）；`oa_graph_cache` 已命中就直接复用引文边，**不再发请求**。
- **Step B · 后向共被引（🏛️ 共被引经典）**：`Counter` 统计所有种子 `referenced_works` 的出现频次，`overlap_count >= 2` 标「共被引经典」，单篇引用标「高频奠基」；排序 `(共引数降序, 被引降序)`，候选池上限 40、每批 ≤50 取元数据。
- **Step C · 前向施引（🚀 最新前沿）**：1 次 `filter=cites:W1|W2|W3,from_publication_date:<今年-3>-01-01` + `sort=cited_by_count:desc`，本地算与种子集合的交集；引用 ≥2 篇种子标「前沿演进」，单篇标「最新追踪」；近 3 年不足 5 篇时放宽时间窗补 1 次。
- **去重与排除**：输入种子（OpenAlex ID + DOI 双通道）绝不回流；后向/前向交叉重复只保留后向；`paper_key` 全域唯一。
- **URL 隔离**：`landing_url` 只在有真实 DOI 时用标准解析地址，否则用它自己的 OpenAlex 页面；`oa_pdf_url` 只取 `best_oa_location.pdf_url` / 以 `.pdf` 结尾的 `oa_url`，绝不拼装臆造。
- **自动沉淀**：挖出的文献批量 `upsert_papers` 进 `papers` / `papers_fts`（侧栏本地库可直接搜到）；入库失败只记诊断不中断。
- **降级**：OpenAlex 429/5xx/超时单路降级（前向挂了后向照常返回），失败原因逐条写入 `diagnostics.warnings`。

UI：Step 3（以文找文 / 主题大纲两种模式的导出区）都有「🕸️ 零成本引文滚雪球（挖共被引经典 & 最新追踪）」按钮 —— 优先用表格勾选的文献（≤10 篇），未勾选则自动取 Top 5 并在提示里说明；结果存 `session_state` 不随交互丢失，分「共被引经典 / 最新前沿」两个子标签页展示角色标签、关联强度（如「被 3/5 篇种子共引」）、年份、被引、真实 DOI / OA PDF 链接，底部可直接复制 GB/T 7714 / APA 引文或下载 `.bib`。

## 全文解析与句级溯源（M3）

**`core/fulltext.py`（≤350 行）· 确定性解析，0 次模型调用**

- **三种输入**：本地路径 / `bytes` 字节流 / `http(s)` OA PDF 链接；远程链接流式下载，超过 `max_download_mb`（默认 20MB）或超时（默认 15s）立刻中止。
- **临时文件必删**：下载与上传的 PDF 都写系统临时目录，`finally` 里无条件 `os.remove` 自动删除临时文件（成功、失败、超限三条路径都会走到），随后 `gc.collect()`；**服务器上不会堆积半成品 PDF**。
- **章节状态机**：正则匹配中英文标题（Abstract / Introduction / Methods / Results / Discussion / Conclusion 及中文写法），遇到 `References` 立即停止入库 —— 参考文献列表绝不污染证据路由。
- **坐标生成**：每个 ≥40 字的自然段得到唯一 `coord_ref = p{页码}#{段序}`（都从 1 起），断词连字符与页眉页脚噪声在切段前清洗。
- **表格还原**：pdfplumber 串行扫非参考文献页，只保留 ≥2 行且 ≥2 列的表格，输出标准 Markdown + CSV，编号 `T1/T2…`，并通过同页 `Table X` 自动捕获 caption；单页异常只降级并记 warning。

**`core/local_rag.py`（≤250 行）· 本地证据路由，0 次模型调用**

- 混合打分 = FTS5 关键词命中 + 本地哈希向量余弦（复用 `ranker.Embedder` 的本地实现，不可用时回退 Jaccard）+ 章节先验（「样本/方法/模型」抬 methods，「指标/AUC/P 值/结果」抬 results）。
- 表格按 caption + 表头词元重合度取 Top N。
- **硬预算**：按得分装填证据，单篇总词数严格 ≤ `max_words`（默认 700），单段超预算直接按词边界截断 —— 下游 Token 成本从源头锁死。

**Tier-2 深度抽表（`ranker.deep_extract_with_provenance`）**

- **硬保护**：单批最多 5 篇，超出自动截断并记诊断。
- 逐篇检查 `has_fulltext`：未解析且有上传 PDF / `oa_pdf_url` 时自动调用解析器；无任何 PDF 则降级用摘要，坐标记为 `abstract#1` 并标 `source_type="abstract_fallback"`。
- 送模型的只有 `[p4#2]` / `[T1]` 标签 + 证据正文，**URL 与裸 DOI 一律擦成占位符**；模型按列返回 `{"value","evidence_ref"}`。
- **防幻觉核验**：逐条 `get_evidence_by_ref` 回查 SQLite —— 编造的坐标直接清空并标 `verified=false`，通过的坐标从数据库回填**真实原文原句 + 页码 + 章节**。
- 走 `llm_cache`（`task_type="deep_fulltext_eval"`），同文献 + 同列 + 同证据二次触发 **0 Token**；离线确定性兜底不写真实缓存。

UI：Step 3（两种模式）新增「🔬 全文深度抽表与句级溯源（限勾选 ≤5 篇）」，折叠区可为无 OA 的文献临时补传本地 PDF；结果分「深度证据表」（结论 + `[p4#2]` / `[T1]` / `[仅摘要]` 坐标徽章 + 核验状态）与「原文溯源核对区」（逐条原文原句、页码、章节，以及 Markdown 三线表 + 一键下载 `.csv`）。侧边栏本地库新增「已解析全文 / 表格数」两项统计。

## 学术共识/冲突雷达与草稿引文体检（M4）

**`core/analyzer.py`（≤350 行）· 共识/冲突雷达：1 次合并调用，0-Token 二次复用**

- **硬上限**：单批最多 8 篇（超出自动截断并记诊断），少于 2 篇直接返回友好提示，**0 次模型调用**。
- **证据压缩**：每篇优先取精排抽取到的核心结论，缺失则用摘要，统一裁到 **≤150 词**，并 `_scrub_urls` 擦除 URL 与裸 DOI。
- **单次结构化输出**：全部文献合并为 **1 次** `json_object` 请求，输出 `consensus_points`（结论 / 支撑编号 / 「强共识」「初步共识」/ 依据）、`conflict_points`（争议焦点 / 两侧立场与编号 / 五类归因 / 归因说明）、`research_gaps`（1~3 条）。
- **防幻觉**：模型只能给局部编号 `1..N`，越界编号（如 `[99]`）由 `_clean_refs` 过滤并计入 `filtered_refs`；编号到真实标题 / 年份 / DOI / landing_url 的映射由代码按 `papers` 对照表回填，两侧都没有合法编号的冲突条目直接丢弃。
- **缓存**：`task_type="consensus_conflict"`，同文献集合 + 同 topic 二次调用**命中缓存（0 Token）**；离线或调用失败走年份 / 方法标签分组的确定性兜底，且**不写真实缓存**。
- 报告由 `build_conflict_radar_markdown` 导出（共识表 + 冲突归因卡片 + 研究空白 + 编号对照）。

**`core/factcheck.py` · 草稿引文体检：越界 0 LLM，合法引用合并 1 次核验**

- **Step 1 · 纯正则（0 LLM）**：按中英文句号 / 换行切句，解析 `[1]`、`[1, 2]`、`[1-3]`、`[1–3]` 并展开为序号集合；`[99]` 这类越界编号**由代码直接判「越界引用」**，不消耗任何 Token。
- **Step 2 · 精准证据（0 LLM）**：有全文走 `core/local_rag.retrieve_evidence_bundle`（`top_k_chunks=2` / `top_k_tables=1` / `max_words=250`），否则降级摘要坐标 `abstract#1`；文本一律脱敏。
- **Step 3 · 单次批量核验**：所有合法 `(claim_id, ref_num)` 合并为 **1 次** `json_object` 请求（上限 15 条论断），四档枚举 `完全支持 / 部分支持·过度推断 / 与原文矛盾 / 证据不足`；`task_type="draft_factcheck"` 二次体检 **0 Token**。
- **Step 4 · 坐标核验与回填**：`evidence_ref` 逐条 `get_evidence_by_ref` 回查，编造的坐标（如 `p99#9`）清空并标 `verified=False`，通过的坐标回填**真实原文原句 + 页码 + 章节 + DOI / 链接**。
- 离线兜底按关键词重合度分档（宁可判「证据不足」也绝不断言矛盾），**不写真实缓存**；报告由 `build_factcheck_markdown` 导出。

UI：Step 3（两种模式）新增「⚖️ 学术共识与冲突雷达（限勾选 ≤8 篇）」——学界共识表、学术冲突与归因卡片、研究空白，可下载 `.md`；以及折叠区「🩺 草稿引文体检（核查 [1][2] 是否张冠李戴）」——自动绑定当前结果顺序并给出编号对照，粘贴草稿后按严重程度展示统计摘要与逐条核查卡片（含回查到的原文原句、页码与改写建议），可下载体检报告。

## 对外接口（v1.6）

### FastAPI（默认 `127.0.0.1:8502`）

```bash
.venv\Scripts\python.exe api_server.py     # 未配置 token 时仅允许本机调用
```

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 存活探针 + 当前配置摘要 + 鉴权模式 |
| GET | `/config` | 当前配置 + 每个字段的安全边界说明 |
| PATCH | `/config` | `{"patch": {...}}` 精确改，或 `{"instruction": "..."}` 自然语言改 |
| POST | `/config/undo` | 回退上一次配置修改 |
| POST | `/search/seed` | 种子 DOI/标题/检索式 → 结构化结果 + 真实链接 + 诊断摘要 |
| POST | `/search/outline` | 主题 → 大纲 + 分区配好的真实文献 + GB/T 7714 / APA 引文 |
| GET | `/storage/stats` | 本地库只读统计（文献数 / 缓存条数 / 👍👎 / 库体积）；库不可用时返回 `available:false` |
| POST | `/graph/snowball` | 零 LLM 引文滚雪球：`{"dois": [...]}` 或 `{"seeds": [...]}` → 后向共被引经典 + 前向最新施引（真实链接 + 诊断摘要） |
| POST | `/fulltext/extract` | 全文深度抽表：`{"paper_keys": [...]}` 或 `{"dois": [...]}` + `columns` → 结论 + 坐标 + 核验状态 + Markdown/CSV 表格 |
| POST | `/analyze/conflicts` | 共识/冲突雷达：`{"paper_keys"/"papers"/"dois"}` + `topic` → 共识点 + 冲突归因 + 研究空白 + 编号对照（≤8 篇、1 次调用） |
| POST | `/analyze/factcheck` | 草稿引文体检：`{"draft_text", "paper_keys"/"papers"}` → 逐条判定 + 核验后的原文 + 统计摘要（越界编号 0 Token） |
| POST | `/search/lookup` | 精准查单篇（0 LLM）：`{"query"}` 或 `{"queries": [...]}`（≤5 条）→ 匹配度 + 真实 DOI/OA PDF 链接 + 候选列表 |

鉴权：`.env` 里 `LITFINDER_API_TOKEN` 留空时只允许本机（`127.0.0.1`）免密调用；配置后所有受保护端点必须带 `Authorization: Bearer <token>`，否则 `401`。

```bash
curl -X POST http://127.0.0.1:8502/search/seed ^
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" ^
  -d "{\"seed_doi\":\"10.1038/nature12373\",\"requirement\":\"活细胞温度测量方法\"}"

curl -X POST http://127.0.0.1:8502/graph/snowball ^
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" ^
  -d "{\"dois\":[\"10.1038/nature12373\"],\"max_backward\":15,\"max_forward\":15,\"recent_years\":3}"

curl -X POST http://127.0.0.1:8502/fulltext/extract ^
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" ^
  -d "{\"paper_keys\":[\"doi:10.1038/nature12373\"],\"columns\":[\"样本量\",\"核心方法\"]}"

curl -X POST http://127.0.0.1:8502/analyze/conflicts ^
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" ^
  -d "{\"paper_keys\":[\"doi:10.1038/nature12373\",\"doi:10.1126/science.aaa1234\"],\"topic\":\"活细胞测温\"}"

curl -X POST http://127.0.0.1:8502/analyze/factcheck ^
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" ^
  -d "{\"draft_text\":\"精度可达 0.09 K[1]，但样本量偏小[2]。\",\"paper_keys\":[\"doi:10.1038/nature12373\",\"doi:10.1126/science.aaa1234\"]}"
```

### MCP（stdio，9 个工具）

```bash
.venv\Scripts\python.exe mcp_server.py
```

暴露 `get_config` / `update_config` / `search_by_seed` / `search_by_outline` / `snowball_citations` / `extract_fulltext_evidence` / `analyze_conflicts` / `check_draft_citations` / `lookup_paper`，内部直接复用 FastAPI 的同一套 runner。
官方 `mcp` 包 1.x 为 `FastMCP`、2.x 更名为 `MCPServer`，`mcp_server.py` 做了自适应导入，两种版本都能跑（本机实测 2.3.0 / Python 3.10）。

## 自检

9 套脚本、共 **901 项**断言，全部使用 `tmp_path` / `:memory:` 与 Mock LLM，不会污染 `data/litfinder.db`。逐套运行：

```bash
.venv\Scripts\python.exe check_fixes.py      # 44 项
.venv\Scripts\python.exe check_upgrade.py    # 89 项
.venv\Scripts\python.exe check_resources.py  # 55 项
.venv\Scripts\python.exe check_outline.py    # 102 项
.venv\Scripts\python.exe check_v13.py        # 配置中心 + 双通道接口
.venv\Scripts\python.exe check_m1_storage.py # SQLite 持久化 + FTS5 + 0-Token 缓存
.venv\Scripts\python.exe check_m2_graph.py   # 零 LLM 引文滚雪球 + 共被引挖掘
.venv\Scripts\python.exe check_m3_fulltext.py # 全文解析 + 表格还原 + 句级坐标核验
.venv\Scripts\python.exe check_m4_analyzer.py  # 共识/冲突雷达 + 草稿引文体检
.venv\Scripts\python.exe check_v161_quality.py # v1.6.1：直查 / Embedding 缓存 / SSRF 门禁 / 证据加固
.venv\Scripts\python.exe eval_benchmark.py     # 检索质量基准（离线，--mode hash|semantic）
```

## 已知环境限制

- Semantic Scholar 与 Europe PMC 在部分网络下不可达（`curl` 亦失败），此时对应路由会记「失败」并降级，属上游可用性问题，不影响主链路。
- GitHub 推送在部分代理环境下会被拦截（`github.com:443` 连接被断），本项目已验证可用 **GitHub Git Data API** 逐对象对齐提交与标签。
- PDF 解析耗时与页数线性相关，纯 CPU 串行；单篇 20MB / 15s 下载上限可在 `parse_pdf_to_fulltext` 入参处调整。

## 运行环境与依赖

- Python **3.10+**（本机实测 3.10 / Windows）。
- 核心依赖：`streamlit`、`fastapi` + `uvicorn`、`pydantic v2`、`httpx`、`PyMuPDF`、`pdfplumber`、`mcp`。
- 唯一必填配置：`.env` 中 `LLM_API_KEY`；`OPENALEX_EMAIL` 用于 OpenAlex 礼貌池，`LITFINDER_API_TOKEN` 用于对外接口鉴权（留空则仅本机可调）。
- 非敏感运行配置写入 `engine_config.json`，本地数据写入 `data/litfinder.db`，两者均已在 `.gitignore` 排除。

## 版本记录

| 版本 | 里程碑 | 主要变化 |
|---|---|---|
| v1.2 | 基础版 | 三步漏斗 + 三路召回 + 增量精排 + 资源抓取 |
| v1.3 | — | 配置中心、AI 调参、FastAPI / MCP 双通道 |
| v1.4 | M1 | 本地持久化、FTS5 检索、0-Token 缓存、反馈记忆 |
| v1.5 | M2 | 零 LLM 引文滚雪球（共被引 + 前向施引） |
| v1.5（同版延续） | M3 | 全文解析、表格还原、句级坐标溯源 |
| v1.6 | M4 | 共识/冲突雷达、草稿引文体检 |
| v1.6.1 | — | 精准查单篇（0 LLM）、语义 Embedding 缓存（float32 BLOB）、M4 证据硬门禁（强共识降级 + 支持/超范围两段式）、检索质量基准 |
| v2.0 | Phase A+B | 云端双模式鉴权（`cloud_guard.py`：站长口令 / 访客 BYOK / 免 Key，hmac 比对 + 5 次冷却）、多访客 SQLite 会话隔离与过期清理、SSRF 拦截（https + 内网段）、PDF 会话配额与 FIFO 淘汰、Embedding 响应体 5MB 硬上限、手机卡片视图（以文找文 & 主题大纲双模式）、Step 2 进阶折叠、Streamlit Cloud 部署配置 |

### 手机卡片视图（v2.0）

Step 3 结果区提供 `🖥️ 桌面表格` / `📱 手机卡片` 切换（以文找文与主题大纲两种模式均支持）：
卡片含标题 + 年份/期刊/被引徽章、前 4 项抽取结论（其余折叠）、真实 DOI / OA PDF 直链、
勾选框（联动导出与 M2/M3/M4）、👍/👎 反馈、单篇 GB/T 7714 引文复制；窄屏（≤768px）自动收窄边距、防按钮折行。
