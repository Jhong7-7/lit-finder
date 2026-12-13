<div align="center">

<img src="https://raw.githubusercontent.com/Jhong7-7/lit-finder/main/assets/mascot_hero.webp" width="150" alt="Lit Finder 吉祥物" />

# Lit Finder

**以文找文的学术文献检索与精排助手 —— 从一篇种子文献出发，找到该引的那几篇。**

[![Python](https://img.shields.io/badge/Python-3.10%2B-6D5BD0?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.65-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-EAB34B)](#-许可证)

### 👉 [在线体验：lit-finder.streamlit.app](https://lit-finder-ymuvenhtriaktocuwweuve.streamlit.app/)

</div>

---

## 第一次使用

随时点右下角的**学士猫**，它会根据当前标签和浏览位置推荐问题。选择问题查看步骤，点「换个问题」返回，点击外部或按 Esc 收起。想留出更多空间，可以「缩成小问号」。讲解使用内置文案，不会提交检索、上传文件或调用模型。

1. 打开「免费查单篇」，点击「试试示例：Random Forests」，或粘贴自己的 DOI、PMID、论文标题。示例会实际查询公开文献库。
2. 点击「加入工作台追引」，在结果下方的直查工作台查看参考文献和后续引用。可以跨多次查询加入最多 10 篇论文。
3. 想导出引文，点「加入篮子」；想找相似论文，点「用这篇找相似」，检查自动填好的信息后生成检索计划。也可以在「DOI / 标题找相似」里只填 DOI 或标题。

## ⚠️ 使用须知

| 事项 | 说明 |
|---|---|
| 🌏 **国内直连可能受限** | 在线体验部署在 Streamlit Community Cloud，部分国内网络无法直接打开，**需要科学上网**；若打不开，请改用下方「本地部署」在自己的电脑上运行。 |
| 🆓 **基础检索可直接用** | 不填任何 Key 也能用：0-LLM 精准查单篇、引文滚雪球、本地文献库检索、GB/T 7714 / APA 引文导出。 |
| 🔑 **完整 AI 功能需自备 Key** | 语义精排、大纲配文献、共识/冲突雷达、全文抽表、按需翻译等 AI 能力，需要在界面左侧填入**自己的 OpenAI 兼容 API Key**（如 DeepSeek），或在本地 `.env` 中配置。 |
| 🔒 **你的 Key 只留在你的会话里** | 访客 Key 仅存于浏览器会话内存，不写环境变量、不写配置文件、不写数据库。 |

---

## ✨ 核心功能

| 功能 | 说明 |
|---|---|
| 🔎 **三库聚合检索** | 并发召回 **OpenAlex**（主力底盘）+ **Semantic Scholar**（相似论文与引文网络）+ **PubMed**（生物医学补漏），单路失败自动降级不崩溃。 |
| 📑 **按文章提纲匹配文献** | 给出主题 → 生成可编辑大纲（每节含写作要点、文献倾向、英文检索词、HyDE 虚拟锚点）→ 按节分区召回与精排；改完写作要点可**单节一键重生成**检索词与锚点。 |
| 🎯 **单篇精查** | 按 DOI / PMID / 标题查找论文，选入独立的直查工作台，免费追踪引用。 |
| ⚖️ **多篇观点对比** | 共识/冲突雷达（≤8 篇合并 1 次调用）标注学界共识、争议焦点与研究空白，并对小样本强结论做异质性降级警示。 |
| 🔬 **全文拆解与句级溯源** | PDF 确定性解析 + 表格还原，每条结论附 `[p4#2]` / `[T1]` 坐标，可一键回查原文防幻觉。 |
| 🕸️ **引文滚雪球** | 后向捞共被引经典、前向追最新施引，全程 0 次模型调用。 |
| 📤 **一键导出引用** | **GB/T 7714** 与 **APA 7** 引文、对齐 `.bib`、CSV 结果表、带引文的大纲 Markdown。 |
| ✦ **术语可点释义** | 侧边栏参数旁的专有名词（OpenAlex / Top N / OA / 共被引 …）点一下就有通俗解释，手机可触控。 |

<div align="center">
<img src="https://raw.githubusercontent.com/Jhong7-7/lit-finder/main/assets/mascot_search.webp" width="110" alt="检索" />
<img src="https://raw.githubusercontent.com/Jhong7-7/lit-finder/main/assets/mascot_reading.webp" width="110" alt="阅读" />
<img src="https://raw.githubusercontent.com/Jhong7-7/lit-finder/main/assets/mascot_idea.webp" width="110" alt="洞察" />
<img src="https://raw.githubusercontent.com/Jhong7-7/lit-finder/main/assets/mascot_done.webp" width="110" alt="完成" />
</div>

---

## 🚀 本地部署

```bash
git clone https://github.com/Jhong7-7/lit-finder.git
cd lit-finder

python -m venv .venv
.venv\Scripts\activate          # Windows；macOS/Linux 用 source .venv/bin/activate
pip install -r requirements.txt

copy .env.example .env           # 填入 LLM_API_KEY 与 OPENALEX_EMAIL（不填也能跑 0-LLM 功能）
.venv\Scripts\python.exe -m streamlit run app.py
```

打开 <http://localhost:8501> 即可。Windows 用户也可直接双击 `scripts/start-litfinder.cmd` 启动。

> 唯一必填配置是 `.env` 里的 `LLM_API_KEY`（任意 OpenAI 兼容接口，默认 DeepSeek）；`OPENALEX_EMAIL` 用于 OpenAlex 礼貌池。完整 AI 功能也可以在界面左侧「🧩 访客自备 API Key」里临时填入。

### 部署到 Streamlit Community Cloud

1. 仓库已含 `.streamlit/config.toml`（上传上限 50MB、XSRF 防护、无使用统计）；
2. 在 App 设置 → Secrets 中参照 `.streamlit/secrets.toml.example` 填入 `LITFINDER_CLOUD_MODE` / `OWNER_PASSCODE` / `LLM_API_KEY` 等；
3. 三种身份：**站长**（口令解锁服务端 Key）／**访客 BYOK**（自备 Key，内网地址被 SSRF 拦截）／**访客免费**（0-LLM 功能全可用）。

#### 🎟️ 站长发码器（v2.3.1）

站长用 `OWNER_PASSCODE` 解锁后，侧边栏会多出一个「🎟️ 站长发码器」折叠区（**未解锁的访客看不到，页面也不会渲染任何密钥或口令**）。里面四套场景预设一键出码：

| 预设 | 有效期 | 每日共享额度 | 单会话防刷 | 免排队 |
|---|---|---|---|---|
| 👨‍🏫 老师 | 30 天 | 30 次 | 不限 | 是 |
| 💼 面试官 | 14 天 | 20 次 | 不限 | 是 |
| 🎓 同学 | 7 天 | 15 次 | 不限 | 否 |
| 🌐 朋友圈体验 | 3 天 | 50 次（全池熔断） | 5 次/会话 | 否 |

- 发码器与命令行 `scripts/gen_invite.py` 共用同一个签发函数（`core/vip_auth.generate_invite_token`），两边签出的码可以互验，不存在两套口径；
- 「单会话防刷」按**浏览器会话**（标签页级）计数，命中 SQLite 缓存与 0-LLM 精准直查都不扣次；超限时提示「您本次体验额度已用完」，而共享池见底时提示「今日共享体验额度已满」，两种都附带 0-LLM 出路；
  > 诚实说明：换个新标签页会拿到新会话、计数归零，所以它是「提高刷量成本」，不是绝对防护；真正的止损是下面那条每日共享熔断。朋友圈场景请**只发一枚码**（同一个 `account_id` 才共用 50 次池），重复发码等于各开一池。
- 配好 `LITFINDER_PUBLIC_URL`（如 `https://xxx.streamlit.app`）后发码器会自动拼出 `?invite=` 免输直链，也可以每次临时填写；
- 发码器会给出 `account_id`，把它加进 `LITFINDER_REVOKED_INVITES` 即可随时吊销；**v2.2 已签发的旧邀请码继续有效**（旧码不含 `psl` 键，按「不限单会话次数」解析）。

#### 🧺 文献篮子（v2.3.4）

四条检索路径（以文找文 / 主题大纲 / 精准查单篇 / 引文滚雪球 / 本地库）都能把文献「🧺 加入篮子」，攒够后回到侧边栏一次性处理：

- **引文零等待**：GB/T 7714 · APA 7 · BibTeX 即时切换，另有 `.ris` / `.bib` / `.csv` 单文件下载（Zotero / EndNote / NoteExpress 可直接导入）；
- **双轨批量下载**：
  - 本地模式「💾 直接下载到本地文件夹」——PDF 落到你指定目录的 `pdfs/`，单篇 50MB、不限篇数；
  - 云端模式「📦 打包下载 (.zip)」——**纯内存临时打包，绝不写服务器磁盘**，限 15 篇 / 单篇 15MB，超出部分只进清单与引文文件；
- **严格防伪校验**：只有响应以 `%PDF-` 开头才算下载成功，期刊反爬返回的登录页一律判失败并写进 `下载清单.md`（逐篇标 ✅ / 🔒 需机构权限 / ⚠️ 失败）；
- **⚡ 0 流量本地直下包**：几 KB 的 ZIP，内含 `references.ris` / `urls.txt` / `download_pdfs.py`（纯标准库，无需装依赖、无需 API Key），回本机连校园网 VPN 就能批量拉全文；
- 篮子按 `paper_key`（DOI 优先）去重，**换检索词、重新生成计划或大纲都不会清空**，只有「清空篮子」或「重置会话」才清。

---

## 📂 目录结构

```
app.py                 Streamlit 入口（保持此文件名，Streamlit Cloud 主入口）
requirements.txt       依赖清单
README.md / .gitignore / .env.example / .streamlit/
core/                  功能模块（全部业务逻辑）
  ├─ schemas.py            Pydantic 模型（候选文献 / 检索计划 / 评估 / 大纲 / 雷达载荷）
  ├─ retrievers.py         三路并发召回、硬过滤漏斗、诊断、分区召回
  ├─ ranker.py             Embedding 粗排、增量精排、分区精排、单节重生成、BibTeX
  ├─ parser.py             上传文档双轨解析（DOI 轨道 / 正文轨道）
  ├─ exporters.py          GB/T 7714 与 APA 7 引文、对齐 .bib、大纲 Markdown
  ├─ report.py / diagnostics.py   报告拼装与脱敏诊断
  ├─ config_manager.py     配置中心 EngineConfig（钳位补丁 / 撤销栈 / AI 调参）
  ├─ cloud_guard.py        云端双模式鉴权、SSRF 拦截、PDF 会话配额
  ├─ storage.py            SQLite 持久化 + FTS5 检索 + 0-Token 缓存（全项目唯一写 SQL 处）
  ├─ graph.py              零 LLM 引文滚雪球（共被引 + 前向施引）
  ├─ fulltext.py / local_rag.py   确定性全文解析 + 本地证据路由
  ├─ analyzer.py / factcheck.py   共识冲突雷达 + 草稿引文体检
  ├─ translate.py          按需学术翻译（术语保真 + 缓存）
  ├─ ui_theme.py / glossary.py    星辉纸感主题 + 吉祥物加载 + 术语词典
assets/                吉祥物与图标（由 scripts/prepare_mascots.py 生成）
scripts/               辅助脚本
  ├─ prepare_mascots.py    吉祥物去白底与裁切管线
  ├─ api_server.py         对外 FastAPI 服务（127.0.0.1:8502）
  ├─ mcp_server.py         对外 MCP 工具壳（stdio）
  ├─ eval_benchmark.py     检索质量基准（Recall@10 / P@10 / MRR / NDCG@10）
  ├─ smoke_test.py         冒烟测试
  ├─ gen_invite.py         特邀邀请码签发（v2.3.1：与网页发码器同一口径）
  ├─ sandbox_v22.py        云端环境沙盒实测（v2.2）
  ├─ check_cloud_boot.py   部署前云端冷启动自检
  └─ start-litfinder.cmd   Windows 一键启动
tests/                 15 套回归自检（共 1490 项断言）
```

---

## 🧭 三步流程

1. **Step 1 · 给种子**：上传 PDF（自动提 DOI/标题）或直接输入 DOI / 标题 / 主题；也可切到「按主题/大纲找文献」。
2. **Step 2 · 定口径**：可编辑检索式、硬条件（年份/语言/最少被引）、保留轴/剥离轴、HyDE 虚拟锚点；大纲模式下可逐节改写作要点并一键重生成检索词与锚点。
3. **Step 3 · 看结果**：表格/手机卡片切换，勾选 + 👍/👎 触发增量重排；导出 CSV / BibTeX / 引文，并可继续做滚雪球、全文抽表、共识雷达与引文体检。

---

## 🛡️ 设计红线

| 红线 | 实现方式 |
|---|---|
| URL / DOI 绝不经手 LLM | 检索层按 `internal_id` 保管链接，LLM 载荷走白名单剔除链接字段，精排后由代码回填 |
| 防幻觉 | 精排只依据标题/摘要（未提及输出「摘要未提及」）；全文抽表只依据 `[p4#2]` / `[T1]` 证据且坐标必须回查 SQLite 成功才回填原文 |
| 成本可控 | 所有模型路径接 `llm_cache`，同输入二次触发 **0 Token**；M2 严格 0 次调用，M3 解析 0 次、M4 ≤8 篇合并 1 次 |
| 单路容错 | 任一数据源超时/报错被捕获、记诊断、降级使用其余源，不整次崩溃 |
| 诊断脱敏 | 密钥经 `mask_secrets()` 遮蔽后才允许展示/复制 |

---

## 📚 模块能力速览

<details>
<summary><b>M2 · 零 LLM 引文滚雪球</b>（点击展开）</summary>

`core/graph.py`：全程 0 次大模型调用，只走 OpenAlex 免费接口 + 本地边缓存。

- 后向**共被引经典**（`overlap_count ≥ 2` 标共被引经典）+ 前向**最新施引**（近 3 年，可放宽时间窗补 1 次）；
- 输入种子绝不回流，跨向重复只保留后向，`paper_key` 全域唯一；
- 挖出的文献自动沉淀进本地库，失败原因逐条写入诊断。
</details>

<details>
<summary><b>M3 · 全文解析与句级溯源</b>（点击展开）</summary>

`core/fulltext.py` + `core/local_rag.py`：**全文解析**、表格还原与证据路由全部 0 次模型调用。

- 章节状态机切段（遇 References 停止入库），每段生成 `p{页码}#{段序}` 坐标；pdfplumber 还原三线表并编号 `T1/T2…`；
- 下载与上传的 PDF 都写系统临时目录，`finally` 里无条件**删除**临时文件，服务器不堆积半成品；
- Tier-2 抽表每批 ≤5 篇合并 1 次，编造坐标直接清空并标 `verified=false`。
</details>

<details>
<summary><b>M4 · 共识/冲突雷达与草稿引文体检</b>（点击展开）</summary>

`core/analyzer.py` + `core/factcheck.py`：

- 雷达 ≤8 篇 × ≤150 词合并 1 次调用，输出**共识**点、冲突归因与研究空白；模型只给局部编号，越界编号由代码过滤，标题/年份/DOI 全部代码回填；
- **引文体检**先正则判越界（0 Token），合法引用合并 1 次核验，逐条坐标回查原文；
- 离线或失败走确定性兜底，且兜底结果不写真实缓存。
</details>

<details>
<summary><b>v1.6.1 · 精准直查 / 语义 Embedding / 证据硬门禁</b>（点击展开）</summary>

- 0-LLM 精准查单篇（DOI / PMID / 标题），同步进工作台；
- Embedding 向量缓存（float32 BLOB）+ 远程失败自动降级本地哈希向量；
- M4 强共识降级 + 支持/超范围两段式判定；`eval_benchmark.py` 提供检索质量基准。
</details>

<details>
<summary><b>v2.0 · 云端双模式与安全加固</b>（点击展开）</summary>

- `cloud_guard.py`：站长口令（hmac 比对 + 5 次错误冷却）/ 访客 BYOK / 免 Key 三态；
- 多访客 SQLite 会话隔离与过期清理、SSRF 拦截（仅公网 https）、PDF 会话配额与 FIFO 淘汰、Embedding 响应体 5MB 硬上限；
- 手机卡片视图（以文找文与主题大纲双模式），窄屏自动收窄防溢出。
</details>

---

## 🔌 对外接口（v1.6）

### FastAPI（默认 `127.0.0.1:8502`）

```bash
.venv\Scripts\python.exe scripts/api_server.py     # 未配置 token 时仅允许本机调用
```

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 存活探针 + 配置摘要 + 鉴权模式 |
| GET / PATCH | `/config` | 读取配置 / 精确或自然语言修改（越界自动钳位） |
| POST | `/config/undo` | 回退上一次配置修改 |
| POST | `/search/seed` | 种子 DOI/标题/检索式 → 结构化结果 + 真实链接 + 诊断摘要 |
| POST | `/search/outline` | 主题 → 大纲 + 分区配好的真实文献 + GB/T 7714 / APA 引文 |
| POST | `/search/lookup` | 精准查单篇（0 LLM），≤5 条查询 |
| GET | `/storage/stats` | 本地库只读统计 |
| POST | `/graph/snowball` | 零 LLM 引文滚雪球（后向共被引 + 前向施引） |
| POST | `/fulltext/extract` | 全文深度抽表：结论 + 坐标 + 核验状态 + Markdown/CSV 表格 |
| POST | `/analyze/conflicts` | 共识/冲突雷达（≤8 篇、1 次调用） |
| POST | `/analyze/factcheck` | 草稿引文体检（越界编号 0 Token） |

鉴权：`.env` 中 `LITFINDER_API_TOKEN` 留空时仅本机免密调用；配置后需带 `Authorization: Bearer <token>`。

### MCP（stdio，9 个工具）

```bash
.venv\Scripts\python.exe scripts/mcp_server.py
```

暴露 `get_config` / `update_config` / `search_by_seed` / `search_by_outline` / `snowball_citations` / `extract_fulltext_evidence` / `analyze_conflicts` / `check_draft_citations` / `lookup_paper`。

---

## ✅ 自检

15 套脚本共 **1490 项**断言，全部使用临时目录 / `:memory:` 与 Mock LLM，不污染本地库：

```bash
.venv\Scripts\python.exe tests/check_fixes.py            # 44 项 基础回归
.venv\Scripts\python.exe tests/check_m1_storage.py       # 71 项 持久化 / FTS5 / 0-Token 缓存
.venv\Scripts\python.exe tests/check_m2_graph.py         # 111 项 引文滚雪球
.venv\Scripts\python.exe tests/check_m3_fulltext.py      # 163 项 全文解析与句级溯源
.venv\Scripts\python.exe tests/check_m4_analyzer.py      # 128 项 共识雷达与引文体检
.venv\Scripts\python.exe tests/check_outline.py          # 121 项 大纲配文献与引文
.venv\Scripts\python.exe tests/check_v23_basket.py       # 57 项 文献篮子 / 双轨下载 / 直下包
.venv\Scripts\python.exe tests/check_outline_regen.py    # 37 项 单节重生成
.venv\Scripts\python.exe tests/check_resources.py        # 55 项 资源抓取
.venv\Scripts\python.exe tests/check_upgrade.py          # 89 项 增量回归
.venv\Scripts\python.exe tests/check_v13.py              # 147 项 配置中心与双通道接口
.venv\Scripts\python.exe tests/check_v161_quality.py     # 85 项 直查 / Embedding / SSRF 门禁
.venv\Scripts\python.exe tests/check_v20_cloud.py        # 105 项 云端鉴权与配额
.venv\Scripts\python.exe tests/check_v21_ui.py           # 101 项 UI 主题 / 吉祥物 / 术语
.venv\Scripts\python.exe tests/check_v22_vip.py          # 176 项 特邀账户 / 发码器 / 防刷 / 名额池
```

部署前再跑一次云端冷启动自检（不联网、不改仓库，覆盖「云端 ImportError」四类成因）：

```bash
.venv\Scripts\python.exe scripts/check_cloud_boot.py      # 50 项 依赖声明 / 符号一致 / 循环导入 / 冷启动
```

---

## 🧩 已知环境限制

- Semantic Scholar 与 Europe PMC 在部分网络下不可达，对应路由会记「失败」并降级，不影响主链路；
- PDF 解析耗时与页数线性相关（纯 CPU 串行），单篇下载上限可在入参处调整；
- 在线体验受 Streamlit Community Cloud 可用性影响，国内网络可能需要科学上网。

## 📄 许可证

本项目以 MIT 许可证发布，欢迎同学提 Issue 与 PR。

## 🙋 反馈

发现问题或想要新功能，欢迎直接提 Issue：**[新建 Issue](https://github.com/Jhong7-7/lit-finder/issues/new/choose)**（已配置 Bug 报告与功能建议模板）。
