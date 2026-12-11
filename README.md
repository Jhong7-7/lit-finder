# lit-finder · 以文找文文献搜索引擎

以一篇种子文献（DOI / 标题 / 上传 PDF）为起点，做「以文找文」召回，再按个人化的方法 / 数据口径精排，并支持指定「参考方向」做定向对齐检索。

- 前端：Streamlit（三步漏斗式交互）
- 后端：OpenAlex / Semantic Scholar / PubMed 三路并发召回 + Embedding 粗排 + LLM 结构化精排
- 模型：任意 OpenAI 兼容接口（默认 DeepSeek）

## 设计红线

| 红线 | 实现方式 |
|---|---|
| URL / DOI 绝不经手 LLM | 检索层按 `internal_id` 保管 `landing_url` / `oa_pdf_url`，`PaperCandidate.to_llm_payload()` 走白名单剔除链接字段；精排后由 `backfill_urls()` 按 `internal_id` 回填；跨篇总结另经 `_scrub_urls()` 把正文网址替换为 `[链接已移除]` |
| 防幻觉抽表 | Structured Outputs（Pydantic Schema）+ Prompt 硬性规定只依据摘要，未提及字段必须原样输出 `摘要未提及` |
| 单路容错 | 任一路超时/报错被捕获、记 warning、降级使用其余源，不整次崩溃 |
| 增量精排 | Rocchio（`q + 0.7*mean(pos) - 0.5*mean(neg)`）重排后，仅对「新进入 Top N 且未评估」的文献补跑精排，复用缓存 |
| 诊断脱敏 | `Diagnostics` 统一记录路由状态/HTTP 码/失败原因，密钥经 `mask_secrets()` 遮蔽后可一键复制 |

## 目录结构

```
app.py              Streamlit 三步界面 + 会话状态与版本戳
schemas.py          Pydantic 模型（PaperCandidate / SearchPlan / PaperEvaluation / ResultRow）
retrievers.py       三路召回、硬过滤漏斗、诊断、按需资源抓取
ranker.py           粗排、增量精排、跨篇总结、BibTeX、URL 回填
parser.py           上传文档双轨解析（DOI 轨道 / 正文轨道，PyMuPDF）
report.py           选中文献报告拼装（Part1 总结 + Part2 真实链接）
diagnostics.py      诊断构建与渲染（人话摘要 + 脱敏 JSON）
check_fixes.py      44 项基础回归
check_upgrade.py    89 项增量回归（上传、参考方向、版本戳）
check_resources.py  55 项资源抓取与总结回归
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

## 自检

```bash
.venv\Scripts\python.exe check_fixes.py      # 44 项
.venv\Scripts\python.exe check_upgrade.py    # 89 项
.venv\Scripts\python.exe check_resources.py  # 55 项
```

## 已知环境限制

- Semantic Scholar 与 Europe PMC 在部分网络下不可达（`curl` 亦失败），此时对应路由会记「失败」并降级，属上游可用性问题，不影响主链路。
