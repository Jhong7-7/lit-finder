"""学士猫：按当前页面提供帮助。组件只接收预写的说明和插图。"""
import base64
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from core.ui_theme import get_mascot_asset


_ASSETS = Path(__file__).resolve().parent.parent / "assets"
_GUIDE = dict(
    html="""
    <button id="cat" popovertarget="guide" aria-label="学士猫：查看本页帮助"
            title="点我看本页帮助" aria-haspopup="dialog">
      <img alt="" draggable="false" hidden>
      <span aria-hidden="true">?</span>
    </button>
    <section id="guide" role="dialog" aria-labelledby="name" popover="auto">
      <div class="paper">
        <header>
          <strong id="name">学士猫</strong>
          <span id="topic"></span>
          <button class="close" popovertarget="guide" popovertargetaction="hide"
                  aria-label="关闭帮助" title="关闭（Esc）">×</button>
        </header>
        <div id="menu">
          <p id="intro"></p>
          <div id="options"></div>
        </div>
        <div id="answer" hidden>
          <strong id="question" tabindex="-1"></strong>
          <p id="explanation"></p>
          <button id="back">‹　换个问题</button>
        </div>
        <footer><button id="size"></button></footer>
      </div>
    </section>
    """,
    css=(_ASSETS / "guide.css").read_text(encoding="utf-8"),
    js=(_ASSETS / "guide.js").read_text(encoding="utf-8"),
)


@lru_cache(maxsize=6)
def _portrait(pose: str) -> str:
    """只发送小尺寸透明图；素材损坏或缺失时仍有问号按钮。"""
    path = get_mascot_asset(pose)
    if not path:
        return ""
    try:
        with Image.open(path) as image:
            image.thumbnail((190, 220), Image.Resampling.LANCZOS)
            buf = BytesIO()
            image.save(buf, format="WEBP", quality=90)
        return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except (OSError, ValueError, KeyError):
        return ""


_EXPORT = ("怎么导出到 Zotero？",
           "点论文旁的「加入篮子」，再展开左侧「文献篮子」，下载 .ris 或 .bib 文件。在 Zotero 中选「文件 → 导入」并打开它。手机上先展开侧边栏。")
_CITE = ("参考文献和后续引用有什么区别？",
         "参考文献是这篇论文引用过的研究，适合追溯方法来源。后续引用是后来引用它的研究，适合看方法有哪些新用法。")
_DIRECTION = ("只想借鉴方法，不限研究对象？",
              "展开「指定参考方向」，选「研究方法与模型」。在需求里写清想借鉴的特征，例如“用随机森林，并做外部验证，不限疾病”。")
_SCAN = ("扫描版 PDF 识别不了怎么办？",
         "试着在 PDF 中选中一段文字。如果选不中，先用 OCR 识别文字，或改用「DOI / 标题找相似」，不必上传文件。")
_ACCESS = ("哪些功能可以免费用？",
           "查单篇、追踪引用和导出引文都不需要 API Key。云端的 AI 大纲、翻译和全文分析需要在左侧输入邀请码，或使用自己的 API Key。")
_FEW = ("结果太少怎么办？",
        "回到筛选条件，先放宽年份、取消「必须有摘要」，再试着减少检索词。若仍没有结果，展开诊断详情，看看是数据源没有返回，还是结果被筛掉了。")
_VERIFY = ("怎么核对 AI 提取的结论？",
           "在「全文深度抽表」里展开原文溯源。p4#2 表示第 4 页第 2 个文本块，T1 表示表格。坐标说明找到了原文，引用前还要核对原句、数字和适用范围。")
_MATCH = ("没精确命中怎么办？",
          "去掉作者、年份和编号，只保留论文原题。还没找到时，试试 DOI 链接或 PMID。标题相似不一定是同一篇，请核对作者、年份和 DOI。")
_WORK = ("工作台和文献篮子有什么区别？",
         "加入工作台追踪引用，最多一起查 10 篇。加入篮子则是把不同检索里的论文攒起来，最后一起导出。两处可以同时保存同一篇。")


def _section(label, intro, *questions):
    return {"label": label, "intro": intro, "questions": questions}


def guide_sections(page: str, state, *, free: bool = False) -> dict:
    """首项是标签页的默认帮助，其余项通过正文标题的锚点定位。"""
    if page == "lobby":
        return {"start": _section("等候进入", "现在席位已满。等有空位后就能开始检索。",
            ("怎么知道有没有空位？", "点「刷新看看有没有空位」。页面显示的空闲时间到了，长时间没有操作的席位会自动释放。"),
            ("有邀请码怎么用？", "展开「站长 / 特邀通道」，输入邀请码并验证。部分邀请码仍需等到有空位。"))}
    if page == "left":
        return {"start": _section("已离开", "你已经让出了云端席位。",
            ("怎么继续使用？", "点击「重新排队进入」。如果当前已满，可以在等候页查看空位。"))}
    if page == "lookup":
        queries = (state.get("lookup_result") or {}).get("queries") or []
        if not queries:
            main = _section("免费查单篇", "你好，我是学士猫。手里有一篇论文？我来带你找到它，再看看谁引用了它。",
                ("第一次用，从哪开始？", "点「试试示例：Random Forests」就会查一篇真实论文。找到结果后，点「加入工作台追引」，再往下看直查工作台。"),
                ("DOI、PMID 和标题怎么填？", "三选一就行。可以粘贴 doi.org 链接、PubMed 的纯数字编号或完整论文标题。批量查时每行一篇，最多 5 篇。"),
                _WORK, _ACCESS)
        elif any(not q.get("exact_hit") for q in queries):
            main = _section("核对结果", "有些条目没有精确匹配。先确认是不是你要找的那篇。", _MATCH, _WORK, _EXPORT)
        else:
            main = _section("查到论文了", "接下来可以查引用、找相似研究，或者收进文献篮子。", _WORK,
                ("如何找相似论文？", "点「用这篇找相似」。标题和 DOI 会自动填好，按需指定参考方向后，点「生成检索计划」。"),
                _EXPORT, _MATCH)
        sections = {"start": main}
        if state.get("lookup_rows"):
            sections["lf-workspace"] = _section("直查工作台", "点「查参考文献和后续引用」，就能沿着引用关系继续找论文。",
                _CITE, ("怎么一起追踪多篇？", "继续在上面的输入框查其他论文，逐篇加入工作台。要排除某篇，点标题旁的「移出」，再重新查引用。"),
                _WORK, _EXPORT)
        scope = "lookup"
    elif page == "topic":
        sections = {"start": _section("按主题找文献", "给我一个研究主题，先拟大纲，再给每一节找论文。",
            ("题目怎么写更具体？", "写出研究对象、问题和范围。例如“过去五年，机器学习在老年人跌倒风险预测中的应用”。有明确时间要求时，再设置年份筛选。"),
            ("要不要按大纲分节？", "写综述时建议勾选，方便给不同章节分配论文。只想找一组同主题的论文时，可以取消勾选。"),
            _ACCESS)}
        sections["lf-outline"] = _section("修改大纲", "展开每一节，检查写作要点和英文检索词，再按大纲配文献。",
            ("改了要点后还要做什么？", "点本节的「按要点重生成关键词与锚点」，或直接修改英文检索词。确认后点「按大纲召回并配文献」。"),
            ("虚拟锚点摘要是什么？", "它是你希望找到的论文的示例摘要，用于判断内容是否相似。它不是真实文献，不能当作证据引用。"), _FEW)
        sections["lf-sections"] = _section("分节结果", "每节都能单独查看，也可以下载带统一引文编号的大纲。",
            ("怎么把大纲带走？", "在分节列表下方点「下载带引文大纲 (.md)」。同时下载对齐的 .bib，可以用相同编号整理文献。"), _EXPORT, _FEW)
        scope = "outline"
    else:
        if page == "file":
            main = _section("上传找相似", "上传一篇参考论文，就能从正文里提取检索词。只想借鉴某种方法也可以。",
                ("支持哪些文件？", "可以上传带文本层的 PDF，或 TXT、Markdown 文件。确认识别出的论文信息后，点「生成检索计划」。"),
                _DIRECTION, _SCAN)
        else:
            main = _section("找相似论文", "填写 DOI 或完整标题就能开始。想缩小范围时，再补充检索需求。",
                ("和免费查单篇有什么不同？", "查单篇是找回原文，这里是用一篇论文找更多相似研究。点「生成检索计划」，检查检索词后再开始检索。"),
                _DIRECTION, ("查不到 DOI 怎么办？", "把 DOI 链接复制完整，去掉末尾的标点。也可以清空 DOI，直接粘贴论文原题。"))
        sections = {"start": main}
        sections["lf-plan"] = _section("确认检索计划", "先看看检索词是否抓住了重点。确认后点「检索并排序」。",
            ("怎样改检索词？", "优先保留两三个能代表主题或方法的关键词，例如 random forest 和 external validation。搜得太少时先去掉次要限定词。"),
            ("哪些筛选条件会生效？", "展开「年份、语言和更多筛选条件」查看。年份填 0 表示不限；语言可以填 en 或 zh。标注「未生效」的建议不会自动过滤。"), _DIRECTION)
        sections["lf-results"] = _section("对比文献", "先看相关度和方法，再勾选要导出或深入分析的论文。",
            ("怎么让结果更符合需求？", "给想多看的论文点 👍，给不相关的点 👎，然后点「应用 👍/👎 纠偏重排」。"),
            _FEW, _EXPORT, _CITE)
        sections["lf-export"] = _section("导出文献", "勾选「导出」列，再选择要保存的格式。",
            ("CSV 和 BibTeX 怎么选？", "想在表格里比较研究方法和数据，选 CSV。想在 LaTeX 里引用论文，选 BibTeX。只需要引文文本时，在下方切换引文样式并复制。"),
            _EXPORT, ("怎么下载多篇全文？", "将勾选的论文加入左侧篮子，展开「文献篮子」并选择全文下载。能下载哪些论文取决于是否有可用的开放全文链接。"))
        scope = "seed"
    if scope != "lookup":
        sections[f"lf-snow-{scope}"] = _section("引文滚雪球", "从已选论文出发，沿着引用关系找更多研究。这个步骤不消耗模型额度。",
            _CITE, ("如何选择起点？", "优先使用勾选的论文，最多 10 篇；没勾选时取当前结果的前 5 篇。优先选有 DOI 的论文。"), _EXPORT)
    if not free or page != "lookup":
        sections[f"lf-evidence-{scope}"] = _section("全文与证据", "最多选 5 篇做全文抽表。留意结果标的是全文，还是仅摘要。", _VERIFY,
            ("找不到开放全文怎么办？", "展开补传 PDF 的区域，先选对应论文，再上传你手里的 PDF。如果只有摘要，缺失信息请到全文里确认。"), _ACCESS)
        sections[f"lf-radar-{scope}"] = _section("观点与引文", "雷达用来对比不同论文的观点，引文体检用来核对自己的草稿。",
            ("怎么看待共识和分歧？", "先核对支撑论文的数量，再比较研究人群、设计和测量方法。少数论文结果一致，不代表整个领域都有共识。"),
            ("怎么核查草稿？", "展开「草稿引文体检」，对照编号表把草稿里的引用改成 [1] 或 [1, 2]，再开始体检。逐条核对证据和原句。"), _VERIFY)
    return sections


def render_guide(page: str, *, free: bool = False) -> None:
    sections = guide_sections(page, st.session_state, free=free)
    pose = {"file": "reading", "meta": "search", "topic": "idea",
            "lobby": "empty", "left": "done"}.get(page, "hero")
    # 组件注册表属于当前 Streamlit runtime，不能跨 runtime 复用挂载函数。
    cat = st.components.v2.component("scholar_cat", **_GUIDE)
    cat(key="lf_guide", data={"sections": sections, "image": _portrait(pose)})
