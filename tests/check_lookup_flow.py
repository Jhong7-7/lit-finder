"""直查到追引 / 找相似的页面回归。替换外部查询，不需要网络或模型。"""
import os
import sys
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import graph, retrievers, storage
from core.schemas import PERSPECTIVES, SnowballResult

DOI = "10.1023/a:1010933404324"
PAPER = dict(paper_key=f"doi:{DOI}", doi=DOI, title="Random Forests", year=2001,
             match_label="精确匹配", match_score=1.0)


def first_button(app, prefix):
    return next(b for b in app.button if str(b.key).startswith(prefix))


def run():
    with (patch.dict(os.environ, LITFINDER_SKIP_DOTENV="1", LITFINDER_CLOUD_MODE="1",
                     LLM_API_KEY="", LITFINDER_CONFIG_PERSIST="0"),
          patch.object(storage, "get_session_db_path", return_value=":memory:"),
          patch.object(storage, "cleanup_stale_session_dbs"),
          patch.object(retrievers, "lookup_paper_exact") as lookup,
          patch.object(graph, "run_citation_snowball") as snow):
        lookup.return_value = dict(query=DOI, candidates=[PAPER], exact_hit=True)
        snow.return_value = SnowballResult(resolved_seeds_count=1)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        assert not app.exception, app.exception
        assert "免费查单篇" in app.session_state["search_tab"]
        assert app.selectbox(key="preset_sel").value == "general"
        app.selectbox(key="preset_sel").select("medical_ai").run()
        assert app.session_state["preset"] == "medical_ai"
        assert app.text_area(key="cols_area").value.splitlines() == PERSPECTIVES["medical_ai"].extraction_columns

        app.button(key="btn_lookup_example").click().run()
        assert lookup.await_args.args[0].lower() == DOI
        first_button(app, "lk_add_").click().run()
        assert not app.exception and app.session_state["stage"] == 1
        app.button(key="btn_snowball_lookup").click().run()
        assert snow.await_args.args[0] == [{"doi": DOI, "title": PAPER["title"]}]
        assert app.session_state["snowball_result"] is None
        assert app.session_state["lookup_analysis"]["snowball_result"].resolved_seeds_count == 1

        app.text_area(key="lookup_input").set_value(f"{DOI}\n{DOI}")
        app.button(key="btn_lookup").click().run()
        assert not app.exception, app.exception
        assert len(app.session_state["lookup_rows"]) == 1
        first_button(app, "lk_basket_").click().run()
        first_button(app, "lk_remove_").click().run()
        assert not app.session_state["lookup_rows"] and len(app.session_state["paper_basket"]) == 1
        assert "lookup_analysis" not in app.session_state

        first_button(app, "lk_seed_").click().run()
        assert "找相似" in app.session_state["search_tab"]
        assert app.text_input(key="seed_title_in").value == PAPER["title"]
        app.text_input(key="seed_title_in").set_value("")
        app.text_input(key="seed_doi_in").set_value("https://doi.org/10.1023/A:1010933404324")
        app.button(key="btn_plan").click().run()
        assert not app.exception, app.exception
        assert app.session_state["submitted_doi"] == DOI
        assert "random" in app.text_area(key="plan_query").value.lower()
        assert not lookup.await_args.kwargs["enrich_pdf"]

        app.text_area(key="plan_query").set_value("forest prediction").run()
        app.session_state["search_tab"] = app.tabs[0].label
        app.run()
        assert not any(a.key == "plan_query" for a in app.text_area)
        app.session_state["search_tab"] = app.tabs[1].label
        app.run()
        assert app.text_area(key="plan_query").value == "forest prediction"

        lookup.return_value = {"candidates": []}
        # AppTest 的 Tab 不是交互控件，模拟下一次提交时浏览器发回的活动标签。
        app.session_state["search_tab"] = app.tabs[1].label
        app.text_input(key="seed_doi_in").set_value("10.1000/missing")
        app.button(key="btn_plan").click().run()
        assert any("核对 DOI" in w.value for w in app.warning)
        assert app.session_state["submitted_doi"] == DOI
        app.session_state["search_tab"] = app.tabs[1].label
        app.text_input(key="seed_doi_in").set_value("")
        app.text_input(key="seed_title_in").set_value("Prediction models")
        app.button(key="btn_plan").click().run()
        assert app.session_state["submitted_title"] == "Prediction models"
        assert not app.exception, app.exception
        print("PASS 直查、示例、工作台追引、去重、预设、DOI / 标题计划、跨标签编辑")


if __name__ == "__main__":
    run()
