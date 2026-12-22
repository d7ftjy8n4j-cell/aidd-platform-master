"""离线检查真实页面的换批、手动编辑及导出。用回显替身隔离预测计算。"""

import importlib
import json
from io import BytesIO

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from utils.batch_state import IMPORTED_MODE


@pytest.mark.parametrize("button", ["tl_alt_as_pending", "tl_alt_pubchem_send"])
def test_teaching_import_replaces_old_batch_but_keeps_training(monkeypatch, button):
    page = importlib.import_module("pages.page_teach_lab")

    def upload(*args, **kwargs):
        data = BytesIO(b"smiles\nCCO\nCCN\n")
        data.name = "batch.csv"
        return data

    monkeypatch.setattr(page.st, "file_uploader", upload)
    monkeypatch.setattr(page, "_render_result_extras", lambda *args, **kwargs: None)
    app = AppTest.from_string(
        "from pages.page_teach_lab import _render_alternative_sources\n"
        "_render_alternative_sources()"
    )
    state = app.session_state
    state["tl_alt_pubchem_df"] = pd.DataFrame({"smiles": ["CCN", "CCO"]})
    stale = ("pipeline_results", "pipeline_smiles_list", "pipeline_detail_selector",
             "pipeline_edited_smiles", "cluster_summary", "cluster_molecules",
             "cluster_mol_ids", "cluster_score_scores", "cluster_subset_sent")
    for key in stale:
        state[key] = "old"
    state["tl_rf_result"] = "trained"
    app.run(timeout=20)
    app.button(key=button).click().run()
    assert not app.exception
    expected = ["CCO", "CCN"] if button == "tl_alt_as_pending" else ["CCN", "CCO"]
    assert state["batch_smiles_list"] == expected
    assert state["pipeline_input_mode"] == IMPORTED_MODE
    assert all(key not in state for key in stale)
    assert state["tl_rf_result"] == "trained"


class EchoPipeline:
    def run_single_molecule(self, smiles, **kwargs):
        return {"smiles": smiles, "summary": {}}

    def results_to_dataframe(self, results):
        return pd.DataFrame([{"smiles": r["smiles"], "最终判定": "test"} for r in results])

    def generate_report(self, result, format):
        return result["smiles"]


@pytest.fixture
def pipeline(monkeypatch):
    page = importlib.import_module("pages.page_automated_pipeline")
    monkeypatch.setattr(page, "_get_pipeline", EchoPipeline)
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from utils.batch_state import replace_batch\n"
        "if 'send_batch' in st.session_state:\n"
        "    replace_batch(st.session_state, st.session_state.pop('send_batch'), 'clustering')\n"
        "from pages.page_automated_pipeline import page_automated_pipeline\n"
        "page_automated_pipeline()"
    )
    app.session_state["send_batch"] = ["CCO", "CCN"]
    app.run(timeout=20)
    assert not app.exception
    return app


def run_pipeline(app):
    button = next(b for b in app.button if "启动流程" in b.label)
    assert not button.disabled
    button.click().run(timeout=20)
    assert not app.exception
    assert app.get("download_button")


def test_replacement_same_size_resets_editor_results_and_downloads(pipeline, monkeypatch):
    app = pipeline
    page = importlib.import_module("pages.page_automated_pipeline")
    downloads = {}
    original = page.st.download_button

    def capture(*args, **kwargs):
        downloads[kwargs["mime"]] = kwargs["data"]
        return original(*args, **kwargs)

    monkeypatch.setattr(page.st, "download_button", capture)
    app.text_area(key="pipeline_edited_smiles").set_value("CCO\nCCC").run()
    run_pipeline(app)
    assert app.dataframe[0].value["smiles"].tolist() == ["CCO", "CCC"]
    downloads.clear()
    state = app.session_state
    state["cluster_summary"] = "origin"
    state["send_batch"] = ["CCN", "CCO"]
    app.run()
    assert state["cluster_summary"] == "origin" and state["cluster_subset_sent"]
    assert not app.exception
    assert app.text_area(key="pipeline_edited_smiles").value == "CCN\nCCO"
    assert not app.dataframe and not app.get("download_button") and not downloads
    run_pipeline(app)
    assert app.dataframe[0].value["smiles"].tolist() == ["CCN", "CCO"]
    assert downloads["text/markdown"].decode() == "CCN"
    assert pd.read_csv(BytesIO(downloads["text/csv"]))["smiles"].tolist() == ["CCN"]
    assert json.loads(downloads["application/json"])["smiles"] == "CCN"
    app.button(key="clear_pipeline_results").click().run()
    assert not app.exception and not app.get("download_button")


@pytest.mark.parametrize("edited", ["CCN\nCCO", "   \n"])
def test_manual_change_invalidates_outputs_and_honors_blank(pipeline, edited):
    app = pipeline
    run_pipeline(app)
    app.text_area(key="pipeline_edited_smiles").set_value(edited).run()
    assert not app.exception
    assert "pipeline_results" not in app.session_state
    assert not app.dataframe and not app.get("download_button")
    assert next(b for b in app.button if "启动流程" in b.label).disabled == (not edited.strip())


def test_radio_can_switch_back_to_imported(pipeline):
    app = pipeline
    app.radio[0].set_value("单个SMILES").run()
    app.button(key="pipeline_switch_to_imported_data").click().run()
    assert not app.exception
    assert app.radio[0].value == IMPORTED_MODE


def test_replacing_csv_in_pipeline_clears_previous_result(pipeline, monkeypatch):
    page = importlib.import_module("pages.page_automated_pipeline")
    content = b"smiles\nCCO\n"
    monkeypatch.setattr(page.st, "file_uploader", lambda *a, **kw: BytesIO(content))
    pipeline.radio[0].set_value("批量上传CSV").run()
    run_pipeline(pipeline)
    content = b"smiles\nCCN\n"
    pipeline.run()
    assert not pipeline.exception and not pipeline.get("download_button")
    assert "pipeline_results" not in pipeline.session_state
    assert pipeline.dataframe[0].value["smiles"].tolist() == ["CCN"]


def test_clustering_can_send_again_after_reclustering():
    app = AppTest.from_string(
        "from pages.page_clustering import show_clustering_page\n"
        "show_clustering_page()"
    )
    state = app.session_state
    state["batch_smiles_list"] = ["CCO", "CCN"]
    app.run(timeout=20)

    def click(label):
        next(b for b in app.button if label in b.label).click().run(timeout=20)
        assert not app.exception

    click("运行聚类")
    state["pipeline_results"] = ["old"]
    state["pipeline_edited_smiles"] = "old"
    click("代表分子送入分析")
    assert "pipeline_results" not in state and "pipeline_edited_smiles" not in state
    assert state["cluster_subset_sent"] and "cluster_summary" in state
    state["cluster_score_scores"] = "old"
    click("运行聚类")
    assert "cluster_score_scores" not in state
    assert any("代表分子送入分析" in b.label for b in app.button)
