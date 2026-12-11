"""Run the offline UI against the trained synthetic fixture, including widget reruns."""
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from creditrisk import config, model
from creditrisk.data import scenario_row, to_model_matrix


def test_analyst_can_change_score_ask_a_question_and_reset(trained, monkeypatch):
    bundle, artifacts = trained
    holdout_path = artifacts / "holdout.csv"
    monkeypatch.setattr(model, "load_bundle", lambda: bundle)
    monkeypatch.setattr(config, "HOLDOUT_PATH", holdout_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    original = pd.read_csv(holdout_path).iloc[[0]]

    def probability(edits):
        row = scenario_row(original, edits)
        matrix = to_model_matrix(row, bundle["category_levels"])
        return model.predict_proba(bundle, matrix)[0]

    assert app.metric[0].value == f"{probability({}):.1%}"
    app.multiselect[0].select("External credit score 2").run()
    app.number_input[0].set_value(0.01).run()
    expected = probability({"EXT_SOURCE_2": 0.01})
    assert app.metric[0].value == f"{expected:.1%}"
    app.text_input[0].set_value("What changed?").run()
    assert any(f"The current estimate is {expected:.1%}" in element.value for element in app.markdown)
    app.multiselect[0].set_value([]).run()
    assert app.metric[0].value == f"{probability({}):.1%}"
    app.button[0].click().run()
    assert not app.exception
    assert any("Source: template" in element.value for element in app.caption)
