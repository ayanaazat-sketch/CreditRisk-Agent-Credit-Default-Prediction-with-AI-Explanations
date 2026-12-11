import pandas as pd

from creditrisk.agent import ClientCase, check_faithfulness, explain, gemini_explanation, make_tools, template_explanation
from creditrisk.evaluate import run_agent_eval, summarize

CASE = ClientCase(probability=0.2341, band="high", reasons=[
    {"feature": "EXT_SOURCE_MEAN", "label": "Average external credit score", "value": "0.210", "shap": 0.9, "direction": "increases risk"},
    {"feature": "ANNUITY_INCOME_RATIO", "label": "Yearly payment / income", "value": "0.350", "shap": 0.4, "direction": "increases risk"},
])


def test_template_is_faithful():
    t = template_explanation(CASE)
    c = check_faithfulness(t, CASE)
    assert c["passed"] and c["reasons_covered"] == 2


def test_checker_flags_invented_feature_and_wrong_probability():
    bad = "Default probability is 40.0%. Main reason: Annual income is low and Education."
    c = check_faithfulness(bad, CASE)
    assert not c["probability_ok"]
    assert "Annual income" in c["invented_features"] and "Education" in c["invented_features"]
    assert not c["passed"]


def test_tools_return_only_case_data():
    score, reasons, describe = make_tools(CASE)
    assert score() == {"default_probability_percent": 23.4, "risk_band": "high"}
    out = reasons(k=10)["reasons"]
    assert len(out) == 2 and "feature" not in out[0]
    assert describe("Loan amount")["feature"] == "Loan amount"


class FakeGemini:
    """Scripted API: first asks for two tools, then answers using the tool results."""

    def __init__(self):
        self.payloads = []

    def __call__(self, url, payload, api_key):
        self.payloads.append(payload)
        if len(self.payloads) == 1:
            return {"candidates": [{"content": {"parts": [
                {"functionCall": {"name": "get_risk_score", "args": {}}},
                {"functionCall": {"name": "get_top_reasons", "args": {"k": 2}}}]}}]}
        tool_out = payload["contents"][-1]["parts"]
        pct = tool_out[0]["functionResponse"]["response"]["default_probability_percent"]
        reasons = tool_out[1]["functionResponse"]["response"]["reasons"]
        text = f"Estimated default probability: {pct}% (high risk). " + " ".join(
            f"{reason['label']} = {reason['value']} {reason['direction']}." for reason in reasons
        )
        return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


def test_agent_loop_calls_tools_and_uses_results():
    fake = FakeGemini()
    text, trace = gemini_explanation(CASE, post=fake, api_key="test")
    assert trace == ["get_risk_score", "get_top_reasons"]
    assert len(fake.payloads) == 2
    assert "23.4%" in text and check_faithfulness(text, CASE)["passed"]
    # the record ID and raw row are never sent
    assert "SK_ID_CURR" not in str(fake.payloads)


def test_fallback_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    text, src, calls = explain(CASE, use_llm=True)
    assert src == "template" and "23.4%" in text and calls == []


def test_eval_sheet(trained, tmp_path):
    bundle, d = trained
    hold = pd.read_csv(d / "holdout.csv")
    sheet = run_agent_eval(bundle, hold, use_llm=False, per_band=3)
    assert 1 <= len(sheet) <= 9
    assert sheet["auto_passed"].all()
    p = tmp_path / "s.csv"
    sheet["rater1_correct"] = 4
    sheet["rater2_correct"] = 5
    sheet.to_csv(p, index=False)
    s = summarize(p)
    assert s["n"] == len(sheet) and "mean_correct" not in s
    assert "both completed forms" in s["human_ratings"]
