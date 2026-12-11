from creditrisk.agent import ClientCase
from creditrisk.questions import answer_question


CASE = ClientCase(0.21, "high", [
    {"label": "External credit score 2", "value": "0.110", "shap": 0.4},
    {"label": "Yearly payment / income", "value": "0.220", "shap": -0.2},
])


def test_why_uses_actual_band_and_signed_reasons():
    reply = answer_question("Why is this client LOW risk?", CASE, 0.19)
    assert "21.0%" in reply and "high band" in reply
    assert "External credit score 2 = 0.110 (+0.4000)" in reply
    assert "Yearly payment / income = 0.220 (-0.2000)" in reply


def test_question_filters_signed_factors_and_handles_empty_results():
    reply = answer_question("Which factors reduce risk?", CASE, 0.21)
    assert "Yearly payment / income" in reply and "External credit score 2" not in reply
    case = ClientCase(0.21, "high", CASE.reasons[1:])
    assert "None of the displayed" in answer_question("What increases the risk?", case, 0.21)


def test_band_change_and_unsupported_questions():
    assert "high begins at 15%" in answer_question("What is the risk band?", CASE, 0.21)
    delta = answer_question("What changed?", CASE, 0.25)
    assert "25.0%" in delta and "21.0%" in delta and "-4.00 percentage points" in delta
    assert "I can answer questions about" in answer_question("Should this loan be approved?", CASE, 0.21)
