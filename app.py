"""Streamlit MVP: pick a holdout application or edit key fields, get score + SHAP + explanation.
Run: streamlit run app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd
import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from creditrisk import config as C
from creditrisk.agent import ClientCase, check_faithfulness, explain
from creditrisk.data import SCENARIO_FIELDS, scenario_row, to_model_matrix
from creditrisk.explain import top_reasons
from creditrisk.model import load_bundle, predict_proba, risk_band
from creditrisk.questions import answer_question

st.set_page_config(page_title="CreditRisk Agent", layout="wide")
st.title("CreditRisk Agent")
st.caption("Explore the model’s default estimate and the factors behind it for one application.")


@st.cache_resource
def _bundle():
    return load_bundle()


@st.cache_data
def _holdout():
    return pd.read_csv(C.HOLDOUT_PATH)


try:
    bundle, holdout = _bundle(), _holdout()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.header("Application")
    app_id = st.selectbox("Holdout application (SK_ID_CURR)", holdout[C.ID_COL].head(500).tolist())
    original = holdout[holdout[C.ID_COL] == app_id]
    selected = st.multiselect("What-if fields", list(SCENARIO_FIELDS.values()), key=f"fields_{app_id}")
    edits = {}
    for col, label in SCENARIO_FIELDS.items():
        if label not in selected:
            continue
        value = original.iloc[0][col]
        score_input = col == "EXT_SOURCE_2"
        edits[col] = st.number_input(
            label, value=float(value) if pd.notna(value) else None,
            min_value=0.0, max_value=1.0 if score_input else None,
            step=0.01 if score_input else 100.0, format="%.6f" if score_input else "%.2f",
            placeholder="Missing", key=f"edit_{app_id}_{col}",
        )
    method = st.selectbox(
        "Explanation method", ("Offline template", "Gemini", "Local Ollama"),
        help="Gemini receives the current score, risk band and SHAP factors. "
             "Ollama requires a configured local model.",
    )

row = scenario_row(original, edits)
X = to_model_matrix(row, bundle["category_levels"])
p = float(predict_proba(bundle, X)[0])
original_p = p
if edits:
    original_X = to_model_matrix(original, bundle["category_levels"])
    original_p = float(predict_proba(bundle, original_X)[0])
band = risk_band(p)
reasons = top_reasons(bundle["model"], X, k=5)
case = ClientCase(probability=p, band=band, reasons=reasons)

c1, c2 = st.columns([1, 2])
with c1:
    delta = f"{(p - original_p) * 100:+.2f} percentage points" if edits else None
    st.metric("Default probability", f"{p*100:.1f}%", delta=delta, delta_color="off")
    if edits:
        st.caption(f"Original application: {original_p:.1%}")
    st.metric("Risk band", band.upper())
    st.caption(f"Bands: low < {C.BAND_LOW_MAX:.0%}, medium < {C.BAND_MEDIUM_MAX:.0%}, high otherwise")
with c2:
    st.subheader("Top SHAP reasons (log-odds)")
    chart = pd.DataFrame({"reason": [f"{r['label']} = {r['value']}" for r in reasons],
                          "shap": [r["shap"] for r in reasons]}).set_index("reason")
    st.bar_chart(chart)

st.subheader("Explanation")
if st.button("Explain"):
    with st.spinner("Agent is working..."):
        provider = "ollama" if method == "Local Ollama" else "gemini"
        text, source, calls = explain(case, use_llm=method != "Offline template", provider=provider)
    st.write(text)
    chk = check_faithfulness(text, case)
    st.caption(f"Source: {source}. Tool calls: {' > '.join(calls) or 'none'}. "
               f"Automated check: {chk['status'].upper()}. "
               f"Risk probability matched: {chk['probability_ok']}. "
               f"Factors mentioned: {chk['reasons_covered']}/{chk['reasons_total']}.")

question = st.text_input(
    "Ask about this application", placeholder="Why is this client high risk?",
    help="Questions are answered locally. Try “Which factors lower risk?” or “What changed?”",
    max_chars=180, key=f"question_{app_id}",
)
if question.strip():
    st.write(answer_question(question, case, original_p))
