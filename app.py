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
from creditrisk.data import to_model_matrix
from creditrisk.explain import top_reasons
from creditrisk.model import load_bundle, predict_proba, risk_band

st.set_page_config(page_title="CreditRisk Agent", layout="wide")
st.title("CreditRisk Agent")
st.caption("Default-risk model (LightGBM) + Gemini agent that explains SHAP reasons. "
           "Model estimate only: it supports, not replaces, a human decision.")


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
    row = holdout[holdout[C.ID_COL] == app_id].copy()
    st.subheader("What-if: edit key fields")
    for col, lab in [("AMT_INCOME_TOTAL", "Annual income"), ("AMT_CREDIT", "Loan amount"),
                     ("AMT_ANNUITY", "Yearly payment"), ("EXT_SOURCE_2", "External score 2")]:
        v = row.iloc[0][col]
        row[col] = st.number_input(lab, value=float(v) if pd.notna(v) else 0.0)
    # keep ratio features consistent with edited amounts
    row["CREDIT_INCOME_RATIO"] = row["AMT_CREDIT"] / row["AMT_INCOME_TOTAL"].replace(0, float("nan"))
    row["ANNUITY_INCOME_RATIO"] = row["AMT_ANNUITY"] / row["AMT_INCOME_TOTAL"].replace(0, float("nan"))
    row["CREDIT_TERM_YEARS"] = row["AMT_CREDIT"] / row["AMT_ANNUITY"].replace(0, float("nan"))
    use_llm = st.toggle("Use Gemini agent", value=True)

X = to_model_matrix(row, bundle["category_levels"])
p = float(predict_proba(bundle, X)[0])
band = risk_band(p)
reasons = top_reasons(bundle["model"], X, k=5)

c1, c2 = st.columns([1, 2])
with c1:
    st.metric("Default probability", f"{p*100:.1f}%")
    st.metric("Risk band", band.upper())
    st.caption(f"Bands: low < {C.BAND_LOW_MAX:.0%}, medium < {C.BAND_MEDIUM_MAX:.0%}, high otherwise")
with c2:
    st.subheader("Top SHAP reasons (log-odds)")
    chart = pd.DataFrame({"reason": [f"{r['label']} = {r['value']}" for r in reasons],
                          "shap": [r["shap"] for r in reasons]}).set_index("reason")
    st.bar_chart(chart)

st.subheader("Explanation")
if st.button("Explain"):
    case = ClientCase(probability=p, band=band, reasons=reasons)
    with st.spinner("Agent is working..."):
        text, source, calls = explain(case, use_llm=use_llm)
    st.write(text)
    chk = check_faithfulness(text, case)
    st.caption(f"Source: {source}. Tool calls: {' > '.join(calls) or 'none'}. Faithfulness check: "
               f"{'PASS' if chk['passed'] else 'CHECK'} | probability ok: {chk['probability_ok']} | "
               f"reasons covered {chk['reasons_covered']}/{chk['reasons_total']} | "
               f"invented: {', '.join(chk['invented_features']) or 'none'}")
