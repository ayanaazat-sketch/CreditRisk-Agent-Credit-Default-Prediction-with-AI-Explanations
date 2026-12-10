import numpy as np
import pandas as pd

from creditrisk import config as C
from creditrisk.data import to_model_matrix
from creditrisk.explain import contributions, top_reasons
from creditrisk.model import predict_proba, risk_band


def test_model_beats_baselines(trained):
    bundle, _ = trained
    m = bundle["metrics"]
    assert m["lightgbm"]["roc_auc"] > 0.6
    assert m["lightgbm"]["pr_auc"] > m["constant_baseline"]["pr_auc"]


def test_shap_sums_to_logit(trained):
    bundle, d = trained
    hold = pd.read_csv(d / "holdout.csv")
    X = to_model_matrix(hold.head(20), bundle["category_levels"])
    contrib = contributions(bundle["model"], X)
    p = predict_proba(bundle, X)
    logit = np.log(p / (1 - p))
    assert np.allclose(contrib.sum(axis=1).values, logit, atol=1e-6)


def test_top_reasons_sorted(trained):
    bundle, d = trained
    hold = pd.read_csv(d / "holdout.csv")
    X = to_model_matrix(hold.head(1), bundle["category_levels"])
    r = top_reasons(bundle["model"], X, k=5)
    assert len(r) == 5
    mags = [abs(x["shap"]) for x in r]
    assert mags == sorted(mags, reverse=True)
    assert all(x["direction"] in ("increases risk", "decreases risk") for x in r)


def test_risk_bands():
    assert risk_band(0.01) == "low"
    assert risk_band(C.BAND_LOW_MAX) == "medium"
    assert risk_band(0.5) == "high"
