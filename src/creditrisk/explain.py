"""SHAP reasons. Uses LightGBM's built-in exact TreeSHAP (pred_contrib=True),
so the `shap` package is not required. Values are in log-odds units."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .labels import FEATURE_LABELS


def label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


def contributions(model, X: pd.DataFrame) -> pd.DataFrame:
    """Per-row SHAP contributions; last column 'BIAS' is the expected value."""
    raw = model.predict(X, pred_contrib=True)
    return pd.DataFrame(np.asarray(raw), columns=list(X.columns) + ["BIAS"], index=X.index)


def format_feature_value(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "missing"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.3f}" if abs(v) < 10 else f"{v:,.0f}"
    return str(v)


def top_reasons(model, X_row: pd.DataFrame, k: int = 5) -> list[dict]:
    """Top-k features by |SHAP| for a single row."""
    assert len(X_row) == 1, "pass exactly one row"
    contrib = contributions(model, X_row).iloc[0].drop("BIAS")
    order = contrib.abs().sort_values(ascending=False).index[:k]
    reasons = []
    for f in order:
        s = float(contrib[f])
        reasons.append({
            "feature": f,
            "label": label(f),
            "value": format_feature_value(X_row.iloc[0][f]),
            "shap": round(s, 4),
            "direction": "increases risk" if s > 0 else "decreases risk",
        })
    return reasons
