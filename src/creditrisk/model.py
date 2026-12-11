"""Model bundle: predict probability and assign risk band."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import build_features, to_model_matrix


def risk_band(p: float) -> str:
    if p < C.BAND_LOW_MAX:
        return "low"
    if p < C.BAND_MEDIUM_MAX:
        return "medium"
    return "high"


def load_bundle(path=C.MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train first: python -m creditrisk.train")
    import joblib

    return joblib.load(path)


def prepare(bundle: dict, raw_df: pd.DataFrame) -> pd.DataFrame:
    """Raw application rows -> model matrix."""
    return to_model_matrix(build_features(raw_df), bundle["category_levels"])


def predict_proba(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    return bundle["model"].predict_proba(X)[:, 1]
