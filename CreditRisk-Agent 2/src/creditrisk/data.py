"""Loading, cleaning, feature engineering and the train/holdout split."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

ANOMALY_DAYS_EMPLOYED = 365243  # known placeholder value in Home Credit data


def load_raw(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """Read only the columns we use (keeps memory low on the 307k-row file)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download application_train.csv from Kaggle "
            "(Home Credit Default Risk) into data/, or run "
            "`python scripts/make_sample_data.py` for the synthetic demo file."
        )
    return pd.read_csv(path, usecols=lambda c: c in C.RAW_COLUMNS, nrows=nrows)


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    b = b.replace(0, np.nan)
    return a / b


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new frame with engineered features. Does not touch TARGET/ID."""
    out = df.copy()
    for col in C.NUMERIC_RAW + C.CATEGORICAL:
        if col not in out.columns:
            out[col] = np.nan
    anom = out["DAYS_EMPLOYED"] == ANOMALY_DAYS_EMPLOYED
    out["DAYS_EMPLOYED_ANOM"] = anom.astype(int)
    days_emp = out["DAYS_EMPLOYED"].where(~anom, np.nan)
    out["AGE_YEARS"] = (-out["DAYS_BIRTH"] / 365.25).round(1)
    out["YEARS_EMPLOYED"] = (-days_emp / 365.25).round(1)
    out["CREDIT_INCOME_RATIO"] = _safe_div(out["AMT_CREDIT"], out["AMT_INCOME_TOTAL"])
    out["ANNUITY_INCOME_RATIO"] = _safe_div(out["AMT_ANNUITY"], out["AMT_INCOME_TOTAL"])
    out["CREDIT_TERM_YEARS"] = _safe_div(out["AMT_CREDIT"], out["AMT_ANNUITY"])
    out["GOODS_CREDIT_RATIO"] = _safe_div(out["AMT_GOODS_PRICE"], out["AMT_CREDIT"])
    out["EXT_SOURCE_MEAN"] = out[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
    return out.drop(columns=C.DROP_AFTER_ENGINEERING)


def learn_categories(df: pd.DataFrame) -> dict[str, list[str]]:
    """Category levels seen in training; unseen values at predict time become NaN."""
    return {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in C.CATEGORICAL}


def to_model_matrix(df: pd.DataFrame, levels: dict[str, list[str]]) -> pd.DataFrame:
    """Select FEATURES in fixed order and set categorical dtypes with fixed levels."""
    X = df.reindex(columns=C.FEATURES).copy()
    for c in C.CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype("object").where(X[c].notna(), None), categories=levels[c])
    for c in X.columns:
        if c not in C.CATEGORICAL:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X


def split(df: pd.DataFrame, seed: int = C.SEED):
    """Stratified 80/20 split. The 20% holdout is never used in training."""
    return train_test_split(df, test_size=C.HOLDOUT_SIZE, stratify=df[C.TARGET], random_state=seed)
