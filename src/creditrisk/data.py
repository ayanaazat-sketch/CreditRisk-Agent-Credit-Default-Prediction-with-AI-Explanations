"""Loading, cleaning, feature engineering and the train/holdout split."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

ANOMALY_DAYS_EMPLOYED = 365243  # known placeholder value in Home Credit data
SCENARIO_FIELDS = {
    "AMT_INCOME_TOTAL": "Annual income",
    "AMT_CREDIT": "Loan amount",
    "AMT_ANNUITY": "Yearly payment",
    "EXT_SOURCE_2": "External credit score 2",
}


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


def _update_financial_features(frame: pd.DataFrame) -> None:
    """Training and what-if predictions must use identical transformations."""
    frame["CREDIT_INCOME_RATIO"] = _safe_div(frame["AMT_CREDIT"], frame["AMT_INCOME_TOTAL"])
    frame["ANNUITY_INCOME_RATIO"] = _safe_div(frame["AMT_ANNUITY"], frame["AMT_INCOME_TOTAL"])
    frame["CREDIT_TERM_YEARS"] = _safe_div(frame["AMT_CREDIT"], frame["AMT_ANNUITY"])
    frame["GOODS_CREDIT_RATIO"] = _safe_div(frame["AMT_GOODS_PRICE"], frame["AMT_CREDIT"])
    frame["EXT_SOURCE_MEAN"] = frame[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)


def scenario_row(original: pd.DataFrame, edits: dict[str, float | None]) -> pd.DataFrame:
    """Apply selected edits to one engineered holdout row, preserving missing values."""
    if len(original) != 1:
        raise ValueError("Select one application for a what-if prediction.")
    row = original.copy()
    changed = False
    for col, value in edits.items():
        if col not in SCENARIO_FIELDS:
            raise ValueError("This field cannot be edited in a scenario.")
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ValueError(f"{SCENARIO_FIELDS[col]} must be numeric.")
            if not math.isfinite(value) or value < 0 or (col == "EXT_SOURCE_2" and value > 1):
                raise ValueError(f"{SCENARIO_FIELDS[col]} is outside its allowed range.")
        old = original.iloc[0][col]
        if (value is None and pd.isna(old)) or (pd.notna(old) and value == old):
            continue
        row[col] = np.nan if value is None else value
        changed = True
    if changed:
        _update_financial_features(row)
    return row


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
    _update_financial_features(out)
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
    from sklearn.model_selection import train_test_split

    return train_test_split(df, test_size=C.HOLDOUT_SIZE, stratify=df[C.TARGET], random_state=seed)
