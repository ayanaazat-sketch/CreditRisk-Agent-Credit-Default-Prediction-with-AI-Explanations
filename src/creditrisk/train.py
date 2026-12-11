"""Train LightGBM + a logistic-regression baseline, save the bundle and holdout.

Usage:
    python -m creditrisk.train                 # real Kaggle file data/application_train.csv
    python -m creditrisk.train --sample        # synthetic demo file (no Kaggle needed)
    python -m creditrisk.train --nrows 50000   # quicker run on part of the data
"""
from __future__ import annotations

import argparse
import json

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .data import build_features, learn_categories, load_raw, split, to_model_matrix
from .subgroups import age_group_metrics

LGB_PARAMS = dict(
    n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=100,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=C.SEED, verbose=-1, n_jobs=1,
)


def make_baseline() -> Pipeline:
    num = [c for c in C.FEATURES if c not in C.CATEGORICAL]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=50))]), C.CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=1000))])


def _baseline_frame(X):
    Xb = X.copy()
    for c in C.CATEGORICAL:
        Xb[c] = Xb[c].astype("object")
    return Xb


def train(data_path, nrows=None, out_model=C.MODEL_PATH, out_holdout=C.HOLDOUT_PATH, lgb_params=None):
    raw = load_raw(data_path, nrows=nrows)
    feats = build_features(raw)
    train_df, holdout_df = split(feats)
    levels = learn_categories(train_df)

    fit_df, valid_df = train_test_split(train_df, test_size=C.VALID_SIZE,
                                        stratify=train_df[C.TARGET], random_state=C.SEED)
    X_fit, y_fit = to_model_matrix(fit_df, levels), fit_df[C.TARGET].values
    X_val, y_val = to_model_matrix(valid_df, levels), valid_df[C.TARGET].values
    X_hold, y_hold = to_model_matrix(holdout_df, levels), holdout_df[C.TARGET].values

    params = {**LGB_PARAMS, **(lgb_params or {})}
    model = lgb.LGBMClassifier(**params)
    model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)])

    baseline = make_baseline().fit(_baseline_frame(X_fit), y_fit)

    p_lgb = model.predict_proba(X_hold)[:, 1]
    p_lr = baseline.predict_proba(_baseline_frame(X_hold))[:, 1]
    metrics = {
        "rows_used": int(len(raw)),
        "holdout_rows": int(len(holdout_df)),
        "holdout_default_rate": float(y_hold.mean()),
        "lightgbm": {"roc_auc": float(roc_auc_score(y_hold, p_lgb)),
                     "pr_auc": float(average_precision_score(y_hold, p_lgb)),
                     "best_iteration": int(model.best_iteration_ or params["n_estimators"])},
        "logistic_baseline": {"roc_auc": float(roc_auc_score(y_hold, p_lr)),
                              "pr_auc": float(average_precision_score(y_hold, p_lr))},
        "constant_baseline": {"roc_auc": 0.5, "pr_auc": float(y_hold.mean())},
        "holdout_age_groups": age_group_metrics(
            zip(holdout_df["AGE_YEARS"], y_hold.tolist(), p_lgb.tolist()), C.BAND_MEDIUM_MAX
        ),
    }

    out_model.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "baseline": baseline, "category_levels": levels,
              "features": C.FEATURES, "metrics": metrics, "version": "1.0.0"}
    joblib.dump(bundle, out_model)
    keep_cols = [C.ID_COL, C.TARGET] + C.FEATURES
    holdout_df[keep_cols].to_csv(out_holdout, index=False)
    return bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="use data/sample_application_train.csv")
    ap.add_argument("--nrows", type=int, default=None)
    a = ap.parse_args()
    path = C.SAMPLE_TRAIN if a.sample else C.RAW_TRAIN
    bundle = train(path, nrows=a.nrows)
    print(json.dumps(bundle["metrics"], indent=2))
    print(f"Saved model to {C.MODEL_PATH} and holdout to {C.HOLDOUT_PATH}")


if __name__ == "__main__":
    main()
