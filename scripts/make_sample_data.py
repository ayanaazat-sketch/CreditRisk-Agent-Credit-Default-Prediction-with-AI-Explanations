"""Create data/sample_application_train.csv: a SYNTHETIC file with the same columns
as Kaggle's application_train.csv. Used for tests and a demo without the real data.
It contains no real people. Run: python scripts/make_sample_data.py [--rows 5000]"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from creditrisk import config as C  # noqa: E402


def make(n: int = 5000, seed: int = C.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ext = rng.beta(5, 3, size=(n, 3))
    income = rng.lognormal(11.8, 0.5, n).round(-3)
    credit = (income * rng.uniform(1, 6, n)).round(-3)
    annuity = (credit / rng.uniform(8, 30, n)).round(1)
    days_emp = -rng.integers(100, 12000, n).astype(float)
    days_emp[rng.random(n) < 0.15] = 365243
    df = pd.DataFrame({
        C.ID_COL: np.arange(100002, 100002 + n),
        "EXT_SOURCE_1": ext[:, 0], "EXT_SOURCE_2": ext[:, 1], "EXT_SOURCE_3": ext[:, 2],
        "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit, "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": (credit * rng.uniform(0.8, 1.0, n)).round(-3),
        "DAYS_BIRTH": -rng.integers(21 * 365, 68 * 365, n), "DAYS_EMPLOYED": days_emp,
        "DAYS_REGISTRATION": -rng.integers(0, 20000, n).astype(float),
        "DAYS_ID_PUBLISH": -rng.integers(0, 7000, n),
        "DAYS_LAST_PHONE_CHANGE": -rng.integers(0, 4000, n).astype(float),
        "CNT_CHILDREN": rng.poisson(0.4, n), "CNT_FAM_MEMBERS": rng.integers(1, 6, n).astype(float),
        "REGION_RATING_CLIENT": rng.choice([1, 2, 3], n, p=[0.1, 0.75, 0.15]),
        "OWN_CAR_AGE": np.where(rng.random(n) < 0.35, rng.integers(0, 30, n), np.nan),
        "AMT_REQ_CREDIT_BUREAU_YEAR": rng.poisson(2, n).astype(float),
        "DEF_30_CNT_SOCIAL_CIRCLE": rng.poisson(0.15, n).astype(float),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "FLAG_OWN_CAR": rng.choice(["Y", "N"], n, p=[0.35, 0.65]),
        "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n, p=[0.7, 0.3]),
        "NAME_INCOME_TYPE": rng.choice(["Working", "Commercial associate", "Pensioner", "State servant"], n),
        "NAME_EDUCATION_TYPE": rng.choice(["Secondary / secondary special", "Higher education",
                                           "Incomplete higher", "Lower secondary"], n, p=[0.7, 0.24, 0.04, 0.02]),
        "NAME_FAMILY_STATUS": rng.choice(["Married", "Single / not married", "Civil marriage", "Separated", "Widow"], n),
        "NAME_HOUSING_TYPE": rng.choice(["House / apartment", "With parents", "Rented apartment"], n, p=[0.88, 0.07, 0.05]),
        "OCCUPATION_TYPE": rng.choice(["Laborers", "Sales staff", "Core staff", "Managers", "Drivers", None], n),
        "ORGANIZATION_TYPE": rng.choice(["Business Entity Type 3", "Self-employed", "School", "Government", "XNA"], n),
    })
    # synthetic target: low external scores and high payment burden -> more defaults (~8%)
    logit = (-2.8 - 9.0 * (ext.mean(axis=1) - 0.62) + 3.0 * (annuity / income - 0.18)
             + 0.3 * (df["REGION_RATING_CLIENT"] - 2) + rng.normal(0, 0.5, n))
    df[C.TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=5000)
    a = ap.parse_args()
    C.DATA_DIR.mkdir(exist_ok=True)
    d = make(a.rows)
    d.to_csv(C.SAMPLE_TRAIN, index=False)
    print(f"Wrote {C.SAMPLE_TRAIN} ({len(d)} rows, default rate {d[C.TARGET].mean():.1%})")
