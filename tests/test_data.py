import numpy as np
import pandas as pd

from creditrisk import config as C
from creditrisk.data import build_features, learn_categories, scenario_row, split, to_model_matrix


def _raw():
    return pd.DataFrame({
        C.ID_COL: [1, 2], C.TARGET: [0, 1],
        "AMT_INCOME_TOTAL": [100000.0, 0.0], "AMT_CREDIT": [300000.0, 200000.0],
        "AMT_ANNUITY": [15000.0, 10000.0], "AMT_GOODS_PRICE": [270000.0, 200000.0],
        "DAYS_BIRTH": [-365.25 * 30, -365.25 * 50], "DAYS_EMPLOYED": [-365.25 * 2, 365243],
        "EXT_SOURCE_1": [0.5, np.nan], "EXT_SOURCE_2": [0.7, 0.2], "EXT_SOURCE_3": [0.6, 0.4],
        "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
    })


def test_engineered_features():
    f = build_features(_raw())
    assert f.loc[0, "AGE_YEARS"] == 30.0
    assert f.loc[0, "YEARS_EMPLOYED"] == 2.0
    assert f.loc[0, "CREDIT_INCOME_RATIO"] == 3.0
    assert f.loc[0, "CREDIT_TERM_YEARS"] == 20.0
    assert abs(f.loc[0, "EXT_SOURCE_MEAN"] - 0.6) < 1e-9
    assert "DAYS_BIRTH" not in f.columns


def test_employment_anomaly_and_zero_income():
    f = build_features(_raw())
    assert f.loc[1, "DAYS_EMPLOYED_ANOM"] == 1
    assert np.isnan(f.loc[1, "YEARS_EMPLOYED"])
    assert np.isnan(f.loc[1, "CREDIT_INCOME_RATIO"])  # no division by zero


def test_model_matrix_order_and_unseen_category():
    f = build_features(_raw())
    levels = learn_categories(f.iloc[[0]])
    X = to_model_matrix(f, levels)
    assert list(X.columns) == C.FEATURES
    assert "CODE_GENDER" not in X.columns
    assert pd.isna(X.loc[1, "NAME_CONTRACT_TYPE"])  # unseen level -> missing


def test_split_is_stratified_and_deterministic(sample_csv):
    df = build_features(pd.read_csv(sample_csv))
    a1, h1 = split(df)
    a2, h2 = split(df)
    assert list(h1[C.ID_COL]) == list(h2[C.ID_COL])
    assert abs(len(h1) / len(df) - 0.2) < 0.01
    assert abs(h1[C.TARGET].mean() - df[C.TARGET].mean()) < 0.01
    assert set(a1[C.ID_COL]).isdisjoint(h1[C.ID_COL])


def test_scenario_uses_the_same_features_as_training():
    raw = _raw().iloc[[0]].copy()
    original = build_features(raw)
    edits = {"AMT_INCOME_TOTAL": 120000.0, "AMT_CREDIT": 150000.0,
             "AMT_ANNUITY": 12000.0, "EXT_SOURCE_2": 0.1}
    scenario = scenario_row(original, edits)
    pd.testing.assert_frame_equal(scenario, build_features(raw.assign(**edits)))
    pd.testing.assert_frame_equal(original, build_features(raw))
    assert scenario.iloc[0]["GOODS_CREDIT_RATIO"] == 1.8
    assert np.isclose(scenario.iloc[0]["EXT_SOURCE_MEAN"], 0.4)


def test_scenario_preserves_missing_values_and_handles_zero_denominators():
    raw = _raw().iloc[[0]].copy()
    raw["EXT_SOURCE_2"] = np.nan
    original = build_features(raw)
    pd.testing.assert_frame_equal(scenario_row(original, {}), original)
    pd.testing.assert_frame_equal(scenario_row(original, {"EXT_SOURCE_2": None}), original)
    scenario = scenario_row(original, {"AMT_CREDIT": 0.0, "AMT_INCOME_TOTAL": 0.0})
    assert scenario.iloc[0][["GOODS_CREDIT_RATIO", "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO"]].isna().all()
    assert pd.isna(scenario.iloc[0]["EXT_SOURCE_2"])
    assert np.isclose(scenario.iloc[0]["EXT_SOURCE_MEAN"], 0.55)
    cleared = scenario_row(build_features(_raw().iloc[[0]]), {"EXT_SOURCE_2": None})
    assert pd.isna(cleared.iloc[0]["EXT_SOURCE_2"])
    assert np.isclose(cleared.iloc[0]["EXT_SOURCE_MEAN"], 0.55)


def test_scenario_rejects_invalid_overrides():
    row = build_features(_raw().iloc[[0]])
    for edit in (
        {"EXT_SOURCE_2": 1.1}, {"AMT_CREDIT": -1.0}, {"AMT_ANNUITY": float("inf")},
        {"AMT_INCOME_TOTAL": True}, {"TARGET": 1},
    ):
        with np.testing.assert_raises(ValueError):
            scenario_row(row, edit)
