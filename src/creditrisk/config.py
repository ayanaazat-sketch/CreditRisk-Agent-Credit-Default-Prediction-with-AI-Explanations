"""Paths, constants and the feature list. One place to change settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_TRAIN = DATA_DIR / "application_train.csv"
SAMPLE_TRAIN = DATA_DIR / "sample_application_train.csv"
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"
HOLDOUT_PATH = ARTIFACTS / "holdout.csv"
EVAL_DIR = ROOT / "eval" / "results"

SEED = 42
HOLDOUT_SIZE = 0.20      # 20% holdout, never used for training
VALID_SIZE = 0.10        # part of the train split used for early stopping
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"

# Risk bands on predicted default probability (team decision, see DECISIONS.md).
BAND_LOW_MAX = 0.05
BAND_MEDIUM_MAX = 0.15

NUMERIC_RAW = [
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH",
    "DAYS_LAST_PHONE_CHANGE", "CNT_CHILDREN", "CNT_FAM_MEMBERS",
    "REGION_RATING_CLIENT", "OWN_CAR_AGE", "AMT_REQ_CREDIT_BUREAU_YEAR",
    "DEF_30_CNT_SOCIAL_CIRCLE",
]
CATEGORICAL = [
    "NAME_CONTRACT_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE",
]
# CODE_GENDER is deliberately NOT used (fairness decision, DECISIONS.md D3).
RAW_COLUMNS = [ID_COL, TARGET] + NUMERIC_RAW + CATEGORICAL

ENGINEERED = [
    "AGE_YEARS", "YEARS_EMPLOYED", "DAYS_EMPLOYED_ANOM",
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM_YEARS",
    "GOODS_CREDIT_RATIO", "EXT_SOURCE_MEAN",
]
DROP_AFTER_ENGINEERING = ["DAYS_BIRTH", "DAYS_EMPLOYED"]
FEATURES = [c for c in NUMERIC_RAW if c not in DROP_AFTER_ENGINEERING] + ENGINEERED + CATEGORICAL
