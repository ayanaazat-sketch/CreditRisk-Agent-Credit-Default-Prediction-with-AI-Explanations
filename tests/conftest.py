import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def sample_csv(tmp_path_factory):
    from make_sample_data import make
    p = tmp_path_factory.mktemp("data") / "sample.csv"
    make(3000).to_csv(p, index=False)
    return p


@pytest.fixture(scope="session")
def trained(sample_csv, tmp_path_factory):
    from creditrisk.train import train
    d = tmp_path_factory.mktemp("art")
    bundle = train(sample_csv, out_model=d / "model.joblib", out_holdout=d / "holdout.csv",
                   lgb_params={"n_estimators": 200})
    return bundle, d
