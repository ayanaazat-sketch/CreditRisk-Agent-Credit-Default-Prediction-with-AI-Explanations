"""Check the full CSV and match published case labels and feature values to its records."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from creditrisk import config as C
from creditrisk.data import build_features
from creditrisk.explain import format_feature_value


REFERENCE = {
    "source_sha256": "52e96b895b1112e1c853f670e58372719c8441c5ed1c57ac2f7fad559d784f5f",
    "source_bytes": 166_133_370, "rows": 307_511, "columns": 122,
    "distinct_application_ids": 307_511, "observed_defaults": 24_825,
    "archived_cases": 30, "distinct_archived_ids": 30, "reference_values_checked": 150,
}


def check(path):
    with (C.EVAL_DIR / "agent_eval.csv").open(encoding="utf-8", newline="") as file:
        archived = list(csv.DictReader(file))
    case_ids = {int(row[C.ID_COL]) for row in archived}
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    columns = pd.read_csv(path, nrows=0).columns
    selected = []
    unique_ids = set()
    total = defaults = 0
    for chunk in pd.read_csv(path, usecols=C.RAW_COLUMNS, chunksize=25_000):
        if chunk[C.ID_COL].isna().any() or not chunk[C.TARGET].isin((0, 1)).all():
            raise ValueError("Missing application identifier or invalid target.")
        total += len(chunk)
        defaults += int(chunk[C.TARGET].sum())
        unique_ids.update(chunk[C.ID_COL].tolist())
        selected.append(chunk[chunk[C.ID_COL].isin(case_ids)])
    if len(unique_ids) != total:
        raise ValueError("The source contains duplicate application identifiers.")
    missing = case_ids - unique_ids
    if missing:
        raise ValueError(f"The source is missing {len(missing)} archived application(s).")
    features = build_features(pd.concat(selected)).set_index(C.ID_COL)
    labels_matched = values_matched = values_tested = 0
    for row in archived:
        application = features.loc[int(row[C.ID_COL])]
        labels_matched += int(application[C.TARGET] == int(row["true_target"]))
        for reason in json.loads(row["reasons_json"]):
            value = application[reason["feature"]]
            if reason["feature"] not in C.CATEGORICAL:
                value = float(value)
            values_tested += 1
            values_matched += int(format_feature_value(value) == str(reason["value"]))
    report = {
        "source_sha256": digest.hexdigest(), "source_bytes": size, "rows": total, "columns": len(columns),
        "distinct_application_ids": len(unique_ids), "observed_defaults": defaults,
        "archived_cases": len(archived), "distinct_archived_ids": len(case_ids),
        "matching_observed_outcomes": labels_matched, "reference_values_checked": values_tested,
        "matching_displayed_feature_values": values_matched,
    }
    mismatches = [key for key, expected in REFERENCE.items() if report[key] != expected]
    if mismatches:
        raise ValueError("The file or archived evidence differs from the reference: " + ", ".join(mismatches))
    if labels_matched != len(archived) or values_matched != values_tested:
        raise ValueError(f"Matched {labels_matched}/{len(archived)} outcomes and "
                         f"{values_matched}/{values_tested} displayed feature values.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=C.RAW_TRAIN)
    args = parser.parse_args()
    try:
        report = check(args.csv)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Source check failed: {exc}\n")
    print(json.dumps(report, indent=2))
