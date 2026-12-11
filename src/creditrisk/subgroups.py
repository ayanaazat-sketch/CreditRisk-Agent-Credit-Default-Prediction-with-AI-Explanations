"""Descriptive age-group audit on held-out predictions."""

import math
from collections.abc import Iterable


def age_group_metrics(
    cases: Iterable[tuple[float, int, float]], high_risk_threshold: float
) -> dict:
    """Report subgroup denominators alongside outcome rates and threshold errors."""
    groups = {name: [] for name in ("under 35", "35 to under 55", "55 or older", "age missing")}
    for age, label, score in cases:
        if label not in (0, 1) or not 0 <= score <= 1:
            raise ValueError("Each row needs a binary outcome and a probability in [0, 1].")
        if age is None or not math.isfinite(age):
            group = "age missing"
        elif age < 35:
            group = "under 35"
        elif age < 55:
            group = "35 to under 55"
        else:
            group = "55 or older"
        groups[group].append((label, score))

    results = {}
    for group, rows in groups.items():
        n = len(rows)
        defaults = sum(label for label, _ in rows)
        false_positives = sum(label == 0 and score >= high_risk_threshold for label, score in rows)
        false_negatives = sum(label == 1 and score < high_risk_threshold for label, score in rows)
        results[group] = {
            "applications": n,
            "defaults": defaults,
            "observed_default_rate": defaults / n if n else None,
            "mean_predicted_probability": math.fsum(p for _, p in rows) / n if n else None,
            "brier_score": math.fsum((p - y) ** 2 for y, p in rows) / n if n else None,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "false_positive_rate": false_positives / (n - defaults) if n > defaults else None,
            "false_negative_rate": false_negatives / defaults if defaults else None,
        }
    return {"high_risk_threshold": high_risk_threshold, "groups": results}
