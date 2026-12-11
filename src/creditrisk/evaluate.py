"""Evaluation.

1. Model: ROC-AUC / PR-AUC of LightGBM vs logistic-regression and constant baselines
   on the 20% holdout.
2. Agent: 30 holdout applications (10 low, 10 medium, 10 high risk, seed 42).
   For each: template baseline vs Gemini agent, automatic faithfulness check,
   and empty columns for the two human raters (1-5 on correctness, clarity, no invented facts).

Usage:
    python -m creditrisk.evaluate                 # model metrics + agent sheet (Gemini if key set)
    python -m creditrisk.evaluate --no-llm        # template only (offline)
    python -m creditrisk.evaluate --summarize eval/results/agent_eval.csv   # after raters fill scores
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from . import config as C
import json as _json

from .agent import ClientCase, run_case, template_explanation
from .data import to_model_matrix
from .explain import top_reasons
from .model import load_bundle, predict_proba, risk_band

RATER_COLS = [f"{r}_{c}" for r in ("rater1", "rater2") for c in ("correct", "clarity", "no_invented")]


def model_metrics(bundle) -> dict:
    return bundle["metrics"]


def sample_cases(bundle, holdout: pd.DataFrame, per_band: int = 10, seed: int = C.SEED) -> pd.DataFrame:
    X = to_model_matrix(holdout, bundle["category_levels"])
    df = holdout[[C.ID_COL, C.TARGET]].copy()
    df["probability"] = predict_proba(bundle, X)
    df["band"] = df["probability"].map(risk_band)
    parts = []
    for band in ("low", "medium", "high"):
        sub = df[df["band"] == band]
        parts.append(sub.sample(n=min(per_band, len(sub)), random_state=seed))
    return pd.concat(parts)


def run_agent_eval(bundle, holdout: pd.DataFrame, use_llm: bool, post=None, per_band: int = 10) -> pd.DataFrame:
    cases = sample_cases(bundle, holdout, per_band=per_band)
    X_all = to_model_matrix(holdout, bundle["category_levels"])
    rows = []
    for idx, r in cases.iterrows():
        reasons = top_reasons(bundle["model"], X_all.loc[[idx]], k=5)
        case = ClientCase(probability=float(r["probability"]), band=r["band"], reasons=reasons)
        base = template_explanation(case)
        rows.append({
            "case_no": len(rows) + 1, C.ID_COL: int(r[C.ID_COL]), "true_target": int(r[C.TARGET]),
            "probability": round(case.probability, 6), "band": case.band,
            "top_reasons": "; ".join(f"{x['label']}={x['value']} ({x['direction']})" for x in reasons),
            "reasons_json": _json.dumps(reasons),
            "baseline_text": base, **run_case(case, use_llm=use_llm, post=post),
            **{c: "" for c in RATER_COLS},
        })
    return pd.DataFrame(rows)


def summarize(path) -> dict:
    df = pd.read_csv(path)
    out = {"n": int(len(df)), "auto_pass_rate": float(df["auto_passed"].mean())}
    scored = df[RATER_COLS].apply(pd.to_numeric, errors="coerce")
    if scored.notna().any().any():
        for c in ("correct", "clarity", "no_invented"):
            both = scored[[f"rater1_{c}", f"rater2_{c}"]]
            out[f"mean_{c}"] = round(float(both.stack().mean()), 2)
            out[f"rater_agreement_within1_{c}"] = round(float(((both.iloc[:, 0] - both.iloc[:, 1]).abs() <= 1).mean()), 2)
        out["by_band"] = {b: round(float(scored[df["band"] == b].stack().mean()), 2)
                          for b in df["band"].unique()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--summarize", default=None)
    a = ap.parse_args()
    if a.summarize:
        print(json.dumps(summarize(a.summarize), indent=2))
        return
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    C.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle()
    m = model_metrics(bundle)
    (C.EVAL_DIR / "model_metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
    holdout = pd.read_csv(C.HOLDOUT_PATH)
    sheet = run_agent_eval(bundle, holdout, use_llm=not a.no_llm)
    out = C.EVAL_DIR / "agent_eval.csv"
    sheet.to_csv(out, index=False)
    print(f"Agent sheet: {out}  (auto pass rate {sheet['auto_passed'].mean():.0%}, "
          f"source: {sheet['agent_source'].value_counts().to_dict()})")
    print("Next: two raters fill the rater1_*/rater2_* columns (1-5), then run --summarize.")


if __name__ == "__main__":
    main()
