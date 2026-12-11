"""Recheck saved explanations without fitting a model or contacting a provider."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from creditrisk.agent import ClientCase, check_faithfulness
from creditrisk.questions import answer_question


def read_sheet(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def audit(rows, path):
    statuses = Counter()
    correct_band = correct_score = enough_reasons = 0
    flagged = []
    for row in rows:
        case = ClientCase(float(row["probability"]), row["band"], json.loads(row["reasons_json"]))
        result = check_faithfulness(row["agent_text"], case, stored_probability_digits=6)
        statuses[result["status"]] += 1
        correct_band += result["band_ok"]
        correct_score += result["probability_ok"]
        enough_reasons += result["top3_covered"] >= result["top3_required"]
        if result["status"] != "pass":
            flagged.append({
                "case_no": int(row["case_no"]), "status": result["status"],
                "correct_band": result["band_ok"], "exact_display_probability": result["probability_ok"],
                "top_three_labels_mentioned": result["top3_covered"],
                **{key: result[key] for key in ("direction_conflicts", "value_conflicts",
                   "invented_features", "unsupported_numbers", "review_reasons") if result[key]},
            })
    return {
        "input": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(rows), "recorded_sources": dict(Counter(row["agent_source"] for row in rows)),
        "checks": {key: statuses[key] for key in ("pass", "review", "fail")},
        "correct_risk_band": correct_band, "exact_display_probability": correct_score,
        "at_least_two_of_top_three_labels_mentioned": enough_reasons, "flagged": flagged,
    }


def build_report():
    sheets = {}
    cohort = None
    for name, filename in (("template", "agent_eval_template.csv"), ("agent", "agent_eval.csv")):
        path = ROOT / "eval" / "results" / filename
        rows = read_sheet(path)
        keys = [(r["case_no"], r["SK_ID_CURR"], r["probability"], r["band"], r["reasons_json"])
                for r in rows]
        if cohort is not None and cohort != keys:
            raise ValueError("The two files must contain the same ordered cases and tool inputs.")
        cohort = keys
        sheets[name] = audit(rows, path)
    return {
        "checker_version": 2, "method": "Offline recheck of stored texts against saved tool inputs.",
        "scope": [
            "Compare the stated default probability at one decimal percent and the risk band.",
            "Check for at least two of the top three exact feature labels and compare explicit values and directions.",
            "Flag numbers outside the supplied facts. Multi-factor statements with ambiguous attribution need a reader.",
            "A mechanical pass is not a human rating, an invented-fact count, or a measurement of clarity. "
            "Unsupported prose and paraphrases can escape detection.",
            "Saved probabilities have six decimals. Borderline rounding is marked for review when the original precision matters."
        ],
        "sheets": sheets,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="file for the audit of all stored answers")
    mode.add_argument("--case", type=int, metavar="1–30", help="read one archived case and its two explanations")
    parser.add_argument("--question", help="ask a local question about the selected case")
    args = parser.parse_args()
    if args.question and args.case is None:
        parser.error("--question requires --case")
    if args.case is not None:
        if not 1 <= args.case <= 30:
            parser.error("choose a case number from 1 to 30")
        rows = read_sheet(ROOT / "eval" / "results" / "agent_eval.csv")
        row = next(r for r in rows if int(r["case_no"]) == args.case)
        case = ClientCase(float(row["probability"]), row["band"], json.loads(row["reasons_json"]))
        print(f"Archived case {args.case}: {case.percent} default probability ({case.band} risk).")
        print("\nRecorded tool facts\n" + row["top_reasons"])
        print("\nRecorded template\n" + row["baseline_text"])
        print("\nRecorded Gemini explanation\n" + row["agent_text"])
        if args.question:
            print("\nLocal answer\n" + answer_question(args.question, case, case.probability))
        raise SystemExit(0)
    output = args.output or ROOT / "eval" / "results" / "automatic_audit.json"
    report = build_report()
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    for name, result in report["sheets"].items():
        print(name, result["checks"])
