"""Run the Gemini agent on the 30-case sheet made by `python -m creditrisk.evaluate --no-llm`.
Standard library only (no model needed: the score and SHAP reasons are stored in the sheet).
Usage: python scripts/run_agent_eval.py [source.csv [new_output.csv]]"""
import argparse
import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from creditrisk.agent import ClientCase, run_case  # noqa: E402


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def main(src, dst=None, pause=4.0):
    if dst is not None:
        dst = Path(dst).resolve()
        archive = ROOT / "eval/results"
        if dst == archive or archive in dst.parents or dst.exists():
            raise ValueError("Choose a new output file outside eval/results. Archived evaluations are read-only.")
    with Path(src).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The input case sheet is empty.")
    load_env()
    for i, row in enumerate(rows, 1):
        case = ClientCase(float(row["probability"]), row["band"], json.loads(row["reasons_json"]))
        row.update(run_case(case, use_llm=True))
        print(f"{i}/{len(rows)} {row['band']:6} {row['agent_source']} passed={row['auto_passed']} calls={row['agent_tool_calls']}")
        time.sleep(pause)
    if dst is None:
        runs = ROOT / "artifacts/evaluation"
        runs.mkdir(parents=True, exist_ok=True)
        dst = Path(tempfile.mkdtemp(prefix="agent-", dir=runs)) / "agent_eval.csv"
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    print(f"gemini: {sum(r['agent_source'] == 'gemini' for r in rows)}/{n}, "
          f"auto pass: {sum(str(r['auto_passed']) == 'True' for r in rows)}/{n} -> {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", nargs="?", type=Path, default=ROOT / "eval/results/agent_eval_template.csv")
    parser.add_argument("dst", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        main(args.src, args.dst)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Evaluation: {exc}\n")
