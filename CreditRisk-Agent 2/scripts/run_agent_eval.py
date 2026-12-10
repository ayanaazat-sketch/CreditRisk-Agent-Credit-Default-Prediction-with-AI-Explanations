"""Run the Gemini agent on the 30-case sheet made by `python -m creditrisk.evaluate --no-llm`.
Standard library only (no model needed: the score and SHAP reasons are stored in the sheet).
Usage: python scripts/run_agent_eval.py eval/results/agent_eval_template.csv eval/results/agent_eval.csv"""
import csv
import json
import os
import sys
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


def main(src, dst, pause=4.0):
    load_env()
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    for i, row in enumerate(rows, 1):
        case = ClientCase(float(row["probability"]), row["band"], json.loads(row["reasons_json"]))
        row.update(run_case(case, use_llm=True))
        print(f"{i}/{len(rows)} {row['band']:6} {row['agent_source']} passed={row['auto_passed']} calls={row['agent_tool_calls']}")
        time.sleep(pause)
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    print(f"gemini: {sum(r['agent_source'] == 'gemini' for r in rows)}/{n}, "
          f"auto pass: {sum(str(r['auto_passed']) == 'True' for r in rows)}/{n} -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
