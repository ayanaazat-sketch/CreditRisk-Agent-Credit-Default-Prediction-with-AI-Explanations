"""Prepare independent reading sheets and summarize completed human evaluations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "eval/results/agent_eval.csv"
FORMS = ROOT / "eval/ratings"
RATERS = ("rater1", "rater2")
SYSTEMS = ("Gemini", "Template")
BANDS = ("low", "medium", "high")
READ_ONLY = ("reviewer", "case", "answer", "score_from_tool", "ranked_reasons_from_tool", "text_to_review")
SCORES = ("reasons_correct", "clarity", "no_invented_facts")
COUNTS = ("top3_named", "unsupported_fact_count")
EDITABLE = (*SCORES, *COUNTS, "comment")
FIELDS = (*READ_ONLY, *EDITABLE)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_reference(path):
    rows = read_csv(path)
    if len(rows) != 30 or Counter(row["band"] for row in rows) != dict.fromkeys(BANDS, 10):
        raise ValueError("The reference must contain 30 applications, 10 from each risk band.")
    if {row["case_no"] for row in rows} != {str(n) for n in range(1, 31)}:
        raise ValueError("The reference case numbers must be 1 through 30, each used once.")
    if len({row["SK_ID_CURR"] for row in rows}) != 30:
        raise ValueError("The reference contains duplicate application IDs.")
    for row in rows:
        if row["agent_source"] != "gemini" or not row["agent_text"].strip() or not row["baseline_text"].strip():
            raise ValueError(f"Case {row['case_no']} must include Gemini and template texts.")
    return rows


def layout(reference, reviewer):
    """Recreate the exact blinded reading sheet and its case-to-system key."""
    cards, key = [], {}
    for row in reference:
        case = f"C{int(row['case_no']):02d}"
        swap = hashlib.sha256(case.encode()).digest()[0] % 2
        if reviewer == "rater2":
            swap = 1 - swap
        reasons = json.loads(row["reasons_json"])
        if len(reasons) != 5:
            raise ValueError(f"{case} needs five ranked tool reasons.")
        facts = "\n".join(
            f"{i}. {r['label']} = {r['value']} | {r['direction']} | SHAP {r['shap']}"
            for i, r in enumerate(reasons, 1)
        )
        pct = Decimal(row["probability"]) * 100
        score_fact = f"{pct.normalize():f}% ({row['band']} risk)"
        if (pct * 10) % 1 == Decimal("0.5"):
            lower = int(pct * 10) / 10
            score_fact += f"; one-decimal rounding boundary: {lower:.1f}% or {lower + 0.1:.1f}%"
        for index, (system, column) in enumerate(zip(SYSTEMS, ("agent_text", "baseline_text"))):
            letter = ("A", "B")[(index + swap) % 2]
            key[(case, letter)] = (case, system, row["band"])
            cards.append(dict(
                reviewer=reviewer, case=case, answer=letter,
                score_from_tool=score_fact,
                ranked_reasons_from_tool=facts, text_to_review=row[column],
                **dict.fromkeys(EDITABLE, ""),
            ))
    # Different deterministic presentation orders. Do not expose the method name in the sheet.
    cards.sort(key=lambda c: hashlib.sha256(
        f"{reviewer}:{c['case']}:{c['answer']}".encode()
    ).digest())
    return cards, key


def prepare(reference, directory):
    sheets = {r: layout(reference, r)[0] for r in RATERS}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / f"{r}.csv").exists() for r in RATERS):
        raise ValueError("Rating forms already exist here. Choose a new directory to generate another pair.")
    created = []
    try:
        for reviewer, rows in sheets.items():
            path = directory / f"{reviewer}.csv"
            with path.open("x", newline="", encoding="utf-8") as output:
                created.append(path)
                writer = csv.DictWriter(output, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
    except (OSError, csv.Error):
        for path in created:
            path.unlink(missing_ok=True)
        raise


def parse_score(raw, field, location):
    lower, upper = (1, 5) if field in SCORES else (0, 3 if field == "top3_named" else None)
    value = raw.strip()
    if not (value.isascii() and value.isdecimal()):
        raise ValueError(f"{location}: {field} is blank or is not a whole number.")
    n = int(value)
    if n < lower or (upper is not None and n > upper):
        raise ValueError(f"{location}: {field} is outside the rubric range.")
    return n


def completed_form(reference, path, reviewer):
    expected, key = layout(reference, reviewer)
    by_card = {(r["case"], r["answer"]): r for r in expected}
    recorded = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or sorted(reader.fieldnames) != sorted(FIELDS):
            raise ValueError(f"{path.name}: the column headers must match the provided form.")
        for row in reader:
            card = (row["case"], row["answer"])
            location = f"{path.name} {card[0]} {card[1]}"
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{location}: malformed CSV row.")
            if card not in by_card:
                raise ValueError(f"{location}: duplicate or unknown case/answer.")
            original = by_card.pop(card)
            if any(row[col].replace("\r\n", "\n") != original[col].replace("\r\n", "\n") for col in READ_ONLY):
                raise ValueError(f"{location}: reviewer, case, tool facts or answer text differs from the original.")
            values = {f: parse_score(row[f], f, location) for f in (*SCORES, *COUNTS)}
            if values["top3_named"] < 2 and values["reasons_correct"] >= 4:
                raise ValueError(f"{location}: a reasons score of 4 or 5 requires two of the top three reasons.")
            if values["unsupported_fact_count"] > 0 and values["no_invented_facts"] == 5:
                raise ValueError(f"{location}: an answer containing unsupported facts cannot receive 5 for factuality.")
            recorded[key[card]] = values
    if by_card:
        raise ValueError(f"{path.name}: missing {len(by_card)} case/answer rows.")
    return recorded


def summarize(reference, directory):
    reviews = [completed_form(reference, Path(directory) / f"{r}.csv", r) for r in RATERS]
    systems = {}
    disagreements = []
    for system in SYSTEMS:
        cases = sorted(k for k in reviews[0] if k[1] == system)
        pairs = [(reviews[0][k], reviews[1][k]) for k in cases]
        observations = [rating for pair in pairs for rating in pair]
        systems[system] = {
            "applications": len(cases),
            "mean_scores": {s: round(mean(r[s] for r in observations), 3) for s in SCORES},
            "mean_by_band": {band: {
                s: round(mean(r[s] for k, pair in zip(cases, pairs) if k[2] == band for r in pair), 3)
                for s in SCORES
            } for band in BANDS},
            "two_of_top_three_by_reviewer": {
                rater: sum(p[i]["top3_named"] >= 2 for p in pairs) for i, rater in enumerate(RATERS)
            },
            "unsupported_facts_by_reviewer": {
                rater: sum(p[i]["unsupported_fact_count"] for p in pairs) for i, rater in enumerate(RATERS)
            },
            "agreement_within_one": {
                s: round(mean(abs(a[s] - b[s]) <= 1 for a, b in pairs), 3) for s in SCORES
            },
        }
        for (case, _, band), (a, b) in zip(cases, pairs):
            different = [s for s in SCORES if abs(a[s] - b[s]) > 1]
            if (a["top3_named"] >= 2) != (b["top3_named"] >= 2):
                different.append("top3_named")
            if a["unsupported_fact_count"] != b["unsupported_fact_count"]:
                different.append("unsupported_fact_count")
            if different:
                disagreements.append({"case": case, "system": system, "band": band,
                                      "reviewer_values": {s: [a[s], b[s]] for s in different}})
    return {"applications": 30, "reviewers": 2, "systems": systems, "disagreements": disagreements}


def markdown_summary(summary):
    lines = [
        "## Independent human evaluation", "",
        "Two reviewers scored 30 applications per system. Means use 60 ratings per criterion.", "",
        "| Explanation | Reasons / 5 | Clarity / 5 | Factuality / 5 | Top-three rule met (R1, R2; each / 30) | Unsupported facts (R1, R2) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for system, results in summary["systems"].items():
        m = results["mean_scores"]
        coverage = ", ".join(str(v) for v in results["two_of_top_three_by_reviewer"].values())
        counts = ", ".join(str(v) for v in results["unsupported_facts_by_reviewer"].values())
        lines.append(f"| {system} | {m['reasons_correct']:.2f} | {m['clarity']:.2f} | {m['no_invented_facts']:.2f} | {coverage} | {counts} |")
    lines.extend(["", "### Differences to discuss", ""])
    if not summary["disagreements"]:
        lines.append("No score gap exceeded one point. Both reviewers agreed on the top-three pass/fail decision and on all unsupported-fact counts.")
    for row in summary["disagreements"]:
        differences = ", ".join(f"{k}: {a} / {b}" for k, (a, b) in row["reviewer_values"].items())
        lines.append(f"- {row['case']} ({row['system']}, {row['band']} risk): {differences}")
    return "\n".join(lines)


def save_report(directory):
    directory = Path(directory)
    reference = load_reference(REFERENCE)
    summary = summarize(reference, directory)
    lines = [markdown_summary(summary), "", "### Review forms used", ""]
    for reviewer in RATERS:
        path = directory / f"{reviewer}.csv"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"- [{path.name}]({path.name}), SHA-256 `{digest}`")
    target = directory / "summary.md"
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write("\n".join(lines) + "\n")
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="create two new blank forms")
    final = commands.add_parser("summarize", help="validate both completed forms and show results")
    report = commands.add_parser("report", help="save the completed human evaluation beside the two forms")
    for sub in (prep, final, report):
        sub.add_argument("--forms-dir", type=Path, default=FORMS)
    final.add_argument("--markdown", action="store_true", help="print a reflection-ready table instead of full JSON")
    args = parser.parse_args()
    try:
        if args.command == "report":
            print(f"Saved {save_report(args.forms_dir)}")
        elif args.command == "prepare":
            prepare(load_reference(REFERENCE), args.forms_dir)
            print(f"Blank reading sheets saved in {args.forms_dir}")
        else:
            summary = summarize(load_reference(REFERENCE), args.forms_dir)
            print(markdown_summary(summary) if args.markdown else json.dumps(summary, indent=2))
    except (OSError, ValueError, csv.Error, KeyError) as exc:
        parser.exit(2, f"Ratings: {exc}\n")


if __name__ == "__main__":
    main()
