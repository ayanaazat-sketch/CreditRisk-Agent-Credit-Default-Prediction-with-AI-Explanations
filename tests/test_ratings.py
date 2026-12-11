"""Regression checks for independent human forms and archived outputs."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ratings
import run_agent_eval


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=ratings.FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class RatingFormsTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.directory = Path(self.scratch.name)
        self.reference = ratings.load_reference(ratings.REFERENCE)
        ratings.prepare(self.reference, self.directory)

    def fill_test_forms(self):
        # Synthetic scores live only in TemporaryDirectory.
        for rater in ratings.RATERS:
            path = self.directory / f"{rater}.csv"
            rows = ratings.read_csv(path)
            for row in rows:
                row.update(top3_named="3", reasons_correct="5", clarity="5",
                           no_invented_facts="5", unsupported_fact_count="0")
            write_rows(path, rows)

    def test_content_is_complete_blinded_and_distinct(self):
        a = ratings.read_csv(self.directory / "rater1.csv")
        b = ratings.read_csv(self.directory / "rater2.csv")
        self.assertEqual(len(a), 60)
        self.assertEqual(len(b), 60)
        archived = [r[c] for r in self.reference for c in ("agent_text", "baseline_text")]
        self.assertCountEqual([r["text_to_review"] for r in a], archived)
        self.assertCountEqual([r["text_to_review"] for r in b], archived)
        self.assertNotEqual([r["text_to_review"] for r in a], [r["text_to_review"] for r in b])
        by_text = {r["text_to_review"]: r["answer"] for r in a}
        self.assertTrue(all(by_text[r["text_to_review"]] != r["answer"] for r in b))
        self.assertTrue(all(not row[k] for row in a + b for k in ratings.EDITABLE))
        self.assertTrue(all("rounding boundary" in r["score_from_tool"] for r in a if r["case"] == "C28"))

    def test_report_preserves_previous_file_on_invalid_input(self):
        target = self.directory / "summary.md"
        target.write_text("Pending\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "blank"):
            ratings.save_report(self.directory)
        self.assertEqual(target.read_text(encoding="utf-8"), "Pending\n")
        self.fill_test_forms()
        self.assertEqual(ratings.save_report(self.directory), target)
        result = target.read_text(encoding="utf-8")
        self.assertIn("| Gemini | 5.00 | 5.00 | 5.00 |", result)
        self.assertIn("[rater2.csv](rater2.csv)", result)
        self.assertEqual(result, ratings.save_report(self.directory).read_text(encoding="utf-8"))

    def test_blank_partial_and_overwrite_rejected(self):
        with self.assertRaisesRegex(ValueError, "blank"):
            ratings.summarize(self.reference, self.directory)
        self.fill_test_forms()
        path = self.directory / "rater2.csv"
        rows = ratings.read_csv(path)
        rows[-1]["clarity"] = ""
        write_rows(path, rows)
        with self.assertRaisesRegex(ValueError, "blank"):
            ratings.summarize(self.reference, self.directory)
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "already exist"):
            ratings.prepare(self.reference, self.directory)
        self.assertEqual(before, path.read_bytes())

    def test_completed_means_and_disagreement_identify_method(self):
        self.fill_test_forms()
        path = self.directory / "rater1.csv"
        rows = ratings.read_csv(path)
        card = next(r for r in rows if r["text_to_review"] == self.reference[0]["agent_text"])
        card.update(clarity="2", reasons_correct="2", top3_named="1",
                    no_invented_facts="3", unsupported_fact_count="1")
        write_rows(path, reversed(rows))
        summary = ratings.summarize(self.reference, self.directory)
        g = summary["systems"]["Gemini"]
        self.assertEqual(g["mean_scores"]["clarity"], 4.95)
        self.assertEqual(g["unsupported_facts_by_reviewer"], {"rater1": 1, "rater2": 0})
        self.assertEqual(g["two_of_top_three_by_reviewer"]["rater1"], 29)
        self.assertEqual(summary["systems"]["Template"]["mean_scores"]["clarity"], 5)
        self.assertEqual(len(summary["disagreements"]), 1)
        self.assertEqual(summary["disagreements"][0]["case"], "C01")
        self.assertIn("C01 (Gemini", ratings.markdown_summary(summary))

    def test_identity_and_validity_checks(self):
        self.fill_test_forms()
        path = self.directory / "rater2.csv"
        original = ratings.read_csv(path)
        for key, value in [("reviewer", "rater1"), ("text_to_review", "changed"),
                           ("clarity", "6"), ("top3_named", "1"), ("unsupported_fact_count", "2")]:
            with self.subTest(key=key):
                rows = [r.copy() for r in original]
                rows[0][key] = value
                write_rows(path, rows)
                with self.assertRaises(ValueError):
                    ratings.summarize(self.reference, self.directory)
        write_rows(path, original[:-1] + [original[0]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ratings.summarize(self.reference, self.directory)
        write_rows(path, original[:-1])
        with self.assertRaisesRegex(ValueError, "missing"):
            ratings.summarize(self.reference, self.directory)

    def test_agent_reruns_cannot_replace_the_archive(self):
        with patch.object(run_agent_eval, "run_case", side_effect=AssertionError("must not call a provider")):
            with self.assertRaisesRegex(ValueError, "read-only"):
                run_agent_eval.main(ratings.REFERENCE, ratings.REFERENCE)
            with self.assertRaisesRegex(ValueError, "read-only"):
                run_agent_eval.main(ratings.REFERENCE, ratings.REFERENCE.parent / "new.csv")


if __name__ == "__main__":
    unittest.main()
