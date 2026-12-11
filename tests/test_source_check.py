"""A subset reproducing the published examples is still an incomplete source file."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from check_source_data import C, check


class SourceFileTests(unittest.TestCase):
    def test_subset_and_missing_application_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "application_train.csv"
            with source.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=C.RAW_COLUMNS)
                writer.writeheader()
                writer.writerow({C.ID_COL: 100000, C.TARGET: 0})

            archive = folder / "agent_eval.csv"
            with patch.object(C, "EVAL_DIR", folder):
                archive.write_text("SK_ID_CURR,true_target,reasons_json\n100000,0,[]\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "differs from the reference: source_sha256, source_bytes"):
                    check(source)
                archive.write_text("SK_ID_CURR,true_target,reasons_json\n200000,0,[]\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "missing 1 archived application"):
                    check(source)
