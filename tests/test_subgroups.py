import unittest

from creditrisk.subgroups import age_group_metrics


class AgeAuditTests(unittest.TestCase):
    def test_boundaries_and_threshold_denominators(self):
        rows = [(34.9, 0, 0.15), (20, 1, 0.12), (35, 0, 0.03), (55, 1, 0.7)]
        groups = age_group_metrics(rows, 0.15)["groups"]
        youngest = groups["under 35"]
        self.assertEqual(youngest["applications"], 2)
        self.assertEqual(youngest["false_positive_rate"], 1)
        self.assertEqual(youngest["false_negative_rate"], 1)
        self.assertAlmostEqual(youngest["mean_predicted_probability"], 0.135)
        self.assertIsNone(groups["35 to under 55"]["false_negative_rate"])
        self.assertIsNone(groups["55 or older"]["false_positive_rate"])
        self.assertIsNone(groups["age missing"]["brier_score"])

    def test_missing_age_retains_record(self):
        result = age_group_metrics([(float("nan"), 0, 0.2)], 0.15)["groups"]["age missing"]
        self.assertEqual(result["applications"], 1)
        self.assertAlmostEqual(result["brier_score"], 0.04)
