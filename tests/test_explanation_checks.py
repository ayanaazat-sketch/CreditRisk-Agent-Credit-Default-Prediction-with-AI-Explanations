import unittest
from unittest.mock import patch

from creditrisk.agent import ClientCase, check_faithfulness, explain, ollama_explanation, template_explanation


CASE = ClientCase(0.1231, "medium", [
    {"label": "Loan amount", "value": "10,000", "shap": 0.36, "direction": "increases risk"},
    {"label": "Yearly loan payment", "value": "400", "shap": -0.24, "direction": "decreases risk"},
    {"label": "Housing type", "value": "Rented", "shap": 0.20, "direction": "increases risk"},
])
TEMPLATE = template_explanation(CASE)


class ExplanationChecks(unittest.TestCase):
    def test_minimum_reasons_and_complete_score_statement(self):
        self.assertEqual(check_faithfulness(TEMPLATE, CASE)["status"], "pass")
        self.assertEqual(check_faithfulness("12.3%", CASE)["status"], "fail")
        one_reason = "\n".join(TEMPLATE.splitlines()[:2])
        self.assertEqual(check_faithfulness(one_reason, CASE)["status"], "fail")
        two_reasons = "\n".join(TEMPLATE.splitlines()[:3])
        self.assertEqual(check_faithfulness(two_reasons, CASE)["status"], "pass")
        for changed in [TEMPLATE.replace("medium risk", "high risk"), TEMPLATE.replace("12.3%", "12.7%"),
                        TEMPLATE + " The estimated default probability is 34.6%."]:
            self.assertEqual(check_faithfulness(changed, CASE)["status"], "fail")

    def test_value_and_direction_must_match_the_named_feature(self):
        wrong_direction = TEMPLATE.replace("10,000 increases", "10,000 decreases")
        self.assertEqual(check_faithfulness(wrong_direction, CASE)["direction_conflicts"], ["Loan amount"])
        swapped = TEMPLATE.replace("10,000 increases", "400 increases")
        self.assertEqual(check_faithfulness(swapped, CASE)["value_conflicts"], ["Loan amount"])
        extra = check_faithfulness(TEMPLATE + " The borrower was late for 37 days.", CASE)
        self.assertEqual(extra["unsupported_numbers"], ["37"])
        self.assertFalse(extra["passed"])
        # Mentioning a nested label inside another label does not count as two reasons.
        nested = ClientCase(0.18, "high", [
            {"label": "Goods price / loan amount", "value": "0.73", "shap": -0.1, "direction": "decreases risk"},
            *CASE.reasons[:1],
        ])
        self.assertEqual(check_faithfulness("\n".join(template_explanation(nested).splitlines()[:2]), nested)["top3_covered"], 1)

    def test_ambiguous_language_and_archived_rounding_require_review(self):
        paired = TEMPLATE.replace("increases risk.\n- Yearly", "increases risk, and Yearly", 1)
        self.assertEqual(check_faithfulness(paired, CASE)["status"], "review")
        negated = TEMPLATE.replace("Rented increases", "Rented does not increase")
        self.assertEqual(check_faithfulness(negated, CASE)["status"], "review")
        archived = ClientCase(0.2115, "high", CASE.reasons)
        alternative = "21.2%" if archived.percent == "21.1%" else "21.1%"
        changed = template_explanation(archived).replace(archived.percent, alternative)
        self.assertEqual(check_faithfulness(changed, archived)["status"], "fail")
        self.assertEqual(check_faithfulness(changed, archived, stored_probability_digits=6)["status"], "review")

    def test_local_backup_uses_only_verified_local_weights(self):
        requests = []

        def post(path, payload):
            requests.append((path, payload))
            if path == "/api/show":
                return {"model_info": {"general.architecture": "test-model"}}
            return {"message": {"content": TEMPLATE}, "done": True}

        self.assertEqual(ollama_explanation(CASE, model="local-test", post=post), TEMPLATE)
        self.assertEqual([path for path, _ in requests], ["/api/show", "/api/chat"])
        self.assertNotIn("SK_ID_CURR", str(requests))
        seen = []

        def remote(path, payload):
            seen.append(path)
            return {"remote_host": "cloud.example", "remote_model": "remote"}

        with self.assertRaises(ValueError):
            ollama_explanation(CASE, model="alias", post=remote)
        self.assertEqual(seen, ["/api/show"])
        with patch.dict("os.environ", {"CREDITRISK_LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "local-test"}):
            answer, source, trace = explain(CASE, post=post)
            self.assertEqual((answer, source, trace), (TEMPLATE, "ollama", []))
            self.assertEqual(explain(CASE, post=remote)[1], "template")
