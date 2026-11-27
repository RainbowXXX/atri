import copy
import unittest

from ai.piqa_holdout import historical_reports
from ai.piqa_report_audit import validate


class PIQAAuditTests(unittest.TestCase):
    def test_rejects_identity_hash_and_summary_changes(self):
        rows = [{"ind": 1, "label": 0}]
        report = {"checkpoint_sha256": "c", "sampling_metadata": {"sha256": "d"},
                  "context_mode": "original", "examples": 1,
                  "details": [{"ind": 1, "label": 0, "prediction": 0,
                               "token_normalized_prediction": 0, "byte_normalized_prediction": 0,
                               "pmi_prediction": 0}], "accuracy": 1., "accuracy_token_normalized": 1.,
                  "accuracy_byte_normalized": 1., "accuracy_pmi": 1.}
        validate(report, rows, "d", "c")
        for key, value in (("accuracy", 0.), ("examples", 2), ("checkpoint_sha256", "wrong")):
            changed = copy.deepcopy(report)
            changed[key] = value
            with self.assertRaises(ValueError):
                validate(changed, rows, "d", "c")
        changed = copy.deepcopy(report)
        changed["details"][0]["ind"] = 2
        with self.assertRaises(ValueError):
            validate(changed, rows, "d", "c")

    def test_nested_history_and_other_datasets(self):
        report = {"dataset": "PIQA", "details": [{"ind": 7}]}
        self.assertEqual(historical_reports([{"nested": report}, {"dataset": "HellaSwag", "details": []}]), [report])
