import copy
import unittest

from ai.hellaswag_report_audit import validate_report


class ReportAuditTests(unittest.TestCase):
    def test_rejects_wrong_identity_hash_and_accuracy(self):
        rows = [{"ind": 1, "label": 2}]
        report = {"data_sha256": "data", "checkpoint_sha256": "model", "context_mode": "original",
                  "examples": 1, "details": [{"ind": 1, "label": 2, "prediction": 2,
                  "byte_normalized_prediction": 2, "token_normalized_prediction": 2}],
                  "accuracy": 1., "accuracy_byte_normalized": 1., "accuracy_token_normalized": 1.}
        validate_report(report, rows, "data", "model")
        for key, value in (("data_sha256", "wrong"), ("accuracy", 0.), ("context_mode", "wrong"), ("examples", 2)):
            broken = copy.deepcopy(report)
            broken[key] = value
            with self.assertRaises(ValueError):
                validate_report(broken, rows, "data", "model")
        broken = copy.deepcopy(report)
        broken["details"][0]["ind"] = 9
        with self.assertRaises(ValueError):
            validate_report(broken, rows, "data", "model")
