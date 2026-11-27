import json
from pathlib import Path
import tempfile
import unittest

from ai.feed_forward_replication import summarize
from ai.train_semantics import digest


class ReplicationTests(unittest.TestCase):
    def test_repeated_questions_not_pooled_and_mismatched_data_rejected(self):
        labels = ("base", "candidate42", "control42", "candidate43", "control43")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"checkpoint")
            for label in labels:
                for mode in ("original", "blank", "shuffled"):
                    report = {"checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
                              "data_sha256": "same-data", "context_mode": mode,
                              "accuracy_token_normalized": .5,
                              "details": [{"ind": 1, "label": 0, "token_normalized_prediction": 0},
                                          {"ind": 2, "label": 1, "token_normalized_prediction": 0}]}
                    (root / f"{label}-{mode}.json").write_text(json.dumps(report))
            result = summarize(root, labels)
            self.assertEqual(result["independent_questions"], 2)
            self.assertEqual(result["paired"]["seed43/candidate_vs_control"]["examples"], 2)
            path = root / "candidate43-original.json"
            report = json.loads(path.read_text())
            report["data_sha256"] = "different-data"
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "different datasets"):
                summarize(root, labels)
