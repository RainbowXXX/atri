import unittest

from ai.prepare_rationales import join


class RationaleDataTests(unittest.TestCase):
    def test_only_requested_training_rows_join_and_wrong_sources_fail(self):
        train = [{"id": "train:1", "question": "Why?", "answer": "one", "distractors": ["two"], "support": ""}]
        raw = [{"id": "1", "question": "Why?", "answer": "one", "choices": ["two", "one"],
                "abstractive_explanation": "because one"},
               {"id": "2", "question": "Not used?", "answer": "secret", "choices": [], "abstractive_explanation": "unused"}]
        self.assertEqual(len(join(train, raw)), 1)
        self.assertEqual(join(train, raw)[0]["rationale"], "because one")
        for changed in ({"question": "Different?"}, {"answer": "two"}, {"choices": ["one", "three"]},
                        {"abstractive_explanation": ""}):
            with self.assertRaises(ValueError):
                join(train, [{**raw[0], **changed}])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            join(train, [raw[0], raw[0]])
        with self.assertRaisesRegex(ValueError, "Missing"):
            join(train, [raw[1]])
