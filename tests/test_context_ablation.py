import unittest

from ai.benchmark_transfer import scoring_contexts


class ContextAblationTests(unittest.TestCase):
    def test_cyclic_context_preserves_labels_options_and_original_records(self):
        rows = [{"ind": i, "ctx": f"goal {i}", "endings": [f"yes {i}", f"no {i}"], "label": i % 2}
                for i in range(3)]
        modified = scoring_contexts(rows, "shuffled")
        for i, row in enumerate(modified):
            self.assertEqual(row["ctx"], rows[(i + 1) % 3]["ctx"])
            self.assertNotEqual(row["ctx"], rows[i]["ctx"])
            for field in ("ind", "endings", "label"):
                self.assertEqual(row[field], rows[i][field])
            self.assertEqual(rows[i]["ctx"], f"goal {i}")
        self.assertEqual(scoring_contexts(rows, "original"), rows)
        self.assertEqual([r["ctx"] for r in scoring_contexts(rows, "blank")], ["\n"] * 3)

    def test_rejects_self_context_and_invalid_mode(self):
        rows = [{"ctx": "same"}, {"ctx": "same"}]
        for mode in ("shuffled", "unsupported"):
            with self.assertRaises(ValueError): scoring_contexts(rows, mode)
        with self.assertRaises(ValueError): scoring_contexts(rows[:1], "shuffled")
