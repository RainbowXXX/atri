import unittest

from ai.commonsense_holdout import historical_ids, select


class HoldoutTests(unittest.TestCase):
    def test_source_context_exclusion_and_determinism(self):
        rows = [{"ind": i, "ctx": f"context {i}", "source_id": f"source{i}",
                 "endings": ["a", "b", "c", "d"], "label": str(i % 4)} for i in range(10)]
        rows[1]["source_id"] = rows[0]["source_id"]
        rows[2]["ctx"] = rows[0]["ctx"]
        rows[5]["source_id"] = rows[4]["source_id"]
        a, counts = select(rows, {0}, {"context 3"}, 4, 42)
        b, _ = select(rows, {0}, {"context 3"}, 4, 42)
        self.assertEqual(a, b)
        self.assertFalse({r["ind"] for r in a} & {0, 1, 2, 3})
        self.assertEqual(len({r["source_id"] for r in a}), 4)
        self.assertEqual(counts["previous_sources"], 1)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            select(rows, {0}, {"context 3"}, 7, 42)

    def test_history_uses_identities_only(self):
        report = {"nested": {"dataset": "Rowan/hellaswag", "details": [
            {"ind": "3", "label": 0, "prediction": 1}, {"ind": 4, "label": 2, "prediction": 3}]}}
        self.assertEqual(historical_ids(report), {3, 4})
        self.assertEqual(historical_ids({"dataset": "PIQA", "details": [{"ind": 99}]}), set())

    def test_ambiguous_historical_ids_exclude_every_source(self):
        rows = [{"ind": i, "ctx": f"context {i}", "source_id": f"source{i}",
                 "endings": ["a", "b", "c", "d"], "label": 0} for i in range(5)]
        rows.append({**rows[0], "ctx": "other context", "source_id": "other source"})
        chosen, counts = select(rows, {0}, set(), 4, 42)
        self.assertEqual({row["ind"] for row in chosen}, {1, 2, 3, 4})
        self.assertEqual(counts["historical_rows"], 2)
        self.assertEqual(counts["previous_sources"], 2)


if __name__ == "__main__":
    unittest.main()
