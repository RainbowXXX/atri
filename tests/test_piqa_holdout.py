import unittest

from ai.piqa_holdout import select


class PIQAHoldoutTests(unittest.TestCase):
    def test_excludes_history_duplicates_and_training_without_label_selection(self):
        rows = [{"goal": goal, "sol1": "a", "sol2": "b", "label": 0}
                for goal in ("old", " OLD ", "training", "new", "dup", "Dup")]
        result = select(rows, {0}, {"training"})
        self.assertEqual([r["ind"] for r in result], [3])
        changed = select([{**r, "label": 1} for r in rows], {0}, {"training"})
        self.assertEqual([r["ind"] for r in result], [r["ind"] for r in changed])
        with self.assertRaises(ValueError):
            select(rows, {99}, set())
