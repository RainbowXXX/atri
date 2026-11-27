import unittest

from ai.prepare_physical import partition, goal_key


class PhysicalPreparationTests(unittest.TestCase):
    def test_normalized_goal_exclusion_grouping_and_duplicate_removal(self):
        rows = [{"goal": f"Goal {i}", "sol1": "yes", "sol2": "no"} for i in range(100)]
        rows += [{"goal": " goal   1 ", "sol1": "other", "sol2": "no"}]
        train, dev, removed = partition(rows, [0] * len(rows), [" GOAL 0 "])
        self.assertEqual(removed, 2)
        self.assertEqual(len(train) + len(dev), 99)
        self.assertTrue(train and dev)
        self.assertFalse({r['source_id'] for r in train} & {r['source_id'] for r in dev})
        self.assertNotIn("goal 0", {goal_key(r['ctx']) for r in train + dev})
        self.assertEqual(len({goal_key(r['ctx']) for r in train + dev}), 99)

    def test_labels_must_match_rows_and_binary_choices(self):
        row = {"goal": "attach a leg", "sol1": "weld", "sol2": "paint"}
        with self.assertRaises(ValueError): partition([row], [], [])
        with self.assertRaises(ValueError): partition([row], [2], [])


if __name__ == "__main__": unittest.main()
