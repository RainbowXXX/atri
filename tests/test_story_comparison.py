import unittest

from ai.story_comparison import paired


class PairedStoryTests(unittest.TestCase):
    def test_discordance_and_pair_guard(self):
        a = [{"ind": i, "label": 1, "prediction": p} for i, p in enumerate([1, 1, 0, 1])]
        b = [{"ind": i, "label": 1, "prediction": p} for i, p in enumerate([0, 0, 1, 1])]
        result = paired(a, b, "prediction")
        self.assertEqual((result["wins"], result["losses"]), (2, 1))
        self.assertEqual(result["accuracy_difference"], 0.25)
        self.assertEqual(result["mcnemar_exact_p"], 1)
        self.assertEqual(paired(a, a, "prediction")["paired_normal_95ci"], [0, 0])
        b[0]["ind"] = 999
        with self.assertRaisesRegex(ValueError, "IDs/labels"):
            paired(a, b, "prediction")


if __name__ == "__main__":
    unittest.main()
