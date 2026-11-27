import unittest

from ai.equivalence_holdout import reserve, metrics


class HoldoutTests(unittest.TestCase):
    def test_reservation_excludes_question_overlap_and_reversed_pairs(self):
        def row(a, b): return {"question1": a, "question2": b}
        used = [row(" A ", "B")]
        rows = [row("a", "C"), row("D", "E"), row("e", " d "), row("F", "G")]
        selected, eligible = reserve(rows, used, 2, 42)
        self.assertEqual(eligible, 2)
        self.assertEqual({r["question1"] for r in selected}, {"D", "F"})
        self.assertEqual(selected, reserve(rows, used, 2, 42)[0])
        with self.assertRaises(ValueError): reserve(rows, used, 3, 42)

    def test_confusion_metrics_include_false_positives_and_negatives(self):
        result = metrics([True, True, False, False], [True, False, True, False])
        self.assertEqual(result, {"accuracy": .5, "f1": .5, "tp": 1, "fp": 1, "fn": 1})


if __name__ == "__main__": unittest.main()
