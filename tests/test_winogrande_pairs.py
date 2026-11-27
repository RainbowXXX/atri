import unittest

import torch

from ai.benchmark_referent import pair_measurements
from ai.prepare_winogrande import canonical, prepare_rows
from ai.train_semantics import paired_context_indices, paired_relation_loss


def raw(sentence, answer, first="alex", second="bob"):
    return {"sentence": sentence, "option1": first, "option2": second, "answer": answer}


class WinograndePairTests(unittest.TestCase):
    def test_pair_metrics_distinguish_bias_from_correct_contextual_answers(self):
        rows = [{"pair_id": "a", "label": 0, "token_normalized_prediction": 0},
                {"pair_id": "a", "label": 1, "token_normalized_prediction": 0}]
        self.assertEqual(pair_measurements(rows), {"pairs": 1, "both_correct": 0., "both_wrong": 0., "prediction_flip_rate": 0.,
                                                  "correct_direction_given_flip": None})
        rows[1]["token_normalized_prediction"] = 1
        self.assertEqual(pair_measurements(rows)["both_correct"], 1.)
        rows[0]["token_normalized_prediction"], rows[1]["token_normalized_prediction"] = 1, 0
        self.assertEqual(pair_measurements(rows), {"pairs": 1, "both_correct": 0., "both_wrong": 1., "prediction_flip_rate": 1.,
                                                  "correct_direction_given_flip": 0.})
        with self.assertRaises(ValueError): pair_measurements(rows[:1])

    def test_canonical_option_reordering_preserves_correct_referent(self):
        a = canonical(raw("alex thanked bob because _ helped.", "1"), 0)
        b = canonical(raw("alex thanked bob because _ helped.", "2", "bob", "alex"), 1)
        self.assertEqual(a["endings"], b["endings"])
        self.assertEqual(a["label"], b["label"])

    def test_guard_reads_no_labels_and_removes_entire_neighbor_component(self):
        rows = [raw("alex thanked bob because _ helped.", "1"),
                raw("alex thanked bob because _ cried.", "2"),
                raw("alex praised bob because _ cried.", "1")]
        guard = [{"sentence": "alex praised bob because _ smiled.", "option1": "alex", "option2": "bob"}]
        splits, stats = prepare_rows(rows, guard)
        self.assertFalse(splits["train"] or splits["development"])
        self.assertEqual(stats["excluded_guard_neighbor_component_rows"], 3)

    def test_source_split_independent_of_label_and_disjoint_raw_row_matching(self):
        rows = [raw(f"alex thanked bob because _ {verb}.", answer, f"alex {i}", f"bob {i}")
                for i in range(100) for verb, answer in (("helped", "1"), ("cried", "2"))]
        a, _ = prepare_rows(rows, [])
        b, _ = prepare_rows([{**r, "answer": "2" if r["answer"] == "1" else "1"} for r in rows], [])
        self.assertTrue(a["train"] and a["development"])
        for split in a:
            self.assertEqual([(r["ind"], r["source_id"], r["pair_id"]) for r in a[split]],
                             [(r["ind"], r["source_id"], r["pair_id"]) for r in b[split]])
            self.assertEqual(len({r["ind"] for r in a[split]}), len(a[split]))
        self.assertFalse({r["source_id"] for r in a["train"]} & {r["source_id"] for r in a["development"]})

    def test_conflicting_exact_duplicates_are_removed(self):
        rows = [raw("alex thanked bob because _ helped.", "1"),
                raw("alex thanked bob because _ helped.", "2"),
                raw("alex thanked bob because _ cried.", "2")]
        splits, stats = prepare_rows(rows, [])
        self.assertEqual(stats["deduplicated_consistent_rows"], 1)
        self.assertFalse(splits["train"] or splits["development"])

    def test_pair_loss_cancels_option_bias_and_improves_with_both_answers(self):
        scores = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
        labels = torch.tensor([0, 1])
        bias = torch.tensor([4., -2.], requires_grad=True)
        original = paired_relation_loss(scores, labels, 2., .5)
        changed = paired_relation_loss(scores + bias, labels, 2., .5)
        torch.testing.assert_close(original, changed)
        changed.backward()
        torch.testing.assert_close(bias.grad, torch.zeros_like(bias))
        self.assertLess(scores.grad[0, 0].item(), 0)
        self.assertLess(scores.grad[1, 1].item(), 0)
        self.assertLess(paired_relation_loss(2 * scores.detach(), labels, 2., .5).item(), original.item())
        with self.assertRaises(ValueError): paired_relation_loss(scores, torch.tensor([0, 0]), 2., .5)

    def test_pair_validation_rejects_lost_relation_after_tokenization(self):
        rows = [{"pair_id": "pair", "source_id": "source"}] * 2
        encoded = [([1], [[3], [4]], 0), ([2], [[3], [4]], 1)]
        self.assertEqual(paired_context_indices(rows, encoded), [[0, 1]])
        with self.assertRaises(ValueError): paired_context_indices(rows, [encoded[0], ([1], [[3], [4]], 1)])
        with self.assertRaises(ValueError): paired_context_indices(rows, [encoded[0], ([2], [[4], [3]], 1)])


if __name__ == "__main__": unittest.main()
