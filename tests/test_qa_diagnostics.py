import unittest

import torch
from torch import nn

from ai.qa_diagnostics import diagnose
from ai.qa import answer_cross_entropy


class FixedModel(nn.Module):
    def forward(self, tokens):
        # Input IDs index predeclared predictions, independent of batch padding.
        predictions = torch.tensor([0, 2, 3, 4, 1])[tokens]
        return nn.functional.one_hot(predictions, 5).float() * 5


class DiagnosticTests(unittest.TestCase):
    def test_weighting_changes_only_first_supervised_target_and_normalizes(self):
        logits = torch.tensor([[[3., 0.], [0., 2.], [0., 0.]],
                               [[0., 0.], [2., 0.], [0., 1.]]], requires_grad=True)
        target = torch.tensor([[-100, 0, 1], [-100, -100, 0]])
        losses = nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-100,
                                             reduction="none").reshape_as(target)
        expected = (4 * losses[0, 1] + losses[0, 2] + 4 * losses[1, 2]) / 9
        actual = answer_cross_entropy(logits, target, 4.)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertEqual(logits.grad[0, 0].abs().sum().item(), 0)
        self.assertEqual(logits.grad[1, :2].abs().sum().item(), 0)
        torch.testing.assert_close(answer_cross_entropy(logits, target), losses.sum() / 3)
        for weight in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                answer_cross_entropy(logits, target, weight)

    def test_first_continuation_eos_and_padding_are_separate(self):
        examples = [([0, 1, 2, 3], [-100, 2, 3, 4]),
                    ([0, 4, 3], [-100, 2, 4])]
        summary, details = diagnose(FixedModel(), examples, 4, "cpu", 2)
        self.assertEqual(summary["buckets"]["first"]["accuracy"], .5)
        self.assertEqual(summary["buckets"]["continuation"]["tokens"], 1)
        self.assertEqual(summary["buckets"]["eos"]["accuracy"], 1)
        self.assertEqual(summary["buckets"]["all"]["tokens"], 5)
        self.assertEqual(summary["all_gold_prefix_tokens_correct"], .5)
        self.assertEqual(details[1]["first_error_position"], 0)
        self.assertEqual(details[1]["first_token_rank"], 2)
        single, _ = diagnose(FixedModel(), examples, 4, "cpu", 1)
        self.assertEqual(single, summary)

    def test_rejects_noncontiguous_or_missing_eos_targets(self):
        for labels in ([-100, 2, -100, 4], [-100, 2, 3, 1], [-100, 4, 4, 4]):
            with self.assertRaises(ValueError):
                diagnose(FixedModel(), [([0, 1, 2, 3], labels)], 4, "cpu")
        with self.assertRaises(ValueError):
            diagnose(FixedModel(), [], 4, "cpu")


if __name__ == "__main__":
    unittest.main()
