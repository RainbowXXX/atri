import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from ai.benchmark_commonsense import scores
from ai.language import LSTMLanguageModel
from ai.train_semantics import context_contrast_loss, context_prior_scores, continuation_scores, encode_rows, mismatched_contexts, prepare, read_rows, task_objective


class SemanticTests(unittest.TestCase):
    def test_context_contrast_cancels_context_independent_option_bias(self):
        labels = torch.tensor([0, 1])
        real = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
        wrong = torch.zeros_like(real, requires_grad=True)
        bias = torch.tensor([[.4, -.7], [.5, 1.2]], requires_grad=True)
        loss = context_contrast_loss(real, wrong, labels, 2., .5)
        with_bias = context_contrast_loss(real + bias, wrong + bias, labels, 2., .5)
        torch.testing.assert_close(loss, with_bias)
        with_bias.backward()
        torch.testing.assert_close(bias.grad, torch.zeros_like(bias))
        self.assertLess(real.grad[0, 0].item(), 0)
        self.assertGreater(wrong.grad[0, 0].item(), 0)
        improved = context_contrast_loss(real.detach() * 2, wrong.detach(), labels, 2., .5)
        self.assertLess(improved.item(), loss.item())

    def test_mismatched_contexts_preserve_answers_and_never_reuse_prefix(self):
        import random
        encoded = [([1], [[3], [4]], 0), ([1], [[5], [6]], 1), ([2], [[7], [8]], 0)]
        wrong, ids = mismatched_contexts(encoded, [0, 1, 2], random.Random(4))
        for i, (row, selected) in enumerate(zip(wrong, ids)):
            self.assertNotEqual(row[0], encoded[i][0])
            self.assertEqual(row[0], encoded[selected][0])
            self.assertEqual(row[1:], encoded[i][1:])
        with self.assertRaises(ValueError):
            mismatched_contexts(encoded[:2], [0], random.Random(4))

    def test_replay_only_control_update_independent_of_task_labels(self):
        import copy
        torch.manual_seed(9)
        model = LSTMLanguageModel(width=8, layers=1)
        copies = [copy.deepcopy(model) for _ in range(3)]
        encoded = [([1, 2], [[3, 4], [5, 6, 7]], 0)]
        for i, candidate in enumerate(copies):
            optimizer = torch.optim.AdamW(candidate.parameters(), lr=.001)
            if i < 2:
                values = continuation_scores(candidate, encoded, torch.device('cpu'))
                loss, _, _ = task_objective(values, values, torch.tensor([i]), 2., 0., 0., 0.)
                wrong = continuation_scores(candidate, [([8, 9], encoded[0][1], i)], torch.device('cpu'))
                loss = loss + 0. * context_contrast_loss(values, wrong, torch.tensor([i]), 2., .5)
                loss.backward()
                self.assertTrue(all(p.grad is None or not p.grad.any() for p in candidate.parameters()))
            x, y = torch.tensor([[1, 2, 3]]), torch.tensor([[2, 3, 4]])
            torch.nn.functional.cross_entropy(candidate(x).flatten(0, 1), y.flatten()).backward()
            optimizer.step()
        for name, value in copies[0].state_dict().items():
            for candidate in copies[1:]:
                torch.testing.assert_close(value, candidate.state_dict()[name], rtol=0, atol=0)

    def test_masked_scores_match_independent_scoring_and_padding(self):
        torch.manual_seed(7)
        model = LSTMLanguageModel(width=8, layers=1)
        rows = [{"ctx": "Past text", "endings": ["one", "a longer ending"], "label": 0},
                {"ctx": "A", "endings": ["short", "different"], "label": 1}]
        encoded, _ = encode_rows(rows)
        values = continuation_scores(model, encoded, torch.device("cpu"))
        for i, row in enumerate(rows):
            for j, ending in enumerate(row["endings"]):
                _, expected = scores(model, row["ctx"], ending, torch.device("cpu"))
                self.assertAlmostEqual(values[i, j].item(), expected, places=5)
        singleton = continuation_scores(model, encoded[:1], torch.device("cpu"))
        torch.testing.assert_close(values[:1], singleton)
        torch.nn.functional.cross_entropy(values * 10, torch.tensor([0, 1])).backward()
        self.assertGreater(model.recurrent[0].weight_ih_l0.grad.abs().sum().item(), 0)

    def test_ending_permutation_only_permutes_scores(self):
        model = LSTMLanguageModel(width=8, layers=1)
        device = torch.device("cpu")
        a = continuation_scores(model, [([1, 2], [[3, 4], [5, 6, 7]], 0)], device)
        b = continuation_scores(model, [([1, 2], [[5, 6, 7], [3, 4]], 1)], device)
        torch.testing.assert_close(a.flip(-1), b)

    def test_pmi_cancels_prior_and_backpropagates_context_difference(self):
        model = LSTMLanguageModel(width=8, layers=1)
        device = torch.device("cpu")
        encoded = [([10], [[3, 4], [5, 6, 7]], 0)]
        conditional = continuation_scores(model, encoded, device)
        prior = context_prior_scores(model, encoded, device, [10])
        torch.testing.assert_close(conditional - prior, torch.zeros_like(prior), rtol=0, atol=0)
        encoded = [([1, 2], [[3, 4], [5, 6, 7]], 0)]
        ratio = continuation_scores(model, encoded, device) - context_prior_scores(model, encoded, device, [10])
        torch.nn.functional.cross_entropy(ratio * 10, torch.tensor([0])).backward()
        self.assertGreater(model.recurrent[0].weight_ih_l0.grad.abs().sum().item(), 0)

    def test_prepare_excludes_validation_identity_and_groups_sources(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"ind": i, "ctx": f"context {i}", "endings": ["yes", "no"],
                     "label": "0", "source_id": f"source{i // 2}", "split": "train"} for i in range(100)]
            pq.write_table(pa.Table.from_pylist(rows), root / "train.parquet")
            # No label column: preparation must not access validation answers.
            validation = [{"ind": 0, "ctx": "context 2", "source_id": "source2"}]
            pq.write_table(pa.Table.from_pylist(validation), root / "validation.parquet")
            args = SimpleNamespace(train_parquet=root / "train.parquet", validation_parquet=root / "validation.parquet",
                                   output=root / "prepared", seed=42, examples=10, dev_examples=2)
            prepare(args)
            training = read_rows(args.output / "train.jsonl")
            development = read_rows(args.output / "development.jsonl")
            self.assertFalse({r["source_id"] for r in training} & {r["source_id"] for r in development})
            self.assertFalse(any(r["ind"] == 0 or r["ctx"] == "context 2" or r["source_id"] == "source2"
                                 for r in training + development))
            metadata = json.loads((args.output / "metadata.json").read_text())
            self.assertFalse(metadata["validation_labels_read"])


if __name__ == "__main__":
    unittest.main()
