import unittest

import torch

from ai.benchmark_commonsense import clean, pmi_scores, scores
from ai.language import LSTMLanguageModel


class BenchmarkTests(unittest.TestCase):
    def test_preprocess(self):
        self.assertEqual(clean(" Something [title] happens [metadata]  here "), "Something. happens here")

    def test_only_continuation_is_scored(self):
        model = LSTMLanguageModel(width=8, layers=1)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        total, average = scores(model, "A long context", "short", torch.device("cpu"))
        self.assertAlmostEqual(total / average, 6, places=5)
        total2, _ = scores(model, "Different", "short", torch.device("cpu"))
        self.assertAlmostEqual(total, total2, places=5)

    def test_pmi_matches_batched_context_difference(self):
        from ai.train_semantics import context_prior_scores, continuation_scores, encode_rows

        model = LSTMLanguageModel(width=8, layers=1)
        device = torch.device("cpu")
        rows = [{"ctx": "A person is thirsty", "endings": ["drinks water", "wears a hat"], "label": 0}]
        encoded, _ = encode_rows(rows)
        with torch.no_grad():
            expected = continuation_scores(model, encoded, device) - context_prior_scores(model, encoded, device, [10])
        for index, ending in enumerate(rows[0]["endings"]):
            self.assertAlmostEqual(pmi_scores(model, rows[0]["ctx"], ending, device),
                                   expected[0, index].item(), places=5)


if __name__ == "__main__":
    unittest.main()
