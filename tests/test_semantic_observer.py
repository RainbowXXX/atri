import unittest
from types import SimpleNamespace

import torch

from ai.language import LSTMLanguageModel
from ai.semantic_observer import (SemanticQuery, SemanticTextSource, TextObservationController, bm25, catalog,
                                  contrastive_loss, encode_features, retrieval_metrics)


class SemanticObserverTests(unittest.TestCase):
    def test_padding_does_not_change_features(self):
        torch.manual_seed(1)
        core = LSTMLanguageModel(8, 1, 20, 4, 2).eval()
        sequences = [[1, 2], [3, 4, 5, 6]]
        together = encode_features(core, sequences, 2, "cpu")
        separate = encode_features(core, sequences, 1, "cpu")
        torch.testing.assert_close(together, separate, atol=1e-6, rtol=1e-5)

    def test_source_cannot_read_unappended_evidence(self):
        controller = SemanticQuery(8, 4).eval()
        source = SemanticTextSource(controller)
        query = controller.query(torch.ones(8))
        self.assertEqual(source.observe(query), [])
        source.append("past evidence", torch.ones(8))
        self.assertEqual(source.observe(query, budget=5)[0][1], "past evidence")
        self.assertEqual(len(source.observe(query, budget=5)), 1)
        with self.assertRaises(ValueError):
            source.observe(query, budget=0)

    def test_duplicate_supports_are_positive(self):
        model = SemanticQuery(8, 4)
        features = torch.randn(2, 8)
        loss = contrastive_loss(model, features, features, ["same", "same"])
        self.assertAlmostEqual(loss.item(), 0, places=6)
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_catalog_and_ranking(self):
        features = {"source_ids": ["a", "b", "a"], "question": torch.zeros(3, 8)}
        indices, targets = catalog(features)
        self.assertEqual(indices, [0, 1])
        self.assertEqual(targets.tolist(), [0, 1, 0])
        report = retrieval_metrics(torch.tensor([[2., 1.], [2., 1.], [2., 1.]]), targets)
        self.assertAlmostEqual(report["top1"], 2 / 3, places=6)
        self.assertAlmostEqual(report["mrr"], 5 / 6, places=6)

    def test_lexical_baseline(self):
        scores = bm25(["water freezing", "plants"], ["plants grow", "water freezes by freezing"])
        self.assertEqual(scores.argmax(-1).tolist(), [1, 0])

    def test_live_text_queries_preserve_core(self):
        class Tokenizer:
            def encode(self, text):
                return SimpleNamespace(ids=[int(x) for x in text.split()])

            def decode(self, tokens):
                return " ".join(str(x) for x in tokens)

        core = LSTMLanguageModel(8, 1, 20)
        core.text_tokenizer = Tokenizer()
        model = SemanticQuery(16, 4)
        before = {name: value.clone() for name, value in core.state_dict().items()}
        observer = TextObservationController(core, model, max_support=2)
        self.assertEqual(observer.observe("1 2"), [])
        observer.ingest("1 2 3 4")
        self.assertEqual(observer.observe("1 2")[0][1], "1 2")
        for name, value in core.state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
