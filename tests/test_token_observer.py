import unittest

import torch

from ai.precision_observer import DetailPolicy
from ai.span_reader import SpanReader
from ai.token_observer import TokenObservedQA, TokenQuery, catalog, contrastive


class TokenQueryTests(unittest.TestCase):
    def test_padding_invariance_and_unit_vectors(self):
        torch.manual_seed(1)
        model = TokenQuery(torch.randn(12, 8), hidden=4, width=6).eval()
        short = model.vectors([[1, 2]], True)
        batched = model.vectors([[1, 2], [3, 4, 5, 6]], True)
        torch.testing.assert_close(short[0], batched[0], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(batched.norm(dim=-1), torch.ones(2))
        with self.assertRaises(ValueError):
            model.query([])

    def test_multi_positive_loss_and_frozen_embedding(self):
        torch.manual_seed(2)
        model = TokenQuery(torch.randn(12, 8), hidden=4, width=6)
        questions, evidence = [[1, 2], [2, 3]], [[4, 5], [4, 5]]
        loss = contrastive(model, questions, evidence, ["same", "same"], .07)
        self.assertAlmostEqual(loss.item(), 0., places=5)
        loss = contrastive(model, questions, [[4, 5], [6, 7]], ["a", "b"], .07)
        loss.backward()
        self.assertIsNone(model.embedding.weight.grad)
        self.assertGreater(model.encoder.weight_ih_l0.grad.abs().sum().item(), 0)

    def test_catalog_deduplicates_shared_evidence(self):
        self.assertEqual(catalog({"identities": ["a", "b", "a"]}), ([0, 1], [0, 1, 0]))

    def test_adaptive_query_reads_only_ingested_source_and_charges_reread(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "one": 1, "two": 2,
                                                "three": 3, "four": 4, "what": 5}))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        embedding = torch.randn(6, 8)
        query, reader = TokenQuery(embedding, 4, 6).eval(), SpanReader(embedding, 4, 0.).eval()
        limits = {"max_support": 4, "max_question": 4, "max_span": 2}
        checkpoint = {"hashes": {"core": "same"}, "limits": limits}
        reader_checkpoint = {**checkpoint, "tokenizer_json": tokenizer.to_str(), "threshold": -1e9}
        pipeline = TokenObservedQA(query, tokenizer, checkpoint, reader, reader_checkpoint, coarse_limit=2)
        policy = DetailPolicy(6, 4).eval()
        self.assertEqual(pipeline.adaptive_answer("what", policy, {"threshold": -2.})["reader_evidence_tokens"], 0)
        pipeline.ingest("one two three four")
        result = pipeline.adaptive_answer("what", policy, {"threshold": -2.})
        self.assertTrue(result["upgrade"])
        self.assertEqual(result["source"], 0)
        self.assertEqual(result["reader_evidence_tokens"], 6)
        self.assertEqual([x["tokens"] for x in pipeline.source.read_log], [2, 4])
        self.assertEqual(len(pipeline.source.keys), 1)


if __name__ == "__main__":
    unittest.main()
