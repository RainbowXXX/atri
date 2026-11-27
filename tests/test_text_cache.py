import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from ai.precision_observer import PrecisionTextSource
from ai.text_cache import CachedTextSource, Slots, TextEviction, rollout


class Keys:
    width = 2

    def key(self, features):
        return features


class TextCacheTests(unittest.TestCase):
    def source(self, strategy="lru", capacity=1):
        tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        archive = PrecisionTextSource(Keys(), tokenizer, 2, 4)
        archive.append("a a a a", torch.tensor([1., 0.]))
        archive.append("b b b b", torch.tensor([0., 1.]))
        return archive, CachedTextSource(archive, TextEviction(2, 4), capacity, strategy)

    def test_precision_upgrade_hit_and_ownership(self):
        archive, cache = self.source()
        query = torch.tensor([1., 0., 0.])
        first = cache.observe(query)
        first.tokens[0] = 99
        self.assertEqual(cache.observe(query).tokens, [1, 1])
        fine = cache.observe(torch.tensor([1., 0., 1.]))
        self.assertEqual(fine.tokens, [1, 1, 1, 1])
        self.assertEqual(cache.observe(query).tokens, [1, 1])
        self.assertEqual([row["tokens"] for row in archive.read_log], [2, 4])
        self.assertEqual(sum(row["external_tokens"] for row in cache.read_log), 6)
        self.assertEqual(sum(row["tokens"] for row in cache.read_log), 10)

    def test_evicted_text_is_reread_and_restored(self):
        archive, cache = self.source()
        a, b = torch.tensor([1., 0., 1.]), torch.tensor([0., 1., 1.])
        original = cache.observe(a)
        cache.observe(b)
        self.assertEqual(list(cache.packets), [1])
        restored = cache.observe(a)
        self.assertEqual(restored, original)
        self.assertEqual(len(archive.read_log), 3)
        self.assertEqual(cache.slots.frequency.shape, (1, 1))

    def test_bypass_empty_source_and_late_ingest(self):
        archive, cache = self.source("learned")
        with patch.object(cache.policy, "forward", return_value=torch.tensor([[0., 1.]])):
            cache.observe(torch.tensor([1., 0., 1.]))
            cache.observe(torch.tensor([0., 1., 1.]))
        self.assertEqual(list(cache.packets), [0])
        tokenizer = archive.tokenizer
        empty = CachedTextSource(PrecisionTextSource(Keys(), tokenizer, 2, 4), TextEviction(2, 4))
        self.assertIsNone(empty.observe(torch.tensor([1., 0., 1.])))
        empty.append("a a", torch.tensor([1., 0.]))
        self.assertEqual(empty.observe(torch.tensor([1., 0., 1.])).tokens, [1, 1])

    def test_causal_controls_and_no_future_teacher_in_runtime(self):
        torch.manual_seed(1)
        policy = TextEviction(2, 4).eval()
        queries = torch.randn(2, 6, 2)
        full, _ = policy.encode(queries)
        state, pieces = None, []
        for i in range(6):
            control, state = policy.encode(queries[:, i:i + 1], state)
            pieces.append(control)
        torch.testing.assert_close(full, torch.cat(pieces, 1))
        changed = queries.clone()
        changed[:, 3:] *= -9
        torch.testing.assert_close(policy.encode(changed)[0][:, :3], full[:, :3])
        data = {"queries": queries[0], "keys": torch.eye(2), "selected": torch.tensor([0, 1, 0, 1, 1, 0]),
                "lengths": torch.tensor([4, 4])}
        with patch("ai.text_cache.oracle_victim", side_effect=AssertionError("Future access")):
            rollout(policy, data, torch.arange(6)[None], 1)
            archive, cache = self.source("learned")
            cache.observe(torch.tensor([1., 0., 1.]))
            cache.observe(torch.tensor([0., 1., 1.]))

    def test_supervision_reaches_recurrent_parameters(self):
        policy = TextEviction(2, 4)
        data = {"queries": torch.randn(6, 2), "keys": torch.eye(2),
                "selected": torch.tensor([0, 1, 0, 1, 0, 1]), "lengths": torch.tensor([3, 4])}
        loss, _ = rollout(policy, data, torch.arange(6)[None], 1, supervise=True)
        loss.backward()
        self.assertGreater(float(policy.recurrent.weight_ih_l0.grad.abs().sum()), 0.)
        slots = Slots(2, 3, "cpu")
        self.assertEqual(sum(value.numel() for value in (slots.ids, slots.last, slots.frequency, slots.inserted)), 24)

    def test_cache_and_adaptive_reader_preserve_actions_and_answers(self):
        from ai.precision_observer import DetailPolicy
        from ai.span_reader import SpanReader
        from ai.token_observer import TokenObservedQA, TokenQuery
        torch.manual_seed(4)
        tokenizer = self.source()[0].tokenizer
        embedding = torch.randn(3, 8)
        query = TokenQuery(embedding, 4, 6).eval()
        reader = SpanReader(embedding, 4, 0.).eval()
        limits = {"max_support": 4, "max_question": 4, "max_span": 2}
        checkpoint = {"hashes": {"core": "same"}, "limits": limits}
        reader_checkpoint = {**checkpoint, "tokenizer_json": tokenizer.to_str(), "threshold": -1e9}
        pipeline = TokenObservedQA(query, tokenizer, checkpoint, reader, reader_checkpoint, 2)
        pipeline.ingest("a a b b")
        detail = DetailPolicy(6, 4).eval()
        expected = pipeline.adaptive_answer("a", detail, {"threshold": -2.})
        archive = pipeline.source
        archive.read_log.clear()
        pipeline.source = CachedTextSource(archive, TextEviction(6, 4), 1)
        first = pipeline.adaptive_answer("a", detail, {"threshold": -2.})
        second = pipeline.adaptive_answer("a", detail, {"threshold": -2.})
        self.assertEqual(expected, first)
        self.assertEqual(first, second)
        self.assertEqual(sum(event["tokens"] for event in archive.read_log), 6)
        self.assertEqual(sum(event["external_tokens"] for event in pipeline.source.read_log), 6)
        self.assertEqual(sum(event["tokens"] for event in pipeline.source.read_log), 12)


if __name__ == "__main__":
    unittest.main()
