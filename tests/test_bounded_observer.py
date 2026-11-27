import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from ai.observer_language import ObserverLanguageModel, TextArchive
from ai.train_observer import evaluate, precision_target


class BoundedObservationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(63)

    def source(self, strategy):
        key = lambda tokens: nn.functional.one_hot(tokens[:, 0], 3).float()
        source = TextArchive(key, 1, cache_capacity=1, eviction=strategy, coarse_tokens=2)
        source.append(torch.tensor([[0, 3, 4, 5], [1, 6, 7, 8]]))
        source.append(torch.tensor([[1, 6, 7, 8], [0, 3, 4, 5]]))
        return source

    def test_batched_cache_and_precision_match_uncached_payloads(self):
        embedding, keep = nn.Embedding(12, 3), nn.Linear(3, 1)
        nn.init.zeros_(keep.weight)
        nn.init.zeros_(keep.bias)
        # Each row selects a different physical source, then upgrades/downgrades
        # precision and revisits an evicted source.
        requests = [(0, .1), (0, .9), (0, .1), (1, .9), (0, .9)]
        for strategy in ('retention', 'lru', 'fifo'):
            cached, baseline = self.source(strategy), self.source('no_cache')
            with torch.no_grad():
                for key, detail in requests:
                    query = nn.functional.one_hot(torch.tensor([key, key]), 3).float()
                    level = torch.full((2, 1), detail)
                    actual = cached.observe(query, level, embedding, keep, 1)
                    expected = baseline.observe(query, level, embedding, keep, 1)
                    torch.testing.assert_close(actual.summary, expected.summary, rtol=0, atol=0)
                    torch.testing.assert_close(actual.attention, expected.attention, rtol=0, atol=0)
                    self.assertTrue(all(len(row) <= 1 for row in cached.cache))
            self.assertEqual(cached.cache_hits, 2)
            self.assertEqual(cached.evictions, 4)
            self.assertLess(cached.external_tokens, baseline.external_tokens)
            self.assertFalse(any(baseline.cache))

    def test_coarse_read_and_unselected_payload_do_not_expose_suffix(self):
        source = self.source('no_cache')
        altered = source.fork()
        altered.chunks = [chunk.clone() for chunk in source.chunks]
        for chunk in altered.chunks:
            chunk[:, 2:] = 11
        embedding, keep = nn.Embedding(12, 3), nn.Linear(3, 1)
        nn.init.zeros_(keep.weight)
        nn.init.zeros_(keep.bias)
        query = torch.tensor([[1., 0., 0.], [1., 0., 0.]])
        with torch.no_grad():
            a = source.observe(query, torch.zeros(2, 1), embedding, keep, 1)
            b = altered.observe(query, torch.zeros(2, 1), embedding, keep, 1)
        torch.testing.assert_close(a.summary, b.summary, rtol=0, atol=0)
        self.assertEqual(a.external_tokens, 4)
        # Fine-reading row 0 must still never encode row 0's unselected chunk.
        altered = source.fork()
        altered.chunks = [chunk.clone() for chunk in source.chunks]
        altered.chunks[1][0, 1:] = 11
        altered.chunks[0][1, 1:] = 11
        with torch.no_grad():
            a = source.observe(query, torch.ones(2, 1), embedding, keep, 1)
            b = altered.observe(query, torch.ones(2, 1), embedding, keep, 1)
        torch.testing.assert_close(a.summary, b.summary, rtol=0, atol=0)

    def test_precision_oracle_is_training_only_and_does_not_mutate_runtime(self):
        model = ObserverLanguageModel(width=8, layers=1, capacity=1, vocab_size=12)
        source = TextArchive(model.encode_source_key, 2, cache_capacity=1, coarse_tokens=2)
        source.append(torch.tensor([[1, 2, 3, 4]]))
        x, y = torch.tensor([[5, 6, 7]]), torch.tensor([[6, 7, 8]])
        with torch.no_grad():
            model.step(x, source, detail_override=0.)
        original = source.cache[0][0]
        embeddings = original.embeddings.clone()
        clock, reads = source.time, source.external_tokens
        weights = {key: value.clone() for key, value in model.state_dict().items()}
        label = precision_target(model, source, None, x, y, .001)
        self.assertFalse(label.requires_grad)
        self.assertEqual(source.time, clock)
        self.assertEqual(source.external_tokens, reads)
        self.assertEqual(original.precision, 0)
        torch.testing.assert_close(original.embeddings, embeddings, rtol=0, atol=0)
        _, _, observation = model.step(x, source)
        nn.functional.binary_cross_entropy(observation.detail.squeeze(), label).backward()
        self.assertGreater(model.detail_head.bias.grad.abs().sum().item(), 0)
        args = SimpleNamespace(seed=4, cue_length=2, eval_episodes=2, length=4, chunks=3,
                               cache_capacity=1, coarse_tokens=2, eviction='retention', online_lr=.001)
        with patch('ai.train_observer.precision_target', side_effect=AssertionError('future labels')):
            evaluate(model, [torch.arange(24) % 12], args, torch.device('cpu'), online=True)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, weights[key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
