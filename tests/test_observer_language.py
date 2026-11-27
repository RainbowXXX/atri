import unittest
from types import SimpleNamespace

import torch
from torch import nn

from ai.observer_language import ObserverLanguageModel, SessionAdapter, TextArchive, consumed_update_loss


class ObserverTests(unittest.TestCase):
    def test_online_evaluation_keeps_rng_and_uses_configurable_vocab(self):
        from ai.train_observer import evaluate

        model = ObserverLanguageModel(width=8, layers=1, capacity=1, vocab_size=12)
        args = SimpleNamespace(seed=42, cue_length=2, online_lr=0.001,
                               eval_episodes=2, length=4, chunks=3)
        documents = [torch.arange(40) % 12]
        before = torch.get_rng_state().clone()
        first = evaluate(model, documents, args, torch.device("cpu"), online=True)
        torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
        second = evaluate(model, documents, args, torch.device("cpu"), online=True)
        self.assertEqual(first, second)
        self.assertEqual(first["score_unit"], "subword")

    def test_unconsumed_boundary_label_cannot_change_online_update(self):
        adapter = SessionAdapter(vocab_size=5)
        logits = torch.randn(1, 3, 5)
        a = consumed_update_loss(adapter, logits, torch.tensor([[1, 2, 3]]))
        b = consumed_update_loss(adapter, logits, torch.tensor([[1, 2, 4]]))
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        a.backward()
        first = {k: p.grad.clone() for k, p in adapter.named_parameters()}
        adapter.zero_grad()
        b.backward()
        for key, parameter in adapter.named_parameters():
            torch.testing.assert_close(first[key], parameter.grad, rtol=0, atol=0)

    def test_future_bytes_cannot_change_earlier_predictions(self):
        torch.manual_seed(1)
        model = ObserverLanguageModel(width=16, layers=1).eval()
        archive = TextArchive()
        archive.append(torch.tensor([[1, 2, 3]]))
        with torch.no_grad():
            a, _, _ = model.step(torch.tensor([[4, 5, 6]]), archive)
            b, _, _ = model.step(torch.tensor([[4, 5, 99]]), archive)
        torch.testing.assert_close(a[:, :2], b[:, :2])
        self.assertEqual(len(archive.chunks), 1)

    def test_empty_source_and_capacity(self):
        model = ObserverLanguageModel(width=16, layers=1, capacity=1)
        archive = TextArchive()
        tokens = torch.tensor([[1, 2, 3]])
        _, state, observation = model.step(tokens, archive)
        self.assertEqual(observation.attention.numel(), 0)
        for i in range(4):
            archive.append(tokens + i)
        _, _, observation = model.step(tokens, archive, state)
        self.assertEqual((observation.attention > 0).sum().item(), 1)
        self.assertEqual(len(archive.chunks), 4)

    def test_query_and_precision_change_observation(self):
        archive = TextArchive()
        archive.append(torch.tensor([[0, 0, 1]]))
        archive.append(torch.tensor([[2, 2, 3]]))
        embedding = nn.Embedding(4, 2)
        with torch.no_grad():
            embedding.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]))
        keep = nn.Linear(2, 1)
        nn.init.zeros_(keep.weight)
        nn.init.zeros_(keep.bias)
        a = archive.observe(torch.tensor([[1., 0.]]), torch.tensor([[0.]]), embedding, keep, 1)
        b = archive.observe(torch.tensor([[-1., 0.]]), torch.tensor([[0.]]), embedding, keep, 1)
        fine = archive.observe(torch.tensor([[1., 0.]]), torch.tensor([[1.]]), embedding, keep, 1)
        self.assertEqual(a.attention.argmax(-1).item(), 0)
        self.assertEqual(b.attention.argmax(-1).item(), 1)
        self.assertGreater(fine.summary[0, 0].item(), a.summary[0, 0].item())

    def test_online_update_is_session_local(self):
        model = ObserverLanguageModel(width=16, layers=1)
        frozen = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            logits, _, _ = model.step(torch.tensor([[1, 2, 3]]), TextArchive())
        adapter = SessionAdapter()
        other = SessionAdapter()
        torch.testing.assert_close(adapter(logits), logits)
        optimizer = torch.optim.SGD(adapter.parameters(), lr=0.1)
        for _ in range(3):
            optimizer.zero_grad()
            nn.functional.cross_entropy(adapter(logits).reshape(-1, 257), torch.tensor([2, 3, 4])).backward()
            optimizer.step()
        self.assertFalse(torch.equal(adapter(logits), logits))
        torch.testing.assert_close(other(logits), logits)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, frozen[key])

    def test_retrieval_supervision_reaches_query_and_keep(self):
        torch.manual_seed(3)
        model = ObserverLanguageModel(width=16, layers=1, capacity=2)
        archive = TextArchive()
        archive.append(torch.tensor([[1, 2, 3, 4]]))
        archive.append(torch.tensor([[5, 6, 7, 8]]))
        _, state, _ = model.step(torch.tensor([[1, 2]]), TextArchive())
        _, _, observation = model.step(torch.tensor([[2]]), archive, state)
        (-observation.retained[:, 0].log().mean()).backward()
        self.assertGreater(model.query.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.keep.weight.grad.abs().sum().item(), 0)

    def test_bounded_archive_reads_only_selected_detail_and_reuses_cache(self):
        torch.manual_seed(17)
        model = ObserverLanguageModel(width=8, layers=1, capacity=1, vocab_size=12).eval()
        archive = TextArchive(model.encode_source_key, key_length=3,
                              cache_capacity=1, coarse_tokens=2)
        archive.append(torch.tensor([[1, 2, 3, 4]]))
        query = archive.keys[0].clone()
        coarse = archive.observe(query, torch.zeros(1, 1), model.embedding, model.keep, 1)
        self.assertEqual(coarse.external_tokens, 2)
        self.assertEqual(coarse.cache_misses, 1)
        self.assertEqual(coarse.cache_hits, 0)
        repeated = archive.observe(query, torch.zeros(1, 1), model.embedding, model.keep, 1)
        self.assertEqual(repeated.external_tokens, 0)
        self.assertEqual(repeated.cache_hits, 1)
        upgraded = archive.observe(query, torch.ones(1, 1), model.embedding, model.keep, 1)
        self.assertEqual(upgraded.external_tokens, 4)
        self.assertEqual(upgraded.cache_misses, 1)
        detailed_hit = archive.observe(query, torch.ones(1, 1), model.embedding, model.keep, 1)
        self.assertEqual(detailed_hit.external_tokens, 0)
        self.assertEqual(detailed_hit.cache_hits, 1)
        self.assertLessEqual(len(archive.cache[0]), 1)

    def test_bounded_archive_evicts_and_can_reread_old_event(self):
        torch.manual_seed(19)
        model = ObserverLanguageModel(width=8, layers=1, capacity=1, vocab_size=12).eval()
        archive = TextArchive(model.encode_source_key, key_length=2,
                              cache_capacity=1, eviction="lru", coarse_tokens=2)
        archive.append(torch.tensor([[1, 2, 3, 4]]))
        archive.append(torch.tensor([[8, 9, 10, 11]]))
        q0, q1 = archive.keys
        for query in (q0, q1, q0):
            observation = archive.observe(query, torch.zeros(1, 1),
                                          model.embedding, model.keep, 1)
            self.assertEqual(observation.external_tokens, 2)
            self.assertLessEqual(len(archive.cache[0]), 1)
        self.assertEqual(archive.evictions, 2)
        self.assertEqual(archive.cache_misses, 3)

    def test_bounded_cache_requires_index_encoder(self):
        model = ObserverLanguageModel(width=8, layers=1, capacity=1, vocab_size=12)
        archive = TextArchive(cache_capacity=1, coarse_tokens=2)
        archive.append(torch.tensor([[1, 2, 3]]))
        with self.assertRaisesRegex(ValueError, "key encoder"):
            archive.observe(torch.randn(1, 8), torch.zeros(1, 1),
                            model.embedding, model.keep, 1)


if __name__ == "__main__":
    unittest.main()
