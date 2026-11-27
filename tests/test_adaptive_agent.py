import io
import unittest
from unittest.mock import patch

import torch

from ai.adaptive_agent import AdaptiveAgent, EventLog, WorkingMemory, _make_episode, _run_training_episode, run_episode


class AdaptiveAgentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(5)
        self.model = AdaptiveAgent(width=16, capacity=1).eval()
        self.source, _, _ = _make_episode(81)

    def memory(self):
        return WorkingMemory.empty(1, 16, torch.device('cpu'))

    def test_source_owns_payloads_and_rejects_old_versions(self):
        original = self.source.latest(0)
        copy = self.source.events[0]
        copy.payload.zero_()
        torch.testing.assert_close(original.payload, self.source.latest(0).payload)
        with self.assertRaises(ValueError):
            self.source.publish(0, original.payload, original.coarse_payload, 0)

    def test_unselected_payload_cannot_affect_prediction(self):
        with torch.no_grad():
            first, _ = self.model.step(0, 1, self.source, self.memory())
            selected = first.selected_keys.tolist()
            other = EventLog()
            for event in self.source.events:
                value = event.payload if event.key in selected else event.payload.roll(1)
                coarse = event.coarse_payload if event.key in selected else event.coarse_payload.roll(1)
                other.publish(event.key, value, coarse, event.version)
            second, _ = self.model.step(0, 1, other, self.memory())
        torch.testing.assert_close(first.logits, second.logits, rtol=0, atol=0)

    def test_inference_never_calls_future_oracle(self):
        with patch.object(self.model, 'oracle_writer_target', side_effect=AssertionError('future read')):
            run_episode(self.model, 73)

    def test_precision_calls_only_selected_encoder_and_counts_reads(self):
        encoder = self.model.modality_encoders['vector']
        for bias, method, forbidden in ((-100., 'encode_coarse', 'encode_fine'), (100., 'encode_fine', 'encode_coarse')):
            with torch.no_grad():
                self.model.detail_policy.weight.zero_()
                self.model.detail_policy.bias.fill_(bias)
                with patch.object(encoder, forbidden, side_effect=AssertionError('unrequested detail')), patch.object(encoder, method, wraps=getattr(encoder, method)) as calls:
                    result, _ = self.model.step(0, 1, self.source, self.memory())
                    self.assertEqual(calls.call_count, result.external_reads)
                    self.assertEqual(calls.call_count, 1)

    def test_query_vector_changes_precision_request(self):
        with torch.no_grad():
            self.model.query[0].weight.zero_()
            self.model.query[0].bias.zero_()
            self.model.query[0].weight[:, 16:32].copy_(torch.eye(16))
            self.model.query[2].weight.copy_(torch.eye(16))
            self.model.query[2].bias.zero_()
            self.model.mode_embedding.weight[0].zero_()
            self.model.mode_embedding.weight[1].zero_()
            self.model.mode_embedding.weight[1, 0] = 2
            self.model.detail_policy.weight.zero_()
            self.model.detail_policy.weight[0, 0] = 10
            self.model.detail_policy.bias.fill_(-1)
            previous = torch.zeros(1, 16)
            _, coarse_precision, coarse_gate, *_ = self.model._query_and_select(2, 0, previous, self.source)
            _, fine_precision, fine_gate, *_ = self.model._query_and_select(2, 1, previous, self.source)
        self.assertNotEqual(coarse_gate.item(), fine_gate.item())
        self.assertLess(coarse_precision.item(), .5)
        self.assertGreater(fine_precision.item(), .5)

    def test_cache_reuses_encoding_and_version_invalidates(self):
        with torch.no_grad():
            self.model.detail_policy.weight.zero_()
            self.model.detail_policy.bias.fill_(100.)
            # Force a stable query selecting key 0.
            self.model.query[-1].weight.zero_()
            self.model.query[-1].bias.copy_(self.model.key_embedding.weight[0])
            memory = self.memory()
            first, _ = self.model.step(0, 1, self.source, memory)
            second, _ = self.model.step(0, 1, self.source, memory, step=1)
            self.assertEqual(first.external_reads, 1)
            self.assertTrue(second.cache_hit)
            self.assertEqual(second.external_reads, 0)
            old = self.source.latest(0)
            self.source.publish(0, old.payload.roll(1), old.coarse_payload.roll(1), 1)
            third, _ = self.model.step(0, 1, self.source, memory, step=2)
            self.assertEqual(third.stale_invalidations, 1)
            self.assertEqual(third.external_reads, 1)
            self.assertEqual(memory.versions.item(), 1)

    def test_training_reaches_query_detail_writer_and_reasoner(self):
        self.model.train()
        loss = _run_training_episode(self.model, 100)
        loss.backward()
        for module in (self.model.query, self.model.detail_policy, self.model.writer, self.model.reasoner):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None), 0)

    def test_checkpoint_reload_preserves_online_and_eviction_trajectories(self):
        buffer = io.BytesIO()
        torch.save(self.model.state_dict(), buffer)
        buffer.seek(0)
        restored = AdaptiveAgent(width=16, capacity=1).eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        for eviction in ('learned', 'lru', 'fifo', 'no_cache'):
            for online in (False, True):
                expected = run_episode(self.model, 117, eviction=eviction, online=online)
                actual = run_episode(restored, 117, eviction=eviction, online=online)
                self.assertEqual(expected, actual)

    def test_evicted_evidence_can_be_read_again_without_growing_cache(self):
        with torch.no_grad():
            self.model.detail_policy.weight.zero_()
            self.model.detail_policy.bias.fill_(100.)
            self.model.query[-1].weight.zero_()
            memory = self.memory()
            for step, key in enumerate((0, 1, 0)):
                self.model.query[-1].bias.copy_(self.model.key_embedding.weight[key])
                result, _ = self.model.step(key, 1, self.source, memory,
                                            step=step, eviction='lru')
                self.assertEqual(result.selected_keys.tolist(), [key])
                self.assertEqual(result.external_reads, 1)
                self.assertFalse(result.cache_hit)
                self.assertEqual(memory.keys.tolist(), [key])
                self.assertEqual(memory.representation.shape, (1, 16))
            self.assertEqual(len(self.source.events), 8)

    def test_online_updates_affect_later_predictions_only_and_preserve_core(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        frozen = run_episode(self.model, 117, remapping=[1,0,3,2,5,4,7,6])
        online = run_episode(self.model, 117, online=True, remapping=[1,0,3,2,5,4,7,6])
        self.assertEqual(frozen['records'][0]['prediction'], online['records'][0]['prediction'])
        self.assertNotEqual([r['prediction'] for r in frozen['records']], [r['prediction'] for r in online['records']])
        self.assertEqual(online, run_episode(self.model, 117, online=True, remapping=[1,0,3,2,5,4,7,6]))
        for k, v in self.model.state_dict().items():
            torch.testing.assert_close(before[k], v, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
