from pathlib import Path
import tempfile
import unittest

import torch

from ai.spatial_facts import SpatialFactSession
from ai.spatial_language import SpatialLanguageBridge, questions
from ai.spatial_observer import SpatialImagePort, scenes
from ai.language import LSTMLanguageModel
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders


class SpatialFactTests(unittest.TestCase):
    def bridge(self, device='cpu'):
        tokenizer = Tokenizer(models.BPE(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.train_from_iterator(['Question: where a?\nAnswer: b c'], trainers.BpeTrainer(
            vocab_size=258, special_tokens=['[UNK]', '[EOS]'], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        core = LSTMLanguageModel(16, 2, tokenizer.get_vocab_size(), attention_window=8).to(device)
        core.text_tokenizer = tokenizer
        return SpatialLanguageBridge(core).to(device).eval().requires_grad_(False)

    def test_shared_zero_adapter_and_read_only_inference(self):
        bridge = self.bridge()
        session = SpatialFactSession(bridge, rank=4, steps=2)
        data = scenes(1, 6, 'cpu')
        port = SpatialImagePort(data['images'][0], 'board')
        prompt = questions(data)[0]
        before = {k: v.clone() for k, v in session.adapter.state_dict().items()}
        prediction = session.observe(port, prompt, max_tokens=3)
        with torch.no_grad():
            query, state = bridge.query(prediction.preview[None], [prompt])
            torch.testing.assert_close(query[0], prediction.packet.query, rtol=0, atol=0)
            answer, tokens = bridge.answer(prediction.packet.values[None], prediction.packet.fine, state, max_tokens=3)
        self.assertEqual(prediction.answer, answer)
        self.assertEqual(prediction.tokens, tuple(tokens))
        self.assertEqual(prediction.returned_scalars, 16 + prediction.packet.returned_scalars)
        self.assertEqual(session.updates, 0)
        self.assertFalse(session.observed)
        self.assertTrue(all(torch.equal(v, session.adapter.state_dict()[k]) for k, v in before.items()))
        self.assertEqual(len(port.read_log), 2)

    def test_packet_gradients_and_text_update_use_same_adapter_with_frozen_bridge(self):
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                bridge = self.bridge(device)
                session = SpatialFactSession(bridge, rank=4, steps=5, lr=.02, replay_capacity=2)
                frozen = {k: v.clone() for k, v in bridge.state_dict().items()}
                data = scenes(1, 7, device)
                prediction = session.observe(SpatialImagePort(data['images'][0], 'board'), questions(data)[0], 3)
                result = session.observe_packet_feedback(prediction, 'b')
                self.assertLess(result['feedback_loss_after'], result['feedback_loss_before'])
                self.assertGreater(float(session.adapter.up.weight.detach().abs().sum()), 0)
                entry = next(iter(session.feedback.values()))
                self.assertNotIn('images', entry)
                self.assertNotIn('hidden', entry)
                self.assertNotIn('state', entry)
                original = entry['values'].clone()
                prediction.packet.values.zero_(); prediction.preview.zero_()
                torch.testing.assert_close(entry['values'], original, rtol=0, atol=0)
                packet_loss = float(session.example_loss(entry).detach())
                adapter_before = {k: v.clone() for k, v in session.adapter.state_dict().items()}
                session.observe_feedback('where a?', 'c', 1)
                self.assertTrue(any(not torch.equal(v, session.adapter.state_dict()[k]) for k, v in adapter_before.items()))
                self.assertNotEqual(packet_loss, float(session.example_loss(entry).detach()))
                self.assertTrue(all(torch.equal(v, bridge.state_dict()[k]) for k, v in frozen.items()))
                self.assertTrue(all(p.grad is None for p in bridge.parameters()))
                self.assertTrue(all(not layer.training for layer in bridge.core.recurrent))

    def test_source_versions_invalidate_replay_and_reject_stale_after_eviction(self):
        session = SpatialFactSession(self.bridge(), rank=4, steps=1, replay_capacity=1)
        data = scenes(1, 12, 'cpu')
        prompt = questions(data)[0]
        p1 = session.observe(SpatialImagePort(data['images'][0], 'board', 1), prompt, 2)
        session.observe_packet_feedback(p1, 'b')
        with self.assertRaises(ValueError):
            session.observe_packet_feedback(p1, 'b')
        p2 = session.observe(SpatialImagePort(data['images'][0], 'board', 2), prompt, 2)
        self.assertFalse(session.feedback)
        session.observe_packet_feedback(p2, 'c')
        session.observe_feedback('where a?', 'b')
        self.assertEqual(list(session.feedback), ['where a?'])
        with self.assertRaises(ValueError):
            session.observe_packet_feedback(p1, 'b')
        with self.assertRaises(ValueError):
            session.observe(SpatialImagePort(data['images'][0], 'board', 1), prompt, 2)
        self.assertEqual(session.source_versions['board'], 2)

    def test_mixed_save_resume_and_provenance_checks(self):
        bridge = self.bridge()
        session = SpatialFactSession(bridge, rank=4, steps=2, replay_capacity=3, query_weight=1.)
        data = scenes(1, 16, 'cpu')
        prompt = questions(data)[0]
        session.observe_packet_feedback(session.observe(SpatialImagePort(data['images'][0], 'board'), prompt, 2), 'b')
        session.observe_feedback('where a?', 'c', 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'mixed.pt'
            session.save(path, 'core')
            restored = SpatialFactSession.load(bridge, path, 'core')
            self.assertEqual(restored.query_weight, 1.)
            self.assertEqual(session.source_versions, restored.source_versions)
            self.assertEqual(session.generate('where a?', max_tokens=3), restored.generate('where a?', max_tokens=3))
            a = session.observe(SpatialImagePort(data['images'][0], 'board'), prompt, 3)
            b = restored.observe(SpatialImagePort(data['images'][0], 'board'), prompt, 3)
            self.assertEqual((a.answer, a.tokens), (b.answer, b.tokens))
            torch.testing.assert_close(a.packet.query, b.packet.query, rtol=0, atol=0)
            session.observe_feedback('where b?', 'b', 1)
            restored.observe_feedback('where b?', 'b', 1)
            for k, v in session.adapter.state_dict().items():
                torch.testing.assert_close(v, restored.adapter.state_dict()[k], rtol=0, atol=0)
            with self.assertRaises(ValueError):
                SpatialFactSession.load(bridge, path, 'other-core')
            with torch.no_grad():
                next(bridge.query_head.parameters()).add_(.1)
            with self.assertRaises(ValueError):
                SpatialFactSession.load(bridge, path, 'core')

    def test_protected_control_keeps_queries_but_adapts_packet_states_and_resumes(self):
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                bridge = self.bridge(device)
                session = SpatialFactSession(bridge, rank=4, steps=5, lr=.02, replay_capacity=3,
                                             adapt_query=False)
                data = scenes(1, 15, device)
                prompt = questions(data)[0]
                prediction = session.observe(SpatialImagePort(data['images'][0], 'board'), prompt, 3)
                query, state = session.control(prediction.preview[None], [prompt])
                result = session.observe_packet_feedback(prediction, 'b')
                self.assertLess(result['feedback_loss_after'], result['feedback_loss_before'])
                session.observe_feedback('where a?', 'c', 1)
                other, control_state = session.control(prediction.preview[None], [prompt])
                torch.testing.assert_close(query, other, rtol=0, atol=0)
                for a, b in zip(state, control_state):
                    for x, y in zip(a, b):
                        torch.testing.assert_close(x, y, rtol=0, atol=0)
                torch.testing.assert_close(state.attention_cache, control_state.attention_cache, rtol=0, atol=0)
                values = prediction.packet.values[None]
                with torch.no_grad():
                    base = bridge.read(values, prediction.packet.fine, control_state)
                    adapted = bridge.read(values, prediction.packet.fine, control_state, session.adapter)
                    self.assertFalse(torch.equal(base[-1][0], adapted[-1][0]))
                    self.assertFalse(torch.equal(base[-1][1], adapted[-1][1]))
                self.assertTrue(all(p.grad is None for p in bridge.parameters()))
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'protected.pt'
                    session.save(path, 'core')
                    restored = SpatialFactSession.load(bridge, path, 'core')
                    self.assertFalse(restored.adapt_query)
                    session.observe_feedback('where b?', 'b', 1)
                    restored.observe_feedback('where b?', 'b', 1)
                    for k, v in session.adapter.state_dict().items():
                        torch.testing.assert_close(v, restored.adapter.state_dict()[k], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
