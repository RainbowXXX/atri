from pathlib import Path
import tempfile
import unittest

import torch

from ai.online_facts import FactSession, prediction_anchors
import test_online_facts


class RecurrentFactTests(unittest.TestCase):
    def core(self, device='cpu'):
        return test_online_facts.OnlineFactTests().core().to(device)

    def test_zero_init_identity_and_recurrent_state_changes_after_feedback(self):
        torch.manual_seed(10)
        core = self.core()
        session = FactSession(core, 'recurrent', rank=4, steps=5, seed=3)
        control = FactSession(core, 'hidden', rank=4, steps=5, seed=3)
        self.assertEqual(sum(p.numel() for p in session.adapter.parameters()),
                         sum(p.numel() for p in control.adapter.parameters()))
        tokens = torch.tensor([session.prefix('where a?')])
        with torch.no_grad():
            expected, state = core.hidden_advance(tokens)
            actual, initial = session.hidden_advance(tokens)
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            for a, b in zip(state, initial):
                for x, y in zip(a, b):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
        before = {k: v.clone() for k, v in core.state_dict().items()}
        result = session.observe_feedback('where a?', 'b')
        self.assertLess(result['feedback_loss_after'], result['feedback_loss_before'])
        with torch.no_grad():
            changed, changed_state = session.hidden_advance(tokens)
            base, base_state = session.hidden_advance(tokens, use_adapter=False)
        self.assertFalse(torch.equal(changed, expected))
        self.assertFalse(torch.equal(changed_state[-1][1], state[-1][1]))
        torch.testing.assert_close(base, expected, rtol=0, atol=0)
        for key, value in core.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in core.parameters()))
        self.assertTrue(all(not m.training for m in core.modules()))

    def test_causal_targets_replay_supersession_and_incremental_generation(self):
        core = self.core()
        session = FactSession(core, 'recurrent', rank=4, steps=2, replay_capacity=2)
        a, _ = session.encoded('where a?', 'b c')
        b, _ = session.encoded('where a?', 'c b')
        torch.testing.assert_close(a[:, 0], b[:, 0], rtol=0, atol=0)
        session.observe_feedback('where a?', 'b', 1)
        session.observe_feedback('where b?', 'c', 1)
        session.observe_feedback('where a?', 'c', 2)
        self.assertEqual(session.feedback['where a?']['target'].tolist(), [[8, 1]])
        self.assertIn('inputs', session.feedback['where a?'])
        with self.assertRaises(ValueError):
            session.observe_feedback('where a?', 'b', 1)
        tokens = torch.tensor([[5, 6, 9]])
        with torch.no_grad():
            full, _ = session.hidden_advance(tokens)
            state = None; pieces = []
            for token in tokens.unbind(1):
                hidden, state = session.hidden_advance(token[:, None], state)
                pieces.append(hidden)
        torch.testing.assert_close(full, torch.cat(pieces, 1), atol=1e-6, rtol=1e-5)

    def test_inference_without_feedback_and_save_resume(self):
        core = self.core()
        session = FactSession(core, 'recurrent', rank=4, steps=2, replay_capacity=2)
        session.observe_feedback('where a?', 'b', 1)
        expected = session.generate('where a?')
        expected_scores = session.score('where a?', ['a', 'b'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'session.pt'
            session.save(path, 'core')
            restored = FactSession.load(core, path, 'core')
            self.assertEqual(restored.kind, 'recurrent')
            session.observe_feedback('where b?', 'c', 1)
            restored.observe_feedback('where b?', 'c', 1)
            for key, value in session.adapter.state_dict().items():
                torch.testing.assert_close(value, restored.adapter.state_dict()[key], rtol=0, atol=0)
            restored = FactSession.load(core, path, 'core')
            restored.feedback.clear(); restored.observed.clear()
            self.assertEqual(expected, restored.generate('where a?'))
            self.assertEqual(expected_scores, restored.score('where a?', ['a', 'b']))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_backward_with_eval_core_and_restored_modes(self):
        core = self.core('cuda')
        anchors = prediction_anchors(core, ['where c?'], 3, token_trajectories=True)
        session = FactSession(core, 'recurrent', rank=4, steps=2, replay_capacity=2,
                              anchor_weight=1, anchors=anchors, anchor_batch=1)
        session.observe_feedback('where a?', 'b')
        self.assertTrue(all(not m.training for m in core.modules()))
        self.assertGreater(session.adapter.up.weight.abs().sum(), 0)
        self.assertTrue(all(p.grad is None for p in core.parameters()))

    def test_token_anchors_match_causal_frozen_predictions_and_resume(self):
        torch.manual_seed(11)
        core = self.core()
        anchors = prediction_anchors(core, ['where c?'], 4, token_trajectories=True)
        old = prediction_anchors(core, ['where c?'], 4)
        for value, cached in zip(anchors, old, strict=True):
            self.assertNotIn('hidden', value)
            with torch.no_grad():
                hidden = core.hidden_advance(value['inputs'])[0][:, value['start']:]
                torch.testing.assert_close(core.head(hidden).softmax(-1), value['probabilities'], atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(hidden, cached['hidden'], atol=1e-6, rtol=1e-5)
            self.assertFalse(value['probabilities'].requires_grad)
        with self.assertRaises(ValueError):
            FactSession(core, 'recurrent', rank=4, anchor_weight=1, anchors=old)
        plain = FactSession(core, 'recurrent', rank=4, steps=15, lr=.03, seed=1)
        protected = FactSession(core, 'recurrent', rank=4, steps=15, lr=.03, seed=1,
                                anchor_weight=10, anchors=anchors, anchor_batch=2)
        plain.observe_feedback('where a?', 'b')
        protected.observe_feedback('where a?', 'b')
        with torch.no_grad():
            self.assertLess(sum(protected.anchor_loss(a) for a in anchors),
                            sum(plain.anchor_loss(a) for a in anchors))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'session.pt'
            protected.save(path, 'core')
            restored = FactSession.load(core, path, 'core')
            protected.observe_feedback('where b?', 'c')
            restored.observe_feedback('where b?', 'c')
            for key, value in protected.adapter.state_dict().items():
                torch.testing.assert_close(value, restored.adapter.state_dict()[key], rtol=0, atol=0)
            expected = restored.generate('where a?')
            restored.anchors.clear(); restored.feedback.clear(); restored.observed.clear()
            self.assertEqual(expected, restored.generate('where a?'))
        self.assertTrue(all(p.grad is None for p in core.parameters()))
        self.assertTrue(all(not m.training for m in core.modules()))


if __name__ == '__main__':
    unittest.main()
