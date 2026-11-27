import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from ai.consolidation import SynapticConsolidation
from ai.online_facts import FactSession
import test_online_facts


class ConsolidationTests(unittest.TestCase):
    def test_loss_reducing_motion_importance_and_restoring_gradient(self):
        layer = nn.Linear(1, 1, bias=False)
        with torch.no_grad(): layer.weight.zero_()
        protection = SynapticConsolidation(layer, weight=.5, decay=.8, epsilon=.001)
        protection.begin()
        loss = (layer.weight - 1).square().sum()
        gradients = protection.gradients(loss)
        before = protection.before_step()
        with torch.no_grad(): layer.weight.add_(-.1 * gradients['weight'])
        protection.after_step(before, gradients)
        protection.finish()
        importance = protection.importance['weight'].item()
        self.assertAlmostEqual(importance, .4 / (.04 + .001), places=5)
        self.assertEqual(protection.penalty().item(), 0.)
        with torch.no_grad(): layer.weight.add_(.1)
        gradient = torch.autograd.grad(protection.penalty(), layer.weight)[0].item()
        self.assertAlmostEqual(gradient, importance * .1, places=5)
        protection.begin()
        protection.finish()
        self.assertAlmostEqual(protection.importance['weight'].item(), importance * .8, places=5)

    def test_loss_increasing_motion_is_not_protected(self):
        layer = nn.Linear(1, 1, bias=False)
        with torch.no_grad(): layer.weight.zero_()
        protection = SynapticConsolidation(layer, weight=1.)
        protection.begin()
        gradients = protection.gradients((layer.weight - 1).square().sum())
        before = protection.before_step()
        with torch.no_grad(): layer.weight.add_(.1 * gradients['weight'])
        protection.after_step(before, gradients)
        protection.finish()
        self.assertEqual(protection.importance['weight'].sum().item(), 0.)

    def test_session_restores_importance_optimizer_and_exact_next_update(self):
        core = test_online_facts.OnlineFactTests().core()
        before = {k: v.clone() for k, v in core.state_dict().items()}
        session = FactSession(core, rank=4, steps=3, replay_capacity=1,
                              consolidation_weight=.1, consolidation_decay=.9)
        session.observe_feedback('where a?', 'b')
        self.assertEqual(session.consolidation.intervals, 1)
        self.assertGreater(sum(v.sum().item() for v in session.consolidation.importance.values()), 0.)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'session.pt'
            session.save(path, 'core')
            restored = FactSession.load(core, path, 'core')
            for model in (session, restored): model.observe_feedback('where b?', 'c')
            for k, v in session.adapter.state_dict().items():
                torch.testing.assert_close(v, restored.adapter.state_dict()[k], rtol=0, atol=0)
            for k, v in session.consolidation.importance.items():
                torch.testing.assert_close(v, restored.consolidation.importance[k], rtol=0, atol=0)
            self.assertEqual(session.consolidation.intervals, 2)
        for k, v in core.state_dict().items(): torch.testing.assert_close(v, before[k], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in core.parameters()))

    def test_invalid_configuration_and_state_rejected(self):
        layer = nn.Linear(1, 1, bias=False)
        for args in ({'weight':float('nan')}, {'weight':1., 'decay':2.}, {'weight':1., 'epsilon':0.}):
            with self.assertRaises(ValueError): SynapticConsolidation(layer, **args)
        protection = SynapticConsolidation(layer, weight=1.)
        state = protection.state_dict()
        state['importance']['weight'].fill_(-1)
        with self.assertRaises(ValueError): protection.load_state_dict(state)


if __name__ == '__main__': unittest.main()
