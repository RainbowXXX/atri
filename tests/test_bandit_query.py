from pathlib import Path
import tempfile
import unittest

import torch

from ai.bandit_query import BanditQuerySession
from ai.query_adaptation import QueryAdaptiveSession
from ai.spatial_observer import scenes, preview_batch, spatial_query, RemappedSpatialPort
from ai.spatial_language import questions
from ai.train_bandit_query import verify
import test_spatial_facts


class BanditQueryTests(unittest.TestCase):
    def test_reward_uses_delivered_evidence_and_cost(self):
        data = scenes(1, 5, 'cpu')
        port = RemappedSpatialPort(data['images'][0], 'test')
        location = int(data['location'][0])
        right_slot = port.region_map.index(location)
        coarse = port.observe(spatial_query(right_slot, port.precision_map.index(0)))
        fine = port.observe(spatial_query(right_slot, port.precision_map.index(1)))
        target = int(data['target'][0])
        self.assertEqual(verify(coarse, target, 0, .15), (1 - .15 * 22 / 112, True, 22))
        self.assertEqual(verify(fine, target, 1, .15), (.85, True, 112))
        self.assertEqual(verify(coarse, target, 1, .15), (-.15 * 22 / 112, False, 22))
        wrong = port.observe(spatial_query((right_slot + 1) % 4, port.precision_map.index(1)))
        self.assertFalse(verify(wrong, target, 0, 0)[1])

    def test_rewards_update_only_query_reject_stale_and_resume_sampling_optimizer(self):
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                bridge = test_spatial_facts.SpatialFactTests().bridge(device)
                session = BanditQuerySession(bridge, rank=4, seed=19, steps=2)
                data = scenes(32, 20, device)
                preview, prompts = preview_batch(data['images']), questions(data)
                with self.assertRaises(ValueError):
                    session.sample_query(preview, prompts)
                session.set_query_version(1)
                frozen = {k: v.clone() for k, v in bridge.state_dict().items()}
                content = {k: v.clone() for k, v in session.adapter.state_dict().items()}
                trial = session.sample_query(preview, prompts)
                before = trial.probabilities[0][:, 0].mean()
                rewards = (trial.slots[:, 0] == 0).float()
                self.assertTrue(rewards.any() and (1 - rewards).any())
                session.observe_rewards(trial, rewards, entropy_weight=0)
                after = session._probabilities(trial.base, 3., .2)[0][:, 0].mean()
                self.assertGreater(float(after.detach()), float(before))
                with self.assertRaises(ValueError):
                    session.observe_rewards(trial, rewards)
                self.assertTrue(all(torch.equal(v, session.adapter.state_dict()[k]) for k, v in content.items()))
                self.assertTrue(all(torch.equal(v, bridge.state_dict()[k]) for k, v in frozen.items()))
                self.assertFalse(session.query_feedback)
                self.assertFalse(session.observed)
                self.assertEqual(session.updates, 0)
                stale = session.sample_query(preview, prompts)
                session.set_query_version(2)
                with self.assertRaises(ValueError):
                    session.observe_rewards(stale, rewards)
                with self.assertRaises(ValueError):
                    session.set_query_version(1)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'bandit.pt'
                    session.save(path, 'core')
                    restored = BanditQuerySession.load(bridge, path, 'core')
                    with self.assertRaises(ValueError):
                        QueryAdaptiveSession.load(bridge, path, 'core')
                    a, b = session.sample_query(preview, prompts), restored.sample_query(preview, prompts)
                    torch.testing.assert_close(a.slots, b.slots, rtol=0, atol=0)
                    torch.testing.assert_close(a.requests(), b.requests(), rtol=0, atol=0)
                    reward = (a.slots[:, 1] == 1).float()
                    session.observe_rewards(a, reward); restored.observe_rewards(b, reward)
                    for k, v in session.query_adapter.state_dict().items():
                        torch.testing.assert_close(v, restored.query_adapter.state_dict()[k], rtol=0, atol=0)
                    self.assertEqual(session.bandit_trials, restored.bandit_trials)


if __name__ == '__main__':
    unittest.main()
