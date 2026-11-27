import unittest

import torch
from torch.nn import functional as F

from ai.bandit_query import BanditQuerySession
from ai.bandit_retention import commonsense, refresh
from ai.spatial_language import questions
from ai.spatial_observer import scenes, preview_batch
import test_spatial_facts


class BanditRetentionTests(unittest.TestCase):
    def test_native_choice_scores_use_adapted_recurrence_without_updates(self):
        bridge = test_spatial_facts.SpatialFactTests().bridge()
        session = BanditQuerySession(bridge, rank=4, steps=3, seed=4)
        session.set_query_version(1)
        session.observe_feedback('where a?', 'b')
        rows = [{'ind': 9, 'ctx': 'where a?', 'endings': ['b', 'c'], 'label': 0}]
        before = {k: v.clone() for k, v in session.adapter.state_dict().items()}
        policy = {k: v.clone() for k, v in session.query_adapter.state_dict().items()}
        rng = session.policy_rng.get_state().clone()
        result = commonsense(session, rows)
        prefix = session.tokenizer.encode(rows[0]['ctx']).ids
        for i, ending in enumerate(rows[0]['endings']):
            suffix = session.tokenizer.encode(' ' + ending).ids
            with torch.no_grad():
                tokens = torch.tensor([(prefix + suffix)[:-1]])
                hidden, _ = bridge.core.hidden_advance(tokens, recurrent_adapter=session.adapter)
                logits = bridge.core.head(hidden[:, len(prefix)-1:])
                expected = -float(F.cross_entropy(logits.flatten(0, 1), torch.tensor(suffix), reduction='sum'))
            self.assertEqual(result['records'][0]['scores'][i]['sum'], expected)
            self.assertEqual(result['records'][0]['scores'][i]['token'], expected / len(suffix))
        self.assertTrue(all(torch.equal(v, session.adapter.state_dict()[k]) for k, v in before.items()))
        self.assertTrue(all(torch.equal(v, session.query_adapter.state_dict()[k]) for k, v in policy.items()))
        self.assertTrue(torch.equal(rng, session.policy_rng.get_state()))
        self.assertEqual(session.updates, 3)
        self.assertEqual(session.query_updates, 0)

    def test_reward_refresh_after_content_feedback_leaves_content_frozen(self):
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                bridge = test_spatial_facts.SpatialFactTests().bridge(device)
                session = BanditQuerySession(bridge, rank=4, steps=2, seed=7)
                session.set_query_version(1)
                session.observe_feedback('where a?', 'b')
                before = {k: v.clone() for k, v in session.adapter.state_dict().items()}
                frozen = {k: v.clone() for k, v in bridge.state_dict().items()}
                trajectory = refresh(session, 9100, 2)
                self.assertEqual(len(trajectory), 2)
                self.assertEqual(session.query_updates, 2)
                self.assertEqual(session.bandit_trials, 64)
                self.assertEqual(session.updates, 2)
                self.assertTrue(all(torch.equal(v, session.adapter.state_dict()[k]) for k, v in before.items()))
                self.assertTrue(all(torch.equal(v, bridge.state_dict()[k]) for k, v in frozen.items()))
                self.assertTrue(all(p.grad is None for p in bridge.parameters()))


if __name__ == '__main__':
    unittest.main()
