import unittest
from unittest.mock import patch

import torch

from ai.forgetting import EvictionPolicy, KeyValueSource, WorkingSet, oracle_victim, rollout, workload


class ForgettingTests(unittest.TestCase):
    def test_bypass_does_not_evict_resident_and_eviction_allows_reread(self):
        cache = WorkingSet(1, 1, 4, "cpu")
        source = KeyValueSource(torch.tensor([[93, 17, 52, 8]]))
        for key, victim in ((0, 0), (1, 1), (2, 0), (0, 0)):
            requested = torch.tensor([key])
            hit, _, _, _, _ = cache.access(requested)
            self.assertFalse(hit.item())
            value = source.read(torch.tensor([0]), requested)
            cache.commit(requested, hit, torch.tensor([victim]), value)
            self.assertEqual(cache.slots.item(), 0 if key in (0, 1) else 2)
            self.assertEqual(cache.values.item(), 93 if key in (0, 1) else 52)
        self.assertEqual(source.values.tolist(), [[93, 17, 52, 8]])

    def test_future_changes_cannot_affect_prefix_controls(self):
        model = EvictionPolicy(keys=4, width=8).eval()
        a, _ = model.encode(torch.tensor([[0, 1, 2, 3]]))
        b, _ = model.encode(torch.tensor([[0, 1, 3, 0]]))
        torch.testing.assert_close(a[:, :2], b[:, :2])
        first, state = model.encode(torch.tensor([[0, 1]]))
        rest, _ = model.encode(torch.tensor([[2, 3]]), state)
        torch.testing.assert_close(torch.cat((first, rest), 1), a)

    def test_learned_inference_never_uses_future_oracle(self):
        model = EvictionPolicy(keys=4, width=8)
        with patch("ai.forgetting.oracle_victim", side_effect=AssertionError("Future accessed")):
            with torch.no_grad():
                _, report = rollout(model, torch.tensor([[0, 1, 2, 0, 3, 0]]), 1)
        self.assertEqual(report["requests"], 6)
        self.assertEqual(report["rereads_after_eviction"], report["source_recovery_successes"])

    def test_supervision_reaches_recurrent_controller(self):
        torch.manual_seed(3)
        model = EvictionPolicy(keys=4, width=8)
        loss, _ = rollout(model, workload(4, 24, 4, 42), 1, supervise=True)
        loss.backward()
        self.assertGreater(model.recurrent.weight_ih_l0.grad.abs().sum().item(), 0)
        self.assertGreater(model.victim[0].weight.grad.abs().sum().item(), 0)

    def test_oracle_evicts_farthest_next_use(self):
        victim = oracle_victim(torch.tensor([[0, 1, 2]]), torch.tensor([[1, 0, 3, 2]]))
        self.assertEqual(victim.item(), 2)


if __name__ == "__main__":
    unittest.main()
