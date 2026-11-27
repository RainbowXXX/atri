import tempfile
from pathlib import Path
import unittest

import torch
from torch import nn

from ai.online_facts import FactSession
from ai.scoped_facts import ScopedSession
import test_online_facts


class FixedQuery(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("values", torch.zeros(11, 2))
        self.values[6] = torch.tensor([1., 0.])
        self.values[7] = torch.tensor([0., 1.])
        self.values[8] = torch.tensor([-1., 0.])

    def query(self, tokens):
        return self.values[tokens[1]]


class ScopedFactTests(unittest.TestCase):
    def session(self, capacity=2):
        core = test_online_facts.OnlineFactTests().core()
        return ScopedSession(FactSession(core, rank=4, steps=3, replay_capacity=capacity),
                             FixedQuery(), .8, capacity=capacity)

    def test_unrelated_question_bypasses_adapter_exactly(self):
        scoped = self.session()
        before = scoped.session.score("where b?", ["a", "b"], use_adapter=False)
        generated = scoped.session.generate("where b?", use_adapter=False)
        self.assertFalse(scoped.decision("where a?")["use_adapter"])
        scoped.observe_feedback("where a?", "b")
        self.assertTrue(scoped.decision("where a?")["use_adapter"])
        self.assertFalse(scoped.decision("where b?")["use_adapter"])
        self.assertEqual(scoped.score("where b?", ["a", "b"]), before)
        self.assertEqual(scoped.generate("where b?"), generated)
        self.assertEqual(scoped.score("where a?", ["a", "b"]), scoped.session.score("where a?", ["a", "b"]))

    def test_gate_store_has_no_answers_and_rejects_stale_feedback(self):
        scoped = self.session()
        scoped.observe_feedback("where a?", "b", 1)
        expected = scoped.generate("where a?")
        self.assertTrue(all(torch.is_tensor(v) for v in scoped.keys.values()))
        old = scoped.keys["where a?"].clone()
        with self.assertRaises(ValueError): scoped.observe_feedback("where a?", "c", 1)
        torch.testing.assert_close(scoped.keys["where a?"], old)
        scoped.session.feedback.clear(); scoped.session.observed.clear()
        self.assertEqual(scoped.generate("where a?"), expected)

    def test_scope_eviction_has_bounded_keys(self):
        scoped = self.session()
        for q, a in (("where a?", "b"), ("where b?", "c"), ("where c?", "a")):
            scoped.observe_feedback(q, a)
        self.assertEqual(len(scoped.keys), 2)
        self.assertNotIn("where a?", scoped.keys)
        self.assertFalse(scoped.decision("where a?")["use_adapter"])

    def test_saved_scope_and_parameters_restore_together(self):
        scoped = self.session()
        scoped.observe_feedback("where a?", "b")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "scoped.pt"
            scoped.save(path, "core", "query")
            loaded = ScopedSession.load(scoped.session.core, scoped.query, path, "core", "query")
            self.assertEqual(scoped.decision("where a?"), loaded.decision("where a?"))
            self.assertEqual(scoped.generate("where a?"), loaded.generate("where a?"))
            with self.assertRaises(ValueError):
                ScopedSession.load(scoped.session.core, scoped.query, path, "core", "wrong-query")
            scoped.observe_feedback("where b?", "c")
            loaded.observe_feedback("where b?", "c")
            for n, v in scoped.session.adapter.state_dict().items():
                torch.testing.assert_close(v, loaded.session.adapter.state_dict()[n], rtol=0, atol=0)


if __name__ == "__main__": unittest.main()
