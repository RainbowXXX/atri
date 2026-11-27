import unittest
from pathlib import Path
import tempfile

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from ai.language import LSTMLanguageModel
from ai.online_facts import FactSession, prediction_anchors


class OnlineFactTests(unittest.TestCase):
    def core(self):
        model = LSTMLanguageModel(8, 1, 11).eval().requires_grad_(False)
        model.text_tokenizer = Tokenizer(models.WordLevel(
            {"[UNK]": 0, "[EOS]": 1, "Question": 2, ":": 3, "Answer": 4,
             "where": 5, "a": 6, "b": 7, "c": 8, "?": 9, "Please": 10}, unk_token="[UNK]"))
        model.text_tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        return model

    def test_session_isolation_and_shared_core_unchanged(self):
        torch.manual_seed(2)
        core = self.core()
        before = {name: value.clone() for name, value in core.state_dict().items()}
        session = FactSession(core, "hidden", rank=4, steps=3, seed=1)
        other = FactSession(core, "hidden", rank=4, steps=3, seed=1)
        expected = other.score("where a?", ["a", "b"])
        report = session.observe_feedback("where a?", "b")
        self.assertLess(report["feedback_loss_after"], report["feedback_loss_before"])
        self.assertEqual(other.score("where a?", ["a", "b"]), expected)
        self.assertNotEqual(session.score("where a?", ["a", "b"]), expected)
        for name, value in core.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertTrue(all(parameter.grad is None for parameter in core.parameters()))

    def test_first_answer_state_precedes_answer_and_future_labels(self):
        core = self.core()
        session = FactSession(core, rank=4, steps=2)
        a, target_a = session.encoded("where a?", "b c")
        b, target_b = session.encoded("where a?", "c b")
        torch.testing.assert_close(a[:, 0], b[:, 0], rtol=0, atol=0)
        self.assertEqual(target_a.tolist(), [[7, 8, 1]])
        self.assertEqual(target_b.tolist(), [[8, 7, 1]])
        self.assertEqual(len(session.observed), 0)

    def test_unobserved_future_cannot_affect_current_update(self):
        core = self.core()
        a, b = (FactSession(core, rank=4, steps=2, seed=9) for _ in range(2))
        a.score("future?", ["a", "b"])
        b.score("other future?", ["c", "b"])
        a.observe_feedback("where a?", "b")
        b.observe_feedback("where a?", "b")
        for name, value in a.adapter.state_dict().items():
            torch.testing.assert_close(value, b.adapter.state_dict()[name], rtol=0, atol=0)

    def test_frozen_control_and_rng_preserved(self):
        core = self.core()
        rng = torch.get_rng_state().clone()
        session = FactSession(core, "frozen", steps=2)
        torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
        scores = session.score("where a?", ["a", "b"])
        session.observe_feedback("where a?", "b")
        self.assertEqual(scores, session.score("where a?", ["a", "b"]))
        self.assertEqual(session.updates, 0)

    def test_replay_is_bounded_and_supersedes_old_feedback(self):
        core = self.core()
        session = FactSession(core, rank=4, steps=2, replay_capacity=2)
        session.observe_feedback("where a?", "b", version=1)
        session.observe_feedback("where b?", "c", version=1)
        session.observe_feedback("where a?", "c", version=2)
        self.assertEqual(session.feedback["where a?"]["target"].tolist(), [[8, 1]])
        with self.assertRaises(ValueError):
            session.observe_feedback("where a?", "b", version=1)
        session.observe_feedback("where c?", "a", version=1)
        self.assertEqual(len(session.feedback), 2)
        self.assertNotIn("where b?", session.feedback)

    def test_generation_and_scoring_do_not_read_feedback_store(self):
        core = self.core()
        session = FactSession(core, rank=4, steps=2, replay_capacity=2)
        session.observe_feedback("where a?", "b")
        expected_scores = session.score("where a?", ["a", "b"])
        expected_generation = session.generate("where a?")
        session.feedback.clear()
        session.observed.clear()
        self.assertEqual(expected_scores, session.score("where a?", ["a", "b"]))
        self.assertEqual(expected_generation, session.generate("where a?"))

    def test_session_checkpoint_restores_optimizer_and_replay(self):
        core = self.core()
        session = FactSession(core, rank=4, steps=2, replay_capacity=2)
        session.observe_feedback("where a?", "b")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.pt"
            session.save(path, "core-hash")
            loaded = FactSession.load(core, path, "core-hash")
            with self.assertRaises(ValueError):
                FactSession.load(core, path, "wrong-hash")
            self.assertEqual(session.score("where a?", ["a", "b"]), loaded.score("where a?", ["a", "b"]))
            session.observe_feedback("where b?", "c")
            loaded.observe_feedback("where b?", "c")
            for name, value in session.adapter.state_dict().items():
                torch.testing.assert_close(value, loaded.adapter.state_dict()[name], rtol=0, atol=0)

    def test_prediction_anchors_are_frozen_and_reduce_output_drift(self):
        torch.manual_seed(7)
        core = self.core()
        anchors = prediction_anchors(core, ["where c?"], max_tokens=4)
        self.assertEqual(len(anchors), 2)
        self.assertTrue(all(not a["hidden"].requires_grad and not a["probabilities"].requires_grad for a in anchors))
        plain = FactSession(core, rank=4, steps=30, lr=.03, seed=1)
        protected = FactSession(core, rank=4, steps=30, lr=.03, seed=1,
                                anchor_weight=10, anchors=anchors, anchor_batch=2)
        plain.observe_feedback("where a?", "b")
        protected.observe_feedback("where a?", "b")
        def drift(session):
            with torch.no_grad():
                return sum(torch.nn.functional.kl_div(session.logits(a["hidden"]).log_softmax(-1),
                           a["probabilities"], reduction="sum").item() for a in anchors)
        self.assertLess(drift(protected), drift(plain))
        self.assertTrue(all(p.grad is None for p in core.parameters()))
        generation = protected.generate("where a?")
        protected.anchors.clear()
        self.assertEqual(protected.generate("where a?"), generation)
        with self.assertRaises(ValueError):
            FactSession(core, anchor_weight=1)

    def test_anchor_checkpoint_restores_trajectory_schedule(self):
        core = self.core()
        anchors = prediction_anchors(core, ["where c?"], max_tokens=3)
        session = FactSession(core, rank=4, steps=3, replay_capacity=2,
                              anchor_weight=1, anchors=anchors, anchor_batch=1)
        session.observe_feedback("where a?", "b")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "anchored.pt"
            session.save(path, "core")
            loaded = FactSession.load(core, path, "core")
            self.assertEqual(loaded.anchor_weight, 1)
            self.assertEqual(loaded.anchor_batch, 1)
            self.assertEqual(len(loaded.anchors), 2)
            session.observe_feedback("where b?", "c")
            loaded.observe_feedback("where b?", "c")
            for name, value in session.adapter.state_dict().items():
                torch.testing.assert_close(value, loaded.adapter.state_dict()[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
