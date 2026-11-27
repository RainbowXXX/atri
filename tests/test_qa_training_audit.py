import copy
import unittest

import torch

from ai.qa_training_audit import matched, recompute_qa_replay


class TrainingAuditTests(unittest.TestCase):
    def test_start_weight_contrast_requires_uniform_control_and_both_qa_gradients(self):
        a = {"config": {"output": "a", "qa_weight": 1, "answer_start_weight": 4, "steps": 2},
             "data_sha256": {}, "step": 2, "qa_rng": (), "rng": (),
             "torch_rng": torch.tensor([1]), "model": {"weight": torch.ones(1)}}
        b = copy.deepcopy(a)
        b['config'].update(output='b', answer_start_weight=1)
        matched(a, b, 'answer_start')
        for key, value in [('qa_weight', 0), ('answer_start_weight', 2)]:
            bad = copy.deepcopy(b)
            bad['config'][key] = value
            with self.assertRaises(ValueError):
                matched(a, bad, 'answer_start')

    def test_replay_sampler_has_independent_reproducible_rng_and_matching_guard(self):
        import random
        from types import SimpleNamespace
        tokenizer = SimpleNamespace(encode=lambda value: SimpleNamespace(ids=list(value)))
        config = {"seed": 42, "steps": 3, "qa_replay_batch_size": 2}
        rows = [{"id": str(i), "answer": "abc"} for i in range(7)]
        coverage, state = recompute_qa_replay(config, rows, tokenizer)
        rng = random.Random(43)
        indices = [rng.randrange(7) for _ in range(6)]
        self.assertEqual(state, rng.getstate())
        self.assertEqual(coverage["unique_examples"], len(set(indices)))
        self.assertEqual(coverage["answer_and_eos_targets"], 30)
        a = {"config": {"output": "a", "qa_weight": 1, "steps": 2, "qa_replay_data": "old"},
             "data_sha256": {}, "step": 2, "qa_rng": (), "rng": (), "qa_replay_rng": state,
             "torch_rng": torch.tensor([1]), "model": {"weight": torch.ones(1)}}
        b = copy.deepcopy(a)
        b["config"].update(output="b", qa_weight=0)
        matched(a, b)
        b["qa_replay_rng"] = ()
        with self.assertRaisesRegex(ValueError, "QA replay RNG"):
            matched(a, b)

    def test_rationale_control_keeps_answer_supervision_and_task_enabled(self):
        a = {"config": {"output": "a", "qa_weight": 1, "rationale_task": True, "rationale_weight": .5, "steps": 2},
             "data_sha256": {"data": "same"}, "step": 2, "qa_rng": (1, 2), "rng": (3, 4),
             "torch_rng": torch.tensor([1]), "model": {"weight": torch.ones(2, 3)}}
        b = copy.deepcopy(a)
        b["config"].update(output="b", rationale_weight=0)
        matched(a, b, "rationale")
        b["config"]["qa_weight"] = 0
        with self.assertRaises(ValueError):
            matched(a, b, "rationale")
        a["config"]["rationale_task"] = b["config"]["rationale_task"] = False
        b["config"]["qa_weight"] = 1
        with self.assertRaisesRegex(ValueError, "auxiliary"):
            matched(a, b, "rationale")

    def test_gradient_control_requires_matching_trajectory_data_and_architecture(self):
        a = {"config": {"output": "a", "qa_weight": 1, "steps": 2}, "data_sha256": {"data": "same"},
             "step": 2, "qa_rng": (1, 2), "rng": (3, 4), "torch_rng": torch.tensor([1]),
             "model": {"weight": torch.ones(2, 3)}}
        b = copy.deepcopy(a)
        b["config"].update(output="b", qa_weight=0)
        matched(a, b)
        for key, value in (("qa_rng", (8, 9)), ("data_sha256", {"data": "changed"}),
                           ("model", {"weight": torch.ones(3, 3)})):
            bad = copy.deepcopy(b)
            bad[key] = value
            with self.assertRaises(ValueError):
                matched(a, bad)
