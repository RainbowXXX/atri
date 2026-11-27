import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from ai.observation_gate import GatedQA, load_cache, metrics, threshold
from ai.train_semantics import digest


class FixedGate(nn.Module):
    def forward(self, query):
        return torch.ones(query.shape[0])


class GateTests(unittest.TestCase):
    def test_modified_cache_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = directory / "validation.pt"
            torch.save({"query": torch.zeros(1, 4)}, path)
            metadata = {"splits": {"validation": {"sha256": digest(path)}}}
            (directory / "metadata.json").write_text(json.dumps(metadata))
            load_cache(directory, "validation")
            torch.save({"query": torch.ones(1, 4)}, path)
            with self.assertRaisesRegex(ValueError, "cache changed"):
                load_cache(directory, "validation")

    def test_skip_does_not_read_source(self):
        tokenizer = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=[1, 2]))
        pipeline = SimpleNamespace(tokenizer=tokenizer, limits={"max_question": 96},
                                   query=SimpleNamespace(query=lambda tokens: torch.zeros(4)))
        pipeline.answer = lambda *a, **kw: self.fail("Skipped gate read evidence")
        core = SimpleNamespace(text_tokenizer=tokenizer)
        with patch("ai.observation_gate.prompt_tokens", return_value=[1]), \
             patch("ai.observation_gate.generate_answer", return_value=("closed", None)):
            result = GatedQA(core, pipeline, FixedGate(), 1.).answer("question")
        self.assertFalse(result["observe"])
        self.assertEqual(result["tokens"], 0)
        self.assertEqual(result["answer"], "closed")

    def test_observe_calls_pipeline_once(self):
        calls = []
        def read(question, fine):
            calls.append((question, fine))
            return {"answer": "evidence", "tokens": 12}
        pipeline = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda text: SimpleNamespace(ids=[1])),
            limits={"max_question": 96}, query=SimpleNamespace(query=lambda tokens: torch.zeros(4)),
            answer=read)
        result = GatedQA(None, pipeline, FixedGate(), .5).answer("q")
        self.assertEqual(calls, [("q", True)])
        self.assertTrue(result["observe"])

    def test_threshold_groups_ties_and_prefers_skip(self):
        rows = [{"answer": "yes", "closed": "yes",
                 "observed": {"answer": "yes", "tokens": 256}}] * 2
        selected, utility = threshold([.3, .3], rows, .1)
        self.assertEqual(selected, .3)
        self.assertEqual(utility, 1.)
        self.assertEqual(metrics(rows, [False, False], .1)["source_reads"], 0)

    def test_cost_and_answer_tradeoff(self):
        rows = [{"answer": "yes", "closed": "no",
                 "observed": {"answer": "yes", "tokens": 128}},
                {"answer": "yes", "closed": "yes",
                 "observed": {"answer": "no", "tokens": 256}}]
        selected, utility = threshold([1., -1.], rows, .1)
        self.assertEqual(selected, -1.)
        report = metrics(rows, [True, False], .1)
        self.assertEqual(report["exact_match"], 1.)
        self.assertEqual(report["evidence_tokens"], 128)
        self.assertAlmostEqual(utility, .975)


if __name__ == "__main__":
    unittest.main()
