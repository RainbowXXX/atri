import argparse
import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from ai.fineweb import WindowSampler, batch, train


class ResumeTests(unittest.TestCase):
    def test_sampler_preserves_original_sampling(self):
        docs = [torch.arange(20), torch.arange(40)]
        sampler = WindowSampler(docs, 8, 42)
        rng = random.Random(42)
        for _ in range(3):
            a = sampler.sample(2, torch.device("cpu"))
            b = batch(docs, 2, 8, rng, torch.device("cpu"))
            torch.testing.assert_close(a[0], b[0])
            torch.testing.assert_close(a[1], b[1])

    def test_resumed_training_matches_continuous_training_and_rejects_changed_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            (data / "train.jsonl").write_text(json.dumps({"text": "training text " * 10}) + "\n")
            (data / "validation.jsonl").write_text(json.dumps({"text": "validation text " * 10}) + "\n")

            def args(output, steps, resume=None):
                return argparse.Namespace(data=data, output=root / output, steps=steps, resume=resume,
                                          max_data_bytes=10000, device="cpu", seed=42, width=8, layers=1,
                                          lr=0.001, batch_size=2, seq_length=8, eval_batches=1,
                                          log_every=1, save_every=1)

            with contextlib.redirect_stdout(io.StringIO()):
                train(args("full", 4))
                train(args("part", 2))
                train(args("resumed", 4, root / "part/latest.pt"))
            full = torch.load(root / "full/checkpoint.pt", weights_only=True)
            resumed = torch.load(root / "resumed/checkpoint.pt", weights_only=True)
            self.assertEqual(resumed["step"], 4)
            self.assertEqual(resumed["rng"], full["rng"])
            for key, value in full["model"].items():
                torch.testing.assert_close(value, resumed["model"][key], rtol=0, atol=0)
            for key, state in full["optimizer"]["state"].items():
                for name, value in state.items():
                    torch.testing.assert_close(value, resumed["optimizer"]["state"][key][name], rtol=0, atol=0)
            (data / "train.jsonl").write_text(json.dumps({"text": "changed training " * 10}) + "\n")
            with self.assertRaisesRegex(ValueError, "matching data hashes"):
                train(args("bad", 4, root / "part/latest.pt"))


if __name__ == "__main__":
    unittest.main()
