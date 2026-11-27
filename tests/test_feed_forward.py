import argparse
import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from ai.generate import load_core
from ai.feed_forward_audit import matched
from ai.language import LSTMLanguageModel
from ai.subword import train


class FeedForwardTests(unittest.TestCase):
    def test_matched_audit_rejects_data_or_sampling_changes(self):
        candidate = {"config": {"steps": 8000, "output": "a", "ffn_width": 1536},
                     "ffn_width": 1536, "data_sha256": {"train.pt": "same"},
                     "document_counts": {"primary_targets": 10}, "rng": (1, 2)}
        control = copy.deepcopy(candidate)
        control.update(ffn_width=0)
        control["config"].update(output="b", ffn_width=None)
        self.assertEqual(matched(candidate, control), {"primary_targets": 10})
        changed = copy.deepcopy(control)
        changed["document_counts"]["primary_targets"] += 1
        with self.assertRaisesRegex(ValueError, "trajectory"):
            matched(candidate, changed)
        changed = copy.deepcopy(control)
        changed["data_sha256"]["train.pt"] = "changed"
        with self.assertRaisesRegex(ValueError, "configuration/data"):
            matched(candidate, changed)

    def test_migration_preserves_logits_and_recurrent_state(self):
        torch.manual_seed(42)
        original = LSTMLanguageModel(8, 2, 20, 4, 2).eval()
        expanded = LSTMLanguageModel(8, 2, 20, 4, 2, 16).eval()
        missing = expanded.load_state_dict(original.state_dict(), strict=False)
        self.assertTrue(all(k.startswith("feed_forward.") for k in missing.missing_keys))
        self.assertFalse(missing.unexpected_keys)
        x = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.no_grad():
            a, sa = original.advance(x)
            b, sb = expanded.advance(x)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        for old, new in zip(sa, sb, strict=True):
            for p, q in zip(old, new, strict=True):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
        torch.testing.assert_close(sa.attention_cache, sb.attention_cache, rtol=0, atol=0)

    def test_trained_branch_is_causal_incremental_and_receives_gradients(self):
        model = LSTMLanguageModel(8, 2, 20, 3, 2, 16).eval()
        with torch.no_grad():
            for branch in model.feed_forward:
                branch.output.weight.normal_(std=.1)
        x = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with torch.no_grad():
            full = model(x)
            a, state = model.advance(x[:, :2])
            b, state = model.advance(x[:, 2:5], state)
            c, state = model.advance(x[:, 5:], state)
            torch.testing.assert_close(full, torch.cat((a, b, c), 1))
            other = model(torch.tensor([[1, 2, 9, 9, 9, 9]]))
            torch.testing.assert_close(full[:, :2], other[:, :2])
            self.assertEqual(state.attention_cache.size(1), 2)
        model(x).square().mean().backward()
        for branch in model.feed_forward:
            self.assertGreater(branch.input.weight.grad.abs().sum().item(), 0)
            self.assertGreater(branch.output.weight.grad.abs().sum().item(), 0)

    def test_migration_checkpoint_resume_and_resize_rejection(self):
        from tokenizers import Tokenizer, models
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "cache"
            cache.mkdir()
            tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(20)}, unk_token="0"))
            (cache / "tokenizer.json").write_text(tokenizer.to_str())
            (cache / "metadata.json").write_text(json.dumps({"vocab_size": 20, "eos": 0}))
            torch.save([torch.tensor([1, 2, 3, 4, 5, 0] * 2)], cache / "train.pt")
            torch.save([torch.tensor([6, 7, 8, 9, 10, 0] * 2)], cache / "validation.pt")
            def args(name, steps, ffn=None, init=None, resume=None):
                return argparse.Namespace(data=cache, output=root / name, steps=steps,
                    device="cpu", seed=42, width=8, layers=1, lr=.001, batch_size=2,
                    seq_length=4, eval_batches=1, online_episodes=1, log_every=1,
                    save_every=1, sample_mode="documents", ffn_width=ffn, init=init, resume=resume)
            with contextlib.redirect_stdout(io.StringIO()):
                train(args("base", 1))
                base = root / "base/checkpoint.pt"
                train(args("full", 4, 16, base))
                train(args("part", 2, 16, base))
                train(args("resumed", 4, 16, base, root / "part/latest.pt"))
            full = torch.load(root / "full/checkpoint.pt", weights_only=True)
            resumed = torch.load(root / "resumed/checkpoint.pt", weights_only=True)
            for key, value in full["model"].items():
                torch.testing.assert_close(value, resumed["model"][key], rtol=0, atol=0)
            self.assertEqual(full["document_counts"], resumed["document_counts"])
            loaded = load_core(root / "full/checkpoint.pt", torch.device("cpu"))
            self.assertEqual(loaded.ffn_width, 16)
            with self.assertRaisesRegex(ValueError, "architecture differs"):
                train(args("bad-resume", 4, 0, base, root / "part/latest.pt"))
            with self.assertRaisesRegex(ValueError, "Cannot resize"):
                train(args("bad-resize", 1, 8, root / "full/checkpoint.pt"))
            with contextlib.redirect_stdout(io.StringIO()):
                train(args("inherit", 1, None, root / "full/checkpoint.pt"))
            self.assertEqual(load_core(root / "inherit/checkpoint.pt", torch.device("cpu")).ffn_width, 16)


if __name__ == "__main__":
    unittest.main()
