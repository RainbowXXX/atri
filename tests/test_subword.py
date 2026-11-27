import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch

from ai.generate import load_core, generate
from ai.subword import prepare, train, evaluate_online, scheduled_lr


class SubwordTests(unittest.TestCase):
    def test_fixed_horizon_schedule(self):
        self.assertEqual(scheduled_lr(1, 0.01), 0.01)
        self.assertEqual(scheduled_lr(1, 0.01, 10, 2, 0.1), 0.005)
        self.assertEqual(scheduled_lr(2, 0.01, 10, 2, 0.1), 0.01)
        self.assertAlmostEqual(scheduled_lr(6, 0.01, 10, 2, 0.1), 0.0055)
        self.assertAlmostEqual(scheduled_lr(10, 0.01, 10, 2, 0.1), 0.001)
        for values in [(11,10,2,.1),(1,10,10,.1),(1,10,0,-.1),(1,10,0,float('nan'))]:
            step,horizon,warmup,minimum=values
            with self.assertRaises(ValueError):
                scheduled_lr(step,.01,horizon,warmup,minimum)

    def test_train_only_tokenizer_and_resume(self):
        try:
            from tokenizers import Tokenizer
        except ImportError:
            self.skipTest("Optional tokenizers dependency is not installed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            (raw / "train.jsonl").write_text(json.dumps({"text": "alpha beta gamma. " * 60}) + "\n")
            (raw / "validation.jsonl").write_text(json.dumps({"text": "ONLYVALIDATION 中文 " * 60}) + "\n")
            prep = argparse.Namespace(data=raw, output=root / "cache", vocab_size=300, max_input_bytes=10000)
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(prep)
            tokenizer = Tokenizer.from_file(str(prep.output / "tokenizer.json"))
            self.assertEqual(tokenizer.decode(tokenizer.encode("中文🙂 unseen text").ids), "中文🙂 unseen text")
            self.assertFalse(any("ONLYVALIDATION" in item for item in tokenizer.get_vocab()))

            def args(name, steps, resume=None):
                return argparse.Namespace(data=prep.output, output=root / name, steps=steps, resume=resume,
                                          device="cpu", seed=42, width=8, layers=1, lr=0.001,
                                          batch_size=2, seq_length=8, eval_batches=1, online_episodes=1,
                                          log_every=1, save_every=1)

            with contextlib.redirect_stdout(io.StringIO()):
                train(args("full", 4))
                train(args("part", 2))
                train(args("resumed", 4, root / "part/latest.pt"))
            full = torch.load(root / "full/checkpoint.pt", weights_only=True)
            resumed = torch.load(root / "resumed/checkpoint.pt", weights_only=True)
            self.assertEqual(full["tokenizer_json"], resumed["tokenizer_json"])
            self.assertEqual(full["vocab_size"], tokenizer.get_vocab_size())
            for key, value in full["model"].items():
                torch.testing.assert_close(value, resumed["model"][key], rtol=0, atol=0)
            model = load_core(root / "full/checkpoint.pt", torch.device("cpu"))
            self.assertIsInstance(generate(model, "alpha", 3, torch.device("cpu")), str)
            # Other trainers name provenance hashes differently. Validate
            # the actual tokenizer, and still reject a genuinely different one.
            portable = dict(full)
            portable["data_sha256"] = {}
            torch.save(portable, root / "portable.pt")
            online = argparse.Namespace(checkpoint=root / "portable.pt", data=prep.output,
                                        output=root / "online.json", device="cpu", seed=42,
                                        seq_length=8, online_episodes=1)
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate_online(online)
            self.assertTrue(json.loads(online.output.read_text())["online"]["shared_weights_unchanged"])
            portable["tokenizer_json"] = "{}"
            torch.save(portable, root / "portable.pt")
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                evaluate_online(online)

            frozen = argparse.Namespace(data=raw, output=root / "frozen", vocab_size=999,
                                        max_input_bytes=10000, tokenizer=prep.output / "tokenizer.json")
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(frozen)
            self.assertEqual((frozen.output / "tokenizer.json").read_bytes(),
                             (prep.output / "tokenizer.json").read_bytes())
            self.assertEqual(json.loads((frozen.output / "metadata.json").read_text())["tokenizer_fit_split"],
                             "reused_frozen")

            def initialized(name, steps, resume=None):
                result = args(name, steps, resume)
                result.data = frozen.output
                result.init = root / "full/checkpoint.pt"
                return result

            with contextlib.redirect_stdout(io.StringIO()):
                train(initialized("continued-full", 4))
                train(initialized("continued-part", 2))
                train(initialized("continued-resume", 4, root / "continued-part/latest.pt"))
            continued = torch.load(root / "continued-full/checkpoint.pt", weights_only=True)
            resumed = torch.load(root / "continued-resume/checkpoint.pt", weights_only=True)
            for key, value in continued["model"].items():
                torch.testing.assert_close(value, resumed["model"][key], rtol=0, atol=0)
            self.assertIn("initial_checkpoint", continued["data_sha256"])

            def mixed(name, steps, resume=None):
                result = initialized(name, steps, resume)
                result.replay_data = prep.output
                result.replay_fraction = 0.25
                return result

            with contextlib.redirect_stdout(io.StringIO()):
                train(mixed("mix-full", 4))
                train(mixed("mix-part", 2))
                train(mixed("mix-resume", 4, root / "mix-part/latest.pt"))
            full = torch.load(root / "mix-full/checkpoint.pt", weights_only=True)
            resumed = torch.load(root / "mix-resume/checkpoint.pt", weights_only=True)
            self.assertEqual(full["source_windows"], resumed["source_windows"])
            self.assertEqual(sum(full["source_windows"].values()), 8)
            for key, value in full["model"].items():
                torch.testing.assert_close(value, resumed["model"][key], rtol=0, atol=0)
            changed = mixed("mix-bad", 4, root / "mix-part/latest.pt")
            changed.replay_fraction = 0.5
            with self.assertRaisesRegex(ValueError, "matching data hashes"):
                train(changed)

            def documents(name, steps, resume=None):
                result = mixed(name, steps, resume)
                result.sample_mode = "documents"
                result.reset_length = 4
                return result

            with contextlib.redirect_stdout(io.StringIO()):
                train(documents("docs-full", 4))
                train(documents("docs-part", 2))
                train(documents("docs-resume", 4, root / "docs-part/latest.pt"))
            full = torch.load(root / "docs-full/checkpoint.pt", weights_only=True)
            resumed = torch.load(root / "docs-resume/checkpoint.pt", weights_only=True)
            self.assertEqual(full["document_counts"], resumed["document_counts"])
            for key, value in full["model"].items():
                torch.testing.assert_close(value, resumed["model"][key], rtol=0, atol=0)
            changed = documents("docs-bad", 4, root / "docs-part/latest.pt")
            changed.reset_length = 8
            with self.assertRaisesRegex(ValueError, "matching data hashes"):
                train(changed)
            self.assertEqual(resumed["config"]["init"], str(root / "full/checkpoint.pt"))

            def chrono(name, steps, resume=None):
                result = args(name, steps, resume)
                result.chrono_max = 32
                return result

            with contextlib.redirect_stdout(io.StringIO()):
                train(chrono('chrono-full', 4))
                train(chrono('chrono-part', 2))
                train(chrono('chrono-resume', 4, root / 'chrono-part/latest.pt'))
            full = torch.load(root / 'chrono-full/checkpoint.pt', weights_only=True)
            resumed = torch.load(root / 'chrono-resume/checkpoint.pt', weights_only=True)
            for key, value in full['model'].items():
                torch.testing.assert_close(value, resumed['model'][key], rtol=0, atol=0)
            self.assertEqual(full['rng'], resumed['rng'])
            for maximum in (0, 64):
                changed = chrono('chrono-bad', 4, root / 'chrono-part/latest.pt')
                changed.chrono_max = maximum
                with self.assertRaisesRegex(ValueError, 'matching data hashes'):
                    train(changed)
            changed = initialized('chrono-init-bad', 4)
            changed.chrono_max = 32
            with self.assertRaisesRegex(ValueError, 'new core'):
                train(changed)

            def scheduled(name, steps, resume=None):
                result = chrono(name, steps, resume)
                result.schedule_steps = 4
                result.warmup_steps = 1
                result.min_lr_ratio = 0.1
                result.eval_every = 1
                return result

            with contextlib.redirect_stdout(io.StringIO()):
                train(scheduled('schedule-full', 4))
                train(scheduled('schedule-part', 2))
                train(scheduled('schedule-resume', 4, root / 'schedule-part/latest.pt'))
            full = torch.load(root / 'schedule-full/checkpoint.pt', weights_only=True)
            resumed = torch.load(root / 'schedule-resume/checkpoint.pt', weights_only=True)
            self.assertEqual(full['history'], resumed['history'])
            self.assertEqual(full['optimizer']['param_groups'], resumed['optimizer']['param_groups'])
            for key, value in full['model'].items():
                torch.testing.assert_close(value, resumed['model'][key], rtol=0, atol=0)
            for key, state in full['optimizer']['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(value,resumed['optimizer']['state'][key][name],rtol=0,atol=0)
            for key, value in [('schedule_steps',8),('warmup_steps',2),('min_lr_ratio',.2)]:
                changed=scheduled('schedule-bad',4,root/'schedule-part/latest.pt')
                setattr(changed,key,value)
                with self.assertRaisesRegex(ValueError,'matching data hashes'):
                    train(changed)


if __name__ == "__main__":
    unittest.main()
