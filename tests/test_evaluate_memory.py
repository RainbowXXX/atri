import contextlib
import io
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import torch

from ai.evaluate_memory import main
from ai.observer_language import ObserverLanguageModel
from ai.pointer_observer import PointerObserver
from ai.train_observer import evaluate


class SavedMemoryEvaluationTests(unittest.TestCase):
    def test_reload_restores_bounded_observation_settings_and_read_counts(self):
        torch.manual_seed(44)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            documents = [torch.arange(60) % 12]
            torch.save(documents, root / 'validation.pt')
            model = ObserverLanguageModel(width=8, layers=1, capacity=1, vocab_size=12).eval()
            runtime = {'cache_capacity': 1, 'coarse_tokens': 2, 'eviction': 'fifo'}
            checkpoint, output = root / 'model.pt', root / 'report.json'
            torch.save({'model': model.state_dict(), 'width': 8, 'layers': 1,
                        'capacity': 1, 'vocab_size': 12, 'config': runtime}, checkpoint)
            args = SimpleNamespace(seed=42, cue_length=2, eval_episodes=2, length=6, chunks=3,
                                   online_lr=.001, **runtime)
            expected = evaluate(model, documents, args, torch.device('cpu'))
            argv = ['evaluate_memory', str(checkpoint), '--data', str(root), '--output', str(output),
                    '--eval-episodes', '2', '--length', '6', '--cue-length', '2', '--chunks', '3']
            with patch.object(sys, 'argv', argv), patch('torch.cuda.is_available', return_value=False), \
                    contextlib.redirect_stdout(io.StringIO()):
                main()
            report = json.loads(output.read_text())
            self.assertEqual(report['measurements']['observer'], expected)
            for name, value in runtime.items():
                self.assertEqual(report['config'][name], value)
            self.assertEqual(report['measurements']['no_observer']['external_tokens'], 0)
            self.assertEqual(report['measurements']['no_observer']['index_tokens'], 0)
            self.assertIn('fixed_precision_comparison', report['measurements'])

    def test_reload_observer_and_pointer_with_configurable_vocab(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save([torch.arange(60) % 12], root / "validation.pt")
            for pointer in (False, True):
                core = ObserverLanguageModel(width=8, layers=1, capacity=1, vocab_size=12)
                model = PointerObserver(core) if pointer else core
                checkpoint = root / f"{pointer}.pt"
                torch.save({"model": model.state_dict(), "width": 8, "layers": 1,
                            "capacity": 1, "vocab_size": 12}, checkpoint)
                output = root / f"{pointer}.json"
                argv = ["evaluate_memory", str(checkpoint), "--data", str(root), "--output", str(output),
                        "--eval-episodes", "2", "--length", "6", "--cue-length", "2", "--chunks", "2"]
                with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                    main()
                report = json.loads(output.read_text())
                self.assertTrue(report["shared_parameters_unchanged"])
                self.assertEqual(report["vocab_size"], 12)
                self.assertEqual(report["kind"], "pointer" if pointer else "observer")
                key = "memory" if pointer else "observer"
                self.assertEqual(report["measurements"][key]["score_unit"], "subword")


if __name__ == "__main__":
    unittest.main()
