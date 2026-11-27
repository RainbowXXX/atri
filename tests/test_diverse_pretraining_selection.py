import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.run_diverse_pretraining import select_shape


def fixture():
    measurements = []
    for precision, batch, length, rate in [('fp32', 8, 256, 10000), ('bf16', 8, 256, 20000),
                                          ('bf16', 16, 512, 30000), ('bf16', 8, 1024, 25000)]:
        measurements.append(dict(precision=precision, batch_size=batch, seq_length=length,
            parameters=71377920, actual_lstm_dtypes=['torch.bfloat16' if precision == 'bf16' else 'torch.float32'],
            finite_parameters_and_fp32_optimizer=True, warmup_steps=3, timed_steps=20,
            seconds_per_step=batch * length / rate, targets_per_second=rate,
            peak_reserved_bytes=2 * 1024**3, free_before_bytes=5 * 1024**3, memory_margin_ok=True))
    return {'completed': True, 'measurements': measurements, 'selected': copy.deepcopy(measurements[2])}


class SelectionTests(unittest.TestCase):
    def test_direct_cli_rejects_missing_probe_and_incomplete_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            design = root / 'design.json'
            design.write_text(json.dumps({'shape_selection': {'probe': str(root / 'missing-probe.json')}}))
            result = subprocess.run([sys.executable, 'scripts/run_diverse_pretraining.py',
                '--design', str(design), '--check-ready'], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Resource probe has not produced a report yet', result.stderr)
            self.assertFalse((root / 'plan.json').exists())
            self.assertFalse((root / 'launch-execution.json').exists())
            (root / 'launch-execution.json').write_text(json.dumps({'state': 'waiting_probe'}))
            result = subprocess.run([sys.executable, 'scripts/assess_diverse_pretraining.py',
                '--root', str(root)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Candidate training and sampling audit must succeed first', result.stderr)
            self.assertFalse((root / 'assessment').exists())

    def test_fixed_rule_selects_measured_full_batch(self):
        report = fixture()
        self.assertEqual(select_shape(report)['seq_length'], 512)

    def test_partial_duplicate_wrong_dtype_and_nonfinite_timing_rejected(self):
        for mutate in (lambda r: r.update(completed=False),
                       lambda r: r['measurements'].append(r['measurements'][0]),
                       lambda r: r['measurements'][2].update(actual_lstm_dtypes=['torch.float16']),
                       lambda r: r['measurements'][2].update(targets_per_second=float('nan')),
                       lambda r: r['measurements'][2].update(seconds_per_step=2),
                       lambda r: r.update(selected=r['measurements'][3]),
                       lambda r: r['measurements'][2].update(finite_parameters_and_fp32_optimizer=False)):
            report = fixture(); mutate(report)
            with self.assertRaises(ValueError):
                select_shape(report)

    def test_memory_margin_is_reconstructed_and_oom_can_exclude_shape(self):
        report = fixture()
        report['measurements'][2]['memory_margin_ok'] = False
        with self.assertRaises(ValueError):
            select_shape(report)
        report = fixture()
        report['measurements'][2] = dict(precision='bf16', batch_size=16, seq_length=512, out_of_memory=True)
        report['selected'] = copy.deepcopy(report['measurements'][3])
        self.assertEqual(select_shape(report)['seq_length'], 1024)
        report['measurements'][3] = dict(precision='bf16', batch_size=8, seq_length=1024, out_of_memory=True)
        with self.assertRaises(ValueError):
            select_shape(report)


if __name__ == '__main__':
    unittest.main()
