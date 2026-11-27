"""Measure full-size pretraining precision/shape options after fixed QA checks.

Uses random tokens, not benchmark answers, and saves no trained model. Run on
an otherwise available GPU; concurrent workloads invalidate throughput claims.
"""
import argparse
import gc
import json
from pathlib import Path
import time

import torch

from ai.language import LSTMLanguageModel
from ai.subword import training_loss
from ai.train_semantics import digest


def ready(path):
    if not path.is_file():
        raise ValueError('Existing capacity QA checks have not produced a completion record')
    record = json.loads(path.read_text())
    if not record.get('completed'):
        raise ValueError('Existing capacity QA checks must finish first')
    expected = {'training-audit', 'assessment', 'preservation', 'preservation-reload'}
    stages = {s['name']: s for s in record['stages']}
    if set(stages) != expected or any(s['state'] != 'completed' or s['returncode'] != 0 for s in stages.values()):
        raise ValueError('Required QA checks did not all succeed')
    root = path.parent
    assert record['plan_sha256'] == digest(root / 'plan.json')
    audit = json.loads((root / 'training-audit.json').read_text())
    assert audit['passed'] and audit['matched_final_training_complete']
    assert audit['plan_sha256'] == record['plan_sha256']
    assessment = json.loads((root / 'assessment/reload-verification.json').read_text())
    assert assessment['all_assessment_outputs_reloaded_exact']
    assert assessment['plan_sha256'] == record['plan_sha256']
    assert assessment['first_report_sha256'] == digest(root / 'assessment/first/summary.json')
    assert assessment['reload_report_sha256'] == digest(root / 'assessment/reload/summary.json')
    preservation = json.loads((root / 'preservation-reload.json').read_text())
    assert preservation['passed']
    assert preservation['source_report_sha256'] == digest(root / 'preservation.json')
    retention = json.loads((root / 'language-retention-comparison.json').read_text())
    assert retention['before_sha256'] == digest(root / 'pre-qa-retention-baseline.json')
    assert retention['after_sha256'] == digest(root / 'preservation.json')
    return digest(path)


def measure(precision, batch_size, seq_length, warmup, steps):
    torch.manual_seed(82)
    torch.cuda.empty_cache()
    free_before, total_memory = torch.cuda.mem_get_info()
    model = LSTMLanguageModel(1024, 8, 4096).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    tokens = torch.randint(4096, (batch_size, seq_length + 1), device='cuda')
    x, y = tokens[:, :-1], tokens[:, 1:]
    actual = set()

    def hook(module, inputs, output):
        if isinstance(module, torch.nn.LSTM):
            actual.add(str(output[0].dtype))

    handle = torch.nn.modules.module.register_module_forward_hook(hook)
    torch.cuda.reset_peak_memory_stats()
    try:
        def step():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision == 'bf16'):
                loss = training_loss(model, x, y)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            return loss.detach()

        for _ in range(warmup):
            step()
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(steps):
            loss = step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        assert actual == ({'torch.bfloat16'} if precision == 'bf16' else {'torch.float32'})
        assert all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in model.parameters())
        assert all(torch.isfinite(s[key]).all() and s[key].dtype == torch.float32
                   for s in optimizer.state.values() for key in ('exp_avg', 'exp_avg_sq'))
        result = dict(precision=precision, batch_size=batch_size, seq_length=seq_length,
            parameters=sum(p.numel() for p in model.parameters()), warmup_steps=warmup, timed_steps=steps,
            seconds_per_step=elapsed / steps, targets_per_second=steps * batch_size * seq_length / elapsed,
            peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
            free_before_bytes=free_before, total_memory_bytes=total_memory,
            actual_lstm_dtypes=sorted(actual), last_random_token_loss=loss.item(),
            finite_parameters_and_fp32_optimizer=True,
            memory_margin_ok=peak_reserved + 1024**3 < free_before)
    finally:
        handle.remove()
    del model, optimizer, tokens, x, y
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-checks', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--steps', type=int, default=20)
    args = parser.parse_args()
    if args.output.exists() or min(args.warmup, args.steps) < 1:
        raise ValueError('Fresh output and positive step counts required')
    bound_checks = ready(args.after_checks)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Native CUDA BF16 required')
    torch.set_num_threads(4)
    report = dict(after_checks_sha256=bound_checks, torch=torch.__version__,
        cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(),
        sources_sha256={p: digest(Path(p)) for p in ('src/ai/language.py', 'src/ai/subword.py', __file__)},
        measurements=[], scope='Random-token, fresh width1024/layers8/vocab4096 model for each shape; finite-update and throughput probe only. No language/commonsense score or long-run stability claim. CUDA memory includes this process only; no persistent model.')
    for precision, batch_size, length in [('fp32', 8, 256), ('bf16', 8, 256),
                                         ('bf16', 16, 512), ('bf16', 8, 1024)]:
        try:
            value = measure(precision, batch_size, length, args.warmup, args.steps)
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
            value = dict(precision=precision, batch_size=batch_size, seq_length=length, out_of_memory=True)
        report['measurements'].append(value)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(value), flush=True)
    assert ready(args.after_checks) == bound_checks
    candidates = [v for v in report['measurements'] if v['precision'] == 'bf16'
                  and v.get('memory_margin_ok') and v['batch_size'] * v['seq_length'] == 8192]
    if not candidates:
        raise RuntimeError('No measured 8192-target configuration fits the memory margin')
    report['selected'] = max(candidates, key=lambda v: v['targets_per_second'])
    report['completed'] = True
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
