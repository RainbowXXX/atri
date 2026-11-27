"""Wait for the existing QA run, then audit and evaluate without retraining.

Every stage writes a fresh output. Failures stop the chain; existing evidence is
never overwritten. Run from the project root with the existing uv environment.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from ai.fineweb import load_corpus, validate_tokenizer
from ai.generate import load_core
from ai.subword import validation_loss
from ai.train_semantics import digest


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def baseline(plan, execution):
    """Use precisely the retention evaluator's windows and CUDA backend."""
    config = argparse.Namespace(**{k: v for k, v in
        plan['evaluation']['language_retention'].items() if k != 'corpora'})
    torch.set_num_threads(2)
    models = {}
    for arm in plan['arms']:
        path = Path(arm['init'])
        expected = execution['initial_checkpoint_sha256'][arm['name']]
        assert digest(path) == expected
        cp = torch.load(path, map_location='cpu', weights_only=True)
        passes = []
        for _ in range(2):
            model = load_core(path, 'cuda').requires_grad_(False)
            scores = {}
            for name, directory in [('fineweb', 'data/fineweb-bpe'),
                                    ('edu', 'data/fineweb-edu-bpe'),
                                    ('story', 'data/tinystories-bpe')]:
                directory = Path(directory)
                validate_tokenizer(directory, cp)
                docs = load_corpus(directory, 'validation', 256000000)
                with torch.no_grad():
                    loss = validation_loss(model, docs, config, 'cuda')
                scores[name] = {'validation_sha256': digest(directory / 'validation.pt'),
                               'token_loss': loss}
            passes.append(scores)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        assert passes[0] == passes[1]
        assert digest(path) == expected
        models[arm['name']] = {'checkpoint': str(path), 'sha256': expected,
                               'corpora': passes[0], 'independent_reload_exact': True}
        print(json.dumps({'baseline_completed': arm['name'], 'corpora': passes[0]}), flush=True)
    return {'config': vars(config), 'models': models,
            'scope': 'Pre-QA language losses at the same windows/device as preservation; two independent core loads. No training.'}


def retention_comparison(root):
    baseline_path = root / 'pre-qa-retention-baseline.json'
    before = json.loads(baseline_path.read_text())
    after = json.loads((root / 'preservation.json').read_text())
    assert before['config'] == {k: after['config'][k] for k in before['config']}
    delta = {}
    for name in before['models']:
        delta[name] = {}
        for corpus, initial in before['models'][name]['corpora'].items():
            final = after['models'][name]['corpora'][corpus]
            assert initial['validation_sha256'] == final['validation_sha256']
            delta[name][corpus] = {'before_qa': initial['token_loss'], 'after_qa': final['token_loss'],
                                   'loss_change': final['token_loss'] - initial['token_loss']}
    return {'before_sha256': digest(baseline_path), 'after_sha256': digest(root / 'preservation.json'),
        'models': delta, 'interpretation': 'Positive loss change means worse prediction on these fixed validation windows.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('results/capacity81-qa/plan.json'))
    parser.add_argument('--wait-training', action='store_true')
    args = parser.parse_args()
    root = args.plan.parent
    journal_path = root / 'checks-execution.json'
    if journal_path.exists():
        raise ValueError('Fresh checks journal required; do not overwrite previous evidence')
    plan = json.loads(args.plan.read_text())
    plan_hash = digest(args.plan)
    missing_since = {}
    while True:
        # The historical runner writes this small file in place. Retry a partial
        # JSON read without treating it as successful training completion.
        try:
            execution = json.loads((root / 'execution.json').read_text())
        except json.JSONDecodeError:
            if not args.wait_training:
                raise
            time.sleep(1)
            continue
        assert execution['plan_sha256'] == plan_hash == digest(args.plan)
        stages = execution['stages']
        if any(s['state'] == 'failed' for s in stages):
            raise RuntimeError('Training failed; no assessment or retraining started')
        completed = {s['arm'] for s in stages if s['state'] == 'completed' and s['returncode'] == 0}
        if completed == {'small', 'large'}:
            break
        if not args.wait_training:
            raise ValueError('Both training arms must finish first (or use --wait-training)')
        running = [s for s in stages if s['state'] == 'running']
        if not running or any('pid' not in s for s in running):
            time.sleep(1)
            continue
        missing = False
        for stage in running:
            try:
                os.kill(stage['pid'], 0)
                missing_since.pop(stage['pid'], None)
            except ProcessLookupError:
                # The runner reaps the child before hashing the final core and
                # writing completion. Allow that transition, but never mistake
                # a persistent dead child for a still-running training job.
                started = missing_since.setdefault(stage['pid'], time.monotonic())
                if time.monotonic() - started > 15:
                    raise RuntimeError(f"Training PID {stage['pid']} disappeared without recorded completion")
                missing = True
        if missing:
            time.sleep(1)
            continue
        print(json.dumps({'waiting_for_training': [s['arm'] for s in running]}), flush=True)
        time.sleep(30)
    journal = {'plan_sha256': plan_hash, 'stages': []}
    write(journal_path, journal)

    def run(name, command):
        record = {'name': name, 'state': 'running', 'command': command, 'started_unix': time.time()}
        journal['stages'].append(record)
        write(journal_path, journal)
        with (root / f'{name}.log').open('x') as handle:
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
            record['pid'] = process.pid
            write(journal_path, journal)
            code = process.wait()
        record.update(state='completed' if code == 0 else 'failed', returncode=code, ended_unix=time.time())
        write(journal_path, journal)
        if code:
            raise subprocess.CalledProcessError(code, command)
        print(json.dumps({'completed_check': name}), flush=True)

    paths = {a['name']: str(Path(a['output']) / 'checkpoint.pt') for a in plan['arms']}
    run('training-audit', [sys.executable, 'scripts/audit_capacity_qa.py', '--plan', str(args.plan),
        '--small', paths['small'], '--large', paths['large'], '--output', str(root / 'training-audit.json')])
    baseline_path = root / 'pre-qa-retention-baseline.json'
    if baseline_path.exists():
        raise ValueError('Fresh baseline required')
    write(baseline_path, baseline(plan, execution))
    run('assessment', [sys.executable, 'scripts/evaluate_capacity_qa.py', '--plan', str(args.plan),
        '--output', str(root / 'assessment')])
    run('preservation', [sys.executable, 'scripts/evaluate_qa_preservation.py', 'run',
        '--report', str(root / 'assessment/preservation-source.json'),
        '--output', str(root / 'preservation.json'), '--sessions', 'runs/capacity81-qa-preservation'])
    run('preservation-reload', [sys.executable, 'scripts/evaluate_qa_preservation.py', 'reload',
        '--report', str(root / 'preservation.json'), '--output', str(root / 'preservation-reload.json')])
    write(root / 'language-retention-comparison.json', retention_comparison(root))
    journal['completed'] = True
    write(journal_path, journal)


if __name__ == '__main__':
    main()
