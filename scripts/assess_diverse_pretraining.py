"""Assess the completed fixed candidate, with independent full output reload.

Waits only for an explicitly supplied already-live training launcher PID. Does
not train, resume, select an intermediate core or overwrite assessment history.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ai.train_semantics import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/diverse82'))
    parser.add_argument('--wait-launcher-pid', type=int)
    args = parser.parse_args()
    if args.wait_launcher_pid:
        while True:
            try:
                os.kill(args.wait_launcher_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(30)
    root = args.root
    launch = json.loads((root / 'launch-execution.json').read_text())
    if launch['state'] != 'training_and_sampling_audit_complete':
        raise ValueError('Candidate training and sampling audit must succeed first')
    plan_path = root / 'plan.json'
    plan = json.loads(plan_path.read_text())
    assert digest(plan_path) == launch['plan_sha256']
    execution = json.loads((root / 'execution.json').read_text())
    assert execution['plan_sha256'] == digest(plan_path)
    stage, = execution['stages']
    assert stage['state'] == 'completed' and stage['returncode'] == 0
    checkpoint = Path(plan['arms'][0]['output']) / 'checkpoint.pt'
    assert digest(checkpoint) == stage['checkpoint_sha256']
    audit = json.loads((root / 'training-audit.json').read_text())
    assert audit['passed'] and audit['training_complete']
    assert audit['checkpoint_sha256'] == stage['checkpoint_sha256']
    assert audit['plan_sha256'] == digest(plan_path)
    output = root / 'assessment'
    output.mkdir(exist_ok=False)
    journal_path = output / 'execution.json'
    journal = {'plan_sha256': digest(plan_path), 'checkpoint_sha256': digest(checkpoint),
        'source_sha256': {p: digest(Path(p)) for p in ('scripts/evaluate_pretraining.py',
            'src/ai/generate.py', 'src/ai/subword.py', 'src/ai/language.py',
            'scripts/evaluate_timescales.py', 'scripts/assess_diverse_pretraining.py')}, 'stages': []}

    def run(name, command):
        item = {'name': name, 'command': command, 'state': 'running', 'started_unix': time.time()}
        journal['stages'].append(item)
        journal_path.write_text(json.dumps(journal, indent=2) + '\n')
        with (output / f'{name}.log').open('x') as handle:
            process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
            item['pid'] = process.pid
            journal_path.write_text(json.dumps(journal, indent=2) + '\n')
            code = process.wait()
        item.update(state='completed' if code == 0 else 'failed', returncode=code, ended_unix=time.time())
        journal_path.write_text(json.dumps(journal, indent=2) + '\n')
        if code:
            raise subprocess.CalledProcessError(code, command)
        print(json.dumps({'completed_assessment': name}), flush=True)

    for label in ('first', 'reload'):
        run(label, [sys.executable, 'scripts/evaluate_pretraining.py', '--checkpoint', str(checkpoint),
            '--seed', '74', '--output', str(output / f'{label}.json')])
        run(f'new-corpus-{label}', [sys.executable, '-m', 'ai.subword', 'evaluate', str(checkpoint),
            '--data', plan['data'], '--device', 'cuda', '--seed', '74', '--batch-size', '8',
            '--seq-length', '256', '--eval-batches', '32', '--max-data-bytes', '2000000000',
            '--output', str(output / f'new-corpus-{label}.json')])
    assert json.loads((output / 'first.json').read_text()) == json.loads((output / 'reload.json').read_text())
    assert json.loads((output / 'new-corpus-first.json').read_text()) == json.loads((output / 'new-corpus-reload.json').read_text())
    assert digest(checkpoint) == stage['checkpoint_sha256']
    for path, expected in journal['source_sha256'].items():
        assert digest(Path(path)) == expected, 'Assessment source changed during run'
    verification = dict(passed=True, all_assessment_outputs_reloaded_exact=True,
        plan_sha256=digest(plan_path), checkpoint_sha256=digest(checkpoint),
        reports_sha256={p.name: digest(p) for p in (output / 'first.json', output / 'reload.json',
            output / 'new-corpus-first.json', output / 'new-corpus-reload.json')},
        scope='Final frozen core only; full benchmark scores, generations, context probe, prediction adaptation, and old/new validation losses. Does not prove normal commonsense or downstream/inference-feedback/observation capability.')
    (output / 'reload-verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    journal['completed'] = True
    journal_path.write_text(json.dumps(journal, indent=2) + '\n')


if __name__ == '__main__':
    main()
