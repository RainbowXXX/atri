"""Execute a fixed, token-matched fresh-core capacity experiment.

The plan freezes data hashes, model sizes and final steps before evaluating any
trained checkpoint. Output directories must be fresh. For interruptions use
ai.subword train --resume with the original command and horizon, not this runner.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from ai.train_semantics import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = args.plan.parent
    status_path = root / 'execution.json'
    if status_path.exists():
        raise ValueError('Fresh experiment execution required')
    data = Path(plan['data'])
    for name, value in plan['data_sha256'].items():
        if digest(data / name) != value:
            raise ValueError(f'Data changed: {name}')
    for arm in plan['arms']:
        path = Path(arm['output'])
        if path.exists():
            raise ValueError(f'Fresh output required: {path}')
    journal = {'plan_sha256': digest(args.plan), 'stages': [],
               'scope': 'Execution record only; inspect the actual process/session and checkpoints for live progress.'}
    for arm in plan['arms']:
        command = [sys.executable, '-m', 'ai.subword', 'train', '--data', plan['data'],
                   '--output', arm['output'], '--width', str(arm['width']), '--layers', str(arm['layers'])]
        for key, value in plan['training'].items():
            command.extend(['--' + key.replace('_', '-'), str(value)])
        record = {'arm': arm['name'], 'command': command, 'started_unix': time.time(),
                  'log': str(root / f"{arm['name']}-training.log"), 'state': 'running'}
        journal['stages'].append(record)
        with Path(record['log']).open('w') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            record['pid'] = process.pid
            status_path.write_text(json.dumps(journal, indent=2) + '\n')
            returncode = process.wait()
        record.update(returncode=returncode, ended_unix=time.time(), state='completed' if returncode == 0 else 'failed')
        if returncode == 0:
            record['checkpoint_sha256'] = digest(Path(arm['output']) / 'checkpoint.pt')
            metrics = Path(arm['output']) / 'metrics.json'
            record['metrics_sha256'] = digest(metrics)
            (root / f"{arm['name']}-training.json").write_bytes(metrics.read_bytes())
        status_path.write_text(json.dumps(journal, indent=2) + '\n')
        print(json.dumps(record), flush=True)
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)


if __name__ == '__main__':
    main()
