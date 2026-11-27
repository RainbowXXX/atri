"""Execute the frozen rewrite78 matched continuation plan, sequentially."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from ai.train_semantics import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('results/rewrite78/plan.json'))
    args = parser.parse_args()
    plan_path = args.plan
    plan = json.loads(plan_path.read_text())
    root = Path(plan.get('artifact_root', 'results/rewrite78'))
    run_prefix = plan.get('run_prefix', 'runs/rewrite78')
    data_root = plan.get('target_data_root', 'data/rewrite78')
    assert digest(Path(plan['init'])) == plan['init_sha256']
    assert digest(root / 'probes.json') == plan['probe_sha256']
    for arm in ('original', 'rewrite'):
        output = Path(f'{run_prefix}-{arm}')
        if output.exists():
            raise ValueError('Fresh training outputs required; use qa train --resume for an interrupted arm')
    for arm in ('original', 'rewrite'):
        command = [sys.executable, '-m', 'ai.qa', 'train', '--init', plan['init'],
            '--data', plan['primary_data'], '--replay-data', plan['language_replay_data'],
            '--qa-replay-data', f'{data_root}/{arm}', '--output', f'{run_prefix}-{arm}',
            '--device', 'cuda', '--log-every', '250', '--save-every', '1000']
        for key in ('seed','steps','batch_size','lr','qa_sampling','grounded_rate',
                    'qa_replay_batch_size','qa_replay_weight','replay_batch_size','seq_length','replay_weight'):
            command.extend(['--' + key.replace('_', '-'), str(plan[key])])
        with Path(f'/tmp/{Path(run_prefix).name}-{arm}.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(json.dumps({'completed': arm, 'checkpoint_sha256': digest(Path(f'{run_prefix}-{arm}/checkpoint.pt'))}), flush=True)


if __name__ == '__main__':
    main()
