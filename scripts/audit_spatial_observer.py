"""Audit spatial observation packets, board isolation, costs and reload outputs."""

import argparse
import json
from pathlib import Path

import torch

from ai.spatial_observer import board_group, scenes
from ai.train_semantics import digest


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit path required')
    audited = {}
    reference_tasks = None
    for seed in (61, 62):
        path = Path(f'results/spatial-observer{seed}.json')
        report, reload = read(path), read(path.with_name(path.stem + '-reload.json'))
        for key in ('records', 'measurements', 'unique_boards', 'unique_requests', 'checkpoint_sha256'):
            assert report[key] == reload[key]
        assert report['parameters_unchanged'] and reload['parameters_unchanged']
        checkpoint_path = Path(report['config']['checkpoint'])
        assert digest(checkpoint_path) == report['checkpoint_sha256']
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        config = checkpoint['config']
        assert config['steps'] == 1000 and config['seed'] == seed
        assert all(int(v['step']) == config['steps'] for v in checkpoint['optimizer']['state'].values())
        assert any(not torch.equal(v, checkpoint['initial'][k]) for k, v in checkpoint['model'].items())
        # Recompute the set of training boards, including seeds of every batch.
        seen = set()
        for step in range(config['steps']):
            batch = scenes(config['batch'], seed * 100000 + step, 'cpu', 'train')
            seen.update(batch['board_code'].tolist())
        assert seen == set(checkpoint['training_board_codes'])
        assert all(board_group(code) != 0 for code in seen)
        data = scenes(report['config']['examples'], report['config']['seed'], 'cpu', 'test')
        assert set(data['board_code'].tolist()).isdisjoint(seen)
        assert all(board_group(code) == 0 for code in data['board_code'].tolist())
        tasks = [tuple(int(data[k][i]) for k in ('board_code', 'target', 'task', 'labels'))
                 for i in range(len(data['images']))]
        if reference_tasks is None:
            reference_tasks = tasks
        else:
            assert reference_tasks == tasks
        totals = {}
        for row in report['records']:
            index = row['index']
            assert (row['board_code'], row['target'], row['task'], row['label']) == tasks[index]
            permutation = [int(data['images'][index, :4, y, x].argmax())
                           for y, x in ((0, 0), (0, 4), (4, 0), (4, 4))]
            location = permutation.index(row['target'])
            assert location == row['location']
            y, x = location // 2 * 4, location % 2 * 4
            # Independently decode channel-4 sign or checkerboard phase.
            label = int(data['images'][index, 4, y, x] > 0) if row['task'] == 0 else int(data['images'][index, 5, y, x] < 0)
            assert label == row['label']
            selected = row['selected']
            sy, sx = selected // 2 * 4, selected % 2 * 4
            assert row['region'] == [sy, sx, sy + 4, sx + 4]
            assert row['returned_scalars'] == 16 + (96 if row['fine'] else 6)
            assert row['source_id'] == f"{report['config']['seed']}:{index}" and row['version'] == 1
            assert max(range(4), key=lambda i: row['query'][i]) == selected
            assert bool(max(range(2), key=lambda i: row['query'][i + 4])) == row['fine']
            totals.setdefault(row['mode'], []).append(row)
        for mode, rows in totals.items():
            actual = report['measurements'][mode]
            assert len(rows) == actual['examples'] == len(data['images'])
            assert sum(r['label'] == r['answer'] for r in rows) / len(rows) == actual['accuracy']
            assert sum(r['returned_scalars'] for r in rows) / len(rows) == actual['mean_returned_scalars']
        audited[str(seed)] = {'report_sha256': digest(path), 'checkpoint_sha256': digest(checkpoint_path),
                              'parameters': sum(v.numel() for v in checkpoint['model'].values()),
                              'training_unique_boards': len(seen), 'test_unique_boards': report['unique_boards'],
                              'test_unique_requests': report['unique_requests'],
                              'returned_scalar_reduction_vs_fixed_fine': 1 - report['measurements']['learned']['mean_returned_scalars'] / report['measurements']['fixed_fine']['mean_returned_scalars'],
                              'measurements': report['measurements']}
    initial = read(Path('results/spatial-observer61-initial.json'))
    assert initial['evaluated_weights'] == 'initial'
    assert initial['checkpoint_sha256'] == audited['61']['checkpoint_sha256']
    output = {'status': 'passed', 'training_board_sets_recomputed': True,
              'board_content_disjoint_between_training_and_test': True,
              'target_bits_independently_decoded': True, 'packet_regions_provenance_and_costs_verified': True,
              'independent_reloaded_outputs_identical': True, 'same_test_requests_across_seeds': True,
              'seeds': audited, 'initial_measurements': initial['measurements'],
              'limitation': 'Synthetic spatial signal task; finite board combinatorics; supervised action targets and oracle training crops. Tests and ablations cover information flow, not natural-image understanding or shared language-core integration. Training optimizer trajectory not replayed.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({k: v for k, v in output.items() if k not in ('seeds', 'initial_measurements')}, indent=2))


if __name__ == '__main__':
    main()
