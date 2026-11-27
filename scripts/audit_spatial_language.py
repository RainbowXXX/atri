"""Independently reconstruct spatial sources, partition, requests and text scores."""
import argparse
import json
from pathlib import Path

import torch

from ai.generate import load_core
from ai.spatial_observer import scenes, SpatialImagePort, board_group
from ai.train_semantics import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit required')
    torch.set_num_threads(2)
    audits = []
    for path in args.reports:
        report = json.loads(path.read_text())
        reloaded = json.loads(path.with_stem(path.stem + '-reload').read_text())
        assert report['records'] == reloaded['records']
        assert report['measurements'] == reloaded['measurements']
        cp = torch.load(report['config']['checkpoint'], weights_only=True, map_location='cpu')
        assert digest(Path(report['config']['checkpoint'])) == report['checkpoint_sha256']
        assert digest(Path(report['config']['core'])) == report['core_sha256'] == cp['core_sha256']
        assert cp['core_unchanged']
        assert all(torch.isfinite(v).all() for v in cp['connectors'].values())
        assert all(not torch.equal(cp['connectors'][k], v) for k, v in cp['initial'].items())
        assert all(int(s['step']) == cp['config']['steps'] for s in cp['optimizer']['state'].values())
        train_boards = set()
        for step in range(cp['config']['steps']):
            batch = scenes(cp['config']['batch'], cp['config']['seed'] * 100000 + step, 'cpu', 'train')
            train_boards.update(batch['board_code'].tolist())
        assert sorted(train_boards) == cp['training_board_codes']
        assert all(board_group(c) != 0 for c in train_boards)
        data = scenes(report['config']['examples'], report['config']['seed'], 'cpu', 'test')
        assert not set(data['board_code'].tolist()) & train_boards
        core = load_core(report['config']['core'], 'cpu')
        tokenizer = core.text_tokenizer
        for row in report['records']:
            i = row['index']
            assert row['board_code'] == int(data['board_code'][i])
            assert row['target'] == int(data['target'][i])
            assert row['task'] == int(data['task'][i])
            assert row['location'] == int(data['location'][i])
            y, x = row['location'] // 2 * 4, row['location'] % 2 * 4
            image = data['images'][i]
            # Decode source signs/phases directly, without using scenes' label output.
            bit = int(image[4, y, x] > 0) if row['task'] == 0 else int(image[5, y, x] < 0)
            assert row['label'] == ('one' if bit else 'zero')
            assert tokenizer.decode(row['tokens']).strip() == row['answer']
            source = SpatialImagePort(image, f"{report['config']['seed']}:{i}")
            source.preview()
            packet = source.observe(torch.tensor(row['query']))
            assert row['fine'] == packet.fine
            assert row['region'] == list(packet.region)
            assert row['selected'] == int(torch.tensor(row['query'][:4]).argmax())
            assert row['source_id'] == packet.source_id and row['version'] == packet.version
            assert row['returned_scalars'] == 16 + (96 if packet.fine else 6)
            learned = next(r for r in report['records'] if r['index'] == i and r['mode'] == 'learned')
            if row['mode'] == 'wrong_region':
                assert row['selected'] == (learned['selected'] + 1) % 4
            else:
                assert row['selected'] == learned['selected']
            if row['mode'] == 'fixed_fine':
                assert row['fine']
            elif row['mode'] == 'fixed_coarse':
                assert not row['fine']
            else:
                assert row['fine'] == learned['fine']
        for mode, metrics in report['measurements'].items():
            rows = [r for r in report['records'] if r['mode'] == mode]
            assert metrics['accuracy'] == sum(r['label'] == r['answer'] for r in rows) / len(rows)
            assert metrics['location_accuracy'] == sum(r['selected'] == r['location'] for r in rows) / len(rows)
            assert metrics['precision_accuracy'] == sum(int(r['fine']) == r['task'] for r in rows) / len(rows)
            assert metrics['mean_returned_scalars'] == sum(r['returned_scalars'] for r in rows) / len(rows)
        audits.append({'report': str(path), 'records': len(report['records']),
                       'training_boards': len(train_boards), 'reload_exact': True,
                       'checkpoint_source_cost_and_partition_checks': True})
    args.output.write_text(json.dumps({'passed': True, 'audits': audits,
                                     'limitation': 'Reconstructs all sampled training boards and checks optimizer steps/changed weights; does not replay every optimizer update.'}, indent=2) + '\n')
    print(args.output.read_text())


if __name__ == '__main__':
    main()
