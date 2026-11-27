"""Independently audit fixed deliveries, matched updates and phase-gated probes."""
import argparse
import json
from pathlib import Path
import random

import torch

from ai.qa import read_split, normalized
from ai.spatial_facts import connector_fingerprint
from ai.spatial_language import questions
from ai.spatial_observer import SpatialImagePort, scenes
from ai.train_spatial_facts import load_bridge, feedback_scenes, changed_scenes
from ai.train_semantics import digest
from ai.control_retention import MODES, STAGES, summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit output required')
    torch.set_num_threads(2)
    report = json.loads(args.report.read_text())
    reload = json.loads(args.report.with_stem(args.report.stem + '-reload').read_text())
    assert reload['records'] == report['records']
    assert reload['reload']['all_outputs_queries_and_interventions_exact']
    assert reload['reload']['feedback_and_observed_cleared']
    c = report['config']
    assert digest(Path(c['core'])) == report['core_sha256']
    assert digest(Path(c['bridge'])) == report['bridge_sha256']
    assert digest(Path(c['data']) / 'test.jsonl') == report['feedback_split_sha256']
    bridge = load_bridge(Path(c['core']), Path(c['bridge']), 'cpu')
    eligible = [r for r in read_split(Path(c['data']), 'test') if 0 < len(bridge.ids(' ' + r['answer'])) <= 3]
    selected = random.Random(c['seed']).sample(eligible, c['episodes'] * 8)
    test = scenes(c['examples'], c['probe_seed'], 'cpu', 'test')
    fingerprint = connector_fingerprint(bridge)
    for episode, delivery in enumerate(report['deliveries']):
        assert delivery['episode'] == episode
        expected_text = [{'id': r['id'], 'question': r['question'], 'answer': r['answer']}
                         for r in selected[episode * 8:(episode + 1) * 8]]
        assert delivery['text'] == expected_text
        original = feedback_scenes(c['seed'] * 1000 + episode, 'cpu')
        assert not set(original['board_code'].tolist()) & set(test['board_code'].tolist())
        for version in (1, 2):
            data = original if version == 1 else changed_scenes(original)
            for row in delivery[f'spatial_v{version}']:
                i = row['index']
                assert row['source_id'] == f'matched:{episode}:{i}' and row['version'] == version
                assert row['question'] == questions(data)[i]
                port = SpatialImagePort(data['images'][i], row['source_id'], version)
                assert row['preview'] == port.preview().tolist()
                packet = port.observe(torch.tensor(row['query']))
                assert row['values'] == packet.values.tolist()
                assert row['region'] == list(packet.region) and row['fine'] == packet.fine
                assert row['returned_scalars'] == 16 + packet.returned_scalars
                assert int(packet.query[:4].argmax()) == int(data['location'][i])
                assert packet.fine or data['task'][i] == 0
                # Decode delivered signal, independent of precomputed labels.
                values = packet.values
                bit = ((int(values[4, 0, 0] > 0) if packet.fine else int(values[4] > 0))
                       if data['task'][i] == 0 else int(values[5, 0, 0] < 0))
                assert row['feedback_answer'] == ('one' if bit else 'zero')
        for a, b in zip(delivery['spatial_v1'], delivery['spatial_v2'], strict=True):
            assert a['feedback_answer'] != b['feedback_answer']
            assert a['preview'] == b['preview'] and a['query'] == b['query']
    checkpoints = {}
    for record in report['records']:
        episode, mode, stage = record['episode'], record['mode'], record['stage']
        cp = torch.load(record['saved_session'], map_location='cpu', weights_only=True)
        checkpoints[episode, mode, stage] = cp
        assert cp['adapt_query'] == (mode == 'shared_control')
        assert cp['bridge_fingerprint'] == fingerprint and cp['core_sha256'] == report['core_sha256']
        assert cp['rank'] == 32 and cp['replay_capacity'] == 12
        assert sum(v.numel() for v in cp['adapter'].values()) == 24576
        expected_count = {'initial': 0, 'warmup': 4, 'after_text': 12, 'after_version2': 16}[stage]
        assert cp['updates'] == record['updates'] == expected_count * c['steps']
        assert len(cp['observed']) == expected_count
        assert len(cp['feedback']) == min(12, expected_count)
        assert all(int(v['step']) == cp['updates'] for v in cp['optimizer']['state'].values())
        deliveries = report['deliveries'][episode]
        expected = []
        phases = [] if stage == 'initial' else ['spatial_v1']
        if stage in ('after_text', 'after_version2'):
            phases.append('text')
        if stage == 'after_version2':
            phases.append('spatial_v2')
        for phase in phases:
            for row in deliveries[phase]:
                key = row['question'] if phase == 'text' else json.dumps(['spatial_signal', row['source_id'], row['question']], ensure_ascii=False)
                expected.append({'question': key, 'answer': row['answer'] if phase == 'text' else row['feedback_answer'],
                                 'version': 2 if phase == 'spatial_v2' else 1})
        assert cp['observed'] == expected
        for value in cp['feedback'].values():
            if value.get('modality') == 'spatial_signal':
                assert value['version'] == cp['source_versions'][value['source_id']]
                row = next(r for r in deliveries[f"spatial_v{value['version']}"] if r['source_id'] == value['source_id'])
                for key in ('preview', 'values', 'query'):
                    assert value[key].tolist() == row[key]
                assert 'images' not in value and 'hidden' not in value
        spatial_rows = record['probe']['spatial']
        for row in spatial_rows:
            i = row['index']
            assert row['question'] == questions(test)[i]
            assert row['board_code'] == int(test['board_code'][i])
            assert row['label'] == ('one' if test['labels'][i] else 'zero')
            assert row['location'] == int(test['location'][i])
            packet = SpatialImagePort(test['images'][i], f'probe:{i}').observe(torch.tensor(row['query']))
            assert row['selected'] == int(packet.query[:4].argmax())
            assert row['fine'] == packet.fine and row['region'] == list(packet.region)
            assert row['returned_scalars'] == 16 + packet.returned_scalars
            assert row['answer'] == bridge.core.text_tokenizer.decode(row['tokens']).strip()
            assert row['correct'] == (row['answer'] == row['label'])
        m = record['probe']['metrics']
        assert m['spatial_accuracy'] == sum(r['correct'] for r in spatial_rows) / len(spatial_rows)
        assert m['location_accuracy'] == sum(r['selected'] == r['location'] for r in spatial_rows) / len(spatial_rows)
        assert m['precision_accuracy'] == sum(int(r['fine']) == r['task'] for r in spatial_rows) / len(spatial_rows)
        assert m['mean_returned_scalars'] == sum(r['returned_scalars'] for r in spatial_rows) / len(spatial_rows)
        for variant in ('exact', 'wrapped'):
            rows = [r for r in record['probe']['text'] if r['variant'] == variant]
            assert [(r['id'], r['question'], r['label']) for r in rows] == [(r['id'], r['question'], r['answer']) for r in deliveries['text']]
            assert all(r['correct'] == (normalized(r['answer']) == normalized(r['label'])) for r in rows)
            assert m[f'text_{variant}'] == sum(r['correct'] for r in rows) / len(rows)
        for name, rows in record['diagnostics']['interventions'].items():
            assert record['diagnostics']['accuracy'][name] == sum(r['correct'] for r in rows) / len(rows)
            for row in rows:
                assert row['correct'] == (row['answer'] == row['label'])
                assert row['label'] == spatial_rows[row['index']]['label']
                assert row['answer'] == bridge.core.text_tokenizer.decode(row['tokens']).strip()
                if name == 'base_packet_adapted_answer':
                    assert row['selected'] == spatial_rows[row['index']]['location']
                    assert int(row['fine']) == spatial_rows[row['index']]['task']
        if mode == 'protected_control':
            initial = next(r for r in report['records'] if r['episode'] == episode
                           and r['mode'] == mode and r['stage'] == 'initial')
            assert [r['query'] for r in spatial_rows] == [r['query'] for r in initial['probe']['spatial']]
    for episode in range(c['episodes']):
        for stage in STAGES:
            a, b = [checkpoints[episode, mode, stage] for mode in MODES]
            assert a['observed'] == b['observed'] and a['updates'] == b['updates']
            assert set(a['feedback']) == set(b['feedback'])
            if stage == 'initial':
                assert all(torch.equal(v, b['adapter'][k]) for k, v in a['adapter'].items())
    assert summarize(report['records']) == report['summary']
    output = {'passed': True, 'report': str(args.report), 'stages': len(report['records']),
              'identical_feedback_and_updates': True, 'reloaded_outputs_and_interventions_exact': True,
              'probe_generations': sum(len(r['probe']['text']) + len(r['probe']['spatial']) * 3 for r in report['records']),
              'limitation': 'Reconstructs deliveries and optimizer step counts, validates saved replay and independently regenerated outputs; no full optimizer replay or general commonsense evidence.'}
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(args.output.read_text())


if __name__ == '__main__':
    main()
