"""Reconstruct mixed-feedback episodes, selected packets, versions and held-out probes."""
import argparse
import json
from pathlib import Path
import random

import torch

from ai.qa import read_split, normalized
from ai.spatial_facts import connector_fingerprint
from ai.spatial_observer import SpatialImagePort, scenes
from ai.train_semantics import digest
from ai.train_spatial_facts import feedback_scenes, changed_scenes, load_bridge, summarize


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
        reload = json.loads(path.with_stem(path.stem + '-reload').read_text())
        assert reload['records'] == report['records']
        assert reload['reload']['all_queries_text_and_metrics_exact']
        assert reload['reload']['replay_and_observed_cleared']
        c = report['config']
        assert digest(Path(c['core'])) == report['core_sha256']
        assert digest(Path(c['bridge'])) == report['bridge_sha256']
        assert digest(Path(c['data']) / f"{c['split']}.jsonl") == report['feedback_split_sha256']
        bridge = load_bridge(Path(c['core']), Path(c['bridge']), 'cpu')
        eligible = [r for r in read_split(Path(c['data']), c['split'])
                    if len(bridge.ids(' ' + r['answer'])) <= 3 and r['answer'].strip()]
        selected = random.Random(c['seed']).sample(eligible, c['episodes'] * c['facts'])
        data = scenes(c['examples'], c['probe_seed'], 'cpu', 'test')
        packet_deliveries = 0
        withheld = 0
        for delivery in report['deliveries']:
            episode, kind = delivery['episode'], delivery['kind']
            if kind == 'text':
                source_rows = selected[episode * c['facts']:(episode + 1) * c['facts']]
                assert [(r['id'], r['question'], r['answer']) for r in delivery['rows']] == [(r['id'], r['question'], r['answer']) for r in source_rows]
                continue
            source = feedback_scenes(c['seed'] * 1000 + episode, 'cpu')
            if kind == 'spatial_v2':
                source = changed_scenes(source)
            for row in delivery['rows']:
                index = row['index']
                port = SpatialImagePort(source['images'][index], row['source_id'], row['version'])
                assert row['source_id'] == f'feedback:{episode}:{index}'
                assert row['version'] == (2 if kind == 'spatial_v2' else 1)
                assert row['preview'] == port.preview().tolist()
                packet = port.observe(torch.tensor(row['query']))
                assert row['values'] == packet.values.tolist()
                assert row['region'] == list(packet.region) and row['fine'] == packet.fine
                assert row['returned_scalars'] == 16 + packet.returned_scalars
                selected_cell = int(packet.query[:4].argmax())
                sufficient = selected_cell == int(source['location'][index]) and (packet.fine or source['task'][index] == 0)
                assert row['feedback_delivered'] == bool(sufficient)
                assert bridge.core.text_tokenizer.decode(row['tokens_before']).strip() == row['answer_before']
                if sufficient:
                    # Derive feedback truth directly from the selected delivered signal.
                    values = packet.values
                    bit = (int(values[4, 0, 0] > 0) if packet.fine else int(values[4] > 0)) if source['task'][index] == 0 else int(values[5, 0, 0] < 0)
                    assert row['feedback_answer'] == ('one' if bit else 'zero')
                    assert row['update']['updates'] == c['steps']
                    packet_deliveries += 1
                else:
                    assert 'feedback_answer' not in row and 'update' not in row
                    withheld += 1
        for record in report['records']:
            cp = torch.load(record['saved_session'], map_location='cpu', weights_only=True)
            assert cp['task'] == 'spatial_fact_session'
            assert cp['bridge_fingerprint'] == connector_fingerprint(bridge)
            assert cp['core_sha256'] == report['core_sha256']
            assert cp.get('query_weight', 0.) == c.get('query_weight', 0.)
            assert len(cp['feedback']) <= c['facts'] + 4
            assert cp['updates'] == record['updates'] == c['steps'] * len(cp['observed'])
            assert all(int(v['step']) == cp['updates'] for v in cp['optimizer']['state'].values())
            assert all(torch.isfinite(v).all() for v in cp['adapter'].values())
            stage = record['stage']
            expected = []
            kinds = [] if stage == 'initial' else ['spatial_v1']
            if stage in ('after_text', 'after_version2'):
                kinds.append('text')
            if stage == 'after_version2':
                kinds.append('spatial_v2')
            relevant = [d for kind in kinds for d in report['deliveries']
                        if d['episode'] == record['episode'] and d['mode'] == record['mode'] and d['kind'] == kind]
            for d in relevant:
                for row in d['rows']:
                    if d['kind'] == 'text':
                        expected.append({'question': row['question'], 'answer': row['answer'], 'version': 1})
                    elif row['feedback_delivered']:
                        key = json.dumps(['spatial_signal', row['source_id'], row['question']], ensure_ascii=False)
                        expected.append({'question': key, 'answer': row['feedback_answer'], 'version': row['version']})
            assert cp['observed'] == expected
            for value in cp['feedback'].values():
                if value.get('modality') == 'spatial_signal':
                    assert value['version'] == cp['source_versions'][value['source_id']]
                    matches = [r for d in relevant for r in d['rows']
                               if d['kind'].startswith('spatial') and r['source_id'] == value['source_id']
                               and r['version'] == value['version'] and r['feedback_delivered']]
                    assert len(matches) == 1
                    assert value['values'].tolist() == matches[0]['values']
                    assert value['preview'].tolist() == matches[0]['preview']
                    assert 'hidden' not in value and 'images' not in value
            for row in record['probe']['spatial']:
                i = row['index']
                assert row['board_code'] == int(data['board_code'][i])
                assert row['location'] == int(data['location'][i])
                assert row['label'] == ('one' if data['labels'][i] else 'zero')
                packet = SpatialImagePort(data['images'][i], f'probe:{i}').observe(torch.tensor(row['query']))
                assert row['source_id'] == packet.source_id and row['version'] == packet.version
                assert row['region'] == list(packet.region) and row['fine'] == packet.fine
                assert row['returned_scalars'] == 16 + packet.returned_scalars
                assert row['correct'] == (row['answer'] == row['label'])
                assert row['answer'] == bridge.core.text_tokenizer.decode(row['tokens']).strip()
            for row in record['probe']['text']:
                assert row['correct'] == (normalized(row['answer']) == normalized(row['label']))
            rows = record['probe']['spatial']
            m = record['probe']['metrics']
            assert m['spatial_accuracy'] == sum(r['correct'] for r in rows) / len(rows)
            assert m['location_accuracy'] == sum(r['location'] == r['selected'] for r in rows) / len(rows)
            assert m['precision_accuracy'] == sum(r['task'] == int(r['fine']) for r in rows) / len(rows)
            for variant in ('exact', 'wrapped'):
                rows = [r for r in record['probe']['text'] if r['variant'] == variant]
                assert m[f'text_{variant}'] == sum(r['correct'] for r in rows) / len(rows)
        assert summarize(report['records']) == report['summary']
        audits.append({'report': str(path), 'saved_stages': len(report['records']),
                       'probe_generations': sum(len(r['probe']['text']) + len(r['probe']['spatial']) for r in report['records']),
                       'verified_packets': packet_deliveries, 'withheld_packets': withheld,
                       'reload_queries_and_answers_exact': True})
    args.output.write_text(json.dumps({'passed': True, 'audits': audits,
                                     'limitation': 'Validates sampling, deliveries, optimizer step counters, replay and independently regenerated outputs; does not replay all gradient updates.'}, indent=2) + '\n')
    print(args.output.read_text())


if __name__ == '__main__':
    main()
