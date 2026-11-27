"""Audit explicit query calibration, port interpretation, isolation and reloads."""
import argparse
import json
from pathlib import Path
import random

import torch

from ai.qa import normalized, read_split
from ai.spatial_facts import connector_fingerprint
from ai.spatial_observer import RemappedSpatialPort, scenes, preview_batch
from ai.spatial_language import questions
from ai.train_query_adaptation import MAPS, calibration
from ai.train_spatial_facts import load_bridge
from ai.train_semantics import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit required')
    torch.set_num_threads(2)
    audits = []
    for path in args.reports:
        report = json.loads(path.read_text())
        reload = json.loads(path.with_stem(path.stem + '-reload').read_text())
        assert report['records'] == reload['records']
        assert reload['reload']['all_queries_and_text_exact'] and reload['reload']['content_and_query_feedback_cleared']
        assert digest(path) == reload['reload']['source_report_sha256']
        c = report['config']
        assert digest(Path(c['core'])) == report['core_sha256']
        assert digest(Path(c['bridge'])) == report['bridge_sha256']
        assert digest(Path(c['data']) / 'test.jsonl') == report['text_split_sha256']
        bridge = load_bridge(Path(c['core']), Path(c['bridge']), 'cpu')
        fingerprint = connector_fingerprint(bridge)
        rows = random.Random(c['seed']).sample([r for r in read_split(Path(c['data']), 'test')
                       if len(bridge.ids(' ' + r['answer'])) <= 3], 8)
        data = scenes(c['examples'], c['seed'] * 1000 + 2, 'cpu', 'test')
        for version, delivered in enumerate(report['calibrations'], 1):
            source, region, precision = calibration(c['seed'] * 1000 + version * 10, 'cpu', version)
            assert delivered['version'] == version and delivered['seed'] == c['seed'] * 1000 + version * 10
            assert delivered['board_codes'] == source['board_code'].tolist()
            assert delivered['questions'] == questions(source)
            assert delivered['preview'] == preview_batch(source['images']).tolist()
            assert delivered['region_slots'] == region and delivered['precision_slots'] == precision
            assert not set(source['board_code'].tolist()) & set(data['board_code'].tolist())
            region_map, precision_map = MAPS[version]
            for i in range(32):
                # Independently find the object in the delivered preview, then
                # verify explicit action-slot supervision against endpoint rules.
                preview = torch.tensor(delivered['preview'][i])
                location = int(preview[:, int(source['target'][i])].argmax())
                assert region_map[region[i]] == location
                assert precision_map[precision[i]] == int(source['task'][i])
            assert delivered['update']['query_steps'] == c['query_steps']
            assert delivered['update']['loss_after'] < delivered['update']['loss_before']
        for packet_row in report.get('packet_feedback', []):
            version, i = packet_row['version'], packet_row['index']
            source, _, _ = calibration(c['seed'] * 1000 + version * 10, 'cpu', version)
            port = RemappedSpatialPort(source['images'][i], f'calibration-packet:{i}', version,
                                       region_map=MAPS[version][0], precision_map=MAPS[version][1])
            assert packet_row['preview'] == port.preview().tolist()
            packet = port.observe(torch.tensor(packet_row['query']))
            assert packet_row['values'] == packet.values.tolist()
            assert packet_row['source_id'] == packet.source_id and packet_row['version'] == packet.version
            assert packet_row['region'] == list(packet.region) and packet_row['fine'] == packet.fine
            assert packet_row['returned_scalars'] == 16 + packet.returned_scalars
            selected_cell = packet.query_region_map[int(packet.query[:4].argmax())]
            sufficient = selected_cell == int(source['location'][i]) and (packet.fine or source['task'][i] == 0)
            assert packet_row['sufficient'] == bool(sufficient)
            if sufficient:
                values = packet.values
                bit = ((int(values[4, 0, 0] > 0) if packet.fine else int(values[4] > 0))
                       if source['task'][i] == 0 else int(values[5, 0, 0] < 0))
                assert packet_row['feedback_answer'] == ('one' if bit else 'zero')
            else:
                assert 'feedback_answer' not in packet_row
        checkpoints = {}
        for record in report['records']:
            stage, mode, version = record['stage'], record['mode'], record['version']
            cp = torch.load(record['saved_session'], map_location='cpu', weights_only=True)
            checkpoints[mode, stage] = cp
            assert cp['core_sha256'] == report['core_sha256'] and cp['bridge_fingerprint'] == fingerprint
            assert not cp['adapt_query']
            expected_observed = []
            if stage not in ('initial', 'calibrated_v1'):
                for r in report.get('packet_feedback', []):
                    if r['version'] == 1 and r['sufficient']:
                        expected_observed.append({'question': json.dumps(['spatial_signal', r['source_id'], r['question']], ensure_ascii=False),
                                                  'answer': r['feedback_answer'], 'version': 1})
            if stage not in ('initial', 'calibrated_v1', 'after_packets_v1'):
                expected_observed += [{'question': r['question'], 'answer': r['answer'], 'version': 1} for r in rows]
            if stage == 'after_packets_v2':
                for r in report['packet_feedback']:
                    if r['version'] == 2 and r['sufficient']:
                        expected_observed.append({'question': json.dumps(['spatial_signal', r['source_id'], r['question']], ensure_ascii=False),
                                                  'answer': r['feedback_answer'], 'version': 2})
            content_count = 20 * len(expected_observed)
            assert cp['updates'] == record['content_updates'] == content_count
            assert cp['observed'] == expected_observed
            for value in cp['feedback'].values():
                if value.get('modality') == 'spatial_signal':
                    assert value['version'] == cp['source_versions'][value['source_id']]
                    matching = [r for r in report['packet_feedback'] if r['source_id'] == value['source_id']
                                and r['version'] == value['version'] and r['sufficient']]
                    assert len(matching) == 1
                    for key in ('preview', 'values', 'query'):
                        assert value[key].tolist() == matching[0][key]
                    assert value['query_region_map'] == MAPS[value['version']][0]
                    assert value['query_precision_map'] == MAPS[value['version']][1]
                    assert 'hidden' not in value and 'images' not in value
            assert all(int(v['step']) == content_count for v in cp['optimizer']['state'].values())
            if mode == 'learned_query':
                count = 0 if stage == 'initial' else c['query_steps'] * (2 if stage in ('calibrated_v2', 'after_packets_v2') else 1)
                assert cp['query_updates'] == record['query_updates'] == count
                assert all(int(v['step']) == count for v in cp['query_optimizer']['state'].values())
                assert sum(v.numel() for v in cp['query_adapter'].values()) == 42
                assert cp['query_version'] == (0 if stage == 'initial' else 2 if stage in ('calibrated_v2', 'after_packets_v2') else 1)
                if count:
                    delivered = report['calibrations'][cp['query_version'] - 1]
                    assert cp['query_feedback']
                    assert all(v['version'] == cp['query_version'] for v in cp['query_feedback'].values())
                    for v in cp['query_feedback'].values():
                        matches = [i for i, q in enumerate(delivered['questions']) if q == v['question']
                                   and delivered['preview'][i] == v['preview'].tolist()]
                        assert matches
                        assert all(delivered['region_slots'][i] == v['region'] and delivered['precision_slots'][i] == v['precision'] for i in matches)
            spatial = record['probe']['spatial']
            for r in spatial:
                i = r['index']
                assert r['question'] == questions(data)[i]
                assert r['board_code'] == int(data['board_code'][i])
                assert r['target'] == int(data['target'][i]) and r['task'] == int(data['task'][i])
                assert r['location'] == int(data['location'][i])
                y, x = r['location'] // 2 * 4, r['location'] % 2 * 4
                bit = int(data['images'][i, 4, y, x] > 0) if r['task'] == 0 else int(data['images'][i, 5, y, x] < 0)
                assert r['label'] == ('one' if bit else 'zero')
                port = RemappedSpatialPort(data['images'][i], f'query-test:{i}', version,
                                           region_map=MAPS[version][0], precision_map=MAPS[version][1])
                packet = port.observe(torch.tensor(r['query']))
                assert r['selected'] == packet.query_region_map[int(packet.query[:4].argmax())]
                assert r['region'] == list(packet.region) and r['fine'] == packet.fine
                assert r['source_id'] == packet.source_id and r['version'] == packet.version
                assert r['returned_scalars'] == 16 + packet.returned_scalars
                assert r['correct'] == (r['answer'] == r['label'])
                assert r['answer'] == bridge.core.text_tokenizer.decode(r['tokens']).strip()
            metrics = record['probe']['metrics']
            assert metrics['spatial_accuracy'] == sum(r['correct'] for r in spatial) / len(spatial)
            assert metrics['region_accuracy'] == sum(r['selected'] == r['location'] for r in spatial) / len(spatial)
            assert metrics['precision_accuracy'] == sum(int(r['fine']) == r['task'] for r in spatial) / len(spatial)
            assert metrics['mean_returned_scalars'] == sum(r['returned_scalars'] for r in spatial) / len(spatial)
            for variant in ('exact', 'wrapped'):
                text = [r for r in record['probe']['text'] if r['variant'] == variant]
                assert [(r['id'], r['question'], r['label']) for r in text] == [(r['id'], r['question'], r['answer']) for r in rows]
                assert all(r['correct'] == (normalized(r['answer']) == normalized(r['label'])) for r in text)
                assert metrics[f'text_{variant}'] == sum(r['correct'] for r in text) / len(text)
        for stage in {r['stage'] for r in report['records']}:
            a, b = checkpoints['learned_query', stage], checkpoints['fixed_query', stage]
            assert all(torch.equal(v, b['adapter'][k]) for k, v in a['adapter'].items())
        for earlier, later in [('calibrated_v1', 'after_text'), ('after_text', 'rule_changed_before_feedback')]:
            a, b = checkpoints['learned_query', earlier], checkpoints['learned_query', later]
            assert all(torch.equal(v, b['query_adapter'][k]) for k, v in a['query_adapter'].items())
            first = next(r for r in report['records'] if r['mode'] == 'learned_query' and r['stage'] == earlier)
            second = next(r for r in report['records'] if r['mode'] == 'learned_query' and r['stage'] == later)
            assert [r['query'] for r in first['probe']['spatial']] == [r['query'] for r in second['probe']['spatial']]
        for earlier, later in [('initial', 'calibrated_v1'), ('rule_changed_before_feedback', 'calibrated_v2')]:
            a, b = checkpoints['learned_query', earlier], checkpoints['learned_query', later]
            assert all(torch.equal(v, b['adapter'][k]) for k, v in a['adapter'].items())
            assert any(not torch.equal(v, b['query_adapter'][k]) for k, v in a['query_adapter'].items())
        audits.append({'report': str(path), 'stages': len(report['records']),
                       'probe_generations': sum(len(r['probe']['spatial']) + len(r['probe']['text']) for r in report['records']),
                       'test_unique_boards': len(set(data['board_code'].tolist())),
                       'explicit_calibration_labels_verified': True, 'parameter_isolation_verified': True,
                       'all_reloaded_queries_and_text_exact': True})
    args.output.write_text(json.dumps({'passed': True, 'audits': audits,
             'limitation': 'Reconstructs supervised calibration/data/ports and validates checkpoints/reloads. Not full optimizer replay or autonomous discovery evidence.'}, indent=2) + '\n')
    print(args.output.read_text())


if __name__ == '__main__':
    main()
