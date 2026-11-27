"""Online endpoint calibration, subsequent text learning and revised action rules."""
import argparse
import json
from pathlib import Path
import random

import torch

from .query_adaptation import QueryAdaptiveSession
from .qa import normalized, read_split
from .semantic_observer import device_for
from .spatial_facts import SpatialFactSession
from .spatial_language import questions
from .spatial_observer import RemappedSpatialPort, scenes, preview_batch
from .train_spatial_facts import load_bridge
from .train_spatial_facts import feedback_record
from .train_semantics import digest

MAPS = {1: ((1, 3, 0, 2), (1, 0)), 2: ((3, 2, 1, 0), (0, 1))}


def calibration(seed, device, version):
    data = scenes(32, seed, device, 'train')
    region_map, precision_map = MAPS[version]
    region = [region_map.index(int(i)) for i in data['location']]
    precision = [precision_map.index(int(i)) for i in data['task']]
    return data, region, precision


@torch.no_grad()
def probe(session, data, text_rows, version):
    region_map, precision_map = MAPS[version]
    spatial = []
    for i, question in enumerate(questions(data)):
        port = RemappedSpatialPort(data['images'][i], f'query-test:{i}', version,
                                   region_map=region_map, precision_map=precision_map)
        prediction = session.observe(port, question)
        packet = prediction.packet
        label = 'one' if data['labels'][i] else 'zero'
        selected = packet.query_region_map[int(packet.query[:4].argmax())]
        spatial.append({'index': i, 'board_code': int(data['board_code'][i]), 'question': question,
                        'target': int(data['target'][i]), 'task': int(data['task'][i]),
                        'location': int(data['location'][i]), 'selected': selected, 'fine': packet.fine,
                        'label': label, 'answer': prediction.answer, 'tokens': list(prediction.tokens),
                        'query': packet.query.tolist(), 'source_id': packet.source_id, 'version': packet.version,
                        'region': list(packet.region), 'returned_scalars': prediction.returned_scalars,
                        'correct': prediction.answer == label})
    text = []
    for row in text_rows:
        for variant in ('exact', 'wrapped'):
            answer = session.generate(row['question'], variant=variant).strip()
            text.append({'id': row['id'], 'question': row['question'], 'label': row['answer'], 'answer': answer,
                         'variant': variant, 'correct': normalized(answer) == normalized(row['answer'])})
    metrics = {'spatial_accuracy': sum(r['correct'] for r in spatial) / len(spatial),
               'region_accuracy': sum(r['selected'] == r['location'] for r in spatial) / len(spatial),
               'precision_accuracy': sum(int(r['fine']) == r['task'] for r in spatial) / len(spatial),
               'mean_returned_scalars': sum(r['returned_scalars'] for r in spatial) / len(spatial)}
    metrics.update({f'text_{v}': sum(r['correct'] for r in text if r['variant'] == v) / len(text_rows)
                    for v in ('exact', 'wrapped')})
    return {'metrics': metrics, 'spatial': spatial, 'text': text}


def run(args):
    if args.output.exists() or args.sessions.exists():
        raise ValueError('Fresh report/sessions required')
    torch.set_num_threads(2)
    device = device_for(args.device)
    bridge = load_bridge(args.core, args.bridge, device)
    before = {k: v.clone() for k, v in bridge.state_dict().items()}
    selected = random.Random(args.seed).sample([r for r in read_split(args.data, 'test')
                 if len(bridge.ids(' ' + r['answer'])) <= 3], 8)
    data = scenes(args.examples, args.seed * 1000 + 2, device, 'test')
    capacity = 12 if args.packet_replay else 8
    session = QueryAdaptiveSession(bridge, steps=20, seed=args.seed, replay_capacity=capacity)
    frozen = SpatialFactSession(bridge, steps=20, seed=args.seed, replay_capacity=capacity, adapt_query=False)
    args.sessions.mkdir(parents=True)
    records, calibrations, packet_feedback = [], [], []
    def capture(stage, version):
        for mode, current in [('learned_query', session), ('fixed_query', frozen)]:
            path = args.sessions / f'{mode}-{stage}.pt'
            current.save(path, digest(args.core))
            measured = probe(current, data, selected, version)
            records.append({'stage': stage, 'mode': mode, 'version': version, 'saved_session': str(path),
                            'content_updates': current.updates, 'query_updates': getattr(current, 'query_updates', 0),
                            'probe': measured})
            print(json.dumps({'stage': stage, 'mode': mode, **measured['metrics']}), flush=True)
    capture('initial', 1)
    for version in (1, 2):
        source, region, precision = calibration(args.seed * 1000 + version * 10, device, version)
        assert not set(source['board_code'].tolist()) & set(data['board_code'].tolist())
        query_before = {k: v.clone() for k, v in session.query_adapter.state_dict().items()}
        update = session.observe_query_feedback(preview_batch(source['images']), questions(source), region, precision,
                                                 version, steps=args.query_steps)
        assert any(not torch.equal(v, session.query_adapter.state_dict()[k]) for k, v in query_before.items())
        calibrations.append({'version': version, 'seed': args.seed * 1000 + version * 10,
                             'board_codes': source['board_code'].tolist(), 'questions': questions(source),
                             'preview': preview_batch(source['images']).tolist(), 'region_slots': region,
                             'precision_slots': precision, 'update': update})
        capture('calibrated_v1' if version == 1 else 'calibrated_v2', version)
        if args.packet_replay:
            region_map, precision_map = MAPS[version]
            deliveries = []
            # Collect all four packets before content updates. Both arms receive
            # identical deliveries, selected by the calibrated learner.
            for i, question in enumerate(questions(source)[:4]):
                port = RemappedSpatialPort(source['images'][i], f'calibration-packet:{i}', version,
                                           region_map=region_map, precision_map=precision_map)
                prediction = session.observe(port, question)
                # The learner's read already invalidates obsolete source replay.
                # Apply the same metadata event to the off-policy control before
                # either arm starts its feedback updates.
                frozen.invalidate_source(prediction.packet.source_id, prediction.packet.version)
                selected_cell = region_map[int(prediction.packet.query[:4].argmax())]
                sufficient = selected_cell == int(source['location'][i]) and (prediction.packet.fine or source['task'][i] == 0)
                logged = {'version': version, 'index': i, 'sufficient': bool(sufficient), **feedback_record(prediction)}
                if sufficient:
                    answer = 'one' if source['labels'][i] else 'zero'
                    logged['feedback_answer'] = answer
                    deliveries.append((prediction, answer))
                packet_feedback.append(logged)
            for prediction, answer in deliveries:
                session.observe_packet_feedback(prediction, answer)
                frozen.observe_packet_feedback(prediction, answer)
                assert all(torch.equal(v, frozen.adapter.state_dict()[k])
                           for k, v in session.adapter.state_dict().items())
            capture(f'after_packets_v{version}', version)
        if version == 1:
            policy = {k: v.clone() for k, v in session.query_adapter.state_dict().items()}
            for row in selected:
                session.observe_feedback(row['question'], row['answer'], 1)
                frozen.observe_feedback(row['question'], row['answer'], 1)
            assert all(torch.equal(v, session.query_adapter.state_dict()[k]) for k, v in policy.items())
            assert all(torch.equal(v, frozen.adapter.state_dict()[k]) for k, v in session.adapter.state_dict().items())
            capture('after_text', 1)
            capture('rule_changed_before_feedback', 2)
    assert all(torch.equal(v, bridge.state_dict()[k]) for k, v in before.items())
    assert all(p.grad is None for p in bridge.parameters())
    report = {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'records': records, 'calibrations': calibrations, 'packet_feedback': packet_feedback,
              'core_sha256': digest(args.core), 'bridge_sha256': digest(args.bridge),
              'text_split_sha256': digest(args.data / 'test.jsonl'), 'shared_weights_unchanged': True,
              'limitation': 'Explicit supervised action-slot calibration from known endpoint maps and synthetic source locations; no autonomous discovery. One active endpoint convention per session; revision supersedes prior query rules. Query adapter is a linear residual over six pretrained query scores, not new perception or language reasoning. Text test answers are delivered feedback, not commonsense evidence. Fixed-query baseline receives no policy updates; extra 42 parameters and calibration compute.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


def reload_report(args):
    if args.output.exists():
        raise ValueError('Fresh output required')
    torch.set_num_threads(2)
    report = json.loads(args.report.read_text());c=report['config']
    bridge = load_bridge(Path(c['core']), Path(c['bridge']), device_for(args.device))
    data = scenes(c['examples'], c['seed'] * 1000 + 2, device_for(args.device), 'test')
    for record in report['records']:
        cls = QueryAdaptiveSession if record['mode'] == 'learned_query' else SpatialFactSession
        session = cls.load(bridge, record['saved_session'], report['core_sha256'])
        session.feedback.clear(); session.observed.clear()
        if isinstance(session, QueryAdaptiveSession):
            session.query_feedback.clear()
        rows = [{'id': r['id'], 'question': r['question'], 'answer': r['label']}
                for r in record['probe']['text'] if r['variant'] == 'exact']
        assert probe(session, data, rows, record['version']) == record['probe']
    report['reload'] = {'all_queries_and_text_exact': True, 'content_and_query_feedback_cleared': True,
                        'source_report_sha256': digest(args.report)}
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['reload']), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('run')
    q.add_argument('--core', type=Path, default=Path('runs/edu-qa/checkpoint.pt'))
    q.add_argument('--bridge', type=Path, default=Path('runs/spatial-language63/checkpoint.pt'))
    q.add_argument('--data', type=Path, default=Path('data/sciq'))
    q.add_argument('--seed', type=int, default=67)
    q.add_argument('--examples', type=int, default=256)
    q.add_argument('--query-steps', type=int, default=200)
    q.add_argument('--packet-replay', action='store_true', help='Replay up to four actually verified packets per revision')
    q.add_argument('--sessions', type=Path, required=True)
    q.add_argument('--output', type=Path, required=True)
    q = sub.add_parser('reload')
    q.add_argument('--report', type=Path, required=True)
    q.add_argument('--output', type=Path, required=True)
    for q in sub.choices.values():
        q.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.command == 'run':
        if min(args.examples, args.query_steps) < 1:
            p.error('Positive sizes required')
        run(args)
    else:
        reload_report(args)


if __name__ == '__main__':
    main()
