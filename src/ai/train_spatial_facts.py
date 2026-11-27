"""Cross-input online-learning experiment with one shared recurrent adapter.

Explicit SciQ feedback is an adaptation target, not a commonsense benchmark.
Both replay arms receive identical warmup, text and changed-source feedback.
"""
import argparse
import json
from pathlib import Path
import random

import torch

from .generate import load_core
from .qa import normalized, read_split
from .semantic_observer import device_for
from .spatial_facts import SpatialFactSession
from .spatial_language import SpatialLanguageBridge, questions
from .spatial_observer import SpatialImagePort, scenes
from .train_semantics import digest


def load_bridge(core_path, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint['task'] != 'spatial_language_bridge' or digest(core_path) != checkpoint['core_sha256']:
        raise ValueError('Wrong bridge/core provenance')
    bridge = SpatialLanguageBridge(load_core(core_path, device)).to(device).eval()
    bridge.restore(checkpoint['connectors'])
    return bridge.requires_grad_(False)


def feedback_scenes(seed, device):
    data = scenes(4, seed, device, 'train')
    # Fixed two coarse/two detail questions; derive labels directly from signal.
    data['task'] = torch.arange(4, device=device) % 2
    for i in range(4):
        y, x = int(data['location'][i]) // 2 * 4, int(data['location'][i]) % 2 * 4
        data['labels'][i] = int(data['images'][i, 4, y, x] > 0) if i % 2 == 0 else int(data['images'][i, 5, y, x] < 0)
    return data


def changed_scenes(original):
    data = {k: v.clone() for k, v in original.items()}
    for i in range(4):
        y, x = int(data['location'][i]) // 2 * 4, int(data['location'][i]) % 2 * 4
        channel = 4 + int(data['task'][i])
        data['images'][i, channel, y:y + 4, x:x + 4] *= -1
        data['labels'][i] = 1 - data['labels'][i]
    # board_code remains the original source's identity code, not a hash of v2.
    return data


def feedback_record(prediction):
    packet = prediction.packet
    return {'question': prediction.question, 'preview': prediction.preview.tolist(),
            'query': packet.query.tolist(), 'values': packet.values.tolist(), 'fine': packet.fine,
            'region': list(packet.region), 'source_id': packet.source_id, 'version': packet.version,
            'answer_before': prediction.answer, 'tokens_before': list(prediction.tokens),
            'returned_scalars': prediction.returned_scalars}


def deliver_spatial(session, data, episode, version):
    deliveries = []
    for index, prompt in enumerate(questions(data)):
        source = SpatialImagePort(data['images'][index], f'feedback:{episode}:{index}', version)
        prediction = session.observe(source, prompt)
        row = {'index': index, **feedback_record(prediction)}
        # The external verifier can supervise only if the actual packet covers
        # the requested object and sufficient detail. Never substitute an oracle crop.
        selected = int(prediction.packet.query[:4].argmax())
        sufficient = selected == int(data['location'][index]) and (prediction.packet.fine or data['task'][index] == 0)
        row['feedback_delivered'] = bool(sufficient)
        if sufficient:
            row['feedback_answer'] = 'one' if data['labels'][index] else 'zero'
            row['update'] = session.observe_packet_feedback(prediction, row['feedback_answer'])
        deliveries.append(row)
    return deliveries


@torch.no_grad()
def probe(session, spatial, text_rows):
    text = []
    for row in text_rows:
        for variant in ('exact', 'wrapped'):
            answer = session.generate(row['question'], variant=variant).strip()
            text.append({'id': row['id'], 'question': row['question'], 'label': row['answer'],
                         'variant': variant, 'answer': answer,
                         'correct': normalized(answer) == normalized(row['answer'])})
    spatial_rows = []
    for index, prompt in enumerate(questions(spatial)):
        prediction = session.observe(SpatialImagePort(spatial['images'][index], f'probe:{index}'), prompt)
        label = 'one' if spatial['labels'][index] else 'zero'
        packet = prediction.packet
        spatial_rows.append({'index': index, 'board_code': int(spatial['board_code'][index]),
                             'question': prompt, 'label': label, 'answer': prediction.answer,
                             'tokens': list(prediction.tokens), 'correct': prediction.answer == label,
                             'location': int(spatial['location'][index]), 'selected': int(packet.query[:4].argmax()),
                             'task': int(spatial['task'][index]), 'fine': packet.fine,
                             'query': packet.query.tolist(), 'returned_scalars': prediction.returned_scalars,
                             'source_id': packet.source_id, 'version': packet.version, 'region': list(packet.region)})
    metrics = {f'text_{variant}': sum(r['correct'] for r in text if r['variant'] == variant) / len(text_rows)
               for variant in ('exact', 'wrapped')}
    metrics.update(spatial_accuracy=sum(r['correct'] for r in spatial_rows) / len(spatial_rows),
                   location_accuracy=sum(r['selected'] == r['location'] for r in spatial_rows) / len(spatial_rows),
                   precision_accuracy=sum(int(r['fine']) == r['task'] for r in spatial_rows) / len(spatial_rows),
                   mean_returned_scalars=sum(r['returned_scalars'] for r in spatial_rows) / len(spatial_rows))
    return {'metrics': metrics, 'text': text, 'spatial': spatial_rows}


def summarize(records):
    summary = {}
    for mode in ('text_replay', 'mixed_replay'):
        summary[mode] = {}
        for stage in ('initial', 'warmup', 'after_text', 'after_version2'):
            rows = [r['probe']['metrics'] for r in records if r['mode'] == mode and r['stage'] == stage]
            summary[mode][stage] = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    return summary


def run(args):
    if args.output.exists() or args.sessions.exists():
        raise ValueError('Fresh report and session directory required')
    torch.set_num_threads(2)
    device = device_for(args.device)
    bridge = load_bridge(args.core, args.bridge, device)
    frozen = {k: v.clone() for k, v in bridge.state_dict().items()}
    eligible = [r for r in read_split(args.data, args.split)
                if len(bridge.ids(' ' + r['answer'])) <= 3 and r['answer'].strip()]
    selected = random.Random(args.seed).sample(eligible, args.facts * args.episodes)
    spatial = scenes(args.examples, args.probe_seed, device, 'test')
    args.sessions.mkdir(parents=True)
    records, deliveries = [], []
    for episode in range(args.episodes):
        rows = selected[episode * args.facts:(episode + 1) * args.facts]
        feedback_data = feedback_scenes(args.seed * 1000 + episode, device)
        assert not set(feedback_data['board_code'].tolist()) & set(spatial['board_code'].tolist())
        for mode in ('text_replay', 'mixed_replay'):
            session = SpatialFactSession(bridge, rank=32, steps=args.steps, lr=args.lr,
                                         seed=args.seed + episode, replay_capacity=args.facts + 4,
                                         query_weight=args.query_weight)
            def capture(stage):
                path = args.sessions / f'{episode}-{mode}-{stage}.pt'
                session.save(path, digest(args.core))
                result = probe(session, spatial, rows)
                records.append({'episode': episode, 'mode': mode, 'stage': stage, 'updates': session.updates,
                                'saved_session': str(path), 'probe': result})
                print(json.dumps({'episode': episode, 'mode': mode, 'stage': stage, **result['metrics']}), flush=True)
            capture('initial')
            warmup = deliver_spatial(session, feedback_data, episode, 1)
            deliveries.append({'episode': episode, 'mode': mode, 'kind': 'spatial_v1', 'rows': warmup})
            if mode == 'text_replay':
                session.feedback.clear()  # Discard packet replay; preserve learned adapter/optimizer.
            capture('warmup')
            text_deliveries = []
            for row in rows:
                update = session.observe_feedback(row['question'], row['answer'], version=1)
                text_deliveries.append({'id': row['id'], 'question': row['question'], 'answer': row['answer'], 'update': update})
            deliveries.append({'episode': episode, 'mode': mode, 'kind': 'text', 'rows': text_deliveries})
            capture('after_text')
            updates = deliver_spatial(session, changed_scenes(feedback_data), episode, 2)
            deliveries.append({'episode': episode, 'mode': mode, 'kind': 'spatial_v2', 'rows': updates})
            capture('after_version2')
    assert all(torch.equal(v, bridge.state_dict()[k]) for k, v in frozen.items())
    assert all(p.grad is None for p in bridge.parameters())
    report = {'summary': summarize(records), 'records': records, 'deliveries': deliveries,
              'shared_weights_unchanged': True, 'core_sha256': digest(args.core), 'bridge_sha256': digest(args.bridge),
              'feedback_split_sha256': digest(args.data / f'{args.split}.jsonl'),
              'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'limitation': 'Explicit SciQ test feedback and synthetic packet feedback, not a commonsense benchmark. Same gradient-step budget when all packets verified; mixed replay has additional gradient content/compute/storage. Connectors/core frozen. Fixed templates and one bridge checkpoint. Version2 flips the target signal; feedback withheld if selected packet is insufficient. No learned eviction or natural vision.'}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary']), flush=True)


def reload_report(args):
    if args.output.exists():
        raise ValueError('Fresh reload output required')
    torch.set_num_threads(2)
    report = json.loads(args.report.read_text())
    config = report['config']
    device = device_for(args.device)
    bridge = load_bridge(Path(config['core']), Path(config['bridge']), device)
    spatial = scenes(config['examples'], config['probe_seed'], device, 'test')
    for record in report['records']:
        session = SpatialFactSession.load(bridge, record['saved_session'], report['core_sha256'])
        # Inference uses adapter weights and actual selected input, not replay labels.
        session.feedback.clear(); session.observed.clear()
        by_question = {}
        for row in record['probe']['text']:
            by_question[row['question']] = {'id': row['id'], 'question': row['question'], 'answer': row['label']}
        regenerated = probe(session, spatial, list(by_question.values()))
        assert regenerated == record['probe'], (record['episode'], record['mode'], record['stage'])
        record['probe'] = regenerated
    report['reload'] = {'original_report_sha256': digest(args.report), 'replay_and_observed_cleared': True,
                        'all_queries_text_and_metrics_exact': True}
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['reload']), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('run')
    t.add_argument('--core', type=Path, default=Path('runs/edu-qa/checkpoint.pt'))
    t.add_argument('--bridge', type=Path, default=Path('runs/spatial-language63/checkpoint.pt'))
    t.add_argument('--data', type=Path, default=Path('data/sciq'))
    t.add_argument('--split', default='test', choices=['train', 'development', 'test'])
    t.add_argument('--output', type=Path, required=True)
    t.add_argument('--sessions', type=Path, required=True)
    t.add_argument('--episodes', type=int, default=4)
    t.add_argument('--facts', type=int, default=8)
    t.add_argument('--examples', type=int, default=128)
    t.add_argument('--steps', type=int, default=20)
    t.add_argument('--lr', type=float, default=.005)
    t.add_argument('--query-weight', type=float, default=0.)
    t.add_argument('--seed', type=int, default=65)
    t.add_argument('--probe-seed', type=int, default=65002)
    t = sub.add_parser('reload')
    t.add_argument('--report', type=Path, required=True)
    t.add_argument('--output', type=Path, required=True)
    for t in sub.choices.values():
        t.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.command == 'run':
        if min(args.episodes, args.facts, args.examples, args.steps, args.lr) <= 0 or args.query_weight < 0:
            p.error('Positive experiment settings required')
        run(args)
    else:
        reload_report(args)


if __name__ == '__main__':
    main()
