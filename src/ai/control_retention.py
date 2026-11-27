"""Matched delivered-feedback test of phase-gated recurrent adaptation.

A frozen collector reads packets once before either learner updates. Both arms
learn identical deliveries, versions and numbers of optimizer steps. Evaluation
always reads with each learner's actual query. Synthetic probes are not a
commonsense benchmark; SciQ test labels are explicitly delivered feedback.
"""
import argparse
import json
from pathlib import Path
import random

import torch

from .qa import read_split
from .semantic_observer import device_for
from .spatial_facts import SpatialFactSession
from .spatial_language import questions
from .spatial_observer import SpatialImagePort, scenes, preview_batch
from .train_semantics import digest
from .train_spatial_facts import (load_bridge, feedback_scenes, changed_scenes,
                                  feedback_record, probe)

MODES = ('shared_control', 'protected_control')
STAGES = ('initial', 'warmup', 'after_text', 'after_version2')


def collect(bridge, data, episode, version, seed):
    """Only the frozen collector interacts with these feedback sources."""
    collector = SpatialFactSession(bridge, steps=1, seed=seed)
    deliveries = []
    for i, prompt in enumerate(questions(data)):
        port = SpatialImagePort(data['images'][i], f'matched:{episode}:{i}', version)
        prediction = collector.observe(port, prompt)
        sufficient = (int(prediction.packet.query[:4].argmax()) == int(data['location'][i])
                      and (prediction.packet.fine or data['task'][i] == 0))
        if not sufficient:
            raise ValueError('Frozen collector read is insufficient; no oracle substitution allowed')
        # External verifier decodes only the packet that was actually read.
        values = prediction.packet.values
        if data['task'][i] == 0:
            bit = int(values[4, 0, 0] > 0) if prediction.packet.fine else int(values[4] > 0)
        else:
            bit = int(values[5, 0, 0] < 0)
        answer = 'one' if bit else 'zero'
        deliveries.append((prediction, answer, {'index': i, **feedback_record(prediction), 'feedback_answer': answer}))
    return deliveries


@torch.no_grad()
def diagnostics(session, data, original_rows):
    """Hold fixed one phase at a time; these are inference interventions."""
    base_query, _ = session.bridge.query(preview_batch(data['images']), questions(data))
    interventions = {k: [] for k in ('base_packet_adapted_answer', 'adapted_packet_base_answer')}
    for i, prompt in enumerate(questions(data)):
        preview = SpatialImagePort(data['images'][i], f'diag:{i}').preview()[None]
        actual_query, actual_state = session.control(preview, [prompt])
        _, base_state = session.bridge.query(preview, [prompt])
        for mode in interventions:
            port = SpatialImagePort(data['images'][i], f'diag:{i}')
            if mode == 'base_packet_adapted_answer':
                # Choose frozen-core action, but retain the arm's question state.
                request = base_query[i]
                adapter, state = session.adapter, actual_state
            else:
                request = actual_query[0]
                adapter, state = None, base_state
            packet = port.observe(request)
            text, tokens = session.bridge.answer(packet.values[None], packet.fine, state,
                                                  recurrent_adapter=adapter)
            label = 'one' if data['labels'][i] else 'zero'
            interventions[mode].append({'index': i, 'answer': text, 'tokens': tokens, 'label': label,
                                        'correct': text == label, 'selected': int(request[:4].argmax()),
                                        'fine': packet.fine})
    max_drift = max(abs(x - y) for row, target in zip(original_rows, base_query.tolist(), strict=True)
                    for x, y in zip(row['query'], target, strict=True))
    return {'interventions': interventions,
            'accuracy': {k: sum(r['correct'] for r in rows) / len(rows) for k, rows in interventions.items()},
            'query_max_abs_drift_from_base': max_drift}


def summarize(records):
    summary = {}
    for mode in MODES:
        summary[mode] = {}
        for stage in STAGES:
            subset = [r for r in records if r['mode'] == mode and r['stage'] == stage]
            summary[mode][stage] = {k: sum(r['probe']['metrics'][k] for r in subset) / len(subset)
                                    for k in subset[0]['probe']['metrics']}
            summary[mode][stage].update({k: sum(r['diagnostics']['accuracy'][k] for r in subset) / len(subset)
                                        for k in subset[0]['diagnostics']['accuracy']})
    return summary


def run(args):
    if args.output.exists() or args.sessions.exists():
        raise ValueError('Fresh report and sessions directory required')
    torch.set_num_threads(2)
    device = device_for(args.device)
    bridge = load_bridge(args.core, args.bridge, device)
    frozen = {k: v.clone() for k, v in bridge.state_dict().items()}
    eligible = [r for r in read_split(args.data, 'test') if 0 < len(bridge.ids(' ' + r['answer'])) <= 3]
    selected = random.Random(args.seed).sample(eligible, args.episodes * 8)
    spatial = scenes(args.examples, args.probe_seed, device, 'test')
    args.sessions.mkdir(parents=True)
    records, delivery_log = [], []
    for episode in range(args.episodes):
        text_rows = selected[episode * 8:(episode + 1) * 8]
        data = feedback_scenes(args.seed * 1000 + episode, device)
        assert not set(data['board_code'].tolist()) & set(spatial['board_code'].tolist())
        v1 = collect(bridge, data, episode, 1, args.seed + episode)
        v2 = collect(bridge, changed_scenes(data), episode, 2, args.seed + episode)
        delivery_log.append({'episode': episode, 'spatial_v1': [d[2] for d in v1],
                             'text': [{'id': r['id'], 'question': r['question'], 'answer': r['answer']} for r in text_rows],
                             'spatial_v2': [d[2] for d in v2]})
        for mode in MODES:
            session = SpatialFactSession(bridge, steps=args.steps, lr=.005, seed=args.seed + episode,
                                         replay_capacity=12, adapt_query=mode == 'shared_control')
            def capture(stage):
                path = args.sessions / f'{episode}-{mode}-{stage}.pt'
                session.save(path, digest(args.core))
                measured = probe(session, spatial, text_rows)
                diagnostic = diagnostics(session, spatial, measured['spatial'])
                records.append({'episode': episode, 'mode': mode, 'stage': stage, 'updates': session.updates,
                                'saved_session': str(path), 'probe': measured, 'diagnostics': diagnostic})
                print(json.dumps({'episode': episode, 'mode': mode, 'stage': stage,
                                  **measured['metrics'], **diagnostic['accuracy']}), flush=True)
            capture('initial')
            for prediction, answer, _ in v1:
                session.observe_packet_feedback(prediction, answer)
            capture('warmup')
            for row in text_rows:
                session.observe_feedback(row['question'], row['answer'], 1)
            capture('after_text')
            for prediction, answer, _ in v2:
                session.observe_packet_feedback(prediction, answer)
            capture('after_version2')
            assert session.updates == 16 * args.steps
    assert all(torch.equal(v, bridge.state_dict()[k]) for k, v in frozen.items())
    assert all(p.grad is None for p in bridge.parameters())
    report = {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'summary': summarize(records), 'records': records, 'deliveries': delivery_log,
              'shared_weights_unchanged': True, 'core_sha256': digest(args.core), 'bridge_sha256': digest(args.bridge),
              'feedback_split_sha256': digest(args.data / 'test.jsonl'),
              'limitation': 'Frozen collector supplies identical actual packets to both learners; this is controlled off-policy feedback, not autonomous on-policy collection. Same adapter sizes, initializations, deliveries, replay capacity and step counts, but phase gating changes gradient computation. Fixed synthetic question templates, explicit SciQ test feedback, not commonsense or natural vision. Protected query cannot learn online.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary']), flush=True)


def reload_report(args):
    if args.output.exists():
        raise ValueError('Fresh report required')
    torch.set_num_threads(2)
    report = json.loads(args.report.read_text())
    c = report['config']
    bridge = load_bridge(Path(c['core']), Path(c['bridge']), device_for(args.device))
    spatial = scenes(c['examples'], c['probe_seed'], device_for(args.device), 'test')
    for r in report['records']:
        session = SpatialFactSession.load(bridge, r['saved_session'], report['core_sha256'])
        session.feedback.clear(); session.observed.clear()
        rows = []
        for t in r['probe']['text']:
            if t['variant'] == 'exact':
                rows.append({'id': t['id'], 'question': t['question'], 'answer': t['label']})
        measured = probe(session, spatial, rows)
        assert measured == r['probe'], (r['episode'], r['mode'], r['stage'])
        assert diagnostics(session, spatial, measured['spatial']) == r['diagnostics']
    report['reload'] = {'all_outputs_queries_and_interventions_exact': True,
                        'feedback_and_observed_cleared': True, 'source_report_sha256': digest(args.report)}
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['reload']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('run')
    p.add_argument('--core', type=Path, default=Path('runs/edu-qa/checkpoint.pt'))
    p.add_argument('--bridge', type=Path, default=Path('runs/spatial-language63/checkpoint.pt'))
    p.add_argument('--data', type=Path, default=Path('data/sciq'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sessions', type=Path, required=True)
    p.add_argument('--seed', type=int, default=65)
    p.add_argument('--probe-seed', type=int, default=65002)
    p.add_argument('--episodes', type=int, default=4)
    p.add_argument('--examples', type=int, default=128)
    p.add_argument('--steps', type=int, default=20)
    p = sub.add_parser('reload')
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    for p in sub.choices.values():
        p.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.command == 'run':
        if min(args.episodes, args.examples, args.steps) < 1:
            parser.error('Positive experiment sizes required')
        run(args)
    else:
        reload_report(args)


if __name__ == '__main__':
    main()
