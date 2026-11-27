"""Contextual-bandit observation experiment: verifier success minus read cost.

The environment sees endpoint conventions; policy receives identifier preview,
question, and scalar rewards from actual reads. No correct slot labels.
"""
import argparse
import json
from pathlib import Path

import torch

from .bandit_query import BanditQuerySession
from .semantic_observer import device_for
from .spatial_language import questions
from .spatial_observer import RemappedSpatialPort, scenes, preview_batch
from .train_query_adaptation import MAPS
from .train_spatial_facts import load_bridge
from .train_semantics import digest


def verify(packet, target, task, cost_weight):
    """Environment feedback uses ONLY delivered packet, target and task.

    Identifier is in packet channels 0:4. Detail requires a fine packet; no
    unobserved cell, true location, source map or answer bit enters reward.
    """
    identifiers = packet.values[:4].mean((1, 2)) if packet.fine else packet.values[:4]
    sufficient = int(identifiers.argmax()) == target and (packet.fine or task == 0)
    cost = 16 + packet.returned_scalars
    return float(sufficient) - cost_weight * cost / 112, bool(sufficient), cost


@torch.no_grad()
def evaluate(session, data, version):
    records = []
    region_map, precision_map = MAPS[version]
    for i, prompt in enumerate(questions(data)):
        preview = preview_batch(data['images'][i:i+1])
        query, state = session.control(preview, [prompt])
        request = query[0]
        for mode in ('learned', 'fixed_fine', 'wrong_region', 'blank'):
            actual = request.clone()
            if mode == 'fixed_fine':
                slot = precision_map.index(1)
                actual[4:] = torch.nn.functional.one_hot(torch.tensor(slot, device=session.device), 2).float()
            elif mode == 'wrong_region':
                cell = region_map[int(actual[:4].argmax())]
                slot = region_map.index((cell + 1) % 4)
                actual[:4] = torch.nn.functional.one_hot(torch.tensor(slot, device=session.device), 4).float()
            source = RemappedSpatialPort(data['images'][i], f'{version}:probe:{i}', version,
                                         region_map=region_map, precision_map=precision_map)
            source.preview()
            packet = source.observe(actual)
            values = packet.values if mode != 'blank' else torch.zeros_like(packet.values)
            answer, tokens = session.bridge.answer(values[None], packet.fine, state, recurrent_adapter=session.adapter)
            label = 'one' if data['labels'][i] else 'zero'
            _, sufficient, cost = verify(packet, int(data['target'][i]), int(data['task'][i]), 0.)
            records.append({'index': i, 'mode': mode, 'board_code': int(data['board_code'][i]),
                            'target': int(data['target'][i]), 'task': int(data['task'][i]),
                            'location': int(data['location'][i]), 'selected': region_map[int(actual[:4].argmax())],
                            'query': actual.tolist(), 'fine': packet.fine, 'sufficient': sufficient,
                            'returned_scalars': cost, 'region': list(packet.region), 'version': version,
                            'answer': answer, 'tokens': tokens, 'label': label})
    metrics = {}
    for mode in ('learned', 'fixed_fine', 'wrong_region', 'blank'):
        rows = [r for r in records if r['mode'] == mode]
        metrics[mode] = {'accuracy': sum(r['answer'] == r['label'] for r in rows) / len(rows),
                         'region_accuracy': sum(r['selected'] == r['location'] for r in rows) / len(rows),
                         'sufficiency': sum(r['sufficient'] for r in rows) / len(rows),
                         'fine_rate': sum(r['fine'] for r in rows) / len(rows),
                         'mean_returned_scalars': sum(r['returned_scalars'] for r in rows) / len(rows),
                         'by_task': {str(t): {'examples': len(group := [r for r in rows if r['task'] == t]),
                                             'accuracy': sum(r['answer'] == r['label'] for r in group) / max(1, len(group)),
                                             'fine_rate': sum(r['fine'] for r in group) / max(1, len(group))}
                                     for t in (0, 1)}}
    return {'metrics': metrics, 'records': records}


def train(args):
    if args.output.exists() or args.sessions.exists():
        raise ValueError('Fresh report/sessions required')
    torch.set_num_threads(2)
    device = device_for(args.device)
    bridge = load_bridge(args.core, args.bridge, device)
    session = BanditQuerySession(bridge, seed=args.seed, query_lr=.02)
    frozen = {k: v.clone() for k, v in bridge.state_dict().items()}
    content = {k: v.clone() for k, v in session.adapter.state_dict().items()}
    args.sessions.mkdir(parents=True)
    test = scenes(args.examples, args.seed * 1000 + 3, device, 'test')
    stages, training = [], []
    def capture(stage, version):
        path = args.sessions / f'{stage}.pt'
        session.save(path, digest(args.core))
        measurement = evaluate(session, test, version)
        stages.append({'stage': stage, 'version': version, 'saved_session': str(path), 'evaluation': measurement})
        print(json.dumps({'stage': stage, 'metrics': measurement['metrics']}), flush=True)
    session.set_query_version(1)
    capture('initial', 1)
    for version in (1, 2):
        session.set_query_version(version)
        if version == 2:
            capture('changed_before_feedback', 2)
        for step in range(args.steps):
            seed = args.seed * 1000000 + version * 10000 + step
            data = scenes(args.batch, seed, 'cpu', 'train')
            with torch.no_grad():
                trial = session.sample_query(preview_batch(data['images']).to(device), questions(data),
                                               temperature=3., epsilon=.2)
            requests = trial.requests().cpu()
            rewards, observations = [], []
            for i in range(args.batch):
                port = RemappedSpatialPort(data['images'][i], f'{version}:{step}:{i}', version,
                                            region_map=MAPS[version][0], precision_map=MAPS[version][1])
                port.preview()
                packet = port.observe(requests[i])
                reward, success, cost = verify(packet, int(data['target'][i]), int(data['task'][i]), args.cost_weight)
                rewards.append(reward)
                observations.append({'sufficient': success, 'returned_scalars': cost,
                                     'fine': packet.fine, 'region': list(packet.region), 'values': packet.values.tolist()})
            result = session.observe_rewards(trial, rewards)
            training.append({'version': version, 'step': step + 1, 'scene_seed': seed,
                             'board_codes': data['board_code'].tolist(), 'slots': trial.slots.tolist(),
                             'base': trial.base.tolist(), 'probabilities': [p.tolist() for p in trial.probabilities],
                             'rewards': rewards, 'observations': observations, 'update': result})
            if step == 0 or (step + 1) % 100 == 0:
                print(json.dumps({'version': version, 'step': step + 1, **result}), flush=True)
        capture(f'learned_v{version}', version)
    assert all(torch.equal(v, bridge.state_dict()[k]) for k, v in frozen.items())
    assert all(torch.equal(v, session.adapter.state_dict()[k]) for k, v in content.items())
    assert all(p.grad is None for p in bridge.parameters())
    assert session.updates == 0 and not session.observed and not session.query_feedback
    report = {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'stages': stages, 'training': training, 'core_sha256': digest(args.core), 'bridge_sha256': digest(args.bridge),
              'language_and_content_unchanged': True,
              'limitation': 'External evidence-sufficiency verifier and returned-scalar cost; no action labels, but still supervised scalar reward. Linear remapping of pretrained synthetic queries, one active endpoint convention, fixed templates. No commonsense, natural vision, simultaneous multiport routing or end-to-end RL language training evidence.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, separators=(',', ':')) + '\n')


def reload_report(args):
    if args.output.exists():
        raise ValueError('Fresh report required')
    torch.set_num_threads(2)
    report = json.loads(args.report.read_text()); c = report['config']
    bridge = load_bridge(Path(c['core']), Path(c['bridge']), device_for(args.device))
    data = scenes(c['examples'], c['seed'] * 1000 + 3, device_for(args.device), 'test')
    for stage in report['stages']:
        session = BanditQuerySession.load(bridge, stage['saved_session'], report['core_sha256'])
        session.feedback.clear(); session.observed.clear(); session.query_feedback.clear()
        assert evaluate(session, data, stage['version']) == stage['evaluation']
    # The training trajectory is already in the source report; avoid duplicating it.
    result = {'source_report_sha256': digest(args.report), 'all_outputs_and_queries_exact': True,
              'feedback_cleared': True, 'stages': report['stages']}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'stages'}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    p.add_argument('--core', type=Path, default=Path('runs/edu-qa/checkpoint.pt'))
    p.add_argument('--bridge', type=Path, default=Path('runs/spatial-language63/checkpoint.pt'))
    p.add_argument('--seed', type=int, default=69)
    p.add_argument('--cost-weight', type=float, default=.15)
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--examples', type=int, default=256)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sessions', type=Path, required=True)
    p = sub.add_parser('reload')
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    for p in sub.choices.values():
        p.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.command == 'train':
        if min(args.steps, args.examples) < 1 or args.batch < 2 or args.cost_weight < 0:
            parser.error('Positive steps/examples, batch >= 2 and nonnegative cost required')
        train(args)
    else:
        reload_report(args)


if __name__ == '__main__':
    main()
