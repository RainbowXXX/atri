"""Reward-learned queries plus online content learning and real packet replay.

PIQA labels are scoring only. SciQ test labels are explicitly delivered feedback,
not held-out commonsense evidence. Query and content updates remain separate.
"""
import argparse
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from .bandit_query import BanditQuerySession
from .qa import normalized, read_split
from .semantic_observer import device_for
from .spatial_language import questions
from .spatial_observer import RemappedSpatialPort, scenes, preview_batch
from .train_bandit_query import verify
from .train_query_adaptation import MAPS, probe
from .train_semantics import digest
from .train_spatial_facts import load_bridge, feedback_scenes, feedback_record

MODES = ('text_replay', 'packet_replay')
STAGES = ('initial', 'warmup', 'after_text', 'after_reward_refresh')


@torch.no_grad()
def commonsense(session, rows):
    records = []
    for row in rows:
        prefix = session.tokenizer.encode(row['ctx']).ids
        values = []
        for ending in row['endings']:
            suffix = session.tokenizer.encode(' ' + ending).ids
            inputs = torch.tensor([(prefix + suffix)[:-1]], device=session.device)
            hidden, _ = session.hidden_advance(inputs)
            logits = session.core.head(hidden[:, len(prefix)-1:])
            loss = F.cross_entropy(logits.flatten(0, 1), torch.tensor(suffix, device=session.device), reduction='sum')
            values.append({'sum': -float(loss), 'token': -float(loss) / len(suffix),
                           'byte': -float(loss) / len((' ' + ending).encode())})
        predictions = {k: max(range(2), key=lambda i: values[i][k]) for k in ('sum', 'token', 'byte')}
        records.append({'ind': row['ind'], 'label': row['label'], 'scores': values, 'predictions': predictions})
    return {'metrics': {k: sum(r['predictions'][k] == r['label'] for r in records) / len(records)
                        for k in ('sum', 'token', 'byte')}, 'records': records}


def refresh(session, seed, steps):
    trajectory = []
    for step in range(steps):
        data = scenes(32, seed + step, 'cpu', 'train')
        trial = session.sample_query(preview_batch(data['images']).to(session.device), questions(data))
        requests = trial.requests().cpu()
        rewards, packets = [], []
        for i in range(32):
            port = RemappedSpatialPort(data['images'][i], f'refresh:{step}:{i}', 1,
                                       region_map=MAPS[1][0], precision_map=MAPS[1][1])
            port.preview(); packet = port.observe(requests[i])
            reward, sufficient, cost = verify(packet, int(data['target'][i]), int(data['task'][i]), .15)
            rewards.append(reward)
            packets.append({'values': packet.values.tolist(), 'region': list(packet.region),
                            'fine': packet.fine, 'sufficient': sufficient, 'returned_scalars': cost})
        update = session.observe_rewards(trial, rewards)
        trajectory.append({'seed': seed + step, 'slots': trial.slots.tolist(), 'rewards': rewards,
                           'probabilities': [p.tolist() for p in trial.probabilities], 'base': trial.base.tolist(),
                           'packets': packets, 'update': update})
    return trajectory


def summarize(records):
    result = {}
    for mode in MODES:
        result[mode] = {}
        for stage in STAGES:
            subset = [r for r in records if r['mode'] == mode and r['stage'] == stage]
            result[mode][stage] = {k: sum(r['probe']['metrics'][k] for r in subset) / len(subset)
                                   for k in subset[0]['probe']['metrics']}
            result[mode][stage]['piqa'] = {k: sum(r['commonsense']['metrics'][k] for r in subset) / len(subset)
                                          for k in ('sum', 'token', 'byte')}
    return result


def run(args):
    if args.output.exists() or args.sessions.exists():
        raise ValueError('Fresh report and session directory required')
    torch.set_num_threads(2)
    device = device_for(args.device)
    bridge = load_bridge(args.core, args.bridge, device)
    frozen = {k: v.clone() for k, v in bridge.state_dict().items()}
    source = torch.load(args.policy, map_location=device, weights_only=True)
    if source['query_version'] != 1 or source['query_updates'] != 600 or source['updates'] != 0:
        raise ValueError('Expected the reward-only v1 checkpoint before any content updates')
    eligible = [r for r in read_split(args.data, 'test') if len(bridge.ids(' ' + r['answer'])) <= 3]
    selected = random.Random(args.seed).sample(eligible, args.episodes * 8)
    piqa = random.Random(71000).sample([json.loads(s) for s in args.piqa.read_text().splitlines()], args.piqa_examples)
    test = scenes(args.examples, args.seed * 1000 + 3, device, 'test')
    args.sessions.mkdir(parents=True)
    records, deliveries, refreshes = [], [], []
    for episode in range(args.episodes):
        rows = selected[episode*8:(episode+1)*8]
        data = feedback_scenes(args.seed * 1000 + episode, device)
        assert not set(data['board_code'].tolist()) & set(test['board_code'].tolist())
        collector = BanditQuerySession.load(bridge, args.policy, digest(args.core))
        collected, logged = [], []
        # One fixed collection before either arm updates, using learned policy.
        for i, prompt in enumerate(questions(data)):
            port = RemappedSpatialPort(data['images'][i], f'retention:{episode}:{i}', 1,
                                       region_map=MAPS[1][0], precision_map=MAPS[1][1])
            prediction = collector.observe(port, prompt)
            _, enough, _ = verify(prediction.packet, int(data['target'][i]), int(data['task'][i]), 0.)
            record = {'index': i, 'sufficient': enough, **feedback_record(prediction)}
            if enough:
                values = prediction.packet.values
                bit = ((int(values[4,0,0] > 0) if prediction.packet.fine else int(values[4] > 0))
                       if data['task'][i] == 0 else int(values[5,0,0] < 0))
                answer = 'one' if bit else 'zero'
                record['feedback_answer'] = answer
                collected.append((prediction, answer))
            logged.append(record)
        deliveries.append({'episode': episode, 'spatial': logged,
                           'text': [{'id': r['id'], 'question': r['question'], 'answer': r['answer']} for r in rows]})
        mode_sessions = {}
        for mode in MODES:
            session = BanditQuerySession.load(bridge, args.policy, digest(args.core))
            session.replay_capacity = 12
            def capture(stage):
                path = args.sessions / f'{episode}-{mode}-{stage}.pt'
                session.save(path, digest(args.core))
                measured = probe(session, test, rows, 1)
                scored = commonsense(session, piqa)
                records.append({'episode': episode, 'mode': mode, 'stage': stage, 'saved_session': str(path),
                                'content_updates': session.updates, 'query_updates': session.query_updates,
                                'probe': measured, 'commonsense': scored})
                print(json.dumps({'episode': episode, 'mode': mode, 'stage': stage,
                                  **measured['metrics'], 'piqa': scored['metrics']}), flush=True)
            capture('initial')
            for prediction, answer in collected:
                session.observe_packet_feedback(prediction, answer)
            if mode == 'text_replay':
                session.feedback.clear()
            capture('warmup')
            for row in rows:
                session.observe_feedback(row['question'], row['answer'], 1)
            assert all(torch.equal(v, source['query_adapter'][k]) for k, v in session.query_adapter.state_dict().items())
            assert session.query_updates == 600
            capture('after_text')
            content = {k: v.clone() for k, v in session.adapter.state_dict().items()}
            trajectory = refresh(session, args.seed * 100000 + episode * 1000, args.refresh_steps)
            refreshes.append({'episode': episode, 'mode': mode, 'trajectory': trajectory})
            assert all(torch.equal(v, session.adapter.state_dict()[k]) for k, v in content.items())
            capture('after_reward_refresh')
            mode_sessions[mode] = session
        a, b = [mode_sessions[mode] for mode in MODES]
        assert all(torch.equal(v, b.query_adapter.state_dict()[k]) for k, v in a.query_adapter.state_dict().items())
    assert all(torch.equal(v, bridge.state_dict()[k]) for k, v in frozen.items())
    assert all(p.grad is None for p in bridge.parameters())
    report = {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'records': records, 'deliveries': deliveries, 'refreshes': refreshes,
              'summary': summarize(records), 'core_sha256': digest(args.core), 'bridge_sha256': digest(args.bridge),
              'policy_sha256': digest(args.policy), 'text_split_sha256': digest(args.data / 'test.jsonl'),
              'piqa_sha256': digest(args.piqa), 'piqa_indices': [r['ind'] for r in piqa], 'shared_weights_unchanged': True,
              'limitation': 'Reward-learned synthetic queries, explicit SciQ test feedback, old PIQA validation sample for scoring only. Replay arms have equal content step counts but different stored packets and gradient content/compute; no equal-replay-volume control. Same pretrained query policy across episodes. No natural vision, query semantics transfer or reliable commonsense claim.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, separators=(',', ':')) + '\n')
    print(json.dumps(report['summary']), flush=True)


def reload_report(args):
    if args.output.exists():
        raise ValueError('Fresh reload report required')
    torch.set_num_threads(2)
    r = json.loads(args.report.read_text()); c = r['config']
    bridge = load_bridge(Path(c['core']), Path(c['bridge']), device_for(args.device))
    test = scenes(c['examples'], c['seed'] * 1000 + 3, device_for(args.device), 'test')
    all_piqa = {row['ind']: row for row in (json.loads(s) for s in Path(c['piqa']).read_text().splitlines())}
    piqa = [all_piqa[i] for i in r['piqa_indices']]
    for record in r['records']:
        session = BanditQuerySession.load(bridge, record['saved_session'], r['core_sha256'])
        session.feedback.clear(); session.observed.clear(); session.query_feedback.clear()
        rows = [dict(id=x['id'], question=x['question'], answer=x['label']) for x in record['probe']['text'] if x['variant']=='exact']
        assert probe(session, test, rows, 1) == record['probe']
        assert commonsense(session, piqa) == record['commonsense']
    result = {'source_report_sha256': digest(args.report), 'all_queries_and_generations_exact': True,
              'piqa_scores_exact': True, 'feedback_cleared': True,
              'records': r['records'], 'summary': r['summary']}
    args.output.write_text(json.dumps(result, separators=(',', ':')) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('records', 'summary')}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('run')
    q.add_argument('--core', type=Path, default=Path('runs/edu-qa/checkpoint.pt'))
    q.add_argument('--bridge', type=Path, default=Path('runs/spatial-language63/checkpoint.pt'))
    q.add_argument('--policy', type=Path, default=Path('runs/bandit-query69/learned_v1.pt'))
    q.add_argument('--data', type=Path, default=Path('data/sciq'))
    q.add_argument('--piqa', type=Path, default=Path('data/benchmarks/piqa-shuffled-1024.jsonl'))
    q.add_argument('--seed', type=int, default=71)
    q.add_argument('--episodes', type=int, default=4)
    q.add_argument('--examples', type=int, default=128)
    q.add_argument('--piqa-examples', type=int, default=128)
    q.add_argument('--refresh-steps', type=int, default=32)
    q.add_argument('--output', type=Path, required=True)
    q.add_argument('--sessions', type=Path, required=True)
    q = sub.add_parser('reload')
    q.add_argument('--report', type=Path, required=True)
    q.add_argument('--output', type=Path, required=True)
    for q in sub.choices.values():
        q.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.command == 'run':
        if min(args.episodes, args.examples, args.piqa_examples, args.refresh_steps) < 1:
            p.error('Positive experiment sizes required')
        run(args)
    else:
        reload_report(args)


if __name__ == '__main__':
    main()
