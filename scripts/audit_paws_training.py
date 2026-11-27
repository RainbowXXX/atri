"""Recompute matched sample trajectories and checkpoint selection from saved artifacts."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

from ai.paws_pair import read_jsonl
from ai.train_semantics import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs/paws-pair-matched-seed42'))
    parser.add_argument('--init', type=Path, default=Path('runs/pair-equivalence-seed42/checkpoint.pt'))
    parser.add_argument('--qqp', type=Path, default=Path('data/qqp-scope'))
    parser.add_argument('--paws', type=Path, default=Path('data/paws-pairs'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify-mining-logits', action='store_true')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Fresh output required')
    metrics = json.loads((args.runs / 'metrics.json').read_text())
    protocol = json.loads((args.runs / 'protocol.json').read_text())
    assert protocol == metrics['protocol']
    assert protocol['hashes']['init_pair'] == digest(args.init)
    groups, rows = {}, {}
    for task, data in (('qqp', args.qqp), ('paws', args.paws)):
        for split in ('train', 'development'):
            assert protocol['hashes'][task + '_' + split] == digest(data / f'{split}.jsonl')
        rows[task] = read_jsonl(data / 'train.jsonl')
        groups[task] = {label: [i for i, r in enumerate(rows[task]) if r['label'] == label] for label in (0, 1)}
    curriculum = protocol.get('curriculum') == 'frozen_top_quartile'
    adapt_embedding = protocol.get('embedding_adaptation') == 'candidate_only'
    hard_ids = []
    if curriculum:
        mining_path = args.runs / 'mining.json'
        assert digest(mining_path) == protocol['mining_sha256']
        mining = json.loads(mining_path.read_text())
        assert mining['init_sha256'] == digest(args.init)
        assert mining['training_negative_ids'] == groups['qqp'][0]
        scores = dict(zip(mining['training_negative_ids'], mining['scores'], strict=True))
        hard_ids = sorted(scores, key=lambda i: (-scores[i], i))[:len(scores) // 4]
        assert hard_ids == mining['hard_ids']
    trajectory = hashlib.sha256(); rng = random.Random(protocol['seed'])
    digests = {0: trajectory.hexdigest()}; coverage = {task: set() for task in groups}
    coverage_sizes = {0: {task: 0 for task in groups}}
    candidate_coverage = set(); candidate_sizes = {0: 0}
    for step in range(protocol['steps']):
        for task, group in groups.items():
            ids = [rng.choice(group[i % 2]) for i in range(protocol['batch_per_task'])]
            trajectory.update(json.dumps([step, task, ids]).encode())
            coverage[task].update(ids)
            if curriculum and task == 'qqp':
                candidate_ids = ids.copy()
                for position in range(1, protocol['batch_per_task'], 4):
                    candidate_ids[position] = rng.choice(hard_ids)
                trajectory.update(json.dumps([step, 'candidate_qqp', candidate_ids]).encode())
                candidate_coverage.update(candidate_ids)
        digests[step + 1] = trajectory.hexdigest()
        coverage_sizes[step + 1] = {task: len(ids) for task, ids in coverage.items()}
        candidate_sizes[step + 1] = len(candidate_coverage)
    assert trajectory.hexdigest() == metrics['trajectory_sha256']
    initial = torch.load(args.init, map_location='cpu', weights_only=True)
    checkpoints = {}; parameters = []
    for arm in ('control', 'candidate'):
        path = args.runs / arm / 'checkpoint.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        assert state['hashes'] == protocol['hashes']
        selected = max(metrics['history'][arm], key=lambda r: r['utility'])
        assert state['step'] == selected['step']
        assert state['selected'] == selected['development']['qqp']
        assert state['paws_selected'] == selected['development']['paws']
        assert state['trajectory_sha256'] == digests[state['step']]
        embedding_equal = torch.equal(initial['model']['embedding.weight'], state['model']['embedding.weight'])
        if not adapt_embedding or arm == 'control':
            assert embedding_equal
        elif state['step'] > 0:
            assert not embedding_equal
        assert {k: tuple(v.shape) for k, v in initial['model'].items()} == {k: tuple(v.shape) for k, v in state['model'].items()}
        changed = [k for k, v in state['model'].items() if not torch.equal(v, initial['model'][k])]
        assert changed or state['step'] == 0
        parameters.append(sum(v.numel() for v in state['model'].values()))
        checkpoints[arm] = {'sha256': digest(path), 'selected_step': state['step'], 'changed_tensors': len(changed),
                            'embedding_unchanged': embedding_equal,
                            'embedding_max_change': float((initial['model']['embedding.weight'] - state['model']['embedding.weight']).abs().max()),
                            'unique_training_pairs_at_selected_step': {**coverage_sizes[state['step']]}}
        if curriculum and arm == 'candidate':
            checkpoints[arm]['unique_training_pairs_at_selected_step']['qqp'] = candidate_sizes[state['step']]
    assert len(set(parameters)) == 1
    report = {'status': 'passed', 'checkpoints': checkpoints, 'same_parameter_count': parameters[0],
        'source_data_and_init_hashes_verified': True, 'selection_recomputed_from_development_history': True,
        'sampling_trajectory_independently_recomputed': True, 'trajectory_sha256': trajectory.hexdigest(),
        'embedding_unchanged': all(r['embedding_unchanged'] for r in checkpoints.values()), 'coverage': {task: {'sampled': protocol['steps'] * protocol['batch_per_task'],
            'unique': len(ids), 'available': len(rows[task])} for task, ids in coverage.items()},
        'limitation': 'Checks stored data, sample trajectory and selection; does not reproduce all optimizer updates.'}
    if curriculum:
        report['candidate_qqp_unique_training_pairs'] = len(candidate_coverage)
        report['mining_training_labels_and_saved_ranking_verified'] = True
        report['limitation'] += ' Frozen mining logits are not independently recomputed by this audit.'
        if args.verify_mining_logits:
            from ai.equivalence_query import encode
            from ai.pair_equivalence import load_pair, score_pairs
            from ai.semantic_observer import device_for
            torch.set_num_threads(2)
            model, tokenizer, state = load_pair(args.init, device_for(args.device))
            values = score_pairs(model, encode([rows['qqp'][i] for i in mining['training_negative_ids']],
                                               tokenizer, state['max_question']))
            delta = max(abs(a - b) for a, b in zip(values, mining['scores'], strict=True))
            assert delta <= 2e-4
            report['mining_logit_max_difference'] = delta
            report['mining_logits_independently_recomputed'] = True
            report['limitation'] = 'Checks stored data, mining scores, sample trajectory and selection; does not reproduce all optimizer updates.'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
