"""Prepare PAWS-Wiki and run matched recurrent-comparator auxiliary training."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import torch
from torch import nn

from .equivalence_query import archive_rows, encode, identity
from .pair_equivalence import calibrate, load_pair, score_pairs
from .semantic_observer import device_for
from .train_semantics import digest


REVISION = '161ece9501cf0a11f3e48bd356eaa82de46d6a09'
SOURCE_HASHES = {'train': '8dc9ad3e5f30ad9a86b290fe236d528ef23a5751fec9a35d99cbacf68ba277cf',
                 'validation': '7760d829453764ba342a6f562809a8ed21c2c3eec3fd9ffa544089f145d42f6d',
                 'test': 'ae342ff12bb84b84b95f468abf5db6cb7c7bd578271299fe9c99be75b8132f4d'}


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_parquet(path, split):
    import pyarrow.parquet as pq
    if digest(path) != SOURCE_HASHES[split]:
        raise ValueError('PAWS source hash differs')
    return [{'id': str(r['id']), 'question1': r['sentence1'], 'question2': r['sentence2'], 'label': r['label']}
            for r in pq.read_table(path).to_pylist()]


def clean_rows(rows, blocked):
    seen, result = set(), []
    for row in rows:
        key = tuple(sorted(identity(row[k]) for k in ('question1', 'question2')))
        if any(not x or x in blocked for x in key) or key in seen or row['label'] not in (0, 1):
            continue
        seen.add(key); result.append(row)
    return result


def prepare(args):
    if args.output.exists():
        raise ValueError('Fresh data output required')
    official_dev = archive_rows(args.qqp_archive, 'dev')
    qqp_metadata = json.loads((args.qqp / 'metadata.json').read_text())
    if digest(args.qqp_archive) != qqp_metadata['archive_sha256']:
        raise ValueError('QQP archive differs')
    qqp = read_jsonl(args.qqp / 'train.jsonl') + official_dev
    blocked = {identity(r[k]) for r in qqp for k in ('question1', 'question2')}
    hashes = {'qqp_archive': digest(args.qqp_archive), 'qqp_train': digest(args.qqp / 'train.jsonl')}
    for split in ('train', 'development', 'validation', 'test'):
        path = args.sciq / f'{split}.jsonl'
        blocked.update(identity(r['question']) for r in read_jsonl(path))
        hashes['sciq_' + split] = digest(path)
    for path in (Path('docs/scoped-query-paraphrases.json'), Path('docs/window-feedback-paraphrases.json')):
        content = json.loads(path.read_text())
        for key, values in content.items():
            if key in ('development', 'validation', 'rewrites'):
                blocked.update(identity(q) for q in values.values())
            elif key == 'nearby_unrelated':
                blocked.update(identity(q) for q in values)
        hashes[str(path)] = digest(path)
    dev = clean_rows(read_parquet(args.source / 'validation.parquet', 'validation'), blocked)
    dev_questions = {identity(r[k]) for r in dev for k in ('question1', 'question2')}
    raw_train = read_parquet(args.source / 'train.parquet', 'train')
    train = clean_rows(raw_train, blocked | dev_questions)
    selected = random.Random(42).sample(dev, min(2000, len(dev)))
    args.output.mkdir(parents=True)
    for name, rows in (('train', train), ('development', selected), ('all_development', dev)):
        (args.output / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    metadata = {'dataset': 'google-research-datasets/paws', 'config': 'labeled_final', 'revision': REVISION,
        'source_sha256': {s: digest(args.source / f'{s}.parquet') for s in ('train', 'validation')},
        'counts': {'train': len(train), 'development': len(selected), 'all_development': len(dev)},
        'removed_training_rows': len(raw_train) - len(train), 'test_read': False, 'blocked_sha256': hashes,
        'sha256': {s: digest(args.output / f'{s}.jsonl') for s in ('train', 'development', 'all_development')},
        'isolation': 'Normalized sentence text; full eligible PAWS dev excluded from train; all QQP dev and project diagnostic questions blocked',
        'source': 'https://huggingface.co/datasets/google-research-datasets/paws',
        'terms': 'PAWS data card permits use for any purpose and requests Google LLC acknowledgement; see original card.'}
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata), flush=True)


def train(args):
    if args.output.exists():
        raise ValueError('Fresh training output required')
    torch.set_num_threads(2); torch.manual_seed(42)
    device = device_for(args.device)
    model0, tokenizer, initial = load_pair(args.init, device)
    model1, _, _ = load_pair(args.init, device)
    models = {'control': model0, 'candidate': model1}
    assert all(torch.equal(v, model1.state_dict()[k]) for k, v in model0.state_dict().items())
    for model in models.values():
        model.requires_grad_(True); model.embedding.requires_grad_(False)
    adapt_embedding = getattr(args, 'train_embedding', False)
    if adapt_embedding:
        model1.embedding.requires_grad_(True)
    embedding_before = model0.embedding.weight.detach().clone()
    rows = {name: {s: read_jsonl(data / f'{s}.jsonl') for s in ('train', 'development')}
            for name, data in (('qqp', args.qqp), ('paws', args.data))}
    pairs = {name: {s: encode(r, tokenizer, initial['max_question']) for s, r in splits.items()}
             for name, splits in rows.items()}
    train_text = {identity(r[k]) for splits in rows.values() for r in splits['train'] for k in ('question1', 'question2')}
    dev_text = {identity(r[k]) for splits in rows.values() for r in splits['development'] for k in ('question1', 'question2')}
    if train_text & dev_text:
        raise ValueError('Combined training/development sentence overlap')
    groups = {name: {label: [i for i, p in enumerate(splits['train']) if p[2] == label] for label in (0, 1)}
              for name, splits in pairs.items()}
    if any(not ids for group in groups.values() for ids in group.values()):
        raise ValueError('Both labels required in each training dataset')
    curriculum = getattr(args, 'hard_negatives', False)
    learning_rate = getattr(args, 'lr', .0003)
    hard_ids = []
    if curriculum:
        negative_ids = groups['qqp'][0]
        negative_scores = score_pairs(model0, [pairs['qqp']['train'][i] for i in negative_ids])
        score_by_id = dict(zip(negative_ids, negative_scores, strict=True))
        hard_ids = sorted(negative_ids, key=lambda i: (-score_by_id[i], i))[:max(1, len(negative_ids) // 4)]
        mining = {'training_negative_ids': negative_ids, 'scores': negative_scores, 'hard_ids': hard_ids,
                  'rule': 'Frozen initialization top quartile of labeled QQP train negatives; candidate replaces half its negatives',
                  'init_sha256': digest(args.init)}
    optimizers = {name: torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=learning_rate)
                  for name, m in models.items()}
    histories, best = {name: [] for name in models}, {name: -1 for name in models}
    hashes = {**initial['hashes'], 'init_pair': digest(args.init),
              **{name + '_' + s: digest(data / f'{s}.jsonl') for name, data in (('qqp', args.qqp), ('paws', args.data))
                 for s in ('train', 'development')}}
    args.output.mkdir(parents=True)
    protocol = {'steps': args.steps, 'batch_per_task': args.batch_size, 'lr': learning_rate, 'seed': 42, 'hashes': hashes,
        'selection': 'Mean QQP and PAWS development F1; each uses its own development threshold',
        'arms': {'control': 'QQP loss + 0 * PAWS loss', 'candidate': 'QQP loss + PAWS loss'},
        'test_selection': False, 'limitations': 'Single seed; auxiliary work has zero gradient in control; no equal effective gradient claim'}
    if curriculum:
        (args.output / 'mining.json').write_text(json.dumps(mining) + '\n')
        protocol.update(arms={'control': 'QQP uniform negatives + PAWS', 'candidate': 'QQP half hard negatives + PAWS'},
                        curriculum='frozen_top_quartile', mining_sha256=digest(args.output / 'mining.json'),
                        limitations='Single seed; QQP negative distribution differs; positive and PAWS batches match')
    if adapt_embedding:
        protocol.update(embedding_adaptation='candidate_only',
                        arms={'control': 'QQP + PAWS, embedding frozen',
                              'candidate': 'QQP + PAWS, independent embedding trainable'},
                        trainable_parameters={name: sum(p.numel() for p in model.parameters() if p.requires_grad)
                                              for name, model in models.items()},
                        limitations='Single seed; same architecture and batches, different trainable parameter count')
    (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    trajectory = hashlib.sha256(); rng = random.Random(42)
    for step in range(args.steps + 1):
        if step % 100 == 0 or step == args.steps:
            for name, model in models.items():
                development = {}
                for task, splits in pairs.items():
                    values = score_pairs(model, splits['development'])
                    development[task] = calibrate(values, [p[2] for p in splits['development']])
                utility = sum(v['f1'] for v in development.values()) / 2
                histories[name].append({'step': step, 'development': development, 'utility': utility})
                print(json.dumps({'arm': name, **histories[name][-1]}), flush=True)
                if utility > best[name]:
                    best[name] = utility
                    directory = args.output / name; directory.mkdir(exist_ok=True)
                    state = {**initial, 'model': model.state_dict(), 'step': step, 'hashes': hashes,
                             'selected': development['qqp'], 'paws_selected': development['paws'],
                             'config': {**protocol, 'arm': name}, 'trajectory_sha256': trajectory.hexdigest()}
                    torch.save(state, directory / 'checkpoint.pt')
        if step == args.steps:
            break
        batches = {}; candidate_qqp = None
        for task, group in groups.items():
            indices = [rng.choice(group[i % 2]) for i in range(args.batch_size)]
            trajectory.update(json.dumps([step, task, indices]).encode())
            batches[task] = [pairs[task]['train'][i] for i in indices]
            if curriculum and task == 'qqp':
                candidate_indices = indices.copy()
                for position in range(1, args.batch_size, 4):
                    candidate_indices[position] = rng.choice(hard_ids)
                trajectory.update(json.dumps([step, 'candidate_qqp', candidate_indices]).encode())
                candidate_qqp = [pairs[task]['train'][i] for i in candidate_indices]
        for name, model in models.items():
            model.train()
            losses = {}
            for task, batch in batches.items():
                if curriculum and name == 'candidate' and task == 'qqp':
                    batch = candidate_qqp
                logits = model(batch)
                losses[task] = nn.functional.binary_cross_entropy_with_logits(logits, logits.new_tensor([p[2] for p in batch]))
            loss = losses['qqp'] + (1 if curriculum or adapt_embedding or name == 'candidate' else 0) * losses['paws']
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
    for name, model in models.items():
        if not adapt_embedding or name == 'control':
            assert torch.equal(model.embedding.weight, embedding_before)
    (args.output / 'metrics.json').write_text(json.dumps({'history': histories, 'hashes': hashes,
        'embedding_unchanged': not adapt_embedding, 'matched_initial_parameters_and_batches': not curriculum,
        'trajectory_sha256': trajectory.hexdigest(), 'protocol': protocol}, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--source', type=Path, default=Path('data/benchmarks/paws'))
    prep.add_argument('--qqp-archive', type=Path, default=Path('data/benchmarks/qqp-clean.zip'))
    prep.add_argument('--sciq', type=Path, default=Path('data/sciq'))
    training = sub.add_parser('train')
    training.add_argument('--init', type=Path, default=Path('runs/pair-equivalence-seed42/checkpoint.pt'))
    training.add_argument('--data', type=Path, default=Path('data/paws-pairs'))
    training.add_argument('--steps', type=int, default=800)
    training.add_argument('--batch-size', type=int, default=32)
    training.add_argument('--device', default='auto')
    training.add_argument('--hard-negatives', action='store_true')
    training.add_argument('--train-embedding', action='store_true')
    training.add_argument('--lr', type=float, default=.0003)
    for p in (prep, training):
        p.add_argument('--qqp', type=Path, default=Path('data/qqp-scope'))
        p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'train' and (min(args.steps, args.batch_size) < 1 or args.lr <= 0
                               or (args.hard_negatives and args.batch_size % 4)):
        parser.error('Positive training sizes required')
    if args.mode == 'train' and args.hard_negatives and args.train_embedding:
        parser.error('Embedding ablation and negative curriculum must be separate experiments')
    (prepare if args.mode == 'prepare' else train)(args)


if __name__ == '__main__':
    main()
