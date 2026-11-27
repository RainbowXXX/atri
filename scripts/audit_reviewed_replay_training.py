"""Reconstruct rewrite78 data identities and matched sampling from saved RNGs.

This is a sampling/configuration audit, not a replay of optimizer updates.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch
from tokenizers import Tokenizer

from ai.fineweb import load_corpus
from ai.qa import normalized, read_split
from ai.question_rewrites import release_reviewed
from ai.train_semantics import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('results/rewrite78/plan.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output required')
    plan = json.loads(args.plan.read_text())
    root = Path(plan.get('artifact_root', 'results/rewrite78'))
    run_prefix = plan.get('run_prefix', 'runs/rewrite78')
    data_root = plan.get('target_data_root', 'data/rewrite78')
    for field, name in [('review_sha256','full-review.json'), ('released_sha256','released.jsonl'),
                        ('probe_sha256','probes.json'), ('decisions_sha256','review-decisions.json')]:
        assert digest(root / name) == plan[field]
    assert digest(Path(plan['init'])) == plan['init_sha256']
    source = Path('data/sciq')
    rows = read_split(source, 'train')
    released = release_reviewed(Path('results/question-rewrite77-fewshot.json'), root / 'full-review.json', rows, source / 'train.jsonl')
    recorded = [json.loads(line) for line in (root / 'released.jsonl').read_text().splitlines()]
    assert released == recorded and len(released) == plan['approved_facts'] == 54
    by_id = {r['id']: r for r in rows}
    probes = json.loads((root / 'probes.json').read_text())
    assert probes['authored_sha256'] == digest(root / 'heldout-questions.json')
    authored = json.loads((root / 'heldout-questions.json').read_text())['questions_by_proposal_index']
    assert {r['id'] for r in probes['records']} == {r['id'] for r in released}
    for row in probes['records']:
        assert row['question'] == authored[str(row['proposal_index'])]
        assert {k:v for k,v in row.items() if k not in ('question','proposal_index')} == {
            k:v for k,v in by_id[row['id']].items() if k != 'question'}
    replay_rows = [read_split(Path(f'{data_root}/{arm}'), 'train') for arm in ('original','rewrite')]
    for index, row in enumerate(released):
        a, b = [rr[index] for rr in replay_rows]
        assert a == {**row, 'question': row['original_question'], 'support':'', 'replay_mode':'closed_book'}
        assert b == {**row, 'support':'', 'replay_mode':'closed_book'}
        assert a['question'] == by_id[a['id']]['question']
        assert a['answer'] == b['answer'] == by_id[a['id']]['answer']
    heldout = [r for s in ('development','validation','test') for r in read_split(source,s)]
    assert not {r['source_id'] for r in rows} & {r['source_id'] for r in heldout}
    training_keys = {normalized(r['question']) for r in rows + heldout + replay_rows[1]}
    assert not training_keys & {normalized(r['question']) for r in probes['records']}
    qa_rng = random.Random(plan['seed'])
    order = list(range(2*len(rows)))
    qa_rng.shuffle(order)
    events = plan['steps'] * plan['batch_size']
    assert events < len(order)  # Fixed experiment fits within its first paired epoch.
    primary_counts = Counter()
    for event in order[:events]:
        index, slot = divmod(event, 2)
        primary_counts[(rows[index]['id'], int(bool(rows[index]['support']) and slot))] += 1
    target_rng = random.Random(plan['seed'] + 1)
    target_counts = Counter()
    target_trace = hashlib.sha256()
    for _ in range(plan['steps'] * plan['qa_replay_batch_size']):
        index = target_rng.randrange(len(released))
        target_counts[index] += 1
        target_trace.update(f'{index}\n'.encode())
    replay = [d for d in load_corpus(Path(plan['language_replay_data']),'train',128000000)
              if len(d) > plan['seq_length']]
    language_rng = random.Random(plan['seed'])
    for _ in range(plan['steps'] * plan['replay_batch_size']):
        doc = language_rng.choice(replay)
        language_rng.randrange(len(doc) - plan['seq_length'])
    checkpoints = [torch.load(f'{run_prefix}-{arm}/checkpoint.pt', map_location='cpu', weights_only=True)
                   for arm in ('original','rewrite')]
    a,b = checkpoints
    ignored = {'output','qa_replay_data'}
    assert {k:v for k,v in a['config'].items() if k not in ignored} == {
        k:v for k,v in b['config'].items() if k not in ignored}
    assert all(torch.equal(x,y) for x,y in zip(a['cuda_rng'],b['cuda_rng']))
    assert torch.equal(a['torch_rng'],b['torch_rng'])
    assert a['model'].keys() == b['model'].keys()
    assert any(not torch.equal(v,b['model'][k]) for k,v in a['model'].items())
    tokenizer = Tokenizer.from_str(a['tokenizer_json'])
    answer_tokens = sum(count * (len(tokenizer.encode(' ' + released[i]['answer']).ids)+1)
                        for i,count in target_counts.items())
    for arm, cp in zip(('original','rewrite'), checkpoints, strict=True):
        config = cp['config']
        for key in ('steps','seed','batch_size','lr','qa_sampling','grounded_rate','qa_replay_batch_size',
                    'qa_replay_weight','replay_batch_size','seq_length','replay_weight'):
            assert config[key] == plan[key]
        assert config['init'] == plan['init'] and config['data'] == plan['primary_data']
        assert config['replay_data'] == plan['language_replay_data']
        assert config['qa_replay_data'] == f'{data_root}/{arm}'
        assert cp['data_sha256']['initial_checkpoint'] == plan['init_sha256']
        assert cp['step'] == plan['steps']
        assert cp['qa_rng'] == qa_rng.getstate()
        assert cp['qa_sampler'] == {'order':order, 'cursor':events, 'cycles':1}
        assert cp['qa_replay_rng'] == target_rng.getstate()
        assert cp['rng'] == language_rng.getstate()
        assert all(int(s['step']) == plan['steps'] for s in cp['optimizer']['state'].values())
        assert cp['data_sha256']['qa_train'] == digest(source/'train.jsonl')
        assert cp['data_sha256']['qa_development'] == digest(source/'development.jsonl')
        for name in ('train.pt','validation.pt','tokenizer.json'):
            assert cp['data_sha256'][name] == digest(Path(config['replay_data'])/name)
        assert cp['data_sha256']['qa_validation'] == digest(source/'validation.jsonl')
        for split in ('train','development','validation'):
            assert cp['data_sha256'][f'qa_replay_{split}'] == digest(Path(config['qa_replay_data'])/f'{split}.jsonl')
    report = {'passed':True, 'plan_sha256':digest(args.plan),
        'checkpoint_sha256':{arm:digest(Path(f'{run_prefix}-{arm}/checkpoint.pt')) for arm in ('original','rewrite')},
        'primary_qa_events_per_arm':events, 'primary_unique_facts':len({i for i,_ in primary_counts}),
        'target_events_per_arm':sum(target_counts.values()), 'target_answer_tokens_including_eos_per_arm':answer_tokens,
        'target_events_by_id':{released[i]['id']:n for i,n in sorted(target_counts.items())},
        'target_trace_sha256':target_trace.hexdigest(),
        'fineweb_target_tokens_per_arm':plan['steps']*plan['replay_batch_size']*plan['seq_length'],
        'scope':'Source/label identities, review/probe binding, matching configuration, independent sampling reconstruction, RNG and optimizer step counters; no full optimizer replay or independent semantic proof.'}
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='target_events_by_id'},indent=2))


if __name__ == '__main__':
    main()
