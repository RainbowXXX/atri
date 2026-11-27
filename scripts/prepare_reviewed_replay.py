"""Build a source-bound full review and matched original/rewrite replay datasets.

Manual review decisions and third-wording probes are committed inputs. Their
semantic judgments are subjective, not an automatic correctness certificate.
"""
from collections import Counter
import json
from pathlib import Path
import shutil

from ai.qa import normalized, read_split
from ai.question_rewrites import release_reviewed
from ai.train_semantics import digest


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def main():
    root = Path('results/rewrite78')
    output = Path('data/rewrite78')
    review_path = root / 'full-review.json'
    release_path = root / 'released.jsonl'
    if output.exists() or review_path.exists() or release_path.exists():
        raise ValueError('Fresh data and full review paths required')
    proposal_path = Path('results/question-rewrite77-fewshot.json')
    decisions_path = root / 'review-decisions.json'
    heldout_path = root / 'heldout-questions.json'
    proposal = json.loads(proposal_path.read_text())
    decisions = json.loads(decisions_path.read_text())['decisions']
    heldout = json.loads(heldout_path.read_text())['questions_by_proposal_index']
    accepted = {str(i): r for i, r in enumerate(proposal['records']) if r['structurally_accepted']}
    if set(accepted) != set(decisions):
        raise ValueError('Decisions must cover exactly all structural passes')
    approved = {i: r for i, r in accepted.items() if decisions[i][0] == 'equivalent'}
    if set(approved) != set(heldout):
        raise ValueError('One third-wording probe required per approved fact')
    source = Path('data/sciq')
    rows = read_split(source, 'train')
    by_id = {r['id']: r for r in rows}
    all_source = rows + [r for split in ('development', 'validation', 'test') for r in read_split(source, split)]
    train_questions = {normalized(r['question']) for r in all_source}
    train_questions.update(normalized(r['rewrite']) for r in approved.values())
    probes = []
    for index, question in heldout.items():
        if not isinstance(question, str) or not question.endswith('?'):
            raise ValueError('Malformed probe')
        if normalized(question) in train_questions:
            raise ValueError(f'Probe exactly overlaps a source or augmentation: {index}')
        row = by_id[approved[index]['id']]
        probes.append({**row, 'question': question, 'proposal_index': int(index)})
    if len({normalized(r['question']) for r in probes}) != len(probes):
        raise ValueError('Duplicate probes')
    review = {'proposal_sha256': digest(proposal_path),
        'previous_partial_review_sha256': digest(Path('results/question-rewrite77-fewshot-review.json')),
        'decisions_sha256': digest(decisions_path), 'complete': True,
        'reviewer': 'Codex agent full non-blind review, not independent human annotation',
        'rubric': 'Preserve entity, answer type, relation and conditions. Exclude ambiguous or suspect source questions. Labels remain public SciQ labels, not independently fact-checked ground truth.',
        'records': [dict(id=r['id'], index=int(i), verdict=decisions[i][0], reason=decisions[i][1])
                    for i, r in accepted.items()]}
    write_json(review_path, review)
    released = release_reviewed(proposal_path, review_path, rows, source / 'train.jsonl')
    keys = [normalized(r['question']) for r in released]
    blocked = {normalized(r['question']) for r in all_source[len(rows):]}
    if len(set(keys)) != len(keys) or set(keys) & blocked:
        raise ValueError('Released question duplicate or held-out overlap')
    release_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in released))
    for arm in ('original', 'rewrite'):
        directory = output / arm
        directory.mkdir(parents=True)
        targeted = [{**r, 'question': r['original_question'] if arm == 'original' else r['question'],
                     'support': '', 'replay_mode': 'closed_book'} for r in released]
        (directory / 'train.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in targeted))
        for split in ('development', 'validation', 'test'):
            shutil.copyfile(source / f'{split}.jsonl', directory / f'{split}.jsonl')
        metadata = {'dataset': f'SciQ reviewed targeted replay ({arm})', 'license': 'CC BY-NC 3.0',
            'sha256': {f'{s}.jsonl': digest(directory / f'{s}.jsonl') for s in ('train','development','validation','test')},
            'source_train_sha256': digest(source / 'train.jsonl'), 'review_sha256': digest(review_path),
            'released_sha256': digest(release_path), 'count': len(targeted),
            'scope': 'Closed-book targeted replay. Same facts and labels and order in both arms; only question wording changes.'}
        write_json(directory / 'metadata.json', metadata)
    write_json(root / 'probes.json', {'authored_sha256': digest(heldout_path), 'records': probes})
    config = {'init': 'runs/qa-coverage76-epochs/checkpoint.pt',
        'init_sha256': digest(Path('runs/qa-coverage76-epochs/checkpoint.pt')),
        'seed': 78, 'steps': 2000, 'batch_size': 8, 'lr': 0.0001,
        'qa_sampling': 'paired_epochs', 'grounded_rate': 0.5,
        'qa_replay_batch_size': 4, 'qa_replay_weight': 0.5,
        'replay_batch_size': 4, 'seq_length': 256, 'replay_weight': 0.5,
        'primary_data': 'data/sciq', 'language_replay_data': 'data/fineweb-bpe',
        'qa_validation_count': 1000, 'benchmark_count': 1024,
        'probe_sha256': digest(root / 'probes.json'), 'review_sha256': digest(review_path),
        'decisions_sha256': digest(decisions_path), 'released_sha256': digest(release_path),
        'review_verdict_counts': dict(Counter(d[0] for d in decisions.values())),
        'approved_facts': len(released),
        'limitations': 'One continuation seed; hand-reviewed teacher rewrites and agent-authored third wordings are not independent human supervision. Same-fact transfer only, public historical validation; no checkpoint selection by probe results.'}
    write_json(root / 'plan.json', config)
    print(json.dumps(config, indent=2))


if __name__ == '__main__':
    main()
