"""Audit recorded rewrite proposals and demonstrate incomplete-review rejection.

This checks provenance and bookkeeping, not semantic equivalence or generation replay.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from ai.qa import read_split
from ai.question_rewrites import release_reviewed, structurally_accepted
from ai.teacher import provenance
from ai.train_semantics import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit output required')
    data = Path('data/sciq')
    rows = read_split(data, 'train')
    excluded = ['train:138', 'train:10697']
    sampled = random.Random(77).sample([r for r in rows if r['id'] not in excluded], 128)
    teacher = provenance(Path('data/teachers/qwen05'))
    results = {}
    for arm, expected_counts in [('pilot', (13, 14, 5)), ('fewshot', (19, 10, 3))]:
        proposal_path = Path(f'results/question-rewrite77-{arm}.json')
        review_path = Path(f'results/question-rewrite77-{arm}-review.json')
        proposal = json.loads(proposal_path.read_text())
        review = json.loads(review_path.read_text())
        assert proposal['qa_train_sha256'] == digest(data / 'train.jsonl')
        for key in ('repository', 'revision', 'files_sha256', 'license'):
            assert proposal['teacher'][key] == teacher[key]
        assert proposal['sampling_seed'] == 77 and proposal['excluded_ids'] == excluded
        records = proposal['records']
        assert len(records) == len(sampled)
        for record, row in zip(records, sampled, strict=True):
            assert (record['id'], record['source_id'], record['original']) == (
                row['id'], row['source_id'], row['question'])
            assert record['structurally_accepted'] == structurally_accepted(record['original'], record['rewrite'])
        accepted = [(i, r) for i, r in enumerate(records) if r['structurally_accepted']]
        assert review['proposal_sha256'] == digest(proposal_path)
        assert review['reviewer'] and review['rubric'] and review['complete'] is False
        judgments = review['records']
        assert len(judgments) == 32
        for judgment, (index, record) in zip(judgments, accepted[:32], strict=True):
            assert judgment['index'] == index and judgment['id'] == record['id']
            assert judgment['verdict'] in ('equivalent', 'broken', 'unclear') and judgment['reason'].strip()
        counts = Counter(r['verdict'] for r in judgments)
        assert tuple(counts[k] for k in ('equivalent', 'broken', 'unclear')) == expected_counts
        try:
            release_reviewed(proposal_path, review_path, rows, data / 'train.jsonl')
        except ValueError as error:
            assert str(error) == 'Every structurally accepted proposal requires one explicit review'
        else:
            raise AssertionError('Incomplete review was released')
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'released.jsonl'
            process = subprocess.run([sys.executable, '-m', 'ai.question_rewrites',
                '--proposals', str(proposal_path), '--review', str(review_path),
                '--data', str(data), '--output', str(output)], capture_output=True, text=True)
            assert process.returncode != 0
            assert 'Every structurally accepted proposal requires one explicit review' in process.stderr
            assert not output.exists() and not output.with_suffix('.metadata.json').exists()
        results[arm] = {'proposals': len(records), 'structurally_accepted': len(accepted),
            'reviewed': len(judgments), 'verdict_counts': dict(counts),
            'proposal_sha256': digest(proposal_path), 'review_sha256': digest(review_path),
            'incomplete_review_rejected_by_function_and_cli': True, 'released_rows': 0}
    report = {'arms': results, 'teacher': teacher, 'student_training_performed': False,
        'scope': 'Source/sample/hash/structural/review bookkeeping and release rejection only; no teacher generation replay or independent semantic verification.',
        'limitations': 'Agent non-blind diagnostic reviews; few-shot prompt adapted after pilot inspection; not an independent quality comparison.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
