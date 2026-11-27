"""Audit source-heuristic scope negatives; quarantine answer conflicts, never relabel them positive."""

import argparse
import json
from pathlib import Path

from ai.qa import normalized, read_split
from ai.scoped_facts import blocks
from ai.train_semantics import digest
from calibrate_pair_scope import select_threshold


def conflicts(question, keys):
    """Matching answers are an ambiguity signal, not proof of question equivalence."""
    return [key['id'] for key in keys if normalized(question['answer']) == normalized(key['answer'])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/sciq'))
    parser.add_argument('--reference', type=Path, default=Path('results/equivalence-scope-calibration-seed42.json'))
    parser.add_argument('--paraphrases', type=Path, default=Path('docs/scoped-query-paraphrases.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Fresh output required')
    reference = json.loads(args.reference.read_text())
    if (reference['development_sha256'] != digest(args.data / 'development.jsonl')
            or reference['paraphrases_sha256'] != digest(args.paraphrases)):
        raise ValueError('Calibration source data differs')
    rows = {r['id']: r for r in read_split(args.data, 'development')}
    facts = [block[:8] for block in blocks(args.data, 'development', 701, 4)[:2]]
    retained, excluded = [], []
    for example in reference['examples']:
        matches = [] if example['positive'] else conflicts(rows[example['id']], facts[example['episode']])
        if matches:
            excluded.append({**example, 'question': rows[example['id']]['question'],
                'answer': rows[example['id']]['answer'], 'conflicting_keys': [
                    {'id': r['id'], 'question': r['question'], 'answer': r['answer']}
                    for r in facts[example['episode']] if r['id'] in matches],
                'reason': 'Same normalized answer: source difference alone cannot establish non-equivalence'})
        else:
            retained.append(example)
    selected, search = select_threshold([{**r, 'score': r['similarity']} for r in retained])
    report = {**reference, 'selected': selected, 'search': search, 'examples': retained,
        'source_reference_sha256': digest(args.reference), 'excluded_answer_conflicts': excluded,
        'negative_filter': 'Quarantine negatives sharing an answer with any key; not positive relabeling',
        'limitation': 'Development-only heuristic cleanup. Different answers still do not prove semantic non-equivalence; diagnostic tests already viewed.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'retained': len(retained), 'excluded': len(excluded), 'before': reference['selected'],
                      'after': selected}), flush=True)


if __name__ == '__main__':
    main()
