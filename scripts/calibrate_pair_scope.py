"""Calibrate recurrent pair scope on the historical SciQ development workload only."""

import argparse
import json
from pathlib import Path

import torch

from ai.equivalence_query import encode
from ai.pair_equivalence import load_pair, score_pairs
from ai.qa import read_split
from ai.scoped_facts import blocks
from ai.semantic_observer import device_for
from ai.train_semantics import digest


def select_threshold(examples):
    if not examples or {r['kind'] for r in examples} != {'original', 'paraphrase', 'hard_negative', 'random_negative'}:
        raise ValueError('All four development populations required')
    values = sorted(set(r['score'] for r in examples))
    candidates = [values[0] - 1, *values, values[-1] + 1]
    measurements = []
    for threshold in candidates:
        positive = [r for r in examples if r['kind'] in ('original', 'paraphrase')]
        hard = [r for r in examples if r['kind'] == 'hard_negative']
        random = [r for r in examples if r['kind'] == 'random_negative']
        # Exact identity always resolves without consulting the comparator.
        recall = sum(r['kind'] == 'original' or r['score'] >= threshold for r in positive) / len(positive)
        hr = sum(r['score'] < threshold for r in hard) / len(hard)
        rr = sum(r['score'] < threshold for r in random) / len(random)
        measurements.append({'threshold': threshold, 'positive_recall': recall,
                             'hard_rejection': hr, 'random_rejection': rr, 'utility': (recall + hr + rr) / 3})
    return max(measurements, key=lambda m: (m['utility'], m['positive_recall'], m['threshold'])), measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('runs/pair-equivalence-seed42/checkpoint.pt'))
    parser.add_argument('--data', type=Path, default=Path('data/sciq'))
    parser.add_argument('--paraphrases', type=Path, default=Path('docs/scoped-query-paraphrases.json'))
    parser.add_argument('--reference', type=Path, default=Path('results/equivalence-scope-calibration-seed42.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Fresh output required')
    torch.set_num_threads(2)
    model, tokenizer, checkpoint = load_pair(args.checkpoint, device_for(args.device))
    reference = json.loads(args.reference.read_text())
    if (reference['development_sha256'] != digest(args.data / 'development.jsonl')
            or reference['paraphrases_sha256'] != digest(args.paraphrases)
            or reference['core_sha256'] != checkpoint['hashes']['core']
            or reference['max_question'] != checkpoint['max_question']):
        raise ValueError('Historical calibration provenance differs')
    rows = {r['id']: r for r in read_split(args.data, 'development')}
    rewrites = json.loads(args.paraphrases.read_text())['development']
    facts = [block[:8] for block in blocks(args.data, 'development', 701, 4)[:2]]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    examples = []
    for item in reference['examples']:
        keys = [r['question'] for r in facts[item['episode']]]
        if item['kind'] in ('original', 'paraphrase') and item['id'] not in {r['id'] for r in facts[item['episode']]}:
            raise ValueError('Calibration key block differs')
        if item['kind'] in ('hard_negative', 'random_negative') and item['id'] in {r['id'] for r in facts[item['episode']]}:
            raise ValueError('Calibration negative is a learned key')
        question = rewrites[item['id']] if item['kind'] == 'paraphrase' else rows[item['id']]['question']
        pairs = [{'question1': question, 'question2': key, 'label': 0} for key in keys]
        scores = score_pairs(model, encode(pairs, tokenizer, checkpoint['max_question']))
        examples.append({k: item[k] for k in ('episode', 'id', 'kind', 'positive')} |
                        {'question': question, 'keys': keys, 'logits': scores, 'score': max(scores)})
    selected, search = select_threshold(examples)
    assert all(value.equal(before[key]) for key, value in model.state_dict().items())
    report = {'task': 'pair_scope_calibration', 'selected': selected, 'examples': examples, 'search': search,
              'checkpoint_sha256': digest(args.checkpoint), 'core_sha256': checkpoint['hashes']['core'],
              'development_sha256': digest(args.data / 'development.jsonl'),
              'paraphrases_sha256': digest(args.paraphrases), 'reference_sha256': digest(args.reference),
              'max_question': checkpoint['max_question'], 'parameters_unchanged': True,
              'selection': 'Historical two SciQ development sessions, same examples and max-score utility; exact bypass included',
              'limitation': 'Exploratory domain calibration after prior test diagnostics; no new independent test claim.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(selected), flush=True)


if __name__ == '__main__':
    main()
