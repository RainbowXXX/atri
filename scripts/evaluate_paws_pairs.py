"""Evaluate fixed PAWS/QQP-trained comparators on isolated PAWS official test rows."""

import argparse
import json
from pathlib import Path

import torch

from ai.equivalence_holdout import metrics
from ai.equivalence_query import encode, identity
from ai.pair_equivalence import calibrate, load_pair, score_pairs
from ai.paws_pair import clean_rows, read_jsonl, read_parquet
from ai.semantic_observer import device_for
from ai.train_semantics import digest
from evaluate_pair_transfer import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs/paws-pair-matched-seed42'))
    parser.add_argument('--baseline', type=Path, default=Path('runs/pair-equivalence-seed42/checkpoint.pt'))
    parser.add_argument('--test', type=Path, default=Path('data/benchmarks/paws/test.parquet'))
    parser.add_argument('--data', type=Path, default=Path('data/paws-pairs'))
    parser.add_argument('--qqp', type=Path, default=Path('data/qqp-scope'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit-report', type=Path)
    parser.add_argument('--reserved-development', action='store_true',
                        help='Evaluate unused validation pairs, question-disjoint from model selection')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Fresh output required')
    torch.set_num_threads(2)
    metadata = json.loads((args.data / 'metadata.json').read_text())
    for split, expected in metadata['sha256'].items():
        if digest(args.data / f'{split}.jsonl') != expected:
            raise ValueError('PAWS prepared data differs')
    used = read_jsonl(args.data / 'train.jsonl') + read_jsonl(args.data / (
        'development.jsonl' if args.reserved_development else 'all_development.jsonl'))
    for split in ('train', 'development'):
        used.extend(read_jsonl(args.qqp / f'{split}.jsonl'))
    blocked = {identity(r[k]) for r in used for k in ('question1', 'question2')}
    raw = (read_jsonl(args.data / 'all_development.jsonl') if args.reserved_development
           else read_parquet(args.test, 'test'))
    rows = clean_rows(raw, blocked)
    labels = [bool(r['label']) for r in rows]
    results = {}; paths = {'baseline': args.baseline,
                          **{name: args.runs / name / 'checkpoint.pt' for name in ('control', 'candidate')}}
    for name, path in paths.items():
        model, tokenizer, state = load_pair(path, device_for(args.device))
        for split in ('train', 'development'):
            if state['hashes'][split] != digest(args.qqp / f'{split}.jsonl'):
                raise ValueError('QQP model provenance differs')
            if name != 'baseline' and state['hashes']['paws_' + split] != metadata['sha256'][split]:
                raise ValueError('PAWS model provenance differs')
        before = {k: v.clone() for k, v in model.state_dict().items()}
        if name == 'baseline':
            dev = read_jsonl(args.data / 'development.jsonl')
            selected = calibrate(score_pairs(model, encode(dev, tokenizer, state['max_question'])), [r['label'] for r in dev])
        else:
            selected = state['paws_selected']
        logits = score_pairs(model, encode(rows, tokenizer, state['max_question']))
        predictions = [s >= selected['threshold'] for s in logits]
        assert all(value.equal(before[key]) for key, value in model.state_dict().items())
        results[name] = {'checkpoint_sha256': digest(path), 'step': state['step'], 'development': selected,
            'test': metrics(labels, predictions), 'predicted_positive': sum(predictions),
            'records': [{'id': r['id'], 'label': r['label'], 'logit': s, 'prediction': int(p)}
                        for r, s, p in zip(rows, logits, predictions, strict=True)]}
        print(json.dumps({'arm': name, **{k: v for k, v in results[name].items() if k != 'records'}}), flush=True)
    paired = {}
    cp = [r['prediction'] for r in results['candidate']['records']]
    for name in ('baseline', 'control'):
        ref = [r['prediction'] for r in results[name]['records']]
        paired[name] = {'repairs': sum(a == y and b != y for a, b, y in zip(cp, ref, labels)),
                        'regressions': sum(a != y and b == y for a, b, y in zip(cp, ref, labels))}
    evaluation_source = args.data / 'all_development.jsonl' if args.reserved_development else args.test
    report = {'dataset': metadata['dataset'], 'revision': metadata['revision'], 'test_sha256': digest(evaluation_source),
        'metadata_sha256': digest(args.data / 'metadata.json'), 'raw_test_rows': len(raw), 'test_rows': len(rows),
        'positive_rows': sum(labels), 'all_negative_accuracy': 1 - sum(labels) / len(labels),
        'excluded_overlap_or_duplicate': len(raw) - len(rows), 'sentence_disjoint_from_used_train_and_development': True,
        'results': results, 'paired_candidate': paired, 'parameters_unchanged': True,
        'limitation': 'Filtered official PAWS test; single seed, domain does not establish science-question equivalence or commonsense.'}
    if args.reserved_development:
        report['evaluation_split'] = 'unused_validation_question_disjoint_from_training_and_selection'
        report['limitation'] = 'Unused official PAWS validation rows; not official test or commonsense evidence.'
    if args.audit_report:
        compare(report, json.loads(args.audit_report.read_text()))
        report = {'status': 'passed', 'report_sha256': digest(args.audit_report),
                  'pairs_per_model': len(rows), 'models': len(results), 'all_outputs_reproduced': True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
