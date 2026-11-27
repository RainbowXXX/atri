"""Frozen recurrent comparator: fresh QQP holdout and fixed adapter transfer probes."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ai.equivalence_query import archive_rows, encode, identity, load_scope_query, pair_scores
from ai.equivalence_holdout import reserve, metrics
from ai.pair_equivalence import load_pair, score_pairs
from ai.qa import normalized
from ai.semantic_observer import device_for
from ai.train_semantics import digest
from ai.versioned_feedback import components, unchanged


class PairScope:
    """Experimental comparison on question text only, not production integration."""
    def __init__(self, model, tokenizer, checkpoint, threshold=None):
        self.model, self.tokenizer, self.checkpoint = model, tokenizer, checkpoint
        self.threshold = checkpoint['selected']['threshold'] if threshold is None else threshold

    def resolve(self, question, provenance):
        if question in provenance:
            return {'kind': 'exact', 'question': question, 'similarity': 1., 'candidates': 1}
        if not provenance:
            return {'kind': 'unobserved', 'question': None, 'similarity': None, 'candidates': 0}
        names = list(provenance)
        rows = [{'question1': question, 'question2': name, 'label': 0} for name in names]
        scores = score_pairs(self.model, encode(rows, self.tokenizer, self.checkpoint['max_question']))
        eligible = [i for i, score in enumerate(scores) if score >= self.threshold]
        return {'kind': 'semantic' if len(eligible) == 1 else 'ambiguous' if eligible else 'unobserved',
                'question': names[eligible[0]] if len(eligible) == 1 else None,
                # Existing scope diagnostic field; probability here, not cosine.
                'similarity': float(torch.tensor(max(scores)).sigmoid()), 'candidates': len(eligible)}


@torch.no_grad()
def holdout(args, model, tokenizer, checkpoint):
    metadata = json.loads((args.data / 'metadata.json').read_text())
    if digest(args.archive) != metadata['archive_sha256']:
        raise ValueError('QQP archive differs')
    used = []
    for split in ('train', 'development'):
        path = args.data / f'{split}.jsonl'
        if digest(path) != metadata['sha256'][split] or digest(path) != checkpoint['hashes'][split]:
            raise ValueError('QQP training/selection provenance differs')
        used.extend(json.loads(line) for line in path.read_text().splitlines())
    diagnostic = json.loads(args.paraphrases.read_text())
    feedback = json.loads(args.feedback_report.read_text())
    diagnostic_questions = {identity(q) for q in [*diagnostic['rewrites'].values(), *diagnostic['nearby_unrelated']]}
    diagnostic_questions.update(identity(row['question']) for episode in feedback['records'] for row in episode['final'])
    if any(identity(row[key]) in diagnostic_questions for row in used for key in ('question1', 'question2')):
        raise ValueError('Diagnostic question text overlaps QQP training or selection')
    previous = json.loads(args.previous_holdout.read_text())
    old_ids = set(previous['selected_pair_ids'])
    official = archive_rows(args.archive, 'dev')
    old = [r for r in official if r['id'] in old_ids]
    if len(old) != len(old_ids):
        raise ValueError('Previous holdout identities missing')
    used.extend(old)
    rows, eligible = reserve(official, used, args.pairs, 20261018)
    blocked = {identity(r[k]) for r in used for k in ('question1', 'question2')}
    assert not any(identity(r[k]) in blocked for r in rows for k in ('question1', 'question2'))
    scores = score_pairs(model, encode(rows, tokenizer, checkpoint['max_question']))
    threshold = checkpoint['selected']['threshold']
    labels = [bool(r['label']) for r in rows]
    predictions = [s >= threshold for s in scores]
    query, qt, qc = load_scope_query(args.cosine_query, device_for(args.device))
    calibration = json.loads(args.cosine_calibration.read_text())
    selected = next(r for r in calibration['results'] if str(r['name']) == '42')
    if (digest(args.cosine_query) != selected['checkpoint_sha256']
            or calibration['development_sha256'] != checkpoint['hashes']['development']
            or qc['hashes']['core'] != checkpoint['hashes']['core']):
        raise ValueError('Cosine baseline provenance differs')
    cosine_threshold = selected['same_development_calibration']['threshold']
    pairs = encode(rows, qt, qc['limits']['max_question'])
    cosine = torch.cat([pair_scores(query, pairs[i:i+64]) for i in range(0, len(pairs), 64)]).cpu().tolist()
    cp = [s >= cosine_threshold for s in cosine]
    return {'examples': len(rows), 'eligible': eligible, 'positive_pairs': sum(labels),
        'question_disjoint_from_train_development_and_previous_holdout': True,
        'pair': metrics(labels, predictions), 'cosine': metrics(labels, cp),
        'pair_threshold': threshold, 'cosine_threshold': cosine_threshold,
        'repairs_vs_cosine': sum(p == y and c != y for p, c, y in zip(predictions, cp, labels)),
        'regressions_vs_cosine': sum(p != y and c == y for p, c, y in zip(predictions, cp, labels)),
        'records': [{**row, 'pair_logit': s, 'cosine': c} for row, s, c in zip(rows, scores, cosine, strict=True)]}


def transfer(args, model, tokenizer, checkpoint):
    report = json.loads(args.feedback_report.read_text())
    rewrites = json.loads(args.paraphrases.read_text())
    cfg = argparse.Namespace(**report['config'])
    for key in ('core', 'query', 'reader', 'eviction', 'data', 'sessions_output', 'region', 'precision_policy'):
        value = getattr(cfg, key, None)
        setattr(cfg, key, Path(value) if value else None)
    factory, qt, _, hashes, modules, before = components(cfg)
    if (hashes != report['component_hashes'] or hashes['core'] != checkpoint['hashes']['core']
            or qt.to_str() != tokenizer.to_str()):
        raise ValueError('Feedback/core provenance differs')
    threshold = None
    if getattr(args, 'scope_calibration', None):
        calibration = json.loads(args.scope_calibration.read_text())
        if (calibration.get('task') != 'pair_scope_calibration'
                or calibration['checkpoint_sha256'] != digest(args.checkpoint)
                or calibration['development_sha256'] != digest(cfg.data / 'development.jsonl')
                or calibration['core_sha256'] != hashes['core']
                or calibration['max_question'] != checkpoint['max_question']):
            raise ValueError('Pair scope calibration provenance differs')
        threshold = calibration['selected']['threshold']
    records, negatives = [], []
    for episode in report['records']:
        pipeline = factory(cfg.adapter_seed)
        pipeline.restore(episode['saved_session'], hashes['core'], hashes)
        pipeline.scope = PairScope(model, tokenizer, checkpoint, threshold)
        pipeline.session.feedback.clear(); pipeline.session.observed.clear()
        adapter_before = {k: v.clone() for k, v in pipeline.session.adapter.state_dict().items()}
        with patch.object(pipeline.archive, 'observe', side_effect=AssertionError('Generation read source')):
            for row in episode['final']:
                if row['variant'] != 'exact':
                    continue
                original = pipeline.generate(row['question'])
                assert original['answer'] == row['answer']
                question = rewrites['rewrites'][row['id']]
                generated = pipeline.generate(question)
                records.append({'episode': episode['episode'], 'id': row['id'], 'question': question,
                    'original_question': row['question'], 'target': row['target'], **generated})
            for question in rewrites['nearby_unrelated']:
                generated = pipeline.generate(question)
                frozen = pipeline.session.generate(question, use_adapter=False)
                negatives.append({'episode': episode['episode'], 'question': question,
                                  'frozen_answer': frozen, **generated})
        assert all(v.equal(adapter_before[k]) for k, v in pipeline.session.adapter.state_dict().items())
    assert unchanged(modules, before)
    return {'correct': sum(normalized(r['answer']) == normalized(r['target']) for r in records),
        'examples': len(records), 'matched': sum(r['scope']['kind'] == 'semantic' for r in records),
        'intended_matches': sum(r['scope']['question'] == r['original_question'] for r in records),
        'ambiguous': sum(r['scope']['kind'] == 'ambiguous' for r in records),
        'nearby_questions': len(negatives), 'nearby_adapted': sum(r['status'] == 'current' for r in negatives),
        'nearby_changed': sum(r['answer'] != r['frozen_answer'] for r in negatives),
        'records': records, 'nearby_unrelated': negatives,
        'source_reads': 0, 'all_original_outputs_preserved': True, 'parameters_unchanged': True}


def compare(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            compare(actual[key], expected[key])
    elif isinstance(actual, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            compare(a, b)
    elif isinstance(actual, float):
        assert abs(actual - expected) <= 2e-4, (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('runs/pair-equivalence-seed42/checkpoint.pt'))
    parser.add_argument('--data', type=Path, default=Path('data/qqp-scope'))
    parser.add_argument('--archive', type=Path, default=Path('data/benchmarks/qqp-clean.zip'))
    parser.add_argument('--previous-holdout', type=Path, default=Path('results/equivalence-independent-holdout-verified.json'))
    parser.add_argument('--cosine-query', type=Path, default=Path('runs/equivalence-query-seed42/checkpoint.pt'))
    parser.add_argument('--cosine-calibration', type=Path, default=Path('results/equivalence-pair-threshold-audit.json'))
    parser.add_argument('--feedback-report', type=Path, default=Path('results/window-feedback-test-window.json'))
    parser.add_argument('--paraphrases', type=Path, default=Path('docs/window-feedback-paraphrases.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit-report', type=Path)
    parser.add_argument('--scope-calibration', type=Path)
    parser.add_argument('--pairs', type=int, default=5000)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if args.output.exists() or args.pairs < 1:
        parser.error('Fresh output and positive pair count required')
    torch.set_num_threads(2)
    model, tokenizer, checkpoint = load_pair(args.checkpoint, device_for(args.device))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    hashes = {key: digest(getattr(args, key)) for key in ('checkpoint', 'archive', 'previous_holdout',
              'cosine_query', 'cosine_calibration', 'feedback_report', 'paraphrases')}
    if args.scope_calibration:
        hashes['scope_calibration'] = digest(args.scope_calibration)
    report = {'hashes': hashes, 'selected_step': checkpoint['step'],
              'qqp': holdout(args, model, tokenizer, checkpoint),
              'transfer': transfer(args, model, tokenizer, checkpoint)}
    assert all(v.equal(before[k]) for k, v in model.state_dict().items())
    report['pair_parameters_unchanged'] = True
    if args.audit_report:
        compare(report, json.loads(args.audit_report.read_text()))
        result = {'status': 'passed', 'report_sha256': digest(args.audit_report),
                  'qqp_pairs': len(report['qqp']['records']), 'transfer_questions': len(report['transfer']['records'])
                  + len(report['transfer']['nearby_unrelated']), 'all_results_reloaded_identically': True}
    else:
        result = report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({group: {k: v for k, v in report[group].items() if k not in ('records', 'nearby_unrelated')}
                      for group in ('qqp', 'transfer')}), flush=True)


if __name__ == '__main__':
    main()
