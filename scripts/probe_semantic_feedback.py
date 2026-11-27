"""Evaluate fixed semantic provenance on existing adapters and causal source revisions."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from ai.equivalence_query import load_scope_query
from ai.provenance_scope import ProvenanceScope
from ai.qa import normalized
from ai.train_semantics import digest
from ai.versioned_feedback import components, unchanged
from ai.versioned_observer import VerifiedFeedback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=Path('results/window-feedback-test-window.json'))
    parser.add_argument('--paraphrases', type=Path, default=Path('docs/window-feedback-paraphrases.json'))
    parser.add_argument('--scope-query', type=Path, default=Path('runs/equivalence-query-seed42/checkpoint.pt'))
    parser.add_argument('--scope-calibration', type=Path, default=Path('results/equivalence-scope-calibration-seed42.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sessions-output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.sessions_output.exists():
        raise ValueError('Fresh report/session paths required')
    report, rewrites, calibration = [json.loads(path.read_text()) for path in
                                    (args.report, args.paraphrases, args.scope_calibration)]
    config = argparse.Namespace(**report['config'])
    for key in ('core', 'query', 'reader', 'eviction', 'data', 'sessions_output', 'region', 'precision_policy'):
        value = getattr(config, key, None)
        setattr(config, key, Path(value) if value else None)
    factory, tokenizer, _, hashes, modules, before = components(config)
    assert hashes == report['component_hashes']
    query, qt, q = load_scope_query(args.scope_query, next(modules[0].parameters()).device)
    if (qt.to_str() != tokenizer.to_str() or q['hashes']['core'] != hashes['core']
            or calibration['core_sha256'] != hashes['core']
            or calibration['query_sha256'] != digest(args.scope_query)
            or calibration['development_sha256'] != digest(config.data / 'development.jsonl')
            or calibration['max_question'] != q['limits']['max_question']):
        raise ValueError('Scope provenance differs')
    extended_hashes = {**hashes, 'scope_query': digest(args.scope_query),
                       'scope_calibration': digest(args.scope_calibration)}
    query_before = {key: value.clone() for key, value in query.state_dict().items()}
    threshold = calibration['selected']['threshold']
    def restored(episode):
        pipeline = factory(config.adapter_seed)
        pipeline.restore(episode['saved_session'], hashes['core'], hashes)
        pipeline.scope = ProvenanceScope(query, tokenizer, threshold, calibration['max_question'])
        return pipeline
    args.sessions_output.mkdir(parents=True)
    records, negatives, revisions, saved = [], [], [], []
    for episode in report['records']:
        pipeline = restored(episode)
        pipeline.session.observed.clear(); pipeline.session.feedback.clear()
        adapter_before = {key: value.clone() for key, value in pipeline.session.adapter.state_dict().items()}
        probes = []
        with patch.object(pipeline.archive, 'observe', side_effect=AssertionError('Generation read evidence')):
            for row in episode['final']:
                if row['variant'] != 'exact':
                    continue
                question = rewrites['rewrites'][row['id']]
                generated = pipeline.generate(question)
                records.append({'episode': episode['episode'], 'id': row['id'], 'question': question,
                                'target': row['target'], 'original_question': row['question'],
                                'frozen_answer': pipeline.session.generate(question, use_adapter=False),
                                'raw_adapter_answer': pipeline.session.generate(question), **generated})
                probes.append({'question': question, 'expected': generated})
                original = pipeline.generate(row['question'])
                assert original['answer'] == row['answer']
                probes.append({'question': row['question'], 'expected': original})
            for question in rewrites['nearby_unrelated']:
                generated = pipeline.generate(question)
                negatives.append({'episode': episode['episode'], 'question': question,
                                  'frozen_answer': pipeline.session.generate(question, use_adapter=False),
                                  'raw_adapter_answer': pipeline.session.generate(question), **generated})
                probes.append({'question': question, 'expected': generated})
        assert not pipeline.source.read_log and not pipeline.session.observed and not pipeline.session.feedback
        assert all(value.equal(adapter_before[key]) for key, value in pipeline.session.adapter.state_dict().items())
        path = args.sessions_output / str(episode['episode']) / 'current'
        pipeline.save(path, hashes['core'], extended_hashes)
        saved.append({'directory': str(path), 'probes': probes})
        # A separate restored branch preserves the original replay for adaptation.
        pipeline = restored(episode)
        row = episode['acquisition'][0]
        alias = rewrites['rewrites'][row['id']]
        known = pipeline.provenance[row['question']]
        source_id = known['source_id']
        first_event = next(event for event in pipeline.archive._events
                           if event['source_id'] == source_id and event['version'] == 1)
        before_revision = pipeline.generate(alias)
        pipeline.publish(source_id, 3, pipeline.archive.clock + 1, first_event['text'], first_event['feedback'])
        stale = pipeline.generate(alias)
        original_stale = pipeline.generate(row['question'])
        assert original_stale['status'] == 'needs_observation'
        observed_before = len(pipeline.session.observed)
        update = pipeline.observe_and_learn(alias, fine=True)
        added = pipeline.session.observed[observed_before:]
        assert all(feedback['question'] != alias for feedback in added)
        after = pipeline.generate(alias)
        canonical = pipeline.generate(row['question'])
        revision = {'episode': episode['episode'], 'question': alias, 'canonical_question': row['question'],
                    'target': row['target'], 'before_revision': before_revision, 'stale': stale,
                    'update': update, 'after': after, 'canonical_after': canonical,
                    'actual_feedback': added, 'source_read_log': pipeline.source.read_log}
        revisions.append(revision)
        path = args.sessions_output / str(episode['episode']) / 'revised'
        pipeline.save(path, hashes['core'], extended_hashes)
        saved.append({'directory': str(path), 'probes': [{'question': alias, 'expected': after},
                      {'question': row['question'], 'expected': canonical}]})
    assert unchanged(modules, before)
    assert all(value.equal(query_before[key]) for key, value in query.state_dict().items())
    metrics = {mode: sum(normalized(row[key]) == normalized(row['target']) for row in records)
               for mode, key in [('frozen_correct', 'frozen_answer'), ('raw_adapter_correct', 'raw_adapter_answer'),
                                 ('semantic_pipeline_correct', 'answer')]}
    metrics.update(examples=len(records), semantic_matches=sum(row['scope']['kind']=='semantic' for row in records),
                   correct_identity_matches=sum(row['scope']['question']==row['original_question'] for row in records),
                   ambiguous=sum(row['status']=='ambiguous_provenance' for row in records),
                   nearby_questions=len(negatives),
                   nearby_adapted=sum(row['status']=='current' for row in negatives),
                   nearby_output_changes=sum(row['answer']!=row['frozen_answer'] for row in negatives),
                   matched_stale_rejections=sum(row['stale']['status']=='needs_observation' for row in revisions),
                   revision_feedback_updates=sum(row['update']['updates']>0 for row in revisions),
                   revised_alias_correct=sum(normalized(row['after']['answer'])==normalized(row['target']) for row in revisions))
    output = {'measurements': metrics, 'records': records, 'nearby_unrelated': negatives,
              'revisions': revisions, 'saved_sessions': saved, 'component_hashes': extended_hashes,
              'scope_config': {'threshold': threshold, 'max_question': calibration['max_question']},
              'config': {key: str(value) for key, value in vars(args).items()},
              'sha256': {'original_report': digest(args.report), 'paraphrases': digest(args.paraphrases)},
              'shared_parameters_unchanged': True,
              'limitation': 'Agent-authored diagnostic paraphrases. Fixed old development threshold, no rewrite supervision; reversion branch uses explicit canonical feedback. Not independent generalization or commonsense proof.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
