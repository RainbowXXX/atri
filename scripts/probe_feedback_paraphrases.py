"""Probe stored adapter generalization without delivering any new feedback."""

import argparse
import json
from pathlib import Path

from ai.qa import normalized
from ai.train_semantics import digest
from ai.versioned_feedback import components, unchanged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=Path('results/window-feedback-test-window.json'))
    parser.add_argument('--paraphrases', type=Path, default=Path('docs/window-feedback-paraphrases.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh probe report required')
    report = json.loads(args.report.read_text())
    rewrites = json.loads(args.paraphrases.read_text())
    config = argparse.Namespace(**report['config'])
    for key in ('core', 'query', 'reader', 'eviction', 'data', 'sessions_output', 'region', 'precision_policy'):
        value = getattr(config, key, None)
        setattr(config, key, Path(value) if value else None)
    factory, _, _, hashes, modules, before = components(config)
    assert hashes == report['component_hashes']
    records, negatives = [], []
    for episode in report['records']:
        pipeline = factory(config.adapter_seed)
        pipeline.restore(episode['saved_session'], hashes['core'], hashes)
        updates = pipeline.session.updates
        old_weights = {name: value.clone() for name, value in pipeline.session.adapter.state_dict().items()}
        # Remove answer-bearing replay/audit stores before any inference probe.
        pipeline.session.feedback.clear()
        pipeline.session.observed.clear()
        for row in episode['final']:
            if row['variant'] != 'exact':
                continue
            question = rewrites['rewrites'][row['id']]
            baseline = pipeline.session.generate(question, use_adapter=False)
            raw = pipeline.session.generate(question)
            generated = pipeline.generate(question)
            records.append({'episode': episode['episode'], 'id': row['id'], 'question': question,
                            'target': row['target'], 'original_question': row['question'],
                            'original_status': row['status'], 'original_answer': row['answer'],
                            'frozen_answer': baseline, 'raw_adapter_answer': raw, **generated})
        for question in rewrites['nearby_unrelated']:
            negatives.append({'episode': episode['episode'], 'question': question,
                              'frozen_answer': pipeline.session.generate(question, use_adapter=False),
                              'raw_adapter_answer': pipeline.session.generate(question),
                              **pipeline.generate(question)})
        assert pipeline.session.updates == updates
        assert all(value.equal(old_weights[key]) for key, value in pipeline.session.adapter.state_dict().items())
        assert not pipeline.source.read_log and not pipeline.session.observed and not pipeline.session.feedback
    assert unchanged(modules, before)
    measurements = {mode: {'correct': sum(normalized(row[key]) == normalized(row['target']) for row in records),
                           'examples': len(records)}
                    for mode, key in [('frozen', 'frozen_answer'), ('raw_adapter', 'raw_adapter_answer'), ('pipeline', 'answer')]}
    output = {'measurements': measurements, 'records': records, 'nearby_unrelated': negatives,
              'all_adapter_and_shared_weights_unchanged': True, 'no_source_reads_or_feedback_updates': True,
              'sha256': {'report': digest(args.report), 'paraphrases': digest(args.paraphrases)},
              'limitation': 'Agent-authored rewrites after original experiment; no independent semantic annotations, no training on rewrite answers.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(measurements), flush=True)


if __name__ == '__main__':
    main()
