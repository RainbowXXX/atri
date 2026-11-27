"""Compare matched source streams and audit regional feedback delivery boundaries."""

import argparse
import json
from pathlib import Path

from ai.qa import normalized, read_split
from ai.semantic_observer import support_identity
from ai.train_semantics import digest


def exact(rows):
    return sum(normalized(row['answer']) == normalized(row['target'])
               for row in rows if row.get('variant', 'exact') == 'exact')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', default='results/window-feedback-test', type=Path)
    args = parser.parse_args()
    modes = ('window', 'prefix', 'full', 'window-frozen', 'adaptive')
    paths = {mode: Path(f'{args.prefix}-{mode}.json') for mode in modes}
    reports = {mode: json.loads(path.read_text()) for mode, path in paths.items()}
    original = reports['window']
    data = Path(original['config']['data'])
    test_rows = read_split(data, 'test')
    test_sources = {support_identity(row['support']) for row in test_rows if row['support'].strip()}
    test_questions = {normalized(row['question']) for row in test_rows}
    isolation = {}
    for split in ('train', 'development', 'validation'):
        rows = read_split(data, split)
        source_overlap = len(test_sources & {support_identity(row['support']) for row in rows if row['support'].strip()})
        question_overlap = len(test_questions & {normalized(row['question']) for row in rows})
        assert source_overlap == question_overlap == 0
        isolation[split] = {'source_overlap': source_overlap, 'question_overlap': question_overlap}
    for mode, report in reports.items():
        assert report['shared_parameters_unchanged']
        assert report['feedback_split'] == 'test'
        assert report['feedback_split_sha256'] == original['feedback_split_sha256']
        for key in ('seed', 'adapter_seed', 'episodes', 'facts', 'steps', 'capacity', 'replay_capacity', 'strategy'):
            assert report['config'][key] == original['config'][key]
        assert [[row['id'] for row in episode['acquisition']] for episode in report['records']] == [
            [row['id'] for row in episode['acquisition']] for episode in original['records']]
    # Frozen vs trainable must expose the same observations; only updates differ.
    for current, frozen in zip(original['records'], reports['window-frozen']['records'], strict=True):
        assert current['deliveries'] == frozen['deliveries']
        for a, b in zip(current['acquisition'], frozen['acquisition'], strict=True):
            for key in ('reader_answer', 'verified_feedback_delivered', 'observed_source_id',
                        'observed_version', 'reader_evidence_tokens'):
                assert a[key] == b[key]
        assert frozen['updates'] == 0
    measurements = {}
    boundary_checks = 0
    feedback_checks = 0
    for mode, report in reports.items():
        total = lambda key: sum(episode[key] for episode in report['records'])
        acquired = sum(row['status'] == 'current' for episode in report['records'] for row in episode['acquisition'])
        learned_current = sum(normalized(row['answer']) == normalized(row['target'])
                              for episode in report['records'] for row in episode['final']
                              if row['variant'] == 'exact' and row['status'] == 'current')
        corrected = sum(normalized(episode['final'][0]['answer']) == normalized(episode['final'][0]['target'])
                        for episode in report['records'])
        for episode in report['records']:
            assert sum(row['tokens'] for row in episode['deliveries']) == episode['reader_evidence_tokens']
            assert sum(row['external_tokens'] for row in episode['deliveries']) == episode['external_tokens']
            state = json.loads((Path(episode['saved_session']) / 'state.json').read_text())
            events = {(event['source_id'], event['version']): event for event in state['events']}
            from tokenizers import Tokenizer
            import torch
            query = torch.load(report['config']['query'], weights_only=True, map_location='cpu')
            tokenizer = Tokenizer.from_str(query['tokenizer_json'])
            deliveries = iter(episode['deliveries'])
            questions = [row['question'] for row in episode['acquisition']]
            actions = [*zip(questions, episode['acquisition'], strict=True),
                       *zip(questions, episode['revisits'], strict=True),
                       (questions[0], episode['first_recheck']), (questions[0], episode['second_recheck'])]
            for question, action in actions:
                packets = [next(deliveries) for _ in range(action['observations'])]
                final = packets[-1]
                event = events[(final['source_id'], final['version'])]
                encoding = tokenizer.encode(event['text'])
                start = final.get('start', 0)
                offsets = encoding.offsets[start:start+final['tokens']]
                left = min(a for a, _ in offsets) if report['config'].get('region') else 0
                right = max(b for _, b in offsets)
                delivered = [f for f in event['feedback'] if left <= f['start'] and f['end'] <= right]
                assert len(delivered) == action['verified_feedback_delivered']
                assert sum(packet['tokens'] for packet in packets) == action['reader_evidence_tokens']
                if action['updates']:
                    assert any(f['question'] == question for f in delivered)
                feedback_checks += 1
            assert next(deliveries, None) is None
            known = episode['known_before_update']
            if known:
                assert episode['stale_before_observation']['status'] == 'needs_observation'
                assert episode['stale_before_observation']['answer'] == ''
            if report['config'].get('region'):
                # Reconstruct ranges solely to verify that only wholly delivered
                # verified spans could have supplied adapter supervision.
                for delivery in episode['deliveries']:
                    event = events[(delivery['source_id'], delivery['version'])]
                    encoding = tokenizer.encode(event['text'])
                    offsets = encoding.offsets[delivery['start']:delivery['stop']]
                    left, right = min(a for a, _ in offsets), max(b for _, b in offsets)
                    assert delivery['tokens'] == delivery['stop'] - delivery['start']
                    for feedback in event['feedback']:
                        if left <= feedback['start'] and feedback['end'] <= right:
                            assert event['text'][feedback['start']:feedback['end']] == feedback['answer']
                    boundary_checks += 1
        measurements[mode] = {'facts': original['config']['episodes'] * original['config']['facts'],
                              'feedback_acquired_facts': acquired,
                              'retained_exact_correct': sum(exact(episode['retained']) for episode in report['records']),
                              'final_exact_correct': sum(exact(episode['final']) for episode in report['records']),
                              'final_current_correct': learned_current, 'corrected_questions_correct': corrected,
                              'unobserved_exact_correct': sum(exact(episode['unobserved']) for episode in report['records']),
                              **{key: total(key) for key in ('reader_evidence_tokens', 'external_tokens', 'updates',
                                                           'observations', 'cache_hits', 'document_index_tokens',
                                                           'region_index_tokens')}}
    output = {'status': 'passed', 'measurements': measurements,
              'test_isolation': isolation,
              'frozen_and_learning_observation_streams_identical': True,
              'source_range_checks': boundary_checks,
              'feedback_delivery_checks': feedback_checks,
              'report_sha256': {mode: digest(path) for mode, path in paths.items()},
              'limitations': ['Four sessions and one adapter initialization',
                              'Test labels explicitly delivered for online adaptation; not label-free learning',
                              'Answer-aligned subset and synthetic source corrections',
                              'Exact questions; no semantic or commonsense capability claim',
                              'Index/history unbounded; LRU selected here, no learned eviction advantage tested']}
    path = Path(f'{args.prefix}-comparison.json')
    path.write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
