"""Audit saved independent window/precision runs, source ranges, and paired outcomes."""

import argparse
import json
import math
from pathlib import Path

import torch

from ai.precision_observer import load_cache
from ai.qa import normalized
from ai.train_semantics import digest


def paired(candidate, control):
    wins = losses = 0
    for a, b in zip(candidate, control, strict=True):
        assert (a['id'], a['target']) == (b['id'], b['target'])
        current = normalized(a['answer']) == normalized(a['target'])
        previous = normalized(b['answer']) == normalized(b['target'])
        wins += current and not previous
        losses += previous and not current
    discordant = wins + losses
    p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant)
    return {'wins': wins, 'losses': losses, 'net': wins - losses,
            'difference': (wins - losses) / len(candidate), 'two_sided_binomial_p': p}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trained', type=Path, default=Path('results/window-query-seed42-trained-validation.json'))
    parser.add_argument('--initial', type=Path, default=Path('results/window-query-seed42-init-validation.json'))
    parser.add_argument('--runtime', type=Path, default=Path('results/window-precision-seed42-runtime.json'))
    parser.add_argument('--cached', type=Path, default=Path('results/window-precision-seed42-cached.json'))
    parser.add_argument('--cache', type=Path, default=Path('data/sciq-window-precision-seed42'))
    parser.add_argument('--old-baseline', type=Path, default=Path('results/token-query-seed42.json'))
    parser.add_argument('--output', type=Path, default=Path('results/window-observer-audit.json'))
    args = parser.parse_args()
    trained, initial, live, cached, old = [json.loads(path.read_text()) for path in
                                         (args.trained, args.initial, args.runtime, args.cached, args.old_baseline)]
    cache, metadata = load_cache(args.cache, 'validation', torch.device('cpu'))
    assert cached['cache_metadata_sha256'] == digest(args.cache / 'metadata.json')
    for name in ('query', 'region', 'reader'):
        assert live['hashes'][name] == trained['sha256'][name]
    assert live['hashes']['policy'] == cached['checkpoint_sha256']
    assert live['hashes']['validation'] == trained['sha256']['data'] == metadata['splits']['validation']['data_sha256']
    assert all(report['shared_weights_unchanged'] for report in (live, trained, initial))
    source_rows = {row['id']: row for row in cache['records'] if row['mode'] == 'learned'}
    actions = {row['id']: row for row in cached['decisions'] if row['mode'] == 'learned'}
    n = len(live['records'])
    assert n == len(source_rows) == len(actions) == len(trained['records']['window']) == len(old['records'])
    log = iter(live['source_read_log'])
    max_score_error = 0.
    for i, row in enumerate(live['records']):
        reference = source_rows[row['id']]
        for mode, other_mode in (('coarse', 'window'), ('fine', 'fine')):
            saved = trained['records'][other_mode][i]
            assert saved['id'] == row['id'] and saved['target'] == row['target'] == reference['answer']
            for key in ('answer', 'accepted', 'source', 'tokens'):
                assert row[mode][key] == saved[key] == reference[mode][key], (row['id'], mode, key)
        for mode, previous in (('prefix', 'coarse'), ('fine', 'fine')):
            assert old['records'][i]['id'] == row['id']
            for key in ('answer', 'accepted', 'source', 'tokens'):
                assert trained['records'][mode][i][key] == old['records'][i][previous][key]
        adaptive = row['adaptive']
        assert adaptive['upgrade'] == actions[row['id']]['upgrade']
        max_score_error = max(max_score_error, abs(adaptive['precision_score'] - actions[row['id']]['score']))
        selected = row['fine'] if adaptive['upgrade'] else row['coarse']
        for key in ('answer', 'accepted', 'source', 'tokens'):
            assert adaptive[key] == selected[key]
        first = next(log)
        assert first == trained['records']['window'][i]['range']
        cost = first['tokens']
        if adaptive['upgrade']:
            upgrade = next(log)
            assert upgrade == trained['records']['fine'][i]['range']
            cost += upgrade['tokens']
        assert adaptive['reader_evidence_tokens'] == cost
        assert next(log) == trained['records']['fine'][i]['range']
    assert next(log, None) is None
    assert max_score_error < 2e-4
    for mode, cache_mode in (('coarse', 'coarse'), ('fine', 'single_fine'), ('adaptive', 'adaptive')):
        for key in ('exact_match', 'f1', 'reader_tokens'):
            equivalent = 'reader_evidence_tokens' if key == 'reader_tokens' else key
            assert abs(live['measurements'][mode][key] - cached['measurements']['learned'][cache_mode][equivalent]) < 1e-10
    charged = live['measurements']['adaptive']['reader_tokens'] + live['measurements']['fine']['reader_tokens']
    assert charged == sum(entry['tokens'] for entry in live['source_read_log'])
    comparisons = {
        'trained_vs_prefix': paired(trained['records']['window'], trained['records']['prefix']),
        'trained_vs_initial': paired(trained['records']['window'], initial['records']['window']),
        'trained_vs_shuffled_region': paired(trained['records']['window'], trained['records']['shuffled_region']),
    }
    report = {'status': 'passed', 'questions': n, 'source_calls': len(live['source_read_log']),
              'all_cached_actions_match_live': True, 'original_prefix_full_answers_reproduced': True,
              'window_and_full_predictions_match_independent_live_reload': True,
              'max_batched_vs_single_precision_score_error': max_score_error,
              'total_actual_reader_tokens': charged, 'comparisons': comparisons,
              'index': {key: trained[key] for key in ('document_index_tokens', 'region_index_tokens', 'index_tokens')},
              'inputs_sha256': {name: digest(getattr(args, name)) for name in
                               ('trained', 'initial', 'runtime', 'cached', 'old_baseline')},
              'limitation': 'Single regional seed, reused validation, uncorrected exploratory paired tests; no closed-book or cross-domain evidence.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
