"""Compare fixed correction tasks across meta-training curricula, with paired outcomes."""

import argparse
import json
import math
from pathlib import Path

from ai.qa import normalized
from ai.train_semantics import digest


def read(path):
    return json.loads(Path(path).read_text())


def paired(rows, previous):
    assert len(rows) == len(previous)
    wins = losses = 0
    for a, b in zip(rows, previous, strict=True):
        for key in ('episode', 'kind', 'id', 'support', 'query', 'answer'):
            assert a[key] == b[key], key
        x = normalized(a['query_answer']) == normalized(a['answer'])
        y = normalized(b['query_answer']) == normalized(b['answer'])
        wins += x and not y
        losses += y and not x
    n = wins + losses
    # Descriptive only: facts within episodes are correlated.
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.
    return {'correction_curriculum_only_correct': wins, 'no_correction_curriculum_only_correct': losses,
            'descriptive_exact_mcnemar_p': p}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', choices=('eight', 'repeat'), default='eight')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit output required')
    paths = {kind: Path(f'results/recurrent-meta-{kind}-versions.json') for kind in (args.baseline, 'correction')}
    reports = {kind: read(path) for kind, path in paths.items()}
    for kind, path in paths.items():
        reload = read(path.with_name(path.stem + '-reload.json'))
        for key in ('tasks', 'records', 'measurements', 'protocol_sha256'):
            assert reports[kind][key] == reload[key]
        assert reports[kind]['shared_parameters_unchanged'] and reload['shared_parameters_unchanged']
    old, new = reports[args.baseline], reports['correction']
    assert old['tasks'] == new['tasks']
    protocols = {kind: read(Path(report['config']['run']) / 'protocol.json') for kind, report in reports.items()}
    for kind, protocol in protocols.items():
        path = Path(reports[kind]['config']['run']) / 'protocol.json'
        assert digest(path) == reports[kind]['protocol_sha256']
        for name, expected in protocol['checkpoint_sha256'].items():
            assert digest(path.parent / (name + '.pt')) == expected
    x, y = protocols[args.baseline], protocols['correction']
    for key in ('core_sha256', 'train_sha256', 'development_sha256', 'answer_train_sha256', 'parameters_each'):
        assert x[key] == y[key]
    assert x['config']['facts'] == y['config']['facts'] == 8
    assert not x['config'].get('correction') and y['config']['correction']
    for key in x['config'].keys() | y['config'].keys():
        if key not in ('output', 'correction', 'repeat_feedback'):
            assert x['config'].get(key) == y['config'].get(key), key
    stripped = lambda seq: [[{k: v for k, v in row.items() if k != 'corrected_answer'}
                            for row in task] for task in seq]
    assert stripped(x['trajectory']) == stripped(y['trajectory'])
    if args.baseline == 'repeat':
        assert x['config']['repeat_feedback']
        assert x['inner_updates_each'] == y['inner_updates_each']
        for a, b in zip(x['trajectory'], y['trajectory'], strict=True):
            assert [i for i, r in enumerate(a) if 'corrected_answer' in r] == [i for i, r in enumerate(b) if 'corrected_answer' in r]
            assert all(r['corrected_answer'] == r['answer'] for r in a if 'corrected_answer' in r)
            assert all(r['corrected_answer'] != r['answer'] for r in b if 'corrected_answer' in r)
    summaries = {}
    for kind in ('base', 'candidate', 'control'):
        a = [r for r in new['records'] if r['kind'] == kind]
        b = [r for r in old['records'] if r['kind'] == kind]
        summaries[kind] = {'without_correction_curriculum': old['measurements'][kind],
                           'with_correction_curriculum': new['measurements'][kind], 'paired': paired(a, b)}
        if kind == 'base':
            assert a == b
    episodes = []
    for episode in range(len(new['tasks'])):
        score = {}
        for curriculum, report in reports.items():
            score[curriculum] = sum(normalized(r['query_answer']) == normalized(r['answer'])
                                    for r in report['records'] if r['kind'] == 'candidate' and r['episode'] == episode)
        episodes.append({'episode': episode, **score})
    output = {'status': 'passed', 'same_base_tasks_and_fixed_evaluation': True,
              'independent_reloaded_adaptation_identical': True,
              'base_outputs_identical_across_curricula': True,
              'inner_training_updates': {k: v['inner_updates_each'] for k, v in protocols.items()},
              'baseline': args.baseline,
              'same_inner_update_counts': x['inner_updates_each'] == y['inner_updates_each'],
              'comparisons': summaries, 'candidate_episode_scores': episodes,
              'sha256': {k: digest(p) for k, p in paths.items()},
              'limitation': ('One initialization seed; historical QQP development; random answer strings. '
                            + ('Matched update counts, but changed targets can have different token lengths. '
                               if args.baseline == 'repeat' else 'Correction training adds updates, so training amount is confounded. ')
                            + 'Paired fact p-values are descriptive because facts share sessions.')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
