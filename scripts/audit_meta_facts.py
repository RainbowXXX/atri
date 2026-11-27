"""Rebuild synthetic task sampling and audit fixed meta-learning checkpoints/probes."""

import argparse
import json
from pathlib import Path
import random

import torch

from ai.equivalence_query import identity
from ai.generate import load_core
from ai.meta_facts import load_initialization
from ai.online_facts import FactSession
from ai.qa import normalized, read_split
from ai.train_semantics import digest


def read(path):
    return json.loads(Path(path).read_text())


def reconstruct_tasks(pairs, answers, count, facts, seed):
    rng, reconstructed = random.Random(seed), []
    for _ in range(count):
        available = pairs.copy()
        rng.shuffle(available)
        selected, seen = [], set()
        for row in available:
            keys = {identity(row[k]) for k in ('question1', 'question2')}
            if keys.isdisjoint(seen):
                selected.append(row)
                seen |= keys
            if len(selected) == facts:
                break
        labels = rng.sample(answers, facts)
        task = []
        for row, label in zip(selected, labels, strict=True):
            support, query = ((row['question1'], row['question2']) if rng.randrange(2)
                              else (row['question2'], row['question1']))
            task.append({'id': row['id'], 'support': support, 'query': query, 'answer': label})
        reconstructed.append(task)
    return reconstructed


def reconstruct_corrections(sequence, answers, seed):
    rng = random.Random(seed)
    for task in sequence:
        index = rng.randrange(len(task))
        used = {r['answer'] for r in task}
        task[index]['corrected_answer'] = rng.choice([a for a in answers if a not in used])
    return sequence


def audit(args):
    if args.output.exists():
        raise ValueError('Fresh audit output required')
    protocol = read(args.run / 'protocol.json')
    config = protocol['config']
    core = load_core(Path(config['core']), torch.device('cpu')).requires_grad_(False)
    assert digest(Path(config['core'])) == protocol['core_sha256']
    tokenizer = core.text_tokenizer
    pairs, questions = {}, {}
    for split in ('train', 'development'):
        path = Path(config['pairs']) / (split + '.jsonl')
        assert digest(path) == protocol[split + '_sha256']
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        pairs[split] = [r for r in rows if r['label'] == 1
                        and identity(r['question1']) != identity(r['question2'])
                        and all(0 < len(tokenizer.encode(r[k]).ids) <= config['max_question']
                                for k in ('question1', 'question2'))]
        questions[split] = {identity(r[k]) for r in pairs[split] for k in ('question1', 'question2')}
        assert len(pairs[split]) == protocol['eligible_pairs'][split]
    assert not questions['train'] & questions['development']
    science_questions = {identity(r['question']) for split in ('train', 'development', 'validation', 'test')
                         for r in read_split(Path(config['data']), split)}
    rewrites = read('docs/window-feedback-paraphrases.json')
    science_questions.update(identity(q) for q in rewrites['rewrites'].values())
    science_questions.update(identity(q) for q in rewrites['nearby_unrelated'])
    assert not questions['train'] & science_questions
    answer_path = Path(config['data']) / 'train.jsonl'
    assert digest(answer_path) == protocol['answer_train_sha256']
    answers = sorted({r['answer'].strip() for r in read_split(Path(config['data']), 'train')
                      if 0 < len(tokenizer.encode(' ' + r['answer']).ids) <= config['max_answer']})
    assert len(answers) == protocol['answer_strings']
    reconstructed = reconstruct_tasks(pairs['train'], answers, config['steps'], config['facts'], config['seed'])
    version_feedback = bool(config.get('correction') or config.get('repeat_feedback'))
    if version_feedback:
        reconstruct_corrections(reconstructed, answers, config['correction_seed'])
        if config.get('repeat_feedback'):
            for task in reconstructed:
                for row in task:
                    if 'corrected_answer' in row:
                        row['corrected_answer'] = row['answer']
    assert reconstructed == protocol['trajectory']
    assert len(protocol['metrics']) == config['steps']
    assert [r['step'] for r in protocol['metrics']] == list(range(1, config['steps'] + 1))
    assert protocol['inner_updates_each'] == config['steps'] * config['inner_steps'] * (config['facts'] + int(version_feedback))
    states = {}
    for kind in ('base', 'candidate', 'control'):
        path = args.run / (kind + '.pt')
        assert digest(path) == protocol['checkpoint_sha256'][kind]
        checkpoint = load_initialization(path, core, protocol['core_sha256'])
        states[kind] = checkpoint['adapter']
        assert sum(v.numel() for v in states[kind].values()) == protocol['parameters_each']
        if kind != 'base':
            assert all(int(v['step']) == config['steps'] for v in checkpoint['optimizer']['state'].values())
            assert checkpoint['optimizer']['param_groups'][0]['lr'] == config['outer_lr']
            assert any(not torch.equal(v, states['base'][k]) for k, v in states[kind].items())
        if config.get('zero_output_init'):
            assert checkpoint['zero_output_init']
            assert torch.count_nonzero(states[kind]['up.weight']) == 0
            if kind != 'base':
                assert len(checkpoint['optimizer']['state']) == 1
                assert protocol['outer_parameters_each'] == states[kind]['down.weight'].numel()
    initial = FactSession(core, 'recurrent', rank=config['rank'], seed=config['adapter_seed'])
    assert all(torch.equal(v, initial.adapter.state_dict()[k]) for k, v in states['base'].items())
    comparisons, hashes = {}, {}
    for split in ('development', 'science'):
        path = Path(f'results/{args.prefix}-{split}.json')
        reload_path = Path(f'results/{args.prefix}-{split}-reload.json')
        original, restored = read(path), read(reload_path)
        for key in ('records', 'measurements', 'shared_parameters_unchanged',
                    'feedback_stores_cleared_before_probes', 'protocol_sha256'):
            assert original[key] == restored[key], (split, key)
        assert restored['protocol_sha256'] == digest(args.run / 'protocol.json')
        assert restored['shared_parameters_unchanged'] and restored['feedback_stores_cleared_before_probes']
        if split == 'development':
            assert original['tasks'] == restored['tasks']
            expected_tasks = reconstruct_tasks(pairs['development'], answers,
                original['config']['episodes'], original['config'].get('evaluation_facts') or config['facts'], original['config']['seed'])
            if original['config'].get('evaluation_correction'):
                reconstruct_corrections(expected_tasks, answers, original['config']['evaluation_correction_seed'])
            assert original['tasks'] == expected_tasks
            assert {identity(r[k]) for task in original['tasks'] for r in task
                    for k in ('support', 'query')} <= questions['development']
        else:
            assert original['nearby_unrelated'] == restored['nearby_unrelated']
            for session_path, expected in restored['feedback_sessions_sha256'].items():
                assert digest(Path(session_path)) == expected
            if config['adapter_seed'] == 42:
                historical = read('results/recurrent-window-paraphrases.json')
                base = {(r['episode'], r['id']): r['query_answer'] for r in original['records'] if r['kind'] == 'base'}
                assert all(base[r['episode'], r['id']] == r['raw_adapter_answer'] for r in historical['records'])
        selected = {kind: [r for r in original['records'] if r['kind'] == kind]
                    for kind in ('candidate', 'control')}
        wins = losses = 0
        for candidate, control in zip(selected['candidate'], selected['control'], strict=True):
            assert all(candidate[k] == control[k] for k in ('episode', 'support', 'query', 'answer'))
            a = normalized(candidate['query_answer']) == normalized(candidate['answer'])
            b = normalized(control['query_answer']) == normalized(control['answer'])
            wins += a and not b
            losses += b and not a
        comparisons[split] = {'measurements': original['measurements'],
                              'candidate_only_query_correct': wins, 'control_only_query_correct': losses}
        hashes[split] = {'original': digest(path), 'reload': digest(reload_path)}
    result = {'status': 'passed', 'task_trajectory_independently_reconstructed': True,
              'train_development_question_isolation': True, 'meta_training_science_question_overlap': 0,
              'initial_weights_and_optimizer_steps_verified': True,
              'independent_reloaded_adaptation_and_generation_identical': True,
              'historical_recurrent_base_reproduced': True if config['adapter_seed'] == 42 else None,
              'comparisons': comparisons,
              'protocol_sha256': digest(args.run / 'protocol.json'), 'probe_sha256': hashes,
              'limitation': 'Does not replay all outer optimizer updates. Synthetic answer tasks and historical science rewrites do not establish commonsense or independent final-test performance.'}
    if bool(args.initial_drift) != bool(args.initial_drift_reload):
        raise ValueError('Both initial drift reports are required')
    if args.initial_drift:
        drift = read(args.initial_drift)
        assert drift == read(args.initial_drift_reload)
        assert drift['zero_feedback_updates_and_weights_unchanged']
        assert drift['sha256']['protocol'] == digest(args.run / 'protocol.json')
        if config.get('zero_output_init'):
            assert all(r['changed_answers'] == r['max_hidden_difference'] == r['max_cell_difference'] == 0
                       for r in drift['measurements'].values())
        result['initial_drift_reload_identical'] = True
        result['initial_drift_measurements'] = drift['measurements']
        result['initial_drift_sha256'] = digest(args.initial_drift)
    if bool(args.reserved) != bool(args.reserved_reload):
        raise ValueError('Both reserved reports are required')
    if args.reserved:
        reserved, reload = read(args.reserved), read(args.reserved_reload)
        for key in ('records', 'measurements', 'tasks', 'excluded_tasks_sha256', 'eligible_evaluation_pairs'):
            assert reserved[key] == reload[key]
        assert reserved['protocol_sha256'] == reload['protocol_sha256'] == digest(args.run / 'protocol.json')
        prior_path = Path(reserved['config']['exclude_tasks'])
        assert digest(prior_path) == reserved['excluded_tasks_sha256']
        previous = read(prior_path)
        seen = {identity(r[k]) for task in previous['tasks'] for r in task for k in ('support', 'query')}
        available = [p for p in pairs['development'] if all(identity(p[k]) not in seen
                                                          for k in ('question1', 'question2'))]
        assert len(available) == reserved['eligible_evaluation_pairs']
        expected_tasks = reconstruct_tasks(available, answers, reserved['config']['episodes'],
                                          reserved['config'].get('evaluation_facts') or config['facts'], reserved['config']['seed'])
        if reserved['config'].get('evaluation_correction'):
            reconstruct_corrections(expected_tasks, answers, reserved['config']['evaluation_correction_seed'])
        assert reserved['tasks'] == expected_tasks
        assert all(identity(r[k]) not in seen for task in reserved['tasks'] for r in task for k in ('support', 'query'))
        result['reserved_questions_disjoint_and_task_sampling_reconstructed'] = True
        result['reserved_unique_pairs'] = len({r['id'] for task in reserved['tasks'] for r in task})
        result['reserved_measurements'] = reserved['measurements']
        result['reserved_sha256'] = {'original': digest(args.reserved), 'reload': digest(args.reserved_reload)}
    if bool(args.versions) != bool(args.versions_reload):
        raise ValueError('Both version task reports required')
    if args.versions:
        versions, restored = read(args.versions), read(args.versions_reload)
        for key in ('records', 'measurements', 'tasks'):
            assert versions[key] == restored[key]
        assert versions['protocol_sha256'] == restored['protocol_sha256'] == digest(args.run / 'protocol.json')
        vc = versions['config']
        assert vc['evaluation_correction']
        expected = reconstruct_tasks(pairs['development'], answers, vc['episodes'],
                                     vc.get('evaluation_facts') or config['facts'], vc['seed'])
        reconstruct_corrections(expected, answers, vc['evaluation_correction_seed'])
        assert expected == versions['tasks']
        for row in versions['records']:
            task = versions['tasks'][row['episode']]
            source = next(r for r in task if r['id'] == row['id'])
            assert row['answer'] == source.get('corrected_answer', source['answer'])
        result['version_task_sampling_and_latest_targets_verified'] = True
        result['version_measurements'] = versions['measurements']
        result['version_reports_sha256'] = {'original': digest(args.versions), 'reload': digest(args.versions_reload)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/recurrent-meta-seed42'))
    parser.add_argument('--prefix', default='recurrent-meta', help='Evaluation report prefix in results/')
    parser.add_argument('--initial-drift', type=Path)
    parser.add_argument('--initial-drift-reload', type=Path)
    parser.add_argument('--reserved', type=Path)
    parser.add_argument('--reserved-reload', type=Path)
    parser.add_argument('--versions', type=Path)
    parser.add_argument('--versions-reload', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    audit(parser.parse_args())


if __name__ == '__main__':
    main()
