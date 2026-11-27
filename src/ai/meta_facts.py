"""First-order meta-learning of recurrent feedback adaptation on synthetic QQP tasks.

Assigned answers are temporary random labels, not factual QQP answers. Only the
candidate's outer loss uses the equivalent question; the matched control uses
the observed wording. No higher-order derivative is taken through Adam updates.
"""

import argparse
import copy
import json
from pathlib import Path
import random

import torch
from torch import nn

from .equivalence_query import identity
from .generate import load_core
from .online_facts import FactSession, prediction_anchors
from .qa import normalized, read_split
from .semantic_observer import device_for
from .train_semantics import digest


def example(session, question, answer):
    inputs, start, target = session.sequence(question, answer)
    return {'inputs': inputs, 'start': start, 'target': target}


def fresh(core, initialization, args):
    session = FactSession(core, 'recurrent', rank=args.rank, lr=args.inner_lr,
                          steps=args.inner_steps, seed=args.adapter_seed,
                          replay_capacity=args.facts,
                          anchor_weight=getattr(args, 'anchor_weight', 0.),
                          anchors=getattr(args, 'anchors', None),
                          anchor_batch=getattr(args, 'anchor_batch', 4))
    session.adapter.load_state_dict(initialization)
    return session


def meta_update(core, initial, optimizer, task, args, alias):
    """FOMAML: compute query gradients at adapted weights, apply to initial weights."""
    session = fresh(core, initial.state_dict(), args)
    for row in task:
        session.observe_feedback(row['support'], row['answer'], version=1)
    for row in task:
        if 'corrected_answer' in row:
            session.observe_feedback(row['support'], row['corrected_answer'], version=2)
    session.optimizer.zero_grad(set_to_none=True)
    query_loss = sum(session.example_loss(example(
        session, row['query'] if alias else row['support'], row.get('corrected_answer', row['answer']))) for row in task) / len(task)
    query_loss.backward()
    optimizer.zero_grad(set_to_none=True)
    for outer, inner in zip(initial.parameters(), session.adapter.parameters(), strict=True):
        # A zero-output initialization learns the down-projection basis only.
        # Its up projection remains zero here, but is trainable in each session.
        if not outer.requires_grad:
            continue
        if inner.grad is None or not torch.isfinite(inner.grad).all():
            raise ValueError('Missing or nonfinite query gradient')
        outer.grad = inner.grad.detach().clone()
    nn.utils.clip_grad_norm_(initial.parameters(), 1.)
    optimizer.step()
    return query_loss.item(), session.updates


def load_pairs(path, tokenizer, max_tokens):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if r['label'] == 1 and
            identity(r['question1']) != identity(r['question2']) and
            all(0 < len(tokenizer.encode(r[k]).ids) <= max_tokens for k in ('question1', 'question2'))]


def exclude_task_questions(pairs, report):
    if not report.get('tasks'):
        raise ValueError('Explicit previous development tasks required for exclusion')
    seen = {identity(r[k]) for task in report['tasks'] for r in task for k in ('support', 'query')}
    return [r for r in pairs if not any(identity(r[k]) in seen for k in ('question1', 'question2'))]


def tasks(pairs, answers, count, facts, seed):
    rng = random.Random(seed)
    for _ in range(count):
        # Disjoint wordings within each task avoid conflicting assignments.
        available, selected = list(pairs), []
        rng.shuffle(available)
        used = set()
        for pair in available:
            keys = {identity(pair[k]) for k in ('question1', 'question2')}
            if not used.intersection(keys):
                selected.append(pair)
                used.update(keys)
            if len(selected) == facts:
                break
        if len(selected) != facts:
            raise ValueError('Not enough disjoint equivalent pairs')
        labels = rng.sample(answers, facts)
        result = []
        for pair, answer in zip(selected, labels, strict=True):
            a, b = ('question1', 'question2') if rng.randrange(2) else ('question2', 'question1')
            result.append({'id': pair['id'], 'support': pair[a], 'query': pair[b], 'answer': answer})
        yield result


def correction_tasks(sequence, answers, seed, repeat_feedback=False):
    """Add one explicitly superseding answer; leave original task RNG untouched."""
    rng = random.Random(seed)
    for task in sequence:
        task = copy.deepcopy(task)
        index = rng.randrange(len(task))
        used = {r['answer'] for r in task}
        choices = [a for a in answers if a not in used]
        if not choices:
            raise ValueError('A distinct correction answer is required')
        changed = rng.choice(choices)
        task[index]['corrected_answer'] = task[index]['answer'] if repeat_feedback else changed
        yield task


def evaluate_tasks(core, states, evaluation_tasks, args):
    records = []
    for episode, task in enumerate(evaluation_tasks):
        for kind, state in states.items():
            session = fresh(core, state, args)
            for row in task:
                session.observe_feedback(row['support'], row['answer'], version=1)
            for row in task:
                if 'corrected_answer' in row:
                    session.observe_feedback(row['support'], row['corrected_answer'], version=2)
            updates = session.updates
            session.feedback.clear()
            session.observed.clear()
            for row in task:
                records.append({'episode': episode, 'kind': kind, **row,
                                **({'initial_answer': row['answer'], 'answer': row['corrected_answer']}
                                   if 'corrected_answer' in row else {}),
                                'support_answer': session.generate(row['support']),
                                'query_answer': session.generate(row['query'])})
            assert session.updates == updates
    measurements = {}
    for kind in states:
        selected = [r for r in records if r['kind'] == kind]
        measurements[kind] = {'examples': len(selected), **{
            key + '_correct': sum(normalized(r[key + '_answer']) == normalized(r['answer']) for r in selected)
            for key in ('support', 'query')}}
        if any('corrected_answer' in r for r in selected):
            for group, rows in [('corrected', [r for r in selected if 'corrected_answer' in r]),
                                ('retained', [r for r in selected if 'corrected_answer' not in r])]:
                measurements[kind][group] = {'examples': len(rows), **{
                    key + '_correct': sum(normalized(r[key + '_answer']) == normalized(r['answer']) for r in rows)
                    for key in ('support', 'query')}}
    return {'measurements': measurements, 'records': records}


def save_initialization(path, adapter, args, core_sha256, optimizer=None):
    torch.save({'task': 'recurrent_meta_initialization', 'kind': 'recurrent', 'rank': args.rank,
                'adapter': adapter.state_dict(), 'core_sha256': core_sha256,
                'tokenizer_json': args.tokenizer_json,
                'zero_output_init': getattr(args, 'zero_output_init', False),
                'optimizer': optimizer.state_dict() if optimizer else None}, path)


def load_initialization(path, core, core_sha256):
    checkpoint = torch.load(path, map_location=core.embedding.weight.device, weights_only=True)
    if (checkpoint.get('task') != 'recurrent_meta_initialization' or checkpoint.get('kind') != 'recurrent'
            or checkpoint['core_sha256'] != core_sha256
            or checkpoint['tokenizer_json'] != core.text_tokenizer.to_str()):
        raise ValueError('Meta initialization/core provenance differs')
    session = FactSession(core, 'recurrent', rank=checkpoint['rank'])
    session.adapter.load_state_dict(checkpoint['adapter'])
    if checkpoint.get('zero_output_init') and torch.count_nonzero(session.adapter.up.weight):
        raise ValueError('Zero-output initialization has nonzero up projection')
    return checkpoint


def train(args):
    if args.output.exists():
        raise ValueError('Fresh run directory required')
    torch.set_num_threads(2)
    core = load_core(args.core, device_for(args.device)).requires_grad_(False)
    before = {k: v.clone() for k, v in core.state_dict().items()}
    args.tokenizer_json = core.text_tokenizer.to_str()
    pairs = {split: load_pairs(args.pairs / (split + '.jsonl'), core.text_tokenizer, args.max_question)
             for split in ('train', 'development')}
    words = {split: {identity(r[k]) for r in rows for k in ('question1', 'question2')}
             for split, rows in pairs.items()}
    if words['train'] & words['development']:
        raise ValueError('Question leakage between meta splits')
    # Training-only science answers supply a variable short-string alphabet.
    answers = sorted({r['answer'].strip() for r in read_split(args.data, 'train')
                      if 0 < len(core.text_tokenizer.encode(' ' + r['answer']).ids) <= args.max_answer})
    if len(answers) < args.facts:
        raise ValueError('Not enough distinct answer strings')
    base = FactSession(core, 'recurrent', rank=args.rank, seed=args.adapter_seed).adapter
    models = {kind: copy.deepcopy(base) for kind in ('candidate', 'control')}
    if getattr(args, 'zero_output_init', False):
        for model in models.values():
            model.up.requires_grad_(False)
    optimizers = {k: torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=args.outer_lr)
                  for k, m in models.items()}
    args.output.mkdir(parents=True)
    core_hash = digest(args.core)
    save_initialization(args.output / 'base.pt', base, args, core_hash)
    trajectory, metrics = [], []
    sequence = tasks(pairs['train'], answers, args.steps, args.facts, args.seed)
    version_feedback = args.correction or args.repeat_feedback
    if version_feedback:
        sequence = correction_tasks(sequence, answers, args.correction_seed, args.repeat_feedback)
    for step, task in enumerate(sequence, 1):
        losses = {}
        for kind, model in models.items():
            losses[kind], updates = meta_update(core, model, optimizers[kind], task, args, kind == 'candidate')
            assert updates == args.inner_steps * (args.facts + int(version_feedback))
        trajectory.append(task)
        metrics.append({'step': step, 'query_loss': losses})
        if step == 1 or step % 25 == 0:
            print(json.dumps(metrics[-1]), flush=True)
    for kind, model in models.items():
        save_initialization(args.output / (kind + '.pt'), model, args, core_hash, optimizers[kind])
    assert all(torch.equal(v, core.state_dict()[k]) for k, v in before.items())
    assert all(p.grad is None for p in core.parameters())
    report = {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                         if k != 'tokenizer_json'},
              'core_sha256': core_hash, 'train_sha256': digest(args.pairs / 'train.jsonl'),
              'development_sha256': digest(args.pairs / 'development.jsonl'),
              'answer_train_sha256': digest(args.data / 'train.jsonl'),
              'eligible_pairs': {k: len(v) for k, v in pairs.items()},
              'answer_strings': len(answers), 'shared_parameters_unchanged': True,
              'parameters_each': sum(p.numel() for p in base.parameters()),
              'outer_parameters_each': sum(p.numel() for p in models['candidate'].parameters() if p.requires_grad),
              'inner_updates_each': args.steps * args.inner_steps * (args.facts + int(version_feedback)),
              'trajectory': trajectory, 'metrics': metrics,
              'checkpoint_sha256': {k: digest(args.output / (k + '.pt')) for k in ('base', 'candidate', 'control')},
              'limitation': 'Random short-string assignments on positive QQP pairs; first-order MAML, not exact meta-gradient. Same steps/parameters, different query token counts. No commonsense claim.'}
    (args.output / 'protocol.json').write_text(json.dumps(report, indent=2) + '\n')


def evaluate(args):
    if args.output.exists():
        raise ValueError('Fresh report required')
    if args.sessions_output and args.sessions_output.exists():
        raise ValueError('Fresh saved sessions directory required')
    torch.set_num_threads(2)
    protocol = json.loads((args.run / 'protocol.json').read_text())
    config = argparse.Namespace(**protocol['config'])
    core = load_core(Path(config.core), device_for(args.device)).requires_grad_(False)
    if digest(Path(config.core)) != protocol['core_sha256']:
        raise ValueError('Core changed')
    for key, path in [('development_sha256', Path(config.pairs) / 'development.jsonl'),
                      ('answer_train_sha256', Path(config.data) / 'train.jsonl')]:
        if digest(path) != protocol[key]:
            raise ValueError('Evaluation data changed')
    states = {kind: load_initialization(args.run / (kind + '.pt'), core, protocol['core_sha256'])['adapter']
              for kind in ('base', 'candidate', 'control')}
    for kind in states:
        if digest(args.run / (kind + '.pt')) != protocol['checkpoint_sha256'][kind]:
            raise ValueError('Initialization changed')
    # Evaluation adaptation budget is fixed independently of outer training.
    config.inner_steps = args.inner_steps
    if args.evaluation_facts is not None:
        config.facts = args.evaluation_facts
    anchor_rows = []
    config.anchor_weight, config.anchor_batch = args.anchor_weight, args.anchor_batch
    if args.anchor_weight:
        blocked = set()
        if args.feedback_report:
            feedback = json.loads(args.feedback_report.read_text())
            rewrites = json.loads(args.rewrites.read_text())
            blocked.update(identity(r['question']) for e in feedback['records'] for r in e['final'])
            blocked.update(identity(q) for q in rewrites['rewrites'].values())
            blocked.update(identity(q) for q in rewrites['nearby_unrelated'])
        eligible = [r for r in read_split(Path(config.data), 'train') if identity(r['question']) not in blocked]
        anchor_rows = random.Random(args.anchor_seed).sample(eligible, args.anchor_questions)
        config.anchors = prediction_anchors(core, [r['question'] for r in anchor_rows],
                                            args.anchor_tokens, token_trajectories=True)
    if args.sessions_output:
        if not args.feedback_report:
            raise ValueError('Saved sessions currently require a feedback report')
        args.sessions_output.mkdir(parents=True)
    before = {k: v.clone() for k, v in core.state_dict().items()}
    if args.feedback_report:
        source = json.loads(args.feedback_report.read_text())
        rewrites = json.loads(args.rewrites.read_text())
        if source['component_hashes']['core'] != protocol['core_sha256']:
            raise ValueError('Feedback core differs')
        records, sessions, session_hashes = [], [], {}
        for episode in source['records']:
            saved_path = Path(episode['saved_session']) / 'facts.pt'
            saved = torch.load(saved_path, weights_only=True, map_location='cpu')
            if (saved['core_sha256'] != protocol['core_sha256']
                    or saved['tokenizer_json'] != core.text_tokenizer.to_str()
                    or saved['steps'] != config.inner_steps):
                raise ValueError('Feedback session provenance or update budget differs')
            session_hashes[str(saved_path)] = digest(saved_path)
            for kind, state in states.items():
                session = fresh(core, state, config)
                session.replay_capacity = saved['replay_capacity']
                for feedback in saved['observed']:
                    session.observe_feedback(**feedback)
                assert session.updates == saved['updates']
                saved_session = None
                if args.sessions_output:
                    saved_session = args.sessions_output / f"{episode['episode']}-{kind}.pt"
                    session.save(saved_session, protocol['core_sha256'])
                session.feedback.clear(); session.observed.clear()
                session.anchors = []
                for row in episode['final']:
                    if row['variant'] != 'exact':
                        continue
                    records.append({'episode': episode['episode'], 'kind': kind, 'id': row['id'],
                                    'support': row['question'], 'query': rewrites['rewrites'][row['id']],
                                    'answer': row['target'], 'support_answer': session.generate(row['question']),
                                    'query_answer': session.generate(rewrites['rewrites'][row['id']]),
                                    **({'saved_session': str(saved_session)} if saved_session else {})})
                for question in rewrites['nearby_unrelated']:
                    sessions.append({'episode': episode['episode'], 'kind': kind, 'question': question,
                                     'answer': session.generate(question),
                                     'frozen_answer': session.generate(question, use_adapter=False),
                                     **({'saved_session': str(saved_session)} if saved_session else {})})
        result = {'records': records, 'nearby_unrelated': sessions,
                  'feedback_report_sha256': digest(args.feedback_report), 'rewrites_sha256': digest(args.rewrites),
                  'feedback_sessions_sha256': session_hashes}
        result['measurements'] = {kind: {'examples': len(rows := [r for r in records if r['kind'] == kind]),
            **{key + '_correct': sum(normalized(r[key + '_answer']) == normalized(r['answer']) for r in rows)
               for key in ('support', 'query')}} for kind in states}
    else:
        pairs = load_pairs(Path(config.pairs) / 'development.jsonl', core.text_tokenizer, config.max_question)
        if args.exclude_tasks:
            pairs = exclude_task_questions(pairs, json.loads(args.exclude_tasks.read_text()))
        answers = sorted({r['answer'].strip() for r in read_split(Path(config.data), 'train')
                          if 0 < len(core.text_tokenizer.encode(' ' + r['answer']).ids) <= config.max_answer})
        evaluation_tasks = list(tasks(pairs, answers, args.episodes, config.facts, args.seed))
        if args.evaluation_correction:
            evaluation_tasks = list(correction_tasks(evaluation_tasks, answers, args.evaluation_correction_seed))
        result = evaluate_tasks(core, states, evaluation_tasks, config)
        result['tasks'] = evaluation_tasks
        result['eligible_evaluation_pairs'] = len(pairs)
        result['excluded_tasks_sha256'] = digest(args.exclude_tasks) if args.exclude_tasks else None
    assert all(torch.equal(v, core.state_dict()[k]) for k, v in before.items())
    assert all(p.grad is None for p in core.parameters())
    result.update({'protocol_sha256': digest(args.run / 'protocol.json'),
                   'shared_parameters_unchanged': True, 'feedback_stores_cleared_before_probes': True,
                   'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   'anchor_question_ids': [r['id'] for r in anchor_rows],
                   'anchor_questions': [r['question'] for r in anchor_rows],
                   'anchor_train_sha256': digest(Path(config.data) / 'train.jsonl') if anchor_rows else None,
                   'limitation': 'Diagnostic adaptation, not a commonsense benchmark; no source reads. Checkpoints fixed at last outer step, not selected by these scores.'})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['measurements']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    p.add_argument('--core', type=Path, default=Path('runs/edu-qa/checkpoint.pt'))
    p.add_argument('--pairs', type=Path, default=Path('data/qqp-scope'))
    p.add_argument('--data', type=Path, default=Path('data/sciq'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--facts', type=int, default=2)
    updates = p.add_mutually_exclusive_group()
    updates.add_argument('--correction', action='store_true', help='Deliver one changed version-2 answer per training task')
    updates.add_argument('--repeat-feedback', action='store_true', help='Matched extra update with unchanged version-2 answer')
    p.add_argument('--correction-seed', type=int, default=19401)
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--inner-steps', type=int, default=5)
    p.add_argument('--inner-lr', type=float, default=.005)
    p.add_argument('--outer-lr', type=float, default=.0003)
    p.add_argument('--zero-output-init', action='store_true',
                   help='Learn only the initial down projection; keep initial up=0, train both within sessions')
    p.add_argument('--max-question', type=int, default=64)
    p.add_argument('--max-answer', type=int, default=3)
    p.add_argument('--seed', type=int, default=15401)
    p.add_argument('--adapter-seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    p = sub.add_parser('evaluate')
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=32)
    p.add_argument('--evaluation-facts', type=int, help='Evaluate a fixed task size independently of meta-training size')
    p.add_argument('--evaluation-correction', action='store_true', help='Deliver one version-2 answer in each development task')
    p.add_argument('--evaluation-correction-seed', type=int, default=19402)
    p.add_argument('--inner-steps', type=int, default=20)
    p.add_argument('--seed', type=int, default=15402)
    p.add_argument('--feedback-report', type=Path)
    p.add_argument('--exclude-tasks', type=Path, help='Exclude all question wordings in a previous task report')
    p.add_argument('--anchor-weight', type=float, default=0.)
    p.add_argument('--anchor-questions', type=int, default=32)
    p.add_argument('--anchor-batch', type=int, default=2)
    p.add_argument('--anchor-tokens', type=int, default=8)
    p.add_argument('--anchor-seed', type=int, default=19011)
    p.add_argument('--sessions-output', type=Path)
    p.add_argument('--rewrites', type=Path, default=Path('docs/window-feedback-paraphrases.json'))
    p.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.command == 'train':
        if min(args.steps, args.facts, args.rank, args.inner_steps, args.inner_lr,
               args.outer_lr, args.max_question, args.max_answer) <= 0:
            parser.error('Positive training settings required')
        train(args)
    else:
        if min(args.episodes, args.inner_steps) <= 0:
            parser.error('Positive evaluation settings required')
        if args.evaluation_facts is not None and (args.evaluation_facts < 1 or args.feedback_report):
            parser.error('Positive evaluation facts applies only to development tasks')
        if args.exclude_tasks and args.feedback_report:
            parser.error('Task exclusion applies only to development tasks')
        if args.evaluation_correction and args.feedback_report:
            parser.error('Development correction flag cannot change a saved feedback sequence')
        if args.anchor_weight < 0 or min(args.anchor_questions, args.anchor_batch, args.anchor_tokens) <= 0:
            parser.error('Nonnegative anchor weight and positive anchor sizes required')
        evaluate(args)


if __name__ == '__main__':
    main()
