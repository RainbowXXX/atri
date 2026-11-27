"""Evaluate and independently reload all rewrite78 outputs without label updates."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile

import torch

from ai.fineweb import load_corpus, validate_tokenizer
from ai.generate import load_core
from ai.qa import answer_metrics, evaluate, generate_answers, paired_comparison, prompt_tokens, read_split
from ai.subword import validation_loss
from ai.train_semantics import digest
from evaluate_timescales import choices


@torch.no_grad()
def assess(path, plan):
    root = Path(plan.get('artifact_root', 'results/rewrite78'))
    # Read the full public validation split; batch generation matches prior work.
    with tempfile.TemporaryDirectory() as temporary:
        config = argparse.Namespace(checkpoint=path, output=Path(temporary) / 'qa.json',
            data=Path('data/sciq'), split='validation', examples=plan['qa_validation_count'],
            replay_data=None, multiple_choice=False, question_mode='original',
            generation_batch_size=32, max_support=256, max_question=96, max_answer=32)
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate(config)
        qa = json.loads(config.output.read_text())
        qa['config'].pop('output')
    model = load_core(path, 'cuda').requires_grad_(False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    originals = {r['id']: r for r in read_split(Path('data/sciq'), 'train')}
    released = {r['id']: r for r in map(json.loads, (root / 'released.jsonl').read_text().splitlines())}
    probes = json.loads((root / 'probes.json').read_text())['records']
    questions = []
    for row in probes:
        for variant, question in [('original', originals[row['id']]['question']),
                                  ('teacher_rewrite', released[row['id']]['question']),
                                  ('third_wording', row['question'])]:
            questions.append((row, variant, question))
    prefixes = [prompt_tokens({**r, 'question': q}, model.text_tokenizer, False) for r, _, q in questions]
    generated = generate_answers(model, prefixes, 32, 'cuda', 32)
    records = []
    for (row, variant, question), (answer, stopped) in zip(questions, generated, strict=True):
        exact, f1 = answer_metrics(answer, row)
        records.append(dict(id=row['id'], mode=variant, question=question, answer=row['answer'],
            prediction=answer, exact=exact, f1=f1, stopped_at_eos=stopped))
    measurements = {}
    for variant in ('original', 'teacher_rewrite', 'third_wording'):
        subset = [r for r in records if r['mode'] == variant]
        measurements[variant] = dict(examples=len(subset), exact_match=sum(r['exact'] for r in subset)/len(subset),
            token_f1=sum(r['f1'] for r in subset)/len(subset), eos_stop_rate=sum(r['stopped_at_eos'] for r in subset)/len(subset))
    probe_report = {'split': 'same_fact_wording_probe', 'data_sha256': plan['probe_sha256'],
        'metric_version': qa['metric_version'], 'question_mode': 'original',
        'config': {'max_support': 256, 'max_question': 96, 'max_answer': 32},
        'measurements': measurements, 'details': records}
    benchmarks = {}
    for task in ('piqa', 'hellaswag'):
        source = Path(f'data/benchmarks/{task}-shuffled-1024.jsonl')
        rows = [json.loads(line) for line in source.read_text().splitlines()][:plan['benchmark_count']]
        benchmarks[task] = {'sha256': digest(source), **choices(model, rows, 'cuda')}
    cp = torch.load(path, map_location='cpu', weights_only=True)
    language = {}
    c = argparse.Namespace(seq_length=256, batch_size=8, seed=77000, eval_batches=32)
    for name, directory in [('fineweb','data/fineweb-bpe'), ('edu','data/fineweb-edu-bpe'), ('story','data/tinystories-bpe')]:
        directory = Path(directory)
        validate_tokenizer(directory, cp)
        docs = load_corpus(directory, 'validation', 256000000)
        language[name] = {'sha256': digest(directory / 'validation.pt'), 'loss': validation_loss(model, docs, c, 'cuda')}
    commonsense = ['What is the capital of France?', 'At what temperature in Celsius does water freeze?',
                   'What should a thirsty person drink?', 'Why does ice float on water?']
    prefixes = [prompt_tokens({'question': q, 'support': ''}, model.text_tokenizer, False) for q in commonsense]
    free = [{'question': q, 'answer': a, 'stopped_at_eos': s}
            for q, (a, s) in zip(commonsense, generate_answers(model, prefixes, 32, 'cuda', 32), strict=True)]
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert all(p.grad is None for p in model.parameters())
    return {'checkpoint': str(path), 'checkpoint_sha256': digest(path), 'qa': qa,
        'wording': probe_report, 'benchmarks': benchmarks, 'language': language,
        'commonsense_probes': free, 'core_unchanged': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'reload'))
    parser.add_argument('--plan', type=Path, default=Path('results/rewrite78/plan.json'))
    parser.add_argument('--report', type=Path, default=Path('results/rewrite78/evaluation.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output required')
    torch.set_num_threads(4)
    plan_path = args.plan
    plan = json.loads(plan_path.read_text())
    root = Path(plan.get('artifact_root', 'results/rewrite78'))
    run_prefix = plan.get('run_prefix', 'runs/rewrite78')
    for field, path in [('init_sha256', plan['init']), ('probe_sha256', root / 'probes.json'),
                        ('review_sha256',root / 'full-review.json'), ('released_sha256',root / 'released.jsonl')]:
        assert digest(Path(path)) == plan[field]
    paths = [('baseline', Path(plan['init'])), ('original', Path(f'{run_prefix}-original/checkpoint.pt')),
             ('rewrite', Path(f'{run_prefix}-rewrite/checkpoint.pt'))]
    if args.command == 'run':
        models = {}
        for name, path in paths:
            models[name] = assess(path, plan)
            item = models[name]
            print(json.dumps({'model': name, 'wording': item['wording']['measurements'],
                'validation': item['qa']['measurements'], 'language': item['language'],
                'benchmarks': {k: v['metrics'] for k, v in item['benchmarks'].items()},
                'commonsense_probes': item['commonsense_probes']}), flush=True)
        comparisons = {key: paired_comparison(models['rewrite'][key], models['original'][key]) for key in ('qa', 'wording')}
        result = {'plan_sha256': digest(plan_path), 'models': models, 'comparisons': comparisons,
            'limitation': plan['limitations'] + ' Third wording is held out only from this continuation; its pretraining overlap is unknown. Exact match can reject valid synonyms.'}
    else:
        report = json.loads(args.report.read_text())
        assert report['plan_sha256'] == digest(plan_path)
        checks = {}
        for name, path in paths:
            actual = assess(path, plan)
            assert actual == report['models'][name], f'Reload differs for {name}'
            checks[name] = {'all_qa_and_wording_generations_choice_scores_language_losses_exact': True,
                            'qa_generations': len(actual['qa']['details']), 'wording_generations': len(actual['wording']['details'])}
            print(json.dumps({'reload_verified': name}), flush=True)
        comparisons = {key: paired_comparison(report['models']['rewrite'][key], report['models']['original'][key]) for key in ('qa', 'wording')}
        assert comparisons == report['comparisons']
        result = {'passed': True, 'report_sha256': digest(args.report), 'checks': checks,
                  'scope': 'Independent model reload and full evaluation rerun, not optimizer replay or semantic verification.'}
    args.output.write_text(json.dumps(result, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
