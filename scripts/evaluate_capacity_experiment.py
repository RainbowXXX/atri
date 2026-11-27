"""Assess both completed capacity cores and independently reload all outputs.

No evaluation runs until both fixed final checkpoints exist. This keeps partial
training progress distinct from a completed capacity comparison.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys

import torch

from ai.train_semantics import digest


def readiness(plan):
    missing = []
    for arm in plan['arms']:
        checkpoint = Path(arm['output']) / 'checkpoint.pt'
        if not checkpoint.exists():
            missing.append({'arm':arm['name'], 'reason':'fixed final checkpoint does not exist',
                            'checkpoint':str(checkpoint)})
            continue
        cp = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if cp['step'] != plan['training']['steps']:
            missing.append({'arm':arm['name'], 'reason':'final checkpoint has wrong step', 'step':cp['step']})
        del cp
    return missing


def paired(left, right):
    assert len(left) == len(right) and left
    wins = sum(b and not a for a,b in zip(left,right,strict=True))
    losses = sum(a and not b for a,b in zip(left,right,strict=True))
    n = wins + losses
    p = min(1.,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n)
    return {'examples':len(left), 'small_accuracy':sum(left)/len(left),
            'large_accuracy':sum(right)/len(right), 'large_only_correct':wins,
            'small_only_correct':losses, 'paired_exact_p':p}


def compare(plan_path, directory):
    plan = json.loads(plan_path.read_text())
    reports, audits = {}, {}
    for arm in plan['arms']:
        name = arm['name']
        report_path, audit_path = directory/f'{name}-assessment.json', directory/f'{name}-audit.json'
        report, audit = json.loads(report_path.read_text()), json.loads(audit_path.read_text())
        assert audit['passed'] and audit['training_complete']
        assert audit['plan_sha256'] == digest(plan_path)
        assert audit['target_tokens'] == plan['targets_per_arm']
        assert audit['assessment_reload']['all_outputs_exact']
        assert audit['assessment_reload']['source_report_sha256'] == digest(report_path)
        assert report['checkpoint_sha256'] == audit['checkpoint_sha256'] == digest(Path(report['checkpoint']))
        assert report['shared_weights_unchanged'] and report['config']['seed'] == plan['post_training_evaluation']['seed']
        reports[name], audits[name] = report, audit
    small, large = reports['small'], reports['large']
    assert small['config'] == large['config']
    assert audits['small']['sampling_trace_sha256'] == audits['large']['sampling_trace_sha256']
    assert audits['small']['target_tokens'] == audits['large']['target_tokens']
    losses = {}
    for corpus in ('edu','fineweb','story'):
        a,b = small['corpora'][corpus], large['corpora'][corpus]
        assert (a['validation_sha256'],a['tokenizer_sha256']) == (b['validation_sha256'],b['tokenizer_sha256'])
        losses[corpus] = {'small':a['token_loss'], 'large':b['token_loss'], 'large_minus_small':b['token_loss']-a['token_loss']}
    comparisons = {}
    for task in ('piqa','hellaswag'):
        a,b = small['benchmarks'][task], large['benchmarks'][task]
        assert a['sha256'] == b['sha256'] == digest(Path(a['path']))
        source = [json.loads(line) for line in Path(a['path']).read_text().splitlines()]
        # Public HellaSwag ind fields are not unique in this frozen sample.
        # Preserve every source row and verify its position, id and label.
        assert len(source) == 1024
        identities = [(r['ind'],r['label']) for r in source]
        comparisons[task] = {}
        for mode in ('original','blank','shuffled'):
            subsets = []
            for item in (a,b):
                subset = [r for r in item['records'] if r['mode'] == mode]
                assert len(subset) == 1024
                assert [(r['ind'],r['label']) for r in subset] == identities
                for row in subset:
                    for kind in ('sum','token'):
                        scores = row['scores_'+kind]
                        assert all(math.isfinite(s) for s in scores)
                        assert row[kind+'_correct'] == (max(range(len(scores)),key=scores.__getitem__)==row['label'])
                for kind in ('sum','token'):
                    assert item['metrics'][mode][kind] == sum(r[kind+'_correct'] for r in subset)/len(subset)
                subsets.append(subset)
            aa,bb = subsets
            assert [(r['ind'],r['label']) for r in aa] == [(r['ind'],r['label']) for r in bb]
            comparisons[task][mode] = {kind:paired([r[kind+'_correct'] for r in aa], [r[kind+'_correct'] for r in bb])
                                        for kind in ('sum','token')}
    return {'completed_pretraining_comparison':True, 'full_goal_achieved':False,
        'plan_sha256':digest(plan_path), 'losses':losses, 'paired':comparisons,
        'checkpoint_sha256':{n:r['checkpoint_sha256'] for n,r in reports.items()},
        'report_sha256':{n:digest(directory/f'{n}-assessment.json') for n in reports},
        'audit_sha256':{n:digest(directory/f'{n}-audit.json') for n in reports},
        'benchmark_row_identity':'Pinned file SHA256 plus ordered row position/id/label. Repeated public ind values are retained; samples are not guaranteed independent by ind.',
        'generation':{n:r['generation'] for n,r in reports.items()},
        'context_probe':{n:r['context_probe'] for n,r in reports.items()},
        'online_prediction':{n:r['online'] for n,r in reports.items()},
        'limitations':plan['limitations'] + ['Multiple exploratory comparisons; p-values uncorrected. Common evaluation data and seed; no unseen-task or inference-time factual-learning claim. Matching QA and input-query integration remain separate requirements.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-ready', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    missing = readiness(plan)
    if args.check_ready:
        print(json.dumps({'ready':not missing, 'missing':missing},indent=2))
        return
    if missing:
        raise ValueError('Both fixed final checkpoints are required; training remains incomplete')
    if args.output is None:
        parser.error('--output required unless --check-ready')
    if args.output.exists():
        raise ValueError('Fresh assessment directory required')
    args.output.mkdir(parents=True)
    journal = {'plan_sha256':digest(args.plan), 'stages':[]}
    for arm in plan['arms']:
        name = arm['name']
        checkpoint = Path(arm['output'])/'checkpoint.pt'
        report_path = args.output/f'{name}-assessment.json'
        commands = [
            ('assessment',[sys.executable,'scripts/evaluate_pretraining.py','--checkpoint',str(checkpoint),
                           '--seed',str(plan['post_training_evaluation']['seed']),'--output',str(report_path)]),
            ('audit',[sys.executable,'scripts/audit_capacity_pretraining.py','--plan',str(args.plan),
                      '--arm',name,'--checkpoint',str(checkpoint),'--assessment',str(report_path),
                      '--output',str(args.output/f'{name}-audit.json')])]
        for stage,command in commands:
            record = {'arm':name,'stage':stage,'command':command,
                      'started_utc':datetime.now(timezone.utc).isoformat(), 'state':'running'}
            journal['stages'].append(record)
            journal_path = args.output/'execution.json'
            journal_path.write_text(json.dumps(journal,indent=2)+'\n')
            with (args.output/f'{name}-{stage}.log').open('w') as log:
                result = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            record.update(returncode=result.returncode, state='completed' if result.returncode==0 else 'failed',
                          ended_utc=datetime.now(timezone.utc).isoformat())
            journal_path.write_text(json.dumps(journal,indent=2)+'\n')
            if result.returncode:
                raise subprocess.CalledProcessError(result.returncode,command)
            print(json.dumps({'completed':name,'stage':stage}),flush=True)
    report = compare(args.plan,args.output)
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'losses':report['losses'],'paired':report['paired']},indent=2))


if __name__ == '__main__':
    main()
