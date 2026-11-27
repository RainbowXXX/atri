"""Run fixed capacity QA assessment twice and verify every output by reload.

Both final QA cores must exist and be bound to successful training execution.
Only generated report output paths may differ between the independent runs.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from ai.train_semantics import digest


def comparable(value):
    if isinstance(value,dict):
        return {k:comparable(v) for k,v in value.items() if k!='output'}
    if isinstance(value,list):return [comparable(v) for v in value]
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('results/capacity81-qa/plan.json'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Fresh assessment directory required')
    plan=json.loads(args.plan.read_text())
    execution=json.loads((args.plan.parent/'execution.json').read_text())
    assert execution['plan_sha256']==digest(args.plan)
    complete={s['arm']:s for s in execution['stages'] if s['state']=='completed' and s['returncode']==0}
    if set(complete)!={'small','large'}:
        raise ValueError('Both fixed QA training arms must complete before assessment')
    paths={a['name']:Path(a['output'])/'checkpoint.pt' for a in plan['arms']}
    for name,path in paths.items():assert digest(path)==complete[name]['checkpoint_sha256']
    args.output.mkdir(parents=True)
    for label in ('first','reload'):
        command=[sys.executable,'scripts/evaluate_qa_pretraining_transfer.py',
                 '--base',str(paths['small']),'--long',str(paths['large']),
                 '--contrast','capacity','--output',str(args.output/label)]
        with (args.output/f'{label}.log').open('w') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(json.dumps({'completed_assessment':label}),flush=True)
    first_path=args.output/'first/summary.json'
    reload_path=args.output/'reload/summary.json'
    first=json.loads(first_path.read_text());second=json.loads(reload_path.read_text())
    assert comparable(first)==comparable(second)
    summary={'plan_sha256':digest(args.plan),'first_report_sha256':digest(first_path),
        'reload_report_sha256':digest(reload_path),'all_assessment_outputs_reloaded_exact':True,
        'model_labels':{'base':'small','long':'large'},'comparisons':first['comparisons'],
        'scope':'Full independent model reload of QA generations, all benchmark candidate scores and fixed fact/free probes. Ignores report output path only. Language retention, inference feedback and training sampling require their separate checks.'}
    (args.output/'reload-verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    # Preserve the original model-label convention for the shared retention tool.
    source={'models':{n:{'checkpoint':str(p),'checkpoint_sha256':digest(p)} for n,p in paths.items()},
            'qa_report_sha256':digest(first_path),'plan_sha256':digest(args.plan)}
    (args.output/'preservation-source.json').write_text(json.dumps(source,indent=2)+'\n')


if __name__=='__main__':main()
