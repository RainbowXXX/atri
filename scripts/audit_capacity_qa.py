"""Audit matched capacity QA checkpoints by reconstructing their sampling.

Supports unequal checkpoint steps for partial progress. A matched completed
comparison requires both planned final steps; no optimizer trajectory replay.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch

from ai.fineweb import load_corpus
from ai.qa import read_split
from ai.train_semantics import digest


def audit(plan, arm, path, bound_init):
    # Opening the file pins an atomically replaced latest.pt for this read.
    with path.open('rb') as handle:
        sha = hashlib.file_digest(handle,'sha256').hexdigest()
        handle.seek(0)
        cp = torch.load(handle,map_location='cpu',weights_only=True)
    config = cp['config']
    for key,value in plan['training'].items():
        assert config[key] == value, key
    assert config['data']==plan['data'] and config['replay_data']==plan['replay_data']
    assert config['init']==arm['init'] and config['output']==arm['output']
    assert cp['data_sha256']['initial_checkpoint']==bound_init==digest(Path(arm['init']))
    parent = torch.load(arm['init'],map_location='meta',weights_only=True)
    for key in ('width','layers','vocab_size','attention_window','ffn_width'):
        assert cp[key]==parent[key]
    assert cp['task']=='short_answer_qa' and 0<cp['step']<=plan['training']['steps']
    for name in ('train','development'):
        assert cp['data_sha256']['qa_'+name]==plan['data_sha256'][name+'.jsonl']
    for name,value in plan['replay_sha256'].items():
        assert cp['data_sha256'][name]==value
    assert cp['data_sha256']['qa_sampling']=='paired_epochs'
    rows = read_split(Path(plan['data']),'train')
    assert not {r['source_id'] for r in rows}&{r['source_id'] for r in read_split(Path(plan['data']),'development')}
    rng = random.Random(config['seed'])
    order,cursor,cycles = [],0,0
    counts = Counter()
    trace = hashlib.sha256()
    for _ in range(cp['step']*config['batch_size']):
        if cursor==len(order):
            order=list(range(2*len(rows)));rng.shuffle(order);cursor=0;cycles+=1
        event=order[cursor];cursor+=1
        index,slot=divmod(event,2)
        mode=int(bool(rows[index]['support']) and slot)
        counts[(index,mode)]+=1
        trace.update(f'{index}:{mode}\n'.encode())
    assert cp['qa_rng']==rng.getstate()
    assert cp['qa_sampler']==dict(order=order,cursor=cursor,cycles=cycles)
    docs=[d for d in load_corpus(Path(plan['replay_data']),'train',128000000) if len(d)>config['seq_length']]
    language_rng=random.Random(config['seed']);language_trace=hashlib.sha256()
    for _ in range(cp['step']*config['replay_batch_size']):
        index=language_rng.randrange(len(docs))
        offset=language_rng.randrange(len(docs[index])-config['seq_length'])
        language_trace.update(f'{index}:{offset}\n'.encode())
    assert cp['rng']==language_rng.getstate()
    assert all(int(s['step'])==cp['step'] for s in cp['optimizer']['state'].values())
    assert all(g['lr']==config['lr'] for g in cp['optimizer']['param_groups'])
    assert all(torch.isfinite(t).all() for t in cp['model'].values())
    return {'checkpoint':str(path),'checkpoint_sha256':sha,'step':cp['step'],
        'training_complete':cp['step']==plan['training']['steps'],
        'qa_events':cp['step']*config['batch_size'],'unique_qa_facts':len({i for i,m in counts}),
        'grounded_events':sum(n for (i,m),n in counts.items() if m),
        'qa_trace_sha256':trace.hexdigest(),'language_trace_sha256':language_trace.hexdigest(),
        'fineweb_targets':cp['step']*config['replay_batch_size']*config['seq_length'],
        'finite_weights_optimizer_steps_and_rng_verified':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=Path('results/capacity81-qa/plan.json'))
    parser.add_argument('--small',type=Path,required=True)
    parser.add_argument('--large',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Fresh audit output required')
    torch.set_num_threads(2)
    plan=json.loads(args.plan.read_text())
    assert digest(Path(plan['parent_plan']))==plan['parent_plan_sha256']
    execution=json.loads((args.plan.parent/'execution.json').read_text())
    assert execution['plan_sha256']==digest(args.plan)
    for directory,hashes in ((plan['data'],plan['data_sha256']),(plan['replay_data'],plan['replay_sha256'])):
        for name,expected in hashes.items():assert digest(Path(directory)/name)==expected
    results={arm['name']:audit(plan,arm,getattr(args,arm['name']),execution['initial_checkpoint_sha256'][arm['name']]) for arm in plan['arms']}
    a,b=results['small'],results['large']
    if a['step']==b['step']:
        for key in ('qa_trace_sha256','language_trace_sha256','qa_events','fineweb_targets'):
            assert a[key]==b[key]
    report={'passed':True,'plan_sha256':digest(args.plan),'models':results,
        'matched_final_training_complete':all(v['training_complete'] for v in results.values()),
        'scope':'Pinned initial/data identities, inherited architecture, independent question/mode and language-window RNG reconstruction, optimizer counters and finite weights. No full optimizer replay, cross-architecture initialization RNG equality or capability claim.'}
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(args.output.read_text())


if __name__=='__main__':main()
