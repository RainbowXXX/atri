"""Frozen comparisons of matched default/chrono FineWeb-Edu pretraining."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from ai.fineweb import WindowSampler, load_corpus, validate_tokenizer
from ai.generate import load_core, generate
from ai.multitask import _load_task, _key
from ai.train_semantics import continuation_scores, digest


@torch.no_grad()
def choices(model, rows, device):
    tokenizer = model.text_tokenizer
    records = []
    for start in range(0, len(rows), 8):
        batch = rows[start:start+8]
        for mode in ('original', 'blank', 'shuffled'):
            encoded = []
            for j, row in enumerate(batch):
                index = start+j
                ctx = row['ctx'] if mode == 'original' else '\n' if mode == 'blank' else rows[(index+1)%len(rows)]['ctx']
                if mode == 'shuffled':
                    assert ctx != row['ctx']
                encoded.append((tokenizer.encode(ctx).ids,
                                [tokenizer.encode(' '+e).ids for e in row['endings']], row['label']))
            mean = continuation_scores(model, encoded, device).cpu()
            for j, row in enumerate(batch):
                lengths = torch.tensor([len(x) for x in encoded[j][1]])
                raw = mean[j]*lengths
                records.append({'ind': row['ind'], 'mode': mode, 'label': row['label'],
                                'scores_token': mean[j].tolist(), 'scores_sum': raw.tolist(),
                                'token_correct': int(mean[j].argmax()) == row['label'],
                                'sum_correct': int(raw.argmax()) == row['label']})
    return {'metrics': {mode: {kind: sum(x[kind+'_correct'] for x in records if x['mode']==mode)/len(rows)
                              for kind in ('sum', 'token')} for mode in ('original','blank','shuffled')},
            'records': records}


@torch.no_grad()
def context_probe(model, docs, device):
    # Identical 64 targets; reset loses the preceding 192 input tokens only.
    sampler = WindowSampler(docs, 256, 73001)
    records=[]
    for _ in range(32):
        x,y = sampler.sample(8, device)
        full = model(x)[:,192:]
        reset = model(x[:,192:])
        a=F.cross_entropy(full.flatten(0,1),y[:,192:].flatten(),reduction='none').view(8,64).mean(-1)
        b=F.cross_entropy(reset.flatten(0,1),y[:,192:].flatten(),reduction='none').view(8,64).mean(-1)
        records += [{'full_loss':float(a[i]),'reset_loss':float(b[i])} for i in range(8)]
    return {'full_loss':sum(x['full_loss'] for x in records)/len(records),
            'reset_loss':sum(x['reset_loss'] for x in records)/len(records),'records':records}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--default',type=Path,required=True)
    p.add_argument('--chrono',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('data/fineweb-edu-bpe'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output required')
    torch.set_num_threads(2)
    cps=[torch.load(x,weights_only=True,map_location='cpu') for x in (args.default,args.chrono)]
    a,b=cps
    for key in ('width','layers','step','rng','torch_rng','cuda_rng'):
        if key in ('torch_rng','cuda_rng'):
            aa,bb=([a[key]],[b[key]]) if key=='torch_rng' else (a[key],b[key])
            assert len(aa)==len(bb) and all(torch.equal(x,y) for x,y in zip(aa,bb))
        else:
            assert a[key]==b[key]
    assert a['config']['chrono_max']==0 and b['config']['chrono_max']==256
    assert {k:v for k,v in a['config'].items() if k not in ('output','chrono_max')}=={k:v for k,v in b['config'].items() if k not in ('output','chrono_max')}
    assert {k:v for k,v in a['data_sha256'].items() if k!='chrono_max'}=={k:v for k,v in b['data_sha256'].items() if k!='chrono_max'}
    for cp in cps:
        validate_tokenizer(args.data,cp)
        for name in ('train.pt','validation.pt','tokenizer.json'):
            assert digest(args.data/name)==cp['data_sha256'][name]
    train=load_corpus(args.data,'train',256000000)
    docs=load_corpus(args.data,'validation',256000000)
    sampler=WindowSampler(train,256,73)
    for _ in range(a['step']):
        sampler.sample(8,'cpu')
    assert sampler.rng.getstate()==a['rng']
    piqa=[json.loads(x) for x in Path('data/benchmarks/piqa-shuffled-1024.jsonl').read_text().splitlines()]
    hella=[json.loads(x) for x in Path('data/benchmarks/hellaswag-shuffled-1024.jsonl').read_text().splitlines()]
    for task,rows,directory in [('piqa',piqa,'data/piqa-supervision'),('hellaswag',hella,'data/hellaswag-supervision-wide')]:
        supervised,_=_load_task(task,Path(directory))
        assert not {_key(task,x) for x in supervised['train']} & {_key(task,x) for x in rows}
    report={'training_sampling_rng_matched':True,'training_steps':a['step'],
            'training_target_tokens_per_arm':a['step']*8*256,'models':{},
            'benchmark_sha256':{name:digest(Path('data/benchmarks')/name) for name in ('piqa-shuffled-1024.jsonl','hellaswag-shuffled-1024.jsonl')},
            'limitation':'Historical public benchmarks; FineWeb semantic contamination not excluded. One seed, early pretraining. No normal commonsense claim.'}
    for name,path in [('default',args.default),('chrono',args.chrono)]:
        model=load_core(path,args.device)
        before={k:v.clone() for k,v in model.state_dict().items()}
        result={'checkpoint':str(path),'sha256':digest(path),'context_probe':context_probe(model,docs,args.device)}
        for task,rows in [('piqa',piqa),('hellaswag',hella)]:
            result[task]=choices(model,rows,args.device)
        result['generation']={prompt:generate(model,prompt,48,args.device) for prompt in
                              ['The capital of France is','Water freezes when','If a glass falls onto a hard floor,']}
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
        # Independent fresh model, same batch shape: reproduce every score
        # in all contexts and all 256 corpus probe windows.
        other=load_core(path,args.device)
        assert context_probe(other,docs,args.device)==result['context_probe']
        for task,rows in [('piqa',piqa),('hellaswag',hella)]:
            rerun=choices(other,rows,args.device)
            assert rerun==result[task]
        result['all_choice_scores_and_context_probe_reloaded_exact']=True
        report['models'][name]=result
        print(json.dumps({'model':name,**{task:result[task]['metrics'] for task in ('piqa','hellaswag')},
                          'context_full_loss':result['context_probe']['full_loss'],
                          'context_reset_loss':result['context_probe']['reset_loss']}),flush=True)
        del model,other,before
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
