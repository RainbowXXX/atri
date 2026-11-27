"""Audit matched SciQ training and reload every downstream answer/choice score."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

from ai.fineweb import load_corpus
from ai.generate import load_core
from ai.qa import read_split, prompt_tokens, generate_answers, generate_answer, answer_metrics, paired_comparison
from ai.train_semantics import digest
from evaluate_timescales import choices


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output required')
    torch.set_num_threads(4)
    report=json.loads(args.report.read_text())
    contrast=report.get('contrast','pretraining')
    a,b=[torch.load(report['models'][k]['checkpoint'],map_location='cpu',weights_only=True) for k in ('base','long')]
    ignored={'output','init'} | ({'qa_sampling'} if contrast=='sampling' else set())
    assert {k:v for k,v in a['config'].items() if k not in ignored}=={k:v for k,v in b['config'].items() if k not in ignored}
    ignored_hashes={'initial_checkpoint'} | ({'qa_sampling'} if contrast=='sampling' else set())
    assert {k:v for k,v in a['data_sha256'].items() if k not in ignored_hashes}=={k:v for k,v in b['data_sha256'].items() if k not in ignored_hashes}
    if contrast=='sampling':
        assert a['config']['init']==b['config']['init']
        assert a['config'].get('qa_sampling','iid')=='iid'
        assert b['config']['qa_sampling']=='paired_epochs'
        assert b['data_sha256']['qa_sampling']=='paired_epochs'
    else:
        assert a['qa_rng']==b['qa_rng']
    assert a['rng']==b['rng']
    assert torch.equal(a['torch_rng'],b['torch_rng'])
    assert all(torch.equal(x,y) for x,y in zip(a['cuda_rng'],b['cuda_rng']))
    assert [(k,v.shape) for k,v in a['model'].items()]==[(k,v.shape) for k,v in b['model'].items()]
    c=a['config'];data=Path(c['data'])
    rows=read_split(data,'train')
    for split in ('development','validation','test'):
        other=read_split(data,split)
        assert not {r['source_id'] for r in rows}&{r['source_id'] for r in other}
    q_rng=random.Random(c['seed']);f_rng=random.Random(c['seed'])
    seen=set();grounded=0;trace=hashlib.sha256()
    replay=load_corpus(Path(c['replay_data']),'train',128000000)
    replay=[d for d in replay if len(d)>c['seq_length']]
    for _ in range(c['steps']):
        for _ in range(c['batch_size']):
            i=q_rng.randrange(len(rows))
            use=bool(rows[i]['support']) and q_rng.random()<c['grounded_rate']
            seen.add(i);grounded+=int(use)
            trace.update(f'{i}:{int(use)}\n'.encode())
        for _ in range(c['replay_batch_size']):
            doc=f_rng.choice(replay);f_rng.randrange(len(doc)-c['seq_length'])
    assert q_rng.getstate()==a['qa_rng'] and f_rng.getstate()==a['rng']
    sampling=None
    if contrast=='sampling':
        # Reconstruct the event shuffle directly, independently of the sampler
        # implementation used by training. Both slots for unsupported rows
        # resolve to closed-book mode.
        epoch_rng=random.Random(c['seed']);order=[];cursor=0;cycles=0
        counts=[[0,0] for _ in rows];epoch_trace=hashlib.sha256()
        event_times={identity:[] for identity in ('train:138','train:10697')}
        for event_number in range(c['steps']*c['batch_size']):
            if cursor==len(order):
                order=list(range(2*len(rows)));epoch_rng.shuffle(order);cursor=0;cycles+=1
            event=order[cursor];cursor+=1
            i=event//2;mode=int(bool(event%2 and rows[i]['support']))
            counts[i][mode]+=1;epoch_trace.update(f'{i}:{mode}\n'.encode())
            if rows[i]['id'] in event_times:
                event_times[rows[i]['id']].append(dict(step=event_number//c['batch_size']+1,mode=mode))
        assert epoch_rng.getstate()==b['qa_rng']
        assert b['qa_sampler']==dict(order=order,cursor=cursor,cycles=cycles)
        completed=(c['steps']*c['batch_size'])//(2*len(rows))
        for row,count in zip(rows,counts):
            if row['support']:
                assert all(completed<=n<=completed+1 for n in count)
            else:
                assert count[1]==0 and 2*completed<=count[0]<=2*completed+2
        sampling=dict(completed_cycles=completed,active_cycle=cycles,cursor=cursor,
            trace_sha256=epoch_trace.hexdigest(),counts_by_id={row['id']:count for row,count in zip(rows,counts)},
            diagnostic_fact_presentations=event_times,grounded_presentations=sum(x[1] for x in counts))
    reloads=[]
    for name,item in report['models'].items():
        cp=a if name=='base' else b
        assert cp['step']==c['steps']==8000
        assert digest(Path(cp['config']['init']))==cp['data_sha256']['initial_checkpoint']
        assert all(int(v['step'])==8000 for v in cp['optimizer']['state'].values())
        for key,filename in [('qa_train','train.jsonl'),('qa_development','development.jsonl')]:
            assert cp['data_sha256'][key]==digest(data/filename)
        for filename in ('train.pt','validation.pt','tokenizer.json'):
            assert cp['data_sha256'][filename]==digest(Path(c['replay_data'])/filename)
        path=Path(item['checkpoint'])
        assert digest(path)==item['checkpoint_sha256']
        model=load_core(path,'cuda')
        before={k:v.clone() for k,v in model.state_dict().items()}
        count=0
        for split,scored in item['qa'].items():
            cfg=scored['config']
            assert scored['checkpoint_sha256']==item['checkpoint_sha256']
            assert scored['data_sha256']==digest(data/f'{split}.jsonl')
            assert json.loads((args.report.parent/f'{name}-{split}.json').read_text())==scored
            selected=read_split(data,split)[:cfg['examples']]
            for mode in ('closed','grounded','shuffled'):
                subset=selected if mode=='closed' else [x for x in selected if x['support']]
                expected=[x for x in scored['details'] if x['mode']==mode]
                assert [(x['id'],x['question'],x['answer']) for x in subset]==[(x['id'],x['question'],x['answer']) for x in expected]
                prefixes=[prompt_tokens(x,model.text_tokenizer,mode!='closed',cfg['max_support'],cfg['max_question'],
                    subset[(i+1)%len(subset)]['support'] if mode=='shuffled' else None) for i,x in enumerate(subset)]
                actual=generate_answers(model,prefixes,cfg['max_answer'],'cuda',cfg['generation_batch_size'])
                for row,saved,(text,stop) in zip(subset,expected,actual,strict=True):
                    exact,f1=answer_metrics(text,row)
                    assert (text,stop,exact,f1)==(saved['prediction'],saved['stopped_at_eos'],saved['exact'],saved['f1'])
                count+=len(actual)
                assert scored['measurements'][mode]==dict(examples=len(actual),exact_match=sum(x['exact'] for x in expected)/len(actual),
                    token_f1=sum(x['f1'] for x in expected)/len(actual),eos_stop_rate=sum(x['stopped_at_eos'] for x in expected)/len(actual))
        for task,scored in item['benchmarks'].items():
            source=Path(scored['path']);assert digest(source)==scored['sha256']
            scored_again=choices(model,[json.loads(x) for x in source.read_text().splitlines()],'cuda')
            assert scored_again['records']==scored['records'] and scored_again['metrics']==scored['metrics']
        for q,value in item['probes'].items():
            prefix=prompt_tokens({'question':q,'support':''},model.text_tokenizer,False)
            text,stop=generate_answer(model,prefix,32,'cuda')
            assert value=={'answer':text,'stopped_at_eos':stop}
        train_by_id={r['id']:r for r in rows}
        for saved in item['training_fact_probes']:
            row=train_by_id[saved['id']]
            assert saved['reference']==row['answer']
            if saved['variant']=='original':
                assert saved['question']==row['question']
            prefix=prompt_tokens({'question':saved['question'],'support':''},model.text_tokenizer,False)
            text,stop=generate_answer(model,prefix,32,'cuda')
            exact,f1=answer_metrics(text,row)
            assert (text,stop,exact,f1)==(saved['answer'],saved['stopped_at_eos'],saved['exact'],saved['f1'])
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
        reloads.append({'model':name,'qa_answers_reloaded':count,'all_choice_scores_and_probes_exact':True})
        del model,before
    for split in ('train','development','validation'):
        assert report['comparisons'][split]==paired_comparison(report['models']['long']['qa'][split],report['models']['base']['qa'][split])
    out={'passed':True,'report_sha256':digest(args.report),'contrast':contrast,
         'matched_fineweb_rng':True,'qa_rng_matched':a['qa_rng']==b['qa_rng'],
         'qa_presentations_per_arm':c['steps']*c['batch_size'],'unique_training_questions':len(seen),
         'grounded_presentations':grounded,'qa_trace_sha256':trace.hexdigest(),
         'fineweb_target_tokens_per_arm':c['steps']*c['replay_batch_size']*c['seq_length'],
         'reloads':reloads,'limitation':'No full optimizer replay; one downstream seed; historical benchmark reuse. No normal commonsense claim.'}
    if sampling is not None:
        out['paired_sampling']=sampling
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(args.output.read_text())


if __name__=='__main__':
    main()
