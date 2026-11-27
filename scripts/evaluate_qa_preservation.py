"""Language retention and explicit recurrent feedback after QA coverage training."""
import argparse
import gc
import json
from pathlib import Path
import random

import torch

from ai.generate import load_core
from ai.fineweb import load_corpus,validate_tokenizer
from ai.subword import validation_loss,online_loss
from ai.online_facts import FactSession
from ai.qa import read_split,answer_metrics
from ai.train_semantics import digest


def probe(session,rows):
    records=[]
    for row in rows:
        for variant in ('exact','wrapped'):
            text=session.generate(row['question'],variant).strip()
            exact,f1=answer_metrics(text,row)
            records.append(dict(id=row['id'],question=row['question'],label=row['answer'],
                                variant=variant,answer=text,exact=exact,f1=f1))
    return {'metrics':{v:sum(x['exact'] for x in records if x['variant']==v)/len(rows)
                       for v in ('exact','wrapped')},'records':records}


def run(args):
    if args.output.exists() or args.sessions.exists():
        raise ValueError('Fresh report and sessions required')
    args.sessions.mkdir(parents=True)
    source=json.loads(args.report.read_text())
    torch.set_num_threads(2)
    config=argparse.Namespace(seq_length=256,batch_size=8,seed=77000,eval_batches=32,online_episodes=20)
    raw=read_split(Path('data/sciq'),'test')
    # Same word-limited population and same identities for both cores/seeds.
    eligible=[r for r in raw if len(r['answer'].split())<=2]
    selected=random.Random(77000).sample(eligible,16)
    records={}
    for name,item in source['models'].items():
        path=Path(item['checkpoint']);cp=torch.load(path,map_location='cpu',weights_only=True)
        assert digest(path)==item['checkpoint_sha256']
        model=load_core(path,'cuda').requires_grad_(False)
        before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        result={'checkpoint':str(path),'sha256':digest(path),'corpora':{},'sessions':[]}
        for corpus,directory in [('fineweb','data/fineweb-bpe'),('edu','data/fineweb-edu-bpe'),('story','data/tinystories-bpe')]:
            directory=Path(directory);validate_tokenizer(directory,cp)
            docs=load_corpus(directory,'validation',256000000)
            result['corpora'][corpus]={'validation_sha256':digest(directory/'validation.pt'),
                                      'token_loss':validation_loss(model,docs,config,'cuda')}
            if corpus=='edu':
                result['prediction_adaptation']=online_loss(model,docs,config,torch.device('cuda'))
        for episode in range(2):
            rows=selected[episode*8:(episode+1)*8]
            session=FactSession(model,kind='recurrent',seed=77000+episode,replay_capacity=8)
            stages={'initial':probe(session,rows)}
            for row in rows:
                session.observe_feedback(row['question'],row['answer'],1)
            stages['after_feedback']=probe(session,rows)
            saved=args.sessions/f'{name}-{episode}.pt'
            session.save(saved,digest(path))
            loaded=FactSession.load(model,saved,digest(path))
            loaded.feedback.clear();loaded.observed.clear()
            assert probe(loaded,rows)==stages['after_feedback']
            result['sessions'].append({'episode':episode,'rows':rows,'stages':stages,'updates':session.updates,
                'checkpoint':str(saved),'feedback_cleared_reload_exact':True})
        assert all(torch.equal(v,model.state_dict()[k].detach().cpu()) for k,v in before.items())
        assert all(p.grad is None for p in model.parameters())
        result['core_unchanged']=True
        records[name]=result
        print(json.dumps({'model':name,'corpora':result['corpora'],
            'prediction_adaptation':result['prediction_adaptation'],
            'feedback':[x['stages']['after_feedback']['metrics'] for x in result['sessions']]}),flush=True)
        del session,loaded,model,before
        gc.collect();torch.cuda.empty_cache()
    result={'source_report_sha256':digest(args.report),'config':vars(config),
        'feedback_test_split_sha256':digest(Path('data/sciq/test.jsonl')),'models':records,
        'limitation':'Historical SciQ test labels explicitly delivered as feedback, not held-out knowledge generalization. Two eight-fact episodes; wrapped uses the same question, not semantic paraphrases. No spatial bridge migration.'}
    args.output.write_text(json.dumps(result,separators=(',',':'))+'\n')


def reload(args):
    if args.output.exists():raise ValueError('Fresh output required')
    torch.set_num_threads(2)
    r=json.loads(args.report.read_text());config=argparse.Namespace(**r['config'])
    assert digest(Path('data/sciq/test.jsonl'))==r['feedback_test_split_sha256']
    eligible=[x for x in read_split(Path('data/sciq'),'test') if len(x['answer'].split())<=2]
    selected=random.Random(77000).sample(eligible,16)
    checks={}
    for name,item in r['models'].items():
        path=Path(item['checkpoint']);assert digest(path)==item['sha256']
        model=load_core(path,'cuda').requires_grad_(False)
        cp=torch.load(path,map_location='cpu',weights_only=True)
        for corpus,directory in [('fineweb','data/fineweb-bpe'),('edu','data/fineweb-edu-bpe'),('story','data/tinystories-bpe')]:
            directory=Path(directory);validate_tokenizer(directory,cp)
            assert digest(directory/'validation.pt')==item['corpora'][corpus]['validation_sha256']
            docs=load_corpus(directory,'validation',256000000)
            assert validation_loss(model,docs,config,'cuda')==item['corpora'][corpus]['token_loss']
            if corpus=='edu':assert online_loss(model,docs,config,torch.device('cuda'))==item['prediction_adaptation']
        for episode in item['sessions']:
            assert episode['rows']==selected[episode['episode']*8:(episode['episode']+1)*8]
            session=FactSession.load(model,episode['checkpoint'],digest(path))
            assert session.updates==episode['updates']==160
            assert session.observed==[dict(question=x['question'],answer=x['answer'],version=1) for x in episode['rows']]
            session.feedback.clear();session.observed.clear()
            assert probe(session,episode['rows'])==episode['stages']['after_feedback']
            initial=FactSession(model,kind='recurrent',seed=77000+episode['episode'],replay_capacity=8)
            assert probe(initial,episode['rows'])==episode['stages']['initial']
        checks[name]={'all_language_and_prediction_adaptation_exact':True,'feedback_sessions_reload_exact':True}
        del session,initial,model
        gc.collect();torch.cuda.empty_cache()
    args.output.write_text(json.dumps({'passed':True,'source_report_sha256':digest(args.report),'checks':checks},indent=2)+'\n')
    print(args.output.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('run','reload'))
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sessions',type=Path)
    args=p.parse_args()
    if args.command=='run':
        if args.sessions is None:p.error('--sessions required for run')
        run(args)
    else:reload(args)


if __name__=='__main__':main()
