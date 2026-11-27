"""Matched downstream assessment after short versus longer language pretraining."""
import argparse
import contextlib
import io
import json
from pathlib import Path

import torch

from ai.generate import load_core
from ai.qa import evaluate, paired_comparison, prompt_tokens, generate_answer, read_split, answer_metrics
from ai.train_semantics import digest
from evaluate_timescales import choices


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--long',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--contrast',choices=('pretraining','sampling','capacity'),default='pretraining')
    args=p.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output directory required')
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    report={'models':{},'comparisons':{},'contrast':args.contrast,
            'limitation':'One downstream seed; public historical validation. Training originals measure fitting, not generalization. No benchmark label updates. '+
            ('Longer pretraining changed training duration and schedule.' if args.contrast=='pretraining' else
             'Different width/depth at matched pretraining/QA tokens; base=small, long=large; unequal FLOPs and adapter budgets. Historical pretraining has known normalized 13-word overlaps with evaluation texts (results/fineweb-edu-50k-evaluation-overlap.json); not a strictly decontaminated evaluation.' if args.contrast=='capacity' else
             'Paired epochs change coverage, order and realized mode mixture together; equal optimizer steps, not equal gradient content.')}
    for name,path in [('base',args.base),('long',args.long)]:
        scores={}
        for split,count in [('train',128),('development',256),('validation',1000)]:
            c=argparse.Namespace(checkpoint=path,output=args.output/f'{name}-{split}.json',
                data=Path('data/sciq'),split=split,examples=count,replay_data=None,
                multiple_choice=False,question_mode='original',generation_batch_size=32,
                max_support=256,max_question=96,max_answer=32)
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate(c)
            scores[split]=json.loads(c.output.read_text())
        model=load_core(path,'cuda')
        before={k:v.clone() for k,v in model.state_dict().items()}
        transfer={}
        for task,filename in [('piqa','piqa-shuffled-1024.jsonl'),('hellaswag','hellaswag-shuffled-1024.jsonl')]:
            source=Path('data/benchmarks')/filename
            rows=[json.loads(x) for x in source.read_text().splitlines()]
            transfer[task]={'path':str(source),'sha256':digest(source),**choices(model,rows,'cuda')}
        probes={}
        for q in ['What is the capital of France?','At what temperature in Celsius does water freeze?',
                  'What should a thirsty person drink?','Why does ice float on water?']:
            prefix=prompt_tokens({'question':q,'support':''},model.text_tokenizer,False)
            answer,stopped=generate_answer(model,prefix,32,'cuda')
            probes[q]={'answer':answer,'stopped_at_eos':stopped}
        train_by_id={r['id']:r for r in read_split(Path('data/sciq'),'train')}
        training_fact_probes=[]
        for identity,rewrite in [
            ('train:138','What are the boiling and freezing temperatures of water, in Celsius?'),
            ('train:10697','When ice is compared with liquid water, it is less what?')]:
            row=train_by_id[identity]
            for variant,q in [('original',row['question']),('rewrite',rewrite)]:
                prefix=prompt_tokens({'question':q,'support':''},model.text_tokenizer,False)
                answer,stopped=generate_answer(model,prefix,32,'cuda')
                exact,f1=answer_metrics(answer,row)
                training_fact_probes.append(dict(id=identity,variant=variant,question=q,
                    reference=row['answer'],answer=answer,exact=exact,f1=f1,stopped_at_eos=stopped))
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
        report['models'][name]={'checkpoint':str(path),'checkpoint_sha256':digest(path),
                                'qa':scores,'benchmarks':transfer,'probes':probes,
                                'training_fact_probes':training_fact_probes}
        print(json.dumps({'model':name,'qa':{k:v['measurements'] for k,v in scores.items()},
                          'benchmarks':{k:v['metrics'] for k,v in transfer.items()},'probes':probes}),flush=True)
        del model,before
    for split in ('train','development','validation'):
        report['comparisons'][split]=paired_comparison(report['models']['long']['qa'][split],report['models']['base']['qa'][split])
    (args.output/'summary.json').write_text(json.dumps(report,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
