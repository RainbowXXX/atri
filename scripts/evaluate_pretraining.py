"""Fixed, frozen pretraining assessment; no benchmark-driven checkpoint selection."""
import argparse
import json
from pathlib import Path

import torch

from ai.fineweb import load_corpus, validate_tokenizer
from ai.generate import load_core, generate
from ai.subword import validation_loss, online_loss
from ai.train_semantics import digest
from evaluate_timescales import choices, context_probe


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=74)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output required')
    torch.set_num_threads(2)
    model=load_core(args.checkpoint,args.device)
    before={k:v.clone() for k,v in model.state_dict().items()}
    config=argparse.Namespace(seed=args.seed,seq_length=256,batch_size=8,eval_batches=32,online_episodes=20)
    cp=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    datasets={name:Path(path) for name,path in [('edu','data/fineweb-edu-bpe'),('fineweb','data/fineweb-bpe'),('story','data/tinystories-bpe')]}
    report={'checkpoint':str(args.checkpoint),'checkpoint_sha256':digest(args.checkpoint),
            'config':vars(config),'corpora':{},'benchmarks':{},
            'limitation':'Historical public validation samples; no benchmark gradients or model selection. Exact cache dedup does not exclude FineWeb benchmark semantic contamination. Prediction adaptation is not factual feedback learning.'}
    for name,path in datasets.items():
        validate_tokenizer(path,cp)
        docs=load_corpus(path,'validation',256000000)
        report['corpora'][name]={'validation_sha256':digest(path/'validation.pt'),
                                 'tokenizer_sha256':digest(path/'tokenizer.json'),
                                 'token_loss':validation_loss(model,docs,config,args.device)}
        if name=='edu':
            report['context_probe']=context_probe(model,docs,args.device)
            report['online']=online_loss(model,docs,config,torch.device(args.device))
    for task,filename in [('piqa','piqa-shuffled-1024.jsonl'),('hellaswag','hellaswag-shuffled-1024.jsonl')]:
        path=Path('data/benchmarks')/filename
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        report['benchmarks'][task]={'path':str(path),'sha256':digest(path),**choices(model,rows,args.device)}
    report['generation']={text:generate(model,text,48,args.device) for text in
        ['The capital of France is','Water freezes when','If a glass falls onto a hard floor,',
         'Plants need sunlight because','People use an umbrella when']}
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    report['shared_weights_unchanged']=True
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,separators=(',',':'))+'\n')
    print(json.dumps({'checkpoint':str(args.checkpoint),'corpora':report['corpora'],
                      'benchmarks':{k:v['metrics'] for k,v in report['benchmarks'].items()},
                      'context_full':report['context_probe']['full_loss'],
                      'context_reset':report['context_probe']['reset_loss'],'online':report['online']}),flush=True)


if __name__=='__main__':
    main()
