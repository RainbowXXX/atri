"""Reload language/online metrics and audit paired chrono evaluation records."""
import argparse
import json
import math
from pathlib import Path

import torch

from ai.generate import load_core
from ai.fineweb import load_corpus
from ai.subword import validation_loss, online_loss
from ai.train_semantics import digest


def paired(a,b):
    wins=sum(y and not x for x,y in zip(a,b))
    losses=sum(x and not y for x,y in zip(a,b))
    n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    return {'chrono_only_correct':wins,'default_only_correct':losses,'paired_exact_p':p,
            'accuracy_delta':(sum(b)-sum(a))/len(a)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output required')
    torch.set_num_threads(4)
    r=json.loads(args.report.read_text())
    out={'report_sha256':digest(args.report),'metrics':{},'paired':{}}
    for name,item in r['models'].items():
        path=Path(item['checkpoint'])
        assert digest(path)==item['sha256']
        assert item['all_choice_scores_and_context_probe_reloaded_exact']
        cp=torch.load(path,weights_only=True,map_location='cpu')
        c=argparse.Namespace(**cp['config'])
        docs=load_corpus(Path(c.data),'validation',256000000)
        metrics=json.loads((path.parent/'metrics.json').read_text())
        model=load_core(path,'cuda')
        loss=validation_loss(model,docs,c,'cuda')
        assert loss==metrics['validation_token_loss']
        online=online_loss(model,docs,c,torch.device('cuda'))
        assert online==metrics['online']
        assert online['shared_weights_unchanged']
        for task in ('piqa','hellaswag'):
            for mode in ('original','blank','shuffled'):
                subset=[x for x in item[task]['records'] if x['mode']==mode]
                assert len(subset)==1024
                for kind in ('sum','token'):
                    for x in subset:
                        assert x[kind+'_correct']==(max(range(len(x['scores_'+kind])),key=lambda i:x['scores_'+kind][i])==x['label'])
                    assert sum(x[kind+'_correct'] for x in subset)/1024==item[task]['metrics'][mode][kind]
        probe=item['context_probe']
        for key in ('full_loss','reset_loss'):
            assert probe[key]==sum(x[key] for x in probe['records'])/256
        out['metrics'][name]={'validation_loss_exact':loss,'online_exact':online,
                              'context_loss_increase_after_reset':probe['reset_loss']-probe['full_loss'],
                              'generation':item['generation']}
    for task in ('piqa','hellaswag'):
        out['paired'][task]={}
        for mode in ('original','blank','shuffled'):
            aa,bb=[[x for x in r['models'][name][task]['records'] if x['mode']==mode] for name in ('default','chrono')]
            assert [(x['ind'],x['label']) for x in aa]==[(x['ind'],x['label']) for x in bb]
            out['paired'][task][mode]={kind:paired([x[kind+'_correct'] for x in aa],[x[kind+'_correct'] for x in bb]) for kind in ('sum','token')}
    out['passed']=True
    out['limitation']='One optimization seed; historical validation; multiple exploratory metrics; p-values uncorrected. No complete parameter-training replay.'
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(args.output.read_text())


if __name__=='__main__':
    main()
