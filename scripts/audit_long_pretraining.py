"""Audit fixed-horizon FineWeb-Edu training and independently reload assessments."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

from ai.fineweb import load_corpus, validate_tokenizer
from ai.generate import load_core, generate
from ai.language import LSTMLanguageModel, attention_config
from ai.subword import validation_loss, online_loss, scheduled_lr
from ai.train_semantics import digest
from evaluate_timescales import choices, context_probe
from audit_timescales import paired


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--final',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise ValueError('Fresh output required')
    torch.set_num_threads(2)
    baseline=json.loads(args.baseline.read_text());final=json.loads(args.final.read_text())
    cp=torch.load(final['checkpoint'],map_location='cpu',weights_only=True)
    c=cp['config']
    assert c['init']==baseline['checkpoint']
    assert cp['data_sha256']['initial_checkpoint']==baseline['checkpoint_sha256']==digest(Path(c['init']))
    assert cp['step']==c['steps']==c['schedule_steps']==32000
    assert c['warmup_steps']==500 and c['min_lr_ratio']==.1
    assert c['batch_size']==8 and c['seq_length']==256 and c['seed']==74
    assert cp['data_sha256']['lr_schedule']==json.dumps([32000,500,.1])
    for name in ('train.pt','validation.pt','tokenizer.json'):
        assert cp['data_sha256'][name]==digest(Path(c['data'])/name)
    train=load_corpus(Path(c['data']),'train',256000000)
    eligible=[(i,doc) for i,doc in enumerate(train) if doc.numel()>=257]
    rng=random.Random(c['seed']);seen=set();windows=set();trace=hashlib.sha256()
    for _ in range(cp['step']*8):
        i,doc=rng.choice(eligible);offset=rng.randrange(doc.numel()-256)
        seen.add(i);windows.add((i,offset));trace.update(f'{i}:{offset}\n'.encode())
    assert rng.getstate()==cp['rng']
    rates=[]
    for record in cp['history']:
        rate=scheduled_lr(record['step'],c['lr'],c['schedule_steps'],c['warmup_steps'],c['min_lr_ratio'])
        assert rate==record['lr']
        rates.append(rate)
    assert all(group['lr']==rates[-1] for group in cp['optimizer']['param_groups'])
    assert all(int(state['step'])==cp['step'] for state in cp['optimizer']['state'].values())
    # No dropout or other stochastic training operations in this core. Test
    # the initialization RNG footprint separately from replaying optimizer steps.
    with torch.random.fork_rng():
        torch.manual_seed(c['seed'])
        fresh=LSTMLanguageModel(cp['width'],cp['layers'],cp['vocab_size'],**attention_config(cp))
        assert torch.equal(torch.get_rng_state(),cp['torch_rng'])
    results=[]
    for report in (baseline,final):
        path=Path(report['checkpoint'])
        assert digest(path)==report['checkpoint_sha256'] and report['shared_weights_unchanged']
        model=load_core(path,'cuda')
        before={k:v.clone() for k,v in model.state_dict().items()}
        config=argparse.Namespace(**report['config'])
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        for name,dirname in [('edu','data/fineweb-edu-bpe'),('fineweb','data/fineweb-bpe'),('story','data/tinystories-bpe')]:
            directory=Path(dirname)
            validate_tokenizer(directory,checkpoint)
            assert digest(directory/'validation.pt')==report['corpora'][name]['validation_sha256']
            assert digest(directory/'tokenizer.json')==report['corpora'][name]['tokenizer_sha256']
            docs=load_corpus(directory,'validation',256000000)
            assert validation_loss(model,docs,config,'cuda')==report['corpora'][name]['token_loss']
            if name=='edu':
                assert context_probe(model,docs,'cuda')==report['context_probe']
                assert online_loss(model,docs,config,torch.device('cuda'))==report['online']
        for task,item in report['benchmarks'].items():
            source=Path(item['path'])
            assert digest(source)==item['sha256']
            rows=[json.loads(x) for x in source.read_text().splitlines()]
            scored=choices(model,rows,'cuda')
            assert scored['records']==item['records'] and scored['metrics']==item['metrics']
        for prompt,text in report['generation'].items():
            assert generate(model,prompt,48,'cuda')==text
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
        results.append({'checkpoint':str(path),'all_assessment_outputs_reloaded_exact':True})
        del model,before
    comparisons={}
    for task in ('piqa','hellaswag'):
        comparisons[task]={}
        for mode in ('original','blank','shuffled'):
            a,b=[[x for x in r['benchmarks'][task]['records'] if x['mode']==mode] for r in (baseline,final)]
            assert [(x['ind'],x['label']) for x in a]==[(x['ind'],x['label']) for x in b]
            comparisons[task][mode]={}
            for kind in ('sum','token'):
                value=paired([x[kind+'_correct'] for x in a],[x[kind+'_correct'] for x in b])
                value['final_only_correct']=value.pop('chrono_only_correct')
                value['baseline_only_correct']=value.pop('default_only_correct')
                comparisons[task][mode][kind]=value
    metrics=json.loads((Path(final['checkpoint']).parent/'metrics.json').read_text())
    assert metrics['validation_token_loss']==final['corpora']['edu']['token_loss']
    out={'passed':True,'source_report_sha256':{str(p):digest(p) for p in (args.baseline,args.final)},
         'steps':cp['step'],'target_tokens':cp['step']*8*256,'eligible_documents':len(eligible),
         'unique_documents_sampled':len(seen),'unique_document_offsets_sampled':len(windows),
         'sampling_trace_sha256':trace.hexdigest(),'sampling_and_initialization_rng_verified':True,
         'learning_rates_and_optimizer_steps_verified':True,'reloads':results,'paired':comparisons,
         'limitation':'No full optimizer replay. Additional training and schedule change together. Historical validation; no semantic pretraining decontamination; uncorrected exploratory p-values.'}
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(args.output.read_text())


if __name__=='__main__':
    main()
