"""Local teacher question rewrites, without answers or held-out question inputs.

Structural acceptance does not certify semantic equivalence. Review the pilot
before using any accepted row as augmentation; source answers remain unchanged.
"""
import argparse
import json
from pathlib import Path
import random

import torch

from ai.qa import read_split
from ai.question_rewrites import structurally_accepted as accepted
from ai.teacher import load_teacher,provenance
from ai.train_semantics import digest

SYSTEM='Rewrite the given question using different wording. Preserve exactly what is asked, all entities, numbers, units, and conditions. Do not answer it. Output only one rewritten question, with no explanation or prefix.'
EXAMPLES=[
    ('What is the atomic number of magnesium?', 'Which atomic number belongs to magnesium?'),
    ('What type of switch opens a circuit if too much current flows through it?',
     'Which kind of switch breaks the circuit when the current is excessive?'),
    ('The length of a rectangular surface multiplied by its width is equal to what?',
     'What quantity is obtained by multiplying a rectangle\'s length by its width?'),
    ('Which chemical element is the basis of all life on earth?',
     'All life on Earth is based on which chemical element?')]



@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/sciq'))
    p.add_argument('--teacher',type=Path,default=Path('data/teachers/qwen05'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--examples',type=int,default=128)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--few-shot',action='store_true')
    args=p.parse_args()
    if args.output.exists():raise ValueError('Fresh output required')
    if min(args.examples,args.batch_size)<1:p.error('Positive sizes required')
    rows=read_split(args.data,'train')
    # Exclude prior named fact probes, before sampling and without their labels.
    rows=[r for r in rows if r['id'] not in ('train:138','train:10697')]
    rows=random.Random(77).sample(rows,min(args.examples,len(rows)))
    info=provenance(args.teacher)
    info['system_prompt']=SYSTEM
    torch.set_num_threads(2)
    model,tokenizer=load_teacher(args.teacher,torch.device('cuda'))
    records=[]
    for start in range(0,len(rows),args.batch_size):
        batch=rows[start:start+args.batch_size]
        demonstration=[message for a,b in EXAMPLES for message in
                       [dict(role='user',content=a),dict(role='assistant',content=b)]] if args.few_shot else []
        conversations=[[dict(role='system',content=SYSTEM),*demonstration,
                        dict(role='user',content=r['question'])] for r in batch]
        inputs=tokenizer.apply_chat_template(conversations,add_generation_prompt=True,tokenize=True,
            padding=True,return_dict=True,return_tensors='pt').to('cuda')
        output=model.generate(**inputs,max_new_tokens=128,do_sample=False,pad_token_id=tokenizer.pad_token_id)
        texts=tokenizer.batch_decode(output[:,inputs['input_ids'].size(1):],skip_special_tokens=True)
        for row,text in zip(batch,texts,strict=True):
            records.append(dict(id=row['id'],source_id=row['source_id'],original=row['question'],
                rewrite=text.strip(),structurally_accepted=accepted(row['question'],text)))
        print(json.dumps({'generated':len(records),'structurally_accepted':sum(x['structurally_accepted'] for x in records)}),flush=True)
    report={'teacher':info,'qa_train_sha256':digest(args.data/'train.jsonl'),
        'records':records,'sampling_seed':77,'excluded_ids':['train:138','train:10697'],
        'few_shot':args.few_shot,'demonstrations':EXAMPLES if args.few_shot else [],
        'limitation':'Train questions only; no answers/support or held-out questions supplied to teacher. Structural acceptance is not semantic verification. No student training yet.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':main()
