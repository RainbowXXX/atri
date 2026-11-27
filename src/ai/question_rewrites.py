"""Question rewrite proposals and explicit, content-bound review validation.

A review is a recorded judgment, not an automated semantic equivalence proof.
The gate prevents unchecked teacher proposals from silently becoming QA labels.
"""
import json
from pathlib import Path

from .qa import normalized
from .train_semantics import digest


def structurally_accepted(original, text):
    text=text.strip()
    if not text.endswith('?') or text.count('?')!=1 or '\n' in text:
        return False
    if normalized(original)==normalized(text):
        return False
    if not 4<=len(text.split())<=max(20,2*len(original.split())):
        return False
    if any(text.lower().startswith(x) for x in ('answer:','rewritten question:','here is','the answer')):
        return False
    return True


def release_reviewed(proposal_path, review_path, training_rows, train_path):
    """Release a batch only when every structurally accepted proposal was reviewed.

    Broken or unclear items are discarded. Unknown verdicts or incomplete review
    are errors. Output labels are always taken from the pinned training source.
    No teacher-generated answer is accepted here.
    """
    proposal_path,review_path,train_path=map(Path,(proposal_path,review_path,train_path))
    proposals=json.loads(proposal_path.read_text())
    review=json.loads(review_path.read_text())
    if review.get('proposal_sha256')!=digest(proposal_path):
        raise ValueError('Review is not bound to this proposal file')
    if proposals.get('qa_train_sha256')!=digest(train_path):
        raise ValueError('Training source differs from proposals')
    if not review.get('reviewer') or not review.get('rubric'):
        raise ValueError('Named reviewer and explicit rubric required')
    source={r['id']:r for r in training_rows}
    if len(source)!=len(training_rows):raise ValueError('Duplicate training identity')
    records=proposals['records']
    if len({r['id'] for r in records})!=len(records):raise ValueError('Duplicate proposal identity')
    acceptable={}
    for r in records:
        original=source.get(r['id'])
        if original is None or (r['original'],r['source_id'])!=(original['question'],original['source_id']):
            raise ValueError('Proposal is not an unchanged training question source')
        actual=structurally_accepted(r['original'],r['rewrite'])
        if r['structurally_accepted']!=actual:raise ValueError('Structural verdict mismatch')
        if actual:acceptable[r['id']]=r
    judgments=review['records']
    if len({r['id'] for r in judgments})!=len(judgments):raise ValueError('Duplicate review identity')
    if {r['id'] for r in judgments}!=set(acceptable):
        raise ValueError('Every structurally accepted proposal requires one explicit review')
    output=[]
    for judgment in judgments:
        if judgment.get('verdict') not in ('equivalent','broken','unclear') or not judgment.get('reason'):
            raise ValueError('Explicit semantic verdict and reason required')
        if judgment['verdict']=='equivalent':
            proposal=acceptable[judgment['id']]
            output.append({**source[judgment['id']], 'question':proposal['rewrite'],
                           'original_question':proposal['original'], 'augmentation':'reviewed_teacher_rewrite'})
    return output


def main():
    import argparse
    from .qa import read_split
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--proposals',type=Path,required=True)
    p.add_argument('--review',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('data/sciq'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Fresh output required')
    rows=release_reviewed(args.proposals,args.review,read_split(args.data,'train'),args.data/'train.jsonl')
    blocked={normalized(x['question']) for split in ('development','validation','test')
             for x in read_split(args.data,split)}
    keys=[normalized(x['question']) for x in rows]
    if len(set(keys))!=len(keys) or set(keys)&blocked:
        raise ValueError('Duplicate rewrite or exact held-out question overlap')
    if not rows:raise ValueError('No reviewed equivalent rewrites to release')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    args.output.with_suffix('.metadata.json').write_text(json.dumps({
        'proposal_sha256':digest(args.proposals),'review_sha256':digest(args.review),
        'qa_train_sha256':digest(args.data/'train.jsonl'),'sha256':digest(args.output),
        'records':len(rows),'limitation':'Explicit agent/human review is not semantic proof; exact question overlap checking is not semantic decontamination.'},indent=2)+'\n')


if __name__=='__main__':main()
