import json
from pathlib import Path
import tempfile
import unittest

from ai.question_rewrites import structurally_accepted, release_reviewed
from ai.train_semantics import digest


class QuestionRewriteTests(unittest.TestCase):
    def test_structure_does_not_certify_semantics(self):
        # This known entity swap MUST still demonstrate the limitation of the
        # structural filter; it is the explicit semantic review that rejects it.
        self.assertTrue(structurally_accepted('What is the atomic number of magnesium?',
                                             'What is the atomic number of iron?'))
        for text in ('The answer is twelve.','What is it?\nExplain it?','What is the atomic number of magnesium?'):
            self.assertFalse(structurally_accepted('What is the atomic number of magnesium?',text))

    def test_bound_complete_review_and_source_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'train.jsonl';proposal=root/'proposals.json';review=root/'review.json'
            rows=[dict(id=str(i),source_id=str(i),question=f'What is the mass of object {i}?',answer=str(i),support='') for i in range(3)]
            source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            payload={'qa_train_sha256':digest(source),'records':[
                dict(id=r['id'],source_id=r['source_id'],original=r['question'],
                     rewrite=f'How much mass does object {i} have?',structurally_accepted=True)
                for i,r in enumerate(rows)]}
            proposal.write_text(json.dumps(payload))
            judgment=dict(proposal_sha256=digest(proposal),reviewer='test fixture',rubric='Same requested quantity, entity, conditions, no answer leakage.',
                records=[dict(id=str(i),verdict=v,reason='fixture judgment') for i,v in enumerate(('equivalent','broken','unclear'))])
            review.write_text(json.dumps(judgment))
            result=release_reviewed(proposal,review,rows,source)
            self.assertEqual(len(result),1)
            self.assertEqual(result[0]['answer'],rows[0]['answer'])
            self.assertEqual(result[0]['original_question'],rows[0]['question'])
            judgment['records'].pop();review.write_text(json.dumps(judgment))
            with self.assertRaisesRegex(ValueError,'Every structurally'):
                release_reviewed(proposal,review,rows,source)
            payload['records'][0]['rewrite']='How much mass does an unrelated object have?'
            proposal.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError,'bound'):
                release_reviewed(proposal,review,rows,source)
            judgment['proposal_sha256']=digest(proposal);review.write_text(json.dumps(judgment))
            payload['records'][0]['original']='A held-out question?';proposal.write_text(json.dumps(payload))
            judgment['proposal_sha256']=digest(proposal);review.write_text(json.dumps(judgment))
            with self.assertRaisesRegex(ValueError,'unchanged training'):
                release_reviewed(proposal,review,rows,source)
