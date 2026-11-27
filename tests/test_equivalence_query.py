from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from ai.equivalence_query import split_pairs, pair_scores, load_scope_query
from ai.token_observer import TokenQuery, load_query
import test_online_facts


class EquivalenceQueryTests(unittest.TestCase):
    def test_question_overlap_and_reversed_pair_duplicates_removed(self):
        def row(a,b,label=1):return {"question1":a,"question2":b,"label":label}
        train=[row("A","B"),row("b"," a "),row("D","E"),row("F","G"),row("Blocked","H")]
        dev=[row(" d ","I"),row("J","K"),row("K","J")]
        clean,held,excluded=split_pairs(train,dev,{"blocked"})
        self.assertEqual([(r['question1'],r['question2']) for r in clean],[('A','B'),('F','G')])
        self.assertEqual(len(held),2)
        self.assertEqual(excluded,3)

    def test_symmetric_pair_gradient_freezes_shared_embedding(self):
        torch.manual_seed(4)
        core=test_online_facts.OnlineFactTests().core()
        model=TokenQuery(core.embedding.weight,hidden=4,width=6)
        model.evidence_head.requires_grad_(False)
        pairs=[([5,6,9],[5,7,9],0),([5,8,9],[5,8,9],1)]
        a=pair_scores(model,pairs);b=pair_scores(model,[(y,x,label) for x,y,label in pairs])
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        loss=nn.functional.binary_cross_entropy_with_logits((a-.5)*10,torch.tensor([0.,1.]));loss.backward()
        self.assertIsNone(model.embedding.weight.grad)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.question_head.parameters()))
        self.assertTrue(all(p.grad is None for p in model.evidence_head.parameters()))

    def test_equivalence_checkpoint_cannot_be_used_as_evidence_query(self):
        core=test_online_facts.OnlineFactTests().core()
        model=TokenQuery(core.embedding.weight,hidden=4,width=6).eval()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'query.pt'
            torch.save({'task':'question_equivalence_query','model':model.state_dict(),'hidden':4,'width':6,
                        'tokenizer_json':core.text_tokenizer.to_str()},path)
            loaded,_,_=load_scope_query(path,torch.device('cpu'))
            torch.testing.assert_close(loaded.query([5,6,9]),model.query([5,6,9]),rtol=0,atol=0)
            self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))
            with self.assertRaises(ValueError):load_query(path,torch.device('cpu'))


if __name__=='__main__':unittest.main()
