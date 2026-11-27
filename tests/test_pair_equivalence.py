from pathlib import Path
import tempfile
import unittest

import torch

from ai.pair_equivalence import PairEquivalence, calibrate, load_pair
from ai.equivalence_holdout import metrics
from ai.token_observer import TokenQuery
import test_online_facts


class PairEquivalenceTests(unittest.TestCase):
    def model(self):
        torch.manual_seed(7)
        core = test_online_facts.OnlineFactTests().core()
        return PairEquivalence(TokenQuery(core.embedding.weight, 4, 6), 3), core.text_tokenizer

    def test_order_padding_and_gradient(self):
        model, _ = self.model()
        pairs = [([5, 6], [7, 8, 9], 0), ([5], [5, 6], 1)]
        output = model(pairs)
        swapped = model([(b, a, y) for a, b, y in pairs])
        torch.testing.assert_close(output, swapped)
        torch.testing.assert_close(output[1], model(pairs[1:])[0])
        output.sum().backward()
        self.assertIsNone(model.embedding.weight.grad)
        self.assertGreater(model.encoder.weight_ih_l0.grad.abs().sum(), 0)
        self.assertGreater(model.compose.weight_ih_l0.grad.abs().sum(), 0)
        with self.assertRaises(ValueError):
            model([([], [5], 0)])

    def test_threshold_matches_brute_force_with_ties(self):
        scores, labels = [.1, .1, -.3, .8, .4], [0, 1, 0, 1, 0]
        result = calibrate(scores, labels)
        candidates = [-1, -.1, .25, .6, 1]
        brute = max(metrics([bool(x) for x in labels], [s >= t for s in scores])['f1'] for t in candidates)
        self.assertEqual(result['f1'], brute)

    def test_saved_model_inference(self):
        model, tokenizer = self.model()
        pairs = [([5, 6], [8], 0)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            torch.save({'task': 'recurrent_pair_equivalence', 'model': model.state_dict(), 'hidden': 3,
                'query_hidden': 4, 'query_width': 6, 'tokenizer_json': tokenizer.to_str()}, path)
            restored, _, _ = load_pair(path, torch.device('cpu'))
            torch.testing.assert_close(model(pairs), restored(pairs), rtol=0, atol=0)
            self.assertTrue(all(not p.requires_grad for p in restored.parameters()))

    def test_independent_embedding_update_does_not_modify_core_or_control(self):
        torch.manual_seed(17)
        core = test_online_facts.OnlineFactTests().core()
        query = TokenQuery(core.embedding.weight, 4, 6)
        candidate = PairEquivalence(query, 3)
        control = PairEquivalence(query, 3)
        control.load_state_dict(candidate.state_dict())
        before = core.embedding.weight.detach().clone()
        candidate.embedding.requires_grad_(True)
        optimizer = torch.optim.AdamW(candidate.parameters(), lr=.01)
        logits = candidate([([5, 6], [7, 8], 0), ([5], [5, 6], 1)])
        torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0., 1.])).backward()
        self.assertGreater(candidate.embedding.weight.grad.abs().sum(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(before, candidate.embedding.weight))
        for embedding in (core.embedding, query.embedding, control.embedding):
            torch.testing.assert_close(before, embedding.weight, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
