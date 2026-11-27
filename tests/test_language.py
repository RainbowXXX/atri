import random
import unittest

import torch

from ai.fineweb import batch
from ai.language import EOS, LSTMLanguageModel, encode


class LanguageTests(unittest.TestCase):
    def test_incremental_generation_matches_full_forward(self):
        torch.manual_seed(42)
        model = LSTMLanguageModel(width=16, layers=2).eval()
        tokens = torch.tensor([[1, 2, 3, 4]])
        with torch.no_grad():
            full = model(tokens)
            first, state = model.advance(tokens[:, :2])
            second, _ = model.advance(tokens[:, 2:], state)
        torch.testing.assert_close(full, torch.cat((first, second), dim=1))

    def test_causal_predictions_do_not_see_future(self):
        torch.manual_seed(42)
        model = LSTMLanguageModel(width=16, layers=2).eval()
        with torch.no_grad():
            a = model(torch.tensor([[10, 20, 30, 40]]))
            b = model(torch.tensor([[10, 20, 99, 88]]))
        torch.testing.assert_close(a[:, :2], b[:, :2])

    def test_utf8_and_document_boundary(self):
        self.assertEqual(encode("中文")[-1], EOS)
        self.assertEqual(bytes(encode("中文")[:-1]).decode("utf-8"), "中文")
        docs = [torch.tensor([1] * 10), torch.tensor([2] * 10)]
        x, y = batch(docs, 4, 5, random.Random(42), torch.device("cpu"))
        self.assertEqual(tuple(x.shape), (4, 5))
        torch.testing.assert_close(x, y)
        for row in x:
            self.assertTrue(torch.all(row == row[0]).item())

    def test_language_model_backpropagates(self):
        model = LSTMLanguageModel(width=16, layers=1)
        logits = model(torch.tensor([[1, 2, 3]]))
        self.assertEqual(tuple(logits.shape), (1, 3, 257))
        torch.nn.functional.cross_entropy(logits.reshape(-1, 257), torch.tensor([2, 3, EOS])).backward()
        self.assertIsNotNone(model.recurrent[0].weight_ih_l0.grad)

    def test_attention_is_causal_bounded_and_matches_incremental_chunks(self):
        from ai.observer_language import detach_state

        torch.manual_seed(3)
        model = LSTMLanguageModel(width=16, layers=2, attention_window=3, attention_heads=4).eval()
        with torch.no_grad():
            model.local_attention.out_proj.weight.normal_(std=0.1)
            tokens = torch.arange(12)[None]
            full = model(tokens)
            first, state = model.advance(tokens[:, :4])
            second, state = model.advance(tokens[:, 4:9], detach_state(state))
            third, state = model.advance(tokens[:, 9:], detach_state(state))
            torch.testing.assert_close(full, torch.cat((first, second, third), 1))
            self.assertEqual(state.attention_cache.size(1), 2)
            self.assertEqual(state.attention_cache.untyped_storage().nbytes(), 2 * 16 * 4)
            self.assertEqual(state.control.untyped_storage().nbytes(), 16 * 4)
            other = model(torch.tensor([[0, 1, 2, 3, 99, 99, 99, 99, 99, 99, 99, 99]]))
            torch.testing.assert_close(full[:, :4], other[:, :4])
            detached = detach_state(state)
            self.assertFalse(detached.attention_cache.requires_grad)
        single = LSTMLanguageModel(width=8, layers=1, attention_window=1, attention_heads=2)
        _, state = single.advance(tokens)
        self.assertEqual(state.attention_cache.size(1), 0)

    def test_zero_initialized_attention_preserves_pretrained_logits(self):
        original = LSTMLanguageModel(width=16, layers=1)
        added = LSTMLanguageModel(width=16, layers=1, attention_window=4)
        added.load_state_dict(original.state_dict(), strict=False)
        tokens = torch.tensor([[1, 2, 3]])
        torch.testing.assert_close(original(tokens), added(tokens), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
