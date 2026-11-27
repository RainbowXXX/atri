import unittest

import torch

from ai.language import LSTMLanguageModel
from ai.subword import DocumentSampler, training_loss


class DocumentCurriculumTests(unittest.TestCase):
    def test_eos_mask_and_source_counts(self):
        sampler = DocumentSampler([torch.tensor([2, 3, 0])], 6, 42, 0)
        x, y = sampler.sample(2, torch.device("cpu"))
        self.assertEqual(x.tolist(), [[2, 3, 0, 0, 0, 0]] * 2)
        self.assertEqual(y.tolist(), [[3, 0, -100, -100, -100, -100]] * 2)
        self.assertEqual(sampler.counts["primary_targets"], 4)
        self.assertEqual(sampler.counts["padded_targets"], 8)
        mixed = DocumentSampler([torch.tensor([2, 3, 0])], 6, 42, 0,
                                replay=[torch.tensor([4, 5, 6, 0])], fraction=0.5)
        mixed.sample(50, torch.device("cpu"))
        self.assertEqual(mixed.counts["primary_documents"] + mixed.counts["replay_documents"], 50)
        self.assertEqual(mixed.counts["primary_targets"] + mixed.counts["replay_targets"] + mixed.counts["padded_targets"], 300)

    def test_padding_excluded_and_fragment_boundaries_supervised(self):
        torch.manual_seed(42)
        model = LSTMLanguageModel(8, 1, 20, attention_window=4, attention_heads=2)
        x, y = DocumentSampler([torch.tensor([2, 3, 4, 5, 0])], 8, 42, 0).sample(1, torch.device("cpu"))
        full = training_loss(model, x, y)
        reference = torch.nn.functional.cross_entropy(model(x[:, :4]).flatten(0, 1), y[:, :4].flatten())
        torch.testing.assert_close(full, reference)
        fragmented = training_loss(model, x, y, 2)
        direct = sum(torch.nn.functional.cross_entropy(model(x[:, i:i+2]).flatten(0, 1),
                                                      y[:, i:i+2].flatten(), reduction="sum") for i in (0, 2)) / 4
        torch.testing.assert_close(fragmented, direct)
        fragmented.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        # Changing ignored future padding cannot affect the consumed-prefix loss.
        x[:, 4:] = 19
        torch.testing.assert_close(training_loss(model, x, y), full)


if __name__ == "__main__":
    unittest.main()
