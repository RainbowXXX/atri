import unittest

import torch

from ai.data import Batch, target_for
from ai.model import StreamingLSTM


class StreamingLSTMTests(unittest.TestCase):
    def test_correction_changes_only_future_memory_read(self):
        model = StreamingLSTM(keys=2, values=10, width=16, layers=1, external_memory=True)
        events = torch.tensor([[0, 1]])
        values = torch.tensor([[2, 3]])
        query = torch.tensor([[0, 1]])
        # The readout must receive the corrected value when it arrives before
        # the answer, and retain the old value when it arrives afterward.
        seen = []
        original = model.value_embedding.forward

        def record(indices):
            if indices.ndim == 1 and indices.numel() == 1:
                seen.append(indices.clone())
            return original(indices)

        model.value_embedding.forward = record
        model(events, values, query, torch.tensor([0]), torch.tensor([7]), 1)
        self.assertEqual(seen[-2].item(), 7)
        model(events, values, query, torch.tensor([0]), torch.tensor([7]), 3)
        self.assertEqual(seen[-2].item(), 2)

    def test_target_uses_latest_write(self):
        batch = Batch(torch.tensor([[0, 1, 0]]), torch.tensor([[2, 3, 4]]),
                      torch.tensor([[0, 1]]), torch.tensor([0]), torch.tensor([7]))
        self.assertEqual(target_for(batch, 2, False).item(), 7)
        self.assertEqual(target_for(batch, 2, True).item(), 10)

    def test_both_models_backpropagate(self):
        for external in (True, False):
            model = StreamingLSTM(keys=2, values=5, width=16, layers=1,
                                  external_memory=external)
            logits = model(torch.tensor([[0, 1]]), torch.tensor([[2, 3]]),
                           torch.tensor([[0, 1]]), torch.tensor([0]), torch.tensor([4]), 1)
            self.assertEqual(tuple(logits.shape), (1, 9))
            logits.sum().backward()
            self.assertIsNotNone(model.core.cells[0].weight_ih.grad)


if __name__ == "__main__":
    unittest.main()
