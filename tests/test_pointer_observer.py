import unittest
from pathlib import Path
import tempfile

import torch

from ai.observer_language import ObserverLanguageModel, TextArchive
from ai.pointer_observer import PointerObserver, token_loss


class PointerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.model = PointerObserver(ObserverLanguageModel(width=16, layers=1, capacity=1))
        self.source = TextArchive(key_length=2)
        self.source.append(torch.tensor([[1, 2, 3, 4, 5]]))
        self.memory = self.model.read(self.source, torch.tensor([[1, 2]]))

    def test_future_current_input_does_not_change_earlier_predictions(self):
        with torch.no_grad():
            a, _, _ = self.model(torch.tensor([[1, 2, 3]]), self.memory)
            b, _, _ = self.model(torch.tensor([[1, 2, 99]]), self.memory)
        torch.testing.assert_close(a[:, :2], b[:, :2])
        self.assertEqual(len(self.source.chunks), 1)

    def test_probability_mass_and_payload_dependence(self):
        probabilities, _, _ = self.model(torch.tensor([[1, 2]]), self.memory)
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(1, 2))
        with torch.no_grad():
            self.model.precision.bias.fill_(20)
            self.model.availability[-1].weight.zero_()
            self.model.availability[-1].bias.fill_(20)
        fine, _, _ = self.model(torch.tensor([[1, 2]]), self.memory)
        self.assertLess(fine[:, :, 100].max().item(), 1e-5)
        self.memory.next_bytes.fill_(100)
        changed, _, _ = self.model(torch.tensor([[1, 2]]), self.memory)
        self.assertGreater(changed[:, :, 100].min().item(), 0.99)

    def test_training_preserves_language_core(self):
        original = {k: v.clone() for k, v in self.model.core.state_dict().items()}
        optimizer = torch.optim.AdamW((p for p in self.model.parameters() if p.requires_grad), lr=0.01)
        probabilities, _, _ = self.model(torch.tensor([[1, 2, 3]]), self.memory)
        loss = token_loss(probabilities, torch.tensor([[2, 3, 4]]))
        loss.backward()
        self.assertIsNotNone(self.model.pointer_query.weight.grad)
        optimizer.step()
        for k, v in self.model.core.state_dict().items():
            torch.testing.assert_close(v, original[k])

    def test_empty_history_and_batch_rejection(self):
        self.assertIsNone(self.model.read(TextArchive(), torch.tensor([[1, 2]])))
        with self.assertRaises(ValueError):
            self.model.read(self.source, torch.tensor([[1, 2], [1, 2]]))

    def test_external_input_port_receives_model_generated_query(self):
        received = []
        memory = self.memory

        class InputPort:
            def observe_tokens(self, query, cue_key, detail, capacity):
                received.append((query.clone(), cue_key.clone(), detail.clone(), capacity))
                return memory

        port = InputPort()
        self.assertIs(self.model.read(port, torch.tensor([[1, 2]])), memory)
        self.model.read(port, torch.tensor([[8, 9]]))
        self.assertEqual(tuple(received[0][0].shape), (1, 16))
        self.assertFalse(torch.equal(received[0][0], received[1][0]))
        self.assertEqual(tuple(received[0][2].shape), (1, 1))
        self.assertEqual(received[0][3], 1)

    def test_attention_core_survives_pointer_checkpoint_and_incremental_decoding(self):
        from ai.generate import load_core

        core = ObserverLanguageModel(width=16, layers=1, capacity=1, attention_window=3, attention_heads=4)
        with torch.no_grad():
            core.local_attention.out_proj.weight.normal_(std=0.1)
        pointer = PointerObserver(core).eval()
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with torch.no_grad():
            whole, _, _ = pointer(tokens, None)
            first, state, _ = pointer(tokens[:, :3], None)
            second, state, _ = pointer(tokens[:, 3:], None, state)
        torch.testing.assert_close(whole, torch.cat((first, second), 1))
        self.assertEqual(state.attention_cache.size(1), 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pointer.pt"
            torch.save({"model": pointer.state_dict(), "width": 16, "layers": 1, "capacity": 1,
                        "attention_window": 3, "attention_heads": 4}, path)
            reloaded = load_core(path, torch.device("cpu"))
            self.assertEqual(reloaded.attention_window, 3)
            with torch.no_grad():
                torch.testing.assert_close(reloaded(tokens).softmax(-1), whole)


if __name__ == "__main__":
    unittest.main()
