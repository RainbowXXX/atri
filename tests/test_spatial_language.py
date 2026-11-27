import unittest

import torch
from torch.nn import functional as F

from ai.language import LSTMLanguageModel
from ai.spatial_language import SpatialLanguageBridge, questions
from ai.spatial_observer import crop_batch, preview_batch, scenes


class SpatialLanguageTests(unittest.TestCase):
    def test_connector_gradients_cross_frozen_recurrence_and_preserve_modes(self):
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                torch.manual_seed(9)
                core = LSTMLanguageModel(16, 2, attention_window=8).to(device).eval()
                model = SpatialLanguageBridge(core).to(device)
                before = {k: v.clone() for k, v in core.state_dict().items()}
                data = scenes(4, 9, device)
                query, state = model.query(preview_batch(data['images']), questions(data))
                crop = crop_batch(data['images'], data['location'])
                encoded = model.fine_encoder(crop.flatten(1)) + model.coarse_encoder(crop.mean((2, 3)))
                loss = model.answer_loss(encoded, state, data['labels']) + F.cross_entropy(query[:, :4], data['location'])
                loss.backward()
                for name in ('preview_encoder', 'query_head', 'fine_encoder', 'coarse_encoder'):
                    grad = sum(float(p.grad.abs().sum()) for p in getattr(model, name).parameters())
                    self.assertGreater(grad, 0, name)
                self.assertTrue(all(p.grad is None for p in core.parameters()))
                self.assertTrue(all(not layer.training for layer in core.recurrent))
                self.assertTrue(all(torch.equal(v, core.state_dict()[k]) for k, v in before.items()))

    def test_query_is_batch_independent_and_blind_to_answer_channels(self):
        torch.manual_seed(8)
        model = SpatialLanguageBridge(LSTMLanguageModel(16, 2, attention_window=8)).eval()
        data = scenes(4, 17, 'cpu')
        prompt = questions(data)
        preview = preview_batch(data['images'])
        with torch.no_grad():
            batched, _ = model.query(preview, prompt)
            for i in range(4):
                single, _ = model.query(preview[i:i + 1], [prompt[i]])
                torch.testing.assert_close(single[0], batched[i], atol=1e-6, rtol=1e-5)
            changed = data['images'].clone(); changed[:, 4:] *= -1
            other, _ = model.query(preview_batch(changed), prompt)
            torch.testing.assert_close(other, batched, atol=0, rtol=0)

    def test_packet_changes_same_core_state_and_connector_reload(self):
        torch.manual_seed(11)
        core = LSTMLanguageModel(16, 2, attention_window=8)
        model = SpatialLanguageBridge(core).eval()
        data = scenes(1, 42, 'cpu')
        with torch.no_grad():
            query, state = model.query(preview_batch(data['images']), questions(data))
            crop = crop_batch(data['images'], data['location'])
            read = model.read(crop, True, state)
            blank = model.read(torch.zeros_like(crop), True, state)
            self.assertFalse(torch.equal(read[0][0], blank[0][0]))
            self.assertFalse(torch.equal(read[0][1], blank[0][1]))
            self.assertFalse(torch.equal(read.attention_cache, blank.attention_cache))
            answer = model.answer(crop, True, state)
            saved = {k: v.clone() for k, v in model.connector_state().items()}
            self.assertFalse(any(k.startswith('core.') for k in saved))
            for p in model.query_head.parameters():
                p.add_(1)
            model.restore(saved)
            query2, state2 = model.query(preview_batch(data['images']), questions(data))
            torch.testing.assert_close(query, query2, atol=0, rtol=0)
            self.assertEqual(answer, model.answer(crop, True, state2))


if __name__ == '__main__':
    unittest.main()
