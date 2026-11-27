import unittest

import torch

from ai.language import LSTMLanguageModel


class TimescaleTests(unittest.TestCase):
    def test_effective_gates_and_only_gate_biases_change(self):
        torch.manual_seed(19)
        model = LSTMLanguageModel(16, 2)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        model.initialize_timescales(128)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        tau = torch.logspace(torch.log10(torch.tensor(2.)).item(),
                             torch.log10(torch.tensor(128.)).item(), 16)
        for layer in model.recurrent:
            effective = layer.bias_ih_l0 + layer.bias_hh_l0
            self.assertTrue(torch.allclose(effective[:16].sigmoid(), 1/tau, atol=1e-6))
            self.assertTrue(torch.allclose(effective[16:32].sigmoid(), 1-1/tau, atol=1e-6))
        for k, v in model.state_dict().items():
            if 'bias_ih' in k or 'bias_hh' in k:
                self.assertTrue(torch.equal(v[32:], before[k][32:]))
            else:
                self.assertTrue(torch.equal(v, before[k]))
        loss = model(torch.randint(0, 257, (2, 17))).square().mean()
        loss.backward()
        for layer in model.recurrent:
            self.assertGreater(float(layer.bias_ih_l0.grad[16:32].abs().sum()), 0)

    def test_zero_drive_cell_decay_and_streaming(self):
        model = LSTMLanguageModel(8, 1)
        model.initialize_timescales(64)
        layer = model.recurrent[0]
        with torch.no_grad():
            layer.weight_ih_l0.zero_(); layer.weight_hh_l0.zero_()
            layer.bias_ih_l0[16:24].zero_(); layer.bias_hh_l0[16:24].zero_()
        h, c = torch.zeros(1, 1, 8), torch.ones(1, 1, 8)
        _, (_, final) = layer(torch.zeros(1, 16, 8), (h, c))
        f = (layer.bias_ih_l0 + layer.bias_hh_l0)[8:16].sigmoid()
        self.assertTrue(torch.allclose(final.flatten(), f**16, atol=1e-6))
        model = LSTMLanguageModel(8, 2)
        model.initialize_timescales(64)
        tokens = torch.randint(0, 257, (2, 15))
        whole = model(tokens)
        left, state = model.advance(tokens[:, :7])
        right, _ = model.advance(tokens[:, 7:], state)
        self.assertTrue(torch.allclose(whole, torch.cat((left, right), 1), atol=1e-6))
        for bad in (0, 1, -2, 2.5, True):
            with self.assertRaises(ValueError):
                model.initialize_timescales(bad)
