"""Strict equivalence & document-boundary tests for Gated DeltaNet."""

import unittest

import torch
import torch.nn.functional as F

from atri.layers.deltanet import chunk_gated_delta_rule, recurrent_gated_delta_rule


class TestGatedDeltaNetMath(unittest.TestCase):
    def _random_inputs(self, B: int, H: int, T: int, dk: int, dv: int, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        q = F.normalize(torch.randn(B, H, T, dk, generator=gen), dim=-1)
        k = F.normalize(torch.randn(B, H, T, dk, generator=gen), dim=-1)
        v = torch.randn(B, H, T, dv, generator=gen)
        g = -F.softplus(torch.randn(B, H, T, generator=gen) - 2.0)  # <= 0
        beta = torch.sigmoid(torch.randn(B, H, T, generator=gen))
        init = torch.randn(B, H, dk, dv, generator=gen) * 0.1
        return q, k, v, g, beta, init

    def test_chunk_matches_recurrent_and_gradients(self) -> None:
        q, k, v, g, beta, init = self._random_inputs(B=2, H=4, T=37, dk=16, dv=24, seed=7)
        q1, k1, v1, g1, b1, s1 = [t.clone().requires_grad_(True) for t in (q, k, v, g, beta, init)]
        q2, k2, v2, g2, b2, s2 = [t.clone().requires_grad_(True) for t in (q, k, v, g, beta, init)]

        o_rec, st_rec = recurrent_gated_delta_rule(q1, k1, v1, g1, b1, initial_state=s1)
        o_chk, st_chk = chunk_gated_delta_rule(q2, k2, v2, g2, b2, chunk_size=16, initial_state=s2)

        torch.testing.assert_close(o_chk, o_rec, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(st_chk, st_rec, atol=1e-4, rtol=1e-4)

        loss_rec = (o_rec.square().mean() + st_rec.square().mean())
        loss_chk = (o_chk.square().mean() + st_chk.square().mean())
        loss_rec.backward()
        loss_chk.backward()

        for a, b in zip((q1, k1, v1, g1, b1, s1), (q2, k2, v2, g2, b2, s2)):
            assert a.grad is not None and b.grad is not None
            torch.testing.assert_close(b.grad, a.grad, atol=1e-4, rtol=1e-4)

    def test_chunk_matches_recurrent_with_mid_chunk_doc_resets(self) -> None:
        q, k, v, g, beta, init = self._random_inputs(B=2, H=3, T=35, dk=16, dv=16, seed=19)
        doc_ids = torch.tensor(
            [
                [0] * 7 + [1] * 12 + [2] * 16,  # resets inside chunk 0 and chunk 1
                [0] * 16 + [1] * 5 + [2] * 14,  # resets right on chunk boundary and mid chunk 1
            ],
            dtype=torch.long,
        )
        o_rec, st_rec = recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=init, doc_ids=doc_ids)
        o_chk, st_chk = chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=16, initial_state=init, doc_ids=doc_ids)

        torch.testing.assert_close(o_chk, o_rec, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(st_chk, st_rec, atol=1e-4, rtol=1e-4)

        # Verify zero leakage: corrupt doc 0 completely, doc 1 and doc 2 outputs must not change
        v_corrupt = v.clone()
        v_corrupt[0, :, :7] = 999.0
        o_chk2, st_chk2 = chunk_gated_delta_rule(q, k, v_corrupt, g, beta, chunk_size=16, initial_state=init, doc_ids=doc_ids)
        torch.testing.assert_close(o_chk2[0, :, 7:], o_chk[0, :, 7:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(st_chk2[0], st_chk[0], atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
