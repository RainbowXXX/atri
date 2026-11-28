"""Rotary Position Embeddings (RoPE) supporting streaming offsets and long contexts."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 1_000_000.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("RoPE dimension must be even")
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def reset_parameters(self) -> None:
        if self.inv_freq.is_meta:
            return
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2, device=self.inv_freq.device, dtype=torch.float32) / self.dim)
        )
        self.inv_freq.copy_(inv_freq)

    def forward(self, position_ids: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        # position_ids: [B, T] or [T]
        pos = position_ids.float()
        freqs = torch.einsum("...i,j->...ij", pos, self.inv_freq.to(pos.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    # q: [B, H_q, T, D], k: [B, H_kv, T, D], cos/sin: [B, T, D] or [1, T, D]
    if cos.ndim == 2:
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
    elif cos.ndim == 3:
        cos = cos[:, None, :, :]
        sin = sin[:, None, :, :]
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)
