"""Interleaved Gated Grouped-Query Attention with RoPE, QK-Norm, real KV cache, and doc masking."""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..cache import GQALayerState
from ..config import AtriConfig
from .norm import RMSNorm
from .rotary import apply_rotary_pos_emb


class GatedGQA(nn.Module):
    def __init__(self, config: AtriConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_q_heads = config.gqa_num_q_heads
        self.num_kv_heads = config.gqa_num_kv_heads
        self.head_dim = config.gqa_head_dim
        self.num_kv_groups = self.num_q_heads // self.num_kv_heads
        self.sliding_window = config.layer_window(layer_idx)
        self.use_output_gate = config.gqa_output_gate

        self.q_dim = self.num_q_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(self.hidden_size, self.q_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, self.hidden_size, bias=False)
        self.gate_proj = nn.Linear(self.hidden_size, self.q_dim, bias=False) if self.use_output_gate else None

        # Per-head QK-Norm for 40B training stability
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _build_mask(
        self,
        q_len: int,
        kv_len: int,
        device: torch.device,
        doc_ids: Tensor | None,
    ) -> Tensor | None:
        # Fast path: single-document causal prefill or decode with no sliding window
        if doc_ids is None and self.sliding_window is None:
            if q_len == kv_len:
                return None  # use SDPA is_causal=True (FlashAttention fast path)
            if q_len == 1:
                return None  # single decode token attends to all cached KV

        q_pos = torch.arange(kv_len - q_len, kv_len, device=device)[:, None]
        k_pos = torch.arange(kv_len, device=device)[None, :]
        allowed = k_pos <= q_pos
        if self.sliding_window is not None:
            allowed = allowed & ((q_pos - k_pos) < self.sliding_window)

        if doc_ids is not None:
            # doc_ids: [B, kv_len] (during training q_len == kv_len)
            q_doc = doc_ids[:, -q_len:, None]
            k_doc = doc_ids[:, None, :]
            allowed = allowed[None, None, :, :] & (q_doc == k_doc)[:, None, :, :]
            return allowed  # [B, 1, q_len, kv_len] bool
        return allowed[None, None, :, :]

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        layer_state: GQALayerState | None = None,
        doc_ids: Tensor | None = None,
        use_cache: bool = False,
        attn_mask: Tensor | None = None,
    ) -> tuple[Tensor, GQALayerState | None]:
        B, T, _ = x.shape

        q = self.q_norm(self.q_proj(x).view(B, T, self.num_q_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if layer_state is not None:
            k = torch.cat((layer_state.key, k), dim=2)
            v = torch.cat((layer_state.value, v), dim=2)
            if self.sliding_window is not None and k.shape[2] > self.sliding_window:
                k = k[:, :, -self.sliding_window :]
                v = v[:, :, -self.sliding_window :]

        next_state = GQALayerState(k, v) if use_cache else None

        kv_len = k.shape[2]
        if attn_mask is None or self.sliding_window is not None or layer_state is not None:
            attn_mask = self._build_mask(T, kv_len, x.device, doc_ids)
        is_causal = attn_mask is None and T > 1 and T == kv_len

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            enable_gqa=(self.num_kv_groups > 1),
        )
        out = out.transpose(1, 2).reshape(B, T, self.q_dim)
        if self.gate_proj is not None:
            out = out * torch.sigmoid(self.gate_proj(x))
        return self.o_proj(out), next_state
