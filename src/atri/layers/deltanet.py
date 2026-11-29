"""Gated DeltaNet: 2D matrix-state linear recurrence with exact delta-rule overwriting.

Supports:
  - Chunkwise WY parallel forward/backward (Tensor Core friendly, optional FLA Triton dispatch)
  - O(1) single-step recurrent decoding
  - Exact document-boundary state & conv1d reset via `doc_ids` (zero-padding document packing)
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..cache import DeltaNetLayerState
from ..config import AtriConfig
from .norm import RMSNorm

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr
except Exception:
    _fla_chunk_gdr = None


def recurrent_gated_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor | None = None,
    doc_ids: Tensor | None = None,
    prev_doc_id: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Reference / single-step O(1) recurrent Gated Delta Rule.

    Shapes:
      q, k: [B, H, T, d_k]
      v:    [B, H, T, d_v]
      g:    [B, H, T]      (log-decay <= 0, i.e. alpha = exp(g))
      beta: [B, H, T]      (write step in (0, 1))
      initial_state: [B, H, d_k, d_v]
      doc_ids: [B, T] integer document index per token (resets S=0 when doc changes)
    """
    B, H, T, d_k = q.shape
    d_v = v.shape[-1]
    dtype = q.dtype

    q_f, k_f, v_f = q.float(), k.float(), v.float()
    g_f, beta_f = g.float(), beta.float()

    state = (
        torch.zeros(B, H, d_k, d_v, device=q.device, dtype=torch.float32)
        if initial_state is None
        else initial_state.float().clone()
    )
    last_doc = prev_doc_id

    outputs = []
    for t in range(T):
        if doc_ids is not None:
            cur_doc = doc_ids[:, t]
            if last_doc is not None:
                keep = (cur_doc == last_doc).to(state.dtype)[:, None, None, None]
                state = state * keep
            last_doc = cur_doc

        alpha_t = torch.exp(g_f[:, :, t])[:, :, None, None]  # [B, H, 1, 1]
        beta_t = beta_f[:, :, t][:, :, None]  # [B, H, 1]
        k_t = k_f[:, :, t]  # [B, H, d_k]
        v_t = v_f[:, :, t]  # [B, H, d_v]
        q_t = q_f[:, :, t]  # [B, H, d_k]

        state = state * alpha_t
        # Delta rule: erase old association for k_t, then write v_t
        kv_mem = torch.einsum("bhkd,bhk->bhd", state, k_t)  # [B, H, d_v]
        delta = (v_t - kv_mem) * beta_t
        state = state + torch.einsum("bhk,bhd->bhkd", k_t, delta)
        out_t = torch.einsum("bhkd,bhk->bhd", state, q_t)
        outputs.append(out_t)

    return torch.stack(outputs, dim=2).to(dtype), state.to(dtype)


def doc_ids_to_cu_seqlens(doc_ids: Tensor) -> Tensor:
    """Convert [B, T] per-token document IDs into [num_docs + 1] cumulative offsets for packed [1, B*T] FLA kernels."""
    B, T = doc_ids.shape
    is_start = torch.zeros(B, T, device=doc_ids.device, dtype=torch.bool)
    is_start[:, 0] = True
    if T > 1:
        is_start[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    starts = torch.nonzero(is_start.reshape(-1), as_tuple=False).squeeze(-1)
    end = starts.new_tensor([B * T])
    return torch.cat((starts, end), dim=0).to(torch.long)


def chunk_gated_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    chunk_size: int = 64,
    initial_state: Tensor | None = None,
    doc_ids: Tensor | None = None,
    prev_doc_id: Tensor | None = None,
    output_final_state: bool = True,
    cu_seqlens: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Exact chunkwise WY-representation Gated Delta Rule (pure PyTorch, FP32 state math).

    Mathematically identical to `recurrent_gated_delta_rule` including arbitrary
    mid-chunk document resets via `doc_ids`. Automatically dispatches to FLA Triton
    kernels on CUDA both with and without `doc_ids` (via `cu_seqlens` packing when
    `initial_state is None` and `output_final_state is False`).
    """
    B, H, T, d_k = q.shape
    d_v = v.shape[-1]
    if T == 1:
        return recurrent_gated_delta_rule(q, k, v, g, beta, initial_state, doc_ids, prev_doc_id)

    if _fla_chunk_gdr is not None and q.is_cuda:
        # FLA Triton kernels require q, k, v to share identical dtype (e.g. bf16 under autocast)
        # while log-decay g stays fp32 for accurate cumsum.
        qk_dtype = v.dtype
        q_fla = q.to(qk_dtype)
        k_fla = k.to(qk_dtype)
        g_fla = g.float()
        b_fla = beta.to(qk_dtype)
        if doc_ids is None and cu_seqlens is None:
            out, final_state = _fla_chunk_gdr(
                q=q_fla.transpose(1, 2).contiguous(),
                k=k_fla.transpose(1, 2).contiguous(),
                v=v.transpose(1, 2).contiguous(),
                g=g_fla.transpose(1, 2).contiguous(),
                beta=b_fla.transpose(1, 2).contiguous(),
                scale=1.0,
                initial_state=initial_state,
                output_final_state=output_final_state,
            )
            return out.transpose(1, 2), final_state
        if initial_state is None and not output_final_state:
            if cu_seqlens is None:
                assert doc_ids is not None
                cu_seqlens = doc_ids_to_cu_seqlens(doc_ids)
            q_pack = q_fla.transpose(1, 2).contiguous().reshape(1, B * T, H, d_k)
            k_pack = k_fla.transpose(1, 2).contiguous().reshape(1, B * T, H, d_k)
            v_pack = v.transpose(1, 2).contiguous().reshape(1, B * T, H, d_v)
            g_pack = g_fla.transpose(1, 2).contiguous().reshape(1, B * T, H)
            b_pack = b_fla.transpose(1, 2).contiguous().reshape(1, B * T, H)
            out_pack, _ = _fla_chunk_gdr(
                q=q_pack,
                k=k_pack,
                v=v_pack,
                g=g_pack,
                beta=b_pack,
                scale=1.0,
                cu_seqlens=cu_seqlens,
                output_final_state=False,
            )
            return out_pack.reshape(B, T, H, d_v).transpose(1, 2), None

    dtype = q.dtype
    C = min(chunk_size, T)
    pad = (C - (T % C)) % C
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad))
        beta = F.pad(beta, (0, pad))
        if doc_ids is not None:
            pad_doc = doc_ids[:, -1:].expand(B, pad)
            doc_ids = torch.cat((doc_ids, pad_doc), dim=1)

    num_chunks = q.shape[2] // C
    q_c = q.float().view(B, H, num_chunks, C, d_k)
    k_c = k.float().view(B, H, num_chunks, C, d_k)
    v_c = v.float().view(B, H, num_chunks, C, d_v)
    g_c = g.float().view(B, H, num_chunks, C)
    beta_c = beta.float().view(B, H, num_chunks, C)
    d_c = doc_ids.view(B, num_chunks, C) if doc_ids is not None else None

    state = (
        torch.zeros(B, H, d_k, d_v, device=q.device, dtype=torch.float32)
        if initial_state is None
        else initial_state.float()
    )

    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)
    eye = torch.eye(C, device=q.device, dtype=torch.float32)

    last_doc = prev_doc_id
    out_chunks = []
    for ci in range(num_chunks):
        qc = q_c[:, :, ci]  # [B, H, C, d_k]
        kc = k_c[:, :, ci]  # [B, H, C, d_k]
        vc = v_c[:, :, ci]  # [B, H, C, d_v]
        gc = g_c[:, :, ci]  # [B, H, C]
        bc = beta_c[:, :, ci]  # [B, H, C]

        G = gc.cumsum(dim=-1)  # [B, H, C]

        if d_c is not None:
            dc = d_c[:, ci]  # [B, C]
            same_doc = dc[:, None, :, None] == dc[:, None, None, :]  # [B, 1, C, C]
            if last_doc is None:
                same_as_prev = (dc == dc[:, :1])[:, None, :]  # [B, 1, C]
            else:
                same_as_prev = (dc == last_doc[:, None])[:, None, :]  # [B, 1, C]
            last_doc = dc[:, -1]
            mask_strict = tril_strict[None, None] & same_doc
            mask_incl = tril_incl[None, None] & same_doc
            same_as_end = same_doc[:, :, -1, :]  # [B, 1, C]
        else:
            same_as_prev = torch.ones(B, 1, C, device=q.device, dtype=torch.bool)
            mask_strict = tril_strict[None, None]
            mask_incl = tril_incl[None, None]
            same_as_end = torch.ones(B, 1, C, device=q.device, dtype=torch.bool)

        # Safe pairwise decay exp(G_i - G_j) only where causal & same-document
        g_diff = G[:, :, :, None] - G[:, :, None, :]  # [B, H, C, C]
        decay_strict = torch.where(mask_strict, torch.exp(g_diff.masked_fill(~mask_strict, 0.0)), 0.0)
        decay_incl = torch.where(mask_incl, torch.exp(g_diff.masked_fill(~mask_incl, 0.0)), 0.0)
        decay_prev = torch.where(same_as_prev, torch.exp(G.masked_fill(~same_as_prev, 0.0)), 0.0)  # [B, H, C]

        # Build unit lower-triangular system (I + M) where M_ij = beta_i * exp(G_i - G_j) * (k_i . k_j) for i > j
        kk = torch.matmul(kc, kc.transpose(-1, -2))  # [B, H, C, C]
        L = eye + (bc[:, :, :, None] * decay_strict * kk)

        # Solve L @ U = diag(beta) @ V  and  L @ W = diag(beta * decay_prev) @ K
        rhs_u = vc * bc[:, :, :, None]
        rhs_w = kc * (bc * decay_prev)[:, :, :, None]
        U = torch.linalg.solve_triangular(L, rhs_u, upper=False, unitriangular=True)
        W = torch.linalg.solve_triangular(L, rhs_w, upper=False, unitriangular=True)

        # Effective write rows H = U - W @ S_init
        H_rows = U - torch.matmul(W, state)  # [B, H, C, d_v]

        # Intra-chunk + inter-chunk outputs
        qk = torch.matmul(qc, kc.transpose(-1, -2)) * decay_incl
        o_inter = torch.matmul(qc * decay_prev[:, :, :, None], state)
        o_intra = torch.matmul(qk, H_rows)
        out_chunks.append(o_inter + o_intra)

        # Advance recurrent state to end of chunk
        g_end_diff = G[:, :, -1:] - G  # [B, H, C]
        decay_to_end = torch.where(same_as_end, torch.exp(g_end_diff.masked_fill(~same_as_end, 0.0)), 0.0)
        k_scaled = kc * decay_to_end[:, :, :, None]
        state_decay = decay_prev[:, :, -1, None, None]  # [B, H, 1, 1]
        state = state * state_decay + torch.matmul(k_scaled.transpose(-1, -2), H_rows)

    out = torch.cat(out_chunks, dim=2)
    if pad:
        out = out[:, :, :T]
    return out.to(dtype), state.to(dtype)


def precompute_conv_invalid_taps(doc_ids: Tensor, kernel_size: int) -> list[tuple[Tensor, Tensor]]:
    """Precompute per-shift (b_idx, t_idx) pairs where causal conv taps cross an <EOS> doc boundary."""
    _, T = doc_ids.shape
    pairs: list[tuple[Tensor, Tensor]] = []
    for shift in range(1, kernel_size):
        if T > shift:
            invalid = doc_ids[:, shift:] != doc_ids[:, :-shift]
            idx = torch.nonzero(invalid, as_tuple=False)
            b_idx = idx[:, 0]
            t_idx = idx[:, 1] + shift
        else:
            b_idx = doc_ids.new_empty((0,), dtype=torch.long)
            t_idx = doc_ids.new_empty((0,), dtype=torch.long)
        pairs.append((b_idx, t_idx))
    return pairs


class _CausalDepthwiseConv1d(nn.Module):
    """Short causal conv1d with streaming state and exact document-boundary isolation."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(channels, kernel_size))
        self.bias = nn.Parameter(torch.zeros(channels))
        bound = 1.0 / math.sqrt(kernel_size)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(
        self,
        x: Tensor,
        state: Tensor | None = None,
        doc_ids: Tensor | None = None,
        conv_invalid: list[tuple[Tensor, Tensor]] | None = None,
    ) -> tuple[Tensor, Tensor]:
        # x: [B, T, C], state: [B, C, K-1]
        B, T, C = x.shape
        K = self.kernel_size
        x_t = x.transpose(1, 2)  # [B, C, T]

        if state is None:
            hist = torch.zeros(B, C, K - 1, device=x.device, dtype=x.dtype)
        else:
            hist = state.to(dtype=x.dtype)

        full = torch.cat((hist, x_t), dim=-1)  # [B, C, T + K - 1]
        next_state = full[:, :, -(K - 1) :].contiguous() if K > 1 else full[:, :, :0]

        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        b = self.bias if self.bias.dtype == x.dtype else self.bias.to(x.dtype)

        if doc_ids is None and conv_invalid is None:
            y = F.conv1d(full, w[:, None, :], b, groups=C)
            return y.transpose(1, 2), next_state

        # Fast path when state is None: run ONE fused cuDNN F.conv1d, then subtract only the
        # tiny (~0.3%) set of cross-document taps so zero tokens ever bleed across <EOS>.
        if state is None:
            y_bt = F.conv1d(full, w[:, None, :], b, groups=C).transpose(1, 2)  # [B, T, C]
            pairs = conv_invalid if conv_invalid is not None else precompute_conv_invalid_taps(doc_ids, K)
            for shift_idx, (b_idx, t_idx) in enumerate(pairs):
                if b_idx.numel() == 0:
                    continue
                shift = shift_idx + 1
                tap = K - 1 - shift
                # Subtract the invalid previous-document tap contribution at (b_idx, t_idx, :)
                bad_x = full[b_idx, :, t_idx + tap]  # [M, C]
                delta = bad_x * w[:, tap].unsqueeze(0)  # [M, C]
                y_bt = y_bt.index_put((b_idx, t_idx), -delta, accumulate=True)
            return y_bt, next_state

        # Fallback when streaming state is provided alongside doc_ids
        assert doc_ids is not None
        y = b[None, :, None].expand(B, C, T).clone()
        for tap in range(K):
            shift = K - 1 - tap
            sliced = full[:, :, tap : tap + T]
            wt = w[:, tap][None, :, None]
            if shift == 0:
                y = y + sliced * wt
            else:
                shifted_doc = F.pad(doc_ids[:, :-shift], (shift, 0), value=-1) if T > shift else torch.full_like(doc_ids, -1)
                valid = (doc_ids == shifted_doc).to(x.dtype)[:, None, :]
                y = y + (sliced * valid) * wt
        return y.transpose(1, 2), next_state


class GatedDeltaNet(nn.Module):
    """Multi-head Gated DeltaNet sequence mixer (head-local recurrence, TP-friendly)."""

    def __init__(self, config: AtriConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.dn_num_k_heads
        self.head_k_dim = config.dn_head_k_dim
        self.num_v_heads = config.dn_num_v_heads
        self.head_v_dim = config.dn_head_v_dim
        self.v_per_k = self.num_v_heads // self.num_k_heads
        self.chunk_size = config.dn_chunk_size

        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim

        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)

        # Data-dependent log-decay alpha and write step beta per value head
        self.a_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=True)
        # Learnable log-timescale base (A_log > 0 -> decay = -exp(A_log) * softplus(a + dt_bias))
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.empty(self.num_v_heads))

        self.q_conv = _CausalDepthwiseConv1d(self.key_dim, config.dn_conv_kernel)
        self.k_conv = _CausalDepthwiseConv1d(self.key_dim, config.dn_conv_kernel)
        self.v_conv = _CausalDepthwiseConv1d(self.value_dim, config.dn_conv_kernel)

        self.o_norm = RMSNorm(self.head_v_dim, eps=config.rms_norm_eps)
        self.o_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        self._init_gates()

    def _init_gates(self) -> None:
        # Log-spaced nominal forgetting horizons across heads (~2 .. 2048 tokens)
        with torch.no_grad():
            if self.A_log.is_meta:
                return
            a_vals = torch.linspace(math.log(0.5), math.log(16.0), self.num_v_heads, device=self.A_log.device, dtype=self.A_log.dtype)
            dt = torch.exp(torch.linspace(math.log(0.001), math.log(0.1), self.num_v_heads, device=self.dt_bias.device, dtype=torch.float32))
            dt_vals = torch.log(torch.expm1(dt).clamp_min(1e-6)).to(dtype=self.dt_bias.dtype)

            from torch.distributed.tensor import DTensor, distribute_tensor

            if isinstance(self.A_log, DTensor):
                self.A_log.copy_(distribute_tensor(a_vals, self.A_log.device_mesh, self.A_log.placements))
            else:
                self.A_log.copy_(a_vals)

            if isinstance(self.dt_bias, DTensor):
                self.dt_bias.copy_(distribute_tensor(dt_vals, self.dt_bias.device_mesh, self.dt_bias.placements))
            else:
                self.dt_bias.copy_(dt_vals)

            # Conservative initial write step beta ~ sigmoid(-2.0) ≈ 0.12
            b_bias = self.b_proj.bias
            if isinstance(b_bias, DTensor):
                b_bias.to_local().fill_(-2.0)
            else:
                b_bias.fill_(-2.0)

    def forward(
        self,
        x: Tensor,
        layer_state: DeltaNetLayerState | None = None,
        doc_ids: Tensor | None = None,
        use_cache: bool = False,
        cu_seqlens: Tensor | None = None,
        conv_invalid: list[tuple[Tensor, Tensor]] | None = None,
    ) -> tuple[Tensor, DeltaNetLayerState | None]:
        B, T, _ = x.shape

        q_raw, conv_q = self.q_conv(
            self.q_proj(x), layer_state.conv_q if layer_state is not None else None, doc_ids, conv_invalid
        )
        k_raw, conv_k = self.k_conv(
            self.k_proj(x), layer_state.conv_k if layer_state is not None else None, doc_ids, conv_invalid
        )
        v_raw, conv_v = self.v_conv(
            self.v_proj(x), layer_state.conv_v if layer_state is not None else None, doc_ids, conv_invalid
        )

        q = F.silu(q_raw).view(B, T, self.num_k_heads, self.head_k_dim).transpose(1, 2)
        k = F.silu(k_raw).view(B, T, self.num_k_heads, self.head_k_dim).transpose(1, 2)
        v = F.silu(v_raw).view(B, T, self.num_v_heads, self.head_v_dim).transpose(1, 2)

        # L2-normalize Q and K in FP32 so Householder operator (I - beta k k^T) is strictly non-expansive,
        # then cast back to v.dtype (BF16 under autocast) so q, k, v share dtype for FLA Triton kernels.
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(v.dtype)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(v.dtype)

        if self.v_per_k > 1:
            q = q.repeat_interleave(self.v_per_k, dim=1)
            k = k.repeat_interleave(self.v_per_k, dim=1)

        # Log-decay g <= 0 and write step beta in (0, 1)
        a = self.a_proj(x).float() + self.dt_bias.float()
        g = -torch.exp(self.A_log.float())[None, :, None] * F.softplus(a).transpose(1, 2)  # [B, H_v, T]
        beta = torch.sigmoid(self.b_proj(x).float()).transpose(1, 2)  # [B, H_v, T]

        init_s = layer_state.recurrent if layer_state is not None else None
        out, next_s = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            chunk_size=self.chunk_size,
            initial_state=init_s,
            doc_ids=doc_ids,
            output_final_state=use_cache,
            cu_seqlens=cu_seqlens,
        )

        # Per-head RMSNorm + SiLU output gate
        out = self.o_norm(out.transpose(1, 2))  # [B, T, H_v, d_v]
        gate = F.silu(self.g_proj(x)).view(B, T, self.num_v_heads, self.head_v_dim)
        out = (out * gate).reshape(B, T, self.value_dim)
        out = self.o_proj(out)

        next_state = DeltaNetLayerState(next_s, conv_q, conv_k, conv_v) if use_cache else None
        return out, next_state
