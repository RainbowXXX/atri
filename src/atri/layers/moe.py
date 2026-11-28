"""SwiGLU Dense FFN and Fine-Grained Sparse MoE with Grouped GEMM, Expert Parallelism & Aux-Loss-Free Balancing."""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.distributed as dist
import torch.nn.functional as F

from ..config import AtriConfig

_GROUPED_MM = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
_GROUPED_MM_WORKS: bool | None = None


class _ScaleGrad(torch.autograd.Function):
    """Identity in forward, multiplies gradient by `scale` in backward.

    Used for EP-sharded expert parameters so gradients accumulated across `ep_size`
    ranks in all-to-all match the global `1 / (dp_size * ep_size)` loss average.
    """

    @staticmethod
    def forward(ctx, x: Tensor, scale: float) -> Tensor:
        ctx.scale = scale
        return x

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None]:
        return grad_output * ctx.scale, None


class _AllToAll(torch.autograd.Function):
    """Differentiable unequal-split all_to_all_single for MoE token dispatch/combine.

    Synchronizes the local CUDA device before entering `ep_group` collectives so
    FSDP2's async `default_pg` reduce-scatter stream cannot race with `mesh_ep`
    NCCL kernels and trigger a dual-communicator deadlock under expert load skew.
    """

    @staticmethod
    def forward(
        ctx,
        group: dist.ProcessGroup,
        inp: Tensor,
        output_splits: list[int],
        input_splits: list[int],
    ) -> Tensor:
        ctx.group = group
        ctx.output_splits = output_splits
        ctx.input_splits = input_splits
        if inp.is_cuda:
            torch.cuda.synchronize(inp.device)
        out_rows = sum(output_splits)
        out = inp.new_empty((out_rows, *inp.shape[1:]))
        dist.all_to_all_single(
            out,
            inp.contiguous(),
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=group,
        )
        return out

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[None, Tensor, None, None]:
        if grad_output.is_cuda:
            torch.cuda.synchronize(grad_output.device)
        grad_in_rows = sum(ctx.input_splits)
        grad_in = grad_output.new_empty((grad_in_rows, *grad_output.shape[1:]))
        dist.all_to_all_single(
            grad_in,
            grad_output.contiguous(),
            output_split_sizes=ctx.input_splits,
            input_split_sizes=ctx.output_splits,
            group=ctx.group,
        )
        return None, grad_in, None, None


def _check_grouped_mm_supported(device: torch.device) -> bool:
    """One-time no_grad probe so forward/recompute under grad_ckpt never diverge."""
    global _GROUPED_MM_WORKS
    if _GROUPED_MM_WORKS is not None:
        return _GROUPED_MM_WORKS
    if _GROUPED_MM is None or device.type != "cuda":
        _GROUPED_MM_WORKS = False
        return False
    with torch.no_grad():
        try:
            a = torch.zeros(16, 16, device=device, dtype=torch.bfloat16)
            b = torch.zeros(2, 16, 16, device=device, dtype=torch.bfloat16)
            offs = torch.tensor([8, 16], device=device, dtype=torch.int32)
            _GROUPED_MM(a, b, offs=offs)
            _GROUPED_MM_WORKS = True
        except (RuntimeError, NotImplementedError):
            _GROUPED_MM_WORKS = False
    return _GROUPED_MM_WORKS


def _grouped_expert_ffn(
    sorted_x: Tensor,
    expert_counts: Tensor,
    w_gate_up: Tensor,
    w_down: Tensor,
) -> Tensor:
    """Compute SwiGLU FFN for tokens sorted by local expert index.

    Uses native CUDA BF16 `F.grouped_mm` / `torch._grouped_mm` when supported,
    falling back cleanly to an exact per-expert loop on CPU / FP32 / older SM.
    """
    M, D = sorted_x.shape
    if M == 0:
        # Touch weights with zero factor so autograd/FSDP always sees gradients for local experts.
        zero_touch = (w_gate_up.sum() + w_down.sum()).to(sorted_x.dtype) * 0.0
        return sorted_x.new_zeros((0, D)) + zero_touch

    d_exp = w_down.shape[-1]
    use_grouped_mm = (
        sorted_x.is_cuda
        and sorted_x.dtype == torch.bfloat16
        and (D % 8 == 0)
        and (d_exp % 8 == 0)
        and _check_grouped_mm_supported(sorted_x.device)
    )
    if use_grouped_mm:
        assert _GROUPED_MM is not None
        # Compact away 0-token experts so SM90 CUTLASS grouped_mm never sees empty groups
        # (duplicate offsets in `offs` can corrupt memory or deadlock SM90 tile schedulers).
        active_experts = torch.nonzero(expert_counts > 0, as_tuple=False).squeeze(-1)
        active_counts = expert_counts.index_select(0, active_experts)
        offs = active_counts.cumsum(0, dtype=torch.int32)
        w_gu = w_gate_up.index_select(0, active_experts)
        w_dn = w_down.index_select(0, active_experts)
        if w_gu.dtype != sorted_x.dtype:
            w_gu = w_gu.to(sorted_x.dtype)
            w_dn = w_dn.to(sorted_x.dtype)
        gu = _GROUPED_MM(sorted_x, w_gu.transpose(1, 2), offs=offs)
        gate, up = gu.chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        return _GROUPED_MM(hidden, w_dn.transpose(1, 2), offs=offs)

    out = sorted_x.new_empty((M, D))
    counts_list = expert_counts.tolist()
    start = 0
    for exp_id, c in enumerate(counts_list):
        if c == 0:
            continue
        end = start + c
        inp = sorted_x[start:end]
        w_gu_e = w_gate_up[exp_id]
        w_dn_e = w_down[exp_id]
        if w_gu_e.dtype != inp.dtype:
            w_gu_e = w_gu_e.to(inp.dtype)
            w_dn_e = w_dn_e.to(inp.dtype)
        gu = F.linear(inp, w_gu_e)
        gate, up = gu.chunk(2, dim=-1)
        out[start:end] = F.linear(F.silu(gate) * up, w_dn_e)
        start = end
    return out


class SwiGLU(nn.Module):
    """Standard SwiGLU FFN (used in Layer 0, shared experts, and Dense presets)."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class _ExpertWeights(nn.Module):
    """Submodule holding packed local expert weights for clean FSDP2 + EP 2D sharding.

    Invoking `self.experts(sorted_x, expert_counts, grad_scale)` triggers FSDP2's
    pre/post-forward all-gather and reshard hooks on `dp_mesh` automatically.
    """

    def __init__(self, num_local_experts: int, expert_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Parameter(torch.empty(num_local_experts, 2 * expert_dim, hidden_size))
        self.w_down = nn.Parameter(torch.empty(num_local_experts, hidden_size, expert_dim))

    def forward(self, sorted_x: Tensor, expert_counts: Tensor, grad_scale: float = 1.0) -> Tensor:
        w_gu = _ScaleGrad.apply(self.w_gate_up, grad_scale) if (grad_scale != 1.0 and self.training) else self.w_gate_up
        w_dn = _ScaleGrad.apply(self.w_down, grad_scale) if (grad_scale != 1.0 and self.training) else self.w_down
        return _grouped_expert_ffn(sorted_x, expert_counts, w_gu, w_dn)


class MoELayer(nn.Module):
    """Fine-grained Sparse MoE with always-active shared expert, Grouped GEMM, and EP support.

    Experts are stored inside `self.experts` as packed 3D parameter tensors `[E_local, ...]`
    so both native `F.grouped_mm` and 2D FSDP2 (`dp_mesh`) + EP (`ep_mesh`) sharding map cleanly.
    """

    def __init__(self, config: AtriConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_routed_experts
        self.local_num_experts = config.num_routed_experts
        self.top_k = config.num_experts_per_tok
        self.expert_dim = config.expert_intermediate_size
        self.bias_update_rate = config.router_bias_update_rate

        self.ep_group: dist.ProcessGroup | None = None
        self.ep_size: int = 1
        self.ep_rank: int = 0
        self.expert_start: int = 0

        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        # Dynamic load-balancing bias (updated after optimizer.step(), never mutated inside forward)
        self.register_buffer("router_bias", torch.zeros(self.num_experts, dtype=torch.float32))
        self._load_accum: Tensor | None = None
        self._load_steps: int = 0

        # Packed expert weights: [E_local, 2*d_exp, D] and [E_local, D, d_exp]
        self.experts = _ExpertWeights(self.local_num_experts, self.expert_dim, self.hidden_size)

        self.shared_expert = (
            SwiGLU(self.hidden_size, config.shared_intermediate_size)
            if config.shared_intermediate_size > 0
            else None
        )

    @property
    def w_gate_up(self) -> nn.Parameter:
        return self.experts.w_gate_up

    @property
    def w_down(self) -> nn.Parameter:
        return self.experts.w_down

    def enable_expert_parallel(self, ep_group: dist.ProcessGroup) -> None:
        """Shard routed expert weights across `ep_group` (supports both meta and materialized tensors)."""
        ep_size = dist.get_world_size(ep_group)
        if ep_size <= 1:
            return
        if self.num_experts % ep_size != 0:
            raise ValueError(
                f"num_routed_experts ({self.num_experts}) must be divisible by ep_size ({ep_size})"
            )
        ep_rank = dist.get_rank(ep_group)
        local_e = self.num_experts // ep_size
        start = ep_rank * local_e
        end = start + local_e

        self.ep_group = ep_group
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.local_num_experts = local_e
        self.expert_start = start

        # Slice existing weights (works on meta tensors too, avoiding full allocation!)
        if self.experts.w_gate_up.shape[0] == self.num_experts:
            with torch.no_grad():
                w_gu_slice = self.experts.w_gate_up.data[start:end].clone()
                w_dn_slice = self.experts.w_down.data[start:end].clone()
            self.experts.w_gate_up = nn.Parameter(w_gu_slice, requires_grad=self.experts.w_gate_up.requires_grad)
            self.experts.w_down = nn.Parameter(w_dn_slice, requires_grad=self.experts.w_down.requires_grad)

    def _dispatch_local(
        self,
        flat: Tensor,
        sorted_tokens: Tensor,
        sorted_weights: Tensor,
        counts: Tensor,
    ) -> Tensor:
        sorted_x = flat[sorted_tokens]
        sorted_y = self.experts(sorted_x, counts, grad_scale=1.0)
        routed_out = torch.zeros_like(flat)
        routed_out.index_add_(0, sorted_tokens, sorted_y * sorted_weights[:, None])
        return routed_out

    def _dispatch_ep(
        self,
        flat: Tensor,
        sorted_tokens: Tensor,
        sorted_weights: Tensor,
        counts: Tensor,
    ) -> Tensor:
        assert self.ep_group is not None
        E_local = self.local_num_experts
        ep_size = self.ep_size
        device = flat.device

        # Exchange per-expert token counts across EP group: [ep_size, E_local]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        send_counts_mat = counts.to(torch.int64).view(ep_size, E_local).contiguous()
        recv_counts_mat = torch.empty_like(send_counts_mat)
        dist.all_to_all_single(recv_counts_mat, send_counts_mat, group=self.ep_group)

        send_splits = send_counts_mat.sum(dim=1).tolist()
        recv_splits = recv_counts_mat.sum(dim=1).tolist()

        send_x = flat[sorted_tokens]
        recv_x = _AllToAll.apply(self.ep_group, send_x, recv_splits, send_splits)

        # Received tokens are grouped by (src_rank, local_expert); resort by local_expert for grouped_mm.
        if recv_x.shape[0] > 0:
            flat_recv_counts = recv_counts_mat.reshape(-1)
            local_ids_template = torch.arange(E_local, device=device, dtype=torch.int64).repeat(ep_size)
            recv_local_e = torch.repeat_interleave(local_ids_template, flat_recv_counts)
            local_perm = torch.argsort(recv_local_e, stable=True)
            local_sorted_x = recv_x[local_perm]
        else:
            local_perm = None
            local_sorted_x = recv_x

        local_expert_counts = recv_counts_mat.sum(dim=0)
        local_sorted_y = self.experts(local_sorted_x, local_expert_counts, grad_scale=1.0 / ep_size)

        if local_perm is not None:
            recv_y = torch.empty_like(local_sorted_y)
            recv_y[local_perm] = local_sorted_y
        else:
            recv_y = local_sorted_y

        returned_y = _AllToAll.apply(self.ep_group, recv_y, send_splits, recv_splits)
        routed_out = torch.zeros_like(flat)
        routed_out.index_add_(0, sorted_tokens, returned_y * sorted_weights[:, None])
        return routed_out

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # x: [B, T, D]
        B, T, D = x.shape
        flat = x.reshape(-1, D)  # [N, D]
        N = flat.shape[0]

        logits = self.router(flat).float()  # [N, E]
        probs = F.softmax(logits, dim=-1)

        # Aux-loss-free routing uses router_bias ONLY for top-k selection, not gating weights
        selection_scores = probs + self.router_bias[None, :]
        top_indices = torch.topk(selection_scores, k=self.top_k, dim=-1).indices  # [N, K]
        top_weights = probs.gather(1, top_indices)
        top_weights = (top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x.dtype)

        # Tiny sequence-level load balance auxiliary loss (keeps router healthy without hurting PPL)
        counts = torch.bincount(top_indices.reshape(-1), minlength=self.num_experts)
        frac_tokens = counts.float() / (N * self.top_k)
        mean_probs = probs.mean(dim=0)
        aux_loss = self.num_experts * (frac_tokens * mean_probs).sum()

        # Accumulate detached load statistics without mutating routing state during forward
        # (keeps activation checkpointing and gradient accumulation strictly deterministic).
        if self.training and self.bias_update_rate > 0.0:
            load = frac_tokens.detach()
            self._load_accum = load if self._load_accum is None else self._load_accum + load
            self._load_steps += 1

        flat_experts = top_indices.reshape(-1)  # [N * K]
        flat_tokens = torch.arange(N, device=x.device).repeat_interleave(self.top_k)
        flat_weights = top_weights.reshape(-1)

        order = torch.argsort(flat_experts, stable=True)
        sorted_tokens = flat_tokens[order]
        sorted_weights = flat_weights[order]

        if self.ep_size > 1:
            routed_out = self._dispatch_ep(flat, sorted_tokens, sorted_weights, counts)
        else:
            routed_out = self._dispatch_local(flat, sorted_tokens, sorted_weights, counts)

        if self.shared_expert is not None:
            routed_out = routed_out + self.shared_expert(flat)

        return routed_out.view(B, T, D), aux_loss
