"""2D Distributed Parallelism (FSDP2 + Expert Parallelism) and Meta-Device Initialization for Atri 10B-120B+."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import torch
from torch import Tensor, nn
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor

from .config import AtriConfig
from .layers.moe import MoELayer
from .model import AtriForCausalLM


@dataclass
class ParallelContext:
    rank: int
    local_rank: int
    world_size: int
    dp_rank: int
    dp_size: int
    ep_rank: int
    ep_size: int
    device: torch.device
    backend: str | None
    world_mesh: DeviceMesh | None = None
    mesh_2d: DeviceMesh | None = None
    dp_mesh: DeviceMesh | None = None
    ep_mesh: DeviceMesh | None = None
    dp_group: dist.ProcessGroup | None = None
    ep_group: dist.ProcessGroup | None = None

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed(ep_size: int = 1, device_arg: str = "auto") -> ParallelContext:
    """Initialize torch.distributed (when launched via torchrun) and build 1D/2D DeviceMeshes."""
    if ep_size < 1:
        raise ValueError(f"ep_size must be >= 1, got {ep_size}")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if device_arg == "auto":
        use_cuda = torch.cuda.is_available()
    else:
        use_cuda = device_arg == "cuda"

    if use_cuda:
        device = torch.device("cuda", local_rank if world_size > 1 else 0)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    if world_size == 1:
        if ep_size != 1:
            raise ValueError(f"ep_size={ep_size} requires WORLD_SIZE >= {ep_size} (got WORLD_SIZE=1)")
        return ParallelContext(
            rank=0,
            local_rank=0,
            world_size=1,
            dp_rank=0,
            dp_size=1,
            ep_rank=0,
            ep_size=1,
            device=device,
            backend=None,
        )

    if world_size % ep_size != 0:
        raise ValueError(f"WORLD_SIZE ({world_size}) must be divisible by ep_size ({ep_size})")

    backend = "nccl" if device.type == "cuda" else "gloo"
    if not dist.is_initialized():
        init_kwargs: dict[str, Any] = {"backend": backend}
        if device.type == "cuda":
            init_kwargs["device_id"] = device
        dist.init_process_group(**init_kwargs)

    dp_size = world_size // ep_size
    world_mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("world",))

    if ep_size > 1:
        mesh_2d = init_device_mesh(device.type, (dp_size, ep_size), mesh_dim_names=("dp", "ep"))
        dp_mesh = mesh_2d["dp"]
        ep_mesh = mesh_2d["ep"]
        dp_group = dp_mesh.get_group()
        ep_group = ep_mesh.get_group()
        dp_rank = dp_mesh.get_local_rank()
        ep_rank = ep_mesh.get_local_rank()
    else:
        mesh_2d = None
        dp_mesh = world_mesh
        ep_mesh = None
        dp_group = world_mesh.get_group()
        ep_group = None
        dp_rank = rank
        ep_rank = 0

    return ParallelContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        dp_rank=dp_rank,
        dp_size=dp_size,
        ep_rank=ep_rank,
        ep_size=ep_size,
        device=device,
        backend=backend,
        world_mesh=world_mesh,
        mesh_2d=mesh_2d,
        dp_mesh=dp_mesh,
        ep_mesh=ep_mesh,
        dp_group=dp_group,
        ep_group=ep_group,
    )


def destroy_distributed(parallel: ParallelContext) -> None:
    if parallel.is_distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def build_parallel_model(
    cfg: AtriConfig,
    parallel: ParallelContext,
    *,
    use_fsdp: bool = True,
    precision: str = "bf16",
    grad_ckpt: bool = False,
    compile_blocks: bool = False,
    seed: int = 42,
) -> AtriForCausalLM:
    """Build AtriForCausalLM with meta-device init, optional EP sharding, FSDP2, and torch.compile.

    For 10B/40B/120B models, constructs the full graph on `meta` (0 bytes), slices local EP
    experts, applies FSDP2 `fully_shard`, then allocates only this rank's shards via `to_empty`.
    """
    apply_fsdp = use_fsdp and parallel.is_distributed

    if apply_fsdp or parallel.ep_size > 1:
        with torch.device("meta"):
            model = AtriForCausalLM(cfg)
    else:
        torch.manual_seed(seed)
        model = AtriForCausalLM(cfg).to(parallel.device)

    if grad_ckpt:
        model.model.gradient_checkpointing = True

    # 1. Expert Parallelism: slice [E, ...] -> [E_local, ...] on meta before any allocation
    if parallel.ep_size > 1:
        assert parallel.ep_group is not None
        for block in model.model.layers:
            if isinstance(block.ffn, MoELayer):
                block.ffn.enable_expert_parallel(parallel.ep_group)

    # 2. FSDP2 sharding (per-block + root)
    if apply_fsdp:
        assert parallel.world_mesh is not None
        use_bf16 = parallel.device.type == "cuda" and precision == "bf16"
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16 if use_bf16 else torch.float32,
            reduce_dtype=torch.bfloat16 if use_bf16 else torch.float32,
        )

        for block in model.model.layers:
            ignored: set[nn.Parameter] | None = None
            if isinstance(block.ffn, MoELayer) and parallel.ep_size > 1:
                if parallel.dp_size > 1:
                    assert parallel.dp_mesh is not None
                    # Shard EP experts strictly across DP replicas; FSDP skips already-sharded submodules.
                    fully_shard(block.ffn.experts, mesh=parallel.dp_mesh, mp_policy=mp_policy)
                else:
                    # dp_size == 1: each EP rank already owns 1/ep_size of experts exclusively.
                    ignored = {block.ffn.experts.w_gate_up, block.ffn.experts.w_down}

            fsdp_kwargs: dict[str, Any] = {"mesh": parallel.world_mesh, "mp_policy": mp_policy}
            if ignored is not None:
                fsdp_kwargs["ignored_params"] = ignored
            fully_shard(block, **fsdp_kwargs)

        fully_shard(model, mesh=parallel.world_mesh, mp_policy=mp_policy)

    # 3. Materialize sharded storage on target device and initialize weights/buffers
    if apply_fsdp or parallel.ep_size > 1:
        model.to_empty(device=parallel.device)
        # Seed per rank so disjoint shards (DTensor or EP experts) get independent initializations
        torch.manual_seed(seed + parallel.rank * 1009)
        if parallel.device.type == "cuda":
            torch.cuda.manual_seed(seed + parallel.rank * 1009)
        model.reset_parameters()

        # If EP without FSDP (e.g. test mode), ensure non-expert weights match across ranks
        if not apply_fsdp and parallel.is_distributed:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if ".experts." not in name:
                        dist.broadcast(param.data, src=0)

    # 4. Optional per-block torch.compile (after FSDP2 + materialization per PyTorch best practice)
    if compile_blocks:
        for i in range(len(model.model.layers)):
            model.model.layers[i] = torch.compile(model.model.layers[i])

    return model


@torch.no_grad()
def clip_grad_norm_distributed(
    model: nn.Module,
    max_norm: float,
    parallel: ParallelContext,
    *,
    is_fsdp: bool = False,
) -> float:
    """Exact global L2 gradient norm clipping supporting mixed FSDP2 DTensors and EP local params."""
    grads: list[Tensor] = []
    local_sq = torch.zeros((), device=parallel.device, dtype=torch.float32)

    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad
        grads.append(g)
        if isinstance(g, DTensor):
            local_sq += g.to_local().float().pow(2).sum()
        elif is_fsdp or (".experts." in name and parallel.ep_size > 1):
            # Parameter belongs uniquely to this rank (EP-local with dp_size==1)
            local_sq += g.float().pow(2).sum()
        else:
            # Replicated non-FSDP parameter: count only on rank 0 before global SUM
            if parallel.rank == 0:
                local_sq += g.float().pow(2).sum()

    if parallel.is_distributed:
        dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)

    total_norm = float(local_sq.sqrt().item())
    if max_norm > 0.0 and total_norm > max_norm:
        clip_coef = max_norm / (total_norm + 1e-6)
        for g in grads:
            if isinstance(g, DTensor):
                g.to_local().mul_(clip_coef)
            else:
                g.mul_(clip_coef)
    return total_norm


def reduce_mean(value: float, parallel: ParallelContext) -> float:
    """Compute global mean of a Python float scalar across all ranks."""
    if not parallel.is_distributed:
        return value
    t = torch.tensor(value, device=parallel.device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.AVG)
    return float(t.item())


def estimate_sharded_memory_gib(
    param_summary: dict[str, Any],
    cfg: AtriConfig,
    world_size: int = 1,
    ep_size: int = 1,
    batch_size: int = 2,
    seq_len: int = 4096,
    grad_ckpt: bool = True,
) -> dict[str, float]:
    """Estimate per-GPU BF16 mixed-precision training memory (FSDP2 + EP)."""
    total_params = float(param_summary["total"])
    # 16 bytes/param: BF16 param (2) + BF16/FP32 grad (2..4 -> 2 with reduce-scatter) + FP32 master (4) + Adam m,v (8)
    states_per_gpu_gib = (total_params * 16.0 / max(1, world_size)) / (1024**3)
    # Approximate activation memory per micro-batch (with per-block checkpointing vs full)
    # Per block checkpoint stores input [B, T, D] in BF16 + recompute peak of ~1 block
    bytes_per_elem = 2.0
    if grad_ckpt:
        saved_act = cfg.num_layers * batch_size * seq_len * cfg.hidden_size * bytes_per_elem
        # Working activation of a single active block (DeltaNet/GQA + MoE top-k)
        block_peak = batch_size * seq_len * (cfg.hidden_size * 18 + cfg.num_experts_per_tok * cfg.expert_intermediate_size * 4) * bytes_per_elem
        act_gib = (saved_act + block_peak) / (1024**3)
    else:
        act_gib = (
            cfg.num_layers
            * batch_size
            * seq_len
            * (cfg.hidden_size * 16 + cfg.num_experts_per_tok * cfg.expert_intermediate_size * 3)
            * bytes_per_elem
        ) / (1024**3)

    # All-gather / all-to-all comm buffer + CUDA runtime overhead
    comm_and_runtime_gib = 2.5 + (0.5 if world_size > 1 else 0.0) + (0.8 if ep_size > 1 else 0.0)
    return {
        "world_size": world_size,
        "ep_size": ep_size,
        "dp_size": max(1, world_size // max(1, ep_size)),
        "states_per_gpu_gib": round(states_per_gpu_gib, 2),
        "activations_per_gpu_gib": round(act_gib, 2),
        "runtime_and_comm_gib": round(comm_and_runtime_gib, 2),
        "estimated_total_per_gpu_gib": round(states_per_gpu_gib + act_gib + comm_and_runtime_gib, 2),
    }
