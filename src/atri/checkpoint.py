"""Distributed Checkpoint (DCP) save/resume and retention management for Atri.

Supports:
  - Single-GPU and multi-GPU/multi-node FSDP2 (`ep_size == 1`) with full reshardable DCP
  - 2D FSDP2 + Expert Parallelism (`ep_size > 1`) with clean shared vs per-EP-rank DCP splits
  - Exact optimizer, step, dataset cursor, and metrics history restoration
  - Atomic `latest.json` pointer and `--keep-last-k` checkpoint pruning
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import torch
from torch import nn
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)

from .distributed import ParallelContext


def _ensure_adamw_state_initialized(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    active_fqns: set[str] | None = None,
) -> None:
    """Pre-populate AdamW state tensors on a fresh optimizer so `dcp.load` has target buffers.

    If `active_fqns` is provided, only initializes state for parameters that actually had
    optimizer state saved (e.g. skipping Stage-2 `observer_heads` unused during Stage-1 LM pretraining).
    """
    param_to_fqn = {p: name for name, p in model.named_parameters()}
    for group in optimizer.param_groups:
        for p in group["params"]:
            if not p.requires_grad:
                continue
            fqn = param_to_fqn.get(p)
            if active_fqns is not None and fqn not in active_fqns:
                continue
            if p not in optimizer.state:
                optimizer.state[p] = {
                    "step": torch.zeros((), dtype=torch.float32, device=p.device if group.get("fused") else "cpu"),
                    "exp_avg": torch.zeros_like(p, memory_format=torch.preserve_format),
                    "exp_avg_sq": torch.zeros_like(p, memory_format=torch.preserve_format),
                }


def _split_ep_state(
    model_sd: dict[str, Any],
    optim_sd: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    shared_model = {k: v for k, v in model_sd.items() if ".experts." not in k}
    ep_model = {k: v for k, v in model_sd.items() if ".experts." in k}
    opt_state = optim_sd.get("state", {})
    shared_opt_state = {k: v for k, v in opt_state.items() if ".experts." not in k}
    ep_opt_state = {k: v for k, v in opt_state.items() if ".experts." in k}
    return shared_model, ep_model, shared_opt_state, ep_opt_state


def save_checkpoint(
    output_dir: Path,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    parallel: ParallelContext,
    *,
    config_dict: dict[str, Any],
    dataset_state: dict[str, Any],
    history: list[dict[str, Any]],
    tokens_seen: int,
    keep_last: int = 3,
) -> Path:
    """Save a distributed checkpoint under `<output_dir>/checkpoints/step-XXXXXXXX`."""
    ckpt_root = output_dir / "checkpoints"
    ckpt_dir = ckpt_root / f"step-{step:08d}"

    if parallel.is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if parallel.is_distributed:
        dist.barrier()

    model_sd, optim_sd = get_state_dict(model, optimizer)
    active_optim_fqns = sorted(optim_sd.get("state", {}).keys())

    if parallel.ep_size == 1:
        dcp.save(
            {"model": model_sd, "optimizer": optim_sd},
            checkpoint_id=str(ckpt_dir / "dcp"),
            no_dist=not parallel.is_distributed,
        )
    else:
        shared_model, ep_model, shared_opt_state, ep_opt_state = _split_ep_state(model_sd, optim_sd)
        dcp.save(
            {"model": shared_model, "optim_state": shared_opt_state},
            checkpoint_id=str(ckpt_dir / "dcp_shared"),
            no_dist=False,
        )
        dcp.save(
            {"model": ep_model, "optim_state": ep_opt_state},
            checkpoint_id=str(ckpt_dir / f"dcp_ep{parallel.ep_rank:03d}"),
            process_group=parallel.dp_group if parallel.dp_size > 1 else None,
            no_dist=(parallel.dp_size == 1),
        )

    # Save per-rank dataset state so every rank restores its exact stream position
    rank_state_dir = ckpt_dir / "rank_states"
    rank_state_dir.mkdir(parents=True, exist_ok=True)
    (rank_state_dir / f"rank-{parallel.rank:05d}.json").write_text(
        json.dumps({"rank": parallel.rank, "dataset": dataset_state}, indent=2) + "\n",
        encoding="utf-8",
    )

    if parallel.is_distributed:
        dist.barrier()

    if parallel.is_main:
        meta = {
            "step": step,
            "tokens_seen": tokens_seen,
            "world_size": parallel.world_size,
            "dp_size": parallel.dp_size,
            "ep_size": parallel.ep_size,
            "active_optim_fqns": active_optim_fqns,
            "config": config_dict,
            "history": history,
        }
        (ckpt_dir / "trainer_state.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        # Atomic latest pointer update
        tmp_ptr = ckpt_root / "latest.json.tmp"
        tmp_ptr.write_text(
            json.dumps({"step": step, "path": ckpt_dir.name}, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp_ptr.replace(ckpt_root / "latest.json")

        if keep_last > 0:
            all_ckpts = sorted(p for p in ckpt_root.glob("step-*") if p.is_dir())
            for stale in all_ckpts[:-keep_last]:
                shutil.rmtree(stale, ignore_errors=True)

    if parallel.is_distributed:
        dist.barrier()

    return ckpt_dir


def resolve_checkpoint_dir(output_dir: Path, resume_arg: str | None) -> Path | None:
    """Resolve `--resume auto` or an explicit checkpoint directory path."""
    if not resume_arg:
        return None
    if resume_arg == "auto":
        latest_ptr = output_dir / "checkpoints" / "latest.json"
        if not latest_ptr.exists():
            return None
        info = json.loads(latest_ptr.read_text(encoding="utf-8"))
        target = output_dir / "checkpoints" / info["path"]
        return target if target.exists() else None
    target = Path(resume_arg)
    if (target / "latest.json").exists():
        info = json.loads((target / "latest.json").read_text(encoding="utf-8"))
        target = target / info["path"]
    if not target.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {target}")
    return target


def load_checkpoint(
    ckpt_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    parallel: ParallelContext,
) -> dict[str, Any]:
    """Load model, optimizer, and trainer metadata from a distributed checkpoint."""
    meta = json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))
    saved_ep = int(meta.get("ep_size", 1))
    if saved_ep != parallel.ep_size:
        raise ValueError(
            f"Checkpoint was saved with ep_size={saved_ep}, cannot resume with ep_size={parallel.ep_size}"
        )

    active_fqns = set(meta["active_optim_fqns"]) if "active_optim_fqns" in meta else None
    _ensure_adamw_state_initialized(model, optimizer, active_fqns=active_fqns)
    model_sd, optim_sd = get_state_dict(model, optimizer)

    if parallel.ep_size == 1:
        state_container = {"model": model_sd, "optimizer": optim_sd}
        dcp.load(
            state_container,
            checkpoint_id=str(ckpt_dir / "dcp"),
            no_dist=not parallel.is_distributed,
        )
        set_model_state_dict(model, state_container["model"], options=StateDictOptions(strict=True))
        # PyTorch 2.8's `_split_optim_state_dict` indexes `state[fqn]` for every param in
        # `param_groups` even when `strict=False`. Fill missing unused params (e.g. Stage-2
        # `observer_heads`) with zero state so resume works seamlessly across PyTorch versions.
        loaded_opt = state_container["optimizer"]
        loaded_state = loaded_opt.setdefault("state", {})
        param_map = dict(model.named_parameters())
        sample_step = next((v["step"] for v in loaded_state.values() if isinstance(v, dict) and "step" in v), None)
        for grp in loaded_opt.get("param_groups", []):
            is_fused = bool(grp.get("fused", False))
            for fqn in grp.get("params", []):
                if fqn not in loaded_state and fqn in param_map:
                    p = param_map[fqn]
                    step_t = (
                        sample_step.detach().clone().zero_()
                        if sample_step is not None
                        else torch.zeros((), dtype=torch.float32, device=p.device if is_fused else "cpu")
                    )
                    loaded_state[fqn] = {
                        "step": step_t,
                        "exp_avg": torch.zeros_like(p, memory_format=torch.preserve_format),
                        "exp_avg_sq": torch.zeros_like(p, memory_format=torch.preserve_format),
                    }
        set_optimizer_state_dict(
            model, optimizer, loaded_opt, options=StateDictOptions(strict=False)
        )
    else:
        shared_model, ep_model, shared_opt_state, ep_opt_state = _split_ep_state(model_sd, optim_sd)
        shared_container = {"model": shared_model, "optim_state": shared_opt_state}
        ep_container = {"model": ep_model, "optim_state": ep_opt_state}

        dcp.load(
            shared_container,
            checkpoint_id=str(ckpt_dir / "dcp_shared"),
            no_dist=False,
        )
        dcp.load(
            ep_container,
            checkpoint_id=str(ckpt_dir / f"dcp_ep{parallel.ep_rank:03d}"),
            process_group=parallel.dp_group if parallel.dp_size > 1 else None,
            no_dist=(parallel.dp_size == 1),
        )

        merged_model = {**shared_container["model"], **ep_container["model"]}
        merged_optim = {
            "state": {**shared_container["optim_state"], **ep_container["optim_state"]},
            "param_groups": optim_sd["param_groups"],
        }
        set_model_state_dict(model, merged_model, options=StateDictOptions(strict=True))
        set_optimizer_state_dict(model, optimizer, merged_optim, options=StateDictOptions(strict=False))

    rank_file = ckpt_dir / "rank_states" / f"rank-{parallel.rank:05d}.json"
    dataset_state = None
    if rank_file.exists():
        dataset_state = json.loads(rank_file.read_text(encoding="utf-8")).get("dataset")
    meta["dataset_state"] = dataset_state

    if parallel.is_distributed:
        dist.barrier()
    return meta
