"""BF16 FSDP2 + Expert Parallelism training, HF shard preparation, and cluster-sizing CLI for Atri."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn

from .checkpoint import load_checkpoint, resolve_checkpoint_dir, save_checkpoint
from .config import AtriConfig, PRESETS
from .data import BUILTIN_RECIPES, CorpusSource, PackedShardDataset, prepare_hf_shards, prepare_mixed_shards
from .distributed import (
    ParallelContext,
    build_parallel_model,
    clip_grad_norm_distributed,
    destroy_distributed,
    estimate_sharded_memory_gib,
    init_distributed,
    reduce_mean,
)
from .model import AtriForCausalLM


def cosine_lr(step: int, max_steps: int, base_lr: float, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * step / warmup_steps
    if max_steps <= warmup_steps:
        return base_lr
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _estimate_flops_per_token(param_summary: dict[str, Any], cfg: AtriConfig, seq_len: int) -> float:
    """Rough forward+backward FLOPs/token for MFU reporting (6 * active_params + GQA attention)."""
    active = float(param_summary["active_incl_head"])
    num_gqa = sum(1 for i in range(cfg.num_layers) if cfg.layer_type(i) == "gqa")
    attn_flops = 12.0 * num_gqa * cfg.gqa_num_q_heads * cfg.gqa_head_dim * seq_len
    return 6.0 * active + attn_flops


def cmd_probe(args: argparse.Namespace) -> None:
    cfg = AtriConfig.from_preset(args.preset)
    with torch.device("meta"):
        meta_model = AtriForCausalLM(cfg)
    summary = meta_model.parameter_summary()
    del meta_model

    sharded_est = estimate_sharded_memory_gib(
        summary,
        cfg,
        world_size=args.world_size,
        ep_size=args.ep_size,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        grad_ckpt=args.grad_ckpt,
    )

    report: dict[str, Any] = {
        "preset": args.preset,
        "config": cfg.to_dict(),
        "parameters": summary,
        "estimated_memory_gib": {
            "train_states_16B": round(summary["total"] * 16 / (1024**3), 2),
            "infer_bf16": round(summary["total"] * 2 / (1024**3), 2),
            "infer_fp8": round(summary["total"] * 1 / (1024**3), 2),
            "infer_int4": round(summary["total"] * 0.55 / (1024**3), 2),
        },
        "distributed_plan": sharded_est,
    }

    if args.benchmark and torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = AtriForCausalLM(cfg).to(device)
        if args.grad_ckpt:
            model.model.gradient_checkpointing = True
        if args.compile:
            for i in range(len(model.model.layers)):
                model.model.layers[i] = torch.compile(model.model.layers[i])
        opt = torch.optim.AdamW(model.param_groups(0.1), lr=3e-4, betas=(0.9, 0.95), fused=True)

        x = torch.randint(4, cfg.vocab_size, (args.batch_size, args.seq_len), device=device)
        x[:, args.seq_len // 2] = cfg.eos_token_id
        y = torch.randint(4, cfg.vocab_size, (args.batch_size, args.seq_len), device=device)
        y = y.masked_fill(x == cfg.eos_token_id, -100)

        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=x, labels=y, reset_on_eos=True, return_logits=False)
            out.loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_router_biases()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(args.steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=x, labels=y, reset_on_eos=True, return_logits=False)
            out.loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_router_biases()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        toks = args.steps * args.batch_size * args.seq_len
        report["benchmark"] = {
            "device": torch.cuda.get_device_name(0),
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "grad_ckpt": args.grad_ckpt,
            "compile": args.compile,
            "steps": args.steps,
            "sec_per_step": round(elapsed / args.steps, 4),
            "tokens_per_sec": round(toks / elapsed, 1),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3),
            "last_lm_loss": round(float(out.lm_loss.detach()), 4),
            "last_aux_loss": round(float(out.aux_loss.detach()), 4),
        }

    print(json.dumps(report, indent=2), flush=True)


def cmd_prepare_pt(args: argparse.Namespace) -> None:
    """Convert an existing list-of-tensors .pt corpus into uint32 mmap shards (vectorized)."""
    import shutil
    import numpy as np

    meta = json.loads((args.source / "metadata.json").read_text(encoding="utf-8"))
    eos_id = int(meta["eos"])
    vocab_size = int(meta["vocab_size"])
    args.output.mkdir(parents=True, exist_ok=True)
    tok_src = args.source / "tokenizer.json"
    if tok_src.exists():
        shutil.copyfile(tok_src, args.output / "tokenizer.json")

    shard_tokens = 100_000_000
    for split in ("train", "validation"):
        pt_path = args.source / f"{split}.pt"
        if not pt_path.exists():
            continue
        docs = torch.load(pt_path, weights_only=True)
        parts: list[np.ndarray] = []
        buf_len = 0
        shard_idx = 0
        shards: list[dict] = []
        total_tokens = 0
        total_docs = 0
        eos_arr = np.asarray([eos_id], dtype=np.uint32)

        def _flush() -> None:
            nonlocal parts, buf_len, shard_idx
            if not parts:
                return
            arr = np.concatenate(parts, axis=0)
            name = f"{split}-{shard_idx:05d}.bin"
            arr.tofile(args.output / name)
            shards.append({"file": name, "tokens": int(arr.size)})
            shard_idx += 1
            parts = []
            buf_len = 0

        for d in docs:
            if d.numel() == 0:
                continue
            arr = d.numpy().astype(np.uint32, copy=False)
            if int(arr[-1]) != eos_id:
                arr = np.concatenate((arr, eos_arr))
            parts.append(arr)
            buf_len += arr.size
            total_tokens += arr.size
            total_docs += 1
            if buf_len >= shard_tokens:
                _flush()
        _flush()

        manifest = {
            "split": split,
            "dtype": "uint32",
            "eos_token_id": eos_id,
            "vocab_size": vocab_size,
            "total_tokens": total_tokens,
            "total_documents": total_docs,
            "shards": shards,
        }
        (args.output / f"{split}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, indent=2), flush=True)


def cmd_prepare_hf(args: argparse.Namespace) -> None:
    """Stream a HuggingFace dataset into uint32 mmap shards for multi-billion-token pretraining."""
    summary = prepare_hf_shards(
        dataset_name=args.dataset,
        output_dir=args.output,
        tokenizer_ref=args.tokenizer,
        dataset_config=args.config,
        split=args.split,
        text_field=args.text_field,
        target_train_tokens=args.train_tokens,
        target_val_tokens=args.val_tokens,
        shard_tokens=args.shard_tokens,
        batch_docs=args.batch_docs,
        eos_token_id=args.eos_token_id,
        vocab_size_override=args.vocab_size,
    )
    print(json.dumps(summary, indent=2), flush=True)


def cmd_prepare_mix(args: argparse.Namespace) -> None:
    """Stream & interleave multiple HuggingFace corpora by target weights into uint32 mmap shards."""
    if args.recipe_file is not None:
        raw = json.loads(args.recipe_file.read_text(encoding="utf-8"))
        sources = [CorpusSource(**entry) for entry in raw]
    else:
        sources = BUILTIN_RECIPES[args.recipe]

    summary = prepare_mixed_shards(
        sources=sources,
        output_dir=args.output,
        tokenizer_ref=args.tokenizer,
        target_train_tokens=args.train_tokens,
        target_val_tokens=args.val_tokens,
        shard_tokens=args.shard_tokens,
        batch_docs=args.batch_docs,
        eos_token_id=args.eos_token_id,
        vocab_size_override=args.vocab_size,
    )
    print(json.dumps(summary, indent=2), flush=True)


def _init_wandb(args: argparse.Namespace, cfg: AtriConfig, parallel: ParallelContext, param_summary: dict[str, Any]):
    if not parallel.is_main or not args.wandb_project:
        return None
    try:
        import wandb

        return wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config={
                "preset": args.preset,
                "world_size": parallel.world_size,
                "dp_size": parallel.dp_size,
                "ep_size": parallel.ep_size,
                "seq_len": args.seq_len,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "lr": args.lr,
                "steps": args.steps,
                "parameters": param_summary,
                "model": cfg.to_dict(),
            },
        )
    except Exception as exc:
        print(json.dumps({"warning": f"wandb disabled: {exc}"}), flush=True)
        return None


def cmd_train(args: argparse.Namespace) -> None:
    parallel = init_distributed(ep_size=args.ep_size, device_arg=args.device)
    try:
        _run_train(args, parallel)
    finally:
        destroy_distributed(parallel)


def _run_train(args: argparse.Namespace, parallel: ParallelContext) -> None:
    device = parallel.device
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dataset = PackedShardDataset(
        args.data,
        "train",
        seq_len=args.seq_len,
        seed=args.seed,
        rank=parallel.rank,
        world_size=parallel.world_size,
        mode=args.data_mode,
    )
    has_val = (args.data / "validation.manifest.json").exists()

    vocab_size = args.vocab_size if args.vocab_size is not None else dataset.vocab_size
    if vocab_size < dataset.vocab_size:
        raise ValueError(f"--vocab-size ({vocab_size}) cannot be smaller than dataset vocab ({dataset.vocab_size})")

    cfg = AtriConfig.from_preset(
        args.preset,
        vocab_size=vocab_size,
        eos_token_id=dataset.eos_token_id,
    )
    use_fsdp = (not args.no_fsdp) and parallel.is_distributed

    model = build_parallel_model(
        cfg,
        parallel,
        use_fsdp=use_fsdp,
        precision=args.precision,
        grad_ckpt=args.grad_ckpt,
        compile_blocks=args.compile,
        seed=args.seed,
    )
    param_summary = model.parameter_summary()

    # Fused AdamW supports CUDA both for plain tensors and FSDP2 DTensors
    optimizer = torch.optim.AdamW(
        model.param_groups(args.weight_decay),
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    use_bf16 = device.type == "cuda" and args.precision == "bf16"
    # Under FSDP2 with MixedPrecisionPolicy(param_dtype=bf16), autocast still ensures activations/matmul stay bf16.
    autocast_ctx = (
        (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16))
        if use_bf16
        else nullcontext
    )

    if parallel.is_main:
        args.output.mkdir(parents=True, exist_ok=True)
    if parallel.is_distributed:
        torch.distributed.barrier()

    start_step = 0
    tokens_seen = 0
    history: list[dict[str, Any]] = []
    ckpt_dir = resolve_checkpoint_dir(args.output, args.resume)
    if ckpt_dir is not None:
        meta = load_checkpoint(ckpt_dir, model, optimizer, parallel)
        start_step = int(meta["step"])
        tokens_seen = int(meta.get("tokens_seen", 0))
        history = list(meta.get("history", []))
        if meta.get("dataset_state") is not None:
            dataset.load_state_dict(meta["dataset_state"])
        if parallel.is_main:
            print(
                json.dumps({"event": "resumed", "checkpoint": str(ckpt_dir), "step": start_step, "tokens_seen": tokens_seen}),
                flush=True,
            )

    tokens_per_step_global = args.batch_size * args.grad_accum * args.seq_len * parallel.world_size
    flops_per_token = _estimate_flops_per_token(param_summary, cfg, args.seq_len)
    wandb_run = _init_wandb(args, cfg, parallel, param_summary)
    eval_every = args.eval_every if args.eval_every > 0 else args.log_every
    jsonl_path = args.output / "metrics.jsonl"

    if parallel.is_main:
        print(
            json.dumps(
                {
                    "event": "train_start",
                    "preset": args.preset,
                    "world_size": parallel.world_size,
                    "dp_size": parallel.dp_size,
                    "ep_size": parallel.ep_size,
                    "fsdp2": use_fsdp,
                    "precision": args.precision,
                    "grad_ckpt": args.grad_ckpt,
                    "compile": args.compile,
                    "tokens_per_step_global": tokens_per_step_global,
                    "parameters": param_summary,
                }
            ),
            flush=True,
        )

    started = time.perf_counter()
    step_window_start = started
    step_window_tokens = 0

    for step in range(start_step + 1, args.steps + 1):
        lr = cosine_lr(step, args.steps, args.lr, args.warmup_steps, min_ratio=args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        acc_lm = 0.0
        acc_aux = 0.0

        for micro in range(args.grad_accum):
            x, y, doc_ids = dataset.sample_batch(args.batch_size, device)
            with autocast_ctx():
                out = model(
                    input_ids=x,
                    labels=y,
                    doc_ids=doc_ids,
                    return_logits=False,
                )
                scaled = out.loss / args.grad_accum
            if not torch.isfinite(scaled):
                raise RuntimeError(f"Rank {parallel.rank}: non-finite loss at step {step}")
            scaled.backward()
            acc_lm += float(out.lm_loss.detach()) / args.grad_accum
            acc_aux += float(out.aux_loss.detach()) / args.grad_accum

        grad_norm = clip_grad_norm_distributed(model, args.max_grad_norm, parallel, is_fsdp=use_fsdp)
        optimizer.step()
        model.update_router_biases()

        tokens_seen += tokens_per_step_global
        step_window_tokens += tokens_per_step_global

        should_log = (step == start_step + 1) or (step % args.log_every == 0) or (step == args.steps)
        should_eval = has_val and ((step == start_step + 1) or (step % eval_every == 0) or (step == args.steps))

        if should_log or should_eval:
            global_lm = reduce_mean(acc_lm, parallel)
            global_aux = reduce_mean(acc_aux, parallel)

            val_lm = None
            if should_eval:
                model.eval()
                eval_ds = PackedShardDataset(
                    args.data,
                    "validation",
                    seq_len=args.seq_len,
                    seed=args.seed + 1000,
                    rank=parallel.rank,
                    world_size=parallel.world_size,
                    mode="sequential",
                )
                val_losses = []
                with torch.no_grad():
                    for _ in range(args.eval_batches):
                        vx, vy, vdoc = eval_ds.sample_batch(args.batch_size, device)
                        with autocast_ctx():
                            vout = model(input_ids=vx, labels=vy, doc_ids=vdoc, return_logits=False)
                        val_losses.append(float(vout.lm_loss))
                val_lm = reduce_mean(sum(val_losses) / max(1, len(val_losses)), parallel)

            now = time.perf_counter()
            win_elapsed = max(1e-6, now - step_window_start)
            global_tps = step_window_tokens / win_elapsed
            tps_per_gpu = global_tps / parallel.world_size
            est_tflops = (tps_per_gpu * flops_per_token) / 1e12
            rem_steps = max(0, args.steps - step)
            eta_sec = (rem_steps * tokens_per_step_global) / max(1e-6, global_tps)
            step_window_start = now
            step_window_tokens = 0

            rec: dict[str, Any] = {
                "step": step,
                "lr": round(lr, 7),
                "lm_loss": round(global_lm, 4),
                "aux_loss": round(global_aux, 4),
                "grad_norm": round(grad_norm, 4),
                "tokens_seen": tokens_seen,
                "global_tok_per_sec": round(global_tps, 1),
                "tok_per_sec_per_gpu": round(tps_per_gpu, 1),
                "est_tflops_per_gpu": round(est_tflops, 2),
                "elapsed_sec": round(now - started, 2),
                "eta_sec": round(eta_sec, 1),
            }
            if val_lm is not None:
                rec["val_lm_loss"] = round(val_lm, 4)
            if device.type == "cuda":
                rec["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)

            if parallel.is_main:
                history.append(rec)
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
                if wandb_run is not None:
                    wandb_run.log(rec, step=step)

        if args.save_every > 0 and (step % args.save_every == 0) and step < args.steps:
            saved = save_checkpoint(
                args.output,
                step,
                model,
                optimizer,
                parallel,
                config_dict=cfg.to_dict(),
                dataset_state=dataset.state_dict(),
                history=history,
                tokens_seen=tokens_seen,
                keep_last=args.keep_last,
            )
            if parallel.is_main:
                print(json.dumps({"event": "checkpoint_saved", "step": step, "path": str(saved)}), flush=True)

    # Final checkpoint & summary
    if args.save_final:
        saved = save_checkpoint(
            args.output,
            args.steps,
            model,
            optimizer,
            parallel,
            config_dict=cfg.to_dict(),
            dataset_state=dataset.state_dict(),
            history=history,
            tokens_seen=tokens_seen,
            keep_last=args.keep_last,
        )
        if parallel.is_main:
            print(json.dumps({"event": "checkpoint_saved", "step": args.steps, "path": str(saved)}), flush=True)

    if parallel.is_main:
        summary = {
            "preset": args.preset,
            "world_size": parallel.world_size,
            "dp_size": parallel.dp_size,
            "ep_size": parallel.ep_size,
            "fsdp2": use_fsdp,
            "parameters": param_summary,
            "steps": args.steps,
            "tokens_per_step_global": tokens_per_step_global,
            "total_tokens": tokens_seen,
            "history": history,
        }
        (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if wandb_run is not None:
            wandb_run.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Inspect preset parameter counts, sharded memory plan, and optional GPU throughput")
    p_probe.add_argument("--preset", choices=sorted(PRESETS), default="10b-moe")
    p_probe.add_argument("--world-size", type=int, default=8)
    p_probe.add_argument("--ep-size", type=int, default=1)
    p_probe.add_argument("--benchmark", action="store_true")
    p_probe.add_argument("--batch-size", type=int, default=2)
    p_probe.add_argument("--seq-len", type=int, default=4096)
    p_probe.add_argument("--steps", type=int, default=5)
    p_probe.add_argument("--grad-ckpt", action="store_true")
    p_probe.add_argument("--compile", action="store_true")
    p_probe.set_defaults(func=cmd_probe)

    p_prep = sub.add_parser("prepare-pt", help="Convert existing .pt token cache into uint32 mmap shards")
    p_prep.add_argument("--source", type=Path, required=True)
    p_prep.add_argument("--output", type=Path, required=True)
    p_prep.set_defaults(func=cmd_prepare_pt)

    p_hf = sub.add_parser("prepare-hf", help="Stream a HuggingFace dataset into uint32 mmap shards")
    p_hf.add_argument("--dataset", type=str, required=True, help="e.g. HuggingFaceFW/fineweb-edu")
    p_hf.add_argument("--config", type=str, default=None, help="e.g. sample-10BT")
    p_hf.add_argument("--split", type=str, default="train")
    p_hf.add_argument("--text-field", type=str, default="text")
    p_hf.add_argument("--tokenizer", type=str, required=True, help="HF repo id or local tokenizer.json")
    p_hf.add_argument("--output", type=Path, required=True)
    p_hf.add_argument("--train-tokens", type=int, default=1_000_000_000)
    p_hf.add_argument("--val-tokens", type=int, default=20_000_000)
    p_hf.add_argument("--shard-tokens", type=int, default=100_000_000)
    p_hf.add_argument("--batch-docs", type=int, default=256)
    p_hf.add_argument("--eos-token-id", type=int, default=None)
    p_hf.add_argument("--vocab-size", type=int, default=None)
    p_hf.set_defaults(func=cmd_prepare_hf)

    p_mix = sub.add_parser("prepare-mix", help="Stream & mix multiple HuggingFace corpora into weighted uint32 mmap shards")
    p_mix.add_argument("--recipe", choices=sorted(BUILTIN_RECIPES), default="atri-mix-a")
    p_mix.add_argument("--recipe-file", type=Path, default=None, help="Optional JSON list of CorpusSource dicts")
    p_mix.add_argument("--tokenizer", type=str, default="Qwen/Qwen2.5-0.5B", help="HF repo id or local tokenizer.json")
    p_mix.add_argument("--output", type=Path, required=True)
    p_mix.add_argument("--train-tokens", type=int, default=5_000_000_000)
    p_mix.add_argument("--val-tokens", type=int, default=20_000_000)
    p_mix.add_argument("--shard-tokens", type=int, default=100_000_000)
    p_mix.add_argument("--batch-docs", type=int, default=256)
    p_mix.add_argument("--eos-token-id", type=int, default=151643)
    p_mix.add_argument("--vocab-size", type=int, default=151936)
    p_mix.set_defaults(func=cmd_prepare_mix)

    p_train = sub.add_parser("train", help="Train Atri (single-GPU, FSDP2 multi-GPU, or 2D FSDP2+EP multi-node)")
    p_train.add_argument("--preset", choices=sorted(PRESETS), default="10b-moe")
    p_train.add_argument("--data", type=Path, required=True)
    p_train.add_argument("--output", type=Path, required=True)
    p_train.add_argument("--steps", type=int, default=1000)
    p_train.add_argument("--batch-size", type=int, default=2)
    p_train.add_argument("--grad-accum", type=int, default=4)
    p_train.add_argument("--seq-len", type=int, default=4096)
    p_train.add_argument("--data-mode", choices=("sequential", "random"), default="sequential")
    p_train.add_argument("--vocab-size", type=int, default=None, help="Optional padded vocab size >= dataset vocab")
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--min-lr-ratio", type=float, default=0.1)
    p_train.add_argument("--warmup-steps", type=int, default=100)
    p_train.add_argument("--weight-decay", type=float, default=0.1)
    p_train.add_argument("--max-grad-norm", type=float, default=1.0)
    p_train.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p_train.add_argument("--ep-size", type=int, default=1, help="Expert Parallelism degree (divides WORLD_SIZE & num_routed_experts)")
    p_train.add_argument("--no-fsdp", action="store_true", help="Disable FSDP2 sharding")
    p_train.add_argument("--grad-ckpt", action="store_true")
    p_train.add_argument("--compile", action="store_true", help="Compile each AtriBlock with torch.compile")
    p_train.add_argument("--log-every", type=int, default=20)
    p_train.add_argument("--eval-every", type=int, default=0, help="0 means same as --log-every")
    p_train.add_argument("--eval-batches", type=int, default=16)
    p_train.add_argument("--save-every", type=int, default=500, help="Save DCP checkpoint every N steps (0 disables periodic)")
    p_train.add_argument("--keep-last", type=int, default=3, help="Keep only last K checkpoints (0 keeps all)")
    p_train.add_argument("--no-save-final", dest="save_final", action="store_false")
    p_train.set_defaults(save_final=True)
    p_train.add_argument("--resume", type=str, default=None, help="'auto' or explicit checkpoint directory path")
    p_train.add_argument("--wandb-project", type=str, default=None)
    p_train.add_argument("--wandb-run-name", type=str, default=None)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p_train.set_defaults(func=cmd_train)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
