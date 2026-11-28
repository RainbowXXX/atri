"""Comprehensive tests for 10B-MoE+ distributed infrastructure:
- Native CUDA BF16 F.grouped_mm forward/backward exactness
- DeltaNet doc_ids_to_cu_seqlens packing
- Rank-disjoint PackedShardDataset & checkpointable cursor resume
- Multi-rank FSDP2 (ep=1), EP+FSDP2 (world=2, ep=2), and 2D FSDP2+EP (world=4, dp=2, ep=2)
- Exact gradient equivalence between 1-rank baseline and 2-rank EP
- Distributed Checkpoint (DCP) save -> reload -> exact step continuation
"""

from __future__ import annotations

import os
from pathlib import Path
import socket
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from atri import AtriConfig, AtriForCausalLM
from atri.checkpoint import load_checkpoint, resolve_checkpoint_dir, save_checkpoint
from atri.data import BUILTIN_RECIPES, CorpusSource, PackedShardDataset, build_mmap_shard, prepare_mixed_shards
from atri.distributed import (
    build_parallel_model,
    clip_grad_norm_distributed,
    destroy_distributed,
    estimate_sharded_memory_gib,
    init_distributed,
)
from atri.layers.deltanet import doc_ids_to_cu_seqlens
from atri.layers.moe import MoELayer, _grouped_expert_ffn


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker_ep_grad_equivalence(rank: int, world_size: int, port: int, result_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    parallel = init_distributed(ep_size=world_size, device_arg="cpu")
    try:
        cfg = AtriConfig.from_preset("tiny")
        # Build reference identical single-rank model on CPU with deterministic seed
        torch.manual_seed(123)
        ref_model = AtriForCausalLM(cfg).train()

        # Build distributed model with identical initial weights sliced for EP (without FSDP so grads are plain tensors)
        torch.manual_seed(123)
        ep_model = AtriForCausalLM(cfg).train()
        for blk in ep_model.model.layers:
            if isinstance(blk.ffn, MoELayer):
                blk.ffn.enable_expert_parallel(parallel.ep_group)

        # Deterministic global batch of size 4 split across 2 ranks (2 samples per rank)
        gen = torch.Generator().manual_seed(777)
        full_x = torch.randint(4, cfg.vocab_size, (4, 16), generator=gen)
        full_y = torch.randint(4, cfg.vocab_size, (4, 16), generator=gen)

        local_x = full_x[rank * 2 : (rank + 1) * 2]
        local_y = full_y[rank * 2 : (rank + 1) * 2]

        out_ep = ep_model(input_ids=local_x, labels=local_y, reset_on_eos=True, return_logits=False)
        out_ep.loss.backward()

        # Average non-expert gradients manually (matching FSDP2 world_mesh AVG)
        for name, p in ep_model.named_parameters():
            if ".experts." not in name and p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        # Compute exact global grad norm across EP + replicated params
        ep_grad_norm = clip_grad_norm_distributed(ep_model, max_norm=0.0, parallel=parallel, is_fsdp=False)

        # Gather rank 0 + rank 1 expert grads & losses for exact comparison against single-rank reference
        local_losses = torch.tensor([float(out_ep.lm_loss.detach()), float(out_ep.aux_loss.detach())])
        dist.all_reduce(local_losses, op=dist.ReduceOp.AVG)

        # Compare layer 1 MoE expert gradients
        ep_moe = ep_model.model.layers[1].ffn
        assert isinstance(ep_moe, MoELayer)
        gathered_gu = [torch.empty_like(ep_moe.w_gate_up.grad) for _ in range(world_size)]
        gathered_dn = [torch.empty_like(ep_moe.w_down.grad) for _ in range(world_size)]
        dist.all_gather(gathered_gu, ep_moe.w_gate_up.grad.contiguous(), group=parallel.ep_group)
        dist.all_gather(gathered_dn, ep_moe.w_down.grad.contiguous(), group=parallel.ep_group)

        if rank == 0:
            # Reference: compute average of per-rank losses (exact match to distributed DP average)
            ref_loss_0 = ref_model(input_ids=full_x[:2], labels=full_y[:2], reset_on_eos=True, return_logits=False)
            ref_loss_1 = ref_model(input_ids=full_x[2:], labels=full_y[2:], reset_on_eos=True, return_logits=False)
            ref_total = 0.5 * (ref_loss_0.loss + ref_loss_1.loss)
            ref_total.backward()

            ref_moe = ref_model.model.layers[1].ffn
            assert isinstance(ref_moe, MoELayer)
            full_ep_gu_grad = torch.cat(gathered_gu, dim=0)
            full_ep_dn_grad = torch.cat(gathered_dn, dim=0)

            ref_grad_norm = float(
                torch.sqrt(sum(p.grad.float().pow(2).sum() for p in ref_model.parameters() if p.grad is not None))
            )

            torch.testing.assert_close(full_ep_gu_grad, ref_moe.w_gate_up.grad, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(full_ep_dn_grad, ref_moe.w_down.grad, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(
                ep_model.model.embed_tokens.weight.grad,
                ref_model.model.embed_tokens.weight.grad,
                atol=1e-4,
                rtol=1e-4,
            )
            assert abs(ep_grad_norm - ref_grad_norm) < 1e-3, f"grad norm mismatch: {ep_grad_norm} vs {ref_grad_norm}"
            Path(result_path).write_text("OK", encoding="utf-8")
    finally:
        destroy_distributed(parallel)


def _worker_fsdp2_ep_dcp_roundtrip(
    rank: int,
    world_size: int,
    ep_size: int,
    port: int,
    work_dir: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    parallel = init_distributed(ep_size=ep_size, device_arg="cpu")
    try:
        root = Path(work_dir)
        shard_dir = root / "shards"
        out_dir = root / f"run_w{world_size}_ep{ep_size}"

        cfg = AtriConfig.from_preset("tiny")
        ds = PackedShardDataset(
            shard_dir,
            "train",
            seq_len=16,
            seed=42,
            rank=parallel.rank,
            world_size=parallel.world_size,
            mode="sequential",
        )

        # Build FSDP2 (+ optional EP) model from meta device and run 3 steps
        model = build_parallel_model(
            cfg,
            parallel,
            use_fsdp=True,
            precision="fp32",
            grad_ckpt=True,
            compile_blocks=False,
            seed=42,
        )
        opt = torch.optim.AdamW(model.param_groups(0.1), lr=1e-3, betas=(0.9, 0.95))

        for step in range(1, 4):
            opt.zero_grad(set_to_none=True)
            x, y, doc_ids = ds.sample_batch(2, parallel.device)
            out = model(input_ids=x, labels=y, doc_ids=doc_ids, return_logits=False)
            out.loss.backward()
            gn = clip_grad_norm_distributed(model, 1.0, parallel, is_fsdp=True)
            assert gn > 0.0 and torch.isfinite(torch.tensor(gn))
            opt.step()
            model.update_router_biases()

        # Verify router_bias stays synchronized identically across all ranks
        rb = model.model.layers[1].ffn.router_bias.clone()
        rb_list = [torch.empty_like(rb) for _ in range(world_size)]
        dist.all_gather(rb_list, rb)
        for other in rb_list[1:]:
            torch.testing.assert_close(rb_list[0], other, atol=0.0, rtol=0.0)

        # Save DCP checkpoint at step 3
        save_checkpoint(
            out_dir,
            step=3,
            model=model,
            optimizer=opt,
            parallel=parallel,
            config_dict=cfg.to_dict(),
            dataset_state=ds.state_dict(),
            history=[{"step": 3, "lm_loss": float(out.lm_loss.detach())}],
            tokens_seen=3 * 2 * 16 * world_size,
            keep_last=2,
        )

        # Advance original model 1 more step to obtain exact expected loss at step 4
        x4, y4, d4 = ds.sample_batch(2, parallel.device)
        out_expected = model(input_ids=x4, labels=y4, doc_ids=d4, return_logits=False)
        expected_loss = float(out_expected.lm_loss.detach())

        # Build a brand new model/optimizer/dataset with DIFFERENT seed and resume from step 3
        model2 = build_parallel_model(
            cfg,
            parallel,
            use_fsdp=True,
            precision="fp32",
            grad_ckpt=True,
            compile_blocks=False,
            seed=999,
        )
        opt2 = torch.optim.AdamW(model2.param_groups(0.1), lr=1e-3, betas=(0.9, 0.95))
        ds2 = PackedShardDataset(
            shard_dir,
            "train",
            seq_len=16,
            seed=42,
            rank=parallel.rank,
            world_size=parallel.world_size,
            mode="sequential",
        )

        ckpt_dir = resolve_checkpoint_dir(out_dir, "auto")
        assert ckpt_dir is not None
        meta = load_checkpoint(ckpt_dir, model2, opt2, parallel)
        assert meta["step"] == 3
        ds2.load_state_dict(meta["dataset_state"])

        x4_r, y4_r, d4_r = ds2.sample_batch(2, parallel.device)
        torch.testing.assert_close(x4_r, x4)
        torch.testing.assert_close(y4_r, y4)
        out_resumed = model2(input_ids=x4_r, labels=y4_r, doc_ids=d4_r, return_logits=False)
        resumed_loss = float(out_resumed.lm_loss.detach())
        assert abs(resumed_loss - expected_loss) < 1e-5, f"resumed {resumed_loss} != expected {expected_loss}"

        # Verify step 4 backward + optimizer step succeeds cleanly after DCP load
        opt2.zero_grad(set_to_none=True)
        out_resumed.loss.backward()
        clip_grad_norm_distributed(model2, 1.0, parallel, is_fsdp=True)
        opt2.step()

        if rank == 0:
            (out_dir / "PASSED").write_text("OK", encoding="utf-8")
    finally:
        destroy_distributed(parallel)


class TestDistributedInfrastructure(unittest.TestCase):
    def test_doc_ids_to_cu_seqlens(self) -> None:
        doc_ids = torch.tensor(
            [
                [0, 0, 0, 1, 1, 2],
                [0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        cu = doc_ids_to_cu_seqlens(doc_ids)
        self.assertEqual(cu.tolist(), [0, 3, 5, 6, 12])

    @unittest.skipUnless(torch.cuda.is_available() and hasattr(F, "grouped_mm"), "Requires CUDA + F.grouped_mm")
    def test_cuda_bf16_grouped_mm_matches_loop(self) -> None:
        device = torch.device("cuda")
        torch.manual_seed(17)
        E, D, d_exp = 8, 256, 192
        counts = torch.tensor([11, 0, 5, 19, 0, 3, 7, 13], device=device, dtype=torch.int64)
        M = int(counts.sum().item())

        x_fast = torch.randn(M, D, device=device, dtype=torch.bfloat16, requires_grad=True)
        w_gu_fast = torch.randn(E, 2 * d_exp, D, device=device, dtype=torch.bfloat16, requires_grad=True)
        w_dn_fast = torch.randn(E, D, d_exp, device=device, dtype=torch.bfloat16, requires_grad=True)

        y_fast = _grouped_expert_ffn(x_fast, counts, w_gu_fast, w_dn_fast)
        y_fast.float().square().mean().backward()

        # Reference FP32/BF16 per-expert loop
        x_ref = x_fast.detach().clone().requires_grad_(True)
        w_gu_ref = w_gu_fast.detach().clone().requires_grad_(True)
        w_dn_ref = w_dn_fast.detach().clone().requires_grad_(True)
        outs = []
        s = 0
        for e, c in enumerate(counts.tolist()):
            if c == 0:
                continue
            gu = F.linear(x_ref[s : s + c], w_gu_ref[e])
            g, u = gu.chunk(2, dim=-1)
            outs.append(F.linear(F.silu(g) * u, w_dn_ref[e]))
            s += c
        y_ref = torch.cat(outs, dim=0)
        y_ref.float().square().mean().backward()

        torch.testing.assert_close(y_fast, y_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(x_fast.grad, x_ref.grad, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(w_gu_fast.grad, w_gu_ref.grad, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(w_dn_fast.grad, w_dn_ref.grad, atol=1e-2, rtol=1e-2)

    def test_packed_dataset_rank_disjoint_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = Path(tmp)
            docs = [[10 + (i % 50) for i in range(j, j + 25)] for j in range(120)]
            build_mmap_shard(docs, shard_dir, "train", eos_token_id=0, vocab_size=128, shard_tokens=500)

            ds0 = PackedShardDataset(shard_dir, "train", seq_len=16, seed=7, rank=0, world_size=2, mode="sequential")
            ds1 = PackedShardDataset(shard_dir, "train", seq_len=16, seed=7, rank=1, world_size=2, mode="sequential")
            x0, _, _ = ds0.sample_batch(3, torch.device("cpu"))
            x1, _, _ = ds1.sample_batch(3, torch.device("cpu"))
            # Sequential rank-0 and rank-1 windows must be distinct
            self.assertFalse(torch.equal(x0, x1))

            saved_state = ds0.state_dict()
            next_x, next_y, _ = ds0.sample_batch(2, torch.device("cpu"))

            ds0_resumed = PackedShardDataset(shard_dir, "train", seq_len=16, seed=7, rank=0, world_size=2, mode="sequential")
            ds0_resumed.load_state_dict(saved_state)
            res_x, res_y, _ = ds0_resumed.sample_batch(2, torch.device("cpu"))
            torch.testing.assert_close(res_x, next_x)
            torch.testing.assert_close(res_y, next_y)

    def test_prepare_mixed_shards_weighted_interleaving(self) -> None:
        sources = [
            CorpusSource(name="en", dataset="mock/en", weight=0.6, text_field="text"),
            CorpusSource(name="zh", dataset="mock/zh", weight=0.3, text_field="text"),
            CorpusSource(name="code", dataset="mock/code", weight=0.1, text_field="content"),
        ]

        def _mock_stream(src: CorpusSource):
            base_tok = {"en": 10, "zh": 20, "code": 30}[src.name]
            for i in range(200):
                yield {src.text_field: f"{base_tok} " * 25}

        def _mock_tok(_ref: str):
            def _enc(texts: list[str]) -> list[list[int]]:
                return [[int(w) for w in t.split()] for t in texts]

            return _enc, 128, 0

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            res = prepare_mixed_shards(
                sources=sources,
                output_dir=out,
                tokenizer_ref="mock",
                target_train_tokens=6000,
                target_val_tokens=1000,
                shard_tokens=2500,
                batch_docs=4,
                eos_token_id=0,
                vocab_size_override=128,
                stream_factory=_mock_stream,
                tokenizer_loader=_mock_tok,
            )
            tr = res["train"]
            self.assertEqual(tr["total_tokens"], 6000)
            self.assertGreaterEqual(len(tr["shards"]), 2)
            fracs = {s["name"]: s["actual_fraction"] for s in tr["sources"]}
            self.assertAlmostEqual(fracs["en"], 0.6, delta=0.08)
            self.assertAlmostEqual(fracs["zh"], 0.3, delta=0.08)
            self.assertAlmostEqual(fracs["code"], 0.1, delta=0.08)
            # Confirm resulting shards load cleanly into PackedShardDataset
            ds = PackedShardDataset(out, "train", seq_len=32, seed=1)
            x, y, doc_ids = ds.sample_batch(2, torch.device("cpu"))
            self.assertEqual(x.shape, (2, 32))
            self.assertTrue(((x != 0) | (y == -100)).all())
            # Also verify built-in Recipe A weights sum cleanly to 1.0
            self.assertAlmostEqual(sum(s.weight for s in BUILTIN_RECIPES["atri-mix-a"]), 1.0, places=6)

    def test_memory_estimator_10b_and_40b(self) -> None:
        for preset, ws, ep, max_gib in [
            ("10b-moe", 8, 8, 60.0),
            ("40b-moe", 32, 8, 60.0),
        ]:
            cfg = AtriConfig.from_preset(preset)
            with torch.device("meta"):
                m = AtriForCausalLM(cfg)
                summary = m.parameter_summary()
            plan = estimate_sharded_memory_gib(summary, cfg, world_size=ws, ep_size=ep, batch_size=2, seq_len=4096, grad_ckpt=True)
            self.assertLess(plan["estimated_total_per_gpu_gib"], max_gib)

    def test_ep_exact_gradient_equivalence_2_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res_path = str(Path(tmp) / "ep_ok.txt")
            port = _free_port()
            mp.spawn(_worker_ep_grad_equivalence, args=(2, port, res_path), nprocs=2, join=True)
            self.assertEqual(Path(res_path).read_text(encoding="utf-8"), "OK")

    def test_fsdp2_and_2d_ep_dcp_save_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AtriConfig.from_preset("tiny")
            docs = [[10 + (k % 100) for k in range(20)] for _ in range(200)]
            build_mmap_shard(docs, root / "shards", "train", eos_token_id=0, vocab_size=cfg.vocab_size, shard_tokens=1000)

            # 1) Pure FSDP2 (world=2, ep=1)
            mp.spawn(_worker_fsdp2_ep_dcp_roundtrip, args=(2, 1, _free_port(), str(root)), nprocs=2, join=True)
            self.assertTrue((root / "run_w2_ep1" / "PASSED").exists())

            # 2) EP=world (world=2, dp=1, ep=2)
            mp.spawn(_worker_fsdp2_ep_dcp_roundtrip, args=(2, 2, _free_port(), str(root)), nprocs=2, join=True)
            self.assertTrue((root / "run_w2_ep2" / "PASSED").exists())

            # 3) Full 2D FSDP2 + EP (world=4, dp=2, ep=2)
            mp.spawn(_worker_fsdp2_ep_dcp_roundtrip, args=(4, 2, _free_port(), str(root)), nprocs=4, join=True)
            self.assertTrue((root / "run_w4_ep2" / "PASSED").exists())


if __name__ == "__main__":
    unittest.main()
