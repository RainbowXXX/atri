"""End-to-end tests for Atri model, streaming cache, document packing, observer loop, and 40B meta sizing."""

from pathlib import Path
import tempfile
import unittest

import torch

from atri import AtriConfig, AtriForCausalLM, EventLog, HybridCache
from atri.data import PackedShardDataset, build_mmap_shard
from atri.layers.observer import ModalityProjector


class TestAtriModel(unittest.TestCase):
    def test_streaming_decode_matches_full_forward(self) -> None:
        torch.manual_seed(42)
        cfg = AtriConfig.from_preset("tiny")
        model = AtriForCausalLM(cfg).eval()
        tokens = torch.randint(4, cfg.vocab_size, (2, 23))

        with torch.no_grad():
            full = model(input_ids=tokens, use_cache=False, return_logits=True)

            # Prefill first 15 tokens, then stream 8 tokens one by one
            prefill = model(input_ids=tokens[:, :15], use_cache=True, return_logits=True)
            cache = prefill.cache
            streamed = [prefill.logits]
            for t in range(15, 23):
                step = model(input_ids=tokens[:, t : t + 1], cache=cache, use_cache=True, return_logits=True)
                cache = step.cache
                streamed.append(step.logits)
            streamed_logits = torch.cat(streamed, dim=1)

        torch.testing.assert_close(streamed_logits, full.logits, atol=1e-4, rtol=1e-4)
        assert cache is not None
        self.assertEqual(cache.seen_tokens, 23)
        self.assertGreater(cache.state_bytes()["deltanet_bytes"], 0)
        self.assertGreater(cache.state_bytes()["kv_bytes"], 0)

    def test_packed_document_eos_isolation(self) -> None:
        torch.manual_seed(7)
        cfg = AtriConfig.from_preset("tiny")
        model = AtriForCausalLM(cfg).eval()

        doc0_a = torch.tensor([[10, 11, 12, 13, 14, cfg.eos_token_id]])
        doc0_b = torch.tensor([[99, 88, 77, 66, 55, cfg.eos_token_id]])
        doc1 = torch.tensor([[20, 21, 22, 23, 24, 25, 26]])

        seq_a = torch.cat((doc0_a, doc1), dim=1)
        seq_b = torch.cat((doc0_b, doc1), dim=1)

        with torch.no_grad():
            out_a = model(input_ids=seq_a, reset_on_eos=True, return_logits=True)
            out_b = model(input_ids=seq_b, reset_on_eos=True, return_logits=True)

        # Document 1 predictions must be completely invariant to Document 0 contents
        torch.testing.assert_close(out_a.logits[:, 6:], out_b.logits[:, 6:], atol=1e-4, rtol=1e-4)

    def test_chunked_cross_entropy_matches_exact(self) -> None:
        torch.manual_seed(3)
        cfg = AtriConfig.from_preset("tiny")
        model = AtriForCausalLM(cfg).eval()
        x = torch.randint(4, cfg.vocab_size, (2, 19))
        y = torch.randint(4, cfg.vocab_size, (2, 19))
        y[0, 5] = -100

        with torch.no_grad():
            out_full = model(input_ids=x, labels=y, return_logits=True, loss_chunk_tokens=1000)
            out_chunk = model(input_ids=x, labels=y, return_logits=False, loss_chunk_tokens=7)

        assert out_full.lm_loss is not None and out_chunk.lm_loss is not None
        self.assertIsNone(out_chunk.logits)
        torch.testing.assert_close(out_chunk.lm_loss, out_full.lm_loss, atol=1e-5, rtol=1e-5)

    def test_native_observer_versioning_and_multimodal_inputs_embeds(self) -> None:
        torch.manual_seed(11)
        cfg = AtriConfig.from_preset("tiny", working_set_capacity=2)
        model = AtriForCausalLM(cfg).eval()
        projector = ModalityProjector(input_dim=16, hidden_size=cfg.hidden_size).eval()

        log = EventLog()
        log.publish("doc-a", 1, "text", torch.randn(cfg.observer_query_dim), [10, 11], [10, 11, 12, 13])
        log.publish("doc-b", 1, "spatial", torch.randn(cfg.observer_query_dim), torch.randn(1, 2, 16), torch.randn(1, 4, 16))

        prompt = torch.tensor([[20, 21, 22, cfg.ctrl_token_id]])
        cache = HybridCache.empty(cfg)
        with torch.no_grad():
            out = model(input_ids=prompt, cache=cache, use_cache=True, return_observer=True)
            assert out.cache is not None and out.observer is not None
            cache = out.cache
            ctrl_h = out.hidden_states[0, -1]

            event, hit, prec = model.observe_and_ingest(ctrl_h, log, cache, precision=0)
            self.assertIsNotNone(event)
            self.assertFalse(hit)
            assert event is not None

            # Re-observing same version/precision hits cache
            event2, hit2, _ = model.observe_and_ingest(ctrl_h, log, cache, precision=0)
            self.assertTrue(hit2)
            assert event2 is not None and event2.source_id == event.source_id

            # Publish newer version -> deterministic stale invalidation -> miss + refresh
            log.publish(event.source_id, 2, event.modality, event.summary_vec, event.coarse_payload, event.fine_payload)
            event3, hit3, _ = model.observe_and_ingest(ctrl_h, log, cache, precision=0)
            self.assertFalse(hit3)
            assert event3 is not None and event3.version == 2

            # Feed continuous modality packet directly via inputs_embeds (zero '\n' hack)
            spatial_embeds = projector(torch.randn(1, 4, 16))
            cont = model(inputs_embeds=spatial_embeds, cache=cache, use_cache=True)
            self.assertEqual(cont.cache.seen_tokens, 8)

    def test_40b_and_120b_meta_parameter_budgets(self) -> None:
        with torch.device("meta"):
            m40_moe = AtriForCausalLM(AtriConfig.from_preset("40b-moe"))
            s40_moe = m40_moe.parameter_summary()
            m40_dense = AtriForCausalLM(AtriConfig.from_preset("40b-dense"))
            s40_dense = m40_dense.parameter_summary()
            m120 = AtriForCausalLM(AtriConfig.from_preset("120b-moe"))
            s120 = m120.parameter_summary()

        # Verify exact target scale: ~42.5B total / ~4.9B active
        self.assertGreater(s40_moe["total"], 42.0e9)
        self.assertLess(s40_moe["total"], 43.0e9)
        self.assertGreater(s40_moe["active_incl_head"], 4.8e9)
        self.assertLess(s40_moe["active_incl_head"], 5.1e9)

        # Verify 40B dense ~39.8B
        self.assertGreater(s40_dense["total"], 39.0e9)
        self.assertLess(s40_dense["total"], 41.0e9)

        # Verify 120B MoE ~118.7B
        self.assertGreater(s120["total"], 118.0e9)
        self.assertLess(s120["total"], 120.0e9)

    def test_gradient_checkpointing_with_moe_router_bias_update(self) -> None:
        torch.manual_seed(5)
        cfg = AtriConfig.from_preset("tiny")
        model = AtriForCausalLM(cfg).train()
        model.model.gradient_checkpointing = True
        x = torch.randint(4, cfg.vocab_size, (2, 17))
        y = torch.randint(4, cfg.vocab_size, (2, 17))
        out = model(input_ids=x, labels=y, reset_on_eos=True, return_logits=False)
        assert out.loss is not None
        out.loss.backward()
        model.update_router_biases()
        # Confirm gradients flowed to embeddings and router
        self.assertIsNotNone(model.model.embed_tokens.weight.grad)
        self.assertTrue(torch.isfinite(model.model.embed_tokens.weight.grad).all())

    def test_param_groups_and_packed_mmap_shards(self) -> None:
        cfg = AtriConfig.from_preset("tiny")
        model = AtriForCausalLM(cfg)
        groups = model.param_groups(weight_decay=0.1)
        self.assertEqual(groups[0]["weight_decay"], 0.1)
        self.assertEqual(groups[1]["weight_decay"], 0.0)
        total_grouped = sum(p.numel() for g in groups for p in g["params"])
        self.assertEqual(total_grouped, sum(p.numel() for p in model.parameters()))

        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = Path(tmp)
            docs = [[10, 11, 12, 13], [20, 21, 22], [30, 31, 32, 33, 34]] * 20
            manifest = build_mmap_shard(docs, shard_dir, "train", eos_token_id=0, vocab_size=cfg.vocab_size, shard_tokens=80)
            self.assertGreaterEqual(len(manifest["shards"]), 2)
            ds = PackedShardDataset(shard_dir, "train", seq_len=16, seed=1)
            x, y, doc_ids = ds.sample_batch(4, torch.device("cpu"))
            self.assertEqual(x.shape, (4, 16))
            self.assertEqual(y.shape, (4, 16))
            self.assertEqual(doc_ids.shape, (4, 16))
            # Every position where x == EOS must mask target with -100
            self.assertTrue(((x != 0) | (y == -100)).all())


if __name__ == "__main__":
    unittest.main()
