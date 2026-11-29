"""Atri unified backbone: Hybrid Gated-DeltaNet + Gated GQA + Fine-Grained MoE + Native Observer."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .cache import Event, EventLog, HybridCache
from .config import AtriConfig
from .layers import (
    GatedDeltaNet,
    GatedGQA,
    MoELayer,
    NativeObserverHeads,
    ObserverOutput,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
)
from .layers.deltanet import doc_ids_to_cu_seqlens, precompute_conv_invalid_taps


def compute_doc_ids(input_ids: Tensor, eos_token_id: int) -> Tensor:
    """Assign each token a monotonically increasing integer document ID.

    The EOS token itself still belongs to the ending document; the token
    immediately following EOS starts the next document (triggering state reset).
    """
    is_eos = input_ids == eos_token_id
    shifted = F.pad(is_eos[:, :-1], (1, 0), value=False)
    return shifted.long().cumsum(dim=1)


def compute_position_ids(
    batch: int,
    seq_len: int,
    device: torch.device,
    past_seen: int = 0,
    doc_ids: Tensor | None = None,
) -> Tensor:
    """Compute RoPE position IDs, resetting to 0 at each packed document boundary."""
    if doc_ids is None:
        return torch.arange(past_seen, past_seen + seq_len, device=device, dtype=torch.long)[None, :].expand(batch, -1)
    # Vectorized segment-local position counter inside packed sequences
    pos = torch.arange(seq_len, device=device, dtype=torch.long)[None, :].expand(batch, -1)
    is_start = torch.ones(batch, seq_len, device=device, dtype=torch.bool)
    is_start[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    start_pos = torch.where(is_start, pos, 0).cummax(dim=1).values
    return pos - start_pos


class AtriBlock(nn.Module):
    def __init__(self, config: AtriConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_kind = config.layer_type(layer_idx)
        self.is_moe = config.is_moe_layer(layer_idx)

        self.input_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.layer_kind == "deltanet":
            self.mixer: nn.Module = GatedDeltaNet(config, layer_idx)
        else:
            self.mixer = GatedGQA(config, layer_idx)

        self.post_mixer_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.is_moe:
            self.ffn: nn.Module = MoELayer(config, layer_idx)
        else:
            self.ffn = SwiGLU(config.hidden_size, config.dense_intermediate_size)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        layer_state: Any = None,
        doc_ids: Tensor | None = None,
        use_cache: bool = False,
        cu_seqlens: Tensor | None = None,
        conv_invalid: list[tuple[Tensor, Tensor]] | None = None,
        gqa_mask: Tensor | None = None,
    ) -> tuple[Tensor, Any, Tensor]:
        normed = self.input_norm(x)
        if self.layer_kind == "deltanet":
            mixed, next_state = self.mixer(
                normed,
                layer_state=layer_state,
                doc_ids=doc_ids,
                use_cache=use_cache,
                cu_seqlens=cu_seqlens,
                conv_invalid=conv_invalid,
            )
        else:
            mixed, next_state = self.mixer(
                normed,
                cos=cos,
                sin=sin,
                layer_state=layer_state,
                doc_ids=doc_ids,
                use_cache=use_cache,
                attn_mask=gqa_mask,
            )
        x = x + mixed

        ffn_in = self.post_mixer_norm(x)
        if self.is_moe:
            ffn_out, aux_loss = self.ffn(ffn_in)
        else:
            ffn_out = self.ffn(ffn_in)
            aux_loss = x.new_zeros((), dtype=torch.float32)
        x = x + ffn_out
        return x, next_state, aux_loss


@dataclass
class AtriOutput:
    hidden_states: Tensor  # [B, T, D] after final_norm
    logits: Tensor | None = None  # [B, T, V] (omitted when using chunked loss without returning logits)
    loss: Tensor | None = None
    lm_loss: Tensor | None = None
    aux_loss: Tensor | None = None
    cache: HybridCache | None = None
    observer: ObserverOutput | None = None


class AtriModel(nn.Module):
    def __init__(self, config: AtriConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary = RotaryEmbedding(config.gqa_head_dim, base=config.rope_theta)
        self.layers = nn.ModuleList(AtriBlock(config, i) for i in range(config.num_layers))
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        cache: HybridCache | None = None,
        use_cache: bool = False,
        doc_ids: Tensor | None = None,
        position_ids: Tensor | None = None,
        reset_on_eos: bool = False,
    ) -> tuple[Tensor, HybridCache | None, Tensor]:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids or inputs_embeds")

        if inputs_embeds is not None:
            x = inputs_embeds
            B, T, _ = x.shape
            device = x.device
        else:
            assert input_ids is not None
            x = self.embed_tokens(input_ids)
            B, T = input_ids.shape
            device = input_ids.device
            if reset_on_eos and doc_ids is None:
                doc_ids = compute_doc_ids(input_ids, self.config.eos_token_id)

        past_seen = cache.seen_tokens if cache is not None else 0
        if position_ids is None:
            position_ids = compute_position_ids(B, T, device, past_seen=past_seen, doc_ids=doc_ids)
        cos, sin = self.rotary(position_ids, x.dtype)

        next_states = [None] * self.config.num_layers if use_cache else None
        total_aux = x.new_zeros((), dtype=torch.float32)

        # Precompute packed-document metadata ONCE per microbatch instead of inside every layer.
        cu_seqlens: Tensor | None = None
        conv_invalid: list[tuple[Tensor, Tensor]] | None = None
        shared_gqa_mask: Tensor | None = None
        if doc_ids is not None and cache is None and not use_cache:
            cu_seqlens = doc_ids_to_cu_seqlens(doc_ids)
            conv_invalid = precompute_conv_invalid_taps(doc_ids, self.config.dn_conv_kernel)
            q_pos = torch.arange(T, device=device)[:, None]
            k_pos = torch.arange(T, device=device)[None, :]
            causal = k_pos <= q_pos
            same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
            shared_gqa_mask = causal[None, None, :, :] & same_doc[:, None, :, :]

        for i, block in enumerate(self.layers):
            prev_state = cache.layer_states[i] if cache is not None else None
            if self.gradient_checkpointing and self.training and not use_cache:
                def _run(
                    h: Tensor,
                    c: Tensor,
                    s: Tensor,
                    d: Tensor | None,
                    _blk=block,
                    _cu=cu_seqlens,
                    _ci=conv_invalid,
                    _gm=shared_gqa_mask,
                ):
                    out_h, _, out_aux = _blk(
                        h,
                        c,
                        s,
                        layer_state=None,
                        doc_ids=d,
                        use_cache=False,
                        cu_seqlens=_cu,
                        conv_invalid=_ci,
                        gqa_mask=_gm,
                    )
                    return out_h, out_aux

                x, aux = grad_checkpoint(_run, x, cos, sin, doc_ids, use_reentrant=False)
                layer_next = None
            else:
                x, layer_next, aux = block(
                    x,
                    cos=cos,
                    sin=sin,
                    layer_state=prev_state,
                    doc_ids=doc_ids,
                    use_cache=use_cache,
                    cu_seqlens=cu_seqlens,
                    conv_invalid=conv_invalid,
                    gqa_mask=shared_gqa_mask,
                )
            total_aux = total_aux + aux
            if next_states is not None:
                next_states[i] = layer_next

        x = self.final_norm(x)
        next_cache = None
        if use_cache:
            assert next_states is not None
            ws = cache.working_set if cache is not None else HybridCache.empty(self.config).working_set
            next_cache = HybridCache(
                config=self.config,
                layer_states=next_states,
                seen_tokens=past_seen + T,
                working_set=ws,
            )
        num_moe = sum(1 for blk in self.layers if blk.is_moe)
        mean_aux = total_aux / max(1, num_moe)
        return x, next_cache, mean_aux


class AtriForCausalLM(nn.Module):
    """Full Atri language + native active-observer model ready to scale from 0.5B to 120B+."""

    def __init__(self, config: AtriConfig) -> None:
        super().__init__()
        self.config = config
        self.model = AtriModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.observer_heads = NativeObserverHeads(config) if config.enable_observer_heads else None
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.model.embed_tokens.weight.is_meta:
            return
        from torch.distributed.tensor import DTensor

        def _loc(t: Tensor) -> Tensor:
            return t.to_local() if isinstance(t, DTensor) else t

        std = self.config.initializer_range
        residual_std = std / math.sqrt(2.0 * self.config.num_layers)

        self.model.rotary.reset_parameters()
        nn.init.normal_(_loc(self.model.embed_tokens.weight), mean=0.0, std=std)
        if not self.config.tie_word_embeddings:
            nn.init.normal_(_loc(self.lm_head.weight), mean=0.0, std=std)

        for module in self.modules():
            if isinstance(module, RMSNorm):
                nn.init.ones_(_loc(module.weight))
            elif isinstance(module, nn.Linear):
                if module is self.lm_head:
                    continue
                nn.init.normal_(_loc(module.weight), mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(_loc(module.bias))

        # Depth-scaled residual output projections (never zero-init from scratch!)
        for block in self.model.layers:
            if isinstance(block.mixer, (GatedDeltaNet, GatedGQA)):
                nn.init.normal_(_loc(block.mixer.o_proj.weight), mean=0.0, std=residual_std)
            if isinstance(block.mixer, GatedDeltaNet):
                for conv in (block.mixer.q_conv, block.mixer.k_conv, block.mixer.v_conv):
                    bound = 1.0 / math.sqrt(conv.kernel_size)
                    nn.init.uniform_(_loc(conv.weight), -bound, bound)
                    nn.init.zeros_(_loc(conv.bias))
                block.mixer._init_gates()
            if isinstance(block.ffn, SwiGLU):
                nn.init.normal_(_loc(block.ffn.down_proj.weight), mean=0.0, std=residual_std)
            elif isinstance(block.ffn, MoELayer):
                _loc(block.ffn.router_bias).zero_()
                nn.init.normal_(_loc(block.ffn.w_gate_up), mean=0.0, std=std)
                nn.init.normal_(_loc(block.ffn.w_down), mean=0.0, std=residual_std)
                if block.ffn.shared_expert is not None:
                    nn.init.normal_(_loc(block.ffn.shared_expert.down_proj.weight), mean=0.0, std=residual_std)

    def param_groups(self, weight_decay: float = 0.1) -> list[dict[str, Any]]:
        """Separate 2D weight-decay matrices from 1D norms/biases/conv/embeddings,
        and keep FSDP2 DTensors in separate groups from local EP Tensors so
        `AdamW(..., fused=True)` never mixes DTensor and Tensor in one fused call.
        """
        from torch.distributed.tensor import DTensor

        decay_dt: list[nn.Parameter] = []
        decay_loc: list[nn.Parameter] = []
        no_decay_dt: list[nn.Parameter] = []
        no_decay_loc: list[nn.Parameter] = []
        seen: set[int] = set()
        for name, param in self.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            is_no_decay = (
                param.ndim < 2
                or "embed_tokens" in name
                or "norm" in name
                or "conv" in name
                or "bias" in name
                or "A_log" in name
            )
            is_dt = isinstance(param, DTensor)
            if is_no_decay:
                (no_decay_dt if is_dt else no_decay_loc).append(param)
            else:
                (decay_dt if is_dt else decay_loc).append(param)
        groups: list[dict[str, Any]] = []
        for params, wd in (
            (decay_dt, weight_decay),
            (decay_loc, weight_decay),
            (no_decay_dt, 0.0),
            (no_decay_loc, 0.0),
        ):
            if params:
                groups.append({"params": params, "weight_decay": wd})
        return groups

    def chunked_cross_entropy(
        self,
        hidden: Tensor,
        labels: Tensor,
        chunk_tokens: int = 1024,
        ignore_index: int = -100,
    ) -> Tensor:
        """Compute exact CE loss without materializing full [B*T, V] FP32 logits."""
        flat_h = hidden.reshape(-1, hidden.shape[-1])
        flat_y = labels.reshape(-1)
        valid_mask = flat_y != ignore_index
        valid_count = valid_mask.sum()
        if valid_count == 0:
            return hidden.new_zeros((), dtype=torch.float32)

        total_loss = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, flat_h.shape[0], chunk_tokens):
            end = min(start + chunk_tokens, flat_h.shape[0])
            y_c = flat_y[start:end]
            if not (y_c != ignore_index).any():
                continue
            logits_c = self.lm_head(flat_h[start:end]).float()
            total_loss = total_loss + F.cross_entropy(
                logits_c, y_c, ignore_index=ignore_index, reduction="sum"
            )
        return total_loss / valid_count.float()

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        labels: Tensor | None = None,
        cache: HybridCache | None = None,
        use_cache: bool = False,
        doc_ids: Tensor | None = None,
        position_ids: Tensor | None = None,
        reset_on_eos: bool = False,
        return_logits: bool = True,
        return_observer: bool = False,
        loss_chunk_tokens: int = 1024,
    ) -> AtriOutput:
        hidden, next_cache, aux_loss = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            use_cache=use_cache,
            doc_ids=doc_ids,
            position_ids=position_ids,
            reset_on_eos=reset_on_eos,
        )

        logits = self.lm_head(hidden) if (return_logits or (labels is None)) else None
        lm_loss = None
        total_loss = None
        if labels is not None:
            if logits is not None and hidden.shape[0] * hidden.shape[1] <= loss_chunk_tokens:
                lm_loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))
            else:
                lm_loss = self.chunked_cross_entropy(hidden, labels, chunk_tokens=loss_chunk_tokens)
            total_loss = lm_loss + self.config.router_aux_loss_coef * aux_loss

        observer_out = self.observer_heads(hidden) if (return_observer and self.observer_heads is not None) else None
        return AtriOutput(
            hidden_states=hidden,
            logits=logits,
            loss=total_loss,
            lm_loss=lm_loss,
            aux_loss=aux_loss,
            cache=next_cache,
            observer=observer_out,
        )

    @torch.no_grad()
    def observe_and_ingest(
        self,
        control_hidden: Tensor,
        log: EventLog,
        cache: HybridCache,
        precision: int | None = None,
    ) -> tuple[Event | None, bool, int]:
        """Use the backbone's native observer heads to query EventLog & maintain WorkingSet.

        Returns: (selected_event, cache_hit, chosen_precision).
        Zero external encoder or SpanReader: the retrieved payload can be fed straight
        back into `self.forward(input_ids=...)` or `inputs_embeds=...` with the same `cache`.
        """
        if self.observer_heads is None:
            raise RuntimeError("Observer heads are disabled in config")
        cache.working_set.sync_versions(log)
        obs = self.observer_heads(control_hidden.reshape(1, 1, -1))
        query_vec = obs.query_vec[0, 0]
        if precision is None:
            # Action 2 = READ_FINE, Action 1 = READ_COARSE
            action_logits = obs.action_logits[0, 0]
            chosen_precision = 1 if action_logits[2] >= action_logits[1] else 0
        else:
            chosen_precision = int(bool(precision))

        hits = log.query_top_k(query_vec, k=1)
        if not hits:
            return None, False, chosen_precision
        event, _ = hits[0]

        slot_idx = cache.working_set.find(event.source_id)
        if slot_idx is not None:
            slot = cache.working_set.slots[slot_idx]
            if not slot.stale and slot.version == event.version and slot.precision >= chosen_precision:
                cache.working_set.touch(slot_idx)
                return event, True, chosen_precision

        evict_idx = None
        if slot_idx is None and len(cache.working_set.slots) >= cache.working_set.capacity:
            summaries, meta = cache.working_set.slot_features(control_hidden.device, control_hidden.dtype)
            scores = self.observer_heads.score_eviction(control_hidden, summaries, meta, event.summary_vec)
            action = int(scores.argmax().item())
            evict_idx = action if action < len(cache.working_set.slots) else -1

        cache.working_set.upsert(event, chosen_precision, evict_index=evict_idx)
        return event, False, chosen_precision

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        cache: HybridCache | None = None,
    ) -> tuple[Tensor, HybridCache]:
        """Streaming O(1)-DeltaNet + cached-GQA autoregressive generation."""
        out = self.forward(input_ids=input_ids, cache=cache, use_cache=True, return_logits=True)
        cache = out.cache
        assert cache is not None and out.logits is not None

        generated: list[Tensor] = []
        next_logits = out.logits[:, -1, :]
        for _ in range(max_new_tokens):
            if temperature > 0.0:
                probs = F.softmax(next_logits.float() / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)
            generated.append(next_tok)
            if (next_tok == self.config.eos_token_id).all():
                break
            out = self.forward(input_ids=next_tok, cache=cache, use_cache=True, return_logits=True)
            cache = out.cache
            assert cache is not None and out.logits is not None
            next_logits = out.logits[:, -1, :]

        return torch.cat(generated, dim=1), cache

    @torch.no_grad()
    def update_router_biases(self, process_group: Any = None) -> None:
        """Apply aux-loss-free MoE router bias updates once per optimizer step.

        When `torch.distributed` is initialized, all-reduces expert loads across ranks
        in a single fused collective so `router_bias` remains identical everywhere.
        """
        moe_layers: list[MoELayer] = [
            blk.ffn
            for blk in self.model.layers
            if isinstance(blk.ffn, MoELayer) and blk.ffn._load_accum is not None and blk.ffn._load_steps > 0
        ]
        if not moe_layers:
            return

        mean_loads = torch.stack([m._load_accum / m._load_steps for m in moe_layers], dim=0)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(mean_loads, op=torch.distributed.ReduceOp.AVG, group=process_group)

        for m, mean_load in zip(moe_layers, mean_loads):
            target = 1.0 / m.num_experts
            m.router_bias.add_(m.bias_update_rate * (target - mean_load).sign())
            m._load_accum = None
            m._load_steps = 0

    def parameter_summary(self) -> dict[str, Any]:
        ep_extra = 0
        for blk in self.model.layers:
            if isinstance(blk.ffn, MoELayer) and blk.ffn.ep_size > 1:
                local_exp = blk.ffn.w_gate_up.numel() + blk.ffn.w_down.numel()
                ep_extra += local_exp * (blk.ffn.ep_size - 1)

        total = sum(p.numel() for p in self.parameters()) + ep_extra
        emb = self.model.embed_tokens.weight.numel()
        head = 0 if self.config.tie_word_embeddings else self.lm_head.weight.numel()
        obs = sum(p.numel() for p in self.observer_heads.parameters()) if self.observer_heads is not None else 0

        # Active parameters per token (exact count)
        inactive_experts = 0
        for blk in self.model.layers:
            if isinstance(blk.ffn, MoELayer):
                inactive_frac = (blk.ffn.num_experts - blk.ffn.top_k) / blk.ffn.num_experts
                expert_params = (blk.ffn.w_gate_up.numel() + blk.ffn.w_down.numel()) * blk.ffn.ep_size
                inactive_experts += int(round(expert_params * inactive_frac))

        active_incl_head = total - emb - inactive_experts
        active_core = active_incl_head - (self.lm_head.weight.numel())
        return {
            "total": total,
            "active_incl_head": active_incl_head,
            "active_core": active_core,
            "embedding": emb,
            "lm_head": head,
            "observer_heads": obs,
            "sparsity_ratio": total / max(1, active_incl_head),
        }
