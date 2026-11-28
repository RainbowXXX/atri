"""Configuration and scaling presets for Atri (0.5B -> 10B -> 40B -> 120B+)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class AtriConfig:
    # Core dimensions
    vocab_size: int = 131_072
    hidden_size: int = 3_072
    num_layers: int = 44
    attn_every: int = 4  # 3:1 Gated DeltaNet : GQA ratio (layers 3, 7, ..., 43 are GQA)
    tie_word_embeddings: bool = False
    rms_norm_eps: float = 1e-6

    # Gated DeltaNet (asymmetric value expansion for 2D matrix state capacity)
    dn_num_k_heads: int = 16
    dn_head_k_dim: int = 128
    dn_num_v_heads: int = 32
    dn_head_v_dim: int = 128
    dn_conv_kernel: int = 4
    dn_chunk_size: int = 64

    # Interleaved Gated GQA with RoPE + QK-Norm
    gqa_num_q_heads: int = 24
    gqa_num_kv_heads: int = 4
    gqa_head_dim: int = 128
    gqa_output_gate: bool = True
    sliding_window: int | None = None  # None = global attention; set e.g. 8192 for hybrid SWA
    global_attn_layers: tuple[int, ...] = ()  # Overrides sliding_window on specified layer indices
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 131_072

    # Feed-Forward / Fine-Grained MoE
    num_dense_layers: int = 1  # Layer 0 dense SwiGLU for routing stability
    dense_intermediate_size: int = 6_144
    num_routed_experts: int = 128
    num_experts_per_tok: int = 6
    expert_intermediate_size: int = 768
    shared_intermediate_size: int = 1_536
    router_bias_update_rate: float = 1e-3  # Aux-loss-free load balancing
    router_aux_loss_coef: float = 1e-4

    # Native active-observer heads (attached to final_norm)
    enable_observer_heads: bool = True
    observer_query_dim: int = 512
    observer_num_actions: int = 8
    observer_scorer_hidden: int = 512
    working_set_capacity: int = 16

    # Special token IDs (reserved at top of vocabulary by convention)
    eos_token_id: int = 0
    ctrl_token_id: int = 1
    obs_start_token_id: int = 2
    obs_end_token_id: int = 3

    # Initialization
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if self.hidden_size < 64 or self.num_layers < 1 or self.vocab_size < 16:
            raise ValueError("Invalid core dimensions")
        if self.attn_every < 1:
            raise ValueError("attn_every must be >= 1")
        if self.dn_num_v_heads % self.dn_num_k_heads != 0:
            raise ValueError("dn_num_v_heads must be a multiple of dn_num_k_heads")
        if self.gqa_num_q_heads % self.gqa_num_kv_heads != 0:
            raise ValueError("gqa_num_q_heads must be a multiple of gqa_num_kv_heads")
        if self.num_dense_layers < 0 or self.num_dense_layers > self.num_layers:
            raise ValueError("num_dense_layers must be in [0, num_layers]")
        if self.num_routed_experts < 1 or self.num_experts_per_tok < 1:
            raise ValueError("MoE expert counts must be positive")
        if self.num_experts_per_tok > self.num_routed_experts:
            raise ValueError("num_experts_per_tok cannot exceed num_routed_experts")
        if self.dn_chunk_size < 1 or self.dn_conv_kernel < 1:
            raise ValueError("DeltaNet chunk_size and conv_kernel must be positive")

    def layer_type(self, layer_idx: int) -> Literal["deltanet", "gqa"]:
        return "gqa" if (layer_idx + 1) % self.attn_every == 0 else "deltanet"

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx >= self.num_dense_layers and self.num_routed_experts > 1

    def layer_window(self, layer_idx: int) -> int | None:
        if layer_idx in self.global_attn_layers:
            return None
        return self.sliding_window

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_preset(cls, name: str, **overrides) -> "AtriConfig":
        if name not in PRESETS:
            raise ValueError(f"Unknown preset {name!r}; available: {sorted(PRESETS)}")
        return replace(PRESETS[name], **overrides)


PRESETS: dict[str, AtriConfig] = {
    # Fast CPU/GPU unit-test preset (~15M)
    "tiny": AtriConfig(
        vocab_size=4_096,
        hidden_size=256,
        num_layers=4,
        attn_every=4,
        dn_num_k_heads=4,
        dn_head_k_dim=32,
        dn_num_v_heads=8,
        dn_head_v_dim=32,
        dn_chunk_size=16,
        gqa_num_q_heads=4,
        gqa_num_kv_heads=2,
        gqa_head_dim=64,
        num_dense_layers=1,
        dense_intermediate_size=512,
        num_routed_experts=8,
        num_experts_per_tok=2,
        expert_intermediate_size=192,
        shared_intermediate_size=128,
        observer_query_dim=128,
        observer_scorer_hidden=128,
    ),
    # Local RTX 5070 12GB end-to-end training prototype (~0.47B total / 0.14B active)
    "0.5b-moe": AtriConfig(
        vocab_size=65_536,
        hidden_size=768,
        num_layers=12,
        attn_every=4,
        dn_num_k_heads=6,
        dn_head_k_dim=64,
        dn_num_v_heads=12,
        dn_head_v_dim=64,
        dn_chunk_size=64,
        gqa_num_q_heads=6,
        gqa_num_kv_heads=2,
        gqa_head_dim=128,
        num_dense_layers=1,
        dense_intermediate_size=2_304,
        num_routed_experts=32,
        num_experts_per_tok=4,
        expert_intermediate_size=384,
        shared_intermediate_size=768,
        observer_query_dim=512,
        observer_scorer_hidden=512,
    ),
    # Mid-scale validation (~11.16B total / 2.41B active, fits 8x H100)
    "10b-moe": AtriConfig(
        vocab_size=131_072,
        hidden_size=2_048,
        num_layers=32,
        attn_every=4,
        dn_num_k_heads=16,
        dn_head_k_dim=128,
        dn_num_v_heads=32,
        dn_head_v_dim=128,
        dn_chunk_size=64,
        gqa_num_q_heads=16,
        gqa_num_kv_heads=4,
        gqa_head_dim=128,
        num_dense_layers=1,
        dense_intermediate_size=6_144,
        num_routed_experts=64,
        num_experts_per_tok=6,
        expert_intermediate_size=768,
        shared_intermediate_size=1_536,
        observer_query_dim=512,
        observer_scorer_hidden=512,
    ),
    # Primary 40B unified backbone (~42.46B total / 4.93B active)
    "40b-moe": AtriConfig(),
    # Dense 40B alternative (~39.78B total / 38.98B active)
    "40b-dense": AtriConfig(
        vocab_size=131_072,
        hidden_size=6_144,
        num_layers=60,
        attn_every=4,
        dn_num_k_heads=32,
        dn_head_k_dim=128,
        dn_num_v_heads=64,
        dn_head_v_dim=128,
        dn_chunk_size=64,
        gqa_num_q_heads=48,
        gqa_num_kv_heads=8,
        gqa_head_dim=128,
        num_dense_layers=60,
        dense_intermediate_size=24_576,
        num_routed_experts=1,
        num_experts_per_tok=1,
        expert_intermediate_size=24_576,
        shared_intermediate_size=0,
        observer_query_dim=512,
        observer_scorer_hidden=512,
    ),
    # Future 100B+ scale-up (~118.70B total / 12.63B active)
    "120b-moe": AtriConfig(
        vocab_size=131_072,
        hidden_size=4_096,
        num_layers=56,
        attn_every=4,
        dn_num_k_heads=24,
        dn_head_k_dim=128,
        dn_num_v_heads=48,
        dn_head_v_dim=128,
        dn_chunk_size=64,
        gqa_num_q_heads=32,
        gqa_num_kv_heads=4,
        gqa_head_dim=128,
        num_dense_layers=1,
        dense_intermediate_size=10_240,
        num_routed_experts=128,
        num_experts_per_tok=6,
        expert_intermediate_size=1_280,
        shared_intermediate_size=2_560,
        observer_query_dim=512,
        observer_scorer_hidden=512,
    ),
}
