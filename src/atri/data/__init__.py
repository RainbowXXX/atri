"""Memory-mapped uint32 sharded data pipeline with zero-padding document packing."""

from .hf_shards import BUILTIN_RECIPES, CorpusSource, prepare_hf_shards, prepare_mixed_shards
from .packed import PackedShardDataset, build_mmap_shard

__all__ = [
    "BUILTIN_RECIPES",
    "CorpusSource",
    "PackedShardDataset",
    "build_mmap_shard",
    "prepare_hf_shards",
    "prepare_mixed_shards",
]
