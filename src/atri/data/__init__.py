"""Memory-mapped uint32 sharded data pipeline with zero-padding document packing."""

from .hf_shards import prepare_hf_shards
from .packed import PackedShardDataset, build_mmap_shard

__all__ = ["PackedShardDataset", "build_mmap_shard", "prepare_hf_shards"]
