"""Zero-padding uint32 memory-mapped token shards and EOS-reset document packing.

Replaces loading full corpora into RAM as Python lists of int64 tensors.
Supports rank-disjoint deterministic sequential streaming (with checkpointable
cursor state) and random sampling, scaling from local subsets to multi-trillion-token runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np
import torch
from torch import Tensor

from ..model import compute_doc_ids


def build_mmap_shard(
    documents: Iterable[Iterable[int]],
    output_dir: Path,
    split: str,
    eos_token_id: int,
    vocab_size: int,
    shard_tokens: int = 100_000_000,
) -> dict:
    """Write tokenized documents sequentially into uint32 .bin shards with EOS separators."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    shards: list[dict] = []
    buf: list[int] = []
    shard_idx = 0
    total_tokens = 0
    total_docs = 0

    def _flush() -> None:
        nonlocal shard_idx, buf
        if not buf:
            return
        arr = np.asarray(buf, dtype=np.uint32)
        name = f"{split}-{shard_idx:05d}.bin"
        arr.tofile(output_dir / name)
        shards.append({"file": name, "tokens": int(arr.size)})
        shard_idx += 1
        buf = []

    for doc in documents:
        toks = list(doc)
        if not toks:
            continue
        if max(toks) >= vocab_size or min(toks) < 0:
            raise ValueError("Token ID out of vocabulary bounds")
        if toks[-1] != eos_token_id:
            toks.append(eos_token_id)
        buf.extend(toks)
        total_tokens += len(toks)
        total_docs += 1
        if len(buf) >= shard_tokens:
            _flush()
    _flush()

    if total_tokens < 2:
        raise ValueError("Shard builder requires at least 2 tokens")

    manifest = {
        "split": split,
        "dtype": "uint32",
        "eos_token_id": eos_token_id,
        "vocab_size": vocab_size,
        "total_tokens": total_tokens,
        "total_documents": total_docs,
        "shards": shards,
    }
    (output_dir / f"{split}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


class PackedShardDataset:
    """Zero-padding distributed packed batch sampler over uint32 mmap shards.

    In `sequential` mode (default for large-scale pretraining), partitions contiguous
    `seq_len`-strided windows cleanly across `world_size` ranks with exact cursor
    checkpointing and zero overlap between ranks.
    """

    def __init__(
        self,
        shard_dir: Path,
        split: str,
        seq_len: int,
        seed: int = 42,
        *,
        rank: int = 0,
        world_size: int = 1,
        mode: Literal["sequential", "random"] = "sequential",
    ) -> None:
        if rank < 0 or world_size < 1 or rank >= world_size:
            raise ValueError(f"Invalid rank/world_size: {rank}/{world_size}")
        self.shard_dir = Path(shard_dir)
        manifest = json.loads((self.shard_dir / f"{split}.manifest.json").read_text(encoding="utf-8"))
        self.eos_token_id: int = int(manifest["eos_token_id"])
        self.vocab_size: int = int(manifest["vocab_size"])
        self.total_tokens: int = int(manifest["total_tokens"])
        self.seq_len = seq_len
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.mode = mode
        if self.total_tokens < seq_len + 1:
            raise ValueError(f"Corpus has {self.total_tokens} tokens, need >= {seq_len + 1}")

        self._mmaps = [
            np.memmap(self.shard_dir / s["file"], dtype=np.uint32, mode="r")
            for s in manifest["shards"]
        ]
        self._cum = np.cumsum([0] + [int(s["tokens"]) for s in manifest["shards"]])
        self._num_windows = max(1, (self.total_tokens - 1) // self.seq_len)

        # Rank-isolated RNG for random mode and per-epoch offset jitter
        self.rng = np.random.default_rng(seed + rank * 100_003)
        self.cursor: int = rank
        self.epoch: int = 0

    def state_dict(self) -> dict[str, Any]:
        rng_state = self.rng.bit_generator.state
        return {
            "mode": self.mode,
            "seed": self.seed,
            "rank": self.rank,
            "world_size": self.world_size,
            "cursor": self.cursor,
            "epoch": self.epoch,
            "rng_state": {
                "bit_generator": rng_state["bit_generator"],
                "state": {k: str(v) for k, v in rng_state["state"].items()},
                "has_uint32": int(rng_state["has_uint32"]),
                "uinteger": int(rng_state["uinteger"]),
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cursor = int(state["cursor"])
        self.epoch = int(state["epoch"])
        rs = state.get("rng_state")
        if rs is not None:
            self.rng.bit_generator.state = {
                "bit_generator": rs["bit_generator"],
                "state": {k: int(v) for k, v in rs["state"].items()},
                "has_uint32": int(rs["has_uint32"]),
                "uinteger": int(rs["uinteger"]),
            }

    def _slice(self, start: int, length: int) -> np.ndarray:
        out = np.empty(length, dtype=np.int64)
        written = 0
        pos = start
        while written < length:
            shard_idx = int(np.searchsorted(self._cum, pos, side="right") - 1)
            local = pos - int(self._cum[shard_idx])
            mm = self._mmaps[shard_idx]
            take = min(length - written, mm.size - local)
            out[written : written + take] = mm[local : local + take]
            written += take
            pos += take
        return out

    def _next_starts(self, batch_size: int) -> list[int]:
        max_start = self.total_tokens - (self.seq_len + 1)
        if self.mode == "random":
            return [int(s) for s in self.rng.integers(0, max_start + 1, size=batch_size)]

        starts: list[int] = []
        # Deterministic small offset per epoch so subsequent epochs shift window boundaries
        for _ in range(batch_size):
            epoch_offset = (self.epoch * 997) % max(1, min(self.seq_len, max_start + 1))
            window_idx = self.cursor % self._num_windows
            start = min(window_idx * self.seq_len + epoch_offset, max_start)
            starts.append(int(start))
            next_cursor = self.cursor + self.world_size
            if next_cursor >= self._num_windows:
                self.epoch += next_cursor // self._num_windows
                self.cursor = next_cursor % self._num_windows
            else:
                self.cursor = next_cursor
        return starts

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        """Return (input_ids [B, T], labels [B, T], doc_ids [B, T]) with zero padding.

        Targets immediately crossing an EOS boundary are masked with -100 so the
        model never predicts the first token of an unrelated packed document.
        """
        starts = self._next_starts(batch_size)
        buf = np.stack([self._slice(s, self.seq_len + 1) for s in starts], axis=0)
        tokens = torch.from_numpy(buf).to(device=device, dtype=torch.long)

        x = tokens[:, :-1]
        y = tokens[:, 1:].clone()
        # Do not train the model to predict the start of the NEXT packed document from EOS
        y = y.masked_fill(x == self.eos_token_id, -100)
        doc_ids = compute_doc_ids(x, self.eos_token_id)
        return x, y, doc_ids
