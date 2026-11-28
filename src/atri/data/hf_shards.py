"""Streaming HuggingFace dataset -> uint32 memory-mapped shard builder for cloud pretraining."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np


def _load_tokenizer(tokenizer_ref: str) -> tuple[Any, int, int]:
    """Load a HuggingFace fast tokenizer (local tokenizer.json or HF repo id).

    Returns (encode_batch_fn, vocab_size, eos_token_id).
    """
    path = Path(tokenizer_ref)
    if path.is_file() and path.suffix == ".json":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(path))
        vocab_size = tok.get_vocab_size()
        eos_id = None
        for cand in ("<|eos|>", "<|endoftext|>", "</s>", "<eos>"):
            tid = tok.token_to_id(cand)
            if tid is not None:
                eos_id = int(tid)
                break
        if eos_id is None:
            eos_id = 0

        def _encode_batch(texts: list[str]) -> list[list[int]]:
            return [enc.ids for enc in tok.encode_batch(texts)]

        return _encode_batch, vocab_size, eos_id

    # Fallback: try tokenizers.Tokenizer.from_pretrained (lightweight, no transformers needed!)
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_pretrained(tokenizer_ref)
        vocab_size = tok.get_vocab_size()
        eos_id = None
        for cand in ("<|endoftext|>", "<|eos|>", "</s>", "<eos>"):
            tid = tok.token_to_id(cand)
            if tid is not None:
                eos_id = int(tid)
                break
        if eos_id is None:
            eos_id = 0

        def _encode_batch(texts: list[str]) -> list[list[int]]:
            return [enc.ids for enc in tok.encode_batch(texts)]

        return _encode_batch, vocab_size, eos_id
    except Exception:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_ref, use_fast=True)
        vocab_size = len(tok)
        eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)

        def _encode_batch(texts: list[str]) -> list[list[int]]:
            return tok(texts, add_special_tokens=False)["input_ids"]

        return _encode_batch, vocab_size, eos_id


def prepare_hf_shards(
    dataset_name: str,
    output_dir: Path,
    tokenizer_ref: str,
    *,
    dataset_config: str | None = None,
    split: str = "train",
    text_field: str = "text",
    target_train_tokens: int = 1_000_000_000,
    target_val_tokens: int = 20_000_000,
    shard_tokens: int = 100_000_000,
    batch_docs: int = 256,
    eos_token_id: int | None = None,
    vocab_size_override: int | None = None,
) -> dict[str, Any]:
    """Stream a HuggingFace dataset into uint32 mmap validation + train shards on disk."""
    from datasets import load_dataset

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    encode_batch, detected_vocab, detected_eos = _load_tokenizer(tokenizer_ref)
    vocab_size = int(vocab_size_override or detected_vocab)
    eos_id = int(detected_eos if eos_token_id is None else eos_token_id)

    ds = load_dataset(dataset_name, dataset_config, split=split, streaming=True)
    iterator = iter(ds)

    def _write_split(split_name: str, token_budget: int) -> dict[str, Any]:
        shards: list[dict[str, Any]] = []
        parts: list[np.ndarray] = []
        buf_len = 0
        shard_idx = 0
        total_tokens = 0
        total_docs = 0
        eos_arr = np.asarray([eos_id], dtype=np.uint32)
        started = time.perf_counter()
        last_log = started

        def _flush() -> None:
            nonlocal parts, buf_len, shard_idx
            if not parts:
                return
            arr = np.concatenate(parts, axis=0)
            name = f"{split_name}-{shard_idx:05d}.bin"
            arr.tofile(output_dir / name)
            shards.append({"file": name, "tokens": int(arr.size)})
            shard_idx += 1
            parts = []
            buf_len = 0

        text_batch: list[str] = []
        while total_tokens < token_budget:
            try:
                row = next(iterator)
            except StopIteration:
                break
            text = row.get(text_field)
            if not isinstance(text, str) or not text.strip():
                continue
            text_batch.append(text)
            if len(text_batch) < batch_docs:
                continue

            for ids in encode_batch(text_batch):
                if not ids:
                    continue
                arr = np.asarray(ids, dtype=np.uint32)
                if int(arr[-1]) != eos_id:
                    arr = np.concatenate((arr, eos_arr))
                parts.append(arr)
                buf_len += arr.size
                total_tokens += arr.size
                total_docs += 1
                if buf_len >= shard_tokens:
                    _flush()
                if total_tokens >= token_budget:
                    break
            text_batch.clear()

            now = time.perf_counter()
            if now - last_log >= 15.0:
                rate = total_tokens / max(1e-6, now - started)
                print(
                    json.dumps(
                        {
                            "split": split_name,
                            "tokens": total_tokens,
                            "target_tokens": token_budget,
                            "docs": total_docs,
                            "shards_written": shard_idx,
                            "tok_per_sec": round(rate, 1),
                        }
                    ),
                    flush=True,
                )
                last_log = now

        if text_batch and total_tokens < token_budget:
            for ids in encode_batch(text_batch):
                if not ids:
                    continue
                arr = np.asarray(ids, dtype=np.uint32)
                if int(arr[-1]) != eos_id:
                    arr = np.concatenate((arr, eos_arr))
                parts.append(arr)
                buf_len += arr.size
                total_tokens += arr.size
                total_docs += 1
                if buf_len >= shard_tokens:
                    _flush()
                if total_tokens >= token_budget:
                    break
        _flush()

        manifest = {
            "split": split_name,
            "source_dataset": dataset_name,
            "source_config": dataset_config,
            "tokenizer": tokenizer_ref,
            "dtype": "uint32",
            "eos_token_id": eos_id,
            "vocab_size": vocab_size,
            "total_tokens": total_tokens,
            "total_documents": total_docs,
            "shards": shards,
        }
        (output_dir / f"{split_name}.manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return manifest

    result: dict[str, Any] = {}
    if target_val_tokens > 0:
        result["validation"] = _write_split("validation", target_val_tokens)
    if target_train_tokens > 0:
        result["train"] = _write_split("train", target_train_tokens)
    return result
