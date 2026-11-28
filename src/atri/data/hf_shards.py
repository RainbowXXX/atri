"""Streaming HuggingFace dataset -> uint32 memory-mapped shard builder for cloud pretraining.

Supports both single-dataset streaming (`prepare_hf_shards`) and multi-source
weighted interleaved mixing (`prepare_mixed_shards`) so every 100M-token shard
contains the exact target domain mix (EN Edu, ZH Web, Code, Math, Textbooks).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Iterable

import numpy as np


@dataclass(frozen=True)
class CorpusSource:
    name: str
    dataset: str
    weight: float
    config: str | None = None
    split: str = "train"
    text_field: str = "text"


# Verified open, ungated HuggingFace raw-text pretraining recipes
BUILTIN_RECIPES: dict[str, list[CorpusSource]] = {
    # Recipe A: Frontier bilingual EN+ZH + Code + Math + Synthetic Textbooks (Qwen / DeepSeek style)
    "atri-mix-a": [
        CorpusSource(
            name="fineweb_edu_en",
            dataset="HuggingFaceFW/fineweb-edu",
            config="sample-10BT",
            text_field="text",
            weight=0.45,
        ),
        CorpusSource(
            name="fineweb2_zh",
            dataset="HuggingFaceFW/fineweb-2",
            config="cmn_Hani",
            text_field="text",
            weight=0.20,
        ),
        CorpusSource(
            name="codeparrot_python",
            dataset="codeparrot/codeparrot-clean",
            config=None,
            text_field="content",
            weight=0.08,
        ),
        CorpusSource(
            name="opencoder_fineweb_code",
            dataset="OpenCoder-LLM/opc-fineweb-code-corpus",
            config=None,
            text_field="text",
            weight=0.07,
        ),
        CorpusSource(
            name="finemath_4plus",
            dataset="HuggingFaceTB/finemath",
            config="finemath-4plus",
            text_field="text",
            weight=0.10,
        ),
        CorpusSource(
            name="cosmopedia_v2",
            dataset="HuggingFaceTB/smollm-corpus",
            config="cosmopedia-v2",
            text_field="text",
            weight=0.10,
        ),
    ],
    # Recipe B: English high-density (SmolLM2 / Phi style)
    "atri-mix-en": [
        CorpusSource(
            name="fineweb_edu_en",
            dataset="HuggingFaceFW/fineweb-edu",
            config="sample-10BT",
            text_field="text",
            weight=0.60,
        ),
        CorpusSource(
            name="cosmopedia_v2",
            dataset="HuggingFaceTB/smollm-corpus",
            config="cosmopedia-v2",
            text_field="text",
            weight=0.15,
        ),
        CorpusSource(
            name="codeparrot_python",
            dataset="codeparrot/codeparrot-clean",
            config=None,
            text_field="content",
            weight=0.08,
        ),
        CorpusSource(
            name="opencoder_fineweb_code",
            dataset="OpenCoder-LLM/opc-fineweb-code-corpus",
            config=None,
            text_field="text",
            weight=0.07,
        ),
        CorpusSource(
            name="finemath_4plus",
            dataset="HuggingFaceTB/finemath",
            config="finemath-4plus",
            text_field="text",
            weight=0.10,
        ),
    ],
}


def _load_tokenizer(tokenizer_ref: str) -> tuple[Callable[[list[str]], list[list[int]]], int, int]:
    """Load a HuggingFace fast tokenizer (local tokenizer.json or HF repo id).

    Returns (encode_batch_fn, vocab_size, eos_token_id).
    """
    path = Path(tokenizer_ref)
    if path.is_file() and path.suffix == ".json":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(path))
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


def _open_hf_stream(src: CorpusSource) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    return load_dataset(src.dataset, src.config, split=src.split, streaming=True)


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
    """Stream a single HuggingFace dataset into uint32 mmap validation + train shards."""
    return prepare_mixed_shards(
        sources=[
            CorpusSource(
                name=dataset_name.replace("/", "_"),
                dataset=dataset_name,
                config=dataset_config,
                split=split,
                text_field=text_field,
                weight=1.0,
            )
        ],
        output_dir=output_dir,
        tokenizer_ref=tokenizer_ref,
        target_train_tokens=target_train_tokens,
        target_val_tokens=target_val_tokens,
        shard_tokens=shard_tokens,
        batch_docs=batch_docs,
        eos_token_id=eos_token_id,
        vocab_size_override=vocab_size_override,
    )


def prepare_mixed_shards(
    sources: list[CorpusSource],
    output_dir: Path,
    tokenizer_ref: str,
    *,
    target_train_tokens: int = 5_000_000_000,
    target_val_tokens: int = 20_000_000,
    shard_tokens: int = 100_000_000,
    batch_docs: int = 256,
    eos_token_id: int | None = None,
    vocab_size_override: int | None = None,
    stream_factory: Callable[[CorpusSource], Iterable[dict[str, Any]]] | None = None,
    tokenizer_loader: Callable[[str], tuple[Callable[[list[str]], list[list[int]]], int, int]] | None = None,
) -> dict[str, Any]:
    """Concurrently stream & tokenize multiple HF sources into weighted-interleaved uint32 mmap shards.

    Each source streams in its own background thread (with retry on transient HTTP errors)
    and feeds tokenized batches to a deficit-round-robin writer so every shard reflects
    the exact target domain proportions.
    """
    if not sources:
        raise ValueError("At least one CorpusSource is required")
    weight_sum = sum(s.weight for s in sources)
    if weight_sum <= 0:
        raise ValueError("Sum of source weights must be positive")
    norm_weights = [s.weight / weight_sum for s in sources]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    loader = tokenizer_loader or _load_tokenizer
    encode_batch, detected_vocab, detected_eos = loader(tokenizer_ref)
    vocab_size = int(vocab_size_override or detected_vocab)
    eos_id = int(detected_eos if eos_token_id is None else eos_token_id)
    eos_arr = np.asarray([eos_id], dtype=np.uint32)
    make_stream = stream_factory or _open_hf_stream

    # Start one streaming + batch-tokenizing producer thread per source
    stop_event = threading.Event()
    queues: list[queue.Queue[tuple[np.ndarray, int] | None]] = [queue.Queue(maxsize=12) for _ in sources]
    source_errors: dict[str, str] = {}

    def _producer(idx: int, src: CorpusSource) -> None:
        q = queues[idx]
        retries = 0
        max_retries = 6
        skipped_docs = 0
        while not stop_event.is_set():
            try:
                ds = make_stream(src)
                it = iter(ds)
                if skipped_docs > 0:
                    # Fast-forward approximately on reconnect
                    for _ in range(skipped_docs):
                        next(it)
                text_batch: list[str] = []
                for row in it:
                    if stop_event.is_set():
                        break
                    skipped_docs += 1
                    text = row.get(src.text_field)
                    if not isinstance(text, str) or not text.strip():
                        continue
                    text_batch.append(text)
                    if len(text_batch) < batch_docs:
                        continue
                    ids_list = encode_batch(text_batch)
                    text_batch.clear()
                    parts: list[np.ndarray] = []
                    n_docs = 0
                    for ids in ids_list:
                        if not ids:
                            continue
                        arr = np.asarray(ids, dtype=np.uint32)
                        if int(arr[-1]) != eos_id:
                            arr = np.concatenate((arr, eos_arr))
                        parts.append(arr)
                        n_docs += 1
                    if parts:
                        chunk = np.concatenate(parts, axis=0)
                        while not stop_event.is_set():
                            try:
                                q.put((chunk, n_docs), timeout=0.5)
                                break
                            except queue.Full:
                                continue
                    retries = 0

                if text_batch and not stop_event.is_set():
                    ids_list = encode_batch(text_batch)
                    parts = []
                    n_docs = 0
                    for ids in ids_list:
                        if not ids:
                            continue
                        arr = np.asarray(ids, dtype=np.uint32)
                        if int(arr[-1]) != eos_id:
                            arr = np.concatenate((arr, eos_arr))
                        parts.append(arr)
                        n_docs += 1
                    if parts:
                        q.put((np.concatenate(parts, axis=0), n_docs), timeout=5.0)
                break  # Normal EOF
            except Exception as exc:
                retries += 1
                if retries > max_retries or stop_event.is_set():
                    source_errors[src.name] = f"{type(exc).__name__}: {exc}"
                    print(
                        json.dumps({"warning": "source_failed", "source": src.name, "error": source_errors[src.name]}),
                        flush=True,
                    )
                    break
                backoff = min(30.0, 2.0**retries)
                print(
                    json.dumps(
                        {"warning": "source_retry", "source": src.name, "retry": retries, "sleep_sec": backoff, "error": str(exc)[:200]}
                    ),
                    flush=True,
                )
                stop_event.wait(backoff)
        try:
            q.put(None, timeout=2.0)
        except queue.Full:
            pass

    threads = [threading.Thread(target=_producer, args=(i, s), daemon=True) for i, s in enumerate(sources)]
    for t in threads:
        t.start()

    exhausted = [False] * len(sources)
    leftover: list[tuple[np.ndarray, int] | None] = [None] * len(sources)

    def _pull_source(idx: int) -> tuple[np.ndarray, int] | None:
        if leftover[idx] is not None:
            item = leftover[idx]
            leftover[idx] = None
            return item
        if exhausted[idx]:
            return None
        item = queues[idx].get()
        if item is None:
            exhausted[idx] = True
            return None
        return item

    def _write_split(split_name: str, token_budget: int) -> dict[str, Any]:
        shards: list[dict[str, Any]] = []
        parts: list[np.ndarray] = []
        buf_len = 0
        shard_idx = 0
        total_tokens = 0
        total_docs = 0
        per_source_tokens = [0] * len(sources)
        per_source_docs = [0] * len(sources)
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

        while total_tokens < token_budget:
            active = [i for i in range(len(sources)) if not exhausted[i]]
            if not active:
                break
            # Pick the active source furthest behind its target proportion
            active_w_sum = sum(norm_weights[i] for i in active)
            pick = max(
                active,
                key=lambda i: (norm_weights[i] / active_w_sum) * max(1, total_tokens) - per_source_tokens[i],
            )
            item = _pull_source(pick)
            if item is None:
                continue
            chunk, n_docs = item
            remaining = token_budget - total_tokens
            if chunk.size > remaining:
                # Split cleanly at EOS boundary if possible, else keep remainder for next split
                eos_positions = np.flatnonzero(chunk[:remaining] == eos_id)
                cut = int(eos_positions[-1] + 1) if eos_positions.size > 0 else remaining
                take = chunk[:cut]
                leftover[pick] = (chunk[cut:], max(1, n_docs // 2))
                chunk = take

            parts.append(chunk)
            buf_len += int(chunk.size)
            total_tokens += int(chunk.size)
            total_docs += n_docs
            per_source_tokens[pick] += int(chunk.size)
            per_source_docs[pick] += n_docs

            if buf_len >= shard_tokens:
                _flush()

            now = time.perf_counter()
            if now - last_log >= 20.0:
                elapsed = max(1e-6, now - started)
                rate = total_tokens / elapsed
                eta = (token_budget - total_tokens) / max(1e-6, rate)
                print(
                    json.dumps(
                        {
                            "event": "mix_progress",
                            "split": split_name,
                            "tokens": total_tokens,
                            "target_tokens": token_budget,
                            "pct": round(100.0 * total_tokens / max(1, token_budget), 2),
                            "shards_written": shard_idx,
                            "tok_per_sec": round(rate, 1),
                            "eta_sec": round(eta, 1),
                            "by_source_m": {
                                sources[i].name: round(per_source_tokens[i] / 1e6, 2) for i in range(len(sources))
                            },
                        }
                    ),
                    flush=True,
                )
                last_log = now

        _flush()
        manifest = {
            "split": split_name,
            "tokenizer": tokenizer_ref,
            "dtype": "uint32",
            "eos_token_id": eos_id,
            "vocab_size": vocab_size,
            "total_tokens": total_tokens,
            "total_documents": total_docs,
            "sources": [
                {
                    **asdict(sources[i]),
                    "normalized_weight": round(norm_weights[i], 4),
                    "actual_tokens": per_source_tokens[i],
                    "actual_fraction": round(per_source_tokens[i] / max(1, total_tokens), 4),
                    "actual_documents": per_source_docs[i],
                }
                for i in range(len(sources))
            ],
            "source_errors": source_errors,
            "shards": shards,
        }
        (output_dir / f"{split_name}.manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return manifest

    try:
        result: dict[str, Any] = {}
        if target_val_tokens > 0:
            result["validation"] = _write_split("validation", target_val_tokens)
        if target_train_tokens > 0:
            result["train"] = _write_split("train", target_train_tokens)
        return result
    finally:
        stop_event.set()
        for q in queues:
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        for t in threads:
            t.join(timeout=2.0)
