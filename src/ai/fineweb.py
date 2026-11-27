"""Bounded FineWeb sampling and byte-language-model pretraining."""

import argparse
from contextlib import closing
import hashlib
import json
import math
import random
import time
from itertools import islice
from pathlib import Path

import torch
from torch import nn

from .language import LSTMLanguageModel, attention_config, encode


def parquet_rows(path: str):
    import fsspec
    import pyarrow.parquet as pq

    # Read required columns without speculative row-group prefetch. Closing
    # this generator releases the HTTP range file when the sample limit hits.
    with fsspec.open(path, mode="rb", block_size=1 << 20) as handle:
        parquet = pq.ParquetFile(handle, pre_buffer=False)
        columns = [name for name in ("text", "id", "url") if name in parquet.schema.names]
        if "text" not in columns:
            raise ValueError("Parquet must contain a text column")
        for records in parquet.iter_batches(batch_size=128, columns=columns, use_threads=False):
            yield from records.to_pylist()


def prepare(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    train_path = args.output / "train.jsonl"
    val_path = args.output / "validation.jsonl"
    if train_path.exists() or val_path.exists():
        raise ValueError("Output already contains data; choose a new output directory")
    if args.data_file:
        dataset = parquet_rows(args.data_file)
    else:
        from datasets import load_dataset

        dataset_name = getattr(args, "dataset", "HuggingFaceFW/fineweb")
        revision = args.revision or {
            "HuggingFaceFW/fineweb": "9bb295ddab0e05d785b879661af7260fed5140fc",
            "HuggingFaceFW/fineweb-edu": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
            "HuggingFaceFW/fineweb-2": "af9c13333eb981300149d5ca60a8e9d659b276b9",
        }[dataset_name]
        dataset = load_dataset(dataset_name, name=args.config,
                               revision=revision, split="train", streaming=True)
    counts = {"train": 0, "validation": 0}
    seen = set()
    total_bytes = 0
    excluded, exclusion_hashes = set(), {}
    for directory in getattr(args, "exclude_data", []):
        for split in ("train", "validation"):
            path = directory / f"{split}.jsonl"
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    text = json.loads(line)["text"].encode("utf-8")[:args.max_document_bytes].decode("utf-8", errors="ignore")
                    excluded.add(hashlib.sha256(text.encode("utf-8")).hexdigest())
            with path.open("rb") as handle:
                exclusion_hashes[str(path)] = hashlib.file_digest(handle, "sha256").hexdigest()
    excluded_rows = 0
    # Deduplicate this bounded sample and split whole documents, never adjacent
    # windows from the same document. Streaming is not a uniform corpus sample.
    with closing(iter(dataset)) as rows, train_path.open("w", encoding="utf-8") as train, val_path.open("w", encoding="utf-8") as val:
        for row in islice(rows, args.max_scan):
            text = row.get("text", "")
            if not isinstance(text, str) or not text.strip():
                continue
            text = text.encode("utf-8")[:args.max_document_bytes].decode("utf-8", errors="ignore")
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in excluded:
                excluded_rows += 1
                continue
            if digest in seen:
                continue
            seen.add(digest)
            size = len(text.encode("utf-8"))
            if total_bytes + size > args.max_bytes:
                break
            split = "validation" if int(digest[:8], 16) % 10 == 0 else "train"
            record = {"text": text, "sha256": digest, "id": row.get("id"),
                      "url": row.get("url")}
            handle = val if split == "validation" else train
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[split] += 1
            total_bytes += size
            if sum(counts.values()) >= args.documents:
                break
    dataset_name = getattr(args, "dataset", "HuggingFaceFW/fineweb")
    revision = args.revision or {
        "HuggingFaceFW/fineweb": "9bb295ddab0e05d785b879661af7260fed5140fc",
        "HuggingFaceFW/fineweb-edu": "87f09149ef4734204d70ed1d046ddc9ca3f2f8b9",
        "HuggingFaceFW/fineweb-2": "af9c13333eb981300149d5ca60a8e9d659b276b9",
    }[dataset_name]
    metadata = {"dataset": dataset_name, "config": args.config,
                "revision": revision, "data_file": args.data_file,
                "counts": counts, "text_bytes": total_bytes,
                "limits": {"documents": args.documents, "max_bytes": args.max_bytes,
                           "max_scan": args.max_scan, "max_document_bytes": args.max_document_bytes},
                "split": "sha256(text) mod 10 == 0 -> validation",
                "excluded_rows": excluded_rows, "exclusion_sha256": exclusion_hashes}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)
    if min(counts.values()) == 0:
        raise ValueError("Need nonempty training and validation sets; sample more documents")


def load_documents(path: Path, max_bytes: int) -> list[torch.Tensor]:
    documents = []
    size = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            text = json.loads(line)["text"]
            size += len(text.encode("utf-8"))
            if size > max_bytes:
                raise ValueError(f"{path} exceeds --max-data-bytes; increase it explicitly")
            tokens = torch.tensor(encode(text), dtype=torch.long)
            if tokens.numel() >= 2:
                documents.append(tokens)
    if not documents:
        raise ValueError(f"No usable documents in {path}")
    return documents


def load_corpus(data: Path, split: str, max_bytes: int) -> list[torch.Tensor]:
    cache = data / f"{split}.pt"
    if not cache.exists():
        return load_documents(data / f"{split}.jsonl", max_bytes)
    if cache.stat().st_size > max_bytes:
        raise ValueError("Token cache exceeds --max-data-bytes")
    documents = torch.load(cache, weights_only=True)
    if not documents or any(doc.ndim != 1 or doc.numel() < 2 for doc in documents):
        raise ValueError("Invalid document cache")
    return [doc.long() for doc in documents]


def validate_tokenizer(data: Path, checkpoint: dict) -> None:
    path = data / "tokenizer.json"
    actual = path.read_text() if path.exists() else None
    if actual != checkpoint.get("tokenizer_json"):
        raise ValueError("Corpus tokenizer does not match checkpoint")


def batch(documents: list[torch.Tensor], batch_size: int, length: int,
          rng: random.Random, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    # Restrict to full windows: no loss on padding and no document crossing.
    eligible = [doc for doc in documents if doc.numel() >= length + 1]
    if not eligible:
        raise ValueError("No document long enough for --seq-length; shorten it")
    windows = []
    for _ in range(batch_size):
        doc = rng.choice(eligible)
        start = rng.randrange(doc.numel() - length)
        windows.append(doc[start:start + length + 1])
    packed = torch.stack(windows).to(device)
    return packed[:, :-1], packed[:, 1:]


class WindowSampler:
    """Cache eligible documents once for bounded in-memory training."""

    def __init__(self, documents: list[torch.Tensor], length: int, seed: int):
        self.documents = [doc for doc in documents if doc.numel() >= length + 1]
        if not self.documents:
            raise ValueError("No document long enough for --seq-length")
        self.length = length
        self.rng = random.Random(seed)

    def sample(self, batch_size: int, device: torch.device):
        windows = []
        for _ in range(batch_size):
            doc = self.rng.choice(self.documents)
            start = self.rng.randrange(doc.numel() - self.length)
            windows.append(doc[start:start + self.length + 1])
        packed = torch.stack(windows).to(device)
        return packed[:, :-1], packed[:, 1:]


def save_checkpoint(path, model, optimizer, sampler, args, step, data_hashes, history, tokenizer_json=None, extra_state=None):
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key != "func"}
    checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                  "width": args.width, "layers": args.layers, "step": step,
                  "rng": sampler.rng.getstate(), "torch_rng": torch.get_rng_state(),
                  "cuda_rng": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else None,
                  "config": config, "data_sha256": data_hashes, "history": history}
    checkpoint["vocab_size"] = model.embedding.num_embeddings
    checkpoint.update({"attention_window": model.attention_window, "attention_heads": model.attention_heads,
                       "ffn_width": model.ffn_width})
    if tokenizer_json is not None:
        checkpoint["tokenizer_json"] = tokenizer_json
    if extra_state:
        if checkpoint.keys() & extra_state.keys():
            raise ValueError("Extra checkpoint state cannot overwrite standard fields")
        checkpoint.update(extra_state)
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def restore_checkpoint(path, model, optimizer, sampler, args, data_hashes, device):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint.get("data_sha256") != data_hashes:
        raise ValueError("Resume requires a checkpoint with matching data hashes")
    for key in ("width", "layers", "batch_size", "seq_length", "seed", "lr"):
        if checkpoint["config"][key] != getattr(args, key):
            raise ValueError(f"Resume config differs for {key}")
    if args.steps <= checkpoint["step"]:
        raise ValueError("--steps is total target steps and must exceed checkpoint step")
    if any(getattr(model, key) != value for key, value in attention_config(checkpoint).items()):
        raise ValueError("Resume architecture differs from checkpoint")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    sampler.rng.setstate(checkpoint["rng"])
    torch.set_rng_state(checkpoint["torch_rng"])
    if device.type == "cuda" and checkpoint.get("cuda_rng"):
        if len(checkpoint["cuda_rng"]) != torch.cuda.device_count():
            raise ValueError("CUDA device count differs from resumed run")
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    return checkpoint["step"], checkpoint.get("history", [])


@torch.no_grad()
def evaluate(model: LSTMLanguageModel, documents: list[torch.Tensor], args: argparse.Namespace,
             device: torch.device) -> float:
    model.eval()
    sampler = WindowSampler(documents, args.seq_length, args.seed + 1)
    losses = []
    for _ in range(args.eval_batches):
        x, y = sampler.sample(args.batch_size, device)
        losses.append(nn.functional.cross_entropy(model(x).reshape(-1, 257), y.reshape(-1)).item())
    return sum(losses) / len(losses)


def train(args: argparse.Namespace) -> None:
    if (args.output / "checkpoint.pt").exists():
        raise ValueError("Checkpoint exists; choose a new output directory")
    train_docs = load_documents(args.data / "train.jsonl", args.max_data_bytes)
    val_docs = load_documents(args.data / "validation.jsonl", args.max_data_bytes)
    train_hashes = {hashlib.sha256(doc.numpy().tobytes()).digest() for doc in train_docs}
    if any(hashlib.sha256(doc.numpy().tobytes()).digest() in train_hashes for doc in val_docs):
        raise ValueError("Training/validation document overlap")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = LSTMLanguageModel(args.width, args.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    data_hashes = {name: hashlib.sha256((args.data / name).read_bytes()).hexdigest()
                   for name in ("train.jsonl", "validation.jsonl")}
    sampler = WindowSampler(train_docs, args.seq_length, args.seed)
    start_step, history = (restore_checkpoint(args.resume, model, optimizer, sampler, args, data_hashes, device)
                           if args.resume else (0, []))
    initial_loss = evaluate(model, val_docs, args, device)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model.train()
    for step in range(start_step + 1, args.steps + 1):
        x, y = sampler.sample(args.batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x).reshape(-1, 257), y.reshape(-1))
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.log_every == 0 or step == args.steps:
            record = {"step": step, "train_loss": loss.item()}
            history.append(record)
            print(json.dumps(record), flush=True)
        if step % args.save_every == 0:
            save_checkpoint(args.output / "latest.pt", model, optimizer, sampler, args, step, data_hashes, history)
    final_loss = evaluate(model, val_docs, args, device)
    report = {"config": {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items() if key != "func"},
              "device": str(device), "torch": torch.__version__,
              "parameters": sum(p.numel() for p in model.parameters()),
              "train_documents": len(train_docs), "validation_documents": len(val_docs),
              "trained_bytes": args.steps * args.batch_size * args.seq_length,
              "resumed_from_step": start_step,
              "bytes_this_run": (args.steps - start_step) * args.batch_size * args.seq_length,
              "initial_validation_loss": initial_loss, "validation_loss": final_loss,
              "bits_per_byte": final_loss / math.log(2),
              "seconds": time.monotonic() - started, "history": history,
              "note": "Byte-level LM pretraining only; observer/writer are not trained."}
    metadata_path = args.data / "metadata.json"
    report["data_metadata"] = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else None
    report["data_sha256"] = data_hashes
    save_checkpoint(args.output / "checkpoint.pt", model, optimizer, sampler, args, args.steps, data_hashes, history)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--config", default="sample-10BT")
    prep.add_argument("--dataset", choices=("HuggingFaceFW/fineweb", "HuggingFaceFW/fineweb-edu",
                                              "HuggingFaceFW/fineweb-2"),
                      default="HuggingFaceFW/fineweb")
    prep.add_argument("--revision")
    prep.add_argument("--data-file", help="Local parquet or HTTP URL; overrides Hub resolution")
    prep.add_argument("--documents", type=int, default=200)
    prep.add_argument("--max-scan", type=int, default=2000)
    prep.add_argument("--max-bytes", type=int, default=2_000_000)
    prep.add_argument("--max-document-bytes", type=int, default=16_384)
    prep.add_argument("--output", type=Path, default=Path("data/fineweb-small"))
    prep.add_argument("--exclude-data", type=Path, action="append", default=[],
                      help="Exclude exact truncated documents from these prepared train/validation directories")
    prep.set_defaults(func=prepare)
    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, default=Path("data/fineweb-small"))
    training.add_argument("--output", type=Path, default=Path("runs/fineweb-small"))
    training.add_argument("--steps", type=int, default=100)
    training.add_argument("--batch-size", type=int, default=8)
    training.add_argument("--seq-length", type=int, default=128)
    training.add_argument("--width", type=int, default=128)
    training.add_argument("--layers", type=int, default=2)
    training.add_argument("--lr", type=float, default=0.001)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--eval-batches", type=int, default=10)
    training.add_argument("--log-every", type=int, default=10)
    training.add_argument("--save-every", type=int, default=1000)
    training.add_argument("--resume", type=Path, help="Checkpoint to continue; --steps is total target steps")
    training.add_argument("--max-data-bytes", type=int, default=20_000_000)
    training.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    training.set_defaults(func=train)
    args = parser.parse_args()
    positive = ("documents", "max_scan", "max_bytes", "max_document_bytes", "steps",
                "batch_size", "seq_length", "width", "layers", "eval_batches", "log_every",
                "max_data_bytes", "lr", "save_every")
    if any(getattr(args, key, 1) <= 0 for key in positive):
        parser.error("Numeric limits and training settings must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
