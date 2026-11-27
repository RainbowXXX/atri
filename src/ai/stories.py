"""Bounded TinyStories sampling with official splits and pinned provenance."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path

from .fineweb import parquet_rows

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
FILES = {"train": "data/train-00000-of-00004-2d5a1467fff1081b.parquet",
         "validation": "data/validation-00000-of-00001-869c898b519ad725.parquet"}


def prepare(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Story output must be empty")
    if min(args.train_documents, args.validation_documents, args.max_bytes, args.max_scan) <= 0:
        raise ValueError("Limits must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    seen, counts, sources, hashes = set(), {}, {}, {}
    total_bytes = 0
    for split, limit in (("validation", args.validation_documents), ("train", args.train_documents)):
        # Validation first: exact duplicate train stories are excluded.
        url = getattr(args, f"{split}_file", None) or (
            f"{args.endpoint.rstrip('/')}/datasets/roneneldan/TinyStories/resolve/{REVISION}/{FILES[split]}")
        sources[split] = str(url)
        count = scanned = duplicates = 0
        path = args.output / f"{split}.jsonl"
        with closing(parquet_rows(str(url))) as rows, path.open("w", encoding="utf-8") as handle:
            for row in rows:
                scanned += 1
                if scanned > args.max_scan:
                    break
                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                encoded = text.encode("utf-8")
                digest = hashlib.sha256(encoded).hexdigest()
                if digest in seen:
                    duplicates += 1
                    continue
                if total_bytes + len(encoded) > args.max_bytes:
                    raise ValueError("Story sample exceeds --max-bytes; use an empty output and smaller limits")
                seen.add(digest)
                handle.write(json.dumps({"text": text, "sha256": digest,
                                         "official_split": split, "source_row": scanned - 1}, ensure_ascii=False) + "\n")
                total_bytes += len(encoded)
                count += 1
                if count >= limit:
                    break
        if count != limit:
            raise ValueError(f"Insufficient {split} stories: {count}/{limit}")
        counts[split] = {"documents": count, "scanned": min(scanned, args.max_scan), "duplicates": duplicates}
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = {"dataset": "roneneldan/TinyStories", "revision": REVISION,
                "license": "CDLA-Sharing-1.0", "sources": sources, "counts": counts,
                "text_bytes": total_bytes, "sha256": hashes,
                "split": "Official splits, validation-first exact text deduplication",
                "sampling": "First unique rows of first train shard and official validation; not uniform",
                "limitation": "Synthetic GPT-3.5/GPT-4 parquet stories; not the separate V2-GPT4 text corpus"}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--train-file")
    parser.add_argument("--validation-file")
    parser.add_argument("--train-documents", type=int, default=30000)
    parser.add_argument("--validation-documents", type=int, default=2000)
    parser.add_argument("--max-scan", type=int, default=100000)
    parser.add_argument("--max-bytes", type=int, default=64000000)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
