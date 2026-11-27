"""Prepare official PIQA train supervision with goal-disjoint internal development."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from .train_semantics import digest


def goal_key(text):
    return " ".join(text.casefold().split())


def partition(rows, labels, validation_goals):
    if len(rows) != len(labels): raise ValueError("PIQA rows/labels differ")
    blocked = {goal_key(g) for g in validation_goals}
    train, development, seen, removed = [], [], set(), 0
    for i, (row, label) in enumerate(zip(rows, labels, strict=True)):
        if label not in (0, 1) or not all(row.get(k, "").strip() for k in ("goal", "sol1", "sol2")):
            raise ValueError("Invalid official PIQA row")
        key = goal_key(row["goal"])
        if key in blocked or key in seen:
            removed += 1; continue
        seen.add(key)
        record = {"ind": i, "ctx": row["goal"].strip(), "endings": [row["sol1"].strip(), row["sol2"].strip()],
                  "label": label, "source_id": hashlib.sha256(key.encode()).hexdigest()}
        (development if int(record["source_id"][:8], 16) % 10 == 0 else train).append(record)
    return train, development, removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--validation-parquet", type=Path, default=Path("data/benchmarks/piqa-validation.parquet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev-examples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists() or args.dev_examples < 1: parser.error("New output and positive dev size required")
    import pyarrow.parquet as pq
    # Official validation identities only: labels and solutions are not loaded.
    goals = pq.read_table(args.validation_parquet, columns=["goal"]).column("goal").to_pylist()
    rows = [json.loads(l) for l in args.questions.read_text().splitlines()]
    labels = [int(l) for l in args.labels.read_text().splitlines()]
    train, dev, removed = partition(rows, labels, goals)
    if len(dev) < args.dev_examples: raise ValueError("Insufficient internal development")
    rng = random.Random(args.seed); rng.shuffle(train); rng.shuffle(dev)
    dev = dev[:args.dev_examples]
    args.output.mkdir(parents=True)
    for split, values in (("train", train), ("development", dev)):
        (args.output / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in values))
    metadata = {"dataset": "PIQA", "supervision_split": "train", "source": "https://yonatanbisk.com/piqa/data/",
                "source_files": ["train.jsonl", "train-labels.lst"], "official_train_rows": len(rows),
                "train_examples": len(train), "dev_examples": len(dev), "removed_duplicate_or_validation_goals": removed,
                "validation_labels_read": False, "partition": "normalized goal SHA256 mod 10 internal development",
                "seed": args.seed, "source_sha256": {"questions": digest(args.questions), "labels": digest(args.labels),
                                                          "validation_goals_parquet": digest(args.validation_parquet)},
                "sha256": {name: digest(args.output / name) for name in ("train.jsonl", "development.jsonl")}}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__": main()
