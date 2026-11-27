"""Prepare pinned NQ-Open for closed-book QA with official answer references."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import urllib.request

from .qa import normalized
from .train_semantics import digest

REVISION = "5dd9790a83002ad084ddeb7c420dc716852c6f28"
HASHES = {"train.parquet": "25d3a544324f900b31ebc05a3a5686bdd5b9b42738133500675c3f20eee7d83a",
          "validation.parquet": "b074bed0bccb56fa1551a8ac1c9c51ce89bc11c7fbb6a9c713b2c33a98531e12",
          "README.md": "69ad8d732582d29dbffb09fe9bc414087c337955b733a78c64fefdaee94556f1"}


def record(row, split, index):
    question = row["question"].strip()
    answers = row["answer"]
    if not normalized(question) or not isinstance(answers, list) or not answers:
        raise ValueError("Empty question or invalid answer list")
    if any(not isinstance(a, str) or not a.strip() for a in answers):
        raise ValueError("Invalid answer reference")
    answers = list(dict.fromkeys(a.strip() for a in answers))
    code = hashlib.sha256(normalized(question).encode()).hexdigest()
    return {"id": f"{split}:{index}", "question": question, "answer": answers[0], "answers": answers,
            "support": "", "distractors": [], "source_id": code}


def partition(training, validation, seed):
    heldout = [record(row, "validation", i) for i, row in enumerate(validation)]
    blocked = {row["source_id"] for row in heldout}
    seen = set()
    data = {"train": [], "development": [], "validation": heldout}
    removed = 0
    for i, raw in enumerate(training):
        row = record(raw, "train", i)
        code = row["source_id"]
        if code in blocked or code in seen:
            removed += 1
            continue
        seen.add(code)
        split = "development" if int(code[:8], 16) % 10 == 0 else "train"
        data[split].append(row)
    rng = random.Random(seed)
    for rows in data.values():
        rng.shuffle(rows)
        if not rows:
            raise ValueError("Empty prepared split")
    return data, removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/benchmarks/nq-open"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    args.source.mkdir(parents=True, exist_ok=True)
    urls = {}
    for name, expected in HASHES.items():
        remote = f"nq_open/{name.removesuffix('.parquet')}-00000-of-00001.parquet" if name.endswith(".parquet") else name
        urls[name] = f"https://hf-mirror.com/datasets/google-research-datasets/nq_open/resolve/{REVISION}/{remote}"
        path = args.source / name
        if args.download and not path.exists():
            with urllib.request.urlopen(urls[name], timeout=30) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError("Downloaded NQ source hash differs")
            path.write_bytes(payload)
        if digest(path) != expected:
            raise ValueError("Pinned NQ source hash differs")
    import pyarrow.parquet as pq
    data, removed = partition(*[pq.read_table(args.source / f"{s}.parquet").to_pylist()
                               for s in ("train", "validation")], args.seed)
    args.output.mkdir()
    for split, rows in data.items():
        (args.output / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    metadata = {"dataset": "google-research-datasets/nq_open", "revision": REVISION, "seed": args.seed,
                "source": {"url": urls, "sha256": HASHES}, "license": "CC BY-SA 3.0 (dataset card declaration)",
                "counts": {s: len(rows) for s, rows in data.items()}, "removed_training_questions": removed,
                "partition": "official validation; normalized question exclusion/deduplication; train-development question SHA256 mod 10",
                "training_answer": "first official reference; all references preserved for evaluation",
                "limitation": "No context/options input; question isolation is not concept/answer isolation or global pretraining decontamination; official references may be incomplete/noisy; no test downloaded",
                "sha256": {f"{s}.jsonl": digest(args.output / f"{s}.jsonl") for s in data}}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
