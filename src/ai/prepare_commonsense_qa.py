"""Prepare pinned CommonsenseQA for option-free short-answer supervision."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from .qa import normalized
from .train_semantics import digest

REVISION = "94630fe30dad47192a8546eb75f094926d47e155"
BASE_URL = f"https://hf-mirror.com/datasets/tau/commonsense_qa/resolve/{REVISION}"
SOURCE_HASHES = {"train.parquet": "b0449767ed986bfc2ca52b1244a46ef12f732756727f3cb0a4ab69ac8b3d282b",
                 "validation.parquet": "bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660",
                 "README.md": "172917e887dcc013fe0f0bd6aa8c810aea1e2be67d3bc7ff63e9b9d92075cc34"}


def fetch(source):
    import urllib.request

    source.mkdir(parents=True, exist_ok=True)
    urls = {}
    for name, expected in SOURCE_HASHES.items():
        remote = f"data/{name.removesuffix('.parquet')}-00000-of-00001.parquet" if name.endswith(".parquet") else name
        urls[name] = f"{BASE_URL}/{remote}"
        path = source / name
        if not path.exists():
            with urllib.request.urlopen(urls[name], timeout=30) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError("Downloaded source does not match fixed release")
            temporary = path.with_suffix(path.suffix + ".part")
            temporary.write_bytes(payload)
            temporary.replace(path)
        if digest(path) != expected:
            raise ValueError("Existing source does not match fixed release")
    metadata = {"dataset": "tau/commonsense_qa", "revision": REVISION, "url": urls, "sha256": SOURCE_HASHES}
    path = source / "source.json"
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError("Existing source metadata differs")
    path.write_text(json.dumps(metadata, indent=2) + "\n")


def record(row, split):
    labels, texts = row["choices"]["label"], row["choices"]["text"]
    if len(labels) != 5 or len(set(labels)) != 5 or len(texts) != 5 or row["answerKey"] not in labels:
        raise ValueError("Invalid CommonsenseQA choice schema")
    if not all(isinstance(text, str) and text.strip() for text in texts) or not normalized(row["question"]):
        raise ValueError("Empty question/choice")
    index = labels.index(row["answerKey"])
    concept = normalized(row["question_concept"])
    if not concept:
        raise ValueError("Missing concept for development grouping")
    return {"id": f"{split}:{row['id']}", "question": row["question"].strip(), "answer": texts[index].strip(),
            "support": "", "distractors": [text.strip() for i, text in enumerate(texts) if i != index],
            "source_id": hashlib.sha256(concept.encode()).hexdigest(), "question_concept": row["question_concept"]}


def partition(training, validation, seed):
    blocked = {normalized(row["question"]) for row in validation}
    seen, ids = set(), set()
    datasets = {"train": [], "development": [], "validation": []}
    removed = 0
    for row in training:
        value = record(row, "train")
        key = normalized(value["question"])
        if key in blocked or key in seen:
            removed += 1
            continue
        if value["id"] in ids:
            raise ValueError("Duplicate training identity")
        seen.add(key)
        ids.add(value["id"])
        split = "development" if int(value["source_id"][:8], 16) % 10 == 0 else "train"
        datasets[split].append(value)
    for row in validation:
        value = record(row, "validation")
        if value["id"] in ids:
            raise ValueError("Duplicate validation identity")
        ids.add(value["id"])
        datasets["validation"].append(value)
    rng = random.Random(seed)
    for values in datasets.values():
        rng.shuffle(values)
        if not values:
            raise ValueError("Empty prepared split")
    return datasets, removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/benchmarks/commonsense-qa"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true", help="Fetch and hash-check the fixed train/validation release; never fetch test")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    if args.download:
        fetch(args.source)
    import pyarrow.parquet as pq
    source_metadata = json.loads((args.source / "source.json").read_text())
    if source_metadata["revision"] != REVISION or source_metadata["dataset"] != "tau/commonsense_qa":
        raise ValueError("Wrong declared dataset revision")
    if source_metadata["sha256"] != SOURCE_HASHES:
        raise ValueError("Declared source hashes differ from fixed release")
    for filename, expected in source_metadata["sha256"].items():
        if digest(args.source / filename) != expected:
            raise ValueError("Pinned local source changed")
    training, validation = [pq.read_table(args.source / f"{split}.parquet").to_pylist() for split in ("train", "validation")]
    datasets, removed = partition(training, validation, args.seed)
    args.output.mkdir(parents=True)
    for split, rows in datasets.items():
        (args.output / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    metadata = {"dataset": "tau/commonsense_qa", "revision": REVISION, "source": source_metadata,
                "license": "MIT (dataset repository declaration)", "seed": args.seed,
                "counts": {split: len(rows) for split, rows in datasets.items()}, "removed_training_questions": removed,
                "partition": "official validation; normalized-question exclusion; train development grouped by question_concept SHA256 mod 10",
                "limitation": "Closed-book input has no options; official validation concepts may overlap train; exact-question exclusion is not semantic or pretraining decontamination; test not downloaded",
                "sha256": {f"{split}.jsonl": digest(args.output / f"{split}.jsonl") for split in datasets}}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
