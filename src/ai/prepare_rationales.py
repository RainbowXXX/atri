"""Join pinned CoS-E train explanations to prepared CommonsenseQA train only."""

import argparse
import json
from pathlib import Path
import urllib.request

from .qa import read_split
from .train_semantics import digest

REVISION = "f01396594b768e0026841176bf770afe58b82fba"
HASHES = {"train.parquet": "a03cc8f4ae917b0939c5ad35805f407e21cd68e8c046fe90db64001b1d73f16c",
          "README.md": "f8ed9489fc034a0606d4e2d790da1ac9841f2a1b0effa1fdd91cfad9fde232b8"}


def join(training, source):
    indexed = {}
    for row in source:
        if row["id"] in indexed:
            raise ValueError("Duplicate rationale identity")
        indexed[row["id"]] = row
    result = []
    for row in training:
        original = indexed.get(row["id"].removeprefix("train:"))
        if original is None:
            raise ValueError("Missing train rationale identity")
        if original["question"].strip() != row["question"] or original["answer"].strip() != row["answer"]:
            raise ValueError("Rationale question/answer differs from official source")
        if sorted(text.strip() for text in original["choices"]) != sorted([row["answer"]] + row["distractors"]):
            raise ValueError("Rationale choices differ from official source")
        explanation = original["abstractive_explanation"].strip()
        if not explanation:
            raise ValueError("Empty human explanation")
        result.append({**row, "rationale": explanation})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/benchmarks/cos-e"))
    parser.add_argument("--data", type=Path, default=Path("data/commonsense-qa"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    urls = {name: f"https://hf-mirror.com/datasets/Salesforce/cos_e/resolve/{REVISION}/"
                  + ("v1.11/train-00000-of-00001.parquet" if name == "train.parquet" else name) for name in HASHES}
    args.source.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        path = args.source / name
        if args.download and not path.exists():
            with urllib.request.urlopen(urls[name], timeout=30) as response:
                payload = response.read()
            import hashlib
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError("Downloaded rationale source differs from pinned release")
            path.write_bytes(payload)
        if digest(path) != expected:
            raise ValueError("Rationale source hash differs from pinned release")
    import pyarrow.parquet as pq
    metadata = json.loads((args.data / "metadata.json").read_text())
    if metadata.get("dataset") != "tau/commonsense_qa":
        raise ValueError("Expected prepared CommonsenseQA")
    datasets = {split: read_split(args.data, split) for split in ("train", "development", "validation")}
    datasets["train"] = join(datasets["train"], pq.read_table(args.source / "train.parquet").to_pylist())
    args.output.mkdir()
    for split, rows in datasets.items():
        # Evaluation rows have no explanations, including official validation.
        if split != "train" and any("rationale" in row for row in rows):
            raise ValueError("Evaluation split must not contain rationales")
        if split == "train":
            (args.output / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        else:
            (args.output / f"{split}.jsonl").write_bytes((args.data / f"{split}.jsonl").read_bytes())
    metadata.update(rationale_source={"dataset": "Salesforce/cos_e", "config": "v1.11", "revision": REVISION,
                                      "sha256": HASHES, "url": urls, "license": "unknown (dataset card declaration)"},
                    parent_sha256=metadata["sha256"],
                    sha256={f"{s}.jsonl": digest(args.output / f"{s}.jsonl") for s in datasets},
                    rationale_limitation="Crowdsourced noisy post-hoc explanations; not certified causal truths; train-only auxiliary targets, never input to answer generation; no CoS-E validation downloaded")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
