"""Evaluate complete WinoGrande referent-QA rows and available opposite-answer pairs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from .generate import load_core
from .prepare_winogrande import SOURCE_HASHES, REVISION, canonical, components_and_pairs, hash_value, prompt_record
from .train_semantics import continuation_scores, digest, encode_rows, read_rows


def load_rows(args):
    if args.split == "development":
        path = args.data / "development.jsonl"
        metadata = json.loads((args.data / "metadata.json").read_text())
        if digest(path) != metadata["sha256"][path.name]:
            raise ValueError("Prepared development file changed")
        return read_rows(path), digest(path)
    import pyarrow.parquet as pq

    path = args.source_dir / "winogrande-validation.parquet"
    if digest(path) != SOURCE_HASHES["validation"]:
        raise ValueError("Expected pinned official WinoGrande validation")
    records = [canonical(r, f"validation:{i}") for i, r in enumerate(pq.read_table(path).to_pylist())]
    _, pairs = components_and_pairs(records)
    tags = {i: (source, hash_value([records[a]["ind"], records[b]["ind"], source]))
            for a, b, source in pairs for i in (a, b)}
    rows = [prompt_record(row, *tags.get(i, (hash_value([row["sentence"], row["endings"]]), None)))
            for i, row in enumerate(records)]
    return rows, digest(path)


def pair_measurements(details):
    groups = defaultdict(list)
    for row in details:
        if row.get("pair_id"):
            groups[row["pair_id"]].append(row)
    if not groups:
        return {"pairs": 0}
    for members in groups.values():
        if len(members) != 2 or {row["label"] for row in members} != {0, 1}:
            raise ValueError("Pair identities/labels must match the complete evaluated sample")
    both_correct = sum(all(r["token_normalized_prediction"] == r["label"] for r in members) for members in groups.values())
    both_wrong = sum(all(r["token_normalized_prediction"] != r["label"] for r in members) for members in groups.values())
    flips = both_correct + both_wrong
    return {"pairs": len(groups), "both_correct": both_correct / len(groups), "both_wrong": both_wrong / len(groups),
            "prediction_flip_rate": flips / len(groups),
            "correct_direction_given_flip": both_correct / flips if flips else None}


@torch.no_grad()
def evaluate(args):
    if args.output.exists():
        raise ValueError("New evaluation output required")
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_core(args.checkpoint, device)
    rows, data_hash = load_rows(args)
    scoring_rows = [{**r, "ctx": "\n"} if args.context_mode == "blank" else r for r in rows]
    encoded, stats = encode_rows(scoring_rows, model.text_tokenizer, 1_000_000, 1_000_000)
    details = []
    for start in range(0, len(rows), args.batch_size):
        scores = continuation_scores(model, encoded[start:start + args.batch_size], device).cpu()
        for i, values in enumerate(scores):
            row = rows[start + i]
            details.append({"ind": row["ind"], "pair_id": row["pair_id"], "label": row["label"],
                            "token_normalized_prediction": values.argmax().item(), "token_scores": values.tolist()})
    report = {"dataset": "WinoGrande referent QA", "split": args.split, "revision": REVISION,
              "context_mode": args.context_mode, "checkpoint": str(args.checkpoint),
              "checkpoint_sha256": digest(args.checkpoint), "data_sha256": data_hash,
              "examples": len(details), "accuracy_token_normalized": sum(r["label"] == r["token_normalized_prediction"] for r in details) / len(details),
              "pair_measurements": pair_measurements(details), "tokenization": stats, "details": details,
              "protocol": "Complete sentence and explicit referent question, score only option tokens without EOS; canonical casefold option order",
              "limitation": "QA protocol differs from standard WinoGrande cloze scoring; no evaluation-label updates. Single-word pairs are only a subset; no normal-commonsense claim."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/winogrande-pairs"))
    parser.add_argument("--source-dir", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--split", choices=("development", "validation"), default="validation")
    parser.add_argument("--context-mode", choices=("original", "blank"), default="original")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1: parser.error("Positive batch size required")
    evaluate(args)


if __name__ == "__main__": main()
