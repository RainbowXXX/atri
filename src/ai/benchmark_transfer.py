"""PIQA physical-commonsense transfer evaluation; no training on its labels."""

import argparse
import json
import math
import random
from pathlib import Path

import torch

from .generate import load_core
from .train_semantics import context_prior_scores, continuation_scores, digest, encode_rows, read_rows


PIQA_REVISION = "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1"
PIQA_URL = f"https://hf-mirror.com/datasets/baber/piqa/resolve/{PIQA_REVISION}/piqa_validation.parquet"


def scoring_contexts(rows, mode):
    if mode not in {"original", "blank", "shuffled"}:
        raise ValueError("Unknown context ablation")
    if mode == "shuffled" and (len(rows) < 2 or any(rows[i]["ctx"] == rows[(i + 1) % len(rows)]["ctx"] for i in range(len(rows)))):
        raise ValueError("Cyclic mismatched contexts require distinct neighboring goals")
    return [{**row, "ctx": "\n" if mode == "blank" else rows[(i + 1) % len(rows)]["ctx"]
             if mode == "shuffled" else row["ctx"]} for i, row in enumerate(rows)]


def prepare(args):
    import pyarrow.parquet as pq

    if args.data.exists():
        raise ValueError("Evaluation sample exists; choose another path")
    if args.parquet.stat().st_size > 8_000_000:
        raise ValueError("PIQA evaluation Parquet exceeds bounded size")
    rows = pq.read_table(args.parquet, columns=["goal", "sol1", "sol2", "label"]).to_pylist()
    records = [{"ind": i, "ctx": row["goal"].strip(),
                "endings": [row["sol1"].strip(), row["sol2"].strip()], "label": row["label"]}
               for i, row in enumerate(rows)]
    excluded = set()
    if args.exclude_training:
        excluded = {row["ctx"] for row in read_rows(args.exclude_training)}
    records = [row for row in records if row["ctx"] not in excluded]
    random.Random(args.seed).shuffle(records)
    if len(records) < args.examples:
        raise ValueError("Insufficient evaluation rows")
    args.data.parent.mkdir(parents=True, exist_ok=True)
    with args.data.open("w", encoding="utf-8") as handle:
        for row in records[:args.examples]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {"dataset": "PIQA", "repository": "baber/piqa", "split": "validation",
                "revision": PIQA_REVISION, "url": PIQA_URL, "sampling": "uniform shuffled rows",
                "seed": args.seed, "examples": args.examples, "excluded_training_contexts": len(rows) - len(records),
                "source_sha256": digest(args.parquet), "sha256": digest(args.data),
                "training_labels_used": False}
    args.data.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


@torch.no_grad()
def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_core(args.checkpoint, device)
    rows = read_rows(args.data)
    metadata = json.loads(args.data.with_suffix(".metadata.json").read_text())
    if metadata["sha256"] != digest(args.data) or metadata["split"] != "validation":
        raise ValueError("Evaluation sample changed or has incorrect split")
    if any(len(row["endings"]) != 2 for row in rows):
        raise ValueError("PIQA requires two solutions")
    scoring_rows = scoring_contexts(rows, args.context_mode)
    # Benchmark retains all input tokens, unlike bounded supervised training.
    encoded, stats = encode_rows(scoring_rows, model.text_tokenizer, max_context=1_000_000, max_ending=1_000_000)
    details = []
    blank_prefix = model.text_tokenizer.encode("\n").ids if model.text_tokenizer else [10]
    for start in range(0, len(rows), args.batch_size):
        values = continuation_scores(model, encoded[start:start + args.batch_size], device).cpu()
        prior = context_prior_scores(model, encoded[start:start + args.batch_size], device, blank_prefix).cpu()
        for offset, token_scores in enumerate(values):
            row = rows[start + offset]
            suffixes = encoded[start + offset][1]
            total = [score.item() * len(tokens) for score, tokens in zip(token_scores, suffixes, strict=True)]
            byte_scores = [score / len((" " + text).encode()) for score, text in zip(total, row["endings"], strict=True)]
            details.append({"ind": row["ind"], "label": row["label"],
                            "prediction": max(range(2), key=lambda i: total[i]),
                            "token_normalized_prediction": token_scores.argmax().item(),
                            "byte_normalized_prediction": max(range(2), key=lambda i: byte_scores[i]),
                            "pmi_prediction": (token_scores - prior[offset]).argmax().item(),
                            "pmi_scores": (token_scores - prior[offset]).tolist(),
                            "total_scores": total, "token_scores": token_scores.tolist()})
    accuracy = sum(row["prediction"] == row["label"] for row in details) / len(details)
    report = {"dataset": "PIQA", "split": "validation", "checkpoint": str(args.checkpoint),
              "checkpoint_sha256": digest(args.checkpoint), "examples": len(details), "accuracy": accuracy,
              "accuracy_token_normalized": sum(row["token_normalized_prediction"] == row["label"] for row in details) / len(details),
              "accuracy_byte_normalized": sum(row["byte_normalized_prediction"] == row["label"] for row in details) / len(details),
              "accuracy_pmi": sum(row["pmi_prediction"] == row["label"] for row in details) / len(details),
              "random_baseline": 0.5, "approx_standard_error": math.sqrt(accuracy * (1 - accuracy) / len(details)),
              "batch_size": args.batch_size,
              "context_mode": args.context_mode, "sampling_metadata": metadata, "tokenization": stats,
              "limitation": "This evaluator performs no label updates; the checkpoint may have separate official-train supervision. Two-choice likelihood diagnostic, not proof of normal commonsense; language core only, no external observations.",
              "details": details}
    if args.context_mode == "shuffled":
        report["context_ablation"] = {"method": "next evaluated row cyclically; options and labels unchanged",
                                      "context_source_ids": [rows[(i + 1) % len(rows)]["ind"] for i in range(len(rows))]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in {"details", "context_ablation"}}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--parquet", type=Path, default=Path("data/benchmarks/piqa-validation.parquet"))
    prep.add_argument("--data", type=Path, default=Path("data/benchmarks/piqa-shuffled-1024.jsonl"))
    prep.add_argument("--exclude-training", type=Path, default=Path("data/hellaswag-supervision/train.jsonl"))
    prep.add_argument("--examples", type=int, default=1024)
    prep.add_argument("--seed", type=int, default=42)
    prep.set_defaults(func=prepare)
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--data", type=Path, default=Path("data/benchmarks/piqa-shuffled-1024.jsonl"))
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--batch-size", type=int, default=4)
    evaluation.add_argument("--context-mode", choices=("original", "blank", "shuffled"), default="original")
    evaluation.set_defaults(func=evaluate)
    args = parser.parse_args()
    if min(getattr(args, "examples", 1), getattr(args, "batch_size", 1)) <= 0:
        parser.error("Example and batch counts must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
