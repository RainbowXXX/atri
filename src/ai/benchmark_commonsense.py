"""HellaSwag continuation likelihood evaluation, never benchmark training."""

import argparse
import hashlib
import json
import math
import re
from itertools import islice
from pathlib import Path

import torch
from torch import nn

from .language import LSTMLanguageModel, attention_config
from .observer_language import ObserverLanguageModel, TextArchive


REVISION = "218ec52e09a7e7462a5400043bb9a69a41d06b76"
URL = f"https://hf-mirror.com/datasets/Rowan/hellaswag/resolve/{REVISION}/data/validation-00000-of-00001.parquet"


def clean(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return re.sub(r"\s+", " ", text)


def prepare(args):
    from datasets import load_dataset

    if args.data.exists():
        raise ValueError("Benchmark sample exists; choose another path")
    stream = load_dataset("parquet", data_files=URL, streaming=True, split="train")
    if args.shuffle_buffer:
        stream = stream.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    args.data.parent.mkdir(parents=True, exist_ok=True)
    with args.data.open("w", encoding="utf-8") as handle:
        for row in islice(stream, args.examples):
            record = {"ctx": clean(row["ctx"]), "endings": [clean(text) for text in row["endings"]],
                      "label": int(row["label"]), "ind": row["ind"]}
            if len(record["endings"]) != 4 or record["label"] not in range(4):
                raise ValueError("Unexpected benchmark schema")
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    args.data.with_suffix(".metadata.json").write_text(json.dumps({
        "dataset": "Rowan/hellaswag", "split": "validation", "revision": REVISION,
        "url": URL, "sampling": "buffer shuffled rows" if args.shuffle_buffer else "first rows",
        "seed": args.seed, "shuffle_buffer": args.shuffle_buffer,
        "requested_examples": args.examples,
        "sha256": hashlib.sha256(args.data.read_bytes()).hexdigest()}, indent=2) + "\n")
    print(f"Prepared {args.data}", flush=True)


@torch.no_grad()
def scores(model, context, ending, device, tokenizer=None):
    prefix = tokenizer.encode(context).ids if tokenizer else list(context.encode("utf-8"))
    suffix_text = " " + ending
    suffix = tokenizer.encode(suffix_text).ids if tokenizer else list(suffix_text.encode("utf-8"))
    if not prefix or not suffix:
        raise ValueError("Empty context/ending")
    sequence = torch.tensor([prefix + suffix], device=device)
    if isinstance(model, ObserverLanguageModel):
        logits, _, _ = model.step(sequence[:, :-1], TextArchive())
    else:
        logits = model(sequence[:, :-1])
    losses = nn.functional.cross_entropy(logits[:, len(prefix) - 1:].reshape(-1, logits.size(-1)),
                                        torch.tensor(suffix, device=device), reduction="sum")
    return -losses.item(), -losses.item() / len(suffix_text.encode("utf-8"))


def pmi_scores(model, context, ending, device, tokenizer=None):
    conditional = scores(model, context, ending, device, tokenizer)[0]
    prior = scores(model, "\n", ending, device, tokenizer)[0]
    length = len(tokenizer.encode(" " + ending).ids) if tokenizer else len((" " + ending).encode())
    return (conditional - prior) / length


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    tokenizer = None
    if "tokenizer_json" in checkpoint:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_str(checkpoint["tokenizer_json"])
    state = checkpoint["model"]
    # A pointer checkpoint contains the frozen core under core.*. This test has
    # no supplied historical evidence, so score the same underlying language core.
    pointer = any(key.startswith("core.") for key in state)
    if pointer:
        state = {key.removeprefix("core."): value for key, value in state.items() if key.startswith("core.")}
    vocab_size = checkpoint.get("vocab_size", 257)
    model = (ObserverLanguageModel(checkpoint["width"], checkpoint["layers"], checkpoint["capacity"], vocab_size, **attention_config(checkpoint))
             if "capacity" in checkpoint else LSTMLanguageModel(checkpoint["width"], checkpoint["layers"], vocab_size, **attention_config(checkpoint)))
    model.load_state_dict(state)
    model.to(device).eval()
    details = []
    with args.data.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in islice(handle, args.examples)]
    for index, row in enumerate(rows):
        context = ("\n" if args.context_mode == "blank" else rows[(index + 1) % len(rows)]["ctx"]
                   if args.context_mode == "shuffled" else row["ctx"])
        values = [scores(model, context, ending, device, tokenizer) for ending in row["endings"]]
        prediction = max(range(4), key=lambda i: values[i][0])
        normalized = max(range(4), key=lambda i: values[i][1])
        token_normalized = [value[0] / len(tokenizer.encode(" " + ending).ids) if tokenizer else value[1]
                            for value, ending in zip(values, row["endings"], strict=True)]
        details.append({"ind": row["ind"], "label": row["label"], "prediction": prediction,
                        "byte_normalized_prediction": normalized, "scores": values,
                        "token_normalized_prediction": max(range(4), key=lambda i: token_normalized[i])})
        if args.pmi:
            values_pmi = [pmi_scores(model, context, ending, device, tokenizer) for ending in row["endings"]]
            details[-1].update({"pmi_scores": values_pmi,
                                "pmi_prediction": max(range(4), key=lambda i: values_pmi[i])})
    if not details:
        raise ValueError("Empty benchmark sample")
    accuracy = sum(d["prediction"] == d["label"] for d in details) / len(details)
    report = {"dataset": "Rowan/hellaswag", "split": "validation", "revision": REVISION,
              "checkpoint": str(args.checkpoint), "examples": len(details), "accuracy": accuracy,
              "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "context_mode": args.context_mode,
              "tokenization": "byte_level_bpe" if tokenizer else "utf8_bytes",
              "vocab_size": vocab_size,
              "accuracy_byte_normalized": sum(d["byte_normalized_prediction"] == d["label"] for d in details) / len(details),
              "accuracy_token_normalized": sum(d["token_normalized_prediction"] == d["label"] for d in details) / len(details),
              "random_baseline": 0.25, "approx_standard_error": math.sqrt(accuracy * (1 - accuracy) / len(details)),
              "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "pointer_scored_as_frozen_core": pointer,
              "limitation": "Bounded validation sample (see sampling_metadata); byte normalization differs from standard subword/word normalization; no online training on benchmark labels",
              "details": details}
    if args.pmi:
        report["accuracy_pmi"] = sum(row["pmi_prediction"] == row["label"] for row in details) / len(details)
    metadata_path = args.data.with_suffix(".metadata.json")
    report["sampling_metadata"] = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--data", type=Path, default=Path("data/benchmarks/hellaswag-256.jsonl"))
    prep.add_argument("--examples", type=int, default=256)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--shuffle-buffer", type=int, default=0)
    prep.set_defaults(func=prepare)
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("checkpoint", type=Path)
    eval_parser.add_argument("--data", type=Path, default=Path("data/benchmarks/hellaswag-256.jsonl"))
    eval_parser.add_argument("--examples", type=int, default=256)
    eval_parser.add_argument("--context-mode", choices=("original", "blank", "shuffled"), default="original")
    eval_parser.add_argument("--pmi", action="store_true", help="Also score token-normalized context likelihood ratio")
    eval_parser.add_argument("--output", type=Path, required=True)
    eval_parser.set_defaults(func=evaluate)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("examples must be positive")
    if getattr(args, "shuffle_buffer", 0) < 0:
        parser.error("shuffle-buffer must be nonnegative")
    args.func(args)


if __name__ == "__main__":
    main()
