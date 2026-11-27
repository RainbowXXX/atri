"""Separate answer initiation, gold-prefix continuation, and termination errors.

Labels are used only for evaluation, with no optimizer or parameter updates.
Gold-prefix predictions are not free-generation answers or an intelligence score.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from .generate import load_core
from .qa import encode_example, read_split
from .train_semantics import digest


@torch.no_grad()
def diagnose(model, examples, eos, device, batch_size=16):
    if not examples or batch_size < 1:
        raise ValueError("Nonempty examples and positive batch size required")
    model.eval()
    details = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        x = nn.utils.rnn.pad_sequence([torch.tensor(x) for x, _ in batch], batch_first=True).to(device)
        y = nn.utils.rnn.pad_sequence([torch.tensor(y) for _, y in batch], batch_first=True,
                                     padding_value=-100).to(device)
        logits = model(x).float()
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite diagnostic logits")
        for i, (_, targets) in enumerate(batch):
            positions = [j for j, token in enumerate(targets) if token != -100]
            if not positions or positions != list(range(positions[0], len(targets))):
                raise ValueError("Expected contiguous answer targets")
            labels = y[i, positions]
            if labels.numel() < 2 or labels[-1].item() != eos or (labels[:-1] == eos).any():
                raise ValueError("Expected nonempty answer followed by one EOS")
            values = logits[i, positions]
            loss = nn.functional.cross_entropy(values, labels, reduction="none")
            predictions = values.argmax(-1)
            correct = predictions == labels
            first_value = values[0, labels[0]]
            # Rank is 1 + strictly greater scores; ties are explicitly counted.
            first_rank = 1 + (values[0] > first_value).sum().item()
            incorrect = (~correct).nonzero().flatten().tolist()
            details.append({
                "index": start + i, "answer_tokens": labels.numel() - 1,
                "target_tokens": labels.tolist(), "gold_prefix_predictions": predictions.tolist(),
                "token_nll": loss.tolist(), "correct": correct.tolist(),
                "first_token_rank": first_rank,
                "first_token_tied_scores": (values[0] == first_value).sum().item(),
                "first_error_position": incorrect[0] if incorrect else None,
            })
    buckets = {name: {"tokens": 0, "correct": 0, "nll": 0.}
               for name in ("first", "continuation", "eos", "all")}
    for row in details:
        for i, (loss, correct) in enumerate(zip(row["token_nll"], row["correct"], strict=True)):
            name = "eos" if i == row["answer_tokens"] else "first" if i == 0 else "continuation"
            for bucket in (buckets[name], buckets["all"]):
                bucket["tokens"] += 1
                bucket["correct"] += int(correct)
                bucket["nll"] += loss
    for bucket in buckets.values():
        count = bucket["tokens"]
        bucket["accuracy"] = bucket["correct"] / count if count else None
        bucket["mean_nll"] = bucket.pop("nll") / count if count else None
    first_failures = sum(row["first_error_position"] == 0 for row in details)
    summaries = {
        "examples": len(details), "buckets": buckets,
        "first_token_top5": sum(row["first_token_rank"] <= 5 for row in details) / len(details),
        "first_token_top20": sum(row["first_token_rank"] <= 20 for row in details) / len(details),
        "all_gold_prefix_tokens_correct": sum(all(row["correct"]) for row in details) / len(details),
        "first_error_at_answer_start": first_failures,
        "first_error_after_answer_start": sum(row["first_error_position"] not in (None, 0) for row in details),
    }
    return summaries, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.output.exists() or min(args.examples, args.batch_size) < 1:
        parser.error("Output must be new and sizes positive")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_core(args.checkpoint, device).requires_grad_(False)
    if model.text_tokenizer is None:
        raise ValueError("BPE tokenizer required")
    limits = SimpleNamespace(max_question=96, max_support=256, max_answer=64)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    splits = {}
    for split in ("train", "development", "validation"):
        rows = read_split(args.data, split)[:args.examples]
        encoded = [encode_example(row, model.text_tokenizer, False, limits) for row in rows]
        summary, details = diagnose(model, encoded, model.text_tokenizer.token_to_id("[EOS]"), device, args.batch_size)
        for row, detail in zip(rows, details, strict=True):
            detail["id"] = row["id"]
        splits[split] = {"data_sha256": digest(args.data / f"{split}.jsonl"),
                         "summary": summary, "details": details}
        print(json.dumps({"split": split, **summary}), flush=True)
    if any(not torch.equal(v, model.state_dict()[k]) for k, v in before.items()):
        raise ValueError("Diagnostic changed shared core")
    result = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": digest(args.checkpoint),
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "limits": vars(limits), "splits": splits, "core_parameters_unchanged": True,
              "limitation": "First prepared rows; first reference only, gold answer prefixes supplied for continuation/EOS; not free generation, no semantic grading or parameter updates; rank ties may inflate top-k"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
