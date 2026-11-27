"""Matched mixed supervision for the recurrent language core.

The candidate receives PIQA goal/solution and HellaSwag continuation gradients
in addition to closed-book/evidence QA. The control executes identical forwards,
sampling and FineWeb replay, but backpropagates only the QA task family.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn

from .fineweb import WindowSampler, load_corpus, validate_tokenizer
from .generate import load_core
from .qa import answer_cross_entropy, encode_example, read_split
from .train_semantics import continuation_scores, digest


TASKS = ("nq", "commonsense", "sciq", "piqa", "hellaswag")
QA_TASKS = ("nq", "commonsense", "sciq")


def _check_manifest(directory, split):
    metadata = json.loads((directory / "metadata.json").read_text())
    expected = metadata.get("sha256", {}).get(f"{split}.jsonl")
    path = directory / f"{split}.jsonl"
    if expected is None or digest(path) != expected:
        raise ValueError(f"{directory} {split} manifest mismatch")
    return path


def _key(task, row):
    text = row["question"] if task in QA_TASKS else row["ctx"]
    return " ".join(text.casefold().split())


def _load_task(task, directory):
    if task in QA_TASKS:
        splits = {split: read_split(directory, split) for split in ("train", "development", "validation")}
    else:
        splits = {}
        for split in ("train", "development"):
            path = _check_manifest(directory, split)
            splits[split] = [json.loads(line) for line in path.read_text().splitlines()]
    filtered_duplicates = {}
    for split, rows in list(splits.items()):
        keys = [_key(task, row) for row in rows]
        if not all(keys):
            raise ValueError(f"{task} {split} contains empty prompt identities")
        counts = Counter(keys)
        duplicate_keys = {key for key, count in counts.items() if count > 1}
        if task in QA_TASKS and duplicate_keys:
            raise ValueError(f"{task} {split} contains duplicate prompt identities")
        if split == "development" and duplicate_keys:
            raise ValueError(f"{task} development contains duplicate prompt identities")
        filtered_duplicates[split] = sum(key in duplicate_keys for key in keys)
        if duplicate_keys:
            splits[split] = [row for row, key in zip(rows, keys, strict=True) if key not in duplicate_keys]
            rows = splits[split]
        if task == "piqa" and any(row.get("label") not in (0, 1) or len(row.get("endings", [])) != 2 for row in rows):
            raise ValueError("Invalid PIQA training record")
        if task == "hellaswag" and (any(row.get("label") not in range(4) or len(row.get("endings", [])) != 4 for row in rows)
                                    or any(row.get("source_id") is None for row in rows)):
            raise ValueError("Invalid HellaSwag training record")
    for heldout in ("development", "validation") if task in QA_TASKS else ("development",):
        overlap = {_key(task, row) for row in splits["train"]} & {_key(task, row) for row in splits[heldout]}
        if overlap:
            raise ValueError(f"{task} train/{heldout} prompt leakage")
    if task == "sciq":
        for left, right in (("train", "development"), ("train", "validation"),
                            ("development", "validation")):
            a = {row["source_id"] for row in splits[left] if row.get("source_id")}
            b = {row["source_id"] for row in splits[right] if row.get("source_id")}
            if a & b:
                raise ValueError(f"SciQ {left}/{right} evidence source groups overlap")
    if task == "hellaswag" and ({r["source_id"] for r in splits["train"]} &
                                 {r["source_id"] for r in splits["development"]}):
        raise ValueError("HellaSwag train/development source groups overlap")
    return splits, filtered_duplicates


def _qa_record(row):
    return {"question": row["question"], "answer": row["answer"], "support": row.get("support", "")}


def encode_task(task, row, tokenizer, limits):
    if task in QA_TASKS:
        return encode_example(_qa_record(row), tokenizer, task == "sciq", limits)
    if task == "piqa":
        if getattr(limits, "native_choice_format", False):
            prefix = tokenizer.encode(row["ctx"]).ids[:limits.piqa_context]
        else:
            prefix = tokenizer.encode("Goal: ").ids + tokenizer.encode(row["ctx"]).ids[:limits.piqa_context]
            prefix += tokenizer.encode("\nSolution:").ids
        suffix = tokenizer.encode(" " + row["endings"][row["label"]]).ids
        if len(suffix) > limits.piqa_target:
            raise ValueError("PIQA solution exceeds target limit")
    elif task == "hellaswag":
        if getattr(limits, "native_choice_format", False):
            prefix = tokenizer.encode(row["ctx"]).ids[:limits.hellaswag_context]
        else:
            prefix = tokenizer.encode("Context: ").ids + tokenizer.encode(row["ctx"]).ids[:limits.hellaswag_context]
            prefix += tokenizer.encode("\nContinuation:").ids
        suffix = tokenizer.encode(" " + row["endings"][row["label"]]).ids
        if len(suffix) > limits.hellaswag_target:
            raise ValueError("HellaSwag continuation exceeds target limit")
    else:
        raise ValueError("Unknown task")
    if not prefix or not suffix:
        raise ValueError("Tokenization produced an empty prompt/target")
    if not getattr(limits, "native_choice_format", False):
        suffix = suffix + [tokenizer.token_to_id("[EOS]")]
    return (prefix + suffix)[:-1], [-100] * (len(prefix) - 1) + suffix


def encode_choices(task, row, tokenizer, limits):
    native = getattr(limits, "native_choice_format", False)
    if task == "piqa":
        prefix = tokenizer.encode(row["ctx"]).ids[:limits.piqa_context]
        if not native:
            prefix = tokenizer.encode("Goal: ").ids + prefix + tokenizer.encode("\nSolution:").ids
        endings = [tokenizer.encode(" " + value).ids for value in row["endings"]]
        maximum = limits.piqa_target
    elif task == "hellaswag":
        prefix = tokenizer.encode(row["ctx"]).ids[:limits.hellaswag_context]
        if not native:
            prefix = tokenizer.encode("Context: ").ids + prefix + tokenizer.encode("\nContinuation:").ids
        endings = [tokenizer.encode(" " + value).ids for value in row["endings"]]
        maximum = limits.hellaswag_target
    else:
        raise ValueError("Expected PIQA or HellaSwag")
    if not prefix or any(not suffix or len(suffix) > maximum for suffix in endings):
        raise ValueError("Invalid or overlong choice target")
    if not native:
        endings = [suffix + [tokenizer.token_to_id("[EOS]")] for suffix in endings]
    return prefix, endings, row["label"]


def batch_loss(model, batch, device):
    x = nn.utils.rnn.pad_sequence([torch.tensor(x) for x, _ in batch], batch_first=True, padding_value=0).to(device)
    y = nn.utils.rnn.pad_sequence([torch.tensor(y) for _, y in batch], batch_first=True, padding_value=-100).to(device)
    return answer_cross_entropy(model(x), y, 1.0)


def choice_loss(model, batch, device, scale=5.0):
    scores = continuation_scores(model, batch, device)
    labels = torch.tensor([row[2] for row in batch], dtype=torch.long, device=device)
    return nn.functional.cross_entropy(scores * scale, labels)


def combined_objective(qa_losses, commonsense_losses, replay_loss, aux_weight, replay_weight, supervised):
    if set(qa_losses) != set(QA_TASKS) or set(commonsense_losses) != {"piqa", "hellaswag"}:
        raise ValueError("Unexpected multi-task loss keys")
    qa = sum(qa_losses.values()) / len(QA_TASKS)
    commonsense = sum(commonsense_losses.values()) / 2
    return qa + (aux_weight * commonsense if supervised else 0.) + replay_weight * replay_loss


@torch.no_grad()
def evaluate_tasks(model, datasets, choice_datasets, batch_size, device, score_scale=5.0):
    model.eval()
    result = {}
    for task, examples in datasets.items():
        total, count = 0., 0
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            x = nn.utils.rnn.pad_sequence([torch.tensor(a) for a, _ in batch], batch_first=True, padding_value=0).to(device)
            y = nn.utils.rnn.pad_sequence([torch.tensor(b) for _, b in batch], batch_first=True, padding_value=-100).to(device)
            logits = model(x)
            losses = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none")
            valid = (y != -100).sum().item()
            total += losses.sum().item()
            count += valid
        result[task] = {"answer_token_loss": total / count, "target_tokens": count}
    for task, examples in choice_datasets.items():
        logits = torch.cat([continuation_scores(model, examples[i:i + batch_size], device)
                            for i in range(0, len(examples), batch_size)])
        labels = torch.tensor([row[2] for row in examples], dtype=torch.long, device=device)
        result.setdefault(task, {})["choice_loss"] = nn.functional.cross_entropy(logits * score_scale, labels).item()
        result[task]["choice_accuracy"] = (logits.argmax(-1) == labels).float().mean().item()
    return result


def train(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output must be new and empty")
    if min(args.steps, args.batch_per_task, args.replay_batch_size, args.seq_length, args.dev_examples,
           args.max_question, args.max_support, args.max_answer, args.piqa_context, args.piqa_target,
           args.hellaswag_context, args.hellaswag_target, args.save_every, args.log_every, args.max_data_bytes) < 1:
        raise ValueError("Training sizes must be positive")
    if (args.lr <= 0 or not math.isfinite(args.lr) or args.replay_weight < 0 or
            not math.isfinite(args.replay_weight) or args.commonsense_weight < 0 or
            not math.isfinite(args.commonsense_weight) or args.choice_score_scale <= 0 or
            not math.isfinite(args.choice_score_scale)):
        raise ValueError("Invalid learning/replay weights")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    base = torch.load(args.init, weights_only=True, map_location="cpu")
    model = load_core(args.init, device)
    if model.text_tokenizer is None or hasattr(model, "observer"):
        raise ValueError("Plain BPE recurrent core required")
    validate_tokenizer(args.replay_data, base)
    directories = {"nq": args.nq_data, "commonsense": args.commonsense_data, "sciq": args.sciq_data,
                   "piqa": args.piqa_data, "hellaswag": args.hellaswag_data}
    loaded = {task: _load_task(task, path) for task, path in directories.items()}
    source = {task: value[0] for task, value in loaded.items()}
    filtered_duplicates = {task: value[1] for task, value in loaded.items()}
    available_train_examples = {task: len(splits["train"]) for task, splits in source.items()}
    heldout_keys = {_key(task, row) for task in TASKS for split, rows in source[task].items()
                    if split != "train" for row in rows}
    for task, rows in source.items():
        if any(_key(task, row) in heldout_keys for row in rows["train"]):
            raise ValueError(f"{task} training prompt overlaps a heldout prompt")
    train_questions = [(_key(task, row), task) for task, splits in source.items() for row in splits["train"]]
    other_train = {}
    for task in TASKS:
        other_train[task] = {_key(name, row) for name, splits in source.items() if name != task for row in splits["train"]}
    if any(key in other_train[task] for key, task in train_questions):
        raise ValueError("Exact normalized prompts overlap across task sources")
    limits = argparse.Namespace(max_question=args.max_question, max_support=args.max_support, max_answer=args.max_answer,
                                piqa_context=args.piqa_context, piqa_target=args.piqa_target,
                                hellaswag_context=args.hellaswag_context, hellaswag_target=args.hellaswag_target,
                                native_choice_format=getattr(args, "native_choice_format", False))
    tokenizer = model.text_tokenizer
    encoded_train, encoded_dev, choice_train, choice_dev = {}, {}, {}, {}
    filtered_long_targets = {task: 0 for task in TASKS}
    hashes = {"initial_checkpoint": digest(args.init)}
    for task, directory in directories.items():
        if task in ("piqa", "hellaswag"):
            limit = getattr(args, f"{task}_target")
            for split in ("train", "development"):
                before = len(source[task][split])
                source[task][split] = [row for row in source[task][split]
                                       if all(0 < len(tokenizer.encode(" " + ending).ids) <= limit
                                              for ending in row["endings"])]
                filtered_long_targets[task] += before - len(source[task][split])
        if not source[task]["train"] or not source[task]["development"]:
            raise ValueError(f"No examples remain for {task} after length filtering")
        if task in QA_TASKS:
            encoded_train[task] = [encode_task(task, row, tokenizer, limits) for row in source[task]["train"]]
            encoded_dev[task] = [encode_task(task, row, tokenizer, limits) for row in source[task]["development"][:args.dev_examples]]
        else:
            choice_train[task] = [encode_choices(task, row, tokenizer, limits) for row in source[task]["train"]]
            choice_dev[task] = [encode_choices(task, row, tokenizer, limits) for row in source[task]["development"][:args.dev_examples]]
        if task in QA_TASKS:
            splits_to_hash = ("train", "development", "validation", "test") if task == "sciq" else ("train", "development", "validation")
            hashes.update({f"{task}_{split}": digest(directory / f"{split}.jsonl") for split in splits_to_hash})
        else:
            hashes.update({f"{task}_{split}": digest(directory / f"{split}.jsonl") for split in ("train", "development")})
    fine_train = load_corpus(args.replay_data, "train", args.max_data_bytes)
    fine_val = load_corpus(args.replay_data, "validation", args.max_data_bytes)
    fingerprints = lambda docs: {hashlib.sha256(doc.numpy().tobytes()).digest() for doc in docs}
    if fingerprints(fine_train) & fingerprints(fine_val):
        raise ValueError("FineWeb replay train/validation overlap")
    hashes.update({f"fineweb_{name}": digest(args.replay_data / name)
                   for name in ("train.pt", "validation.pt", "tokenizer.json")})
    sampler = WindowSampler(fine_train, args.seq_length, args.seed)
    rngs = {task: random.Random(args.seed + i + 1) for i, task in enumerate(TASKS)}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history, start = [], 0
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"}
    if args.resume:
        state = torch.load(args.resume, weights_only=True, map_location="cpu")
        if state.get("task") != "balanced_multitask_lstm" or state["data_sha256"] != hashes:
            raise ValueError("Resume task/data hash mismatch")
        for key in ("init", "replay_data", "batch_per_task", "replay_batch_size", "seq_length", "lr",
                    "replay_weight", "seed", "supervise_commonsense"):
            expected = str(getattr(args, key)) if isinstance(getattr(args, key), Path) else getattr(args, key)
            if state["config"][key] != expected:
                raise ValueError(f"Resume config differs for {key}")
        expected_config = {k: v for k, v in state["config"].items() if k not in {"output", "resume", "steps"}}
        actual_config = {k: v for k, v in config.items() if k not in {"output", "resume", "steps"}}
        if expected_config != actual_config or args.steps <= state["step"]:
            raise ValueError("Resume requires exactly the same configuration and a larger total step target")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        sampler.rng.setstate(state["fineweb_rng"])
        for task in TASKS:
            rngs[task].setstate(state["task_rng"][task])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        history, start = state["history"], state["step"]
    initial = evaluate_tasks(model, encoded_dev, choice_dev, args.batch_per_task, device, args.choice_score_scale) if not args.resume else state["initial_metrics"]
    args.output.mkdir(parents=True, exist_ok=True)

    def snapshot(path, step):
        item = {"task": "balanced_multitask_lstm", "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "width": base["width"], "layers": base["layers"], "vocab_size": base["vocab_size"],
                "attention_window": base.get("attention_window", 0), "attention_heads": base.get("attention_heads", 4),
                "ffn_width": base.get("ffn_width", 0), "tokenizer_json": base["tokenizer_json"],
                "step": step, "config": config, "data_sha256": hashes, "history": history,
                "fineweb_rng": sampler.rng.getstate(), "task_rng": {task: rng.getstate() for task, rng in rngs.items()},
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "initial_metrics": initial,
                "supervised_tasks": {"base": list(QA_TASKS),
                                     "auxiliary": ["piqa", "hellaswag"] if args.supervise_commonsense else []}}
        tmp = path.with_suffix(".tmp")
        torch.save(item, tmp)
        tmp.replace(path)

    started = time.monotonic()
    for step in range(start + 1, args.steps + 1):
        model.train()
        per_task = {}
        per_commonsense = {}
        for task in QA_TASKS:
            indices = [rngs[task].randrange(len(encoded_train[task])) for _ in range(args.batch_per_task)]
            per_task[task] = batch_loss(model, [encoded_train[task][i] for i in indices], device)
        for task in ("piqa", "hellaswag"):
            indices = [rngs[task].randrange(len(choice_train[task])) for _ in range(args.batch_per_task)]
            per_commonsense[task] = choice_loss(model, [choice_train[task][i] for i in indices], device,
                                                args.choice_score_scale)
        x, y = sampler.sample(args.replay_batch_size, device)
        replay_loss = nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss = combined_objective(per_task, per_commonsense, replay_loss,
                                  args.commonsense_weight, args.replay_weight,
                                  args.supervise_commonsense)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite mixed training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            record = {"step": step, **{f"{task}_loss": per_task[task].item() for task in QA_TASKS},
                      **{f"{task}_choice_loss": per_commonsense[task].item() for task in per_commonsense},
                      "replay_loss": replay_loss.item(), "objective_loss": loss.item(),
                      "seconds": time.monotonic() - started}
            history.append(record)
            print(json.dumps(record), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            snapshot(args.output / "latest.pt", step)
    final = evaluate_tasks(model, encoded_dev, choice_dev, args.batch_per_task, device, args.choice_score_scale)
    snapshot(args.output / "checkpoint.pt", args.steps)
    report = {"initial": initial, "final": final, "seconds": time.monotonic() - started,
              "config": config, "data_sha256": hashes, "history": history,
              "available_train_examples": available_train_examples,
              "used_train_examples": {task: len(rows) for task, rows in {**encoded_train, **choice_train}.items()},
              "filtered_duplicate_prompts": filtered_duplicates,
              "filtered_overlong_targets": filtered_long_targets,
              "supervised_tasks": {"base": list(QA_TASKS),
                                   "auxiliary": ["piqa", "hellaswag"] if args.supervise_commonsense else []},
              "limitation": "Official-train supervised completion/continuation, grouped internal development only; single seed; not a claim of normal commonsense or general intelligence"}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--replay-data", type=Path, default=Path("data/fineweb-bpe"))
    parser.add_argument("--nq-data", type=Path, default=Path("data/nq-open"))
    parser.add_argument("--commonsense-data", type=Path, default=Path("data/commonsense-qa"))
    parser.add_argument("--sciq-data", type=Path, default=Path("data/sciq"))
    parser.add_argument("--piqa-data", type=Path, default=Path("data/piqa-supervision"))
    parser.add_argument("--hellaswag-data", type=Path, default=Path("data/hellaswag-supervision-wide"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-per-task", type=int, default=4)
    parser.add_argument("--dev-examples", type=int, default=256)
    parser.add_argument("--replay-batch-size", type=int, default=2)
    parser.add_argument("--seq-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--replay-weight", type=float, default=0.5)
    parser.add_argument("--max-question", type=int, default=96)
    parser.add_argument("--max-support", type=int, default=256)
    parser.add_argument("--max-answer", type=int, default=64)
    parser.add_argument("--piqa-context", type=int, default=128)
    parser.add_argument("--piqa-target", type=int, default=800)
    parser.add_argument("--hellaswag-context", type=int, default=192)
    parser.add_argument("--hellaswag-target", type=int, default=160)
    parser.add_argument("--native-choice-format", action="store_true",
                        help="Use benchmark-native continuation context and score target tokens without wrapper/EOS")
    parser.add_argument("--supervise-commonsense", action="store_true")
    parser.add_argument("--commonsense-weight", type=float, default=0.5)
    parser.add_argument("--choice-score-scale", type=float, default=5.0)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--max-data-bytes", type=int, default=128000000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    args.func = train
    train(args)


if __name__ == "__main__":
    main()
