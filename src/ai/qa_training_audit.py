"""Audit matched closed-book answer/replay-only training and sample coverage."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import torch
from tokenizers import Tokenizer

from .generate import load_core
from .qa import read_split
from .train_semantics import digest


def matched(candidate, control, contrast="qa"):
    if contrast not in {"qa", "rationale", "answer_start"}:
        raise ValueError("Unknown gradient contrast")
    ignored = {"output", f"{contrast}_weight"}
    configs = [{k: v for k, v in checkpoint["config"].items() if k not in ignored} for checkpoint in (candidate, control)]
    if configs[0] != configs[1] or candidate["data_sha256"] != control["data_sha256"]:
        raise ValueError("Matched training configuration/data differ")
    weight = candidate["config"][f"{contrast}_weight"]
    valid_weights = (weight > 1 and control["config"]["answer_start_weight"] == 1
                     and candidate["config"]["qa_weight"] == control["config"]["qa_weight"] == 1
                     if contrast == "answer_start" else
                     weight > 0 and (contrast != "qa" or weight == 1)
                     and control["config"][f"{contrast}_weight"] == 0)
    if not valid_weights:
        raise ValueError("Wrong answer/control gradient weights")
    if contrast == "rationale" and not candidate["config"].get("rationale_task"):
        raise ValueError("Rationale contrast requires the auxiliary task")
    for name in ("qa_rng", "rng"):
        if candidate[name] != control[name]:
            raise ValueError("Matched sampling RNG differs")
    if candidate["config"].get("qa_replay_data"):
        if "qa_replay_rng" not in candidate or candidate["qa_replay_rng"] != control.get("qa_replay_rng"):
            raise ValueError("Matched QA replay RNG differs")
    if not torch.equal(candidate["torch_rng"], control["torch_rng"]):
        raise ValueError("Matched Torch RNG differs")
    if candidate["step"] != control["step"] or candidate["step"] != candidate["config"]["steps"]:
        raise ValueError("Completed update count differs")
    if [(k, tuple(v.shape)) for k, v in candidate["model"].items()] != [(k, tuple(v.shape)) for k, v in control["model"].items()]:
        raise ValueError("Matched architecture differs")


def recompute(config, rows, replay_lengths, tokenizer):
    if config["grounded_rate"] != 0 or any(row["support"] for row in rows):
        raise ValueError("Audit covers closed-book empty-support data")
    qa_rng, replay_rng = random.Random(config["seed"]), random.Random(config["seed"])
    counts, trajectory = {}, hashlib.sha256()
    targets, rationale_targets = 0, 0
    for _ in range(config["steps"]):
        for _ in range(config["batch_size"]):
            index = qa_rng.randrange(len(rows))
            row = rows[index]
            counts[index] = counts.get(index, 0) + 1
            trajectory.update((row["id"] + "\n").encode())
            targets += len(tokenizer.encode(" " + row["answer"]).ids) + 1
            if config.get("rationale_task"):
                rationale_targets += len(tokenizer.encode(" " + row["rationale"].strip()).ids) + 1
        for _ in range(config["replay_batch_size"]):
            index = replay_rng.randrange(len(replay_lengths))
            replay_rng.randrange(replay_lengths[index] - config["seq_length"])
    coverage = {"sampled_qa_examples": sum(counts.values()), "unique_qa_examples": len(counts), "available_qa_examples": len(rows),
            "sampled_qa_answer_and_eos_targets": targets, "qa_identity_trajectory_sha256": trajectory.hexdigest(),
            "replay_targets": config["steps"] * config["replay_batch_size"] * config["seq_length"]}
    if config.get("rationale_task"):
        coverage["sampled_rationale_and_eos_targets"] = rationale_targets
    return coverage, qa_rng.getstate(), replay_rng.getstate()


def recompute_qa_replay(config, rows, tokenizer):
    rng = random.Random(config["seed"] + 1)
    counts, trajectory, targets = {}, hashlib.sha256(), 0
    for _ in range(config["steps"] * config["qa_replay_batch_size"]):
        index = rng.randrange(len(rows))
        counts[index] = counts.get(index, 0) + 1
        trajectory.update((rows[index]["id"] + "\n").encode())
        targets += len(tokenizer.encode(" " + rows[index]["answer"]).ids) + 1
    return {"sampled_examples": sum(counts.values()), "unique_examples": len(counts),
            "available_examples": len(rows), "answer_and_eos_targets": targets,
            "identity_trajectory_sha256": trajectory.hexdigest()}, rng.getstate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=Path("runs/commonsense-answer/checkpoint.pt"))
    parser.add_argument("--control", type=Path, default=Path("runs/commonsense-answer-control/checkpoint.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/commonsense-answer/training-audit.json"))
    parser.add_argument("--contrast", choices=("qa", "rationale", "answer_start"), default="qa")
    args = parser.parse_args()
    candidate, control = [torch.load(path, weights_only=True, map_location="cpu") for path in (args.candidate, args.control)]
    matched(candidate, control, args.contrast)
    config = candidate["config"]
    paths = {"qa_train": Path(config["data"]) / "train.jsonl", "qa_development": Path(config["data"]) / "development.jsonl",
             "initial_checkpoint": Path(config["init"]),
             **{name: Path(config["replay_data"]) / name for name in ("train.pt", "validation.pt", "tokenizer.json")}}
    if config.get("qa_replay_data"):
        paths["qa_validation"] = Path(config["data"]) / "validation.jsonl"
        paths.update({f"qa_replay_{split}": Path(config["qa_replay_data"]) / f"{split}.jsonl"
                      for split in ("train", "development", "validation")})
    for key, path in paths.items():
        if digest(path) != candidate["data_sha256"][key]:
            raise ValueError("Training input changed")
    tokenizer = Tokenizer.from_str(candidate["tokenizer_json"])
    lengths = [len(doc) for doc in torch.load(paths["train.pt"], weights_only=True) if len(doc) >= config["seq_length"] + 1]
    coverage, qa_rng, replay_rng = recompute(config, read_split(Path(config["data"]), "train"), lengths, tokenizer)
    if qa_rng != candidate["qa_rng"] or replay_rng != candidate["rng"]:
        raise ValueError("Independently recomputed sampling RNG differs")
    if config.get("qa_replay_data"):
        from .qa import normalized
        primary, retained = Path(config["data"]), Path(config["qa_replay_data"])
        old_rows = read_split(retained, "train")
        blocked = {normalized(row["question"]) for directory in (primary, retained)
                   for split in ("development", "validation") for row in read_split(directory, split)}
        if any(normalized(row["question"]) in blocked for row in read_split(primary, "train") + old_rows):
            raise ValueError("Primary or replay training leaks heldout questions")
        if any(row["support"] for row in old_rows):
            raise ValueError("QA replay is not closed-book")
        coverage["qa_replay"], state = recompute_qa_replay(config, old_rows, tokenizer)
        if state != candidate["qa_replay_rng"]:
            raise ValueError("Independently recomputed QA replay RNG differs")
    result = {"status": "passed", "contrast": args.contrast, "candidate_sha256": digest(args.candidate), "control_sha256": digest(args.control),
              "sampling": coverage, "matched_parameters": sum(v.numel() for v in load_core(args.candidate, torch.device("cpu")).parameters()),
              "matched_sampling_rng": True, "sampling_rng_independently_recomputed": True,
              "limitation": "Counts reconstructed from fixed sampler/RNG, not per-step IO tracing; QA/rationale controls have zero contrasted task gradient; answer_start control uses uniform CE; single seed"}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
