"""Audit matched LSTM training and independently reconstruct all data samplers."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .fineweb import load_corpus
from .generate import load_core
from .multitask import TASKS, QA_TASKS, _key, _load_task, encode_choices, encode_task
from .train_semantics import digest


def compare(candidate, control):
    if candidate.get("task") != "balanced_multitask_lstm" or control.get("task") != "balanced_multitask_lstm":
        raise ValueError("Expected balanced multitask checkpoints")
    ca, co = candidate["config"], control["config"]
    ignored = {"output", "resume", "supervise_commonsense"}
    if ({k: v for k, v in ca.items() if k not in ignored} !=
            {k: v for k, v in co.items() if k not in ignored}):
        raise ValueError("Training configurations differ beyond the supervised task family")
    if ca["supervise_commonsense"] is not True or co["supervise_commonsense"] is not False:
        raise ValueError("Wrong candidate/control supervision flags")
    if candidate["data_sha256"] != control["data_sha256"]:
        raise ValueError("Input data hashes differ")
    if candidate["step"] != control["step"] or candidate["step"] != ca["steps"]:
        raise ValueError("Training step counts differ")
    if candidate["task_rng"] != control["task_rng"] or candidate["fineweb_rng"] != control["fineweb_rng"]:
        raise ValueError("Sample RNG states differ")
    if not torch.equal(candidate["torch_rng"], control["torch_rng"]):
        raise ValueError("Torch RNG states differ")
    cuda_a, cuda_b = candidate.get("cuda_rng"), control.get("cuda_rng")
    if (cuda_a is None) != (cuda_b is None) or (cuda_a is not None and
            (len(cuda_a) != len(cuda_b) or any(not torch.equal(a, b) for a, b in zip(cuda_a, cuda_b)))):
        raise ValueError("CUDA RNG states differ")
    if [(k, tuple(v.shape)) for k, v in candidate["model"].items()] != [
            (k, tuple(v.shape)) for k, v in control["model"].items()]:
        raise ValueError("Core architectures differ")


def reconstruct_sampling(config, sources, tokenizer, replay_data):
    limits = argparse.Namespace(max_question=config["max_question"], max_support=config["max_support"],
                                max_answer=config["max_answer"], piqa_context=config["piqa_context"],
                                piqa_target=config["piqa_target"], hellaswag_context=config["hellaswag_context"],
                                hellaswag_target=config["hellaswag_target"],
                                native_choice_format=config.get("native_choice_format", False))
    encoded, choice = {}, {}
    for task in QA_TASKS:
        encoded[task] = [encode_task(task, row, tokenizer, limits) for row in sources[task]["train"]]
    for task in ("piqa", "hellaswag"):
        choice[task] = [encode_choices(task, row, tokenizer, limits) for row in sources[task]["train"]]
    rngs = {task: random.Random(config["seed"] + i + 1) for i, task in enumerate(TASKS)}
    count, unique, targets, trajectories = {}, {}, {}, {}
    for task in TASKS:
        count[task], unique[task], targets[task] = 0, set(), 0
        trajectories[task] = hashlib.sha256()
    for step in range(config["steps"]):
        for task in TASKS:
            values = encoded[task] if task in QA_TASKS else choice[task]
            for _ in range(config["batch_per_task"]):
                index = rngs[task].randrange(len(values))
                count[task] += 1
                unique[task].add(index)
                targets[task] += sum(value != -100 for value in encoded[task][index][1]) if task in QA_TASKS else len(choice[task][index][1][choice[task][index][2]])
                row = sources[task]["train"][index]
                identity = row.get("id", row.get("ind"))
                trajectories[task].update(f"{task}\t{index}\t{identity}\n".encode())
    fine_train = load_corpus(replay_data, "train", config["max_data_bytes"])
    eligible = [doc for doc in fine_train if doc.numel() >= config["seq_length"] + 1]
    rng = random.Random(config["seed"])
    replay_trace = hashlib.sha256()
    for _ in range(config["steps"] * config["replay_batch_size"]):
        doc = rng.choice(eligible)
        start = rng.randrange(doc.numel() - config["seq_length"])
        replay_trace.update(hashlib.sha256(doc.numpy().tobytes()).hexdigest().encode() + f"\t{start}\n".encode())
    result = {task: {"sampled_examples": count[task], "unique_examples": len(unique[task]),
                     "available_examples": len(encoded[task] if task in QA_TASKS else choice[task]),
                     "target_tokens": targets[task], "trajectory_sha256": trajectories[task].hexdigest()}
              for task in TASKS}
    result["fineweb"] = {"sampled_windows": config["steps"] * config["replay_batch_size"],
                         "target_tokens": config["steps"] * config["replay_batch_size"] * config["seq_length"],
                         "trajectory_sha256": replay_trace.hexdigest()}
    return result, {task: value.getstate() for task, value in rngs.items()}, rng.getstate()


def audit(args):
    if args.output.exists():
        raise ValueError("Audit output already exists")
    candidate, control = [torch.load(path, map_location="cpu", weights_only=True)
                          for path in (args.candidate, args.control)]
    compare(candidate, control)
    config = candidate["config"]
    directories = {"nq": Path(config["nq_data"]), "commonsense": Path(config["commonsense_data"]),
                   "sciq": Path(config["sciq_data"]), "piqa": Path(config["piqa_data"]),
                   "hellaswag": Path(config["hellaswag_data"])}
    sources, expected_hashes, duplicates = {}, {"initial_checkpoint": digest(Path(config["init"]))}, {}
    for task, directory in directories.items():
        sources[task], duplicates[task] = _load_task(task, directory)
        splits = (("train", "development", "validation", "test") if task == "sciq" else
                  ("train", "development", "validation") if task in QA_TASKS else ("train", "development"))
        expected_hashes.update({f"{task}_{split}": digest(directory / f"{split}.jsonl") for split in splits})
    replay = Path(config["replay_data"])
    expected_hashes.update({f"fineweb_{name}": digest(replay / name)
                            for name in ("train.pt", "validation.pt", "tokenizer.json")})
    if expected_hashes != candidate["data_sha256"]:
        raise ValueError("Input hashes changed")
    heldout = {_key(task, row) for task in TASKS for split, rows in sources[task].items()
               if split != "train" for row in rows}
    train_keys = {_key(task, row) for task in TASKS for row in sources[task]["train"]}
    if heldout & train_keys:
        raise ValueError("Cross-task train/heldout prompt overlap")
    tokenizer = Tokenizer.from_file(str(replay / "tokenizer.json"))
    for task in ("piqa", "hellaswag"):
        limit = config[f"{task}_target"]
        prefix = " "
        sources[task]["train"] = [row for row in sources[task]["train"]
                                  if all(0 < len(tokenizer.encode(prefix + ending).ids) <= limit for ending in row["endings"])]
        sources[task]["development"] = [row for row in sources[task]["development"]
                                         if all(0 < len(tokenizer.encode(prefix + ending).ids) <= limit for ending in row["endings"])]
    coverage, task_rng, fineweb_rng = reconstruct_sampling(config, sources, tokenizer, replay)
    if task_rng != candidate["task_rng"] or fineweb_rng != candidate["fineweb_rng"]:
        raise ValueError("Independent sampling RNG reconstruction differs")
    if candidate["supervised_tasks"] != {"base": list(QA_TASKS), "auxiliary": ["piqa", "hellaswag"]}:
        raise ValueError("Supervision declaration differs")
    count = sum(p.numel() for p in load_core(args.candidate, torch.device("cpu")).parameters())
    result = {"status": "passed", "candidate_sha256": digest(args.candidate), "control_sha256": digest(args.control),
              "matched_parameters": count, "matched_sampling_rng": True,
              "sampling_trajectory_independently_recomputed": True, "coverage": coverage,
              "heldout_prompt_overlap": 0, "filtered_duplicate_prompts": duplicates,
              "limitations": ["Single seed", "Exact prompt/source split checks do not prove semantic or FineWeb decontamination",
                              "Auxiliary tasks change gradient content and work; not equal effective gradient work",
                              "PIQA/HellaSwag are training signals; full validation and grouped development are reported separately"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args)


if __name__ == "__main__":
    main()
