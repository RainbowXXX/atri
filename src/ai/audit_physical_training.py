"""Verify paired core-training provenance, sampled trajectories and saved scores."""

import argparse
import json
from pathlib import Path

import torch

from .compare_commonsense import compare
from .generate import load_core
from .train_semantics import continuation_scores, digest, encode_rows, read_rows


def matched_training(supervised, replay):
    for key in ("sampled_task_indices_sha256", "sampled_replay_tokens_sha256", "unique_training_examples_sampled",
                "task_examples_sampled", "replay_tokens_sampled", "data_sha256", "initial"):
        if supervised[key] != replay[key]:
            raise ValueError(f"Training mismatch: {key}")
    exceptions = {"output", "ranking_weight", "correct_lm_weight"}
    configs = [{k: v for k, v in r["config"].items() if k not in exceptions} for r in (supervised, replay)]
    if configs[0] != configs[1]: raise ValueError("Training configurations differ")
    a, b = supervised["config"], replay["config"]
    if a["ranking_weight"] <= 0 or b["ranking_weight"] != 0 or b["correct_lm_weight"] != 0:
        raise ValueError("Expected supervised arm and zero-supervision-gradient control")
    return {"seed": a["seed"], "steps": a["steps"], "task_trace": supervised["sampled_task_indices_sha256"],
            "replay_trace": supervised["sampled_replay_tokens_sha256"],
            "unique_training_examples": supervised["unique_training_examples_sampled"],
            "task_examples_sampled": supervised["task_examples_sampled"],
            "replay_tokens_sampled": supervised["replay_tokens_sampled"]}


@torch.no_grad()
def audit(args):
    if args.output.exists(): raise ValueError("New audit output required")
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dirs = {"supervised": args.supervised_dir, "replay": args.replay_dir}
    metrics = {name: json.loads((path / "metrics.json").read_text()) for name, path in dirs.items()}
    matched = matched_training(metrics["supervised"], metrics["replay"])
    rows = read_rows(args.data)
    checks, originals, blanks = [], {}, {}
    for arm, directory in dirs.items():
        m = metrics[arm]; config = m["config"]
        sources = {"initial_checkpoint": Path(config["init"]),
                   "supervision_train": Path(config["data"]) / "train.jsonl",
                   "supervision_development": Path(config["data"]) / "development.jsonl",
                   **{n: Path(config["replay_data"]) / n for n in ("train.pt", "validation.pt", "tokenizer.json")}}
        for name, path in sources.items():
            if digest(path) != m["data_sha256"][name]: raise ValueError(f"Source changed: {name}")
        checkpoint_path = directory / "checkpoint.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["step"] != config["steps"]: raise ValueError("Saved training step differs")
        model = load_core(checkpoint_path, device)
        before = {n: v.clone() for n, v in model.state_dict().items()}
        reports = {"original": json.loads(getattr(args, f"{arm}_report").read_text()),
                   "blank": json.loads(getattr(args, f"{arm}_blank").read_text())}
        max_delta, checked = 0., 0
        for mode, report in reports.items():
            if (report["checkpoint_sha256"] != digest(checkpoint_path) or report["context_mode"] != mode
                    or report["sampling_metadata"]["sha256"] != digest(args.data)):
                raise ValueError("Evaluation provenance differs")
            if len(report["details"]) != len(rows): raise ValueError("Evaluation row count differs")
            if [(d["ind"], d["label"]) for d in report["details"]] != [(r["ind"], r["label"]) for r in rows]:
                raise ValueError("Evaluation row identities differ")
            selected = [{**r, "ctx": "\n"} if mode == "blank" else r for r in rows[:args.reload_examples]]
            tokens, _ = encode_rows(selected, model.text_tokenizer, 1_000_000, 1_000_000)
            values = torch.cat([continuation_scores(model, tokens[i:i + args.batch_size], device).cpu()
                                for i in range(0, len(tokens), args.batch_size)])
            expected = torch.tensor([d["token_scores"] for d in report["details"][:len(tokens)]])
            delta = (values - expected).abs().max().item()
            if delta > 1e-5 or not torch.equal(values.argmax(-1), expected.argmax(-1)):
                raise ValueError("Reloaded scores or predictions differ")
            max_delta = max(max_delta, delta); checked += len(tokens)
        if not all(torch.equal(before[n], v) for n, v in model.state_dict().items()):
            raise AssertionError("Inference changed model")
        originals[arm], blanks[arm] = reports["original"], reports["blank"]
        checks.append({"arm": arm, "checkpoint_sha256": digest(checkpoint_path), "reload_scores": checked,
                       "max_token_score_delta": max_delta, "predictions_identical": True, "parameters_unchanged": True})
    checkpoint_a, checkpoint_b = [torch.load(dirs[a] / "checkpoint.pt", map_location="cpu", weights_only=True)
                                  for a in ("supervised", "replay")]
    if checkpoint_a["rng"] != checkpoint_b["rng"] or not torch.equal(checkpoint_a["torch_rng"], checkpoint_b["torch_rng"]):
        raise ValueError("Final replay/CPU RNG differs")
    result = {"matched_training": matched, "sources_match_recorded_hashes": True, "final_replay_and_cpu_rng_match": True,
              "reload_checks": checks, "original_paired": compare(originals["supervised"], originals["replay"]),
              "blank_paired": compare(blanks["supervised"], blanks["replay"]),
              "limitation": "Sampling and computation paths matched, no hardware FLOP profiling. Previously inspected validation; uncorrected exploratory paired tests."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ("supervised", "replay"):
        for suffix in ("dir", "report", "blank"):
            parser.add_argument(f"--{arm}-{suffix}", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/benchmarks/piqa-shuffled-1024.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reload-examples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if min(args.reload_examples, args.batch_size) < 1: parser.error("Positive reload/batch sizes required")
    audit(args)


if __name__ == "__main__": main()
