"""Independently audit expanded-core sampling and reload commonsense scores."""

import argparse
import json
from pathlib import Path
import random

import torch

from .benchmark_commonsense import scores
from .benchmark_transfer import scoring_contexts
from .generate import load_core
from .train_semantics import continuation_scores, digest, encode_rows, read_rows


def document_counts(config):
    lengths = {}
    for source, key in (("primary", "data"), ("replay", "replay_data")):
        documents = torch.load(Path(config[key]) / "train.pt", weights_only=True)
        lengths[source] = [len(d) for d in documents if len(d) >= 2]
    rng = random.Random(config["seed"])
    counts = {"primary_documents": 0, "replay_documents": 0,
              "primary_targets": 0, "replay_targets": 0, "padded_targets": 0}
    for _ in range(config["steps"] * config["batch_size"]):
        source = "replay" if rng.random() < config["replay_fraction"] else "primary"
        targets = min(config["seq_length"], rng.choice(lengths[source]) - 1)
        counts[f"{source}_documents"] += 1
        counts[f"{source}_targets"] += targets
        counts["padded_targets"] += config["seq_length"] - targets
    return counts, rng.getstate()


def matched(candidate, control):
    exceptions = {"output", "ffn_width"}
    configs = [{k: v for k, v in c["config"].items() if k not in exceptions} for c in (candidate, control)]
    if configs[0] != configs[1] or candidate["data_sha256"] != control["data_sha256"]:
        raise ValueError("Matched training configuration/data differ")
    if candidate["document_counts"] != control["document_counts"] or candidate["rng"] != control["rng"]:
        raise ValueError("Matched sampling trajectory differs")
    if candidate.get("ffn_width", 0) != 1536 or control.get("ffn_width", 0) != 0:
        raise ValueError("Unexpected experimental architecture")
    return candidate["document_counts"]


@torch.no_grad()
def audit(args):
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints = {}
    for label in ("candidate", "control"):
        report = json.loads((args.reports / f"story-{label}-generation.json").read_text())
        path = Path(report["checkpoint"])
        saved = torch.load(path, weights_only=True, map_location="cpu")
        cfg = saved["config"]
        if saved["step"] != cfg["steps"] or saved["step"] != 8000:
            raise ValueError("Wrong completed training step")
        for corpus, prefix in ((Path(cfg["data"]), ""), (Path(cfg["replay_data"]), "replay/")):
            for name in ("train.pt", "validation.pt", "tokenizer.json"):
                if digest(corpus / name) != saved["data_sha256"][prefix + name]:
                    raise ValueError("Training data changed")
        if digest(Path(cfg["init"])) != saved["data_sha256"]["initial_checkpoint"]:
            raise ValueError("Initial checkpoint changed")
        counts, rng = document_counts(cfg)
        metrics = json.loads((path.parent / "metrics.json").read_text())
        if counts != saved["document_counts"] or counts != metrics["document_counts"] or rng != saved["rng"]:
            raise ValueError("Independent sampling count/RNG mismatch")
        if metrics["trained_tokens"] != counts["primary_targets"] + counts["replay_targets"]:
            raise ValueError("Reported target count differs")
        checkpoints[label] = saved
    counts = matched(checkpoints["candidate"], checkpoints["control"])
    checks = {}
    for label in ("base", "candidate", "control"):
        generation = json.loads((args.reports / f"story-{label}-generation.json").read_text())
        path = Path(generation["checkpoint"])
        model = load_core(path, device)
        before = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        checked, max_delta = 0, 0.
        for benchmark in ("piqa", "hellaswag"):
            data = Path(f"data/benchmarks/{benchmark}-shuffled-1024.jsonl")
            rows = read_rows(data)
            for mode in ("original", "blank"):
                report = json.loads((args.reports / f"story-{label}-{benchmark}-{mode}.json").read_text())
                if report["checkpoint_sha256"] != digest(path) or report["context_mode"] != mode:
                    raise ValueError("Score report checkpoint/mode differs")
                expected_hash = report["sampling_metadata"]["sha256"] if benchmark == "piqa" else report["data_sha256"]
                if expected_hash != digest(data):
                    raise ValueError("Score report dataset differs")
                if [(r["ind"], r["label"]) for r in rows] != [(r["ind"], r["label"]) for r in report["details"]]:
                    raise ValueError("Score report question identities differ")
                selected = rows[:args.reload_examples]
                if benchmark == "piqa":
                    encoded, _ = encode_rows(scoring_contexts(selected, mode), model.text_tokenizer, 1_000_000, 1_000_000)
                    actual = torch.cat([continuation_scores(model, encoded[i:i+4], device).cpu()
                                        for i in range(0, len(encoded), 4)])
                    expected = torch.tensor([r["token_scores"] for r in report["details"][:len(selected)]])
                    delta = (actual - expected).abs().max().item()
                    if delta > 1e-5 or not torch.equal(actual.argmax(-1), expected.argmax(-1)):
                        raise ValueError("PIQA reloaded scores/predictions differ")
                else:
                    delta = 0.
                    for row, expected in zip(selected, report["details"], strict=False):
                        context = row["ctx"] if mode == "original" else "\n"
                        values = [scores(model, context, end, device, model.text_tokenizer) for end in row["endings"]]
                        difference = (torch.tensor(values) - torch.tensor(expected["scores"])).abs().max().item()
                        delta = max(delta, difference)
                        total_prediction = max(range(4), key=lambda i: values[i][0])
                        token_prediction = max(range(4), key=lambda i: values[i][0] / len(model.text_tokenizer.encode(" " + row["endings"][i]).ids))
                        if difference > 1e-5 or total_prediction != expected["prediction"] or token_prediction != expected["token_normalized_prediction"]:
                            raise ValueError("HellaSwag reloaded scores/predictions differ")
                max_delta = max(max_delta, delta)
                checked += len(selected)
        if any(not torch.equal(v.cpu(), before[k]) for k, v in model.state_dict().items()):
            raise AssertionError("Reload evaluation changed core parameters")
        checks[label] = {"checkpoint_sha256": digest(path), "score_examples": checked,
                         "max_score_delta": max_delta, "predictions_identical": True, "parameters_unchanged": True}
    result = {"status": "passed", "matched_counts": counts, "sampling_rng_independently_recomputed": True,
              "reload_checks": checks,
              "limitation": "Subset commonsense score reload; full losses/generation audited separately. Extra FFN parameters/FLOPs; single seed; no proof of normal commonsense."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("results/feed-forward"))
    parser.add_argument("--output", type=Path, default=Path("results/feed-forward/training-score-audit.json"))
    parser.add_argument("--reload-examples", type=int, default=64)
    args = parser.parse_args()
    if args.reload_examples < 1:
        parser.error("Positive reload example count required")
    audit(args)


if __name__ == "__main__":
    main()
