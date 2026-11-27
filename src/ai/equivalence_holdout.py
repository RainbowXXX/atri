"""Evaluate frozen QQP thresholds on question-disjoint unused official dev pairs."""

import argparse
import json
from pathlib import Path
import random

import torch

from .equivalence_query import archive_rows, identity, encode, pair_scores, load_scope_query
from .semantic_observer import device_for
from .train_semantics import digest


def reserve(rows, used, count, seed):
    blocked = {identity(r[k]) for r in used for k in ("question1", "question2")}
    seen, eligible = set(), []
    for r in rows:
        keys = tuple(sorted(identity(r[k]) for k in ("question1", "question2")))
        if any(k in blocked for k in keys) or keys in seen:
            continue
        seen.add(keys); eligible.append(r)
    if count > len(eligible):
        raise ValueError("Not enough question-disjoint reserved pairs")
    return random.Random(seed).sample(eligible, count), len(eligible)


def metrics(labels, predictions):
    tp = sum(a and b for a, b in zip(labels, predictions, strict=True))
    fp = sum(not a and b for a, b in zip(labels, predictions, strict=True))
    fn = sum(a and not b for a, b in zip(labels, predictions, strict=True))
    return {"accuracy": sum(a == b for a, b in zip(labels, predictions, strict=True)) / len(labels),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn), "tp": tp, "fp": fp, "fn": fn}


@torch.no_grad()
def evaluate(args):
    if args.output.exists():
        raise ValueError("New output report required")
    torch.set_num_threads(2)
    metadata = json.loads((args.data / "metadata.json").read_text())
    if digest(args.archive) != metadata["archive_sha256"]:
        raise ValueError("QQP archive differs")
    used = []
    for split in ("train", "development"):
        path = args.data / f"{split}.jsonl"
        if digest(path) != metadata["sha256"][split]:
            raise ValueError("Used QQP split differs")
        used.extend(json.loads(line) for line in path.read_text().splitlines())
    rows, eligible = reserve(archive_rows(args.archive, "dev"), used, args.pairs, args.seed)
    calibration = json.loads(args.calibration.read_text())
    if calibration["development_sha256"] != metadata["sha256"]["development"]:
        raise ValueError("Threshold selection data differs")
    labels = [bool(r["label"]) for r in rows]
    results = []
    reference = None
    for selected in calibration["results"]:
        path = args.baseline if selected["name"] == "original" else args.runs / f"equivalence-query-seed{selected['name']}" / "checkpoint.pt"
        if digest(path) != selected["checkpoint_sha256"]:
            raise ValueError("Model differs from fixed threshold calibration")
        model, tokenizer, checkpoint = load_scope_query(path, device_for(args.device))
        if selected["name"] != "original":
            for split in ("train", "development"):
                if checkpoint["hashes"][split] != metadata["sha256"][split]:
                    raise ValueError("Model training provenance differs")
        before = {n: v.clone() for n, v in model.state_dict().items()}
        pairs = encode(rows, tokenizer, checkpoint["limits"]["max_question"])
        scores = torch.cat([pair_scores(model, pairs[i:i + args.batch]) for i in range(0, len(pairs), args.batch)]).cpu().tolist()
        threshold = selected["same_development_calibration"]["threshold"]
        predictions = [s >= threshold for s in scores]
        if reference is None: reference = predictions
        correct_reference = [a == b for a, b in zip(labels, reference, strict=True)]
        correct_model = [a == b for a, b in zip(labels, predictions, strict=True)]
        assert all(torch.equal(before[n], v) for n, v in model.state_dict().items())
        results.append({"name": selected["name"], "checkpoint_sha256": digest(path),
                        "fixed_threshold": threshold, "metrics": metrics(labels, predictions),
                        "repairs_vs_baseline": sum(not a and b for a, b in zip(correct_reference, correct_model)),
                        "regressions_vs_baseline": sum(a and not b for a, b in zip(correct_reference, correct_model)),
                        "records": [{"id": r["id"], "label": r["label"], "score": score, "prediction": int(pred)}
                                    for r, score, pred in zip(rows, scores, predictions, strict=True)]})
        print(json.dumps({k: v for k, v in results[-1].items() if k != "records"}), flush=True)
    report = {"examples": len(rows), "eligible_pairs": eligible, "positive_pairs": sum(labels),
              "seed": args.seed, "archive_sha256": digest(args.archive),
              "threshold_calibration_sha256": digest(args.calibration),
              "question_disjoint_from_used_train_and_development": True,
              "parameters_unchanged": True, "thresholds_not_selected_on_holdout": True,
              "selected_pair_ids": [r["id"] for r in rows], "results": results,
              "limitation": "Unused official QQP dev rows, not official test or SciQ transfer. Question text disjointness does not remove semantic duplicates; pairs may share questions within this holdout."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("runs/token-query-seed42/checkpoint.pt"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if min(args.pairs, args.batch) < 1: parser.error("Positive sizes required")
    evaluate(args)


if __name__ == "__main__": main()
