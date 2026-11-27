"""Summarize fixed-checkpoint SwiGLU replication without pooling repeated questions."""

import argparse
import json
from pathlib import Path

from .story_comparison import paired
from .train_semantics import digest


def summarize(directory, labels):
    reports, hashes = {}, {}
    data_hash = None
    for label in labels:
        checkpoint_hash = None
        for mode in ("original", "blank", "shuffled"):
            path = directory / f"{label}-{mode}.json"
            report = json.loads(path.read_text())
            if report["context_mode"] != mode or report["checkpoint_sha256"] != digest(Path(report["checkpoint"])):
                raise ValueError("Wrong checkpoint/context provenance")
            if data_hash is not None and report["data_sha256"] != data_hash:
                raise ValueError("Reports used different datasets")
            if checkpoint_hash is not None and checkpoint_hash != report["checkpoint_sha256"]:
                raise ValueError("Context modes used different checkpoints")
            data_hash, checkpoint_hash = report["data_sha256"], report["checkpoint_sha256"]
            reports[label, mode] = report
            hashes[path.name] = digest(path)
    scores = {label: {mode: reports[label, mode]["accuracy_token_normalized"]
                      for mode in ("original", "blank", "shuffled")} for label in labels}
    comparisons = {}
    key = "token_normalized_prediction"
    for seed in (42, 43):
        comparisons[f"seed{seed}/candidate_vs_control"] = paired(
            reports[f"candidate{seed}", "original"]["details"],
            reports[f"control{seed}", "original"]["details"], key)
    for label in labels:
        for mode in ("blank", "shuffled"):
            comparisons[f"{label}/original_vs_{mode}"] = paired(
                reports[label, "original"]["details"], reports[label, mode]["details"], key)
    return {"data_sha256": data_hash, "scores_token_normalized": scores, "paired": comparisons,
            "input_sha256": hashes, "independent_questions": len(reports[labels[0], "original"]["details"]),
            "limitation": "Same questions across seeds; no pooling of repeated predictions. Multiple descriptive comparisons; approximate paired intervals. Source isolation is local history only; no proof of pretraining decontamination or intelligence."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("results/ffn-holdout"))
    parser.add_argument("--output", type=Path, default=Path("results/ffn-holdout/comparison.json"))
    args = parser.parse_args()
    result = summarize(args.reports, ("base", "candidate42", "control42", "candidate43", "control43"))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
