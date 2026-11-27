"""Verify HellaSwag report provenance and independently reload sampled scores."""

import argparse
import json
from pathlib import Path

import torch

from .benchmark_commonsense import scores
from .generate import load_core
from .train_semantics import digest, read_rows


def validate_report(report, rows, data_hash, checkpoint_hash):
    if report["data_sha256"] != data_hash or report["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError("Report input hashes differ")
    if report["context_mode"] not in ("original", "blank", "shuffled"):
        raise ValueError("Unknown context mode")
    if report["examples"] != len(rows) or len(report["details"]) != len(rows):
        raise ValueError("Report count differs")
    if [(r["ind"], r["label"]) for r in rows] != [(r["ind"], r["label"]) for r in report["details"]]:
        raise ValueError("Report identities differ")
    for key, metric in (("prediction", "accuracy"), ("byte_normalized_prediction", "accuracy_byte_normalized"),
                        ("token_normalized_prediction", "accuracy_token_normalized")):
        actual = sum(row[key] == row["label"] for row in report["details"]) / len(rows)
        if abs(actual - report[metric]) > 1e-12:
            raise ValueError("Report accuracy differs")


@torch.no_grad()
def audit(args):
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = read_rows(args.data)
    checks = {}
    model, loaded = None, None
    for path in sorted(args.reports.glob("*.json")):
        report = json.loads(path.read_text())
        if report.get("dataset") != "Rowan/hellaswag" or "details" not in report:
            continue
        checkpoint = Path(report["checkpoint"])
        validate_report(report, rows, digest(args.data), digest(checkpoint))
        if loaded != checkpoint:
            model = load_core(checkpoint, device)
            loaded = checkpoint
        mode = report["context_mode"]
        # Spread reload checks across the full sample, retaining original
        # neighbours for shuffled context rather than shuffling a subset.
        indices = sorted({i * (len(rows) - 1) // max(1, args.examples - 1)
                          for i in range(min(args.examples, len(rows)))})
        delta = 0.
        for i in indices:
            row, expected = rows[i], report["details"][i]
            context = "\n" if mode == "blank" else rows[(i + 1) % len(rows)]["ctx"] if mode == "shuffled" else row["ctx"]
            values = [scores(model, context, ending, device, model.text_tokenizer) for ending in row["endings"]]
            difference = (torch.tensor(values) - torch.tensor(expected["scores"])).abs().max().item()
            predictions = {"prediction": max(range(4), key=lambda j: values[j][0]),
                           "byte_normalized_prediction": max(range(4), key=lambda j: values[j][1]),
                           "token_normalized_prediction": max(range(4), key=lambda j: values[j][0] / len(model.text_tokenizer.encode(" " + row["endings"][j]).ids))}
            if difference > 1e-5 or any(expected[k] != v for k, v in predictions.items()):
                raise ValueError(f"Reload scores/predictions differ: {path}/{i}")
            delta = max(delta, difference)
        checks[str(path)] = {"report_sha256": digest(path), "checkpoint_sha256": digest(checkpoint),
                             "indices": indices, "max_score_delta": delta, "predictions_identical": True}
    if not checks:
        raise ValueError("No evaluation reports found")
    result = {"status": "passed", "data_sha256": digest(args.data), "checks": checks,
              "limitation": "All report identities/accuracies/hashes checked; only a spread subset of numerical scores independently reloaded"}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=16)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("Positive reload count required")
    audit(args)


if __name__ == "__main__":
    main()
