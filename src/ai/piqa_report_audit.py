"""Verify PIQA report identities, summaries and independently reload scored batches."""

import argparse
import json
from pathlib import Path

import torch

from .benchmark_transfer import scoring_contexts
from .generate import load_core
from .train_semantics import continuation_scores, context_prior_scores, digest, encode_rows, read_rows


def validate(report, rows, data_hash, checkpoint_hash):
    if report["checkpoint_sha256"] != checkpoint_hash or report["sampling_metadata"]["sha256"] != data_hash:
        raise ValueError("Input hash mismatch")
    if report["context_mode"] not in ("original", "blank", "shuffled"):
        raise ValueError("Unknown context mode")
    if report["examples"] != len(rows) or [(r["ind"], r["label"]) for r in rows] != [(r["ind"], r["label"]) for r in report["details"]]:
        raise ValueError("PIQA row identities differ")
    for key, metric in (("prediction", "accuracy"), ("token_normalized_prediction", "accuracy_token_normalized"),
                        ("byte_normalized_prediction", "accuracy_byte_normalized"), ("pmi_prediction", "accuracy_pmi")):
        if abs(sum(r[key] == r["label"] for r in report["details"]) / len(rows) - report[metric]) > 1e-12:
            raise ValueError("PIQA summary differs")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=32)
    args = parser.parse_args()
    if args.output.exists() or args.examples < 1:
        raise ValueError("New output and positive examples required")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, checks = read_rows(args.data), {}
    model, loaded = None, None
    for path in sorted(args.reports.glob("*.json")):
        report = json.loads(path.read_text())
        if not isinstance(report, dict) or report.get("dataset") != "PIQA" or "details" not in report:
            continue
        checkpoint = Path(report["checkpoint"])
        validate(report, rows, digest(args.data), digest(checkpoint))
        if loaded != checkpoint:
            model, loaded = load_core(checkpoint, device), checkpoint
        batch_size = report.get("batch_size", 4)  # historical study used four
        encoded, _ = encode_rows(scoring_contexts(rows, report["context_mode"]), model.text_tokenizer, 1_000_000, 1_000_000)
        indices = sorted({i * (len(rows) - 1) // max(1, args.examples - 1) for i in range(min(args.examples, len(rows)))})
        starts = sorted({i // batch_size * batch_size for i in indices})
        blank = model.text_tokenizer.encode("\n").ids
        scores, priors = {}, {}
        for start in starts:
            batch = encoded[start:start + batch_size]
            scores[start] = continuation_scores(model, batch, device).cpu()
            priors[start] = context_prior_scores(model, batch, device, blank).cpu()
        delta = 0.
        for i in indices:
            start = i // batch_size * batch_size
            values, prior = scores[start][i % batch_size], priors[start][i % batch_size]
            expected = report["details"][i]
            d = max((values - torch.tensor(expected["token_scores"])).abs().max().item(),
                    (values - prior - torch.tensor(expected["pmi_scores"])).abs().max().item())
            totals = [v.item() * len(tokens) for v, tokens in zip(values, encoded[i][1], strict=True)]
            byte = [v / len((" " + text).encode()) for v, text in zip(totals, rows[i]["endings"], strict=True)]
            predicted = {"prediction": max(range(2), key=lambda j: totals[j]),
                         "token_normalized_prediction": values.argmax().item(),
                         "byte_normalized_prediction": max(range(2), key=lambda j: byte[j]),
                         "pmi_prediction": (values - prior).argmax().item()}
            if d > 1e-5 or any(expected[k] != v for k, v in predicted.items()):
                raise ValueError(f"PIQA reload differs: {path} / {i}")
            delta = max(delta, d)
        checks[str(path)] = {"report_sha256": digest(path), "indices": indices, "max_score_delta": delta}
    if not checks:
        raise ValueError("No PIQA reports")
    args.output.write_text(json.dumps({"status": "passed", "checks": checks,
                                      "limitation": "Full identities/summaries checked; numerical scores only sampled with original batching"}, indent=2) + "\n")
    print(f"PIQA audit passed: {len(checks)} reports", flush=True)


if __name__ == "__main__":
    main()
