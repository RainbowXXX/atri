"""Compare identical evaluated commonsense questions by paired correctness."""

import argparse
import json
import math
from pathlib import Path

from .train_semantics import digest


def compare(candidate, reference):
    def fingerprint(report):
        return report.get("data_sha256") or report.get("sampling_metadata", {}).get("sha256")
    if not fingerprint(candidate) or fingerprint(candidate) != fingerprint(reference):
        raise ValueError("Commonsense data fingerprints differ")
    if candidate["dataset"] != reference["dataset"] or candidate.get("context_mode") != reference.get("context_mode"):
        raise ValueError("Commonsense dataset/context protocol differs")
    repeated = any(len({r["ind"] for r in report["details"]}) != len(report["details"])
                   for report in (candidate, reference))
    if repeated and [(r["ind"], r["label"]) for r in candidate["details"]] != [(r["ind"], r["label"]) for r in reference["details"]]:
        raise ValueError("Repeated question identifiers require identical evaluated row order")
    def index(report):
        result = {}
        for position, row in enumerate(report["details"]):
            key = (position, row["ind"]) if repeated else row["ind"]
            result[key] = row
        return result
    a, b = index(candidate), index(reference)
    if not a or a.keys() != b.keys() or any(a[k]["label"] != b[k]["label"] for k in a):
        raise ValueError("Commonsense question identities or labels differ")
    results = {}
    for field in ("prediction", "token_normalized_prediction", "byte_normalized_prediction", "pmi_prediction"):
        if not all(field in r for r in [*a.values(), *b.values()]): continue
        left = [a[k][field] == a[k]["label"] for k in a]
        right = [b[k][field] == b[k]["label"] for k in a]
        wins = sum(x and not y for x, y in zip(left, right, strict=True))
        losses = sum(y and not x for x, y in zip(left, right, strict=True))
        n = wins + losses
        p = min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n)
        results[field] = {"examples": len(a), "candidate_accuracy": sum(left) / len(a),
                          "reference_accuracy": sum(right) / len(a), "repairs": wins,
                          "regressions": losses, "paired_exact_p": p}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidate, reference = (json.loads(p.read_text()) for p in (args.candidate, args.reference))
    report = {"measurements": compare(candidate, reference),
              "candidate_report_sha256": digest(args.candidate), "reference_report_sha256": digest(args.reference),
              "limitation": "Exploratory paired test; no multiple-comparison correction or causal attribution without matched training controls. Repeated source identifiers are matched by identical evaluated row order and file hash, not treated as unique question IDs."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__": main()
