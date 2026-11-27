"""Paired termination/repetition analysis of document curriculum reports."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from .story_comparison import paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("results/document-curriculum"))
    args = parser.parse_args()
    narratives, prefixes, hashes = {}, {}, {}
    for label in ("base", "candidate", "control"):
        for kind, collection in (("narrative", narratives), ("prefix", prefixes)):
            path = args.reports / f"{kind}-{label}.json"
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            collection[label] = json.loads(path.read_text())
    comparisons = {}
    for left, right in (("candidate", "control"), ("candidate", "base"), ("control", "base")):
        a, b = narratives[left], narratives[right]
        for key in ("validation_sha256", "prefix_tokens", "max_new_tokens", "seed", "examples"):
            if a[key] != b[key]:
                raise ValueError("Narrative configurations differ")
        if [(d["validation_document"], d["prefix"]) for d in a["details"]] != [(d["validation_document"], d["prefix"]) for d in b["details"]]:
            raise ValueError("Narrative prompt trajectories differ")
        binary = lambda report: [{"ind": d["validation_document"], "label": True,
                                  "prediction": d["ended_with_eos"]} for d in report["details"]]
        differences = [x["repeated_fourgram_fraction"] - y["repeated_fourgram_fraction"]
                       for x, y in zip(a["details"], b["details"], strict=True)]
        n = len(differences)
        mean = sum(differences) / n
        se = math.sqrt(sum((d - mean) ** 2 for d in differences) / (n - 1) / n) if n > 1 else 0
        comparisons[f"{left}_vs_{right}"] = {"ended_with_eos": paired(binary(a), binary(b), "prediction"),
                                             "mean_repetition_difference": mean,
                                             "repetition_paired_normal_95ci": [mean - 1.96 * se, mean + 1.96 * se]}
    result = {"prefix_losses": {label: report["corpora"] for label, report in prefixes.items()},
              "narrative": {label: {k: v for k, v in report.items() if k != "details"} for label, report in narratives.items()},
              "paired": comparisons, "input_sha256": hashes,
              "limitation": "Single training seed, 64 prompts; termination is not correctness, and shorter output changes repetition opportunities; uncorrected descriptive comparisons"}
    output = args.reports / "diagnostic-comparison.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(comparisons, indent=2), flush=True)


if __name__ == "__main__":
    main()
