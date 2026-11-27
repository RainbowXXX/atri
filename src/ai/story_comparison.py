"""Paired analysis of fixed story-curriculum evaluation reports."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def paired(candidate, control, key):
    if len(candidate) != len(control) or not candidate:
        raise ValueError("Paired reports must have the same nonempty rows")
    differences = []
    for a, b in zip(candidate, control, strict=True):
        if (a["ind"], a["label"]) != (b["ind"], b["label"]):
            raise ValueError("Paired report IDs/labels differ")
        differences.append(int(a[key] == a["label"]) - int(b[key] == b["label"]))
    n = len(differences)
    wins, losses = differences.count(1), differences.count(-1)
    delta = sum(differences) / n
    se = math.sqrt(sum((d - delta) ** 2 for d in differences) / (n - 1) / n) if n > 1 else 0
    discordant = wins + losses
    p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2 ** discordant)
    return {"examples": n, "wins": wins, "losses": losses, "accuracy_difference": delta,
            "paired_normal_95ci": [delta - 1.96 * se, delta + 1.96 * se], "mcnemar_exact_p": p}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/story-comparison.json"))
    args = parser.parse_args()
    inputs, hashes = {}, {}
    for label in ("base", "candidate", "control"):
        for suffix in ("loss-stories", "loss-fineweb", "piqa-original", "piqa-blank", "piqa-shuffled",
                       "hellaswag-original", "hellaswag-blank", "generation"):
            name = f"story-{label}-{suffix}.json"
            path = args.directory / name
            inputs[label, suffix] = json.loads(path.read_text())
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    scores = {label: {suffix: {key: value for key, value in inputs[label, suffix].items()
                              if key.startswith("accuracy") or key in ("token_loss", "checkpoint_sha256")}
                      for suffix in ("loss-stories", "loss-fineweb", "piqa-original", "piqa-blank",
                                     "piqa-shuffled", "hellaswag-original", "hellaswag-blank")}
              for label in ("base", "candidate", "control")}
    comparisons = {}
    for suffix in ("piqa-original", "hellaswag-original"):
        a = inputs["candidate", suffix]["details"]
        b = inputs["control", suffix]["details"]
        comparisons[f"candidate_vs_control/{suffix}"] = {
            key: paired(a, b, key) for key in ("prediction", "byte_normalized_prediction", "token_normalized_prediction")}
    for label in ("base", "candidate", "control"):
        for benchmark, modes in (("piqa", ("blank", "shuffled")), ("hellaswag", ("blank",))):
            for mode in modes:
                comparisons[f"{label}/{benchmark}/original_vs_{mode}"] = {
                    key: paired(inputs[label, f"{benchmark}-original"]["details"],
                                inputs[label, f"{benchmark}-{mode}"]["details"], key)
                    for key in ("prediction", "byte_normalized_prediction", "token_normalized_prediction")}
    result = {"scores": scores, "paired": comparisons, "input_sha256": hashes,
              "limitation": "Single training seed; paired intervals are approximate; multiple descriptive comparisons, no multiplicity correction; no proof of intelligence"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    main()
