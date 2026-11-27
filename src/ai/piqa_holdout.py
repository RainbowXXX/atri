"""Reserve PIQA validation goals not present in local evaluation history."""

import argparse
from collections import Counter
import json
from itertools import chain
from pathlib import Path

from .benchmark_transfer import PIQA_REVISION, PIQA_URL
from .train_semantics import digest


def goal_key(text):
    return " ".join(text.casefold().split())


def select(rows, previous, excluded_goals):
    if previous - set(range(len(rows))):
        raise ValueError("Historical validation index outside source")
    excluded = {goal_key(rows[i]["goal"]) for i in previous} | excluded_goals
    counts = Counter(goal_key(r["goal"]) for r in rows)
    return [{"ind": i, "ctx": r["goal"].strip(), "endings": [r["sol1"].strip(), r["sol2"].strip()],
             "label": r["label"]} for i, r in enumerate(rows)
            if goal_key(r["goal"]) not in excluded and counts[goal_key(r["goal"])] == 1]


def historical_reports(value):
    found = []
    if isinstance(value, dict):
        if value.get("dataset") == "PIQA" and isinstance(value.get("details"), list):
            found.append(value)
        found.extend(chain.from_iterable(historical_reports(v) for v in value.values()
                                         if isinstance(v, (dict, list))))
    elif isinstance(value, list):
        found.extend(chain.from_iterable(historical_reports(v) for v in value
                                         if isinstance(v, (dict, list))))
    return found


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reports", type=Path, default=Path("results"))
    parser.add_argument("--parquet", type=Path, default=Path("data/benchmarks/piqa-validation.parquet"))
    parser.add_argument("--sample", type=Path, default=Path("data/benchmarks/piqa-shuffled-1024.jsonl"))
    parser.add_argument("--training", type=Path, nargs="+", default=[Path("data/piqa-supervision/train.jsonl"), Path("data/piqa-supervision/development.jsonl")])
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".metadata.json").exists():
        raise ValueError("Choose a new output")
    previous, hashes = set(), {}
    for path in sorted(args.reports.rglob("*.json")):
        value = json.loads(path.read_text())
        reports = historical_reports(value)
        if reports:
            hashes[str(path)] = digest(path)
        for report in reports:
            if report.get("split") != "validation":
                raise ValueError("PIQA history has ambiguous split")
            previous.update(row["ind"] for row in report["details"])
    previous.update(json.loads(line)["ind"] for line in args.sample.read_text().splitlines())
    hashes[str(args.sample)] = digest(args.sample)
    excluded = set()
    for path in args.training:
        excluded.update(goal_key(json.loads(line)["ctx"]) for line in path.read_text().splitlines())
        hashes[str(path)] = digest(path)
    rows = pq.read_table(args.parquet).to_pylist()
    chosen = select(rows, previous, excluded)
    if not chosen:
        raise ValueError("No locally unscored unique goals remain")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in chosen))
    output_hash = digest(args.output)
    metadata = {"dataset": "PIQA", "repository": "baber/piqa", "split": "validation",
                "revision": PIQA_REVISION, "url": PIQA_URL,
                "source_sha256": digest(args.parquet), "sha256": output_hash,
                "training_labels_used": False,
                "examples": len(chosen), "excluded_validation_ids": sorted(previous),
                "exclusion_input_sha256": hashes, "sampling": "all remaining normalized unique goals in source order",
                "limitation": "Local top-level PIQA report and named sample history only; no global pretraining decontamination claim"}
    args.output.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"examples": len(chosen), "historical_ids": len(previous), "sha256": metadata["sha256"]}))


if __name__ == "__main__":
    main()
