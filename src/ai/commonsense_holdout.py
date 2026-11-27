"""Create a HellaSwag diagnostic excluding previously evaluated source groups."""

import argparse
import json
from pathlib import Path
import random

from .benchmark_commonsense import REVISION, URL, clean
from .train_semantics import digest


def historical_ids(value):
    """Read report identities, never scores, for exclusion only."""
    found = set()
    if isinstance(value, dict):
        if value.get("dataset") in ("Rowan/hellaswag", "hellaswag", "HellaSwag") and isinstance(value.get("details"), list):
            found.update(int(row["ind"]) for row in value["details"])
        for child in value.values():
            if isinstance(child, (dict, list)):
                found.update(historical_ids(child))
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (dict, list)):
                found.update(historical_ids(child))
    return found


def select(rows, previous_ids, training_contexts, examples, seed):
    # Official `ind` is not globally unique across source families. Exclude
    # every matching row conservatively when older reports only store `ind`.
    all_ids = {int(row["ind"]) for row in rows}
    if previous_ids - all_ids:
        raise ValueError("Historical validation ID not in source")
    historical = [row for row in rows if int(row["ind"]) in previous_ids]
    old_sources = {row["source_id"] for row in historical}
    old_contexts = {clean(row["ctx"]) for row in historical} | training_contexts
    candidates = [row for row in rows if int(row["ind"]) not in previous_ids
                  and row["source_id"] not in old_sources and clean(row["ctx"]) not in old_contexts]
    random.Random(seed).shuffle(candidates)
    # One question per source group and exact context within the new sample.
    chosen, sources, contexts, identities = [], set(), set(), set()
    for row in candidates:
        context = clean(row["ctx"])
        if row["source_id"] in sources or context in contexts or int(row["ind"]) in identities:
            continue
        chosen.append({"ind": int(row["ind"]), "ctx": context,
                       "endings": [clean(end) for end in row["endings"]],
                       "label": int(row["label"]), "source_id": row["source_id"]})
        sources.add(row["source_id"])
        contexts.add(context)
        identities.add(int(row["ind"]))
        if len(chosen) == examples:
            break
    if examples < 1 or len(chosen) != examples:
        raise ValueError(f"Insufficient isolated source groups: {len(chosen)}/{examples}")
    return chosen, {"previous_ids": len(previous_ids), "previous_sources": len(old_sources),
                    "historical_rows": len(historical), "duplicate_ind_rows": len(rows) - len(all_ids),
                    "eligible_rows": len(candidates), "new_source_groups": len(sources)}


def prepare(args):
    import pyarrow.parquet as pq

    if args.output.exists() or args.output.with_suffix(".metadata.json").exists():
        raise ValueError("Use a fresh holdout output")
    previous, hashes = set(), {}
    for path in sorted(args.reports.rglob("*.json")):
        values = historical_ids(json.loads(path.read_text()))
        if values:
            previous.update(values)
            hashes[str(path)] = digest(path)
    for path in args.samples:
        previous.update(int(json.loads(line)["ind"]) for line in path.read_text().splitlines() if line.strip())
        hashes[str(path)] = digest(path)
    if not previous:
        raise ValueError("No historical evaluation identities found")
    contexts = set()
    for path in args.training:
        contexts.update(clean(json.loads(line)["ctx"]) for line in path.read_text().splitlines() if line.strip())
        hashes[str(path)] = digest(path)
    rows = pq.read_table(args.parquet).to_pylist()
    if any(row["split"] != "val" for row in rows):
        raise ValueError("Source must be official validation")
    chosen, counts = select(rows, previous, contexts, args.examples, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen))
    metadata = {"dataset": "Rowan/hellaswag", "split": "validation", "revision": REVISION,
                "url": URL, "source_sha256": digest(args.parquet), "sha256": digest(args.output),
                "sampling": "seeded shuffle after historical source/context exclusion; one row per source",
                "seed": args.seed, "examples": args.examples, "exclusions": counts,
                "exclusion_input_sha256": hashes, "excluded_validation_ids": sorted(previous),
                "limitation": "New evaluated source groups according to local report/sample history, not proof of global pretraining decontamination or untouched external labels"}
    args.output.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metadata.items() if k not in ("excluded_validation_ids", "exclusion_input_sha256")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("results"))
    parser.add_argument("--parquet", type=Path, default=Path("data/benchmarks/hellaswag-validation.parquet"))
    parser.add_argument("--samples", type=Path, nargs="+", default=[Path("data/benchmarks/hellaswag-shuffled-1024.jsonl"), Path("data/benchmarks/hellaswag-256.jsonl")])
    parser.add_argument("--training", type=Path, nargs="+", default=[Path("data/hellaswag-supervision-wide/train.jsonl"), Path("data/hellaswag-supervision-wide/development.jsonl"), Path("data/hellaswag-supervision/train.jsonl"), Path("data/hellaswag-supervision/development.jsonl")])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("Positive example count required")
    prepare(args)


if __name__ == "__main__":
    main()
