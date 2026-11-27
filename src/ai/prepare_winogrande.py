"""Prepare group-isolated opposite-answer WinoGrande single-word pairs."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from .train_semantics import digest


REVISION = "01e74176c63542e6b0bcb004dcdea22d94fb67b5"
SOURCE_HASHES = {"train": "5d8c38ad12b9a6c88f79b6e00aaf0f40781f93d4f94816f6cff2b67625d67399",
                 "validation": "f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1",
                 "test": "100885ec03a67f318d50f8a485cb7e55c9ed88fcefbc565c2907fc98de7f8444"}


def normalized(text):
    return " ".join(text.casefold().split())


def hash_value(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def canonical(row, index, with_label=True):
    sentence = normalized(row["sentence"])
    options = sorted([normalized(row["option1"]), normalized(row["option2"])])
    if sentence.count("_") != 1 or len(set(options)) != 2 or not all(options):
        raise ValueError("Expected a single WinoGrande blank and two different options")
    record = {"ind": index, "sentence": sentence, "endings": options}
    if with_label:
        if row["answer"] not in {"1", "2"}:
            raise ValueError("Expected labeled train/validation rows")
        record["label"] = options.index(normalized(row["option" + row["answer"]]))
    return record


def signatures(row):
    tokens = row["sentence"].split()
    # Context identity is intentionally independent of the answer label.
    return [hash_value([row["endings"], i, tokens[:i] + ["<CHANGE>"] + tokens[i + 1:]])
            for i in range(len(tokens))]


def components_and_pairs(rows):
    """Connect all one-word neighbors regardless of label, then match opposite labels.

    Greedy disjoint matching ensures each raw row is used at most once. Pair
    selection uses labels; component identity and split decisions do not.
    """
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        for signature in signatures(row):
            groups[signature].append(i)
    candidates = set()
    for members in groups.values():
        for i in members[1:]:
            parent[root(i)] = root(members[0])
        for j, a in enumerate(members):
            for b in members[j + 1:]:
                if rows[a]["sentence"] != rows[b]["sentence"] and rows[a]["label"] != rows[b]["label"]:
                    candidates.add((a, b))
    components = defaultdict(list)
    for i in range(len(rows)):
        components[root(i)].append(i)
    identities = {r: hash_value(sorted([[rows[i]["sentence"], rows[i]["endings"]] for i in members]))
                  for r, members in components.items()}
    used, pairs = set(), []
    for a, b in sorted(candidates):
        if a in used or b in used:
            continue
        used.update((a, b))
        pairs.append((a, b, identities[root(a)]))
    return components, pairs


def prompt_record(row, source_id, pair_id=None):
    return {"ind": row["ind"], "ctx": f"Sentence: {row['sentence']}\nQuestion: What does _ refer to?\nAnswer:",
            "endings": row["endings"], "label": row["label"], "source_id": source_id,
            "pair_id": pair_id}


def prepare_rows(raw_train, guard_rows, seed=42):
    training = [canonical(row, f"train:{i}") for i, row in enumerate(raw_train)]
    # Remove exact duplicate identities and contradictory duplicate labels.
    identities = defaultdict(list)
    for row in training:
        identities[(row["sentence"], tuple(row["endings"]))].append(row)
    clean = [group[0] for group in identities.values() if len({r["label"] for r in group}) == 1]
    guard = set()
    for i, row in enumerate(guard_rows):
        guard.update(signatures(canonical(row, i, with_label=False)))
    components, pairs = components_and_pairs(clean)
    excluded = set()
    for members in components.values():
        if any(guard.intersection(signatures(clean[i])) for i in members):
            excluded.update(members)
    splits = {"train": [], "development": []}
    for a, b, source in pairs:
        if a in excluded or b in excluded:
            continue
        pair_id = hash_value([clean[a]["ind"], clean[b]["ind"], source])
        name = "development" if int(source[:8], 16) % 10 == 0 else "train"
        splits[name].append([prompt_record(clean[i], source, pair_id) for i in (a, b)])
    rng = random.Random(seed)
    for name in splits:
        rng.shuffle(splits[name])
        splits[name] = [row for pair in splits[name] for row in pair]
    return splits, {"raw_train_rows": len(training), "deduplicated_consistent_rows": len(clean),
                    "excluded_guard_neighbor_component_rows": len(excluded),
                    "candidate_disjoint_pairs_before_guard": len(pairs),
                    "component_count_before_guard": len(components)}


def prepare(args):
    import pyarrow.parquet as pq

    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("New output directory required")
    paths = {split: args.source_dir / f"winogrande-{split}.parquet" for split in SOURCE_HASHES}
    for split, path in paths.items():
        if digest(path) != SOURCE_HASHES[split]:
            raise ValueError(f"Expected pinned official WinoGrande {split} Parquet")
    # Official validation and test labels are never read in training preparation.
    columns = ["sentence", "option1", "option2"]
    guard = [r for split in ("validation", "test") for r in pq.read_table(paths[split], columns=columns).to_pylist()]
    splits, stats = prepare_rows(pq.read_table(paths["train"]).to_pylist(), guard, args.seed)
    if not all(splits.values()):
        raise ValueError("Need nonempty grouped train and development pairs")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"dataset": "allenai/winogrande", "config": "winogrande_xl", "revision": REVISION,
              "supervision_split": "train", "seed": args.seed, "statistics": stats,
              "counts": {name: len(rows) for name, rows in splits.items()},
              "group_split": "Connected single-word-context neighbors with same canonical options, independent of labels; component hashmod10 -> development",
              "guard": "Remove whole training neighbor components sharing any one-word skeleton with official validation/test; labels not read",
              "validation_or_test_labels_read": False, "source_sha256": SOURCE_HASHES,
              "sha256": {f"{name}.jsonl": digest(args.output / f"{name}.jsonl") for name in splits},
              "limitation": "Single-word twin subset, QA referent protocol differs from standard cloze scoring; no full FineWeb decontamination"}
    (args.output / "metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    prepare(parser.parse_args())


if __name__ == "__main__": main()
