"""Check all prepared NQ records against pinned official source rows."""

import argparse
import hashlib
import json
from pathlib import Path

from .prepare_nq import HASHES, REVISION
from .qa import normalized
from .train_semantics import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/nq-open"))
    parser.add_argument("--source", type=Path, default=Path("data/benchmarks/nq-open"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import pyarrow.parquet as pq
    for name, expected in HASHES.items():
        if digest(args.source / name) != expected:
            raise ValueError("Source changed")
    metadata = json.loads((args.data / "metadata.json").read_text())
    if metadata["revision"] != REVISION:
        raise ValueError("Wrong source revision")
    sources = {s: pq.read_table(args.source / f"{s}.parquet").to_pylist() for s in ("train", "validation")}
    sets, ids, counts, hashes = {}, {}, {}, {}
    for split in ("train", "development", "validation"):
        path = args.data / f"{split}.jsonl"
        hashes[path.name] = digest(path)
        if hashes[path.name] != metadata["sha256"][path.name]:
            raise ValueError("Prepared split changed")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        sets[split], ids[split] = set(), set()
        for row in rows:
            source, index = row["id"].split(":")
            if source != ("validation" if split == "validation" else "train"):
                raise ValueError("Wrong source split")
            original = sources[source][int(index)]
            answers = list(dict.fromkeys(a.strip() for a in original["answer"]))
            code = hashlib.sha256(normalized(original["question"].strip()).encode()).hexdigest()
            expected = {"id": row["id"], "question": original["question"].strip(), "answer": answers[0],
                        "answers": answers, "support": "", "distractors": [], "source_id": code}
            if row != expected or row["id"] in ids[split]:
                raise ValueError("Reference/content/identity mismatch")
            if split != "validation" and (int(code[:8], 16) % 10 == 0) != (split == "development"):
                raise ValueError("Wrong development assignment")
            sets[split].add(code)
            ids[split].add(row["id"])
        counts[split] = len(rows)
    if counts != metadata["counts"] or len(ids["validation"]) != len(sources["validation"]):
        raise ValueError("Split coverage differs")
    for a, b in (("train", "development"), ("train", "validation"), ("development", "validation")):
        if sets[a] & sets[b]:
            raise ValueError("Question leakage")
    blocked, seen, kept = sets["validation"], set(), set()
    for i, row in enumerate(sources["train"]):
        code = hashlib.sha256(normalized(row["question"].strip()).encode()).hexdigest()
        if code not in blocked and code not in seen:
            kept.add(f"train:{i}")
        seen.add(code)
    if kept != ids["train"] | ids["development"]:
        raise ValueError("Training exclusion/deduplication differs")
    if any(len(sets[s]) != counts[s] for s in ("train", "development")):
        raise ValueError("Duplicate prepared training question")
    result = {"status": "passed", "counts": counts, "sha256": hashes,
              "all_references_preserved": True, "official_validation_complete": True,
              "question_split_overlap": 0,
              "limitation": "Integrity and question isolation only; no claim about truth, concept isolation or pretraining decontamination"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
