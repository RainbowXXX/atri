"""Audit matched document trajectories and independently reload diagnostics."""

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile

import torch

from . import document_evaluation, narrative_generation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("results/document-curriculum"))
    parser.add_argument("--output", type=Path, default=Path("results/document-curriculum/audit.json"))
    args = parser.parse_args()
    checkpoints, diagnostics = {}, {}
    for label in ("candidate", "control"):
        prefix = json.loads((args.reports / f"prefix-{label}.json").read_text())
        path = Path(prefix["checkpoint"])
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        cfg = checkpoint["config"]
        for corpus, key in ((Path(cfg["data"]), ""), (Path(cfg["replay_data"]), "replay/")):
            for name in ("train.pt", "validation.pt", "tokenizer.json"):
                if hashlib.sha256((corpus / name).read_bytes()).hexdigest() != checkpoint["data_sha256"][key + name]:
                    raise ValueError("Training corpus changed")
        with Path(cfg["init"]).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != checkpoint["data_sha256"]["initial_checkpoint"]:
                raise ValueError("Initialization changed")
        lengths = {}
        for source, corpus in (("primary", cfg["data"]), ("replay", cfg["replay_data"])):
            docs = torch.load(Path(corpus) / "train.pt", weights_only=True)
            lengths[source] = [len(doc) for doc in docs if len(doc) >= 2]
        # Recompute source accounting from lengths only, independently of sampler.
        rng = random.Random(cfg["seed"])
        counts = {"primary_documents": 0, "replay_documents": 0,
                  "primary_targets": 0, "replay_targets": 0, "padded_targets": 0}
        for _ in range(checkpoint["step"] * cfg["batch_size"]):
            source = "replay" if rng.random() < cfg["replay_fraction"] else "primary"
            targets = min(cfg["seq_length"], rng.choice(lengths[source]) - 1)
            counts[f"{source}_documents"] += 1
            counts[f"{source}_targets"] += targets
            counts["padded_targets"] += cfg["seq_length"] - targets
        metrics = json.loads((path.parent / "metrics.json").read_text())
        if counts != checkpoint["document_counts"] or counts != metrics["document_counts"] or rng.getstate() != checkpoint["rng"]:
            raise ValueError("Sampling trajectory/count mismatch")
        if metrics["trained_tokens"] != counts["primary_targets"] + counts["replay_targets"]:
            raise ValueError("Reported training target count differs")
        checkpoints[label] = checkpoint
    a, b = checkpoints["candidate"], checkpoints["control"]
    if a["document_counts"] != b["document_counts"] or a["rng"] != b["rng"]:
        raise ValueError("Matched arms consumed different trajectories")
    for key in ("seed", "steps", "batch_size", "seq_length", "width", "layers", "lr", "sample_mode", "replay_fraction"):
        if a["config"][key] != b["config"][key]:
            raise ValueError(f"Matched config differs: {key}")
    if a["config"]["reset_length"] != 0 or b["config"]["reset_length"] != 128:
        raise ValueError("Wrong context control")
    if {k: v for k, v in a["data_sha256"].items() if k != "reset_length"} != {k: v for k, v in b["data_sha256"].items() if k != "reset_length"}:
        raise ValueError("Matched arms differ in data or initialization")
    with tempfile.TemporaryDirectory() as temporary:
        for label in ("base", "candidate", "control"):
            prefix = json.loads((args.reports / f"prefix-{label}.json").read_text())
            narrative = json.loads((args.reports / f"narrative-{label}.json").read_text())
            output = Path(temporary) / "prefix.json"
            with contextlib.redirect_stdout(io.StringIO()):
                document_evaluation.evaluate(argparse.Namespace(
                    checkpoint=Path(prefix["checkpoint"]), output=output, seq_length=prefix["seq_length"],
                    batches=prefix["batches"], batch_size=prefix["batch_size"], seed=prefix["seed"]))
            regenerated = json.loads(output.read_text())
            if regenerated != prefix:
                raise ValueError(f"Prefix loss reload differs: {label}")
            output = Path(temporary) / "narrative.json"
            with contextlib.redirect_stdout(io.StringIO()):
                narrative_generation.evaluate(argparse.Namespace(
                    checkpoint=Path(narrative["checkpoint"]), data=Path(narrative["data"]), output=output,
                    prefix_tokens=narrative["prefix_tokens"], length=narrative["max_new_tokens"],
                    examples=narrative["examples"], batch_size=16, seed=narrative["seed"]))
            if json.loads(output.read_text()) != narrative:
                raise ValueError(f"Narrative reload differs: {label}")
            diagnostics[label] = {"checkpoint_sha256": prefix["checkpoint_sha256"],
                                  "identical_narrative_probes": narrative["examples"],
                                  "identical_prefix_losses": 4}
    result = {"status": "passed", "matched_counts": a["document_counts"],
              "matched_sampling_rng": True, "reloaded": diagnostics,
              "limitation": "Audits data, initialization, source accounting and reload; commonsense scoring not independently recomputed here"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
