"""Independently reload story experiment cores and reproduce saved probes."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .generate import generate, load_core
from .fineweb import load_corpus, validate_tokenizer
from .subword import validation_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/story-reload-audit.json"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    results = {}
    for label in ("base", "candidate", "control"):
        generation = json.loads((args.reports / f"story-{label}-generation.json").read_text())
        path = Path(generation["checkpoint"])
        checkpoint_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if checkpoint_hash != generation["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed")
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        model = load_core(path, device)
        for sample in generation["samples"]:
            observed = generate(model, sample["prompt"], generation["max_new_tokens"], device)
            if observed != sample["continuation"]:
                raise ValueError(f"Generation mismatch: {label}")
        losses = {}
        for corpus in ("stories", "fineweb"):
            report = json.loads((args.reports / f"story-{label}-loss-{corpus}.json").read_text())
            data = Path(report["data"])
            validate_tokenizer(data, checkpoint)
            for name, source in (("checkpoint", path), ("validation.pt", data / "validation.pt"),
                                 ("tokenizer.json", data / "tokenizer.json")):
                if hashlib.sha256(source.read_bytes()).hexdigest() != report["sha256"][name]:
                    raise ValueError("Evaluation input changed")
            config = argparse.Namespace(seq_length=report["seq_length"], batch_size=report["batch_size"],
                                        eval_batches=report["batches"], seed=report["window_seed"] - 1)
            actual = validation_loss(model, load_corpus(data, "validation", 256000000), config, device)
            if abs(actual - report["token_loss"]) > 1e-7:
                raise ValueError(f"Loss mismatch: {label}/{corpus}")
            losses[corpus] = actual
        results[label] = {"checkpoint_sha256": checkpoint_hash, "identical_generation_probes": len(generation["samples"]),
                          "reproduced_loss": losses}
    result = {"status": "passed", "cores": results,
              "limitation": "Independent process reload of losses and generation; commonsense paired reports analyzed separately"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
