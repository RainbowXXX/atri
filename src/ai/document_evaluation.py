"""Token-weighted official validation prefix loss with context ablations."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .fineweb import load_corpus, validate_tokenizer
from .generate import load_core
from .subword import DocumentSampler, training_loss


@torch.no_grad()
def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_core(args.checkpoint, device)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    result = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "seed": args.seed, "seq_length": args.seq_length, "batches": args.batches, "batch_size": args.batch_size,
              "corpora": {}, "limitation": "Document-uniform prefix sampling, token-weighted loss; not a commonsense benchmark"}
    for name, data in (("stories", Path("data/tinystories-bpe")), ("fineweb", Path("data/fineweb-bpe"))):
        validate_tokenizer(data, checkpoint)
        eos = json.loads((data / "metadata.json").read_text())["eos"]
        sampler = DocumentSampler(load_corpus(data, "validation", 256000000), args.seq_length, args.seed, eos)
        totals = {0: 0., 128: 0.}
        targets = 0
        for _ in range(args.batches):
            x, y = sampler.sample(args.batch_size, device)
            count = int((y != -100).sum())
            for reset in totals:
                totals[reset] += training_loss(model, x, y, reset).item() * count
            targets += count
        result["corpora"][name] = {"data": str(data), "validation_sha256": hashlib.sha256((data / "validation.pt").read_bytes()).hexdigest(),
                                   "targets": targets, "counts": sampler.counts,
                                   "full_prefix_loss": totals[0] / targets, "reset128_loss": totals[128] / targets,
                                   "full_minus_reset": (totals[0] - totals[128]) / targets}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seq-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, default=64)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    if min(args.seq_length, args.batch_size, args.batches) < 1:
        parser.error("Sizes must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
