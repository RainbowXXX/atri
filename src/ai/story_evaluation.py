"""Fixed evaluation battery for the short-story curriculum experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from . import benchmark_commonsense, benchmark_transfer, subword
from .generate import generate, load_core

PROMPTS = (
    "Question: What do people usually drink when they are thirsty?\nAnswer:",
    "Question: What happens to ice when it gets warm?\nAnswer:",
    "Question: Can a person breathe underwater without equipment?\nAnswer:",
    "Question: Why should you look both ways before crossing a road?\nAnswer:",
    "Question: What is the capital of France?\nAnswer:",
    "Question: Which planet do humans live on?\nAnswer:",
    "Lily was thirsty. She picked up a glass of",
    "Tom left an ice cube in the warm sun. Soon the ice",
    "Once upon a time, a little girl found a lost puppy.",
    "Ben wanted to cross the busy road. Before crossing, he",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not args.label.replace("-", "").isalnum():
        parser.error("label must contain only letters, numbers, and hyphens")
    args.output.mkdir(parents=True, exist_ok=True)

    def destination(name):
        return args.output / f"story-{args.label}-{name}.json"

    for label, data in (("stories", "data/tinystories-bpe"), ("fineweb", "data/fineweb-bpe")):
        subword.evaluate_corpus(argparse.Namespace(
            checkpoint=args.checkpoint, data=Path(data), output=destination(f"loss-{label}"),
            seq_length=128, batch_size=8, eval_batches=100, max_data_bytes=256000000,
            seed=42, device="auto"))
    for mode in ("original", "blank", "shuffled"):
        benchmark_transfer.evaluate(argparse.Namespace(
            checkpoint=args.checkpoint, data=Path("data/benchmarks/piqa-shuffled-1024.jsonl"),
            output=destination(f"piqa-{mode}"), batch_size=4, context_mode=mode))
    for mode in ("original", "blank"):
        benchmark_commonsense.evaluate(argparse.Namespace(
            checkpoint=args.checkpoint, data=Path("data/benchmarks/hellaswag-shuffled-1024.jsonl"),
            output=destination(f"hellaswag-{mode}"), examples=1024, context_mode=mode, pmi=False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_core(args.checkpoint, device)
    result = {"checkpoint": str(args.checkpoint),
              "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "temperature": 0, "max_new_tokens": 96, "memory_enabled": False,
              "samples": [{"prompt": prompt, "continuation": generate(model, prompt, 96, device)}
                          for prompt in PROMPTS],
              "limitation": "Fixed qualitative probes; no external memories or feedback; not a scored intelligence benchmark"}
    destination("generation").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
