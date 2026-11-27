"""Fixed held-out story-prefix generation: termination and repetition probes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch

from .fineweb import load_corpus, validate_tokenizer
from .generate import load_core


@torch.no_grad()
def greedy_batch(model, prefixes, eos, length):
    logits, state = model.advance(prefixes)
    generated = [[] for _ in range(prefixes.size(0))]
    finished = [False] * prefixes.size(0)
    for _ in range(length):
        next_tokens = logits[:, -1].argmax(-1)
        for i, token in enumerate(next_tokens.tolist()):
            if not finished[i]:
                if token == eos:
                    finished[i] = True
                else:
                    generated[i].append(token)
        if all(finished):
            break
        # Finished rows continue independently; never contribute output tokens.
        logits, state = model.advance(next_tokens[:, None], state)
    return generated, finished


@torch.no_grad()
def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    validate_tokenizer(args.data, checkpoint)
    model = load_core(args.checkpoint, device)
    eligible = [(i, doc) for i, doc in enumerate(load_corpus(args.data, "validation", 256000000))
                if doc.numel() > args.prefix_tokens]
    if len(eligible) < args.examples:
        raise ValueError("Not enough held-out prefixes")
    selected = random.Random(args.seed).sample(eligible, args.examples)
    eos = model.text_tokenizer.token_to_id("[EOS]")
    details = []
    for start in range(0, len(selected), args.batch_size):
        chunk = selected[start:start + args.batch_size]
        prefixes = torch.stack([doc[:args.prefix_tokens] for _, doc in chunk]).to(device)
        generated, finished = greedy_batch(model, prefixes, eos, args.length)
        for i, (index, doc) in enumerate(chunk):
            tokens = generated[i]
            ngrams = Counter(tuple(tokens[j:j + 4]) for j in range(max(0, len(tokens) - 3)))
            repeated = sum(count - 1 for count in ngrams.values())
            details.append({"validation_document": index,
                            "prefix": model.text_tokenizer.decode(doc[:args.prefix_tokens].tolist()),
                            "generated_tokens": len(tokens), "ended_with_eos": finished[i],
                            "repeated_fourgram_fraction": repeated / max(1, len(tokens) - 3),
                            "continuation": model.text_tokenizer.decode(tokens)})
    result = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "data": str(args.data), "validation_sha256": hashlib.sha256((args.data / "validation.pt").read_bytes()).hexdigest(),
              "prefix_tokens": args.prefix_tokens, "max_new_tokens": args.length, "seed": args.seed,
              "examples": len(details), "temperature": 0,
              "ended_with_eos": sum(row["ended_with_eos"] for row in details),
              "mean_generated_tokens": sum(row["generated_tokens"] for row in details) / len(details),
              "mean_repeated_fourgram_fraction": sum(row["repeated_fourgram_fraction"] for row in details) / len(details),
              "details": details, "limitation": "Termination and repetition diagnostics; do not score factuality, coherence, or intelligence; prompts only from validation"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/tinystories-bpe"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=64)
    parser.add_argument("--prefix-tokens", type=int, default=32)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    if min(args.examples, args.prefix_tokens, args.length, args.batch_size) < 1:
        parser.error("Sizes must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
