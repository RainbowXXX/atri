"""Evaluate saved observer/pointer models independently from training."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch

from .fineweb import load_corpus, validate_tokenizer
from .language import attention_config
from .observer_language import ObserverLanguageModel
from .pointer_observer import PointerObserver
from .train_observer import evaluate as observer_eval, evaluate_retrieval
from .train_pointer import evaluate as pointer_eval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-episodes", type=int, default=60)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--cue-length", type=int, default=16)
    parser.add_argument("--chunks", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--online-lr", type=float, default=0.001)
    parser.add_argument("--max-data-bytes", type=int, default=128000000)
    parser.add_argument("--cache-capacity", type=int, default=None,
                        help="Override the saved runtime cache capacity (0: legacy archive)")
    parser.add_argument("--eviction", choices=("retention", "lru", "fifo", "no_cache"), default=None)
    parser.add_argument("--coarse-tokens", type=int, default=None)
    args = parser.parse_args()
    if min(args.eval_episodes, args.length, args.cue_length, args.chunks, args.online_lr) <= 0 or args.cue_length >= args.length:
        parser.error("Invalid episode settings")
    args.candidates = args.chunks
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location=device)
    saved = checkpoint.get("config", {})
    for name, default in (("cache_capacity", 0), ("eviction", "retention"), ("coarse_tokens", 16)):
        if getattr(args, name) is None:
            setattr(args, name, saved.get(name, default))
    if args.cache_capacity < 0 or args.coarse_tokens < 1:
        parser.error("cache-capacity must be nonnegative and coarse-tokens positive")
    args.capacity = checkpoint["capacity"]
    validate_tokenizer(args.data, checkpoint)
    core = ObserverLanguageModel(checkpoint["width"], checkpoint["layers"], checkpoint["capacity"],
                                 checkpoint.get("vocab_size", 257), **attention_config(checkpoint)).to(device)
    pointer = any(key.startswith("core.") for key in checkpoint["model"])
    if pointer and args.cache_capacity:
        parser.error("Pointer checkpoints do not support the bounded observer runtime")
    model = PointerObserver(core).to(device) if pointer else core
    model.load_state_dict(checkpoint["model"])
    documents = load_corpus(args.data, "validation", args.max_data_bytes)
    initial_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if pointer:
        measurements = {"memory": pointer_eval(model, documents, args, device),
                        "no_memory": pointer_eval(model, documents, args, device, use_memory=False),
                        "shuffled_memory": pointer_eval(model, documents, args, device, shuffled=True),
                        "unsupported": pointer_eval(model, documents, args, device, supported=False),
                        "unsupported_no_memory": pointer_eval(model, documents, args, device, use_memory=False, supported=False)}
    else:
        measurements = {"observer": observer_eval(model, documents, args, device),
                        "no_observer": observer_eval(model, documents, args, device, observe=False),
                        "online": observer_eval(model, documents, args, device, online=True),
                        "retrieval": evaluate_retrieval(model, documents, args, device)}
        if args.cache_capacity:
            comparison = {}
            for strategy in ("retention", "lru", "fifo", "no_cache"):
                strategy_args = copy.copy(args)
                strategy_args.eviction = strategy
                comparison[strategy] = observer_eval(model, documents, strategy_args, device)
            measurements["cache_strategy_comparison"] = comparison
            precision_comparison = {}
            for name, value in (("coarse", 0.), ("fine", 1.)):
                detail_args = copy.copy(args)
                detail_args.detail_override = value
                precision_comparison[name] = observer_eval(model, documents, detail_args, device)
            measurements["fixed_precision_comparison"] = precision_comparison
    if any(not torch.equal(initial_weights[k], v) for k, v in model.state_dict().items()):
        raise AssertionError("Evaluation changed checkpoint parameters")
    report = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "kind": "pointer" if pointer else "observer", "vocab_size": core.embedding.num_embeddings,
              "measurements": measurements, "shared_parameters_unchanged": True,
              "limitation": "Prefix-cued historical recovery; not evidence of general commonsense or semantic querying"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
