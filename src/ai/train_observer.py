"""FineWeb observer training and prequential online-adaptation evaluation."""

import argparse
import copy
import json
import random
from pathlib import Path

import torch
from torch import nn

from .fineweb import load_corpus, validate_tokenizer
from .language import attention_config
from .observer_language import ObserverLanguageModel, SessionAdapter, TextArchive, detach_state, consumed_update_loss


def new_archive(model, args):
    return TextArchive(model.encode_source_key, args.cue_length,
                       cache_capacity=getattr(args, "cache_capacity", 0),
                       eviction=getattr(args, "eviction", "retention"),
                       coarse_tokens=getattr(args, "coarse_tokens", args.cue_length))


def episodes(documents: list[torch.Tensor], rng: random.Random, length: int,
             chunks: int, device: torch.device):
    eligible = [doc for doc in documents if doc.numel() >= length * chunks + 1]
    if not eligible:
        raise ValueError("No documents long enough for the requested episode")
    doc = rng.choice(eligible)
    start = rng.randrange(doc.numel() - length * chunks)
    for t in range(chunks):
        window = doc[start + t * length:start + (t + 1) * length + 1].to(device)[None]
        yield window[:, :-1], window[:, 1:]


@torch.no_grad()
def precision_target(model, archive, state, x, y, read_cost):
    """Offline training label from two actions; neither branch alters runtime.

    Next-token targets are available for training only. Inference uses the
    learned precision head and never calls this function.
    """
    costs = []
    for detail in (0., 1.):
        logits, _, observation = model.step(x, archive.fork(), state, detail_override=detail)
        costs.append(nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten()) +
                     read_cost * observation.external_tokens / (x.numel() * model.capacity))
    return (costs[1] < costs[0]).float()


def evaluate(model, documents, args, device, observe=True, online=False):
    rng = random.Random(args.seed + 100)
    losses = []
    before_updates = []
    detail = []
    external_tokens = cache_hits = cache_misses = evictions = index_tokens = 0
    fine_requests = observation_steps = 0
    model.eval()
    for episode in range(args.eval_episodes):
        archive, state = new_archive(model, args), None
        adapter = None
        if online:
            # Keep adapter initialization repeatable without changing the
            # caller's global RNG or sharing adapters across documents.
            with torch.random.fork_rng():
                torch.manual_seed(args.seed + 1000 + episode)
                adapter = SessionAdapter(vocab_size=model.embedding.num_embeddings).to(device)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.online_lr) if online else None
        for x, y in episodes(documents, rng, args.length, args.chunks, device):
            with torch.no_grad():
                logits, state, observation = model.step(x, archive, state, observe,
                                                        detail_override=getattr(args, "detail_override", None))
                base_loss = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten()).item()
            # Score this chunk before exposing its targets to the optimizer.
            # Improvements can only affect future chunks of the same document.
            if adapter:
                loss = nn.functional.cross_entropy(adapter(logits).flatten(0, 1), y.flatten())
                losses.append(loss.detach().item())
                optimizer.zero_grad(set_to_none=True)
                update_loss = consumed_update_loss(adapter, logits, y)
                update_loss.backward()
                nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
            else:
                losses.append(base_loss)
            before_updates.append(base_loss)
            detail.append(observation.detail.mean().item())
            external_tokens += observation.external_tokens
            cache_hits += observation.cache_hits
            cache_misses += observation.cache_misses
            evictions += observation.evictions
            if observation.attention.numel():
                observation_steps += 1
                fine_requests += int(observation.detail.item() >= .5)
            state = detach_state(state)
            # Reveal only consumed inputs. The next-step target at the final
            # boundary must not leak into observations for this chunk.
            if observe:
                archive.append(x)
        index_tokens += archive.index_tokens
    return {"loss": sum(losses) / len(losses), "base_loss_on_same_states": sum(before_updates) / len(before_updates),
            "mean_detail": sum(detail) / len(detail), "scored_tokens": len(losses) * args.length,
            "external_tokens": external_tokens, "index_tokens": index_tokens,
            "cache_hits": cache_hits, "cache_misses": cache_misses, "evictions": evictions,
            "cache_hit_rate": cache_hits / max(1, cache_hits + cache_misses),
            "fine_requests": fine_requests, "observation_steps": observation_steps,
            "fine_request_rate": fine_requests / max(1, observation_steps),
            "score_unit": "byte" if model.embedding.num_embeddings == 257 else "subword",
            "scored_bytes": len(losses) * args.length if model.embedding.num_embeddings == 257 else None}


@torch.no_grad()
def evaluate_retrieval(model, documents, args, device):
    rng = random.Random(args.seed + 200)
    correct = 0
    hits = 0
    total = 0
    model.eval()
    for _ in range(args.eval_episodes):
        archive = new_archive(model, args)
        for x, _ in episodes(documents, rng, args.length, args.chunks, device):
            archive.append(x)
        index = rng.randrange(len(archive.chunks))
        cue = archive.chunks[index][:, :args.cue_length].to(device)
        _, cue_state, _ = model.step(cue, TextArchive(), observe=False)
        _, _, observation = model.step(cue[:, -1:], archive, cue_state)
        correct += (observation.retained.argmax(-1) == index).sum().item()
        hits += (observation.attention[:, index] > 0).sum().item()
        total += cue.size(0)
    return {"top1": correct / total, "capacity_hit": hits / total,
            "random_top1": 1 / args.chunks, "random_capacity_hit": min(args.capacity, args.chunks) / args.chunks,
            "episodes": total, "task": "Retrieve an already consumed chunk using its prefix as a cue"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fineweb-small"))
    parser.add_argument("--output", type=Path, default=Path("runs/observer-first"))
    parser.add_argument("--init", type=Path, default=Path("runs/fineweb-verified/checkpoint.pt"))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--chunks", type=int, default=6)
    parser.add_argument("--capacity", type=int, default=2)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--online-lr", type=float, default=0.001)
    parser.add_argument("--retrieval-weight", type=float, default=0.5)
    parser.add_argument("--cue-length", type=int, default=16)
    parser.add_argument("--freeze-core", action="store_true")
    parser.add_argument("--cache-capacity", type=int, default=0,
                        help="Maximum resident encoded chunks; 0 disables runtime caching")
    parser.add_argument("--eviction", choices=("retention", "lru", "fifo", "no_cache"), default="retention")
    parser.add_argument("--coarse-tokens", type=int, default=16,
                        help="Tokens observed at coarse precision; fine precision reads the full chunk")
    parser.add_argument("--precision-weight", type=float, default=0.,
                        help="Supervise precision with training-only coarse/fine loss comparisons")
    parser.add_argument("--read-cost", type=float, default=0.001,
                        help="Cost per full observation in the offline precision objective")
    parser.add_argument("--max-data-bytes", type=int, default=20000000)
    args = parser.parse_args()
    if min(args.steps, args.length, args.chunks, args.capacity, args.eval_episodes, args.lr, args.online_lr) <= 0:
        parser.error("Training parameters must be positive")
    if not 0 < args.cue_length < args.length or args.retrieval_weight < 0:
        parser.error("cue-length must be in (0, length); retrieval-weight must be nonnegative")
    if args.cache_capacity < 0 or args.coarse_tokens < 1:
        parser.error("cache-capacity must be nonnegative and coarse-tokens positive")
    if args.cache_capacity and not args.freeze_core:
        parser.error("A resident text cache requires --freeze-core so cached encodings remain valid")
    if args.precision_weight < 0 or args.read_cost < 0 or (args.precision_weight and not args.cache_capacity):
        parser.error("Precision training requires caching and nonnegative precision-weight/read-cost")
    if (args.output / "checkpoint.pt").exists():
        parser.error("Output checkpoint already exists")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.init, weights_only=True, map_location=device)
    validate_tokenizer(args.data, checkpoint)
    model = ObserverLanguageModel(checkpoint["width"], checkpoint["layers"], args.capacity,
                                  checkpoint.get("vocab_size", 257), **attention_config(checkpoint)).to(device)
    incompatible = model.load_state_dict(checkpoint["model"], strict=False)
    expected = {"observation_gate", "query.weight", "query.bias", "detail_head.weight",
                "detail_head.bias", "keep.weight", "keep.bias", "fusion.weight"}
    if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
        raise ValueError(f"Unexpected base checkpoint: {incompatible}")
    if args.freeze_core:
        for name, parameter in model.named_parameters():
            if name not in expected:
                parameter.requires_grad_(False)
    frozen = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
              if not parameter.requires_grad}
    training = load_corpus(args.data, "train", args.max_data_bytes)
    validation = load_corpus(args.data, "validation", args.max_data_bytes)
    if {tuple(d.tolist()) for d in training} & {tuple(d.tolist()) for d in validation}:
        raise ValueError("Training and validation overlap")
    before = evaluate(model, validation, args, device)
    retrieval_before = evaluate_retrieval(model, validation, args, device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    rng = random.Random(args.seed)
    precision_labels = {"coarse": 0, "fine": 0}
    for step in range(args.steps):
        model.train()
        archive, state = new_archive(model, args), None
        for x, y in episodes(training, rng, args.length, args.chunks, device):
            target = (precision_target(model, archive, state, x, y, args.read_cost)
                      if args.precision_weight and archive.chunks else None)
            logits, state, observation = model.step(x, archive, state)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
            if target is not None:
                loss = loss + args.precision_weight * nn.functional.binary_cross_entropy(
                    observation.detail.squeeze(), target)
                precision_labels["fine" if target.item() else "coarse"] += 1
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            state = detach_state(state)
            archive.append(x)
        if args.retrieval_weight:
            # Retrieval label is used only by the loss. Neither source.observe
            # nor the query network receives the target chunk ID.
            index = rng.randrange(len(archive.chunks))
            cue = archive.chunks[index][:, :args.cue_length].to(device)
            _, cue_state, _ = model.step(cue, TextArchive(), observe=False)
            _, _, result = model.step(cue[:, -1:], archive, detach_state(cue_state))
            retrieval_loss = -result.retained[:, index].clamp_min(1e-8).log().mean()
            optimizer.zero_grad(set_to_none=True)
            (args.retrieval_weight * retrieval_loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if (step + 1) % 50 == 0:
            print(json.dumps({"episode": step + 1, "last_chunk_loss": loss.item()}), flush=True)
    slow_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    report = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "initial": before, "observer": evaluate(model, validation, args, device),
              "no_observer": evaluate(model, validation, args, device, observe=False),
              "online": evaluate(model, validation, args, device, online=True),
              "retrieval_initial": retrieval_before,
              "retrieval_final": evaluate_retrieval(model, validation, args, device)}
    if args.cache_capacity:
        comparison = {}
        for strategy in ("retention", "lru", "fifo", "no_cache"):
            strategy_args = copy.copy(args)
            strategy_args.eviction = strategy
            comparison[strategy] = evaluate(model, validation, strategy_args, device)
        report["cache_strategy_comparison"] = comparison
        precision_comparison = {}
        for name, value in (("coarse", 0.), ("fine", 1.)):
            detail_args = copy.copy(args)
            detail_args.detail_override = value
            precision_comparison[name] = evaluate(model, validation, detail_args, device)
        report["fixed_precision_comparison"] = precision_comparison
    if any(not torch.equal(slow_weights[k], v) for k, v in model.state_dict().items()):
        raise AssertionError("Online evaluation modified shared parameters")
    if any(not torch.equal(frozen[name], p) for name, p in model.named_parameters() if name in frozen):
        raise AssertionError("Frozen language core changed")
    report["frozen_core_unchanged"] = bool(frozen)
    report["precision_training_labels"] = precision_labels
    report["status"] = "mechanism experiment; commonsense and general observation competence unproven"
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    result = {"model": model.state_dict(), "width": checkpoint["width"], "layers": checkpoint["layers"],
              "capacity": args.capacity, "config": report["config"], "vocab_size": model.embedding.num_embeddings,
              **attention_config(checkpoint)}
    if "tokenizer_json" in checkpoint:
        result["tokenizer_json"] = checkpoint["tokenizer_json"]
    torch.save(result, args.output / "checkpoint.pt")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
