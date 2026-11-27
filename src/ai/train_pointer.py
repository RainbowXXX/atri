"""Learn to recover old FineWeb passages with causal historical observations."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from .fineweb import load_corpus, validate_tokenizer
from .language import attention_config
from .observer_language import ObserverLanguageModel, TextArchive
from .pointer_observer import PointerObserver, token_loss


def example(documents, rng, length, count, cue_length, device, supported=True):
    eligible = [doc for doc in documents if doc.numel() >= length]
    if not eligible:
        raise ValueError("No document long enough")
    archive = TextArchive(key_length=cue_length)
    for _ in range(count):
        doc = rng.choice(eligible)
        start = rng.randrange(doc.numel() - length + 1)
        archive.append(doc[start:start + length][None].to(device))
    chosen = rng.randrange(count)
    target = archive.chunks[chosen]
    if not supported:
        for _ in range(100):
            doc = rng.choice(eligible)
            start = rng.randrange(doc.numel() - length + 1)
            target = doc[start:start + length][None].to(device)
            if not any(torch.equal(target[:, :cue_length], old[:, :cue_length]) for old in archive.chunks):
                break
        else:
            raise ValueError("Cannot construct an unsupported cue from this corpus")
        chosen = -1
    cue = target[:, :cue_length]
    return archive, cue, target, chosen


@torch.no_grad()
def evaluate(model, documents, args, device, use_memory=True, shuffled=False, supported=True):
    rng = random.Random(args.seed + 500)
    correct, total, matches, loss_sum, retrieved = 0, 0, 0, 0., 0
    gates = []
    model.eval()
    for _ in range(args.eval_episodes):
        source, cue, target, chosen = example(documents, rng, args.length, args.candidates,
                                              args.cue_length, device, supported)
        memory = model.read(source, cue) if use_memory else None
        if memory:
            retrieved += (memory.selected_chunks == chosen).any().item()
            if shuffled:
                # Keep representation keys while breaking key/payload binding.
                # This tests dependence on correct past content, not gate alone.
                generator = torch.Generator(device=device).manual_seed(args.seed)
                permutation = torch.randperm(memory.next_bytes.size(1), device=device, generator=generator)
                memory.next_bytes = memory.next_bytes[:, permutation]
        probabilities, _, detail = model(target[:, :-1], memory)
        first = args.cue_length - 1
        loss_sum += token_loss(probabilities[:, first:], target[:, args.cue_length:]).item()
        gates.append(detail[:, first:].mean().item())
        # Evaluate actual generation without exposing the answer as input.
        next_probs, state, _ = model(cue, memory)
        output = []
        for position in range(args.length - args.cue_length):
            next_byte = next_probs[:, -1].argmax(-1)
            output.append(next_byte)
            if position + 1 < args.length - args.cue_length:
                next_probs, state, _ = model(next_byte[:, None], memory, state)
        generated = torch.stack(output, dim=1)
        answer = target[:, args.cue_length:]
        correct += (generated == answer).sum().item()
        matches += torch.equal(generated, answer)
        total += answer.numel()
    return {"teacher_forced_loss": loss_sum / args.eval_episodes,
            "generated_token_accuracy": correct / total,
            "generated_byte_accuracy": correct / total if model.core.embedding.num_embeddings == 257 else None,
            "exact_passage_accuracy": matches / args.eval_episodes,
            "retrieved_hit": retrieved / args.eval_episodes,
            "mean_detail": sum(gates) / len(gates), "scored_tokens": total,
            "score_unit": "byte" if model.core.embedding.num_embeddings == 257 else "subword",
            "scored_bytes": total if model.core.embedding.num_embeddings == 257 else None,
            "episodes": args.eval_episodes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fineweb-2k"))
    parser.add_argument("--init", type=Path, default=Path("runs/observer-context-keys/checkpoint.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/pointer-first"))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--eval-episodes", type=int, default=80)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--cue-length", type=int, default=16)
    parser.add_argument("--candidates", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unsupported-rate", type=float, default=0.5)
    parser.add_argument("--max-data-bytes", type=int, default=20000000)
    args = parser.parse_args()
    if min(args.steps, args.eval_episodes, args.length, args.cue_length, args.candidates, args.lr) <= 0 or args.cue_length >= args.length:
        parser.error("Invalid positive parameters or cue length")
    if not 0 <= args.unsupported_rate <= 1:
        parser.error("unsupported-rate must be in [0, 1]")
    if (args.output / "checkpoint.pt").exists():
        parser.error("Checkpoint already exists")
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.init, map_location=device, weights_only=True)
    validate_tokenizer(args.data, checkpoint)
    core = ObserverLanguageModel(checkpoint["width"], checkpoint["layers"], checkpoint["capacity"],
                                 checkpoint.get("vocab_size", 257), **attention_config(checkpoint)).to(device)
    core.load_state_dict(checkpoint["model"])
    model = PointerObserver(core).to(device)
    original = {k: v.clone() for k, v in core.state_dict().items()}
    training = load_corpus(args.data, "train", args.max_data_bytes)
    validation = load_corpus(args.data, "validation", args.max_data_bytes)
    digest = lambda doc: hashlib.sha256(doc.numpy().tobytes()).digest()
    if {digest(d) for d in training} & {digest(d) for d in validation}:
        raise ValueError("Train/validation overlap")
    initial = evaluate(model, validation, args, device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    rng = random.Random(args.seed)
    for step in range(args.steps):
        model.train()
        supported = rng.random() >= args.unsupported_rate
        source, cue, target, _ = example(training, rng, args.length, args.candidates, args.cue_length, device, supported)
        memory = model.read(source, cue)
        probabilities, _, _ = model(target[:, :-1], memory)
        loss = token_loss(probabilities[:, args.cue_length - 1:], target[:, args.cue_length:])
        label = torch.full((1, 1), float(supported), device=device)
        loss = loss + 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(
            model.availability(memory.confidence), label)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 200 == 0:
            print(json.dumps({"step": step + 1, "loss": loss.item()}), flush=True)
    if any(not torch.equal(original[k], v) for k, v in core.state_dict().items()):
        raise AssertionError("Shared core changed during pointer training")
    report = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "initial": initial, "memory": evaluate(model, validation, args, device),
              "no_memory": evaluate(model, validation, args, device, use_memory=False),
              "shuffled_memory": evaluate(model, validation, args, device, shuffled=True),
              "unsupported": evaluate(model, validation, args, device, supported=False),
              "unsupported_no_memory": evaluate(model, validation, args, device, use_memory=False, supported=False),
              "core_unchanged": True,
              "limitation": "Exact-prefix historical passage recovery; not semantic QA or proof of commonsense"}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    result = {"model": model.state_dict(), "width": checkpoint["width"], "layers": checkpoint["layers"],
              "capacity": checkpoint["capacity"], "config": report["config"], "vocab_size": core.embedding.num_embeddings,
              **attention_config(checkpoint)}
    if "tokenizer_json" in checkpoint:
        result["tokenizer_json"] = checkpoint["tokenizer_json"]
    torch.save(result, args.output / "checkpoint.pt")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
