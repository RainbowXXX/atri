"""Train and compare fixed-state and external-memory streaming LSTMs."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn

from .data import make_batch, target_for
from .model import StreamingLSTM


@torch.no_grad()
def evaluate(model: StreamingLSTM, batch_size: int, events: int,
             device: torch.device, seed: int) -> dict[str, float]:
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    scores = {}
    for update_at in (0, 1, 2, 3):
        correct = 0
        total = 0
        for _ in range(4):
            batch = make_batch(batch_size, model.keys, model.values, events, device, generator)
            target = target_for(batch, model.keys, update=update_at < 3)
            prediction = model(batch.event_keys, batch.event_values, batch.query,
                               batch.update_key, batch.update_value, update_at).argmax(dim=-1)
            correct += (prediction == target).sum().item()
            total += batch_size
        scores[f"update_at_{update_at}"] = round(correct / total, 4)
    return scores


def train(model: StreamingLSTM, steps: int, batch_size: int, events: int,
          learning_rate: float, device: torch.device, seed: int) -> float:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    generator = torch.Generator(device=device).manual_seed(seed)
    loss_value = 0.0
    for step in range(steps):
        batch = make_batch(batch_size, model.keys, model.values, events, device, generator)
        update_at = step % 4
        target = target_for(batch, model.keys, update=update_at < 3)
        logits = model(batch.event_keys, batch.event_values, batch.query,
                       batch.update_key, batch.update_value, update_at)
        loss = nn.functional.cross_entropy(logits, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_value = loss.item()
    return round(loss_value, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--keys", type=int, default=8)
    parser.add_argument("--values", type=int, default=10)
    parser.add_argument("--events", type=int, default=16)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, help="Optional JSON result path")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.values < 2:
        parser.error("steps, batch-size must be positive and values >= 2")
    if args.events < args.keys or args.keys < 2:
        parser.error("events must be >= keys >= 2")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    results = {"config": vars(args) | {"output": str(args.output) if args.output else None,
                                        "device": str(device)}, "models": {}}
    for external in (True, False):
        torch.manual_seed(args.seed)
        model = StreamingLSTM(args.keys, args.values, args.width, args.layers, external).to(device)
        name = "external_memory" if external else "fixed_state"
        loss = train(model, args.steps, args.batch_size, args.events, args.lr, device, args.seed)
        results["models"][name] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "last_train_loss": loss,
            "in_distribution": evaluate(model, args.batch_size, args.events, device, args.seed + 1),
            "longer_history": evaluate(model, args.batch_size, args.events * 4, device, args.seed + 2),
        }
    report = json.dumps(results, ensure_ascii=False, indent=2)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
