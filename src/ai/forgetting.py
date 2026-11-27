"""Causal LSTM cache eviction, with future access labels used only in training."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn


class EvictionPolicy(nn.Module):
    """Score cache residents and the incoming item; highest score is discarded.

    Discarding the incoming item is admission bypass. The external source is
    unaffected. This controller is separate from the FineWeb language core.
    """

    def __init__(self, keys=16, width=32):
        super().__init__()
        self.keys, self.width = keys, width
        self.embedding = nn.Embedding(keys, width)
        self.norm = nn.RMSNorm(width)
        self.recurrent = nn.LSTM(width, width, batch_first=True)
        self.victim = nn.Sequential(nn.Linear(width * 2 + 2, width), nn.SiLU(),
                                    nn.Linear(width, 1))
        self.next_key = nn.Linear(width, keys)

    def encode(self, requests, state=None):
        return self.recurrent(self.norm(self.embedding(requests)), state)

    def forward(self, control, candidates, age, frequency):
        features = torch.stack((age.float().log1p(), frequency.float().log1p()), -1)
        return self.victim(torch.cat((control[:, None].expand(-1, candidates.size(1), -1),
                                      self.embedding(candidates), features), -1)).squeeze(-1)


class WorkingSet:
    """Bounded batch cache. A miss requires a caller to reread the external source.

    This object stores bounded keys and payloads, not an unbounded archive. Each
    request is already consumed when features and eviction decisions are made.
    """

    def __init__(self, batch, capacity, keys, device):
        if min(batch, capacity, keys) < 1 or capacity > keys:
            raise ValueError("Require batch > 0 and 1 <= capacity <= keys")
        self.slots = torch.full((batch, capacity), -1, device=device, dtype=torch.long)
        self.values = torch.zeros_like(self.slots)
        self.last_used = torch.zeros(batch, keys, device=device, dtype=torch.long)
        self.inserted = torch.zeros_like(self.last_used)
        self.frequency = torch.zeros_like(self.last_used)
        self.time = 0

    def access(self, requested):
        self.time += 1
        hit = (self.slots == requested[:, None]).any(-1)
        self.last_used.scatter_(1, requested[:, None], self.time)
        self.frequency.scatter_add_(1, requested[:, None], torch.ones_like(requested[:, None]))
        candidates = torch.cat((self.slots.clamp_min(0), requested[:, None]), -1)
        age = self.time - self.last_used.gather(1, candidates)
        frequency = self.frequency.gather(1, candidates)
        full_miss = ~hit & (self.slots >= 0).all(-1)
        return hit, full_miss, candidates, age, frequency

    def commit(self, requested, hit, victim, value=None):
        empty = (self.slots < 0).any(-1)
        location = torch.where(empty, (self.slots < 0).long().argmax(-1), victim)
        admitted = ~hit & (location < self.slots.size(1))
        rows = admitted.nonzero().flatten()
        self.slots[rows, location[rows]] = requested[rows]
        if value is not None:
            self.values[rows, location[rows]] = value[rows]
        self.inserted[rows, requested[rows]] = self.time


class KeyValueSource:
    """Immutable synthetic source; cache eviction never changes source values."""

    def __init__(self, values):
        if values.ndim != 2:
            raise ValueError("Source expects [batch, keys] values")
        self.values = values.detach().clone()

    def read(self, rows, keys):
        return self.values[rows, keys]


def oracle_victim(candidates, future):
    """Belady with bypass; this function is never called by learned inference."""
    if future.size(1) == 0:
        return torch.zeros(candidates.size(0), dtype=torch.long, device=candidates.device)
    matches = candidates[:, :, None] == future[:, None]
    distances = torch.where(matches, torch.arange(future.size(1), device=future.device),
                            future.size(1)).amin(-1)
    return distances.argmax(-1)


def workload(batch, length, keys, seed, switch_every=64):
    """Two latent hot keys, 75% hot requests, and occasional session changes."""
    rng = random.Random(seed)
    rows = []
    for _ in range(batch):
        row = []
        hot = rng.sample(range(keys), 2)
        for step in range(length):
            if step and step % switch_every == 0:
                hot = rng.sample(range(keys), 2)
            row.append(rng.choice(hot) if rng.random() < 0.75 else rng.randrange(keys))
        rows.append(row)
    return torch.tensor(rows)


def rollout(model, requests, capacity, strategy="learned", supervise=False):
    controls, _ = model.encode(requests)
    cache = WorkingSet(requests.size(0), capacity, model.keys, requests.device)
    total_hits = requests.new_zeros((), dtype=torch.long)
    recoveries = requests.new_zeros((), dtype=torch.long)
    recovered = requests.new_zeros((), dtype=torch.long)
    seen = torch.zeros(requests.size(0), model.keys, dtype=torch.bool, device=requests.device)
    source = KeyValueSource(torch.arange(model.keys, device=requests.device)[None].expand(requests.size(0), -1) + 1000)
    losses = []
    supervised_decisions = 0
    for step in range(requests.size(1)):
        requested = requests[:, step]
        hit, full_miss, candidates, age, frequency = cache.access(requested)
        total_hits += hit.sum()
        prior = seen.gather(1, requested[:, None]).squeeze(1)
        recoveries += (~hit & prior).sum()
        location = (cache.slots == requested[:, None]).long().argmax(-1)
        value = cache.values.gather(1, location[:, None]).squeeze(1).clone()
        missed_rows = (~hit).nonzero().flatten()
        value[missed_rows] = source.read(missed_rows, requested[missed_rows])
        recovered += ((value == requested + 1000) & ~hit & prior).sum()
        if strategy in ("learned", "learned_no_state"):
            control = controls[:, step] if strategy == "learned" else torch.zeros_like(controls[:, step])
            logits = model(control, candidates, age, frequency)
            victim = logits.argmax(-1)
            if supervise and full_miss.any() and step + 1 < requests.size(1):
                target = oracle_victim(candidates, requests[:, step + 1:])
                losses.append(nn.functional.cross_entropy(logits[full_miss], target[full_miss], reduction="sum"))
                supervised_decisions += int(full_miss.sum())
        elif strategy == "oracle":
            victim = oracle_victim(candidates, requests[:, step + 1:])
        elif strategy == "lru":
            victim = age[:, :-1].argmax(-1)
        elif strategy == "fifo":
            victim = cache.inserted.gather(1, candidates[:, :-1]).argmin(-1)
        elif strategy == "lfu_bypass":
            # Same admission bypass as the learned policy; oldest breaks ties.
            victim = (-frequency.float() + age.float() * 1e-6).argmax(-1)
        else:
            raise ValueError("Unknown cache strategy")
        cache.commit(requested, hit, victim, value)
        rows, columns = (cache.slots >= 0).nonzero(as_tuple=True)
        seen[rows, cache.slots[rows, columns]] = True
    report = {"hit_rate": total_hits.item() / requests.numel(),
              "external_reads": requests.numel() - total_hits.item(),
              "requests": requests.numel(), "rereads_after_eviction": recoveries.item(),
              "source_recovery_successes": recovered.item()}
    loss = sum(losses) / max(1, supervised_decisions) if losses else controls.sum() * 0
    return loss, report


@torch.no_grad()
def evaluate(model, capacity, seed, batch=64, length=128):
    model.eval()
    results = {}
    for name, horizon, switch in (("held_out", length, 64),
                                  ("longer_history", length * 4, 64),
                                  ("faster_switch", length, 16)):
        requests = workload(batch, horizon, model.keys, seed, switch).to(next(model.parameters()).device)
        results[name] = {strategy: rollout(model, requests, capacity, strategy)[1]
                         for strategy in ("learned", "learned_no_state", "lru", "fifo", "lfu_bypass", "oracle")}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--capacity", type=int, default=3)
    parser.add_argument("--keys", type=int, default=16)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--length", type=int, default=96)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--evaluate-checkpoint", type=Path,
                        help="Independently reload a policy and evaluate; perform no training")
    args = parser.parse_args()
    if min(args.steps, args.width, args.batch_size) < 1 or args.length < 2 or args.keys < 3 or not 1 <= args.capacity < args.keys:
        parser.error("Positive steps/width/batch, length >= 2, keys >= 3, capacity < keys required")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output must be empty")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.evaluate_checkpoint:
        checkpoint = torch.load(args.evaluate_checkpoint, map_location=args.device, weights_only=True)
        model = EvictionPolicy(checkpoint["keys"], checkpoint["width"]).to(args.device)
        model.load_state_dict(checkpoint["model"])
        report = {"checkpoint": str(args.evaluate_checkpoint), "evaluation_seed": args.seed + 1_000_000,
                  "capacity": checkpoint["capacity"], "keys": checkpoint["keys"],
                  "training_seed": checkpoint["seed"], "training_steps": checkpoint["steps"],
                  "limitation": "Synthetic key locality only, fixed key space metadata; oracle sees future; recovery is deterministic; no FineWeb integration or commonsense claim.",
                  "after": evaluate(model, checkpoint["capacity"], args.seed + 1_000_000)}
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        return
    model = EvictionPolicy(args.keys, args.width).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    before = evaluate(model, args.capacity, args.seed + 1_000_000)
    started = time.monotonic()
    for step in range(args.steps):
        model.train()
        requests = workload(args.batch_size, args.length, args.keys, args.seed + step).to(args.device)
        optimizer.zero_grad()
        loss, _ = rollout(model, requests, args.capacity, supervise=True)
        controls, _ = model.encode(requests[:, :-1])
        loss = loss + 0.2 * nn.functional.cross_entropy(model.next_key(controls).flatten(0, 1), requests[:, 1:].flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 50 == 0:
            print(json.dumps({"step": step + 1, "loss": loss.item()}), flush=True)
    after = evaluate(model, args.capacity, args.seed + 1_000_000)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "keys": args.keys, "width": args.width,
                "capacity": args.capacity, "seed": args.seed, "steps": args.steps}, args.output / "checkpoint.pt")
    report = {"seed": args.seed, "steps": args.steps, "capacity": args.capacity,
              "keys": args.keys, "seconds": time.monotonic() - started,
              "before": before, "after": after,
              "limitation": "Synthetic key locality only; future labels train eviction, never learned inference. Oracle has future access. Recovery is deterministic. Not integrated with FineWeb observer and not evidence of commonsense."}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
