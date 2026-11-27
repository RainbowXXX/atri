"""Bounded observed-text cache with a causal, source-ID-independent LSTM policy."""

import argparse
from copy import copy
from dataclasses import replace
import json
from pathlib import Path
import random

import torch
from torch import nn

from .forgetting import oracle_victim
from .precision_observer import load_policy as load_detail_policy
from .qa import answer_f1, normalized, read_split
from .semantic_observer import device_for, supported
from .span_reader import load_reader
from .token_observer import TokenObservedQA, catalog, encoded_rows, load_query
from .train_semantics import digest


class TextEviction(nn.Module):
    def __init__(self, dimension=128, width=32):
        super().__init__()
        self.dimension, self.width = dimension, width
        self.input = nn.Sequential(nn.RMSNorm(dimension), nn.Linear(dimension, width))
        self.recurrent = nn.LSTM(width, width, batch_first=True)
        self.key = nn.Sequential(nn.RMSNorm(dimension), nn.Linear(dimension, width))
        self.victim = nn.Sequential(nn.Linear(2 * width + 2, width), nn.SiLU(), nn.Linear(width, 1))

    def encode(self, queries, state=None):
        return self.recurrent(self.input(queries), state)

    def forward(self, control, keys, age, frequency):
        features = torch.stack((age.float().log1p(), frequency.float().log1p()), -1)
        return self.victim(torch.cat((control[:, None].expand(-1, keys.size(1), -1),
                                      self.key(keys), features), -1)).squeeze(-1)


class Slots:
    """All mutable access metadata has size batch * capacity, independent of archive."""
    def __init__(self, batch, capacity, device):
        if min(batch, capacity) < 1:
            raise ValueError("Positive batch and capacity required")
        self.ids = torch.full((batch, capacity), -1, dtype=torch.long, device=device)
        self.last = torch.zeros_like(self.ids)
        self.frequency = torch.zeros_like(self.ids)
        self.inserted = torch.zeros_like(self.ids)
        self.time = 0

    def access(self, requested):
        self.time += 1
        match = self.ids == requested[:, None]
        self.last[match] = self.time
        self.frequency += match.long()
        hit = match.any(-1)
        candidates = torch.cat((self.ids, requested[:, None]), -1)
        age = torch.cat((self.time - self.last, torch.zeros_like(requested[:, None])), -1)
        frequency = torch.cat((self.frequency, torch.ones_like(requested[:, None])), -1)
        return hit, ~hit & (self.ids >= 0).all(-1), candidates, age, frequency

    def commit(self, requested, hit, victim):
        empty = self.ids < 0
        location = torch.where(empty.any(-1), empty.long().argmax(-1), victim)
        admitted = ~hit & (location < self.ids.size(1))
        rows = admitted.nonzero().flatten()
        columns = location[rows]
        self.ids[rows, columns] = requested[rows]
        self.last[rows, columns] = self.time
        self.inserted[rows, columns] = self.time
        self.frequency[rows, columns] = 1


def victim_for(policy, control, keys, slots, candidates, age, frequency, strategy):
    if strategy in ("learned", "no_state"):
        if strategy == "no_state":
            control = torch.zeros_like(control)
        logits = policy(control, keys[candidates.clamp_min(0)], age, frequency)
        return logits.argmax(-1), logits
    if strategy == "lru":
        victim = age[:, :-1].argmax(-1)
    elif strategy == "fifo":
        victim = slots.inserted.argmin(-1)
    elif strategy == "lfu_bypass":
        victim = (-frequency.float() + age.float() * 1e-6).argmax(-1)
    else:
        raise ValueError("Unknown strategy")
    return victim, None


class CachedTextSource:
    """Cache delivered packets, leaving the immutable archive and its index intact."""
    def __init__(self, source, policy, capacity=8, strategy="learned"):
        if policy.dimension != source.controller.width:
            raise ValueError("Policy/query dimension differs")
        if strategy not in ("learned", "no_state", "lru", "fifo", "lfu_bypass"):
            raise ValueError("Unknown strategy")
        self.archive, self.policy, self.strategy = source, policy.eval(), strategy
        self.slots = Slots(1, capacity, next(policy.parameters()).device)
        self.packets, self.state, self.read_log = {}, None, []
        self.invalidation_log = []

    def invalidate(self, source):
        """Release every resident slot for a changed source, preserving policy history."""
        match = self.slots.ids == source
        removed = self.packets.pop(source, None) is not None
        self.slots.ids[match] = -1
        for values in (self.slots.last, self.slots.frequency, self.slots.inserted):
            values[match] = 0
        self.invalidation_log.append({"source": source, "resident_packet_removed": removed})

    @property
    def keys(self):
        return self.archive.keys

    def append(self, text, features):
        return self.archive.append(text, features)

    @torch.no_grad()
    def observe(self, vector, source=None):
        if (vector.ndim != 1 or vector.numel() != getattr(self.archive, 'vector_width', self.policy.dimension + 1)
                or not vector.isfinite().all()):
            raise ValueError("Finite semantic query and precision coordinate required")
        if not self.keys:
            return None
        keys = torch.stack(self.keys)
        scores = keys @ vector[:self.policy.dimension]
        source = scores.argmax().item() if source is None else source
        if not isinstance(source, int) or not 0 <= source < len(self.keys):
            raise ValueError("Unknown source")
        fine = bool(vector[-1] > .5)
        requested = torch.tensor([source], device=keys.device)
        control, self.state = self.policy.encode(vector[None, None, :self.policy.dimension], self.state)
        hit, _, candidates, age, frequency = self.slots.access(requested)
        previous = self.packets.get(source)
        if previous is not None and hasattr(self.archive, "packet_version") and previous.version != self.archive.packet_version(source):
            self.invalidate(source)
            previous = None
            hit = torch.zeros_like(hit)
            # Rebuild candidate IDs/statistics after releasing a stale slot.
            candidates = torch.cat((self.slots.ids, requested[:, None]), -1)
            age = torch.cat((self.slots.time - self.slots.last, torch.zeros_like(requested[:, None])), -1)
            frequency = torch.cat((self.slots.frequency, torch.ones_like(requested[:, None])), -1)
        limit = self.archive.full_limit if fine else self.archive.coarse_limit
        satisfied = previous is not None and len(previous.tokens) >= min(limit, previous.full_length)
        regional = getattr(self.archive, 'region', None) is not None
        if regional:
            start, stop = self.archive.requested_range(vector, source)
            satisfied = (previous is not None and previous.token_start <= start
                         and previous.token_start + len(previous.tokens) >= stop)
        if satisfied and regional:
            local_start, local_stop = start-previous.token_start, stop-previous.token_start
            offsets = previous.offsets[local_start:local_stop]
            left, right = min(a for a, _ in offsets), max(b for _, b in offsets)
            char_start = previous.char_start + left
            packet = replace(previous, tokens=list(previous.tokens[local_start:local_stop]),
                             offsets=[(a-left, b-left) for a, b in offsets],
                             text=previous.text[left:right], score=float(scores[source]), fine=fine,
                             token_start=start, char_start=char_start,
                             feedback=tuple(f for f in previous.feedback
                                            if char_start <= f.start and f.end <= char_start + right-left))
            external_tokens = 0
        elif satisfied:
            tokens, offsets = previous.tokens[:limit], previous.offsets[:limit]
            packet = replace(previous, tokens=list(tokens), offsets=list(offsets),
                             text=previous.text[:max(b for _, b in offsets)], score=float(scores[source]), fine=fine,
                             feedback=tuple(f for f in previous.feedback if f.end <= max(b for _, b in offsets)))
            external_tokens = 0
        else:
            packet = self.archive.observe(vector, source)
            external_tokens = len(packet.tokens)
            # Own the cache payload; callers cannot mutate resident packets.
            stored = replace(packet, tokens=list(packet.tokens), offsets=list(packet.offsets))
            if bool(hit[0]):
                self.packets[source] = stored
            else:
                victim, _ = victim_for(self.policy, control[:, 0], keys, self.slots, candidates, age, frequency, self.strategy)
                self.slots.commit(requested, hit, victim)
                resident = set(self.slots.ids[0].tolist())
                self.packets = {key: value for key, value in self.packets.items() if key in resident}
                if source in resident:
                    self.packets[source] = stored
        self.read_log.append({"source": source, "fine": fine, "tokens": len(packet.tokens),
                              "source_id": packet.source_id, "version": packet.version,
                              "external_tokens": external_tokens, "cache_hit": satisfied,
                              "resident_sources": sorted(self.packets)})
        if regional:
            self.read_log[-1].update(start=packet.token_start, stop=packet.token_start+len(packet.tokens))
        return packet


@torch.no_grad()
def features(query, tokenizer, checkpoint, rows, batch_size=64):
    data = encoded_rows(rows, tokenizer, checkpoint["limits"])
    indices, _ = catalog(data)
    def encode(sequences, question):
        return torch.cat([query.vectors(sequences[i:i + batch_size], question)
                          for i in range(0, len(sequences), batch_size)])
    questions = encode(data["questions"], True)
    keys = encode([data["evidence"][i] for i in indices], False)
    selected = (questions @ keys.T).argmax(-1)
    return {"queries": questions.cpu(), "keys": keys.cpu(), "selected": selected.cpu(),
            "lengths": torch.tensor([len(data["evidence"][i]) for i in indices]), "indices": indices}


def traffic(data, batch, length, seed, switch=64, hot_probability=.75):
    """Synthetic sessions over actual model-selected text sources, without answer labels."""
    groups = {}
    for i, source in enumerate(data["selected"].tolist()):
        groups.setdefault(source, []).append(i)
    sources, rng, streams = list(groups), random.Random(seed), []
    for _ in range(batch):
        pool = rng.sample(sources, min(16, len(sources)))
        hot = rng.sample(pool, min(2, len(pool)))
        stream = []
        for step in range(length):
            if step and step % switch == 0:
                pool = rng.sample(sources, min(16, len(sources)))
                hot = rng.sample(pool, min(2, len(pool)))
            source = rng.choice(hot if rng.random() < hot_probability else pool)
            stream.append(rng.choice(groups[source]))
        streams.append(stream)
    return torch.tensor(streams)


def rollout(policy, data, streams, capacity, supervise=False, strategy="learned"):
    requests = data["selected"][streams]
    controls, _ = policy.encode(data["queries"][streams])
    slots = Slots(streams.size(0), capacity, requests.device)
    losses, decisions, hits, external = [], 0, 0, 0
    for step in range(streams.size(1)):
        requested = requests[:, step]
        hit, full_miss, candidates, age, frequency = slots.access(requested)
        hits += int(hit.sum())
        external += int(data["lengths"][requested[~hit]].sum())
        victim, logits = victim_for(policy, controls[:, step], data["keys"], slots, candidates, age, frequency, strategy)
        if supervise and full_miss.any() and step + 1 < streams.size(1):
            target = oracle_victim(candidates, requests[:, step + 1:])
            losses.append(nn.functional.cross_entropy(logits[full_miss], target[full_miss], reduction="sum"))
            decisions += int(full_miss.sum())
        slots.commit(requested, hit, victim)
    loss = sum(losses) / max(1, decisions) if losses else controls.sum() * 0
    return loss, {"hit_rate": hits / requests.numel(), "external_tokens": external, "requests": requests.numel()}


def load_policy(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("task") != "text_lstm_eviction":
        raise ValueError("Expected text eviction checkpoint")
    policy = TextEviction(checkpoint["dimension"], checkpoint["width"]).to(device)
    policy.load_state_dict(checkpoint["model"])
    return policy.eval(), checkpoint


def train(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output must be empty")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    query, tokenizer, checkpoint = load_query(args.query, device_for(args.device))
    rows = {split: supported(read_split(args.data, split)) for split in ("train", "development")}
    for split in rows:
        if digest(args.data / f"{split}.jsonl") != checkpoint["hashes"][split]:
            raise ValueError("Query supervision changed")
    data = {split: features(query, tokenizer, checkpoint, values) for split, values in rows.items()}
    del query
    policy = TextEviction(checkpoint["width"], args.width)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=.002)
    development = traffic(data["development"], 32, 128, args.seed + 1000000)
    args.output.mkdir(parents=True, exist_ok=True)
    best, history = float("inf"), []
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            policy.eval()
            with torch.no_grad():
                metrics = {strategy: rollout(policy, data["development"], development, args.capacity, strategy=strategy)[1]
                           for strategy in ("learned", "no_state", "lru", "fifo", "lfu_bypass")}
            history.append({"step": step, "development": metrics})
            print(json.dumps(history[-1]), flush=True)
            if metrics["learned"]["external_tokens"] < best:
                best = metrics["learned"]["external_tokens"]
                torch.save({"task": "text_lstm_eviction", "model": policy.state_dict(), "dimension": policy.dimension,
                            "width": args.width, "capacity": args.capacity, "step": step, "seed": args.seed,
                            "query_sha256": digest(args.query), "query_hashes": checkpoint["hashes"],
                            "traffic": {"pool": 16, "hot": 2, "hot_probability": .75, "switch": 64}}, args.output / "checkpoint.pt")
        if step == args.steps:
            break
        policy.train()
        streams = traffic(data["train"], 16, 96, args.seed + step)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = rollout(policy, data["train"], streams, args.capacity, supervise=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.)
        optimizer.step()
    (args.output / "metrics.json").write_text(json.dumps({"history": history}, indent=2) + "\n")


def evaluate(args):
    device = device_for(args.device)
    query, tokenizer, checkpoint = load_query(args.query, device)
    reader, _, reader_checkpoint = load_reader(args.reader, device)
    policy, policy_checkpoint = load_policy(args.checkpoint, device)
    if policy_checkpoint["query_sha256"] != digest(args.query) or policy_checkpoint["query_hashes"] != checkpoint["hashes"]:
        raise ValueError("Eviction/query provenance differs")
    detail, detail_checkpoint, coarse_limit = None, None, 64
    if args.precision_policy:
        detail, detail_checkpoint = load_detail_policy(args.precision_policy, device)
        detail.requires_grad_(False)
        metadata = detail_checkpoint["metadata"]
        if (metadata["observer_sha256"] != digest(args.query) or metadata["reader_sha256"] != digest(args.reader)
                or metadata["core_sha256"] != checkpoint["hashes"]["core"]
                or metadata["limits"] != reader_checkpoint["limits"]
                or detail_checkpoint["query_width"] != query.width
                or metadata["splits"]["validation"]["data_sha256"] != digest(args.data / "validation.jsonl")):
            raise ValueError("Precision component/data provenance differs")
        coarse_limit = metadata["coarse_limit"]
    rows = supported(read_split(args.data, "validation"))
    from .semantic_observer import support_identity
    identities = {support_identity(row["support"]) for row in rows}
    for split in ("train", "development"):
        if digest(args.data / f"{split}.jsonl") != checkpoint["hashes"][split]:
            raise ValueError("Supervision changed")
        if identities & {support_identity(row["support"]) for row in supported(read_split(args.data, split))}:
            raise ValueError("Validation overlaps supervision")
    data = features(query, tokenizer, checkpoint, rows)
    modules = (query, reader, policy) if detail is None else (query, reader, policy, detail)
    before = [{name: value.detach().cpu().clone() for name, value in module.state_dict().items()} for module in modules]
    policy.requires_grad_(False)
    reports = {}
    template = TokenObservedQA(query, tokenizer, checkpoint, reader, reader_checkpoint, coarse_limit)
    for i in data["indices"]:
        template.ingest(rows[i]["support"])
    for name, switch, hot in (("locality", 64, .75), ("fast_switch", 16, .75), ("low_locality", 64, 0.)):
        streams = traffic(data, args.episodes, args.length, args.seed + 2000000, switch, hot)
        reports[name] = {}
        reference = None
        for strategy in ("uncached", "learned", "no_state", "lru", "fifo", "lfu_bypass"):
            records, read_tokens, hits, recoveries, recovered, external = [], 0, 0, 0, 0, 0
            deliveries = []
            for episode, stream in enumerate(streams.tolist()):
                pipeline = TokenObservedQA(query, tokenizer, checkpoint, reader, reader_checkpoint, coarse_limit)
                # Each session gets its own delivery log/cache over the same immutable index.
                archive = copy(template.source)
                archive.read_log = []
                pipeline.source = archive
                if strategy != "uncached":
                    pipeline.source = CachedTextSource(archive, policy, policy_checkpoint["capacity"], strategy)
                ever_resident = set()
                for position, i in enumerate(stream):
                    start = len(pipeline.source.read_log)
                    answer = (pipeline.answer(rows[i]["question"], fine=True) if detail is None
                              else pipeline.adaptive_answer(rows[i]["question"], detail, detail_checkpoint))
                    expected = int(data["selected"][i])
                    assert answer["source"] == expected, "Live selection differs"
                    read_tokens += answer.get("reader_evidence_tokens", answer["tokens"])
                    events = pipeline.source.read_log[start:]
                    if strategy != "uncached":
                        hits += sum(int(event["cache_hit"]) for event in events)
                        if expected in ever_resident and not events[0]["cache_hit"]:
                            recoveries += 1
                            recovered += int(answer["source"] == expected)
                        for event in events:
                            ever_resident.update(event["resident_sources"])
                        assert len(pipeline.source.packets) <= policy_checkpoint["capacity"]
                    deliveries.extend({"episode": episode, "position": position, "observation": observation, **event,
                                       "external_tokens": event.get("external_tokens", event["tokens"])}
                                      for observation, event in enumerate(events))
                    records.append({"episode": len(records) // args.length, "position": position, "id": rows[i]["id"],
                                    "source": expected, "answer": answer["answer"], "target": rows[i]["answer"],
                                    "upgrade": answer.get("upgrade", False)})
                assert sum(event["tokens"] for event in archive.read_log) == (sum(event["external_tokens"] for event in pipeline.source.read_log) if strategy != "uncached" else sum(event["tokens"] for event in pipeline.source.read_log))
                external += sum(event["tokens"] for event in archive.read_log)
            if reference is None:
                reference = records
            assert records == reference, "Cache changed reader answers or source selections"
            report = {"requests": len(records), "exact_match": sum(normalized(row["answer"]) == normalized(row["target"]) for row in records) / len(records),
                      "f1": sum(answer_f1(row["answer"], row["target"]) for row in records) / len(records),
                      "reader_evidence_tokens": read_tokens, "external_tokens": external, "cache_hit_rate": hits / len(deliveries),
                      "observations": len(deliveries), "upgrades": sum(row["upgrade"] for row in records),
                      "rereads_after_eviction": recoveries, "source_recoveries": recovered, "answers_match_uncached": True,
                      "records": records, "deliveries": deliveries}
            reports[name][strategy] = report
            print(json.dumps({"workload": name, "strategy": strategy, **{key: value for key, value in report.items() if key not in ("records", "deliveries")}}), flush=True)
    unchanged = all(torch.equal(value.detach().cpu(), old[name]) for module, old in zip(modules, before, strict=True) for name, value in module.state_dict().items())
    assert unchanged, "Evaluation changed parameters"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"measurements": reports, "parameters_unchanged": unchanged,
                                      "policy_sha256": digest(args.checkpoint), "query_sha256": digest(args.query),
                                      "reader_sha256": digest(args.reader), "validation_sha256": digest(args.data / "validation.jsonl"),
                                      "precision_policy_sha256": digest(args.precision_policy) if args.precision_policy else None,
                                      "limitation": "Synthetic locality of real model-selected text requests; frozen reader; archive indexing remains; no commonsense or online fact-learning claim."}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--steps", type=int, default=300)
    training.add_argument("--eval-every", type=int, default=50)
    training.add_argument("--width", type=int, default=32)
    training.add_argument("--capacity", type=int, default=8)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--reader", type=Path, required=True)
    evaluation.add_argument("--precision-policy", type=Path)
    evaluation.add_argument("--episodes", type=int, default=4)
    evaluation.add_argument("--length", type=int, default=128)
    for command in (training, evaluation):
        command.add_argument("--query", type=Path, required=True)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="auto")
        command.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name in ("steps", "eval_every", "width", "capacity", "episodes", "length"):
        if hasattr(args, name) and getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    {"train": train, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
