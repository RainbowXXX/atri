"""Causal query observer, bounded working memory and online LSTM adaptation.

This end-to-end prototype uses randomized versioned facts so information flow
and learning can be measured without interpreting prose.  Modality adapters
return either a coarse payload or a fine payload.  The observer emits a vector
query for source selection and a learned precision decision, the LSTM reasons
over only selected observations, and a session-local adapter learns explicit
feedback after each answer is scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor, nn


class ModalityEncoder(Protocol):
    """Contract for text, image, audio or structured payload adapters."""

    def encode_coarse(self, payload: Tensor) -> Tensor: ...

    def encode_fine(self, payload: Tensor) -> Tensor: ...


class VectorEncoder(nn.Module):
    """Reference coarse/fine endpoint used by this synthetic experiment."""

    def __init__(self, coarse_size: int, fine_size: int, width: int):
        super().__init__()
        self.coarse_size, self.fine_size = coarse_size, fine_size
        self.coarse = nn.Linear(coarse_size, width)
        self.fine = nn.Linear(fine_size, width)

    def encode_coarse(self, payload: Tensor) -> Tensor:
        value = payload.reshape(-1).float()
        if value.numel() != self.coarse_size:
            raise ValueError("coarse payload shape does not match the encoder")
        return self.coarse(value)

    def encode_fine(self, payload: Tensor) -> Tensor:
        value = payload.reshape(-1).float()
        if value.numel() != self.fine_size:
            raise ValueError("fine payload shape does not match the encoder")
        return self.fine(value)


@dataclass(frozen=True)
class Event:
    key: int
    version: int
    payload: Tensor
    coarse_payload: Tensor
    modality: str = "vector"


class EventLog:
    """Append-only evidence source. Publishing a correction adds a new version."""

    def __init__(self):
        self._events: list[Event] = []

    def publish(self, key: int, payload: Tensor, coarse_payload: Tensor,
                version: int = 0, modality: str = "vector") -> None:
        if (key < 0 or version < 0 or payload.ndim != 1 or coarse_payload.ndim != 1
                or not payload.isfinite().all() or not coarse_payload.isfinite().all()):
            raise ValueError("Invalid event key, version or payload")
        current = self.latest(key)
        if current is not None and version <= current.version:
            raise ValueError("Event version must increase monotonically")
        self._events.append(Event(key, version, payload.detach().clone(),
                                  coarse_payload.detach().clone(), modality))

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._copy(event) for event in self._events)

    @staticmethod
    def _copy(event: Event) -> Event:
        return Event(event.key, event.version, event.payload.clone(), event.coarse_payload.clone(), event.modality)

    def latest(self, key: int) -> Event | None:
        for event in reversed(self._events):
            if event.key == key:
                return self._copy(event)
        return None

    def latest_events(self) -> list[Event]:
        latest: dict[int, Event] = {}
        for event in self._events:
            latest[event.key] = event
        return [self._copy(latest[key]) for key in sorted(latest)]


@dataclass
class WorkingMemory:
    """Fixed-size active set; slots retain only evidence actually observed."""

    keys: Tensor
    versions: Tensor
    representation: Tensor
    precision: Tensor
    inserted_at: Tensor
    last_used: Tensor
    frequency: Tensor

    @classmethod
    def empty(cls, capacity: int, width: int, device: torch.device) -> "WorkingMemory":
        if min(capacity, width) < 1:
            raise ValueError("Working memory needs positive capacity and width")
        return cls(torch.full((capacity,), -1, dtype=torch.long, device=device),
                   torch.full((capacity,), -1, dtype=torch.long, device=device),
                   torch.zeros(capacity, width, device=device),
                   torch.zeros(capacity, device=device),
                   torch.zeros(capacity, device=device),
                   torch.zeros(capacity, device=device),
                   torch.zeros(capacity, device=device))

    def invalidate_versions(self, source: EventLog) -> int:
        invalidated = 0
        for slot, key in enumerate(self.keys.tolist()):
            if key < 0:
                continue
            event = source.latest(key)
            if event is None or event.version != int(self.versions[slot]):
                self.keys[slot] = -1
                self.versions[slot] = -1
                self.precision[slot] = 0
                self.inserted_at[slot] = 0
                self.last_used[slot] = 0
                self.frequency[slot] = 0
                invalidated += 1
        return invalidated

    def find(self, key: int) -> int | None:
        slots = (self.keys == key).nonzero(as_tuple=False).flatten()
        return int(slots[0]) if slots.numel() else None

    def store(self, slot: int, event: Event, representation: Tensor,
              precision: float, step: int) -> None:
        if not 0 <= slot < len(self.keys):
            raise IndexError("working-memory slot outside capacity")
        self.keys[slot] = event.key
        self.versions[slot] = event.version
        self.representation[slot] = representation.detach()
        self.precision[slot] = precision
        self.inserted_at[slot] = step
        self.last_used[slot] = step
        self.frequency[slot] = 1


class SessionAdapter(nn.Module):
    """Small session-local correction; it never mutates the shared model."""

    def __init__(self, classes: int, rank: int = 8):
        super().__init__()
        rank = min(classes, rank)
        self.down = nn.Linear(classes, rank, bias=False)
        self.up = nn.Linear(rank, classes, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, logits: Tensor) -> Tensor:
        return logits + self.up(self.down(logits.detach()))


@dataclass
class StepResult:
    logits: Tensor
    query_vector: Tensor
    precision_request: Tensor
    source_scores: Tensor
    selected_keys: Tensor
    detail: int
    external_reads: int
    cache_hit: bool
    stale_invalidations: int
    writer_logits: Tensor
    retrieval_loss: Tensor
    observed_target: bool


class AdaptiveAgent(nn.Module):
    """Query vector, learned coarse/fine observation, LSTM reasoner, learned writer."""

    def __init__(self, keys: int = 8, coarse_size: int = 4, fine_size: int = 8,
                 width: int = 48, capacity: int = 2, classes: int = 8,
                 modality_encoders: dict[str, nn.Module] | None = None):
        super().__init__()
        if min(keys, coarse_size, fine_size, width, capacity, classes) < 1 or capacity > keys:
            raise ValueError("Invalid model dimensions")
        self.keys, self.coarse_size, self.fine_size = keys, coarse_size, fine_size
        self.width, self.capacity, self.classes = width, capacity, classes
        self.modality_encoders = nn.ModuleDict(modality_encoders or {
            "vector": VectorEncoder(coarse_size, fine_size, width)})
        if len(self.modality_encoders) == 0:
            raise ValueError("Register at least one input modality")
        self.key_embedding = nn.Embedding(keys, width)
        self.mode_embedding = nn.Embedding(2, width)
        self.query = nn.Sequential(nn.Linear(width * 3, width), nn.Tanh(), nn.Linear(width, width))
        self.detail_policy = nn.Linear(width, 1)
        self.reasoner = nn.LSTM(width * 3 + 2, width, batch_first=True)
        self.answer = nn.Linear(width, classes)
        # One action per resident slot and a final bypass action.
        self.writer = nn.Sequential(nn.Linear(width * 2 + 3, width), nn.SiLU(), nn.Linear(width, 1))

    def encode_event(self, event: Event, detail: int) -> Tensor:
        if event.modality not in self.modality_encoders:
            raise ValueError(f"No encoder for modality {event.modality!r}")
        encoder = self.modality_encoders[event.modality]
        device = next(self.parameters()).device
        payload = event.payload if detail else event.coarse_payload
        return (encoder.encode_fine(payload.to(device)) if detail
                else encoder.encode_coarse(payload.to(device)))

    def _query_and_select(self, key: int, mode: int, previous: Tensor, source: EventLog):
        events = source.latest_events()
        if not events:
            raise ValueError("Cannot observe from an empty event log")
        device = previous.device
        key_token = torch.tensor([key], device=device)
        mode_token = torch.tensor([mode], device=device)
        key_repr = self.key_embedding(key_token)
        mode_repr = self.mode_embedding(mode_token)
        query_vector = self.query(torch.cat((key_repr, mode_repr, previous), -1))[0]
        available_keys = torch.tensor([event.key for event in events], device=device)
        scores = (nn.functional.normalize(query_vector, dim=-1) *
                  nn.functional.normalize(self.key_embedding(available_keys), dim=-1)).sum(-1) * 8
        chosen_indices = scores.topk(min(self.capacity, len(events))).indices
        chosen = [events[int(i)] for i in chosen_indices]
        # Selection is hard and bounded at inference and training; selected
        # scores stay differentiable to train query ranking.
        weights = torch.softmax(scores[chosen_indices], -1)
        raw_precision = self.detail_policy(query_vector).sigmoid().squeeze(-1)
        hard_precision = (raw_precision >= .5).float()
        precision = (hard_precision + raw_precision - raw_precision.detach()
                     if self.training else hard_precision)
        return query_vector, raw_precision, precision, scores, chosen, weights, key_repr, mode_repr

    def _writer_scores(self, previous: Tensor, memory: WorkingMemory, incoming: int, step: int) -> Tensor:
        device = previous.device
        occupied = memory.keys >= 0
        safe_keys = memory.keys.clamp_min(0)
        age = torch.where(occupied, step - memory.last_used,
                          torch.full_like(memory.last_used, step + 1)).float()
        features = torch.cat((previous.expand(self.capacity, -1), self.key_embedding(safe_keys),
                              age[:, None], memory.frequency[:, None], occupied[:, None].float()), -1)
        resident_logits = self.writer(features).squeeze(-1)
        candidate_features = torch.cat((previous[0], self.key_embedding.weight[incoming],
                                        previous.new_tensor([0., 1., 0.])), -1)[None]
        bypass_logit = self.writer(candidate_features).squeeze(-1)
        return torch.cat((resident_logits, bypass_logit))

    @staticmethod
    def oracle_writer_target(memory: WorkingMemory, incoming: int,
                             future: list[int]) -> int | None:
        """Future-aware training label only; it is not used by inference."""
        if (memory.keys < 0).any():
            return int((memory.keys < 0).nonzero(as_tuple=False)[0])
        if incoming in memory.keys.tolist():
            return None
        next_use = []
        for key in memory.keys.tolist():
            occurrences = [i for i, item in enumerate(future) if item == key]
            next_use.append(occurrences[0] if occurrences else len(future) + 1)
        incoming_occurrences = [i for i, item in enumerate(future) if item == incoming]
        incoming_next = incoming_occurrences[0] if incoming_occurrences else len(future) + 1
        victim = max(range(len(next_use)), key=next_use.__getitem__)
        return len(memory.keys) if incoming_next >= next_use[victim] else victim

    def step(self, key: int, mode: int, source: EventLog, memory: WorkingMemory,
             hidden: tuple[Tensor, Tensor] | None = None, *, step: int = 0,
             eviction: str = "learned", adapter: SessionAdapter | None = None) -> tuple[StepResult, tuple[Tensor, Tensor]]:
        """Return a prediction, then allow the caller to supply later feedback."""
        if not (0 <= key < self.keys and mode in (0, 1)):
            raise ValueError("Query key or mode is out of range")
        if eviction not in {"learned", "lru", "fifo", "no_cache"}:
            raise ValueError("Unknown eviction strategy")
        device = next(self.parameters()).device
        stale_invalidations = memory.invalidate_versions(source)
        previous = hidden[0][-1] if hidden is not None else torch.zeros(1, self.width, device=device)
        (query_vector, raw_precision, precision, scores, selected, weights,
         key_repr, mode_repr) = self._query_and_select(key, mode, previous, source)
        representations = []
        target_cache_hit = False
        external_reads = 0
        target_slot = memory.find(key)
        target_event = source.latest(key)
        detail = int(raw_precision.detach() >= .5)
        for event in selected:
            resident = memory.find(event.key)
            if resident is not None and float(memory.precision[resident]) == detail:
                representation = memory.representation[resident].clone()
                memory.last_used[resident] = step
                memory.frequency[resident] += 1
                if event.key == key:
                    target_cache_hit = True
            else:
                # Payload data is touched only after its source ID wins top-k.
                representation = self.encode_event(event, detail)
                external_reads += 1
                if resident is not None:
                    memory.representation[resident] = representation.detach()
                    memory.precision[resident] = detail
                    memory.last_used[resident] = step
                    memory.frequency[resident] += 1
            representations.append(representation)
        summary = (weights[:, None] * torch.stack(representations)).sum(0)
        observed_target = any(event.key == key for event in selected)
        available_keys = [event.key for event in source.latest_events()]
        target_index = available_keys.index(key)
        retrieval_loss = nn.functional.cross_entropy(scores[None],
                                                      torch.tensor([target_index], device=device))
        reasoner_input = torch.cat((key_repr[0], mode_repr[0], summary, precision.reshape(1),
                                    torch.tensor([float(target_cache_hit or observed_target)], device=device)))[None, None]
        reasoned, next_hidden = self.reasoner(reasoner_input, hidden)
        logits = self.answer(reasoned[:, 0])
        if adapter is not None:
            logits = adapter(logits)

        writer_logits = self._writer_scores(previous, memory, key, step)
        if (target_event is not None and observed_target and not target_cache_hit
                and target_slot is None and eviction != "no_cache"):
            empty = (memory.keys < 0).nonzero(as_tuple=False).flatten()
            if empty.numel():
                destination = int(empty[0])
            elif eviction == "lru":
                destination = int(memory.last_used.argmin())
            elif eviction == "fifo":
                destination = int(memory.inserted_at.argmin())
            elif eviction == "learned":
                action = int(writer_logits.argmax())
                destination = action if action < self.capacity else -1
            else:
                destination = -1
            if destination >= 0:
                # Store the precision actually observed. A later precision
                # upgrade must re-read the immutable source.
                representation = representations[next(i for i, event in enumerate(selected) if event.key == key)]
                memory.store(destination, target_event, representation, float(detail), step)
        result = StepResult(logits, query_vector, raw_precision, scores, torch.tensor(
            [event.key for event in selected], device=device), detail, external_reads,
            target_cache_hit, stale_invalidations, writer_logits,
            retrieval_loss, observed_target)
        return result, next_hidden


def _make_episode(seed: int, *, keys: int = 8, steps: int = 24,
                 coarse_size: int = 4, fine_size: int = 8, correction: bool = True):
    rng = random.Random(seed)
    source = EventLog()
    labels: dict[int, int] = {}
    for key in range(keys):
        label = rng.randrange(fine_size)
        labels[key] = label
        fine = torch.nn.functional.one_hot(torch.tensor(label), fine_size).float()
        coarse = torch.nn.functional.one_hot(torch.tensor(label % coarse_size), coarse_size).float()
        source.publish(key, fine, coarse)
    requests: list[tuple[int, int]] = []
    hot = rng.sample(range(keys), 3)
    for index in range(steps):
        if index and index % 8 == 0:
            hot = rng.sample(range(keys), 3)
        key = rng.choice(hot) if rng.random() < .75 else rng.randrange(keys)
        mode = rng.randrange(2)  # 0: broad/coarse question, 1: exact/fine question
        requests.append((key, mode))
    corrections = []
    if correction:
        at = steps // 2
        key = rng.randrange(keys)
        replacement = (labels[key] + rng.randrange(1, fine_size)) % fine_size
        fine = torch.nn.functional.one_hot(torch.tensor(replacement), fine_size).float()
        coarse = torch.nn.functional.one_hot(torch.tensor(replacement % coarse_size), coarse_size).float()
        corrections.append((at, key, fine, coarse, replacement))
    return source, requests, corrections


def _target(source: EventLog, key: int, mode: int, classes: int) -> int:
    event = source.latest(key)
    if event is None:
        raise ValueError("Requested key has no published source")
    label = int(event.payload.argmax())
    return label if mode else int(event.coarse_payload.argmax())


def _run_training_episode(model: AdaptiveAgent, seed: int, device: str = "cpu") -> Tensor:
    source, requests, corrections = _make_episode(seed, correction=(seed % 3 == 0))
    memory = WorkingMemory.empty(model.capacity, model.width, torch.device(device))
    hidden = None
    correction_at = {item[0]: item[1:] for item in corrections}
    losses = []
    for index, (key, mode) in enumerate(requests):
        if index in correction_at:
            corrected_key, fine, coarse, _ = correction_at[index]
            old = source.latest(corrected_key)
            source.publish(corrected_key, fine, coarse, old.version + 1)
        memory.invalidate_versions(source)
        full_miss = memory.find(key) is None and bool((memory.keys >= 0).all())
        oracle = model.oracle_writer_target(memory, key, [next_key for next_key, _ in requests[index + 1:]])
        target = torch.tensor([_target(source, key, mode, model.classes)], device=device)
        result, hidden = model.step(key, mode, source, memory, hidden, step=index)
        losses.append(nn.functional.cross_entropy(result.logits, target))
        losses.append(.25 * result.retrieval_loss)
        detail_target = torch.tensor(float(mode), device=device)
        losses.append(.2 * nn.functional.binary_cross_entropy(result.precision_request, detail_target))
        if full_miss and oracle is not None:
            losses.append(.15 * nn.functional.cross_entropy(
                result.writer_logits[None], torch.tensor([oracle], device=device)))
    return torch.stack(losses).mean()


def train_agent(steps: int = 800, seed: int = 42, device: str = "cpu") -> AdaptiveAgent:
    torch.manual_seed(seed)
    model = AdaptiveAgent().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for update in range(steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = _run_training_episode(model, seed + update, device)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite adaptive-agent loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if (update + 1) % 100 == 0:
            print(json.dumps({"episode": update + 1, "loss": loss.item()}), flush=True)
    return model


def run_episode(model: AdaptiveAgent, seed: int, *, eviction: str = "learned",
                online: bool = False, remapping: list[int] | None = None,
                correction: bool = True):
    model.eval()
    source, requests, corrections = _make_episode(seed, correction=correction)
    device = next(model.parameters()).device
    memory = WorkingMemory.empty(model.capacity, model.width, device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 900000)
        adapter = SessionAdapter(model.classes).to(device) if online else None
    optimizer = torch.optim.SGD(adapter.parameters(), lr=.25) if adapter is not None else None
    hidden, records = None, []
    correction_at = {item[0]: item[1:] for item in corrections}
    for index, (key, mode) in enumerate(requests):
        if index in correction_at:
            corrected_key, fine, coarse, _ = correction_at[index]
            old = source.latest(corrected_key)
            source.publish(corrected_key, fine, coarse, old.version + 1)
        target = _target(source, key, mode, model.classes)
        target = remapping[target] if remapping is not None else target
        with torch.no_grad():
            result, hidden = model.step(key, mode, source, memory, hidden, step=index,
                                        eviction=eviction)
        scored_logits = adapter(result.logits.detach()) if adapter is not None else result.logits
        prediction = int(scored_logits.argmax(-1))
        records.append({"step": index, "key": key, "mode": mode, "target": target,
                        "prediction": prediction, "correct": prediction == target,
                        "observed_target": result.observed_target,
                        "selected_keys": result.selected_keys.tolist(),
                        "precision": result.detail, "external_reads": result.external_reads,
                        "precision_correct": result.detail == mode,
                        "cache_hit": result.cache_hit,
                        "stale_invalidations": result.stale_invalidations})
        if adapter is not None:
            # Output is already scored. Supplied ground-truth feedback then
            # trains only this session's adapter for subsequent queries.
            optimizer.zero_grad(set_to_none=True)
            with torch.enable_grad():
                adapted = adapter(result.logits.detach())
                nn.functional.cross_entropy(adapted, torch.tensor([target], device=device)).backward()
            optimizer.step()
    midpoint = len(records) // 2
    return {"accuracy": sum(row["correct"] for row in records) / len(records),
            "first_half_accuracy": sum(row["correct"] for row in records[:midpoint]) / midpoint,
            "second_half_accuracy": sum(row["correct"] for row in records[midpoint:]) / (len(records) - midpoint),
            "observed_target_rate": sum(row["observed_target"] for row in records) / len(records),
            "precision_rate": sum(row["precision"] for row in records) / len(records),
            "precision_accuracy": sum(row["precision_correct"] for row in records) / len(records),
            "external_reads": sum(row["external_reads"] for row in records),
            "cache_hits": sum(row["cache_hit"] for row in records),
            "stale_invalidations": sum(row["stale_invalidations"] for row in records),
            "records": records}


def evaluate(model: AdaptiveAgent, episodes: int = 200, seed: int = 10000):
    model.eval()
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    results = {}
    for eviction in ("learned", "lru", "fifo", "no_cache"):
        runs = [run_episode(model, seed + i, eviction=eviction) for i in range(episodes)]
        results[eviction] = {
            "accuracy": sum(row["accuracy"] for row in runs) / episodes,
            "first_half_accuracy": sum(row["first_half_accuracy"] for row in runs) / episodes,
            "second_half_accuracy": sum(row["second_half_accuracy"] for row in runs) / episodes,
            "observed_target_rate": sum(row["observed_target_rate"] for row in runs) / episodes,
            "precision_rate": sum(row["precision_rate"] for row in runs) / episodes,
            "precision_accuracy": sum(row["precision_accuracy"] for row in runs) / episodes,
            "external_reads_per_episode": sum(row["external_reads"] for row in runs) / episodes,
            "cache_hits_per_episode": sum(row["cache_hits"] for row in runs) / episodes,
            "stale_invalidations": sum(row["stale_invalidations"] for row in runs) / episodes,
            "episodes": episodes}
    mapping = [1, 0, 3, 2, 5, 4, 7, 6]
    online_runs = [run_episode(model, seed + 500000 + i, online=True, remapping=mapping)
                   for i in range(episodes)]
    frozen_runs = [run_episode(model, seed + 500000 + i, remapping=mapping)
                   for i in range(episodes)]
    results["online_feedback"] = {
        "accuracy": sum(row["accuracy"] for row in online_runs) / episodes,
        "first_half_accuracy": sum(row["first_half_accuracy"] for row in online_runs) / episodes,
        "second_half_accuracy": sum(row["second_half_accuracy"] for row in online_runs) / episodes,
        "matched_frozen_accuracy": sum(row["accuracy"] for row in frozen_runs) / episodes,
        "matched_difference": sum(row["accuracy"] - base["accuracy"]
                                  for row, base in zip(online_runs, frozen_runs, strict=True)) / episodes,
        "episodes": episodes,
        "note": "Per-query feedback is delivered only after that prediction is recorded."}
    assert all(torch.equal(initial[k], v) for k, v in model.state_dict().items())
    results["shared_weights_unchanged"] = True
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--evaluate-checkpoint", type=Path,
                        help="Evaluate an existing model without training")
    args = parser.parse_args()
    if args.steps < 1 or args.episodes < 1:
        parser.error("Training steps and evaluation episodes must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new, empty output directory")
    torch.set_num_threads(2)
    started = time.monotonic()
    if args.evaluate_checkpoint:
        checkpoint = torch.load(args.evaluate_checkpoint, map_location=args.device, weights_only=True)
        model = AdaptiveAgent(keys=checkpoint["keys"], coarse_size=checkpoint["coarse_size"],
                              fine_size=checkpoint["fine_size"], width=checkpoint["width"],
                              capacity=checkpoint["capacity"], classes=checkpoint["classes"]).to(args.device)
        model.load_state_dict(checkpoint["model"])
        training_config = {key: checkpoint[key] for key in
                           ("seed", "steps", "keys", "coarse_size", "fine_size", "width", "capacity", "classes")}
    else:
        model = train_agent(args.steps, args.seed, args.device)
        training_config = {"seed": args.seed, "steps": args.steps}
    metrics = evaluate(model, args.episodes, args.seed + 10000)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.evaluate_checkpoint:
        torch.save({"task": "adaptive_observer_memory", "model": model.state_dict(),
                    "keys": model.keys, "coarse_size": model.coarse_size,
                    "fine_size": model.fine_size, "width": model.width,
                    "capacity": model.capacity, "classes": model.classes,
                    "seed": args.seed, "steps": args.steps}, args.output / "checkpoint.pt")
    report = {"task": "adaptive_observer_memory", "training": training_config,
              "checkpoint_sha256": (hashlib.sha256(args.evaluate_checkpoint.read_bytes()).hexdigest()
                                    if args.evaluate_checkpoint else None),
              "config": {key: (str(value) if isinstance(value, Path) else value)
                         for key, value in vars(args).items()},
              "seconds": time.monotonic() - started, "evaluation": metrics,
              "properties": ["versioned append-only source", "learned vector query", "top-k observation",
                             "learned coarse/fine precision", "bounded learned writer", "post-answer online adapter"],
              "limitation": "Synthetic finite-key facts only; this does not establish natural-language common sense or multimodal competence."}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
