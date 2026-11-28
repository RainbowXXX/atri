"""Explicit hybrid recurrent/KV state container and versioned external working memory."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from .config import AtriConfig


@dataclass
class DeltaNetLayerState:
    """Constant-size O(1) state for one Gated DeltaNet layer."""

    recurrent: Tensor  # [B, H_v, d_k, d_v]
    conv_q: Tensor  # [B, H_k * d_k, kernel - 1]
    conv_k: Tensor  # [B, H_k * d_k, kernel - 1]
    conv_v: Tensor  # [B, H_v * d_v, kernel - 1]

    def detach(self) -> "DeltaNetLayerState":
        return DeltaNetLayerState(
            self.recurrent.detach(),
            self.conv_q.detach(),
            self.conv_k.detach(),
            self.conv_v.detach(),
        )

    def clone(self) -> "DeltaNetLayerState":
        return DeltaNetLayerState(
            self.recurrent.clone(),
            self.conv_q.clone(),
            self.conv_k.clone(),
            self.conv_v.clone(),
        )


@dataclass
class GQALayerState:
    """KV cache for one interleaved GQA layer."""

    key: Tensor  # [B, H_kv, T_cached, d_head]
    value: Tensor  # [B, H_kv, T_cached, d_head]

    def detach(self) -> "GQALayerState":
        return GQALayerState(self.key.detach(), self.value.detach())

    def clone(self) -> "GQALayerState":
        return GQALayerState(self.key.clone(), self.value.clone())


@dataclass(frozen=True)
class Event:
    """Immutable versioned observation source record."""

    source_id: str
    version: int
    modality: str
    summary_vec: Tensor  # [d_query] normalized index vector
    coarse_payload: Any  # token IDs, image tensor, or structured payload
    fine_payload: Any
    arrived_at: int = 0


class EventLog:
    """Append-only external evidence store with strictly monotonic source versions."""

    def __init__(self) -> None:
        self._history: list[Event] = []
        self._latest: dict[str, Event] = {}
        self.clock: int = 0

    def publish(
        self,
        source_id: str,
        version: int,
        modality: str,
        summary_vec: Tensor,
        coarse_payload: Any,
        fine_payload: Any,
        arrived_at: int | None = None,
    ) -> Event:
        if not source_id.strip() or version < 1:
            raise ValueError("Nonempty source_id and positive integer version required")
        prev = self._latest.get(source_id)
        if prev is not None and version <= prev.version:
            raise ValueError(f"Version for {source_id!r} must increase monotonically ({version} <= {prev.version})")
        ts = self.clock + 1 if arrived_at is None else arrived_at
        if ts < self.clock:
            raise ValueError("Event arrival time must be nondecreasing")
        vec = torch.nn.functional.normalize(summary_vec.detach().float().reshape(-1), dim=-1)
        event = Event(source_id, version, modality, vec, coarse_payload, fine_payload, ts)
        self._history.append(event)
        self._latest[source_id] = event
        self.clock = ts
        return event

    def latest(self, source_id: str) -> Event | None:
        return self._latest.get(source_id)

    def latest_events(self) -> list[Event]:
        return [self._latest[k] for k in sorted(self._latest)]

    def query_top_k(self, query_vec: Tensor, k: int = 1) -> list[tuple[Event, float]]:
        events = self.latest_events()
        if not events:
            return []
        q = torch.nn.functional.normalize(query_vec.detach().float().reshape(-1), dim=-1)
        keys = torch.stack([e.summary_vec.to(q.device) for e in events], dim=0)
        scores = keys @ q
        top = scores.topk(min(k, len(events)))
        return [(events[int(idx)], float(score)) for idx, score in zip(top.indices, top.values)]


@dataclass
class WorkingSetSlot:
    source_id: str
    version: int
    modality: str
    precision: int  # 0 = coarse, 1 = fine
    summary_vec: Tensor  # [d_query]
    payload: Any
    inserted_at: int
    last_used: int
    frequency: int = 1
    stale: bool = False


class WorkingSet:
    """Bounded active working memory with deterministic version invalidation."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("WorkingSet capacity must be >= 1")
        self.capacity = capacity
        self.slots: list[WorkingSetSlot] = []
        self.step: int = 0

    def find(self, source_id: str) -> int | None:
        for i, slot in enumerate(self.slots):
            if slot.source_id == source_id:
                return i
        return None

    def sync_versions(self, log: EventLog) -> list[str]:
        """Mark stale any resident slot whose source has a newer version in EventLog."""
        stale_ids: list[str] = []
        for slot in self.slots:
            latest = log.latest(slot.source_id)
            if latest is None or latest.version != slot.version:
                slot.stale = True
                stale_ids.append(slot.source_id)
        return stale_ids

    def touch(self, index: int) -> WorkingSetSlot:
        self.step += 1
        slot = self.slots[index]
        slot.last_used = self.step
        slot.frequency += 1
        return slot

    def upsert(
        self,
        event: Event,
        precision: int,
        evict_index: int | None = None,
    ) -> WorkingSetSlot | None:
        """Insert or upgrade an observed event; evict_index=-1 means admission bypass."""
        self.step += 1
        payload = event.fine_payload if precision else event.coarse_payload
        existing = self.find(event.source_id)
        if existing is not None:
            slot = self.slots[existing]
            slot.version = event.version
            slot.precision = precision
            slot.summary_vec = event.summary_vec.detach().clone()
            slot.payload = payload
            slot.last_used = self.step
            slot.frequency += 1
            slot.stale = False
            return slot

        new_slot = WorkingSetSlot(
            source_id=event.source_id,
            version=event.version,
            modality=event.modality,
            precision=precision,
            summary_vec=event.summary_vec.detach().clone(),
            payload=payload,
            inserted_at=self.step,
            last_used=self.step,
            frequency=1,
            stale=False,
        )
        if len(self.slots) < self.capacity:
            self.slots.append(new_slot)
            return new_slot
        if evict_index == -1:
            return None
        if evict_index is None:
            # Default fallback: prefer stale slots, then LRU.
            evict_index = min(
                range(len(self.slots)),
                key=lambda i: (0 if self.slots[i].stale else 1, self.slots[i].last_used),
            )
        self.slots[evict_index] = new_slot
        return new_slot

    def slot_features(self, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        """Return (summaries [K, d_query], metadata [K, 4]) for native eviction scoring."""
        if not self.slots:
            return (
                torch.empty(0, 0, device=device, dtype=dtype),
                torch.empty(0, 4, device=device, dtype=dtype),
            )
        summaries = torch.stack([s.summary_vec.to(device=device, dtype=dtype) for s in self.slots], dim=0)
        meta = torch.tensor(
            [
                [
                    float(self.step - s.last_used),
                    float(s.frequency),
                    float(s.precision),
                    float(s.stale),
                ]
                for s in self.slots
            ],
            device=device,
            dtype=dtype,
        )
        meta[:, 0] = meta[:, 0].clamp_min(0).log1p()
        meta[:, 1] = meta[:, 1].clamp_min(0).log1p()
        return summaries, meta


@dataclass
class HybridCache:
    """Explicit, typed streaming state across all Atri layers + bounded WorkingSet."""

    config: AtriConfig
    layer_states: list[DeltaNetLayerState | GQALayerState | None]
    seen_tokens: int = 0
    working_set: WorkingSet = field(default_factory=lambda: WorkingSet(16))

    @classmethod
    def empty(cls, config: AtriConfig) -> "HybridCache":
        return cls(
            config=config,
            layer_states=[None] * config.num_layers,
            seen_tokens=0,
            working_set=WorkingSet(config.working_set_capacity),
        )

    def detach(self) -> "HybridCache":
        return HybridCache(
            config=self.config,
            layer_states=[s.detach() if s is not None else None for s in self.layer_states],
            seen_tokens=self.seen_tokens,
            working_set=self.working_set,
        )

    def state_bytes(self) -> dict[str, int]:
        dn_bytes = 0
        kv_bytes = 0
        for s in self.layer_states:
            if isinstance(s, DeltaNetLayerState):
                dn_bytes += (
                    s.recurrent.numel() * s.recurrent.element_size()
                    + s.conv_q.numel() * s.conv_q.element_size()
                    + s.conv_k.numel() * s.conv_k.element_size()
                    + s.conv_v.numel() * s.conv_v.element_size()
                )
            elif isinstance(s, GQALayerState):
                kv_bytes += (
                    s.key.numel() * s.key.element_size()
                    + s.value.numel() * s.value.element_size()
                )
        return {"deltanet_bytes": dn_bytes, "kv_bytes": kv_bytes, "total_bytes": dn_bytes + kv_bytes}
