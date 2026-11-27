"""Synthetic event-stream benchmark."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Batch:
    event_keys: Tensor
    event_values: Tensor
    query: Tensor
    update_key: Tensor
    update_value: Tensor


def make_batch(batch_size: int, keys: int, values: int, events: int,
               device: torch.device, generator: torch.Generator | None = None) -> Batch:
    if events < keys or keys < 2:
        raise ValueError("events must be >= keys >= 2")
    first = torch.arange(keys, device=device).expand(batch_size, -1)
    rest = torch.randint(keys, (batch_size, events - keys), device=device, generator=generator)
    event_keys = torch.cat((first, rest), dim=1)
    event_values = torch.randint(values, (batch_size, events), device=device, generator=generator)
    query = torch.rand(batch_size, keys, device=device, generator=generator).argsort(dim=1)[:, :2]
    update_key = query[:, 0]
    update_value = torch.randint(values, (batch_size,), device=device, generator=generator)
    return Batch(event_keys, event_values, query, update_key, update_value)


def target_for(batch: Batch, keys: int, update: bool) -> Tensor:
    slots = torch.zeros(batch.event_keys.size(0), keys, dtype=torch.long, device=batch.event_keys.device)
    for t in range(batch.event_keys.size(1)):
        slots = slots.scatter(1, batch.event_keys[:, t:t + 1], batch.event_values[:, t:t + 1])
    if update:
        slots = slots.scatter(1, batch.update_key[:, None], batch.update_value[:, None])
    return slots.gather(1, batch.query).sum(dim=1)
