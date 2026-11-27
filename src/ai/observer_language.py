"""Causal vector-query text observations and session-local online adaptation."""

from dataclasses import dataclass, replace
from collections.abc import Callable
from typing import Protocol

import torch
from torch import Tensor, nn

from .language import LSTMLanguageModel, RecurrentState, VOCAB_SIZE


@dataclass
class Observation:
    summary: Tensor
    attention: Tensor
    detail: Tensor
    retained: Tensor
    external_tokens: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    evictions: int = 0


@dataclass
class _CachedChunk:
    embeddings: Tensor
    precision: int
    last_used: int
    inserted_at: int


class VectorSource(Protocol):
    def observe(self, query: Tensor, detail: Tensor, encoder: nn.Embedding,
                keep: nn.Module, capacity: int) -> Observation: ...


class TextArchive:
    """Past chunks only; append is explicit and never performed by observe.

    Source metadata and payload are encoded from past text. The same interface
    can host other modalities once their encoder and observation rule exist.
    """

    def __init__(self, key_encoder: Callable[[Tensor], Tensor] | None = None,
                 key_length: int = 16, *, cache_capacity: int = 0,
                 eviction: str = "lru", coarse_tokens: int | None = None) -> None:
        if cache_capacity < 0 or eviction not in {"retention", "lru", "fifo", "no_cache"}:
            raise ValueError("Invalid text cache capacity or eviction strategy")
        if key_length < 1 or (coarse_tokens is not None and coarse_tokens < 1):
            raise ValueError("coarse_tokens must be positive")
        self.chunks: list[Tensor] = []
        self.key_encoder = key_encoder
        self.key_length = key_length
        self.cache_capacity = cache_capacity
        self.eviction = eviction
        self.coarse_tokens = coarse_tokens or key_length
        self.keys: list[Tensor] = []
        self.cache: list[dict[int, _CachedChunk]] = []
        self.time = 0
        self.index_tokens = 0
        self.external_tokens = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.evictions = 0

    def fork(self):
        """Independent access metadata for training-only action comparisons.

        Published token/key tensors and detached cached embeddings are shared
        read-only. Runtime operations replace entries rather than mutate them.
        """
        branch = TextArchive(self.key_encoder, self.key_length,
                             cache_capacity=self.cache_capacity, eviction=self.eviction,
                             coarse_tokens=self.coarse_tokens)
        branch.chunks = list(self.chunks)
        branch.keys = list(self.keys)
        branch.cache = [{key: replace(entry) for key, entry in row.items()} for row in self.cache]
        branch.time = self.time
        return branch

    def append(self, tokens: Tensor) -> None:
        if tokens.ndim != 2 or tokens.size(1) == 0:
            raise ValueError("Archive expects nonempty [batch, time] chunks")
        if self.chunks and tokens.size(0) != self.chunks[0].size(0):
            raise ValueError("Archive batch cannot change")
        # Keep the bounded runtime's immutable payloads on the host. Only
        # requested token slices are transferred back for observation.
        self.chunks.append(tokens.detach().to(device="cpu", copy=True) if self.cache_capacity
                           else tokens.detach().clone())
        if self.cache_capacity and self.key_encoder is not None:
            with torch.no_grad():
                key = self.key_encoder(tokens[:, :self.key_length]).detach().clone()
            self.keys.append(key)
            self.index_tokens += min(tokens.size(1), self.key_length) * tokens.size(0)
        if not self.cache:
            self.cache = [dict() for _ in range(tokens.size(0))]
        elif len(self.cache) != tokens.size(0):
            raise ValueError("Archive batch cannot change")

    def observe(self, query: Tensor, detail: Tensor, encoder: nn.Embedding,
                keep: nn.Module, capacity: int) -> Observation:
        if not self.chunks:
            empty = query.new_empty(query.size(0), 0)
            return Observation(torch.zeros_like(query), empty, detail, empty)
        if capacity < 1:
            raise ValueError("capacity must be positive")
        if self.cache_capacity:
            if self.key_encoder is None or len(self.keys) != len(self.chunks):
                raise ValueError("Bounded text caching requires a key encoder for every source")
            return self._observe_cached(query, detail, encoder, keep, capacity)
        # Padding-free variable-length chunks. Reencode from the raw archive so
        # evicted chunks remain recoverable and encoder gradients are explicit.
        encoded = [encoder(tokens) for tokens in self.chunks]
        coarse = torch.stack([x.mean(dim=1) for x in encoded], dim=1)
        keys = (torch.stack([self.key_encoder(tokens[:, :self.key_length]).detach()
                             for tokens in self.chunks], dim=1)
                if self.key_encoder else coarse)
        if self.key_encoder:
            self.index_tokens += sum(min(chunk.size(1), self.key_length) * chunk.size(0)
                                     for chunk in self.chunks)
        keep_logits = keep(keys).squeeze(-1)
        similarities = (nn.functional.normalize(keys, dim=-1)
                        * nn.functional.normalize(query, dim=-1)[:, None]).sum(-1) * 8
        retention = (similarities + keep_logits).softmax(-1)
        # Discrete capacity-limited observation at both training and evaluation.
        # Selected weights are differentiable; membership is not. All raw
        # chunks remain in the source and can be selected again next step.
        selected = retention.topk(min(capacity, len(encoded)), dim=-1).indices
        mask = torch.zeros_like(retention).scatter(1, selected, 1)
        weights = retention * mask
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        precise = []
        for chunk in encoded:
            scores = (nn.functional.normalize(chunk, dim=-1)
                      * nn.functional.normalize(query, dim=-1)[:, None]).sum(-1) * 8
            precise.append((scores.softmax(-1)[..., None] * chunk).sum(dim=1))
        fine = torch.stack(precise, dim=1)
        values = (1 - detail[:, None]) * coarse + detail[:, None] * fine
        summary = (weights[..., None] * values).sum(dim=1)
        self.external_tokens += sum(chunk.size(1) * chunk.size(0) for chunk in self.chunks)
        return Observation(summary, weights, detail, retention,
                           external_tokens=sum(chunk.size(1) * chunk.size(0) for chunk in self.chunks))

    def _observe_cached(self, query: Tensor, detail: Tensor, encoder: nn.Embedding,
                        keep: nn.Module, capacity: int) -> Observation:
        """Load only selected source payloads and retain a bounded encoded set."""
        batch = query.size(0)
        keys = torch.stack([key.to(query.device) for key in self.keys], dim=1)
        keep_logits = keep(keys).squeeze(-1)
        scores = (nn.functional.normalize(keys, dim=-1) *
                  nn.functional.normalize(query, dim=-1)[:, None]).sum(-1) * 8
        retention = (scores + keep_logits).softmax(-1)
        selected = retention.topk(min(capacity, len(self.chunks)), dim=-1).indices
        mask = torch.zeros_like(retention).scatter(1, selected, 1)
        weights = retention * mask
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)

        summaries = []
        step_external = step_hits = step_misses = step_evictions = 0
        for row in range(batch):
            row_summaries = []
            for source in selected[row].tolist():
                self.time += 1
                chunk = self.chunks[source][row:row + 1]
                fine_request = int(float(detail[row].detach()) >= .5)
                residents = self.cache[row]
                entry = residents.get(source)
                hit = entry is not None and (not fine_request or entry.precision == 1)
                if hit:
                    entry.last_used = self.time
                    embeddings = entry.embeddings.to(query.device)
                    self.cache_hits += 1
                    step_hits += 1
                else:
                    read_length = chunk.size(1) if fine_request else min(chunk.size(1), self.coarse_tokens)
                    embeddings = encoder(chunk[:, :read_length].to(query.device))
                    step_external += read_length
                    self.external_tokens += read_length
                    self.cache_misses += 1
                    step_misses += 1
                    if entry is not None:
                        # A coarse resident must be reread to supply fine detail.
                        entry.embeddings = embeddings.detach().clone()
                        entry.precision = fine_request
                        entry.last_used = self.time
                    elif self.cache_capacity and self.eviction != "no_cache":
                        if len(residents) >= self.cache_capacity:
                            if self.eviction == "fifo":
                                victim = min(residents, key=lambda key: residents[key].inserted_at)
                            elif self.eviction == "lru":
                                victim = min(residents, key=lambda key: residents[key].last_used)
                            else:
                                # The trained query/retention scores act as a
                                # query-conditioned keep policy over residents.
                                victim = min(residents, key=lambda key: float(retention[row, key].detach()))
                            del residents[victim]
                            self.evictions += 1
                            step_evictions += 1
                        residents[source] = _CachedChunk(embeddings.detach().clone(), fine_request,
                                                         self.time, self.time)
                coarse_length = min(embeddings.size(1), self.coarse_tokens)
                coarse = embeddings[:, :coarse_length].mean(dim=1)[0]
                if fine_request:
                    token_scores = (nn.functional.normalize(embeddings, dim=-1) *
                                    nn.functional.normalize(query[row:row + 1], dim=-1)[:, None]).sum(-1) * 8
                    fine = (token_scores.softmax(-1)[..., None] * embeddings).sum(dim=1)[0]
                else:
                    fine = coarse
                # A discrete read returns exactly its requested representation.
                # The precision head is trained with offline action labels,
                # not a surrogate requiring unrequested payloads.
                row_summaries.append(fine if fine_request else coarse)
            candidate_values = torch.stack(row_summaries)
            summaries.append((weights[row, selected[row], None] * candidate_values).sum(dim=0))
        attention = weights
        return Observation(torch.stack(summaries), attention, detail, retention,
                           external_tokens=step_external, cache_hits=step_hits,
                           cache_misses=step_misses, evictions=step_evictions)


class ObserverLanguageModel(LSTMLanguageModel):
    def __init__(self, width: int = 128, layers: int = 2, capacity: int = 4,
                 vocab_size: int = VOCAB_SIZE, attention_window: int = 0, attention_heads: int = 4,
                 ffn_width: int = 0) -> None:
        super().__init__(width, layers, vocab_size, attention_window, attention_heads, ffn_width)
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.query = nn.Linear(width, width)
        self.detail_head = nn.Linear(width, 1)
        self.keep = nn.Linear(width, 1)
        self.fusion = nn.Linear(width, width, bias=False)
        self.observation_gate = nn.Parameter(torch.tensor(-2.0))

    @torch.no_grad()
    def encode_source_key(self, tokens: Tensor) -> Tensor:
        hidden, state = self.hidden_advance(tokens)
        return hidden[:, -1] if self.attention_window else state[-1][0][-1]

    def step(self, tokens: Tensor, source: VectorSource,
             state: list[tuple[Tensor, Tensor]] | None = None,
             observe: bool = True, *, detail_override: float | None = None
             ) -> tuple[Tensor, list[tuple[Tensor, Tensor]], Observation]:
        batch = tokens.size(0)
        control = (getattr(state, "control", state[-1][0][-1]) if state else
                   self.embedding.weight.new_zeros(batch, self.embedding.embedding_dim))
        q = self.query(control)
        detail = self.detail_head(control).sigmoid()
        if detail_override is not None:
            if detail_override not in (0., 1.):
                raise ValueError("Precision override must be coarse (0) or fine (1)")
            detail = torch.full_like(detail, detail_override)
        observation = source.observe(q, detail, self.embedding, self.keep, self.capacity) if observe else Observation(
            torch.zeros_like(q), q.new_empty(batch, 0), detail, q.new_empty(batch, 0))
        hidden, next_state = self.hidden_advance(tokens, state, self.observation_gate.sigmoid() * self.fusion(observation.summary))
        return self.head(hidden), next_state, observation


def detach_state(state: list[tuple[Tensor, Tensor]]) -> list[tuple[Tensor, Tensor]]:
    layers = [(h.detach(), c.detach()) for h, c in state]
    return (RecurrentState(layers, state.attention_cache.detach(), state.control.detach())
            if isinstance(state, RecurrentState) else layers)


class SessionAdapter(nn.Module):
    """Trainable low-rank output correction; never changes shared model weights."""

    def __init__(self, rank: int = 8, vocab_size: int = VOCAB_SIZE) -> None:
        super().__init__()
        self.down = nn.Linear(vocab_size, rank, bias=False)
        self.up = nn.Linear(rank, vocab_size, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, logits: Tensor) -> Tensor:
        return logits + self.up(self.down(logits.detach()))


def consumed_update_loss(adapter: nn.Module, logits: Tensor, targets: Tensor) -> Tensor:
    if logits.size(1) < 2:
        raise ValueError("Online adaptation requires chunk length >= 2")
    return nn.functional.cross_entropy(adapter(logits[:, :-1]).flatten(0, 1), targets[:, :-1].flatten())
