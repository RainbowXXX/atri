"""Position-preserving historical observations for a frozen LSTM language core."""

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor, nn

from .observer_language import ObserverLanguageModel, TextArchive


@dataclass
class TokenMemory:
    keys: Tensor
    next_bytes: Tensor
    selected_chunks: Tensor
    confidence: Tensor


class TokenSource(Protocol):
    """A source owns its encoder; the reasoner sends latent queries only.

    The payload uses the language byte vocabulary in this initial decoder.
    Other modalities need their own encoder and a compatible output mapping.
    """

    def observe_tokens(self, query: Tensor, cue_key: Tensor, detail: Tensor,
                       capacity: int) -> TokenMemory | None: ...


class PointerObserver(nn.Module):
    """Read old token positions, mixing their next bytes with language logits.

    No current targets enter memory: each selected chunk must already be in
    the external archive. The caller determines when new inputs are archived.
    """

    def __init__(self, core: ObserverLanguageModel) -> None:
        super().__init__()
        self.core = core
        for parameter in core.parameters():
            parameter.requires_grad_(False)
        width = core.embedding.embedding_dim
        self.pointer_query = nn.Linear(width, width, bias=False)
        self.precision = nn.Linear(width, 1)
        nn.init.eye_(self.pointer_query.weight)
        nn.init.zeros_(self.precision.weight)
        nn.init.constant_(self.precision.bias, -1.0)
        self.log_scale = nn.Parameter(torch.tensor(2.0))
        self.availability = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 1))

    def features(self, tokens: Tensor, state=None):
        return self.core.hidden_advance(tokens, state)

    @torch.no_grad()
    def read(self, source: TextArchive | TokenSource, cue: Tensor) -> TokenMemory | None:
        if cue.size(0) != 1:
            raise ValueError("Pointer reads currently require batch size 1")
        if not isinstance(source, TextArchive):
            hidden, state = self.features(cue)
            query = self.core.query(getattr(state, "control", state[-1][0][-1]))
            cue_key = self.core.encode_source_key(cue)
            detail = self.precision(hidden[:, -1]).sigmoid()
            return source.observe_tokens(query, cue_key, detail, self.core.capacity)
        if not source.chunks:
            return None
        _, state = self.features(cue)
        query = self.core.query(getattr(state, "control", state[-1][0][-1]))
        keys = torch.stack([self.core.encode_source_key(chunk[:, :source.key_length])
                            for chunk in source.chunks], dim=1)
        scores = (nn.functional.normalize(keys, dim=-1)
                  * nn.functional.normalize(query, dim=-1)[:, None]).sum(-1) * 8
        scores = scores + self.core.keep(keys).squeeze(-1)
        selected = scores.topk(min(self.core.capacity, len(source.chunks)), dim=-1).indices
        cue_key = self.core.encode_source_key(cue)
        raw_match = (nn.functional.normalize(keys, dim=-1)
                     * nn.functional.normalize(cue_key, dim=-1)[:, None]).sum(-1)
        best = raw_match.topk(min(2, raw_match.size(1)), dim=-1).values
        margin = best[:, 0] - best[:, -1]
        confidence = torch.stack(((best[:, 0] - 1) * 20, margin * 20,
                                  scores.softmax(-1).max(-1).values), dim=-1)
        features, targets = [], []
        for index in selected[0].tolist():
            chunk = source.chunks[index]
            if chunk.size(1) < 2:
                continue
            representation, _ = self.features(chunk[:, :-1])
            features.append(representation)
            targets.append(chunk[:, 1:])
        if not features:
            return None
        return TokenMemory(torch.cat(features, dim=1), torch.cat(targets, dim=1), selected, confidence)

    def forward(self, tokens: Tensor, memory: TokenMemory | None, state=None):
        with torch.no_grad():
            hidden, next_state = self.features(tokens, state)
            language = self.core.head(hidden).softmax(-1)
        if memory is None:
            return language, next_state, hidden.new_zeros(*hidden.shape[:2], 1)
        query = nn.functional.normalize(self.pointer_query(hidden.detach()), dim=-1)
        keys = nn.functional.normalize(memory.keys, dim=-1)
        scale = self.log_scale.exp().clamp(max=100)
        # Standard attention to raw historical positions preserves ordering
        # through the recurrent representations used as position keys.
        attention = (query @ keys.transpose(-1, -2) * scale).softmax(-1)
        copy = language.new_zeros(language.shape)
        indices = memory.next_bytes[:, None].expand(-1, tokens.size(1), -1)
        copy.scatter_add_(-1, indices, attention)
        available = self.availability(memory.confidence).sigmoid()[:, None]
        detail = self.precision(hidden.detach()).sigmoid() * available
        probabilities = (1 - detail) * language + detail * copy
        return probabilities, next_state, detail

    def train(self, mode=True):
        super().train(mode)
        self.core.eval()
        return self


def token_loss(probabilities: Tensor, target: Tensor) -> Tensor:
    return nn.functional.nll_loss(probabilities.clamp_min(1e-9).log().reshape(-1, probabilities.size(-1)),
                                  target.reshape(-1))
