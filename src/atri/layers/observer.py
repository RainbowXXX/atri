"""Native Active-Observer Control Heads and Unified Modality Projectors.

Attached directly to the backbone's `final_norm(h)` so a 40B backbone drives
source queries, coarse/fine precision policies, and working-set eviction natively
with zero standalone auxiliary encoders.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..config import AtriConfig
from .norm import RMSNorm


class ObserverAction(IntEnum):
    CONTINUE = 0
    READ_COARSE = 1
    READ_FINE = 2
    RECHECK_STALE = 3
    EVICT_AND_READ = 4
    ANSWER = 5
    ABSTAIN = 6
    WAIT = 7


@dataclass
class ObserverOutput:
    query_vec: Tensor  # [B, T, d_query] L2-normalized semantic/spatial query
    action_logits: Tensor  # [B, T, num_actions]


class NativeObserverHeads(nn.Module):
    """Lightweight (~3.4M at 40B) control heads reading the backbone's final hidden states."""

    def __init__(self, config: AtriConfig) -> None:
        super().__init__()
        D = config.hidden_size
        dq = config.observer_query_dim
        self.query_dim = dq
        self.num_actions = config.observer_num_actions

        self.query_proj = nn.Linear(D, dq, bias=False)
        self.action_head = nn.Linear(D, self.num_actions, bias=True)

        # Eviction scorer fuses backbone control state, slot summary, and 4 scalar metadata features
        # [log1p(age), log1p(freq), precision, is_stale] -> scalar keep/evict logit (higher = evict)
        scorer_in = D + dq + 4
        scorer_h = config.observer_scorer_hidden
        self.eviction_scorer = nn.Sequential(
            RMSNorm(scorer_in, eps=config.rms_norm_eps),
            nn.Linear(scorer_in, scorer_h, bias=False),
            nn.SiLU(),
            nn.Linear(scorer_h, 1, bias=True),
        )

    def forward(self, hidden: Tensor) -> ObserverOutput:
        # hidden: [B, T, D] (already passed through backbone final_norm)
        query_vec = F.normalize(self.query_proj(hidden).float(), p=2, dim=-1, eps=1e-6).to(hidden.dtype)
        action_logits = self.action_head(hidden)
        return ObserverOutput(query_vec=query_vec, action_logits=action_logits)

    def score_eviction(
        self,
        control_hidden: Tensor,
        slot_summaries: Tensor,
        slot_metadata: Tensor,
        incoming_summary: Tensor | None = None,
    ) -> Tensor:
        """Score resident working-set slots (and optional incoming bypass candidate).

        control_hidden:   [D] or [1, D]
        slot_summaries:   [K, d_query]
        slot_metadata:    [K, 4] -> [log1p(age), log1p(freq), precision, is_stale]
        incoming_summary: [d_query] (if given, appends a bypass candidate at index K)
        Returns: [K] or [K + 1] eviction logits (higher = discard).
        """
        ctrl = control_hidden.reshape(1, -1)
        summaries = slot_summaries
        meta = slot_metadata
        if incoming_summary is not None:
            inc = incoming_summary.reshape(1, -1).to(device=ctrl.device, dtype=ctrl.dtype)
            inc_meta = ctrl.new_tensor([[0.0, 0.0, 0.0, 0.0]])
            summaries = torch.cat((summaries, inc), dim=0) if summaries.numel() else inc
            meta = torch.cat((meta, inc_meta), dim=0) if meta.numel() else inc_meta
        K = summaries.shape[0]
        features = torch.cat(
            (ctrl.expand(K, -1), summaries.to(ctrl.dtype), meta.to(ctrl.dtype)), dim=-1
        )
        return self.eviction_scorer(features).squeeze(-1)


class ModalityProjector(nn.Module):
    """Generic continuous-modality adapter projecting raw feature patches into backbone R^D."""

    def __init__(self, input_dim: int, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            RMSNorm(input_dim, eps=eps),
            nn.Linear(input_dim, hidden_size, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=False),
        )

    def forward(self, features: Tensor) -> Tensor:
        # features: [B, N_patches, input_dim] -> [B, N_patches, D]
        return self.net(features)
