"""A residual LSTM with an optional, independently updated external memory."""

import torch
from torch import Tensor, nn


class ResidualLSTM(nn.Module):
    def __init__(self, width: int, layers: int) -> None:
        super().__init__()
        self.cells = nn.ModuleList(nn.LSTMCell(width, width) for _ in range(layers))
        self.norms = nn.ModuleList(nn.RMSNorm(width) for _ in range(layers))

    def initial_state(self, batch: int, device: torch.device) -> list[tuple[Tensor, Tensor]]:
        width = self.cells[0].hidden_size
        return [(torch.zeros(batch, width, device=device),
                 torch.zeros(batch, width, device=device)) for _ in self.cells]

    def forward(self, x: Tensor, state: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        next_state = []
        for cell, norm, (h, c) in zip(self.cells, self.norms, state, strict=True):
            h, c = cell(norm(x), (h, c))
            x = x + h
            next_state.append((h, c))
        return x, next_state


class StreamingLSTM(nn.Module):
    """Predict the sum of two addressed values after an optional mid-output update.

    With external_memory=True, memory slots are updated independently of the
    recurrent state. With False, events must pass through the LSTM state.
    """

    def __init__(self, keys: int = 8, values: int = 10, width: int = 64,
                 layers: int = 2, external_memory: bool = True) -> None:
        super().__init__()
        self.keys = keys
        self.values = values
        self.external_memory = external_memory
        self.key_embedding = nn.Embedding(keys, width)
        self.value_embedding = nn.Embedding(values, width)
        self.phase_embedding = nn.Embedding(3, width)
        self.event_projection = nn.Linear(width * 2, width)
        self.core = ResidualLSTM(width, layers)
        read_width = width * 3 if external_memory else width
        self.read_norm = nn.RMSNorm(read_width)
        self.head = nn.Linear(read_width, values * 2 - 1)

    def _event(self, keys: Tensor, values: Tensor) -> Tensor:
        return self.event_projection(torch.cat((self.key_embedding(keys),
                                                self.value_embedding(values)), dim=-1))

    def forward(self, event_keys: Tensor, event_values: Tensor, query: Tensor,
                update_key: Tensor, update_value: Tensor, update_at: int = 1) -> Tensor:
        """Events are [batch, time]; correction arrives before phase update_at.

        update_at=3 means no correction during the three output phases.
        """
        batch, event_count = event_keys.shape
        if not 0 <= update_at <= 3:
            raise ValueError("update_at must be in [0, 3]")
        state = self.core.initial_state(batch, event_keys.device)
        if self.external_memory:
            slots = torch.zeros(batch, self.keys, dtype=torch.long, device=event_keys.device)
            for t in range(event_count):
                slots = slots.scatter(1, event_keys[:, t:t + 1], event_values[:, t:t + 1])
        else:
            for t in range(event_count):
                _, state = self.core(self._event(event_keys[:, t], event_values[:, t]), state)

        output = None
        for phase in range(3):
            if phase == update_at:
                if self.external_memory:
                    slots = slots.scatter(1, update_key[:, None], update_value[:, None])
                else:
                    _, state = self.core(self._event(update_key, update_value), state)
            x = self.phase_embedding.weight[phase] + self.key_embedding(query).sum(dim=1)
            output, state = self.core(x, state)

        if self.external_memory:
            # Exact addressing is a deterministic retrieval fallback. The
            # recurrent state never has to retain every past variable value.
            read = slots.gather(1, query)
            output = torch.cat((output, self.value_embedding(read[:, 0]),
                                self.value_embedding(read[:, 1])), dim=-1)
        return self.head(self.read_norm(output))
