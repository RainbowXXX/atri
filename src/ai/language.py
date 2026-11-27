"""Byte-level residual LSTM language model, independent of task-specific slots."""

import torch
from torch import Tensor, nn


VOCAB_SIZE = 257
EOS = 256


def encode(text: str) -> list[int]:
    return list(text.encode("utf-8")) + [EOS]


class RecurrentState(list):
    """LSTM-compatible state with a bounded, causal attention history."""

    def __init__(self, layers, attention_cache, control):
        super().__init__(layers)
        self.attention_cache = attention_cache
        self.control = control


def attention_config(checkpoint):
    """Checkpoint architecture fields; retain the legacy helper name."""
    return {"attention_window": checkpoint.get("attention_window", 0),
            "attention_heads": checkpoint.get("attention_heads", 4),
            "ffn_width": checkpoint.get("ffn_width", 0)}


class GatedFeedForward(nn.Module):
    """Token-local SwiGLU residual branch with an initially zero output."""

    def __init__(self, width, hidden):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.input = nn.Linear(width, 2 * hidden, bias=False)
        self.output = nn.Linear(hidden, width, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, x):
        gate, value = self.input(self.norm(x)).chunk(2, dim=-1)
        return self.output(nn.functional.silu(gate) * value)


class LSTMLanguageModel(nn.Module):
    def __init__(self, width: int = 256, layers: int = 2, vocab_size: int = VOCAB_SIZE,
                 attention_window: int = 0, attention_heads: int = 4, ffn_width: int = 0) -> None:
        super().__init__()
        if attention_window < 0 or attention_heads < 1 or (attention_window and width % attention_heads):
            raise ValueError("Nonnegative window and positive heads dividing width required")
        if not isinstance(ffn_width, int) or ffn_width < 0:
            raise ValueError("ffn_width must be a nonnegative integer")
        self.attention_window, self.attention_heads = attention_window, attention_heads
        self.ffn_width = ffn_width
        self.embedding = nn.Embedding(vocab_size, width)
        self.norms = nn.ModuleList(nn.RMSNorm(width) for _ in range(layers))
        self.recurrent = nn.ModuleList(nn.LSTM(width, width, batch_first=True)
                                       for _ in range(layers))
        self.final_norm = nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab_size, bias=False)
        self.head.weight = self.embedding.weight
        nn.init.normal_(self.embedding.weight, std=0.02)
        if attention_window:
            self.attention_norm = nn.RMSNorm(width)
            self.local_attention = nn.MultiheadAttention(width, attention_heads, batch_first=True)
            # Adding attention to a pretrained core initially preserves its logits.
            nn.init.zeros_(self.local_attention.out_proj.weight)
            nn.init.zeros_(self.local_attention.out_proj.bias)
        if ffn_width:
            self.feed_forward = nn.ModuleList(GatedFeedForward(width, ffn_width) for _ in range(layers))

    @torch.no_grad()
    def initialize_timescales(self, maximum: int):
        """Chrono-style gate biases for NEW cores; weights stay trainable.

        For nominal time constant tau, f=1-1/tau and i=1/tau at zero
        input/recurrent drive. These are initial gate values, not guarantees
        about memory retention once the input and recurrent terms are active.
        Deterministic logarithmic spacing does not consume the sampling RNG.
        PyTorch adds two biases, so put the effective bias in bias_ih only.
        """
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 2:
            raise ValueError('Maximum timescale must be an integer >= 2')
        for lstm in self.recurrent:
            width = lstm.hidden_size
            tau = torch.logspace(torch.log10(torch.tensor(2.)).item(),
                                 torch.log10(torch.tensor(float(maximum))).item(), width,
                                 device=lstm.bias_ih_l0.device, dtype=lstm.bias_ih_l0.dtype)
            bias = (tau - 1).log()
            lstm.bias_ih_l0[:width].copy_(-bias)
            lstm.bias_ih_l0[width:2*width].copy_(bias)
            lstm.bias_hh_l0[:2*width].zero_()

    def hidden_advance(self, tokens: Tensor, state=None, embedding_offset=None, recurrent_adapter=None):
        x = self.embedding(tokens)
        if embedding_offset is not None:
            x = x + embedding_offset[:, None]
        next_state = []
        for i, (norm, lstm) in enumerate(zip(self.norms, self.recurrent, strict=True)):
            inputs = norm(x)
            if recurrent_adapter is not None and i == len(self.recurrent) - 1:
                inputs = recurrent_adapter(inputs)
            # cuDNN requires its training forward to differentiate through input.
            # The core weights remain frozen; restore the shared module's mode.
            training = lstm.training
            prior_state = state[i] if state else None
            differentiable = torch.is_grad_enabled() and (inputs.requires_grad or
                (prior_state is not None and any(s.requires_grad for s in prior_state)))
            try:
                if differentiable:
                    lstm.train(True)
                if inputs.is_cuda and torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') == torch.bfloat16:
                    # CUDA RNN autocast in some PyTorch/cuDNN versions casts
                    # LSTM to FP16 even when BF16 was requested. Explicit,
                    # differentiable BF16 views preserve FP32 master weights
                    # and their gradients without silently using FP16 range.
                    with torch.autocast('cuda', enabled=False):
                        weights = {name: p.to(torch.bfloat16) for name, p in lstm.named_parameters()}
                        bf16_state = tuple(s.to(torch.bfloat16) for s in prior_state) if prior_state is not None else None
                        residual, layer_state = torch.func.functional_call(
                            lstm, weights, (inputs.to(torch.bfloat16), bf16_state), strict=True)
                else:
                    residual, layer_state = lstm(inputs, prior_state)
            finally:
                if differentiable:
                    lstm.train(training)
            x = x + residual
            if self.ffn_width:
                x = x + self.feed_forward[i](x)
            next_state.append(layer_state)
        if self.attention_window:
            old = getattr(state, "attention_cache", None)
            history = torch.cat((old, x), dim=1) if old is not None else x
            offset = history.size(1) - x.size(1)
            distances = torch.arange(x.size(1), device=x.device)[:, None] + offset - torch.arange(history.size(1), device=x.device)[None]
            mask = (distances < 0) | (distances >= self.attention_window)
            attention, _ = self.local_attention(self.attention_norm(x), self.attention_norm(history),
                                                self.attention_norm(history), attn_mask=mask, need_weights=False)
            keep = self.attention_window - 1
            cache = (history[:, -keep:] if keep else history[:, :0]).clone()
            x = self.final_norm(x + attention)
            next_state = RecurrentState(next_state, cache, x[:, -1].clone())
        else:
            x = self.final_norm(x)
        return x, next_state

    def advance(self, tokens: Tensor, state=None):
        hidden, next_state = self.hidden_advance(tokens, state)
        return self.head(hidden), next_state

    def forward(self, tokens: Tensor) -> Tensor:
        return self.advance(tokens)[0]
