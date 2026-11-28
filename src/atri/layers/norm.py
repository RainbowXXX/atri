"""FP32-accumulated RMSNorm for BF16/FP8 large-scale stability."""

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return torch.nn.functional.rms_norm(
            x.float(), (x.shape[-1],), self.weight.float(), self.eps
        ).to(x.dtype)
