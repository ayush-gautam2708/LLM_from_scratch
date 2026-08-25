"""GELU activation function."""

from __future__ import annotations

import torch
from torch import nn


class GELU(nn.Module):
    """Gaussian Error Linear Unit activation function (approximate).

    GELU is a smooth, non-monotonic activation function that approximates
    the expected transformation of a stochastic regularizer (dropout).
    Unlike ReLU, it's differentiable everywhere and allows small negative
    values to pass through, which helps gradient flow.

    This implementation uses the tanh approximation for efficiency:
        GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))

    The exact formula involves the error function (erf), but this
    approximation is faster and nearly identical in practice.
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))
