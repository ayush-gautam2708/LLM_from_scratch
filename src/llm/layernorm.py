"""Layer normalization."""

from __future__ import annotations

import torch
from torch import nn


class LayerNorm(nn.Module):
    """Layer normalization across the embedding dimension.

    For each token, normalizes its embedding vector to zero mean and
    unit variance (computed across the last/feature dimension), then
    applies a per-feature affine transform: ``y = scale * norm_x + shift``.

    Learnable vs. non-learnable parts:
      * ``scale`` and ``shift`` are ``nn.Parameter``s — they're updated
        by the optimizer during training, alongside every other weight
        in the model. Initialized to 1s and 0s respectively so that
        before any training the layer is an exact normalization.
      * ``mean`` and ``var`` are *computed per-token* on the fly during
        the forward pass; they are not learned.
      * ``eps`` is a fixed small constant for numerical stability.

    ``unbiased=False`` matches ``nn.LayerNorm`` (population variance,
    ``/N`` not ``/(N-1)``) — important if these weights are ever loaded
    into or compared against PyTorch's built-in LayerNorm.
    """

    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift
