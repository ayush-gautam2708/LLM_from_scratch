"""Feed-forward network."""

from __future__ import annotations

import torch
from torch import nn

from .config import GPTConfig
from .gelu import GELU


class FeedForward(nn.Module):
    """Position-wise feed-forward network in transformer blocks.

    A simple two-layer MLP that processes each token position independently.
    The hidden dimension is typically 4x the embedding dimension, which
    provides the model with extra representational capacity.

    Structure:
        1. Linear projection: emb_dim → 4 * emb_dim
        2. GELU activation (non-linear transformation)
        3. Linear projection: 4 * emb_dim → emb_dim

    This is applied identically at every position (hence "position-wise"),
    and doesn't mix information across tokens—only across features within
    each token's representation.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg.emb_dim, 4 * cfg.emb_dim),
            GELU(),
            nn.Linear(4 * cfg.emb_dim, cfg.emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
