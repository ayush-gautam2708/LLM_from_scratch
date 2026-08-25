"""Transformer block."""

from __future__ import annotations

import torch
from torch import nn

from .config import GPTConfig
from .attention import MultiHeadAttention
from .feedforward import FeedForward
from .layernorm import LayerNorm


class TransformerBlock(nn.Module):
    """Single transformer block with multi-head attention and feed-forward.

    Uses the pre-norm architecture where LayerNorm is applied *before*
    each sublayer (attention and feed-forward), rather than after.
    This architecture is more stable and easier to train for deep models.

    Structure:
        1. Residual block 1:
           - LayerNorm → Multi-Head Attention → Dropout → Add residual
        2. Residual block 2:
           - LayerNorm → Feed-Forward → Dropout → Add residual

    The residual connections (skip connections) allow gradients to flow
    directly through the network, enabling training of very deep models.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.att = MultiHeadAttention(cfg)
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg.emb_dim)
        self.norm2 = LayerNorm(cfg.emb_dim)
        self.drop_shortcut = nn.Dropout(cfg.shortcut_drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # Add the original input back

        return x
