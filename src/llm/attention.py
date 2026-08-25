"""Multi-head attention mechanism."""

from __future__ import annotations

import torch
from torch import nn
from .config import GPTConfig


class MultiHeadAttention(nn.Module):
    """Multi-head causal self-attention mechanism.

    Splits the embedding dimension into multiple heads, each performing
    scaled dot-product attention independently. This allows the model to
    attend to different representation subspaces at different positions.

    Key components:
        - Query, Key, Value projections: transform input embeddings
        - Causal mask: prevents attending to future tokens (autoregressive)
        - Scaled dot-product: attention scores = (Q @ K^T) / √d_k
        - Output projection: combines heads back into embedding dimension

    The attention is causal (decoder-style) because of the upper triangular
    mask, ensuring each position can only attend to itself and earlier
    positions—critical for autoregressive language modeling.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        assert cfg.emb_dim % cfg.n_heads == 0, \
            "emb_dim must be divisible by n_heads"

        self.d_in = cfg.emb_dim
        self.d_out = cfg.emb_dim
        self.num_heads = cfg.n_heads
        self.head_dim = self.d_out // cfg.n_heads

        self.W_query = nn.Linear(self.d_in, self.d_out, bias=cfg.qkv_bias)
        self.W_key = nn.Linear(self.d_in, self.d_out, bias=cfg.qkv_bias)
        self.W_value = nn.Linear(self.d_in, self.d_out, bias=cfg.qkv_bias)
        self.out_proj = nn.Linear(self.d_out, self.d_out)
        self.dropout = nn.Dropout(cfg.attn_drop_rate)

        self.register_buffer(
            "mask",
            torch.triu(torch.ones(cfg.context_length, cfg.context_length),
                       diagonal=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Split into heads: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose to (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention scores: (b, num_heads, num_tokens, num_tokens)
        attn_scores = queries @ keys.transpose(2, 3)

        # Apply causal mask: (b, num_heads, num_tokens, num_tokens)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        # Compute attention weights with scaling: (b, num_heads, num_tokens, num_tokens)
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1
        )
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values and combine heads
        # (b, num_heads, num_tokens, num_tokens) @ (b, num_heads, num_tokens, head_dim) -> (b, num_heads, num_tokens, head_dim)
        # Transpose: (b, num_heads, num_tokens, head_dim) -> (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)
        # View: (b, num_tokens, num_heads, head_dim) -> (b, num_tokens, num_heads * head_dim) -> (b, num_tokens, d_out)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec
