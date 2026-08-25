"""GPT model.

Full GPT-2 style transformer model with multi-head attention,
feed-forward networks, and layer normalization.
"""

from __future__ import annotations

import torch
from torch import nn

from .config import GPTConfig
from .layernorm import LayerNorm
from .transformer_block import TransformerBlock


class GPTModel(nn.Module):
    """GPT-2 style transformer language model.

    Architecture:
        1. Token embeddings + positional embeddings
        2. Embedding dropout
        3. Stack of transformer blocks (attention + feed-forward)
        4. Final layer normalization
        5. Output projection to vocabulary

    The model is autoregressive: it predicts the next token given all
    previous tokens in the sequence.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.emb_dim)
        self.drop_emb = nn.Dropout(cfg.emb_drop_rate)
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.final_norm = LayerNorm(cfg.emb_dim)
        self.out_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits
