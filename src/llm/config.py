"""Model configuration primitives.

Kept torch-free so configs can be loaded/inspected from any entrypoint
(notebooks, CLI scripts, tests) without pulling in the full model stack.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    context_length: int = 1024
    emb_dim: int = 768
    n_heads: int = 12
    n_layers: int = 12
    emb_drop_rate: float = 0.1  # Embedding layer dropout
    shortcut_drop_rate: float = 0.1  # Residual/shortcut connection dropout
    attn_drop_rate: float = 0.1  # Attention weights dropout
    qkv_bias: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GPTConfig":
        return cls(**data)
