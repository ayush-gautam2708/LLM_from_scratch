"""Text generation utilities."""

from __future__ import annotations

import torch
from torch import nn


def generate_text_simple(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
) -> torch.Tensor:
    """Generate text using simple greedy sampling.
    
    Uses argmax (greedy decoding) to select the most likely next token
    at each step. This is deterministic but may produce repetitive text.
    
    Args:
        model: The GPT model
        idx: Initial token IDs with shape (batch, seq_len)
        max_new_tokens: Number of new tokens to generate
        context_size: Maximum context length (tokens beyond this are truncated)
        
    Returns:
        torch.Tensor: Token IDs including both input and generated tokens,
                     shape (batch, seq_len + max_new_tokens)
    """
    for _ in range(max_new_tokens):
        # Crop context if it exceeds context_size
        idx_cond = idx[:, -context_size:]
        
        # Get predictions
        with torch.no_grad():
            logits = model(idx_cond)
        
        # Focus only on the last time step
        # (batch, seq_len, vocab_size) -> (batch, vocab_size)
        logits = logits[:, -1, :]
        
        # Convert logits to probabilities
        probas = torch.softmax(logits, dim=-1)
        
        # Get the index of the highest probability (greedy sampling)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)  # (batch, 1)
        
        # Append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, seq_len + 1)
    
    return idx


def generate_text(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Generate text with advanced sampling options.
    
    Supports temperature scaling, top-k sampling, and early stopping with EOS token.
    When temperature is 0, uses greedy decoding (argmax). When temperature > 0,
    uses multinomial sampling from the probability distribution.
    
    Args:
        model: The GPT model
        idx: Initial token IDs with shape (batch, seq_len)
        max_new_tokens: Number of new tokens to generate
        context_size: Maximum context length (tokens beyond this are truncated)
        temperature: Sampling temperature. 0.0 = greedy (argmax), higher = more random
        top_k: If set, only sample from the top k most likely tokens
        eos_id: End-of-sequence token ID. If generated, stop early
        
    Returns:
        torch.Tensor: Token IDs including both input and generated tokens,
                     shape (batch, seq_len + generated_tokens)
    """
    for _ in range(max_new_tokens):
        # Crop context if it exceeds context_size
        idx_cond = idx[:, -context_size:]
        
        # Get predictions
        with torch.no_grad():
            logits = model(idx_cond)
        
        # Focus only on the last time step
        # (batch, seq_len, vocab_size) -> (batch, vocab_size)
        logits = logits[:, -1, :]
        
        # Apply top-k filtering if specified
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float('-inf')).to(logits.device),
                logits
            )
        
        # Apply temperature scaling and sample
        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            # Greedy decoding
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        
        # Check for end-of-sequence token
        if idx_next == eos_id:
            break
        
        # Append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, seq_len + 1)
    
    return idx
