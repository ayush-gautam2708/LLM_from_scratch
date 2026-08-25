"""Tokenizer utilities for text encoding/decoding."""

from __future__ import annotations

import torch
import tiktoken


def get_tokenizer(encoding_name: str = "gpt2") -> tiktoken.Encoding:
    """Get a tiktoken tokenizer.
    
    Args:
        encoding_name: Name of the encoding to use (default: "gpt2")
        
    Returns:
        tiktoken.Encoding: The tokenizer instance
    """
    return tiktoken.get_encoding(encoding_name)


def text_to_token_ids(text: str, tokenizer: tiktoken.Encoding) -> torch.Tensor:
    """Convert text to token IDs tensor.
    
    Args:
        text: Input text string
        tokenizer: tiktoken tokenizer instance
        
    Returns:
        torch.Tensor: Token IDs with shape (1, seq_len)
    """
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)  # Add batch dimension
    return encoded_tensor


def token_ids_to_text(token_ids: torch.Tensor, tokenizer: tiktoken.Encoding) -> str:
    """Convert token IDs tensor back to text.
    
    Args:
        token_ids: Token IDs tensor with shape (batch, seq_len) or (seq_len,)
        tokenizer: tiktoken tokenizer instance
        
    Returns:
        str: Decoded text string
    """
    flat = token_ids.squeeze(0)  # Remove batch dimension
    return tokenizer.decode(flat.tolist())


def get_tokenizer_info(tokenizer: tiktoken.Encoding) -> dict:
    """Get information about the tokenizer.
    
    Args:
        tokenizer: tiktoken tokenizer instance
        
    Returns:
        dict: Dictionary containing tokenizer properties
    """
    info = {
        "name": tokenizer.name,
        "vocab_size": tokenizer.n_vocab,
        "max_token_value": tokenizer.max_token_value,
        "special_tokens": {
            "endoftext": tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]
            if "<|endoftext|>" in tokenizer.special_tokens_set
            else None
        },
    }
    return info


def print_tokenizer_info(tokenizer: tiktoken.Encoding) -> None:
    """Print detailed information about the tokenizer.
    
    Args:
        tokenizer: tiktoken tokenizer instance
    """
    info = get_tokenizer_info(tokenizer)
    
    print("Tokenizer Information:")
    print(f"  Name: {info['name']}")
    print(f"  Vocabulary Size: {info['vocab_size']:,}")
    print(f"  Max Token Value: {info['max_token_value']:,}")
    print(f"  Special Tokens:")
    for name, token_id in info['special_tokens'].items():
        if token_id is not None:
            print(f"    {name}: {token_id}")


def decode_token_id(token_id: int, tokenizer: tiktoken.Encoding) -> str:
    """Decode a single token ID to its string representation.
    
    Args:
        token_id: Single token ID
        tokenizer: tiktoken tokenizer instance
        
    Returns:
        str: Decoded token string
    """
    return tokenizer.decode([token_id])
