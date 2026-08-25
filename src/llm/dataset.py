"""Dataset utilities for GPT training."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken


class GPTDatasetV1(Dataset):
    """Dataset for GPT training with sliding window tokenization.
    
    Creates overlapping windows of tokens from the input text using a
    sliding window approach. Each sample contains input tokens (x) and
    target tokens (y), where y is x shifted by one position.
    
    Args:
        txt: Input text string
        tokenizer: tiktoken tokenizer instance
        max_length: Maximum sequence length for each sample
        stride: Number of positions to slide the window (smaller = more overlap)
    
    Example:
        Text: "Hello world, this is a test"
        max_length: 4
        stride: 2
        
        Sample 1: tokens[0:4] -> x, tokens[1:5] -> y
        Sample 2: tokens[2:6] -> x, tokens[3:7] -> y
        Sample 3: tokens[4:8] -> x, tokens[5:9] -> y
    """
    
    def __init__(
        self,
        txt: str,
        tokenizer: tiktoken.Encoding,
        max_length: int,
        stride: int,
    ) -> None:
        self.input_ids = []
        self.target_ids = []
        
        # Tokenize the entire text
        token_ids = tokenizer.encode(txt, allowed_special={'<|endoftext|>'})
        
        # Create sliding windows
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]
            
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))
    
    def __len__(self) -> int:
        return len(self.input_ids)
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(
    txt: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader for GPT training.
    
    Args:
        txt: Input text string
        batch_size: Number of samples per batch
        max_length: Maximum sequence length for each sample
        stride: Number of positions to slide the window
        shuffle: Whether to shuffle the data
        drop_last: Whether to drop the last incomplete batch
        num_workers: Number of worker processes for data loading
    
    Returns:
        DataLoader: PyTorch DataLoader instance
    
    Notes:
        - drop_last=True is recommended to prevent loss spikes during
          training caused by incomplete batches
        - Smaller stride values create more overlap between samples,
          increasing the effective dataset size
    """
    # Initialize the tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")
    
    # Create dataset
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
    
    return dataloader
