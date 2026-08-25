"""Loss calculation utilities for training."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader


def calc_loss_batch(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: nn.Module,
    device: torch.device | str,
) -> torch.Tensor:
    """Calculate cross-entropy loss for a single batch.
    
    Args:
        input_batch: Input token IDs with shape (batch_size, seq_len)
        target_batch: Target token IDs with shape (batch_size, seq_len)
        model: The GPT model
        device: Device to run computation on ('cpu', 'cuda', 'mps', etc.)
    
    Returns:
        torch.Tensor: Scalar loss value
    
    Notes:
        - Moves data to the specified device
        - Flattens logits and targets for cross_entropy calculation
        - Logits shape: (batch_size, seq_len, vocab_size)
        - After flatten(0, 1): (batch_size * seq_len, vocab_size)
    """
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    
    logits = model(input_batch)
    
    # Flatten logits: (batch_size, seq_len, vocab_size) -> (batch_size * seq_len, vocab_size)
    # Flatten targets: (batch_size, seq_len) -> (batch_size * seq_len)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )
    
    return loss


def calc_loss_loader(
    data_loader: DataLoader,
    model: nn.Module,
    device: torch.device | str,
    num_batches: int | None = None,
) -> float:
    """Calculate average loss across multiple batches from a DataLoader.
    
    Useful for evaluating model performance on validation/test sets without
    computing gradients for every single batch.
    
    Args:
        data_loader: PyTorch DataLoader yielding (input, target) batches
        model: The GPT model
        device: Device to run computation on ('cpu', 'cuda', 'mps', etc.)
        num_batches: Optional limit on number of batches to process.
                    If None, processes entire DataLoader.
    
    Returns:
        float: Average loss across processed batches
    
    Notes:
        - Returns NaN if DataLoader is empty
        - Processes at most min(num_batches, len(data_loader)) batches
        - Useful for quick evaluation without full pass through data
    """
    total_loss = 0.0
    
    if len(data_loader) == 0:
        return float("nan")
    
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    
    return total_loss / num_batches
