"""Classification loss functions for fine-tuning.

Loss calculation utilities for text classification tasks that use
the last token representation for prediction.
"""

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
    """Calculate loss for a single batch in classification task.
    
    Uses only the last token's logits for classification prediction.
    
    Args:
        input_batch: Input token IDs (batch_size, seq_len)
        target_batch: Target labels (batch_size,)
        model: Classification model (GPT + classification head)
        device: Device to run on
    
    Returns:
        Loss value (scalar tensor)
    """
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    
    # Get logits from model (batch_size, num_classes)
    # The classification model should return logits for all tokens,
    # but we only use the last token for classification
    logits = model(input_batch)[:, -1, :]  # Take last token only
    
    # Calculate cross-entropy loss
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    
    return loss


def calc_loss_loader(
    data_loader: DataLoader,
    model: nn.Module,
    device: torch.device | str,
    num_batches: int | None = None,
) -> float:
    """Calculate average loss over a data loader.
    
    Args:
        data_loader: DataLoader with (input, target) batches
        model: Classification model
        device: Device to run on
        num_batches: Number of batches to evaluate (None = all)
    
    Returns:
        Average loss across batches
    """
    total_loss = 0.0
    
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )
            total_loss += loss.item()
        else:
            break
    
    return total_loss / num_batches


def calc_accuracy_loader(
    data_loader: DataLoader,
    model: nn.Module,
    device: torch.device | str,
    num_batches: int | None = None,
) -> float:
    """Calculate accuracy over a data loader.
    
    Args:
        data_loader: DataLoader with (input, target) batches
        model: Classification model
        device: Device to run on
        num_batches: Number of batches to evaluate (None = all)
    
    Returns:
        Accuracy as a fraction (0.0 to 1.0)
    """
    model.eval()
    correct_predictions = 0
    total_predictions = 0
    
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    
    with torch.no_grad():
        for i, (input_batch, target_batch) in enumerate(data_loader):
            if i < num_batches:
                input_batch = input_batch.to(device)
                target_batch = target_batch.to(device)
                
                # Get predictions (last token logits)
                logits = model(input_batch)[:, -1, :]
                predictions = torch.argmax(logits, dim=-1)
                
                # Count correct predictions
                correct_predictions += (predictions == target_batch).sum().item()
                total_predictions += target_batch.size(0)
            else:
                break
    
    return correct_predictions / total_predictions if total_predictions > 0 else 0.0


