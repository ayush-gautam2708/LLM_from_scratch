"""Model checkpointing utilities."""

from __future__ import annotations

import torch
from torch import nn
from pathlib import Path


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    train_loss: float,
    val_loss: float,
    filepath: str | Path,
) -> None:
    """Save model checkpoint.
    
    Args:
        model: The model to save
        optimizer: The optimizer state to save
        epoch: Current epoch number
        step: Current global step
        train_loss: Current training loss
        val_loss: Current validation loss
        filepath: Path to save checkpoint
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "train_loss": train_loss,
        "val_loss": val_loss,
    }
    
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(
    filepath: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str = "cpu",
) -> dict:
    """Load model checkpoint.
    
    Args:
        filepath: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optional optimizer to load state into
        device: Device to load model to
    
    Returns:
        dict: Checkpoint metadata (epoch, step, losses)
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")
    
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    metadata = {
        "epoch": checkpoint.get("epoch", 0),
        "step": checkpoint.get("step", 0),
        "train_loss": checkpoint.get("train_loss", float("nan")),
        "val_loss": checkpoint.get("val_loss", float("nan")),
    }
    
    print(f"Checkpoint loaded from {filepath}")
    print(f"  Epoch: {metadata['epoch']}, Step: {metadata['step']}")
    print(f"  Train loss: {metadata['train_loss']:.4f}, Val loss: {metadata['val_loss']:.4f}")
    
    return metadata


def save_model_weights(
    model: nn.Module,
    filepath: str | Path,
) -> None:
    """Save only model weights (no optimizer state).
    
    Args:
        model: The model to save
        filepath: Path to save weights
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(model.state_dict(), filepath)
    print(f"Model weights saved to {filepath}")


def load_model_weights(
    filepath: str | Path,
    model: nn.Module,
    device: torch.device | str = "cpu",
) -> None:
    """Load only model weights.
    
    Args:
        filepath: Path to weights file
        model: Model to load weights into
        device: Device to load model to
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Weights file not found: {filepath}")
    
    state_dict = torch.load(filepath, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    
    print(f"Model weights loaded from {filepath}")
