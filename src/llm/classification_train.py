"""Training utilities for classification fine-tuning.

Training loop and evaluation functions for fine-tuning GPT on
classification tasks.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from .classification_loss import (
    calc_loss_batch,
    calc_loss_loader,
    calc_accuracy_loader,
)


def train_classifier_simple(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
) -> tuple[list[float], list[float], list[float], list[float], int]:
    """Train a classification model with periodic evaluation.

    Args:
        model: Classification model (GPT + classification head)
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: PyTorch optimizer (e.g., AdamW)
        device: Device to train on ('cpu', 'cuda', 'mps')
        num_epochs: Number of training epochs
        eval_freq: Evaluate every N training steps
        eval_iter: Number of batches to use for evaluation

    Returns:
        (train_losses, val_losses, train_accs, val_accs, examples_seen)
    """
    # Tracking metrics
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    # Main training loop
    for epoch in range(num_epochs):
        model.train()  # Sets model to training mode

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()  # Resets loss gradients from previous batch

            # Calculate loss
            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )

            loss.backward()  # Calculates loss gradients
            optimizer.step()  # Updates model weights using loss gradients

            # Track examples instead of tokens
            examples_seen += input_batch.shape[0]
            global_step += 1

            # Optional evaluation step
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)

                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, "
                      f"Val loss {val_loss:.3f}")

        # Calculate accuracy after each epoch
        train_accuracy = calc_accuracy_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_accuracy = calc_accuracy_loader(
            val_loader, model, device, num_batches=eval_iter
        )

        print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy*100:.2f}%")

        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


def evaluate_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device | str,
    eval_iter: int,
) -> tuple[float, float]:
    """Evaluate model on training and validation data.

    Args:
        model: Classification model
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Device to evaluate on
        eval_iter: Number of batches to evaluate

    Returns:
        (train_loss, val_loss)
    """
    model.eval()

    with torch.no_grad():
        train_loss = calc_loss_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_loss = calc_loss_loader(
            val_loader, model, device, num_batches=eval_iter
        )

    model.train()

    return train_loss, val_loss


def train_classifier_with_logging(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    checkpoint_path: str | None = None,
) -> dict:
    """Train classifier with enhanced logging and checkpointing.

    Extended version with model checkpointing and detailed metrics.

    Args:
        model: Classification model
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: PyTorch optimizer
        device: Device to train on
        num_epochs: Number of training epochs
        eval_freq: Evaluate every N training steps
        eval_iter: Number of batches to use for evaluation
        checkpoint_path: Optional path to save model checkpoints

    Returns:
        Dictionary with training history and metrics
    """
    from .checkpoint import save_checkpoint

    # Tracking metrics
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    examples_seen, global_step = 0, -1
    best_val_loss = float('inf')

    print("=" * 70)
    print("Starting Classification Fine-Tuning")
    print("=" * 70)
    print(f"Epochs: {num_epochs}")
    print(f"Evaluation frequency: every {eval_freq} steps")
    print(f"Device: {device}")
    print("=" * 70)

    # Main training loop
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()

            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            examples_seen += input_batch.shape[0]
            global_step += 1

            # Periodic evaluation
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)

                print(f"\nEp {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

                # Save best model
                if checkpoint_path and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        step=global_step,
                        train_loss=train_loss,
                        val_loss=val_loss,
                        filepath=checkpoint_path,
                    )
                    print(f"✓ Saved checkpoint (val_loss: {val_loss:.3f})")

        # End-of-epoch evaluation
        train_accuracy = calc_accuracy_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_accuracy = calc_accuracy_loader(
            val_loader, model, device, num_batches=eval_iter
        )

        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

        avg_epoch_loss = epoch_loss / len(train_loader)
        print(f"\nEpoch {epoch+1}/{num_epochs} Summary:")
        print(f"  Avg Loss: {avg_epoch_loss:.3f}")
        print(f"  Train Acc: {train_accuracy*100:.2f}%")
        print(f"  Val Acc: {val_accuracy*100:.2f}%")
        print("-" * 70)

    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"Total examples seen: {examples_seen:,}")
    print(f"Best validation loss: {best_val_loss:.3f}")
    print(f"Final validation accuracy: {val_accs[-1]*100:.2f}%")

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "examples_seen": examples_seen,
        "best_val_loss": best_val_loss,
    }
