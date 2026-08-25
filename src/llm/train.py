"""Training utilities for GPT model."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader
import tiktoken

from .loss import calc_loss_batch, calc_loss_loader
from .generate import generate_text
from .tokenizer import text_to_token_ids, token_ids_to_text
from .checkpoint import save_checkpoint


def train_model_simple(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    start_context: str,
    tokenizer: tiktoken.Encoding,
    checkpoint_path: str | None = None,
    max_grad_norm: float = 1.0,
) -> tuple[list[float], list[float], list[int]]:
    """Train the GPT model with periodic evaluation and sample generation.
    
    Args:
        model: The GPT model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        optimizer: PyTorch optimizer (e.g., AdamW)
        device: Device to train on ('cpu', 'cuda', 'mps', etc.)
        num_epochs: Number of training epochs
        eval_freq: Evaluate every N training steps
        eval_iter: Number of batches to use for evaluation
        start_context: Starting text for sample generation
        tokenizer: tiktoken tokenizer instance
        checkpoint_path: Optional path to save checkpoints
        max_grad_norm: Maximum gradient norm for clipping (default: 1.0)
    
    Returns:
        tuple: (train_losses, val_losses, track_tokens_seen)
            - train_losses: List of training losses at evaluation points
            - val_losses: List of validation losses at evaluation points
            - track_tokens_seen: List of total tokens seen at each evaluation
    """
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1
    
    # Start the main training loop
    for epoch in range(num_epochs):
        model.train()
        
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            optimizer.step()
            
            tokens_seen += input_batch.numel()
            global_step += 1
            
            # Periodic evaluation
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, "
                      f"Val loss {val_loss:.3f}")
                
                generate_and_print_sample(
                    model, tokenizer, device, start_context
                )
                
                # Save checkpoint if path provided
                if checkpoint_path:
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        step=global_step,
                        train_loss=train_loss,
                        val_loss=val_loss,
                        filepath=checkpoint_path,
                    )
    
    return train_losses, val_losses, track_tokens_seen


def evaluate_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device | str,
    eval_iter: int,
) -> tuple[float, float]:
    """Evaluate model on training and validation data.
    
    Args:
        model: The GPT model
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        device: Device to evaluate on
        eval_iter: Number of batches to evaluate
    
    Returns:
        tuple: (train_loss, val_loss)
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


def generate_and_print_sample(
    model: nn.Module,
    tokenizer: tiktoken.Encoding,
    device: torch.device | str,
    start_context: str,
) -> None:
    """Generate and print a text sample from the model.
    
    Args:
        model: The GPT model
        tokenizer: tiktoken tokenizer instance
        device: Device to generate on
        start_context: Starting text for generation
    """
    model.eval()
    
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    
    with torch.no_grad():
        token_ids = generate_text(
            model=model,
            idx=encoded,
            max_new_tokens=50,
            context_size=context_size,
        )
    
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))
    
    model.train()
