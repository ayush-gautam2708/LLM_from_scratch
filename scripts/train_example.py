"""Example training script for GPT model."""

import torch
from llm import (
    GPTConfig,
    GPTModel,
    create_dataloader_v1,
    get_tokenizer,
    train_model_simple,
)


def main():
    # Setup device (prioritize MPS for Apple Silicon)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}\n")
    
    # Load and prepare data
    print("Loading data...")
    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()
    
    # Split into train/val (90/10 split)
    split_idx = int(len(raw_text) * 0.9)
    train_text = raw_text[:split_idx]
    val_text = raw_text[split_idx:]
    
    print(f"Total characters: {len(raw_text):,}")
    print(f"Training characters: {len(train_text):,}")
    print(f"Validation characters: {len(val_text):,}\n")
    
    # Create dataloaders
    train_loader = create_dataloader_v1(
        train_text,
        batch_size=2,
        max_length=256,
        stride=128,
        shuffle=True,
        drop_last=True,
    )
    
    val_loader = create_dataloader_v1(
        val_text,
        batch_size=2,
        max_length=256,
        stride=128,
        shuffle=False,
        drop_last=False,
    )
    
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}\n")
    
    # Initialize model
    print("Initializing model...")
    config = GPTConfig(
        vocab_size=50257,
        context_length=256,
        emb_dim=768,
        n_heads=12,
        n_layers=12,
        emb_drop_rate=0.1,
        shortcut_drop_rate=0.1,
        attn_drop_rate=0.1,
        qkv_bias=False,
    )
    
    model = GPTModel(config)
    model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}\n")
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
    
    # Get tokenizer
    tokenizer = get_tokenizer("gpt2")
    
    # Training settings
    num_epochs = 10
    eval_freq = 5
    eval_iter = 5
    start_context = "Every effort moves you"
    checkpoint_path = "weights/checkpoint.pt"
    
    print("Starting training...")
    print(f"Epochs: {num_epochs}")
    print(f"Eval frequency: every {eval_freq} steps")
    print(f"Eval iterations: {eval_iter} batches")
    print(f"Checkpoint path: {checkpoint_path}\n")
    print("=" * 70)
    
    # Train
    train_losses, val_losses, tokens_seen = train_model_simple(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=num_epochs,
        eval_freq=eval_freq,
        eval_iter=eval_iter,
        start_context=start_context,
        tokenizer=tokenizer,
        checkpoint_path=checkpoint_path,
        max_grad_norm=1.0,
    )
    
    print("\n" + "=" * 70)
    print("Training completed!")
    print(f"Final training loss: {train_losses[-1]:.3f}")
    print(f"Final validation loss: {val_losses[-1]:.3f}")
    print(f"Total tokens seen: {tokens_seen[-1]:,}")


if __name__ == "__main__":
    main()
