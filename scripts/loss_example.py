"""Example script demonstrating loss calculation."""

import torch
from llm import (
    GPTConfig,
    GPTModel,
    create_dataloader_v1,
    calc_loss_batch,
    calc_loss_loader,
)


def main():
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Load data
    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()
    
    # Create dataloaders
    train_loader = create_dataloader_v1(
        raw_text,
        batch_size=2,
        max_length=256,
        stride=128,
        shuffle=True,
    )
    
    # Initialize model
    config = GPTConfig()
    model = GPTModel(config)
    model.to(device)
    model.eval()  # Set to evaluation mode (no gradients)
    
    print(f"Model configuration:")
    print(f"  Vocabulary size: {config.vocab_size:,}")
    print(f"  Embedding dimension: {config.emb_dim}")
    print(f"  Number of layers: {config.n_layers}")
    print(f"  Number of heads: {config.n_heads}")
    print(f"  Context length: {config.context_length}")
    print()
    
    # Calculate loss for a single batch
    print("Calculating loss for a single batch...")
    inputs, targets = next(iter(train_loader))
    print(f"  Input shape: {inputs.shape}")
    print(f"  Target shape: {targets.shape}")
    
    with torch.no_grad():
        batch_loss = calc_loss_batch(inputs, targets, model, device)
    
    print(f"  Loss: {batch_loss.item():.4f}")
    print()
    
    # Calculate average loss across multiple batches
    print("Calculating average loss across batches...")
    with torch.no_grad():
        # Calculate loss for first 5 batches
        avg_loss_5 = calc_loss_loader(train_loader, model, device, num_batches=5)
        print(f"  Average loss (5 batches): {avg_loss_5:.4f}")
        
        # Calculate loss for all batches
        avg_loss_all = calc_loss_loader(train_loader, model, device)
        print(f"  Average loss (all {len(train_loader)} batches): {avg_loss_all:.4f}")
    
    print()
    print("Note: High loss values are expected since the model has random weights.")
    print(f"Random baseline loss ≈ ln(vocab_size) = ln({config.vocab_size}) ≈ {torch.log(torch.tensor(config.vocab_size)).item():.2f}")


if __name__ == "__main__":
    main()
