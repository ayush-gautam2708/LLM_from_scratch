"""Fine-tune GPT-2 on Financial Sentiment Classification.

This script loads pretrained GPT-2 124M weights, replaces the output head
with a classification head, and fine-tunes on the FinSent dataset.

Dataset: FinSent-CoT - 15,249 perfectly balanced samples
- Train: 10,674 (70%)
- Validation: 1,525 (10%)
- Test: 3,050 (20%)
- Classes: 3 (Negative, Neutral, Positive) - 33.3% each

Hyperparameter Recommendations:
-------------------------------
Current (Balanced Speed/Accuracy):
- batch_size=16, lr=1e-4, epochs=3
- Training time: ~10-15 minutes on M1 Max
- Expected accuracy: ~88-92%

For Better Accuracy (Slower):
- batch_size=8, lr=5e-5, epochs=5
- Training time: ~20-25 minutes
- Expected accuracy: ~90-94%

For Faster Training (Lower Accuracy):
- batch_size=32, lr=2e-4, epochs=2
- Training time: ~5-8 minutes
- Expected accuracy: ~85-88%
"""

import time
import torch
from llm import (
    create_classification_dataloader,
    create_gpt_from_pretrained,
    train_classifier_simple,
    calc_accuracy_loader,
)


def main():
    """Main fine-tuning pipeline."""
    print("=" * 70)
    print("Financial Sentiment Classification Fine-Tuning")
    print("=" * 70)
    
    # Setup device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    print(f"\nUsing device: {device}\n")
    
    # Hyperparameters optimized for maximum accuracy
    # Dataset: 10,674 train / 1,525 val / 3,050 test samples (perfectly balanced)
    batch_size = 8  # Smaller batch for better accuracy
    num_workers = 0  # Compatible with most computers
    max_length = None  # Auto-detect from dataset using _longest_encoded_length
    num_classes = 3  # Negative, Neutral, Positive
    num_epochs = 5  # More epochs for convergence
    learning_rate = 5e-5  # Conservative learning rate
    eval_freq = 50  # Evaluate every 50 steps (~13 times per epoch)
    eval_iter = 10  # Use 10 batches for reliable evaluation

    print("Hyperparameters:")
    print(f"  Batch size: {batch_size} (train batches per epoch: {10674//batch_size})")
    print(f"  Max sequence length: Auto-detected from dataset")
    print(f"  Number of classes: {num_classes}")
    print(f"  Number of epochs: {num_epochs}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Evaluation frequency: every {eval_freq} steps")
    print(f"  Total training steps: {(10674//batch_size) * num_epochs}")
    print()
    print("Strategy: High Accuracy (slower but best results)")
    print("Alternative: batch_size=16, lr=1e-4, epochs=3 for faster training")
    print()
    
    # Create dataloaders
    print("Loading datasets...")
    train_loader = create_classification_dataloader(
        jsonl_file="data/finsent/train_split.jsonl",
        batch_size=batch_size,
        max_length=max_length,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
    )
    
    val_loader = create_classification_dataloader(
        jsonl_file="data/finsent/val_split.jsonl",
        batch_size=batch_size,
        max_length=max_length,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )
    
    test_loader = create_classification_dataloader(
        jsonl_file="data/finsent/test_split.jsonl",
        batch_size=batch_size,
        max_length=max_length,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )
    
    print(f"✓ Train batches: {len(train_loader)}")
    print(f"✓ Validation batches: {len(val_loader)}")
    print(f"✓ Test batches: {len(test_loader)}")
    print(f"✓ Detected max sequence length: {train_loader.dataset.max_length}")
    print()
    
    # Load pretrained GPT-2 model
    print("Loading pretrained GPT-2 124M model...")
    model, settings = create_gpt_from_pretrained(
        model_size="124M",
        models_dir="gpt2"
    )
    print("✓ Pretrained weights loaded\n")
    
    # Replace output head with classification head
    print("Replacing output head with classification layer...")
    torch.manual_seed(123)
    model.out_head = torch.nn.Linear(
        in_features=settings["n_embd"],
        out_features=num_classes
    )
    print(f"✓ Classification head: {settings['n_embd']} → {num_classes} classes\n")
    
    # Freeze all layers except last transformer block and output head
    print("Freezing layers...")
    print("Strategy: Fine-tune only last transformer block + classification head")
    
    # Freeze all parameters first
    for param in model.parameters():
        param.requires_grad = False
    
    # Unfreeze last transformer block
    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True
    
    # Unfreeze final layer norm
    for param in model.final_norm.parameters():
        param.requires_grad = True
    
    # Unfreeze classification head (always trainable since it's new)
    for param in model.out_head.parameters():
        param.requires_grad = True
    
    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Total parameters: {total_params:,}")
    print(f"✓ Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")
    print(f"✓ Frozen parameters: {total_params - trainable_params:,}\n")
    
    # Move model to device
    model.to(device)
    
    # Setup optimizer
    torch.manual_seed(123)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.1
    )
    print(f"Optimizer: AdamW (lr={learning_rate}, weight_decay=0.1)\n")
    
    # Train the model
    print("=" * 70)
    print("Starting Training")
    print("=" * 70)
    print()
    
    start_time = time.time()
    
    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=num_epochs,
        eval_freq=eval_freq,
        eval_iter=eval_iter,
    )
    
    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    
    print()
    print("=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"Training time: {execution_time_minutes:.2f} minutes")
    print(f"Examples seen: {examples_seen:,}")
    print(f"Final validation accuracy: {val_accs[-1]*100:.2f}%\n")
    
    # Evaluate on test set
    print("Evaluating on test set...")
    model.eval()
    test_accuracy = calc_accuracy_loader(
        test_loader,
        model,
        device,
        num_batches=None  # Evaluate on full test set
    )
    print(f"Test accuracy: {test_accuracy*100:.2f}%\n")
    
    # Save the fine-tuned model
    print("Saving fine-tuned model...")
    save_path = "weights/finetuned_gpt2_financial.pt"
    
    # Create weights directory if it doesn't exist
    import os
    os.makedirs("weights", exist_ok=True)
    
    # Save model state dict
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'test_accuracy': test_accuracy,
        'examples_seen': examples_seen,
        'num_classes': num_classes,
        'settings': settings,
        'max_length': train_loader.dataset.max_length,
    }, save_path)
    
    print(f"✓ Model saved to {save_path}\n")
    
    # Print summary
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Training accuracy: {train_accs[-1]*100:.2f}%")
    print(f"Validation accuracy: {val_accs[-1]*100:.2f}%")
    print(f"Test accuracy: {test_accuracy*100:.2f}%")
    print(f"Training time: {execution_time_minutes:.2f} minutes")
    print("=" * 70)


if __name__ == "__main__":
    main()
