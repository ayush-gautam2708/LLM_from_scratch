"""Example script demonstrating dataloader usage."""

from llm import create_dataloader_v1


def main():
    # Load text file
    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()
    
    print(f"Total characters: {len(raw_text)}")
    print(f"First 100 characters:\n{raw_text[:100]}\n")
    
    # Create dataloader with small parameters for demonstration
    dataloader = create_dataloader_v1(
        raw_text,
        batch_size=2,
        max_length=4,
        stride=2,
        shuffle=False,
    )
    
    print(f"Total batches: {len(dataloader)}")
    print("\nFirst 3 batches:")
    
    # Iterate through first few batches
    data_iter = iter(dataloader)
    for i in range(min(3, len(dataloader))):
        inputs, targets = next(data_iter)
        print(f"\nBatch {i + 1}:")
        print(f"  Inputs shape:  {inputs.shape}")
        print(f"  Targets shape: {targets.shape}")
        print(f"  Inputs:\n{inputs}")
        print(f"  Targets:\n{targets}")
    
    # Example with typical training parameters
    print("\n" + "="*60)
    print("Creating dataloader with training parameters:")
    train_dataloader = create_dataloader_v1(
        raw_text,
        batch_size=8,
        max_length=256,
        stride=128,
        shuffle=True,
    )
    print(f"Batch size: 8")
    print(f"Max length: 256")
    print(f"Stride: 128")
    print(f"Total batches: {len(train_dataloader)}")
    
    # Show one batch
    inputs, targets = next(iter(train_dataloader))
    print(f"\nSample batch:")
    print(f"  Inputs shape:  {inputs.shape}")
    print(f"  Targets shape: {targets.shape}")


if __name__ == "__main__":
    main()
