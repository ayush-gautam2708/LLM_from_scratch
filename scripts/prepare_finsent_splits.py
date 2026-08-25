"""Prepare train/val/test splits for FinSent dataset.

This script loads the FinSent-CoT dataset, creates stratified splits,
and saves them as separate files for fine-tuning.
"""

import json
import random
from pathlib import Path


def stratified_split(data_file, train_frac=0.7, val_frac=0.1, random_state=123):
    """Create stratified train/val/test splits maintaining class distribution.
    
    Args:
        data_file: Path to JSONL file with 'text' and 'label' fields
        train_frac: Fraction for training (default: 0.7)
        val_frac: Fraction for validation (default: 0.1)
        random_state: Random seed for reproducibility
    
    Returns:
        train_data, val_data, test_data: Lists of (text, label) tuples
    """
    random.seed(random_state)
    
    # Load all data
    print(f"Loading data from {data_file}...")
    all_data = []
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            all_data.append((item["text"], item["label"]))
    
    print(f"Loaded {len(all_data):,} total samples")
    
    # Group by class
    class_data = {}
    for text, label in all_data:
        if label not in class_data:
            class_data[label] = []
        class_data[label].append((text, label))
    
    # Display class distribution
    print("\nClass distribution:")
    label_names = {0: "Negative", 1: "Neutral", 2: "Positive"}
    for label in sorted(class_data.keys()):
        count = len(class_data[label])
        percentage = (count / len(all_data)) * 100
        print(f"  {label_names[label]:8s}: {count:5d} ({percentage:5.1f}%)")
    
    # Shuffle each class
    for label in class_data:
        random.shuffle(class_data[label])
    
    # Split each class proportionally
    train_data, val_data, test_data = [], [], []
    
    for label, samples in class_data.items():
        n = len(samples)
        train_end = int(n * train_frac)
        val_end = train_end + int(n * val_frac)
        
        train_data.extend(samples[:train_end])
        val_data.extend(samples[train_end:val_end])
        test_data.extend(samples[val_end:])
    
    # Shuffle final splits
    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)
    
    print(f"\nSplit sizes:")
    print(f"  Train:      {len(train_data):5d} ({len(train_data)/len(all_data)*100:5.1f}%)")
    print(f"  Validation: {len(val_data):5d} ({len(val_data)/len(all_data)*100:5.1f}%)")
    print(f"  Test:       {len(test_data):5d} ({len(test_data)/len(all_data)*100:5.1f}%)")
    
    # Verify class distribution in each split
    print("\nVerifying stratification:")
    for split_name, split_data in [("Train", train_data), ("Val", val_data), ("Test", test_data)]:
        split_counts = {}
        for _, label in split_data:
            split_counts[label] = split_counts.get(label, 0) + 1
        
        print(f"\n  {split_name}:")
        for label in sorted(split_counts.keys()):
            count = split_counts[label]
            percentage = (count / len(split_data)) * 100
            print(f"    {label_names[label]:8s}: {count:5d} ({percentage:5.1f}%)")
    
    return train_data, val_data, test_data


def save_split(data, output_file):
    """Save split data to JSONL file.
    
    Args:
        data: List of (text, label) tuples
        output_file: Path to output JSONL file
    """
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        for text, label in data:
            json_line = {"text": text, "label": label}
            f.write(json.dumps(json_line) + "\n")
    
    print(f"✓ Saved {len(data):,} samples to {output_file}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Create stratified train/val/test splits"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/finsent/train.jsonl",
        help="Input JSONL file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/finsent",
        help="Output directory for splits",
    )
    parser.add_argument(
        "--train-frac",
        type=float,
        default=0.7,
        help="Training fraction (default: 0.7)",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.1,
        help="Validation fraction (default: 0.1)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=123,
        help="Random seed (default: 123)",
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("FinSent Dataset Splitter")
    print("=" * 70)
    print()
    
    # Create splits
    train_data, val_data, test_data = stratified_split(
        args.input,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        random_state=args.random_seed,
    )
    
    # Save splits
    print("\nSaving splits...")
    output_dir = Path(args.output_dir)
    save_split(train_data, output_dir / "train_split.jsonl")
    save_split(val_data, output_dir / "val_split.jsonl")
    save_split(test_data, output_dir / "test_split.jsonl")
    
    print("\n" + "=" * 70)
    print("Splits created successfully!")
    print("=" * 70)
    print("\nFiles created:")
    print(f"  {output_dir / 'train_split.jsonl'}")
    print(f"  {output_dir / 'val_split.jsonl'}")
    print(f"  {output_dir / 'test_split.jsonl'}")


if __name__ == "__main__":
    main()
