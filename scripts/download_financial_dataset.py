"""Download and prepare FinSent-CoT financial sentiment dataset.

This script downloads the FinSent-CoT dataset from Hugging Face,
explores its structure, and saves it locally for fine-tuning.

FinSent-CoT features 16,944 perfectly balanced samples across 3 classes
(positive/negative/neutral) with rich context from financial sources.
"""

import json
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("Error: 'datasets' library not found.")
    print("Install it with: pip install datasets")
    print("Or using uv: uv pip install datasets")
    exit(1)


def download_and_prepare_dataset(
    dataset_name: str = "finsent",
    output_dir: str = "data/finsent",
    save_json: bool = True,
) -> None:
    """Download FinSent-CoT dataset and prepare it for fine-tuning.
    
    Args:
        dataset_name: Dataset to download ("finsent" or "phrasebank")
        output_dir: Directory to save processed data
        save_json: Whether to save as JSON files
    """
    print("=" * 70)
    print("Financial Sentiment Dataset Downloader")
    print("=" * 70)
    
    # Download dataset based on choice
    print("Downloading dataset...")
    
    if dataset_name == "finsent":
        print("\nDataset: FinSent-CoT")
        print("Source: Hugging Face (Ayansk11/FinSenti-Dataset)")
        print("Size: 16,944 perfectly balanced samples")
        print("Config: raw (original dataset without fine-tuning format)\n")
        try:
            dataset = load_dataset("Ayansk11/FinSenti-Dataset", "raw")
        except Exception as e:
            print(f"Error downloading FinSent-CoT: {e}")
            print("\nPlease check your internet connection or try:")
            print("  pip install datasets --upgrade")
            return
    else:
        print("\nDataset: Financial PhraseBank")
        print("Source: Hugging Face (takala/financial_phrasebank)")
        print("Size: 3,100 samples (imbalanced)\n")
        try:
            dataset = load_dataset("takala/financial_phrasebank", "sentences_50agree")
        except Exception as e:
            print(f"Error downloading Financial PhraseBank: {e}")
            return
    
    print("✓ Dataset downloaded successfully!\n")
    
    # Display dataset structure
    print("Dataset Structure:")
    print("-" * 70)
    print(dataset)
    print()
    
    # Get the appropriate split
    if "train" in dataset:
        all_data = dataset["train"]
        print("Using 'train' split from dataset")
    else:
        all_data = list(dataset.values())[0]
        print(f"Using '{list(dataset.keys())[0]}' split from dataset")
    
    # Display statistics
    print("\nDataset Statistics:")
    print("-" * 70)
    print(f"Total samples: {len(all_data):,}")
    
    # Count labels - handle different label formats
    label_names = {0: "Negative", 1: "Neutral", 2: "Positive"}
    label_counts = {}
    
    # Detect label field name
    first_item = all_data[0]
    label_field = None
    text_field = None
    
    if "label" in first_item:
        label_field = "label"
    elif "sentiment" in first_item:
        label_field = "sentiment"
    
    if "sentence" in first_item:
        text_field = "sentence"
    elif "text" in first_item:
        text_field = "text"
    elif "instruction" in first_item:
        text_field = "instruction"
    
    for item in all_data:
        label = item[label_field]
        # Handle string labels
        if isinstance(label, str):
            label = label.lower()
            if "negative" in label or "bearish" in label:
                label = 0
            elif "neutral" in label:
                label = 1
            elif "positive" in label or "bullish" in label:
                label = 2
        label_counts[label] = label_counts.get(label, 0) + 1
    
    print("\nLabel Distribution:")
    for label_id, count in sorted(label_counts.items()):
        label_name = label_names.get(label_id, f"Label {label_id}")
        percentage = (count / len(all_data)) * 100
        print(f"  {label_name:8s}: {count:5d} ({percentage:5.1f}%)")
    
    # Calculate imbalance ratio
    min_count = min(label_counts.values())
    max_count = max(label_counts.values())
    imbalance_ratio = max_count / min_count
    print(f"\nImbalance Ratio: {imbalance_ratio:.2f}:1")
    if imbalance_ratio < 1.5:
        print("✓ Dataset is well-balanced!")
    elif imbalance_ratio < 3.0:
        print("⚠ Moderate imbalance (consider class weighting)")
    else:
        print("⚠ High imbalance (use class weighting or downsample)")
    
    # Display sample examples
    print("\nSample Examples:")
    print("-" * 70)
    for i in range(min(3, len(all_data))):
        item = all_data[i]
        label = item[label_field]
        if isinstance(label, str):
            label_name = label
        else:
            label_name = label_names.get(label, f"Label {label}")
        
        text = item[text_field]
        print(f"\nExample {i+1}:")
        print(f"  Sentiment: {label_name}")
        print(f"  Text: {text[:150]}...")
    
    # Save to local directory if requested
    if save_json:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\nSaving dataset to {output_path}/")
        
        # Save as JSON lines
        train_file = output_path / "train.jsonl"
        with open(train_file, "w", encoding="utf-8") as f:
            for item in all_data:
                # Normalize label
                label = item[label_field]
                if isinstance(label, str):
                    label = label.lower()
                    if "negative" in label or "bearish" in label:
                        label = 0
                    elif "neutral" in label:
                        label = 1
                    elif "positive" in label or "bullish" in label:
                        label = 2
                
                json_line = {
                    "text": item[text_field],
                    "label": label,
                }
                f.write(json.dumps(json_line) + "\n")
        
        print(f"✓ Saved {len(all_data)} examples to {train_file}")
        
        # Save metadata
        metadata = {
            "dataset_name": dataset_name,
            "total_samples": len(all_data),
            "label_distribution": {
                label_names[k]: v for k, v in label_counts.items()
            },
            "label_mapping": label_names,
            "imbalance_ratio": f"{imbalance_ratio:.2f}:1",
        }
        
        metadata_file = output_path / "metadata.json"
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✓ Saved metadata to {metadata_file}")
    
    print("\n" + "=" * 70)
    print("Dataset preparation complete!")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Review the sample examples above")
    print("  2. Run the fine-tuning script: python scripts/finetune_financial.py")
    print("  3. Check the saved files in:", output_dir)


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Download financial sentiment datasets"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="finsent",
        choices=["finsent", "phrasebank"],
        help="Dataset to download (default: finsent)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for processed data (default: data/{dataset_name})",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save dataset to disk (just download and explore)",
    )
    
    args = parser.parse_args()
    
    # Set default output directory based on dataset
    if args.output_dir is None:
        if args.dataset == "finsent":
            args.output_dir = "data/finsent"
        else:
            args.output_dir = "data/financial_phrasebank"
    
    download_and_prepare_dataset(
        dataset_name=args.dataset,
        output_dir=args.output_dir,
        save_json=not args.no_save,
    )


if __name__ == "__main__":
    main()
