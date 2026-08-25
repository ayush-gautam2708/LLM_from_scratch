"""Classification dataset utilities.

PyTorch Dataset class for text classification tasks with tokenization,
truncation, and padding.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken


class FinancialSentimentDataset(Dataset):
    """Dataset for financial sentiment classification.
    
    Args:
        jsonl_file: Path to JSONL file with 'text' and 'label' fields
        tokenizer: tiktoken tokenizer instance
        max_length: Maximum sequence length (None = use longest in dataset)
        pad_token_id: Token ID for padding (default: 50256 for GPT-2 <|endoftext|>)
    
    Example:
        tokenizer = tiktoken.get_encoding("gpt2")
        dataset = FinancialSentimentDataset(
            "data/finsent/train_split.jsonl",
            tokenizer,
            max_length=256
        )
    """
    
    def __init__(
        self,
        jsonl_file: str | Path,
        tokenizer: tiktoken.Encoding,
        max_length: int | None = None,
        pad_token_id: int = 50256,
    ) -> None:
        self.tokenizer = tokenizer
        self.pad_token_id = pad_token_id
        
        # Load data
        self.texts = []
        self.labels = []
        
        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                self.texts.append(item["text"])
                self.labels.append(item["label"])
        
        # Tokenize all texts
        self.encoded_texts = [
            tokenizer.encode(text, allowed_special={'<|endoftext|>'})
            for text in self.texts
        ]
        
        # Determine max_length
        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
        
        # Truncate sequences that are longer than max_length
        self.encoded_texts = [
            encoded_text[:self.max_length]
            for encoded_text in self.encoded_texts
        ]
        
        # Pad sequences to max_length
        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]
    
    def __len__(self) -> int:
        return len(self.labels)
    
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a single sample.
        
        Returns:
            encoded: Tokenized and padded text (max_length,)
            label: Classification label (scalar)
        """
        encoded = self.encoded_texts[index]
        label = self.labels[index]
        
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )
    
    def _longest_encoded_length(self) -> int:
        """Find the longest sequence length in the dataset."""
        max_length = 0
        for encoded_text in self.encoded_texts:
            encoded_length = len(encoded_text)
            if encoded_length > max_length:
                max_length = encoded_length
        return max_length


def create_classification_dataloader(
    jsonl_file: str | Path,
    batch_size: int = 8,
    max_length: int = 256,
    shuffle: bool = True,
    drop_last: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader for classification tasks.
    
    Convenience function that creates dataset and dataloader in one call,
    similar to create_dataloader_v1 for language modeling.
    
    Args:
        jsonl_file: Path to JSONL file with 'text' and 'label' fields
        batch_size: Number of samples per batch
        max_length: Maximum sequence length
        shuffle: Whether to shuffle the data
        drop_last: Whether to drop the last incomplete batch
        num_workers: Number of worker processes for data loading
    
    Returns:
        DataLoader instance
    
    Example:
        train_loader = create_classification_dataloader(
            "data/finsent/train_split.jsonl",
            batch_size=8,
            max_length=256,
            shuffle=True
        )
    """
    # Initialize tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")
    
    # Create dataset
    dataset = FinancialSentimentDataset(
        jsonl_file=jsonl_file,
        tokenizer=tokenizer,
        max_length=max_length,
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
    
    return dataloader


def get_dataset_stats(jsonl_file: str | Path) -> dict:
    """Get statistics about a dataset file.
    
    Args:
        jsonl_file: Path to JSONL file
    
    Returns:
        Dictionary with dataset statistics
    """
    texts = []
    labels = []
    
    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            texts.append(item["text"])
            labels.append(item["label"])
    
    # Count labels
    label_counts = {}
    for label in labels:
        label_counts[label] = label_counts.get(label, 0) + 1
    
    # Text length statistics
    text_lengths = [len(text) for text in texts]
    
    return {
        "num_samples": len(labels),
        "num_classes": len(set(labels)),
        "label_counts": label_counts,
        "avg_text_length": sum(text_lengths) / len(text_lengths),
        "min_text_length": min(text_lengths),
        "max_text_length": max(text_lengths),
    }
