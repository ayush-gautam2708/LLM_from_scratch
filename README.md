# GPT-2 from Scratch: Build Your Own Large Language Model

A complete, production-ready implementation of the **GPT-2 transformer architecture** built from scratch in **PyTorch**. Learn how large language models (LLMs) work by implementing every component - from multi-head attention to training loops.

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📚 Table of Contents

- [Features](#features)
- [Quick Start](#quick-start)
- [Architecture Overview](#architecture-overview)
- [Model Specifications](#model-specifications)
- [Installation](#installation)
- [Usage Examples](#usage-examples)
- [Project Structure](#project-structure)
- [Training Your Own Model](#training-your-own-model)
- [Technical Details](#technical-details)
- [Contributing](#contributing)
- [Resources](#resources)

## ✨ Features

- **Complete GPT-2 Implementation**: Full transformer architecture with 163M parameters
- **Training Pipeline**: End-to-end training with checkpointing, gradient clipping, and evaluation
- **Text Generation**: Greedy sampling for autoregressive text generation
- **Modern PyTorch**: Clean, modular code using PyTorch 2.11+
- **GPU Acceleration**: Supports CUDA, MPS (Apple Silicon), and CPU
- **Production Ready**: Includes data loading, loss functions, and model checkpointing
- **Educational**: Well-documented code explaining transformer concepts
- **Tokenization**: BPE tokenization using tiktoken (GPT-2 compatible)

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/yourusername/llm-from-scratch.git
cd llm-from-scratch

# Install dependencies
uv sync

# Train a small model
uv run python scripts/train_example.py

# Generate text
uv run python scripts/generate_example.py
```

## 🏗️ Architecture Overview

### GPT-2 Transformer Architecture

Our implementation follows the original GPT-2 architecture with decoder-only transformers, multi-head self-attention, and position-wise feed-forward networks.

```
┌─────────────────────────────────────────────────────────────┐
│                       Input Token IDs                       │
│                     (batch, seq_len)                        │
└───────────────────────────┬─────────────────────────────────┘
                            │
                ┌───────────┴───────────┐
                │                       │
        ┌───────▼────────┐     ┌───────▼──────────┐
        │ Token Embedding│     │Position Embedding│
        │  (50257, 768)  │     │  (1024, 768)     │
        └───────┬────────┘     └───────┬──────────┘
                │                       │
                └───────────┬───────────┘
                            │ Add
                    ┌───────▼──────────┐
                    │ Embedding Dropout│
                    └───────┬──────────┘
                            │
        ┌───────────────────▼───────────────────┐
        │     Transformer Block × 12            │
        │  ┌─────────────────────────────────┐  │
        │  │  LayerNorm (768)                │  │
        │  │          ↓                      │  │
        │  │  Multi-Head Attention (12 heads)│  │
        │  │    • Q, K, V projections        │  │
        │  │    • Attention dropout          │  │
        │  │    • Output projection          │  │
        │  │          ↓                      │  │
        │  │  Residual Dropout               │  │
        │  │          ↓                      │  │
        │  │  Add Residual                   │  │
        │  │          ↓                      │  │
        │  │  LayerNorm (768)                │  │
        │  │          ↓                      │  │
        │  │  Feed-Forward Network           │  │
        │  │    • Linear (768 → 3072)        │  │
        │  │    • GELU activation            │  │
        │  │    • Linear (3072 → 768)        │  │
        │  │          ↓                      │  │
        │  │  Residual Dropout               │  │
        │  │          ↓                      │  │
        │  │  Add Residual                   │  │
        │  └─────────────────────────────────┘  │
        └───────────────────┬───────────────────┘
                            │
                    ┌───────▼────────┐
                    │ Final LayerNorm│
                    │     (768)      │
                    └───────┬────────┘
                            │
                    ┌───────▼────────┐
                    │  Output Head   │
                    │ (768 → 50257)  │
                    └───────┬────────┘
                            │
                    ┌───────▼────────┐
                    │     Logits     │
                    │(batch, seq_len,│
                    │    vocab_size) │
                    └────────────────┘
```

![GPT2 Architecture](image-1.png)

## 📊 Model Specifications

### Parameter Count (GPT-2 124M Configuration)

Based on `gpt2_medium.json`:
- `vocab_size`: 50,257
- `emb_dim`: 768
- `n_heads`: 12
- `n_layers`: 12
- `context_length`: 1,024

| Component                    | Parameters       | Calculation                           |
|------------------------------|------------------|---------------------------------------|
| **Embeddings**               |                  |                                       |
| Token Embedding              | 38,597,376       | 50,257 × 768                          |
| Position Embedding           | 786,432          | 1,024 × 768                           |
| **Transformer Block (×12)**  |                  |                                       |
| Multi-Head Attention         | 2,359,296        | 4 × (768 × 768) per block             |
| Feed-Forward Network         | 4,718,592        | (768×3,072) + (3,072×768) per block   |
| LayerNorm (×2)               | 3,072            | 2 × (768 + 768) per block             |
| **Total per Block**          | **7,080,960**    |                                       |
| **All 12 Blocks**            | **84,971,520**   | 12 × 7,080,960                        |
| **Other Layers**             |                  |                                       |
| Final LayerNorm              | 1,536            | 768 + 768                             |
| Output Head                  | 38,597,376       | 768 × 50,257                          |
| **Total Parameters**         | **162,954,240**  | ~163M parameters                      |

### Weight Tying in GPT-2

The original GPT-2 architecture uses **weight tying**, which means it reuses the token embedding weights in the output layer. This reduces the model to ~124M parameters by eliminating the separate output head weights (38.6M parameters).

**How it works:**
- Token embedding: `(vocab_size, emb_dim)` = `(50,257, 768)`
- Output head: reuses the same `(50,257, 768)` weights (transposed)

**Trade-offs:**
- ✅ **Weight tying**: Lower memory footprint, reduced complexity
- ✅ **Separate weights** (this implementation): Better training and model performance

This implementation uses **separate weights** for the token embedding and output head, prioritizing model performance over memory efficiency.

## 📁 Project Structure

```
llm-from-scratch/
├── README.md
├── pyproject.toml
├── configs/                    # model & training config files
│   └── gpt_config.json
├── src/
│   └── llm/                    # library code
│       ├── config.py           # Model configuration
│       ├── dataset.py          # Dataset and DataLoader utilities
│       ├── tokenizer.py        # Tokenizer utilities (tiktoken wrapper)
│       ├── attention.py        # Multi-head attention
│       ├── gelu.py             # GELU activation
│       ├── layernorm.py        # Layer normalization
│       ├── feedforward.py      # Feed-forward network
│       ├── transformer_block.py # Transformer block
│       ├── model.py            # GPTModel
│       ├── generate.py         # Text generation utilities
│       ├── loss.py             # Loss calculation utilities
│       └── train.py            # Training utilities
├── scripts/                    # CLI entry points
│   ├── train_example.py       # Example training script
│   ├── dataloader_example.py  # Example dataloader usage
│   ├── generate_example.py    # Example text generation script
│   ├── tokenizer_info.py      # Tokenizer inspection script
│   └── loss_example.py        # Loss calculation example
├── tests/                      # unit tests
└── weights/                    # local checkpoints (gitignored)
```

## 🔬 Technical Details

### Transformer Architecture Components

1. **Multi-Head Self-Attention**: Parallel attention mechanisms (12 heads)
2. **Position-wise Feed-Forward Networks**: 4x expansion ratio
3. **Layer Normalization**: Pre-norm architecture for stability
4. **Residual Connections**: Skip connections for gradient flow
5. **GELU Activation**: Smooth, non-monotonic activation function
6. **Positional Embeddings**: Learned position encodings

### Key Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `vocab_size` | 50,257 | GPT-2 BPE vocabulary |
| `context_length` | 1,024 | Maximum sequence length |
| `emb_dim` | 768 | Embedding dimension |
| `n_heads` | 12 | Number of attention heads |
| `n_layers` | 12 | Number of transformer blocks |
| `dropout` | 0.1 | Dropout rate |

### Training Details

- **Optimizer**: AdamW (lr=5e-4, weight_decay=0.1)
- **Loss Function**: Cross-entropy loss
- **Tokenization**: Byte-pair encoding (BPE) via tiktoken
- **Batch Size**: Adjustable (default: 8)
- **Gradient Clipping**: Max norm 1.0

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- [ ] Add more sampling strategies (top-k, nucleus sampling)
- [ ] Implement learning rate scheduling
- [ ] Add model quantization
- [ ] Create Jupyter notebook tutorials
- [ ] Add more evaluation metrics
- [ ] Support for loading pretrained GPT-2 weights

## 📚 Resources

### Learn More About Transformers

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original Transformer paper
- [Language Models are Unsupervised Multitask Learners](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) - GPT-2 paper
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/) - Visual guide
- [The Illustrated GPT-2](http://jalammar.github.io/illustrated-gpt2/) - GPT-2 visualization

### Related Projects

- [nanoGPT](https://github.com/karpathy/nanoGPT) - Minimal GPT implementation
- [minGPT](https://github.com/karpathy/minGPT) - Educational GPT implementation
- [Hugging Face Transformers](https://github.com/huggingface/transformers) - Production transformers library

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

This implementation is for educational purposes, demonstrating how large language models like GPT-2 work under the hood.

---

**Keywords**: GPT-2, Transformer, PyTorch, Large Language Model, LLM, Natural Language Processing, NLP, Deep Learning, Neural Network, Attention Mechanism, Text Generation, AI, Machine Learning

## 💻 Installation

### Prerequisites

- Python 3.13+
- PyTorch 2.11+
- CUDA (optional, for GPU acceleration)

### Install Dependencies

This project uses [`uv`](https://docs.astral.sh/uv/) for fast, reliable dependency management:

```bash
uv sync
```

Or using pip:

```bash
pip install torch>=2.11.0 tiktoken>=0.8.0
```

## 📖 Usage Examples

### 🎯 Training Your Own Language Model

Train a GPT-2 model on your own text data:

```bash
uv run python scripts/train_example.py
```

**Features:**
- Automatic GPU detection (CUDA/MPS/CPU)
- Model checkpointing every N steps
- Validation loss tracking
- Sample text generation during training
- Gradient clipping for stability

### 🎨 Text Generation

Generate text using the trained model:

```bash
uv run python scripts/generate_example.py
```

**Example output:**
```python
from llm import GPTModel, generate_text, get_tokenizer

model = GPTModel(config)
tokenizer = get_tokenizer("gpt2")
text = generate_text(model, prompt, max_tokens=50)
```

### 📊 Data Loading and Preprocessing

```bash
uv run python scripts/dataloader_example.py
```

Create custom dataloaders with sliding window tokenization:
- Configurable batch size and sequence length
- Automatic train/validation splitting
- Efficient data loading with PyTorch DataLoader

### 🔧 Loss Calculation

```bash
uv run python scripts/loss_example.py
```

### 🔤 Tokenizer Utilities

```bash
uv run python scripts/tokenizer_info.py
```

Inspect tokenizer properties:
- Vocabulary size (50,257 tokens)
- Token ID mappings
- Special tokens (endoftext)
- Encoding/decoding examples

### 🧪 Run Tests

```bash
uv run pytest
```

## 🎓 Training Your Own Model

### Basic Training Pipeline

```python
from llm import (
    GPTConfig,
    GPTModel,
    create_dataloader_v1,
    train_model_simple
)

# Configure model
config = GPTConfig(
    vocab_size=50257,
    emb_dim=768,
    n_heads=12,
    n_layers=12
)

# Load data
train_loader = create_dataloader_v1(
    text,
    batch_size=8,
    max_length=256
)

# Train
model = GPTModel(config)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

train_model_simple(
    model,
    train_loader,
    val_loader,
    optimizer,
    device="cuda",
    num_epochs=10
)
```

### Advanced Features

- **Gradient Clipping**: Prevents exploding gradients (max_norm=1.0)
- **Checkpointing**: Automatic model saving during training
- **Mixed Precision**: Support for FP16 training (coming soon)
- **Learning Rate Scheduling**: Cosine annealing (coming soon)
