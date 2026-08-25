"""Load pretrained GPT-2 weights into our model.

Utilities to convert OpenAI's pretrained GPT-2 weights to our model format.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .model import GPTModel
from .config import GPTConfig


def assign(left, right):
    """Assign right tensor to left parameter with shape validation.
    
    Args:
        left: Target PyTorch parameter
        right: Source numpy array or tensor
    
    Returns:
        PyTorch parameter with assigned values
    
    Raises:
        ValueError: If shapes don't match
    """
    if left.shape != right.shape:
        raise ValueError(
            f"Shape mismatch. Left: {left.shape}, Right: {right.shape}"
        )
    return nn.Parameter(torch.tensor(right))


def load_weights_into_gpt(gpt, params):
    """Load pretrained GPT-2 weights into our GPT model.
    
    Sets the model's positional and token embedding weights
    to those specified in params.
    
    Args:
        gpt: Our GPTModel instance
        params: Dictionary of pretrained parameters from OpenAI
    
    Returns:
        Model with loaded weights
    """
    # Token and position embeddings
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params['wpe'])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params['wte'])
    
    # Load transformer blocks
    for b in range(len(params["blocks"])):
        # Attention: Split Q, K, V weights
        q_w, k_w, v_w = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1
        )
        gpt.trf_blocks[b].att.W_query.weight = assign(
            gpt.trf_blocks[b].att.W_query.weight, q_w.T
        )
        gpt.trf_blocks[b].att.W_key.weight = assign(
            gpt.trf_blocks[b].att.W_key.weight, k_w.T
        )
        gpt.trf_blocks[b].att.W_value.weight = assign(
            gpt.trf_blocks[b].att.W_value.weight, v_w.T
        )
        
        # Attention: Split Q, K, V biases
        q_b, k_b, v_b = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1
        )
        gpt.trf_blocks[b].att.W_query.bias = assign(
            gpt.trf_blocks[b].att.W_query.bias, q_b
        )
        gpt.trf_blocks[b].att.W_key.bias = assign(
            gpt.trf_blocks[b].att.W_key.bias, k_b
        )
        gpt.trf_blocks[b].att.W_value.bias = assign(
            gpt.trf_blocks[b].att.W_value.bias, v_b
        )
        
        # Attention output projection
        gpt.trf_blocks[b].att.out_proj.weight = assign(
            gpt.trf_blocks[b].att.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T
        )
        gpt.trf_blocks[b].att.out_proj.bias = assign(
            gpt.trf_blocks[b].att.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"]
        )
        
        # Feed-forward network
        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T
        )
        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"]
        )
        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T
        )
        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"]
        )
        
        # Layer normalization 1
        gpt.trf_blocks[b].norm1.scale = assign(
            gpt.trf_blocks[b].norm1.scale,
            params["blocks"][b]["ln_1"]["g"]
        )
        gpt.trf_blocks[b].norm1.shift = assign(
            gpt.trf_blocks[b].norm1.shift,
            params["blocks"][b]["ln_1"]["b"]
        )
        
        # Layer normalization 2
        gpt.trf_blocks[b].norm2.scale = assign(
            gpt.trf_blocks[b].norm2.scale,
            params["blocks"][b]["ln_2"]["g"]
        )
        gpt.trf_blocks[b].norm2.shift = assign(
            gpt.trf_blocks[b].norm2.shift,
            params["blocks"][b]["ln_2"]["b"]
        )
    
    # Final layer normalization
    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    
    # Output head
    # The original GPT-2 model by OpenAI reused the token embedding weights
    # in the output layer to reduce the total number of parameters,
    # which is a concept known as weight tying.
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])
    
    return gpt


def create_gpt_from_pretrained(
    model_size: str = "124M",
    models_dir: str = "gpt2",
) -> tuple[GPTModel, dict]:
    """Create and load a pretrained GPT-2 model.
    
    Args:
        model_size: Model size ("124M", "355M", "774M", "1558M")
        models_dir: Directory with downloaded weights
    
    Returns:
        model: GPT model with loaded weights
        settings: Model configuration settings from OpenAI
    """
    import sys
    import os
    
    # Try importing gpt_download from scripts directory
    try:
        sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
        from gpt_download import download_and_load_gpt2
    except ImportError:
        raise ImportError(
            "gpt_download.py not found in scripts/. Run download_gpt2_weights.py first:\n"
            "  python scripts/download_gpt2_weights.py"
        )
    
    # Download/load weights
    print(f"Loading pretrained GPT-2 {model_size}...")
    settings, params = download_and_load_gpt2(
        model_size=model_size,
        models_dir=models_dir
    )
    
    # Map OpenAI's parameter names to our config names
    # OpenAI uses: n_vocab, n_ctx, n_embd, n_head, n_layer
    # We use: vocab_size, context_length, emb_dim, n_heads, n_layers
    config = GPTConfig(
        vocab_size=settings['n_vocab'],
        context_length=settings['n_ctx'],
        emb_dim=settings['n_embd'],
        n_heads=settings['n_head'],
        n_layers=settings['n_layer'],
        emb_drop_rate=0.0,  # Disable dropout for inference
        shortcut_drop_rate=0.0,
        attn_drop_rate=0.0,
        qkv_bias=True,
    )
    
    # Create model
    model = GPTModel(config)
    
    # Load pretrained weights
    model = load_weights_into_gpt(model, params)
    model.eval()  # Set to evaluation mode
    
    print("✓ Pretrained weights loaded successfully!")
    
    return model, settings
