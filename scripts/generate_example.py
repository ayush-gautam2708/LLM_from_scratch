"""Example script for text generation with GPT model."""

import torch
from llm import (
    GPTConfig,
    GPTModel,
    get_tokenizer,
    text_to_token_ids,
    token_ids_to_text,
    generate_text,
    print_tokenizer_info,
)


def main():
    # Load configuration
    config = GPTConfig()
    
    # Initialize model (with random weights)
    model = GPTModel(config)
    model.eval()
    
    # Get tokenizer
    tokenizer = get_tokenizer("gpt2")
    
    # Print tokenizer info
    print_tokenizer_info(tokenizer)
    print()
    
    # Input text
    start_context = "Every effort moves you"
    num_tokens_to_generate = 10
    
    print(f"Input text: {start_context}")
    print(f"Generating {num_tokens_to_generate} tokens...\n")
    
    # Convert text to token IDs
    token_ids = text_to_token_ids(start_context, tokenizer)
    print(f"Encoded input shape: {token_ids.shape}")
    print(f"Input token IDs: {token_ids.squeeze().tolist()}\n")
    
    # Generate text
    generated_ids = generate_text(
        model=model,
        idx=token_ids,
        max_new_tokens=num_tokens_to_generate,
        context_size=config.context_length,
    )
    
    # Convert back to text
    output_text = token_ids_to_text(generated_ids, tokenizer)
    
    print(f"Generated token IDs shape: {generated_ids.shape}")
    print(f"Output token IDs: {generated_ids.squeeze().tolist()}\n")
    print(f"Output text:\n{output_text}")


if __name__ == "__main__":
    main()
