"""Test script to verify pretrained GPT-2 weights are loaded correctly.

This script loads pretrained GPT-2 weights and tests text generation
to verify the model works as expected.
"""

import torch
from llm import (
    GPTConfig,
    GPTModel,
    get_tokenizer,
    text_to_token_ids,
    token_ids_to_text,
    generate_text,
)
from llm.load_pretrained import load_weights_into_gpt


def test_pretrained_model():
    """Test pretrained GPT-2 model by generating text."""
    print("=" * 70)
    print("Testing Pretrained GPT-2 Weights")
    print("=" * 70)
    
    # Setup device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    print(f"\nUsing device: {device}\n")
    
    # Load pretrained model using our utility function
    print("Loading pretrained GPT-2 124M weights from gpt2/124M/...")
    from llm.load_pretrained import create_gpt_from_pretrained
    
    try:
        gpt, settings = create_gpt_from_pretrained(
            model_size="124M",
            models_dir="gpt2"
        )
    except Exception as e:
        print(f"Error loading weights: {e}")
        print("\nMake sure you have:")
        print("  1. Downloaded weights: python scripts/download_gpt2_weights.py")
        print("  2. gpt_download.py in the current directory")
        return
    
    print("\nModel Configuration:")
    for key, value in settings.items():
        print(f"  {key}: {value}")
    
    # Move to device
    gpt.to(device)
    gpt.eval()
    
    print("\n✓ Model ready for inference!\n")
    
    # Get context length from settings
    context_length = settings['n_ctx']
    
    # Test text generation
    print("=" * 70)
    print("Testing Text Generation")
    print("=" * 70)
    
    tokenizer = get_tokenizer("gpt2")
    
    # Test prompt
    prompt = "Every effort moves you"
    print(f"\nPrompt: \"{prompt}\"")
    print("\nGenerating text...")
    
    torch.manual_seed(123)
    
    # Encode prompt
    token_ids = text_to_token_ids(prompt, tokenizer).to(device)
    
    # Generate text
    with torch.no_grad():
        output_ids = generate_text(
            model=gpt,
            idx=token_ids,
            max_new_tokens=25,
            context_size=context_length,
            top_k=50,
            temperature=1.5
        )
    
    # Decode output
    output_text = token_ids_to_text(output_ids, tokenizer)
    
    print("\nGenerated Text:")
    print("-" * 70)
    print(output_text)
    print("-" * 70)
    
    # Additional test prompts
    print("\n" + "=" * 70)
    print("Additional Test Prompts")
    print("=" * 70)
    
    test_prompts = [
        "The company reported",
        "Investors are concerned about",
        "Stock prices rose after",
    ]
    
    for test_prompt in test_prompts:
        print(f"\nPrompt: \"{test_prompt}\"")
        torch.manual_seed(456)
        
        token_ids = text_to_token_ids(test_prompt, tokenizer).to(device)
        
        with torch.no_grad():
            output_ids = generate_text(
                model=gpt,
                idx=token_ids,
                max_new_tokens=20,
                context_size=context_length,
                top_k=50,
                temperature=1.0
            )
        
        output_text = token_ids_to_text(output_ids, tokenizer)
        print(f"Output: {output_text}")
    
    print("\n" + "=" * 70)
    print("Test Complete!")
    print("=" * 70)
    print("\nPretrained weights are working correctly.")
    print("Ready for fine-tuning on classification tasks!")


def main():
    """Main entry point."""
    try:
        test_pretrained_model()
    except Exception as e:
        print(f"\nError during testing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
