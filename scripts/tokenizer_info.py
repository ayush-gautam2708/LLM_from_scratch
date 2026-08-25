"""Script to inspect tokenizer properties and test encoding/decoding."""

from llm import (
    get_tokenizer,
    print_tokenizer_info,
    text_to_token_ids,
    token_ids_to_text,
    decode_token_id,
)


def main():
    # Get tokenizer
    tokenizer = get_tokenizer("gpt2")
    
    # Print tokenizer information
    print_tokenizer_info(tokenizer)
    print()
    
    # Test encoding
    test_texts = [
        "Hello, world!",
        "Every effort moves you",
        "<|endoftext|>",
    ]
    
    print("Encoding Examples:")
    print("-" * 60)
    for text in test_texts:
        token_ids = text_to_token_ids(text, tokenizer)
        decoded = token_ids_to_text(token_ids, tokenizer)
        
        print(f"\nText: {text!r}")
        
        # Handle both single token and multiple tokens
        ids_list = token_ids.squeeze().tolist()
        if isinstance(ids_list, int):
            ids_list = [ids_list]  # Convert single token to list
        
        print(f"Token IDs: {ids_list}")
        print(f"Decoded: {decoded!r}")
        
        # Show individual token decoding
        if len(ids_list) <= 10:  # Only for short sequences
            print("Individual tokens:")
            for idx in ids_list:
                token_str = decode_token_id(idx, tokenizer)
                print(f"  {idx:5d} -> {token_str!r}")
    
    # Show some sample token IDs
    print("\n" + "=" * 60)
    print("Sample Token ID Mappings:")
    print("-" * 60)
    sample_ids = [0, 1, 2, 100, 1000, 10000, 50000, 50256]
    for token_id in sample_ids:
        if token_id < tokenizer.n_vocab:
            token_str = decode_token_id(token_id, tokenizer)
            print(f"  {token_id:5d} -> {token_str!r}")


if __name__ == "__main__":
    main()
