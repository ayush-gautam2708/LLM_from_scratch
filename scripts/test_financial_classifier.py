"""Test the fine-tuned financial sentiment classifier.

This script loads the fine-tuned model and tests it on custom text samples.
"""

import torch
from llm import get_tokenizer, GPTModel, GPTConfig


def predict_sentiment(text, model, tokenizer, device, max_length):
    """Predict sentiment for a given text.
    
    Args:
        text: Input text string
        model: Fine-tuned classification model
        tokenizer: tiktoken tokenizer
        device: Device to run on
        max_length: Maximum sequence length (must match training max_length)
    
    Returns:
        (predicted_label, probabilities)
    """
    model.eval()
    
    # Tokenize and pad
    token_ids = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    
    # Truncate if too long
    if len(token_ids) > max_length:
        token_ids = token_ids[:max_length]
    
    # Pad if too short
    pad_token_id = 50256
    if len(token_ids) < max_length:
        token_ids = token_ids + [pad_token_id] * (max_length - len(token_ids))
    
    # Convert to tensor
    input_tensor = (
        torch.tensor(token_ids, dtype=torch.long)
        .unsqueeze(0)
        .to(device)
    )
    
    # Get prediction
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]  # Last token logits
        probabilities = torch.softmax(logits, dim=-1)
        predicted_label = torch.argmax(probabilities, dim=-1).item()
    
    return predicted_label, probabilities[0].cpu().numpy()


def main():
    """Main testing function."""
    print("=" * 70)
    print("Financial Sentiment Classifier - Testing")
    print("=" * 70)
    
    # Setup device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    print(f"\nUsing device: {device}\n")
    
    # Load fine-tuned model
    print("Loading fine-tuned model...")
    checkpoint_path = "weights/finetuned_gpt2_financial.pt"
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    except FileNotFoundError:
        print(f"Error: Model not found at {checkpoint_path}")
        print("Please run finetune_financial.py first.")
        return
    
    # Recreate model architecture
    settings = checkpoint['settings']
    config = GPTConfig(
        vocab_size=settings['n_vocab'],
        context_length=settings['n_ctx'],
        emb_dim=settings['n_embd'],
        n_heads=settings['n_head'],
        n_layers=settings['n_layer'],
        emb_drop_rate=0.0,
        shortcut_drop_rate=0.0,
        attn_drop_rate=0.0,
        qkv_bias=True,
    )
    
    model = GPTModel(config)
    
    # Replace output head with classification head
    num_classes = checkpoint['num_classes']
    model.out_head = torch.nn.Linear(
        in_features=settings['n_embd'],
        out_features=num_classes
    )
    
    # Load trained weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Get max_length from checkpoint
    max_length = checkpoint.get('max_length', 256)  # Default to 256 for old checkpoints
    
    print("✓ Model loaded successfully")
    print(f"✓ Using max sequence length: {max_length}\n")
    
    # Print training stats
    test_accuracy = checkpoint['test_accuracy']
    print(f"Test accuracy: {test_accuracy*100:.2f}%\n")
    
    # Label mapping
    label_names = {0: "Negative", 1: "Neutral", 2: "Positive"}
    
    # Get tokenizer
    tokenizer = get_tokenizer("gpt2")
    
    # Test examples
    print("=" * 70)
    print("Testing on Financial News Samples")
    print("=" * 70)
    
    test_texts = [
        (
            "The company reported strong quarterly earnings, "
            "exceeding analyst expectations."
        ),
        "Shares plummeted after the company announced significant losses.",
        (
            "The board of directors will meet next week "
            "to discuss quarterly results."
        ),
        (
            "Revenue increased by 25% compared to last year, "
            "driven by strong demand."
        ),
        (
            "The company faces bankruptcy amid mounting debt "
            "and declining sales."
        ),
        "Stock prices remained stable throughout the trading session.",
        (
            "Investors are optimistic about the company's "
            "future growth prospects."
        ),
        (
            "Profit margins continue to shrink as costs rise "
            "faster than revenue."
        ),
        (
            "The CEO announced a strategic partnership "
            "with a leading technology firm."
        ),
        (
            "Analysts downgraded the stock citing concerns "
            "over market competition."
        ),
    ]
    
    for i, text in enumerate(test_texts, 1):
        predicted_label, probabilities = predict_sentiment(
            text, model, tokenizer, device, max_length
        )
        
        sentiment = label_names[predicted_label]
        confidence = probabilities[predicted_label] * 100
        
        print(f"\n{i}. Text:")
        print(f"   \"{text[:70]}...\"" if len(text) > 70 else f"   \"{text}\"")
        print(f"   Prediction: {sentiment} (confidence: {confidence:.1f}%)")
        print(f"   Probabilities: Neg={probabilities[0]:.2f}, Neu={probabilities[1]:.2f}, Pos={probabilities[2]:.2f}")
    
    # Interactive mode
    print("\n" + "=" * 70)
    print("Interactive Mode - Enter your own financial text")
    print("(Press Ctrl+C or type 'quit' to exit)")
    print("=" * 70)
    
    try:
        while True:
            text = input("\nEnter financial text: ").strip()
            
            if text.lower() in ['quit', 'exit', 'q']:
                break
            
            if not text:
                continue
            
            predicted_label, probabilities = predict_sentiment(
                text, model, tokenizer, device, max_length
            )
            
            sentiment = label_names[predicted_label]
            confidence = probabilities[predicted_label] * 100
            
            print(f"Prediction: {sentiment} (confidence: {confidence:.1f}%)")
            print(f"Probabilities: Neg={probabilities[0]:.3f}, Neu={probabilities[1]:.3f}, Pos={probabilities[2]:.3f}")
    
    except KeyboardInterrupt:
        print("\n\nExiting...")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
