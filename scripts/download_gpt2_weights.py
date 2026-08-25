"""Download pretrained GPT-2 weights from OpenAI.

This script downloads the official GPT-2 weights and provides utilities
to load them into our GPT model for fine-tuning.
"""

import urllib.request
from pathlib import Path


def download_gpt_download_script():
    """Download the gpt_download.py helper script from the book's repo.
    
    Only downloads if the file doesn't already exist.
    """
    filename = "scripts/gpt_download.py"
    
    # Check if file already exists
    if Path(filename).exists():
        print(f"✓ {filename} already exists (skipping download)")
        return filename
    
    url = (
        "https://raw.githubusercontent.com/rasbt/"
        "LLMs-from-scratch/main/ch05/"
        "01_main-chapter-code/gpt_download.py"
    )
    
    print("=" * 70)
    print("Downloading GPT-2 Weight Loader")
    print("=" * 70)
    print(f"\nSource: {url}")
    print(f"Saving to: {filename}\n")
    
    try:
        urllib.request.urlretrieve(url, filename)
        print(f"✓ Downloaded {filename}")
        return filename
    except Exception as e:
        print(f"Error downloading script: {e}")
        return None


def download_gpt2_weights(model_size="124M", models_dir="gpt2"):
    """Download GPT-2 weights using the helper script.
    
    Args:
        model_size: Model size ("124M", "355M", "774M", "1558M")
        models_dir: Directory to save weights
    
    Returns:
        settings: Model configuration dictionary
        params: Model parameters dictionary
    """
    # First download the helper script
    script_path = download_gpt_download_script()
    if script_path is None:
        return None, None
    
    # Import and use the downloaded script
    print("\n" + "=" * 70)
    print("Downloading GPT-2 Weights")
    print("=" * 70)
    print(f"\nModel size: {model_size}")
    print(f"Saving to: {models_dir}/\n")
    
    try:
        # Import the downloaded module using importlib
        import importlib.util
        import sys
        
        spec = importlib.util.spec_from_file_location("gpt_download", script_path)
        gpt_download = importlib.util.module_from_spec(spec)
        sys.modules["gpt_download"] = gpt_download
        spec.loader.exec_module(gpt_download)
        
        # Download weights
        settings, params = gpt_download.download_and_load_gpt2(
            model_size=model_size,
            models_dir=models_dir
        )
        
        print("\n✓ GPT-2 weights downloaded successfully!")
        print("\nModel Configuration:")
        for key, value in settings.items():
            print(f"  {key}: {value}")
        
        print("\nWeights loaded:")
        if isinstance(params, dict):
            print(f"  {len(params)} parameter tensors")
        else:
            print(f"  Parameters loaded successfully")
        
        return settings, params
    
    except Exception as e:
        print(f"\nError downloading weights: {e}")
        print("\nTroubleshooting:")
        print("  1. Check your internet connection")
        print("  2. Ensure you have enough disk space (~500MB)")
        print("  3. Try running manually:")
        print("     python gpt_download.py")
        print("     or in Python:")
        print("     >>> from gpt_download import download_and_load_gpt2")
        print("     >>> settings, params = download_and_load_gpt2('124M', 'gpt2')")
        return None, None


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Download pretrained GPT-2 weights"
    )
    parser.add_argument(
        "--model-size",
        type=str,
        default="124M",
        choices=["124M", "355M", "774M", "1558M"],
        help="GPT-2 model size (default: 124M)",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="gpt2",
        help="Directory to save model weights (default: gpt2)",
    )
    
    args = parser.parse_args()
    
    # Download weights
    settings, params = download_gpt2_weights(
        model_size=args.model_size,
        models_dir=args.models_dir
    )
    
    if settings is not None and params is not None:
        print("\n" + "=" * 70)
        print("Download Complete!")
        print("=" * 70)
        print("\nNext steps:")
        print("  1. Load weights into your GPT model")
        print("  2. Run fine-tuning script")
        print("\nExample usage:")
        print("  from llm import GPTModel, GPTConfig")
        print("  from gpt_download import download_and_load_gpt2")
        print()
        print("  settings, params = download_and_load_gpt2('124M', 'gpt2')")
        print("  config = GPTConfig(**settings)")
        print("  model = GPTModel(config)")
        print("  # Load params into model...")
    else:
        print("\nDownload failed. Please try again.")


if __name__ == "__main__":
    main()
