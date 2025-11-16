"""
Download and organize Google Speech Commands Dataset
"""
import os
import urllib.request
import tarfile
from pathlib import Path

# Configuration
DATA_DIR = Path("data/raw")
DATASET_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
DATASET_FILE = "speech_commands_v0.02.tar.gz"

def download_dataset():
    """Download the Google Speech Commands Dataset"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    dataset_path = DATA_DIR / DATASET_FILE
    
    if dataset_path.exists():
        print(f"✓ Dataset already exists at {dataset_path}")
        return
    
    print(f"Downloading dataset from {DATASET_URL}...")
    print("This may take a few minutes (1.5 GB)...")
    
    urllib.request.urlretrieve(DATASET_URL, dataset_path)
    print(f"✓ Downloaded to {dataset_path}")

def extract_dataset():
    """Extract the dataset"""
    dataset_path = DATA_DIR / DATASET_FILE
    
    if not dataset_path.exists():
        print("❌ Dataset file not found. Run download_dataset() first.")
        return
    
    print("Extracting dataset...")
    with tarfile.open(dataset_path, 'r:gz') as tar:
        tar.extractall(path=DATA_DIR)
    
    print(f"✓ Dataset extracted to {DATA_DIR}")

def explore_dataset():
    """Show dataset structure and statistics"""
    print("\n" + "="*50)
    print("DATASET EXPLORATION")
    print("="*50)
    
    # List all word folders
    word_folders = [d for d in DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    print(f"\nTotal word categories: {len(word_folders)}")
    print("\nAvailable words:")
    
    for folder in sorted(word_folders):
        if folder.name == "_background_noise_":
            continue
        wav_files = list(folder.glob("*.wav"))
        print(f"  - {folder.name:20s}: {len(wav_files):4d} samples")
    
    # Background noise
    bg_noise = DATA_DIR / "_background_noise_"
    if bg_noise.exists():
        wav_files = list(bg_noise.glob("*.wav"))
        print(f"  - _background_noise_:    {len(wav_files):4d} files")
    
    print("\n" + "="*50)

def get_file_paths(positive_word="stop"):
    """
    Get lists of positive and negative class file paths
    
    Args:
        positive_word: The wake word to detect (e.g., 'stop')
    
    Returns:
        positive_files: List of paths to positive class audio files
        negative_files: List of paths to negative class audio files
    """
    positive_files = []
    negative_files = []
    
    # Get all word folders
    word_folders = [d for d in DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    for folder in word_folders:
        wav_files = list(folder.glob("*.wav"))
        
        if folder.name == positive_word:
            positive_files.extend(wav_files)
            print(f"✓ Positive class '{positive_word}': {len(wav_files)} files")
        elif folder.name != "_background_noise_":
            negative_files.extend(wav_files)
    
    # Add background noise to negative class
    bg_noise = DATA_DIR / "_background_noise_"
    if bg_noise.exists():
        bg_files = list(bg_noise.glob("*.wav"))
        negative_files.extend(bg_files)
    
    print(f"✓ Negative class (all others): {len(negative_files)} files")
    print(f"\nTotal samples: {len(positive_files) + len(negative_files)}")
    
    return positive_files, negative_files

if __name__ == "__main__":
    print("Starting dataset download and preparation...")
    print("-" * 50)
    
    # Download dataset
    download_dataset()
    
    # Extract dataset
    extract_dataset()
    
    # Explore dataset
    explore_dataset()
    
    # Get file paths for training
    print("\n" + "="*50)
    print("PREPARING FILE LISTS")
    print("="*50)
    positive_files, negative_files = get_file_paths(positive_word="stop")
    
    print("\n✓ Data preprocessing setup complete!")
    print("Next step: Run feature_extraction.py")
            