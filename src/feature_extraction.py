"""
Extract MFCC features from audio files and prepare dataset
"""
import numpy as np
import librosa
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Import from data_preprocessing
import sys
sys.path.append(str(Path(__file__).parent))
from data_preprocessing import get_file_paths

# Configuration
SAMPLE_RATE = 16000
DURATION = 1.0  # seconds
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
MAX_TIME_STEPS = 44

PROCESSED_DIR = Path("data/processed")

def extract_mfcc_from_file(file_path, sr=SAMPLE_RATE, duration=DURATION):
    """
    Extract MFCC features from a single audio file
    
    Args:
        file_path: Path to .wav file
        sr: Sample rate
        duration: Audio duration to process
    
    Returns:
        mfcc: MFCC feature array of shape (n_mfcc, time_steps)
    """
    try:
        # Load audio file
        audio, _ = librosa.load(file_path, sr=sr, duration=duration)
        
        # Pad if too short
        if len(audio) < sr * duration:
            audio = np.pad(audio, (0, int(sr * duration) - len(audio)))
        
        # Extract MFCCs
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=N_MFCC,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        )
        
        # Ensure fixed time dimension
        if mfcc.shape[1] < MAX_TIME_STEPS:
            # Pad with zeros
            pad_width = MAX_TIME_STEPS - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode='constant')
        else:
            # Truncate
            mfcc = mfcc[:, :MAX_TIME_STEPS]
        
        return mfcc
    
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def prepare_dataset(positive_word="stop", max_samples_per_class=None):
    """
    Extract features from all audio files and create dataset
    
    Args:
        positive_word: Wake word to detect
        max_samples_per_class: Limit samples (for quick testing)
    
    Returns:
        X: Feature array of shape (n_samples, n_mfcc, time_steps)
        y: Label array of shape (n_samples,)
    """
    print(f"\nExtracting features for wake word: '{positive_word}'")
    print("-" * 50)
    
    # Get file paths
    positive_files, negative_files = get_file_paths(positive_word)
    
    # Limit samples if specified (for quick testing)
    if max_samples_per_class:
        positive_files = positive_files[:max_samples_per_class]
        negative_files = negative_files[:max_samples_per_class]
        print(f"⚠️  Limited to {max_samples_per_class} samples per class for testing")
    
    X = []
    y = []
    
    # Process positive samples
    print("\nProcessing positive samples...")
    for file_path in tqdm(positive_files, desc="Positive"):
        mfcc = extract_mfcc_from_file(file_path)
        if mfcc is not None:
            X.append(mfcc)
            y.append(1)  # Positive label
    
    # Process negative samples
    print("\nProcessing negative samples...")
    for file_path in tqdm(negative_files, desc="Negative"):
        mfcc = extract_mfcc_from_file(file_path)
        if mfcc is not None:
            X.append(mfcc)
            y.append(0)  # Negative label
    
    # Convert to numpy arrays
    X = np.array(X)
    y = np.array(y)
    
    print(f"\n✓ Feature extraction complete!")
    print(f"  Dataset shape: {X.shape}")
    print(f"  Labels shape: {y.shape}")
    print(f"  Positive samples: {np.sum(y == 1)}")
    print(f"  Negative samples: {np.sum(y == 0)}")
    
    return X, y

def save_dataset(X, y, positive_word="stop"):
    """Save processed dataset to disk"""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    X_path = PROCESSED_DIR / f"X_{positive_word}.npy"
    y_path = PROCESSED_DIR / f"y_{positive_word}.npy"
    
    np.save(X_path, X)
    np.save(y_path, y)
    
    print(f"\n✓ Dataset saved:")
    print(f"  Features: {X_path}")
    print(f"  Labels: {y_path}")

def load_dataset(positive_word="stop"):
    """Load processed dataset from disk"""
    X_path = PROCESSED_DIR / f"X_{positive_word}.npy"
    y_path = PROCESSED_DIR / f"y_{positive_word}.npy"
    
    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Dataset not found. Run feature extraction first."
        )
    
    X = np.load(X_path)
    y = np.load(y_path)
    
    print(f"✓ Dataset loaded:")
    print(f"  Features shape: {X.shape}")
    print(f"  Labels shape: {y.shape}")
    
    return X, y

if __name__ == "__main__":
    print("="*50)
    print("FEATURE EXTRACTION")
    print("="*50)
    
    # Choose your wake word
    WAKE_WORD = "stop"  # Change this to any word in the dataset
    
    # Extract features (set max_samples_per_class=500 for quick testing)
    X, y = prepare_dataset(
        positive_word=WAKE_WORD,
        max_samples_per_class=None  # None = use all samples
    )
    
    # Save dataset
    save_dataset(X, y, positive_word=WAKE_WORD)
    
    print("\n✓ Feature extraction complete!")
    print("Next step: Run train_model.py")