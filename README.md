# Wake Word Detection System

A real-time wake word detection system built with TensorFlow/Keras and the Google Speech Commands Dataset. Train custom models to detect any wake word from your microphone input.

## Features

-  **Real-time Detection**: Low-latency microphone-based wake word detection
-  **Deep Learning**: CNN-based model with MFCC audio features
-  **Pre-trained Dataset**: Uses Google Speech Commands Dataset (35 words, 100K+ samples)
-  **Customizable**: Train for any wake word in the dataset
-  **Fast**: 50ms audio chunks with rolling buffer processing
-  **Cooldown System**: Prevents repeated false detections

## Dataset

The system uses the [Google Speech Commands Dataset v0.02](http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz):
- **35 words**: yes, no, up, down, left, right, on, off, stop, go, zero, one, two, three, four, five, six, seven, eight, nine, bed, bird, cat, dog, happy, house, marvin, sheila, tree, wow, backward, forward, follow, learn, visual
- **105,000+ samples**: ~2,000-3,000 samples per word
- **1.5 GB** compressed size

## Requirements

```bash
pip install numpy librosa tensorflow keras pyaudio tqdm
```

**Note**: PyAudio installation may require additional system dependencies:
- **macOS**: `brew install portaudio`
- **Linux**: `sudo apt-get install portaudio19-dev`
- **Windows**: Usually works out-of-the-box

## Quick Start

### 1. Download and Prepare Dataset

```bash
python src/data_preprocessing.py
```

This will:
- Download the Speech Commands Dataset (~1.5 GB)
- Extract audio files
- Display dataset statistics

### 2. Extract Audio Features

```bash
python src/feature_extraction.py
```

This extracts MFCC (Mel-Frequency Cepstral Coefficients) features from all audio files and saves them to `data/processed/`.

**Configuration** (edit in `feature_extraction.py`):
- `WAKE_WORD = "stop"` - Change to any word in the dataset
- `max_samples_per_class=None` - Set to `500` for quick testing

### 3. Train the Model

```bash
python src/train_model.py
```

Trains a CNN model and saves it to `data/models/wake_word_model_{word}.h5`.

**Training features**:
- Train/validation split with class balancing
- Data augmentation for robustness
- Early stopping and model checkpointing
- Training visualization plots

### 4. Run Real-Time Detection

```bash
python src/real_time_detection.py --word stop --threshold 0.90
```

**Options**:
- `--word`: Wake word to detect (default: "stop")
- `--threshold`: Detection confidence threshold 0-1 (default: 0.90)
- `--list-devices`: List available microphone devices
- `--test-mic`: Test microphone input

## Project Structure

```
wake-word-detection/
├── data/
│   ├── raw/                    # Downloaded dataset
│   ├── processed/              # Extracted MFCC features
│   └── models/                 # Trained models
├── src/
│   ├── data_preprocessing.py   # Dataset download & organization
│   ├── feature_extraction.py   # MFCC feature extraction
│   ├── train_model.py          # Model training
│   └── real_time_detection.py  # Real-time detection
└── README.md
```

## How It Works

### Audio Processing Pipeline

1. **Audio Capture**: Records 50ms chunks from microphone (800 samples @ 16kHz)
2. **Rolling Buffer**: Maintains 1-second sliding window of audio
3. **Feature Extraction**: Converts audio to 13 MFCC coefficients (13×44 time steps)
4. **CNN Prediction**: Processes features through trained CNN model
5. **Detection**: Triggers when confidence > threshold (default 90%)

### Model Architecture

```
Input: (13, 44, 1) - MFCC features
  ↓
Conv2D(32) + ReLU + MaxPool
  ↓
Conv2D(64) + ReLU + MaxPool
  ↓
Flatten + Dense(64) + Dropout
  ↓
Output: (2) - [not_wake_word, wake_word]
```

## Configuration

### Audio Parameters (`feature_extraction.py`)

```python
SAMPLE_RATE = 16000      # Hz
DURATION = 1.0           # seconds
N_MFCC = 13              # Number of MFCC coefficients
N_FFT = 2048             # FFT window size
HOP_LENGTH = 512         # STFT hop length
MAX_TIME_STEPS = 44      # Fixed time dimension
```

### Detection Parameters (`real_time_detection.py`)

```python
CHUNK = 800                    # 50ms audio chunks
BUFFER_SIZE = 16000            # 1 second buffer
DETECTION_THRESHOLD = 0.90     # 90% confidence
COOLDOWN_TIME = 2.0            # Seconds between detections
```

## Training Custom Wake Words

To train a different wake word:

1. **Choose a word** from the available 35 words
2. **Update `WAKE_WORD`** in `feature_extraction.py`
3. **Re-run the pipeline**:
   ```bash
   python src/feature_extraction.py
   python src/train_model.py
   ```
4. **Test detection**:
   ```bash
   python src/real_time_detection.py --word your_word
   ```

## Performance Tips

### Improve Accuracy
- **Lower threshold** (0.85-0.90) for more detections but more false positives
- **Increase training data**: Use all samples instead of subset
- **Train longer**: Increase epochs in `train_model.py`
- **Better microphone**: Use quality external microphone

### Reduce Latency
- **Smaller chunks**: Reduce `CHUNK` size in `real_time_detection.py`
- **Faster model**: Simplify CNN architecture
- **GPU inference**: Ensure TensorFlow uses GPU if available

### Reduce False Positives
- **Higher threshold** (0.92-0.95)
- **Longer cooldown**: Increase `COOLDOWN_TIME`
- **Better training**: Add more negative examples

## Troubleshooting

### No microphone detected
```bash
python src/real_time_detection.py --list-devices
```

### Low audio levels
```bash
python src/real_time_detection.py --test-mic
```

### PyAudio installation issues
- **macOS**: `brew install portaudio && pip install pyaudio`
- **Linux**: `sudo apt-get install portaudio19-dev && pip install pyaudio`
- **Windows**: Try `pip install pipwin && pipwin install pyaudio`

### Model not found error
Make sure you've run the complete pipeline:
1. `data_preprocessing.py`
2. `feature_extraction.py`  
3. `train_model.py`

## Example Output

```
  WAKE WORD DETECTION ACTIVE
==================================================

Listening for wake word: 'STOP'
Threshold: 90%

Press Ctrl+C to stop

--------------------------------------------------
✓ Microphone stream opened
 Listening...

 WAKE WORD DETECTED! 
   Confidence: 94.3%
   Detection #1
   Cooldown: 2.0s

--------------------------------------------------
```

## License

This project uses the Google Speech Commands Dataset, which is available under the Creative Commons BY 4.0 license.

## References

- [Google Speech Commands Dataset](https://arxiv.org/abs/1804.03209)
- [MFCC Features](https://en.wikipedia.org/wiki/Mel-frequency_cepstrum)
- [Librosa Audio Library](https://librosa.org/)

## Contributing

Feel free to open issues or submit pull requests for improvements!

---

