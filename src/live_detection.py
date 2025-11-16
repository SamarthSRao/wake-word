"""
Real-time wake word detection using microphone input
"""
import numpy as np
import librosa
import pyaudio
from collections import deque
from pathlib import Path
import tensorflow as tf
from keras.models import load_model
import time
import warnings
warnings.filterwarnings('ignore')

# Configuration (must match training)
SAMPLE_RATE = 16000
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
MAX_TIME_STEPS = 44

# Real-time settings
CHUNK = 800  # 50ms chunks (16000 * 0.05)
BUFFER_SIZE = SAMPLE_RATE  # 1 second buffer
DETECTION_THRESHOLD = 0.90  # Confidence threshold (90%)
COOLDOWN_TIME = 2.0  # Seconds to wait after detection

# Paths
MODEL_DIR = Path("data/models")
WAKE_WORD = "stop"

class WakeWordDetector:
    """Real-time wake word detection system"""
    
    def __init__(self, model_path, threshold=DETECTION_THRESHOLD):
        """
        Initialize the wake word detector
        
        Args:
            model_path: Path to trained model
            threshold: Detection confidence threshold
        """
        print("Initializing Wake Word Detector...")
        print("-" * 50)
        
        # Load model
        print(f"Loading model from {model_path}...")
        self.model = load_model(model_path)
        print("✓ Model loaded")
        
        # Settings
        self.threshold = threshold
        self.sample_rate = SAMPLE_RATE
        self.buffer_size = BUFFER_SIZE
        
        # Rolling buffer for audio
        self.audio_buffer = deque(maxlen=BUFFER_SIZE)
        self.audio_buffer.extend([0] * BUFFER_SIZE)  # Initialize with zeros
        
        # Cooldown mechanism
        self.last_detection_time = 0
        self.cooldown_time = COOLDOWN_TIME
        
        # Statistics
        self.detection_count = 0
        
        print(f"✓ Buffer initialized ({BUFFER_SIZE} samples = 1 second)")
        print(f"✓ Detection threshold: {threshold*100:.0f}%")
        print(f"✓ Cooldown time: {COOLDOWN_TIME}s")
    
    def extract_mfcc(self, audio_data):
        """
        Extract MFCC features from audio buffer
        
        Args:
            audio_data: Audio samples (numpy array)
        
        Returns:
            mfcc: MFCC feature array ready for model
        """
        try:
            # Normalize audio
            audio_data = audio_data.astype(np.float32) / 32768.0
            
            # Extract MFCCs
            mfcc = librosa.feature.mfcc(
                y=audio_data,
                sr=self.sample_rate,
                n_mfcc=N_MFCC,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH
            )
            
            # Ensure fixed time dimension
            if mfcc.shape[1] < MAX_TIME_STEPS:
                pad_width = MAX_TIME_STEPS - mfcc.shape[1]
                mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode='constant')
            else:
                mfcc = mfcc[:, :MAX_TIME_STEPS]
            
            # Reshape for model: (1, height, width, channels)
            mfcc = mfcc.reshape(1, N_MFCC, MAX_TIME_STEPS, 1)
            
            return mfcc
        
        except Exception as e:
            print(f"Error extracting MFCC: {e}")
            return None
    
    def is_in_cooldown(self):
        """Check if we're in cooldown period"""
        return (time.time() - self.last_detection_time) < self.cooldown_time
    
    def predict(self, audio_data):
        """
        Predict if wake word is present in audio
        
        Args:
            audio_data: Audio samples
        
        Returns:
            detected: Boolean indicating detection
            confidence: Confidence score
        """
        # Extract features
        mfcc = self.extract_mfcc(audio_data)
        
        if mfcc is None:
            return False, 0.0
        
        # Get prediction
        prediction = self.model.predict(mfcc, verbose=0)
        confidence = prediction[0][1]  # Probability of wake word class
        
        # Check threshold
        detected = confidence > self.threshold and not self.is_in_cooldown()
        
        if detected:
            self.last_detection_time = time.time()
            self.detection_count += 1
        
        return detected, confidence
    
    def start_listening(self):
        """Start real-time audio detection"""
        print("\n" + "="*50)
        print("🎙️  WAKE WORD DETECTION ACTIVE")
        print("="*50)
        print(f"\nListening for wake word: '{WAKE_WORD.upper()}'")
        print(f"Threshold: {self.threshold*100:.0f}%")
        print("\nPress Ctrl+C to stop\n")
        print("-" * 50)
        
        # Initialize PyAudio
        p = pyaudio.PyAudio()
        
        # Open microphone stream
        try:
            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=CHUNK
            )
            
            print("✓ Microphone stream opened")
            print("🔊 Listening...\n")
            
            # Main detection loop
            while True:
                try:
                    # Read audio chunk
                    data = stream.read(CHUNK, exception_on_overflow=False)
                    audio_chunk = np.frombuffer(data, dtype=np.int16)
                    
                    # Update rolling buffer
                    self.audio_buffer.extend(audio_chunk)
                    
                    # Convert buffer to numpy array
                    audio_array = np.array(self.audio_buffer, dtype=np.int16)
                    
                    # Predict
                    detected, confidence = self.predict(audio_array)
                    
                    # Display result
                    if detected:
                        print(f"\n🎉 WAKE WORD DETECTED! 🎉")
                        print(f"   Confidence: {confidence*100:.1f}%")
                        print(f"   Detection #{self.detection_count}")
                        print(f"   Cooldown: {self.cooldown_time}s\n")
                        print("-" * 50)
                    
                    # Optional: Show confidence in real-time (uncomment for debugging)
                    # if confidence > 0.5:  # Show if somewhat confident
                    #     bars = '█' * int(confidence * 20)
                    #     print(f"\rConfidence: {bars:<20} {confidence*100:.1f}%", end='')
                
                except IOError as e:
                    print(f"Audio stream error: {e}")
                    continue
        
        except KeyboardInterrupt:
            print("\n\n" + "="*50)
            print("Stopping detection...")
            print("="*50)
            print(f"\n📊 Session Statistics:")
            print(f"   Total detections: {self.detection_count}")
            print("\n✓ Goodbye!")
        
        finally:
            # Cleanup
            stream.stop_stream()
            stream.close()
            p.terminate()

def list_audio_devices():
    """List available audio input devices"""
    p = pyaudio.PyAudio()
    
    print("\n" + "="*50)
    print("AVAILABLE AUDIO DEVICES")
    print("="*50)
    
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        if info['maxInputChannels'] > 0:  # Input devices only
            print(f"\nDevice {i}: {info['name']}")
            print(f"  Channels: {info['maxInputChannels']}")
            print(f"  Sample Rate: {int(info['defaultSampleRate'])} Hz")
    
    p.terminate()
    print("\n" + "="*50)

def test_microphone():
    """Test microphone input"""
    print("\nTesting microphone...")
    print("Say something! (Recording for 3 seconds)")
    
    p = pyaudio.PyAudio()
    stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=SAMPLE_RATE,
        input=True,
        frames_per_buffer=CHUNK
    )
    
    # Record for 3 seconds
    frames = []
    for _ in range(0, int(SAMPLE_RATE / CHUNK * 3)):
        data = stream.read(CHUNK)
        frames.append(data)
    
    stream.stop_stream()
    stream.close()
    p.terminate()
    
    # Convert to numpy array
    audio_data = np.frombuffer(b''.join(frames), dtype=np.int16)
    
    # Check if we received audio
    max_amplitude = np.abs(audio_data).max()
    
    if max_amplitude > 100:
        print(f"✓ Microphone working! Max amplitude: {max_amplitude}")
    else:
        print(f"⚠️  Low audio level. Check microphone. Max amplitude: {max_amplitude}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Real-time wake word detection')
    parser.add_argument('--word', type=str, default='stop', help='Wake word to detect')
    parser.add_argument('--threshold', type=float, default=0.90, help='Detection threshold (0-1)')
    parser.add_argument('--list-devices', action='store_true', help='List audio devices')
    parser.add_argument('--test-mic', action='store_true', help='Test microphone')
    
    args = parser.parse_args()
    
    # List devices
    if args.list_devices:
        list_audio_devices()
        exit()
    
    # Test microphone
    if args.test_mic:
        test_microphone()
        exit()
    
    # Check if model exists
    model_path = MODEL_DIR / f"wake_word_model_{args.word}.h5"
    
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print(f"\nPlease train the model first:")
        print(f"  1. Run: python src/data_preprocessing.py")
        print(f"  2. Run: python src/feature_extraction.py")
        print(f"  3. Run: python src/train_model.py")
        exit(1)
    
    # Create detector
    detector = WakeWordDetector(
        model_path=model_path,
        threshold=args.threshold
    )
    
    # Start listening
    detector.start_listening()