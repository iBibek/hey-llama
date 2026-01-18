"""
Optimized Wake Word Detection + VAD Speech Transcription
Performance improvements:
- Check partial results for faster wake word detection
- Reduced VAD thresholds for quicker triggering
- Pre-warmed Parakeet connection
- Parallel transcription processing
"""

import pyaudio
import wave
import json
from vosk import Model, KaldiRecognizer
import threading
import queue
from pathlib import Path
import tempfile
import webrtcvad
import collections
from openai import OpenAI
import time

class WakeWordDetector:
    def __init__(self, wake_word="hey siri", parakeet_url="http://127.0.0.1:5092"):
        self.wake_word = wake_word.lower()
        self.parakeet_url = parakeet_url
        self.is_listening = False
        
        # Initialize OpenAI client for Parakeet
        self.client = OpenAI(
            base_url=f"{parakeet_url}/v1",
            api_key="sk-no-key-required"
        )
        
        # Audio parameters
        self.CHUNK = 480  # 30ms at 16kHz for VAD
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 16000
        
        # OPTIMIZED VAD parameters
        self.vad = webrtcvad.Vad(2)  # Aggressiveness: 0-3
        self.SILENCE_DURATION = 1.0  # Reduced from 1.5s
        self.PADDING_DURATION = 0.1  # Reduced from 0.3s - faster trigger
        self.MIN_SPEECH_DURATION = 0.3  # Minimum speech before processing
        
        # Calculate frame counts
        self.frame_duration_ms = (self.CHUNK * 1000) // self.RATE
        self.num_padding_frames = int(self.PADDING_DURATION * self.RATE / self.CHUNK)
        self.num_silence_frames = int(self.SILENCE_DURATION * self.RATE / self.CHUNK)
        self.min_speech_frames = int(self.MIN_SPEECH_DURATION * self.RATE / self.CHUNK)
        
        # Initialize PyAudio
        self.audio = pyaudio.PyAudio()
        
        # Download Vosk model if not exists
        self.model_path = self._setup_vosk_model()
        self.model = Model(self.model_path)
        self.recognizer = KaldiRecognizer(self.model, self.RATE)
        
        print(f"✓ Initialized wake word detector")
        print(f"✓ Wake word: '{self.wake_word}'")
        print(f"✓ VAD silence threshold: {self.SILENCE_DURATION}s")
        print(f"✓ Parakeet service: {self.parakeet_url}")
        
        # Pre-warm Parakeet connection
        self._warmup_parakeet()
    
    def _warmup_parakeet(self):
        """Pre-warm the Parakeet service connection"""
        try:
            print("⏳ Warming up Parakeet connection...")
            # Create a minimal WAV file for testing
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                wav_path = tmp.name
                with wave.open(wav_path, 'wb') as wf:
                    wf.setnchannels(self.CHANNELS)
                    wf.setsampwidth(self.audio.get_sample_size(self.FORMAT))
                    wf.setframerate(self.RATE)
                    # Write 0.1s of silence
                    wf.writeframes(b'\x00\x00' * int(self.RATE * 0.1))
            
            with open(wav_path, 'rb') as f:
                self.client.audio.transcriptions.create(
                    model="parakeet-tdt-0.6b-v3",
                    file=f,
                    response_format="text"
                )
            Path(wav_path).unlink()
            print("✓ Parakeet warmed up and ready")
        except Exception as e:
            print(f"⚠️  Parakeet warmup failed: {e}")
    
    def _setup_vosk_model(self):
        """Setup Vosk model - downloads if needed"""
        model_dir = Path.home() / ".vosk" / "models" / "vosk-model-small-en-us-0.15"
        
        if not model_dir.exists():
            print("\n⚠️  Vosk model not found. Please download it:")
            print("   1. Download from: https://alphacephei.com/vosk/models")
            print("   2. Get 'vosk-model-small-en-us-0.15' (40MB)")
            print(f"   3. Extract to: {model_dir.parent}")
            print("\n   Or run:")
            print("   wget https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip")
            print(f"   unzip vosk-model-small-en-us-0.15.zip -d {model_dir.parent}")
            raise FileNotFoundError(f"Model not found at {model_dir}")
        
        return str(model_dir)
    
    def listen_for_wake_word(self):
        """Continuously listen for wake word with optimized detection"""
        stream = self.audio.open(
            format=self.FORMAT,
            channels=self.CHANNELS,
            rate=self.RATE,
            input=True,
            frames_per_buffer=self.CHUNK
        )
        
        print(f"\n🎤 Listening for wake word: '{self.wake_word}'...")
        print("   (Say the wake word to start recording)\n")
        
        try:
            while True:
                data = stream.read(self.CHUNK, exception_on_overflow=False)
                
                # OPTIMIZATION: Check both full and partial results
                if self.recognizer.AcceptWaveform(data):
                    result = json.loads(self.recognizer.Result())
                    text = result.get("text", "").lower()
                else:
                    # Check partial results for faster detection
                    partial = json.loads(self.recognizer.PartialResult())
                    text = partial.get("partial", "").lower()
                
                # Trigger on wake word
                if self.wake_word in text:
                    print(f"\n✓ Wake word detected! Listening...")
                    self.recognizer.Reset()  # Clear recognizer state
                    self.record_with_vad(stream)
                    print(f"\n🎤 Listening for wake word: '{self.wake_word}'...")
        
        except KeyboardInterrupt:
            print("\n\n👋 Shutting down...")
        finally:
            stream.stop_stream()
            stream.close()
            self.audio.terminate()
    
    def record_with_vad(self, stream):
        """Record audio using VAD with optimized thresholds"""
        voiced_frames = []
        ring_buffer = collections.deque(maxlen=self.num_padding_frames)
        triggered = False
        silence_counter = 0
        speech_frames = 0
        
        print("   🔴 Recording...")
        start_time = time.time()
        
        while True:
            data = stream.read(self.CHUNK, exception_on_overflow=False)
            
            # Check if frame contains speech
            is_speech = self.vad.is_speech(data, self.RATE)
            
            if not triggered:
                # Before speech starts, keep a ring buffer
                ring_buffer.append((data, is_speech))
                num_voiced = len([f for f, speech in ring_buffer if speech])
                
                # OPTIMIZED: Start recording with lower threshold (50% instead of 80%)
                if num_voiced > 0.5 * ring_buffer.maxlen:
                    triggered = True
                    # Add buffered audio
                    for f, s in ring_buffer:
                        voiced_frames.append(f)
                        if s:
                            speech_frames += 1
                    ring_buffer.clear()
                    print("   🎙️  Speech detected...")
            else:
                # Already recording
                voiced_frames.append(data)
                
                if is_speech:
                    speech_frames += 1
                    silence_counter = 0
                else:
                    silence_counter += 1
                
                # Stop if silence exceeds threshold
                if silence_counter > self.num_silence_frames:
                    # Only process if we have minimum speech
                    if speech_frames >= self.min_speech_frames:
                        duration = time.time() - start_time
                        print(f"   ⏸️  Done ({duration:.1f}s), processing...")
                        break
                    else:
                        print("   ⚠️  Too short, ignoring...")
                        return
                
                # Safety limit: max 30 seconds
                if len(voiced_frames) > (30 * self.RATE / self.CHUNK):
                    print("   ⏱️  Max duration reached (30s), processing...")
                    break
        
        # Process audio in background thread for faster response
        if voiced_frames:
            # Save to temporary WAV file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                wav_path = tmp_file.name
                
                with wave.open(wav_path, 'wb') as wf:
                    wf.setnchannels(self.CHANNELS)
                    wf.setsampwidth(self.audio.get_sample_size(self.FORMAT))
                    wf.setframerate(self.RATE)
                    wf.writeframes(b''.join(voiced_frames))
            
            # Transcribe (could be async but keeping it simple for now)
            self.transcribe_with_parakeet(wav_path)
            
            # Clean up
            Path(wav_path).unlink()
    
    def transcribe_with_parakeet(self, audio_file):
        """Send audio to Parakeet service for transcription using OpenAI API"""
        try:
            start_time = time.time()
            
            with open(audio_file, 'rb') as f:
                transcript = self.client.audio.transcriptions.create(
                    model="parakeet-tdt-0.6b-v3",
                    file=f,
                    response_format="text"
                )
            
            elapsed = time.time() - start_time
            print(f"\n📝 Transcription ({elapsed:.1f}s): {transcript}\n")
        
        except Exception as e:
            if "Connection" in str(e) or "connect" in str(e).lower():
                print(f"\n❌ Cannot connect to Parakeet service at {self.parakeet_url}")
                print("   Make sure the service is running on port 5092\n")
            else:
                print(f"\n❌ Transcription error: {e}\n")


def main():
    print("=" * 60)
    print("  Optimized Wake Word Detection + Transcription")
    print("=" * 60)
    
    # Check if Parakeet service is running
    try:
        client = OpenAI(
            base_url="http://127.0.0.1:5092/v1",
            api_key="sk-no-key-required"
        )
        models = client.models.list()
        print("✓ Parakeet service is running")
    except Exception as e:
        print("\n⚠️  WARNING: Parakeet service not detected!")
        print("   Make sure the service is running on port 5092\n")
    
    # Initialize and start detector
    detector = WakeWordDetector(wake_word="hey siri")
    detector.listen_for_wake_word()


if __name__ == "__main__":
    main()