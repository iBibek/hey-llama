"""
Wake Word Detection + VAD Speech Transcription Desktop Application
Uses Vosk for wake word detection, webrtcvad for silence detection,
and Parakeet service for transcription via OpenAI API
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
        
        # VAD parameters
        self.vad = webrtcvad.Vad(2)  # Aggressiveness: 0-3 (2 is balanced)
        self.SILENCE_DURATION = 1.5  # seconds of silence to stop recording
        self.PADDING_DURATION = 0.3  # seconds of audio to keep before/after speech
        
        # Calculate frame counts
        self.frame_duration_ms = (self.CHUNK * 1000) // self.RATE
        self.num_padding_frames = int(self.PADDING_DURATION * self.RATE / self.CHUNK)
        self.num_silence_frames = int(self.SILENCE_DURATION * self.RATE / self.CHUNK)
        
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
        """Continuously listen for wake word"""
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
                
                if self.recognizer.AcceptWaveform(data):
                    result = json.loads(self.recognizer.Result())
                    text = result.get("text", "").lower()
                    
                    if self.wake_word in text:
                        print(f"\n✓ Wake word detected! Listening to your command...")
                        print(f"   (Speak now, I'll stop after {self.SILENCE_DURATION}s of silence)")
                        self.record_with_vad(stream)
                        print(f"\n🎤 Listening for wake word: '{self.wake_word}'...")
        
        except KeyboardInterrupt:
            print("\n\n👋 Shutting down...")
        finally:
            stream.stop_stream()
            stream.close()
            self.audio.terminate()
    
    def record_with_vad(self, stream):
        """Record audio using VAD to detect speech and silence"""
        frames = []
        voiced_frames = []
        ring_buffer = collections.deque(maxlen=self.num_padding_frames)
        triggered = False
        silence_counter = 0
        
        print("   🔴 Recording...")
        
        while True:
            data = stream.read(self.CHUNK, exception_on_overflow=False)
            
            # Check if frame contains speech
            is_speech = self.vad.is_speech(data, self.RATE)
            
            if not triggered:
                # Before speech starts, keep a ring buffer
                ring_buffer.append((data, is_speech))
                num_voiced = len([f for f, speech in ring_buffer if speech])
                
                # Start recording when we detect speech
                if num_voiced > 0.8 * ring_buffer.maxlen:
                    triggered = True
                    # Add buffered audio
                    for f, s in ring_buffer:
                        voiced_frames.append(f)
                    ring_buffer.clear()
                    print("   🎙️  Speech detected, recording...")
            else:
                # Already recording
                voiced_frames.append(data)
                ring_buffer.append((data, is_speech))
                
                # Count silence
                if is_speech:
                    silence_counter = 0
                else:
                    silence_counter += 1
                
                # Stop if silence exceeds threshold
                if silence_counter > self.num_silence_frames:
                    print(f"   ⏸️  Silence detected ({self.SILENCE_DURATION}s), processing...")
                    break
                
                # Safety limit: max 30 seconds
                if len(voiced_frames) > (30 * self.RATE / self.CHUNK):
                    print("   ⏱️  Max duration reached (30s), processing...")
                    break
        
        # Save to temporary WAV file
        if voiced_frames:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                wav_path = tmp_file.name
                
                with wave.open(wav_path, 'wb') as wf:
                    wf.setnchannels(self.CHANNELS)
                    wf.setsampwidth(self.audio.get_sample_size(self.FORMAT))
                    wf.setframerate(self.RATE)
                    wf.writeframes(b''.join(voiced_frames))
            
            # Send to Parakeet for transcription
            self.transcribe_with_parakeet(wav_path)
            
            # Clean up
            Path(wav_path).unlink()
        else:
            print("   ⚠️  No speech detected")
    
    def transcribe_with_parakeet(self, audio_file):
        """Send audio to Parakeet service for transcription using OpenAI API"""
        try:
            with open(audio_file, 'rb') as f:
                transcript = self.client.audio.transcriptions.create(
                    model="parakeet-tdt-0.6b-v3",
                    file=f,
                    response_format="text"
                )
                
                print(f"\n📝 Transcription: {transcript}\n")
        
        except Exception as e:
            if "Connection" in str(e) or "connect" in str(e).lower():
                print(f"\n❌ Cannot connect to Parakeet service at {self.parakeet_url}")
                print("   Make sure the service is running on port 5092\n")
            else:
                print(f"\n❌ Transcription error: {e}\n")


def main():
    print("=" * 60)
    print("  Wake Word Detection + VAD Speech Transcription")
    print("=" * 60)
    
    # Check if Parakeet service is running
    try:
        client = OpenAI(
            base_url="http://127.0.0.1:5092/v1",
            api_key="sk-no-key-required"
        )
        # Try to list models to check connection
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