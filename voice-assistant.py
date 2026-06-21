#!/usr/bin/env python3
"""
Voice-Enabled Conversational Screen AI
Adds speech-to-text and text-to-speech capabilities to the screen AI
"""

import os
import sys
import time
import threading
import subprocess
import platform
import queue
import json
import base64
import hashlib
import signal
import select
import fcntl
import wave
import struct
import math
from datetime import datetime, timedelta
from io import BytesIO
import numpy as np
from PIL import Image
import google.generativeai as genai

# Voice dependencies (install with: pip install pyaudio SpeechRecognition pyttsx3 webrtcvad numpy)
try:
    import pyaudio
    import speech_recognition as sr
    import pyttsx3
    import webrtcvad
    VOICE_AVAILABLE = True
    print("✅ Voice libraries loaded successfully")
except ImportError as e:
    VOICE_AVAILABLE = False
    print(f"⚠️ Voice libraries not available: {e}")
    print("Install with: pip install pyaudio SpeechRecognition pyttsx3 webrtcvad numpy")

class VoiceActivityDetector:
    """Simple Voice Activity Detection using energy and WebRTC VAD"""
    
    def __init__(self, sample_rate=16000, frame_duration=30):
        self.sample_rate = sample_rate
        self.frame_duration = frame_duration  # ms
        self.frame_size = int(sample_rate * frame_duration / 1000)
        
        if VOICE_AVAILABLE:
            try:
                # FIXED: Use webrtcvad.Vad instead of VoiceActivityDetector (which caused recursion)
                self.vad = webrtcvad.Vad(2)  # Aggressiveness: 0-3
            except:
                self.vad = None
        else:
            self.vad = None
    
    def calculate_energy(self, audio_data):
        """Calculate audio energy level"""
        if len(audio_data) == 0:
            return 0
        
        # Convert to numpy array if needed
        if isinstance(audio_data, bytes):
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
        else:
            audio_array = audio_data
        
        # Calculate RMS energy
        return np.sqrt(np.mean(audio_array.astype(float) ** 2))
    
    def is_speech(self, audio_frame, sample_rate=16000):
        """Determine if audio frame contains speech"""
        if not self.vad:
            # Fallback: energy-based detection
            energy = self.calculate_energy(audio_frame)
            return energy > 500  # Threshold (adjust based on testing)
        
        try:
            # WebRTC VAD expects 16kHz, 16-bit audio
            if len(audio_frame) != self.frame_size * 2:  # 2 bytes per sample
                return False
            
            return self.vad.is_speech(audio_frame, sample_rate)
        except:
            # Fallback to energy detection
            energy = self.calculate_energy(audio_frame)
            return energy > 500

class VoiceManager:
    """Manages speech-to-text and text-to-speech operations"""
    
    def __init__(self):
        self.voice_enabled = VOICE_AVAILABLE
        self.listening = False
        self.speaking = False
        
        # Initialize components
        self.recognizer = None
        self.tts_engine = None
        self.vad = VoiceActivityDetector()
        self.microphone = None
        
        # FIXED: Audio settings moved BEFORE setup calls
        self.sample_rate = 16000
        self.chunk_size = 1024
        self.audio_queue = queue.Queue()
        self.speech_queue = queue.Queue()
        
        # Now setup components AFTER defining audio settings
        if self.voice_enabled:
            self.setup_speech_recognition()
            self.setup_text_to_speech()
        
    def setup_speech_recognition(self):
        """Initialize speech recognition"""
        try:
            self.recognizer = sr.Recognizer()
            self.microphone = sr.Microphone(sample_rate=self.sample_rate, chunk_size=self.chunk_size)
            
            # Adjust for ambient noise
            print("🎙️ Calibrating microphone for ambient noise...")
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
            
            print("✅ Speech recognition initialized")
            
        except Exception as e:
            print(f"❌ Speech recognition setup failed: {e}")
            self.voice_enabled = False
    
    def setup_text_to_speech(self):
        """Initialize text-to-speech"""
        try:
            self.tts_engine = pyttsx3.init()
            
            # Configure TTS settings
            voices = self.tts_engine.getProperty('voices')
            if voices:
                # Try to find a female voice, fallback to first available
                female_voice = next((voice for voice in voices if 'female' in voice.name.lower() or 'zira' in voice.id.lower()), voices[0])
                self.tts_engine.setProperty('voice', female_voice.id)
            
            self.tts_engine.setProperty('rate', 180)  # Speech rate
            self.tts_engine.setProperty('volume', 0.8)  # Volume level
            
            print("✅ Text-to-speech initialized")
            
        except Exception as e:
            print(f"❌ Text-to-speech setup failed: {e}")
            self.tts_engine = None
    
    def start_continuous_listening(self):
        """Start continuous voice listening in background thread"""
        if not self.voice_enabled:
            print("⚠️ Voice not available - install required packages")
            return False
        
        self.listening = True
        self.listen_thread = threading.Thread(target=self._continuous_listen_loop, daemon=True)
        self.listen_thread.start()
        
        print("🎙️ Continuous voice listening started")
        print("💡 Say 'Hey Assistant' or 'Computer' to activate")
        return True
    
    def _continuous_listen_loop(self):
        """Main listening loop with voice activity detection"""
        silence_threshold = 30  # frames of silence before stopping
        speech_frames = []
        silence_count = 0
        
        try:
            with self.microphone as source:
                while self.listening:
                    try:
                        # Listen for audio with timeout
                        audio_data = self.recognizer.listen(
                            source, 
                            timeout=0.5, 
                            phrase_time_limit=0.5
                        )
                        
                        # Convert to bytes for VAD
                        audio_bytes = audio_data.get_raw_data()
                        
                        # Check if speech is present
                        if self.vad.is_speech(audio_bytes, self.sample_rate):
                            speech_frames.append(audio_data)
                            silence_count = 0
                            
                            # Visual indicator
                            print("🎤", end="", flush=True)
                            
                        else:
                            silence_count += 1
                            print(".", end="", flush=True)
                            
                            # If we have speech and now silence, process the speech
                            if speech_frames and silence_count > silence_threshold:
                                self._process_speech_sequence(speech_frames)
                                speech_frames = []
                                silence_count = 0
                        
                    except sr.WaitTimeoutError:
                        # Timeout is normal - just continue listening
                        silence_count += 1
                        if speech_frames and silence_count > silence_threshold:
                            self._process_speech_sequence(speech_frames)
                            speech_frames = []
                            silence_count = 0
                        
                    except Exception as e:
                        print(f"\n🔸 Listen error: {e}")
                        time.sleep(0.1)
                        
        except Exception as e:
            print(f"\n❌ Continuous listening failed: {e}")
    
    def _process_speech_sequence(self, speech_frames):
        """Process a sequence of speech frames"""
        if not speech_frames:
            return
        
        try:
            # Combine all speech frames - use the longest one
            combined_audio = max(speech_frames, key=lambda x: len(x.get_raw_data()))
            
            # Transcribe the speech
            print("\n🔄 Processing speech...")
            text = self.recognizer.recognize_google(combined_audio, language='en-US')
            
            if text:
                print(f"\n👂 Heard: '{text}'")
                
                # Check for wake words
                wake_words = ['hey assistant', 'computer', 'hey computer', 'assistant']
                text_lower = text.lower()
                
                if any(wake_word in text_lower for wake_word in wake_words):
                    # Remove wake word and process the rest
                    for wake_word in wake_words:
                        text = text_lower.replace(wake_word, '').strip()
                    
                    if text:  # If there's more after the wake word
                        self.speech_queue.put({
                            'message': text,
                            'timestamp': datetime.now(),
                            'wake_word_used': True
                        })
                    else:
                        # Just the wake word - acknowledge
                        self.speak("Yes, I'm listening. How can I help?")
                else:
                    # Regular speech without wake word - add to queue
                    self.speech_queue.put({
                        'message': text,
                        'timestamp': datetime.now(),
                        'wake_word_used': False
                    })
            
        except sr.UnknownValueError:
            print("\n🤷 Could not understand speech")
        except sr.RequestError as e:
            print(f"\n❌ Speech recognition error: {e}")
        except Exception as e:
            print(f"\n❌ Speech processing error: {e}")
    
    def listen_once(self, timeout=5):
        """Listen for a single voice command"""
        if not self.voice_enabled:
            return None
        
        try:
            print("🎙️ Listening... (speak now)")
            with self.microphone as source:
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=10)
            
            print("🔄 Recognizing...")
            text = self.recognizer.recognize_google(audio, language='en-US')
            print(f"👂 You said: '{text}'")
            return text
            
        except sr.WaitTimeoutError:
            print("⏰ No speech detected")
            return None
        except sr.UnknownValueError:
            print("🤷 Could not understand speech")
            return None
        except sr.RequestError as e:
            print(f"❌ Speech recognition error: {e}")
            return None
    
    def speak(self, text, interrupt=True):
        """Convert text to speech and play"""
        if not self.tts_engine:
            print(f"🔊 AI would say: {text}")
            return
        
        try:
            if interrupt and self.speaking:
                self.tts_engine.stop()
            
            self.speaking = True
            print(f"🔊 Speaking: {text}")
            
            # Speak in a separate thread to avoid blocking
            def speak_thread():
                try:
                    self.tts_engine.say(text)
                    self.tts_engine.runAndWait()
                finally:
                    self.speaking = False
            
            threading.Thread(target=speak_thread, daemon=True).start()
            
        except Exception as e:
            print(f"❌ TTS error: {e}")
            self.speaking = False
    
    def get_voice_input(self):
        """Get voice input from queue if available"""
        try:
            return self.speech_queue.get_nowait()
        except queue.Empty:
            return None
    
    def stop_listening(self):
        """Stop continuous listening"""
        self.listening = False
        print("\n🔇 Voice listening stopped")
    
    def is_available(self):
        """Check if voice features are available"""
        return self.voice_enabled

class PlatformCapture:
    """Cross-platform screen capture configuration"""
    
    @staticmethod
    def get_capture_config():
        system = platform.system().lower()
        
        if system == "linux":
            if os.environ.get('WAYLAND_DISPLAY'):
                return {
                    'input': 'kmsgrab',
                    'options': ['-f', 'kmsgrab', '-i', '/dev/dri/card0']
                }
            else:
                return {
                    'input': 'x11grab',
                    'options': ['-f', 'x11grab', '-s', '1920x1080', '-i', ':0.0']
                }
        elif system == "windows":
            return {
                'input': 'gdigrab',
                'options': ['-f', 'gdigrab', '-i', 'desktop']
            }
        elif system == "darwin":  # macOS
            return {
                'input': 'avfoundation',
                'options': ['-f', 'avfoundation', '-i', '1']
            }
        else:
            raise OSError(f"Unsupported platform: {system}")

class SimpleScreenCapture:
    """Simplified screen capture for voice-enabled version"""
    
    def __init__(self):
        self.current_fps = 10  # Lower FPS to focus on voice interaction
        self.ffmpeg_process = None
        self.capture_config = PlatformCapture.get_capture_config()
        self.capture_active = False
        
    def start_capture(self):
        """Start FFmpeg with complete stdin isolation"""
        try:
            cmd = ['ffmpeg'] + self.capture_config['options'] + [
                '-r', str(self.current_fps),
                '-vcodec', 'rawvideo',
                '-pix_fmt', 'rgb24',
                '-vf', 'scale=1280:720',
                '-an',
                '-f', 'rawvideo',
                '-loglevel', 'panic',
                '-nostdin',
                '-y',
                '-'
            ]
            
            self.ffmpeg_process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=1280*720*3,
                preexec_fn=os.setsid if os.name == 'posix' else None,
                close_fds=True
            )
            
            self.capture_active = True
            print(f"✅ Screen capture started at {self.current_fps} FPS")
            
        except Exception as e:
            print(f"❌ Screen capture failed: {e}")
            self.capture_active = False
    
    def read_frame(self):
        """Read frame with timeout"""
        if not self.capture_active or not self.ffmpeg_process:
            return None
            
        try:
            frame_size = 1280 * 720 * 3
            
            # Check if data is available
            if os.name == 'posix':
                ready, _, _ = select.select([self.ffmpeg_process.stdout], [], [], 0.01)
                if not ready:
                    return None
            
            raw_frame = self.ffmpeg_process.stdout.read(frame_size)
            if len(raw_frame) != frame_size:
                return None
            
            frame_array = np.frombuffer(raw_frame, dtype=np.uint8)
            frame_array = frame_array.reshape((720, 1280, 3))
            return Image.fromarray(frame_array)
            
        except:
            return None
    
    def stop_capture(self):
        """Stop capture process"""
        if self.ffmpeg_process:
            try:
                if os.name == 'posix':
                    os.killpg(os.getpgid(self.ffmpeg_process.pid), signal.SIGTERM)
                else:
                    self.ffmpeg_process.terminate()
                self.ffmpeg_process.wait(timeout=2)
            except:
                try:
                    self.ffmpeg_process.kill()
                except:
                    pass
            self.ffmpeg_process = None
            self.capture_active = False

class VoiceConversationalAI:
    """AI with voice-aware conversation capabilities"""
    
    def __init__(self, api_key):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-1.5-flash')
        self.conversation_history = []
        self.last_interaction = None
        
    def analyze_with_voice_context(self, image, user_input):
        """Analyze screen with voice input context"""
        try:
            # Encode image
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=85)
            img_data = base64.b64encode(buffer.getvalue()).decode()
            
            # Build voice-aware prompt
            input_type = "voice" if user_input.get('wake_word_used') else "text"
            
            prompt = f"""
You are a friendly AI assistant with voice capabilities. The user just communicated via {input_type}.

User message: "{user_input['message']}"

Instructions for voice responses:
- Keep responses conversational and natural for speech
- Avoid overly technical jargon when speaking
- Use shorter sentences that flow well when spoken
- Include natural pauses with punctuation
- Be more expressive and friendly since this is voice interaction

Please respond to their message while also commenting on what you see on their screen if relevant.
"""
            
            # Prepare image for Gemini
            image_part = {
                "mime_type": "image/jpeg",
                "data": img_data
            }
            
            # Get AI response
            response = self.model.generate_content([prompt, image_part])
            ai_text = response.text.strip()
            
            # Store in conversation history
            self.conversation_history.append({
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'response': ai_text,
                'user_message': user_input['message'],
                'input_type': input_type
            })
            
            self.last_interaction = datetime.now()
            return ai_text
            
        except Exception as e:
            return f"I'm having trouble processing that right now. Could you try again?"

class VoiceInputHandler:
    """Handle keyboard input alongside voice input"""
    
    def __init__(self):
        self.input_queue = queue.Queue()
        self.running = False
        self.thread = None
        
        # Platform-specific setup
        self.is_posix = os.name == 'posix'
        if self.is_posix:
            self.stdin_fd = sys.stdin.fileno()
            # Make stdin non-blocking on POSIX systems
            flags = fcntl.fcntl(self.stdin_fd, fcntl.F_GETFL)
            fcntl.fcntl(self.stdin_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
    
    def start(self):
        """Start keyboard input handler"""
        self.running = True
        self.thread = threading.Thread(target=self._input_loop, daemon=True)
        self.thread.start()
    
    def _input_loop(self):
        """Simple input loop for basic commands"""
        while self.running:
            try:
                if self.is_posix:
                    # Use select for non-blocking input on POSIX
                    ready, _, _ = select.select([self.stdin_fd], [], [], 0.5)
                    if ready:
                        line = sys.stdin.readline().strip()
                        if line:
                            self.input_queue.put(line)
                else:
                    # Simple blocking input for Windows
                    line = input().strip()
                    if line:
                        self.input_queue.put(line)
            except:
                time.sleep(0.1)
    
    def get_input(self):
        """Get keyboard input if available"""
        try:
            return self.input_queue.get_nowait()
        except queue.Empty:
            return None
    
    def stop(self):
        """Stop input handler"""
        self.running = False

class VoiceEnabledScreenAI:
    """Main voice-enabled conversational screen AI system"""
    
    def __init__(self, api_key):
        self.capture = SimpleScreenCapture()
        self.ai = VoiceConversationalAI(api_key)
        self.voice_manager = VoiceManager()
        self.input_handler = VoiceInputHandler()
        self.running = False
        
        # Voice-specific settings
        self.voice_mode = False
        self.auto_speak_responses = True
        
    def start_system(self):
        """Start the voice-enabled system"""
        print("🚀 Starting Voice-Enabled Conversational Screen AI...")
        print("🖥️  Platform:", platform.system())
        
        if self.voice_manager.is_available():
            print("🎙️ Voice features: ENABLED")
            print("🔊 Text-to-speech: ENABLED")
        else:
            print("⚠️ Voice features: DISABLED (install required packages)")
        
        print("⏹️  Press Ctrl+C to stop")
        
        self.running = True
        
        # Start components
        self.capture.start_capture()
        self.input_handler.start()
        
        if self.voice_manager.is_available():
            self.voice_manager.start_continuous_listening()
            self.voice_mode = True
            
            # Welcome message with voice
            welcome_msg = "Hello! I'm your voice-enabled AI assistant. I can see your screen and respond to your voice commands. Try saying 'Hey Assistant, what do you see?'"
            self.display_response(welcome_msg)
            self.voice_manager.speak(welcome_msg)
        else:
            welcome_msg = "Hello! I'm your screen AI. Voice features are disabled - install the required packages for full functionality."
            self.display_response(welcome_msg)
        
        self.show_voice_commands()
        
        try:
            self.main_loop()
        except KeyboardInterrupt:
            print("\n🛑 Shutting down...")
        finally:
            self.stop_system()
    
    def show_voice_commands(self):
        """Show available voice commands"""
        print("\n" + "="*70)
        print("🗣️ VOICE COMMANDS:")
        print("   • 'Hey Assistant [question]' - Ask about screen")
        print("   • 'Computer, help me' - Get assistance")
        print("   • 'Stop listening' - Disable voice input")
        print("   • 'Start listening' - Enable voice input")
        print("   • Press 'v' + Enter - Toggle voice mode")
        print("   • Press 'q' + Enter - Quit")
        print("="*70)
    
    def display_response(self, message):
        """Display AI response"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"\n🤖 [{timestamp}] AI: {message}")
        print("-" * 50)
    
    def main_loop(self):
        """Main processing loop with voice integration"""
        while self.running:
            try:
                # Check for voice input (highest priority)
                voice_input = self.voice_manager.get_voice_input()
                
                if voice_input:
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    input_type = "🗣️ VOICE" if voice_input.get('wake_word_used') else "🎤 SPEECH"
                    print(f"\n{input_type} [{timestamp}] You: {voice_input['message']}")
                    
                    # Get current screen frame
                    frame = self.capture.read_frame()
                    if frame:
                        ai_response = self.ai.analyze_with_voice_context(frame, voice_input)
                        if ai_response:
                            self.display_response(ai_response)
                            if self.auto_speak_responses:
                                self.voice_manager.speak(ai_response)
                    continue
                
                # Check for keyboard input
                keyboard_input = self.input_handler.get_input()
                if keyboard_input:
                    if keyboard_input.lower() in ['q', 'quit']:
                        print("👋 Goodbye!")
                        break
                    elif keyboard_input.lower() == 'v':
                        self.voice_mode = not self.voice_mode
                        if self.voice_mode:
                            print("🎙️ Voice mode ON")
                            self.voice_manager.start_continuous_listening()
                        else:
                            print("🔇 Voice mode OFF")
                            self.voice_manager.stop_listening()
                    elif keyboard_input.lower() == 'help':
                        self.show_voice_commands()
                
                # Minimal screen monitoring
                time.sleep(0.1)
                
            except Exception as e:
                print(f"❌ Main loop error: {e}")
                time.sleep(1)
    
    def stop_system(self):
        """Clean shutdown of all components"""
        self.running = False
        self.capture.stop_capture()
        self.voice_manager.stop_listening()
        self.input_handler.stop()
        print("✅ Voice-enabled AI stopped cleanly")

def main():
    """Entry point for Voice-Enabled Screen AI"""
    
    print("🎭 Voice-Enabled Conversational Screen AI")
    print("🔊 Speech Recognition | Text-to-Speech | Screen Analysis")
    print("="*70)
    
    # Check voice dependencies
    if not VOICE_AVAILABLE:
        print("\n❌ Voice features require additional packages!")
        print("Install with:")
        print("pip install pyaudio SpeechRecognition pyttsx3 webrtcvad numpy")
        print("\nContinuing with limited functionality...")
    
    # Get API key
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        print("❌ Error: GEMINI_API_KEY environment variable not set!")
        print("\n🔧 To fix this:")
        print("1. Get API key from: https://ai.google.dev")
        print("2. Set environment variable:")
        print("   export GEMINI_API_KEY='your_key_here'")
        return
    
    # Check FFmpeg availability
    try:
        subprocess.run(['ffmpeg', '-version'], 
                      stdout=subprocess.DEVNULL, 
                      stderr=subprocess.DEVNULL, 
                      check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Error: FFmpeg not found!")
        print("Please install FFmpeg:")
        print("- Ubuntu/Debian: sudo apt install ffmpeg")
        print("- macOS: brew install ffmpeg")
        print("- Windows: Download from https://ffmpeg.org/download.html")
        return
    
    # Initialize and start the system
    try:
        ai_system = VoiceEnabledScreenAI(api_key)
        ai_system.start_system()
    except Exception as e:
        print(f"❌ System error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()