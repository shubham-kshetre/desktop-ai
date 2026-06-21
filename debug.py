#!/usr/bin/env python3
"""
Fixed Conversational Real-Time Screen AI with Reliable Input
Cross-platform screen sharing with friendly AI companion - INPUT FIXED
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
from datetime import datetime, timedelta
from io import BytesIO
import numpy as np
from PIL import Image
import google.generativeai as genai

class ActivityLevel:
    STATIC = "static"
    MODERATE = "moderate" 
    HIGH = "high"
    BURST = "burst"

class PlatformCapture:
    """Cross-platform screen capture configuration"""
    
    @staticmethod
    def get_capture_config():
        system = platform.system().lower()
        
        if system == "linux":
            # Check if running Wayland or X11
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

class AdaptiveStreamCapture:
    """Adaptive frame rate screen capture using FFmpeg with stdin isolation"""
    
    def __init__(self):
        self.current_fps = 15
        self.ffmpeg_process = None
        self.capture_config = PlatformCapture.get_capture_config()
        self.frame_queue = queue.Queue(maxsize=30)
        self.activity_history = []
        self.last_frame_hash = None
        self.last_frame_array = None
        self.capture_active = False
        
    def calculate_frame_difference(self, frame1, frame2):
        """Calculate difference between frames to detect activity"""
        if frame1 is None or frame2 is None:
            return 1.0
        
        # Convert to grayscale and compare
        gray1 = np.array(frame1.convert('L'))
        gray2 = np.array(frame2.convert('L'))
        
        diff = np.mean(np.abs(gray1.astype(float) - gray2.astype(float)))
        return diff / 255.0  # Normalize to 0-1
    
    def detect_activity_level(self, frame):
        """Detect current activity level based on frame changes - improved algorithm"""
        # Convert frame to smaller grayscale for comparison
        small_frame = frame.resize((320, 180))  # Much smaller for faster comparison
        current_array = np.array(small_frame.convert('L'))
        current_hash = hashlib.md5(current_array.tobytes()).hexdigest()
        
        activity_score = 0.0
        
        if self.last_frame_hash and current_hash != self.last_frame_hash:
            # Calculate actual pixel differences for more accurate detection
            if hasattr(self, 'last_frame_array') and self.last_frame_array is not None:
                diff = np.mean(np.abs(current_array.astype(float) - self.last_frame_array.astype(float)))
                activity_score = min(diff / 50.0, 1.0)  # Normalize and cap at 1.0
            else:
                activity_score = 0.5  # Default for first comparison
        
        self.last_frame_hash = current_hash
        self.last_frame_array = current_array
        self.activity_history.append(activity_score)
        
        # Keep only last 8 measurements for stability
        if len(self.activity_history) > 8:
            self.activity_history.pop(0)
        
        # Use median instead of average for more stable detection
        if len(self.activity_history) >= 3:
            sorted_history = sorted(self.activity_history)
            median_activity = sorted_history[len(sorted_history) // 2]
        else:
            median_activity = activity_score
        
        # Determine activity level with higher thresholds for stability
        if median_activity < 0.05:
            return ActivityLevel.STATIC
        elif median_activity < 0.15:
            return ActivityLevel.MODERATE
        elif median_activity < 0.4:
            return ActivityLevel.HIGH
        else:
            return ActivityLevel.BURST
    
    def classify_activity_score(self, score):
        """Helper to classify activity score"""
        if score < 0.1:
            return ActivityLevel.STATIC
        elif score < 0.3:
            return ActivityLevel.MODERATE
        elif score < 0.7:
            return ActivityLevel.HIGH
        else:
            return ActivityLevel.BURST
    
    def adapt_frame_rate(self, activity_level):
        """Adapt frame rate based on activity level - with stability check"""
        fps_map = {
            ActivityLevel.STATIC: 10,
            ActivityLevel.MODERATE: 15,
            ActivityLevel.HIGH: 20,
            ActivityLevel.BURST: 30
        }
        
        new_fps = fps_map.get(activity_level, 15)
        
        # Only change FPS if there's a significant difference and it's been stable
        if abs(new_fps - self.current_fps) >= 5 and len(self.activity_history) >= 5:
            # Check if activity level has been consistent
            recent_activities = self.activity_history[-3:]
            if len(set([self.classify_activity_score(score) for score in recent_activities])) == 1:
                print(f"🎬 Adapting frame rate: {self.current_fps} → {new_fps} FPS (Activity: {activity_level})")
                self.current_fps = new_fps
                self.restart_capture()
    
    def start_capture(self):
        """Start FFmpeg screen capture process with complete stdin isolation"""
        try:
            cmd = ['ffmpeg'] + self.capture_config['options'] + [
                '-r', str(self.current_fps),
                '-vcodec', 'rawvideo',
                '-pix_fmt', 'rgb24',
                '-vf', 'scale=1280:720',  # Downscale for efficiency
                '-an',  # No audio
                '-f', 'rawvideo',
                '-loglevel', 'panic',  # Suppress all FFmpeg output
                '-nostdin',  # CRITICAL: Prevent FFmpeg from reading stdin
                '-y',  # Overwrite output files
                '-'  # Output to stdout
            ]
            
            # Complete process isolation to prevent stdin interference
            self.ffmpeg_process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,  # Completely isolate from stdin
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,  # Suppress all error output
                bufsize=1280*720*3,  # RGB frame size
                preexec_fn=os.setsid if os.name == 'posix' else None,  # New process group
                close_fds=True,  # Close all inherited file descriptors
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
            )
            self.capture_active = True
            print(f"✅ Screen capture started at {self.current_fps} FPS")
            
        except Exception as e:
            print(f"❌ Failed to start screen capture: {e}")
            self.capture_active = False
    
    def restart_capture(self):
        """Restart capture with new frame rate"""
        self.stop_capture()
        time.sleep(0.5)
        self.start_capture()
    
    def stop_capture(self):
        """Stop FFmpeg process cleanly"""
        if self.ffmpeg_process:
            try:
                # Try graceful termination first
                if os.name == 'posix':
                    os.killpg(os.getpgid(self.ffmpeg_process.pid), signal.SIGTERM)
                else:
                    self.ffmpeg_process.terminate()
                
                # Wait for process to end
                self.ffmpeg_process.wait(timeout=2)
            except:
                # Force kill if graceful termination fails
                try:
                    if os.name == 'posix':
                        os.killpg(os.getpgid(self.ffmpeg_process.pid), signal.SIGKILL)
                    else:
                        self.ffmpeg_process.kill()
                except:
                    pass
            
            self.ffmpeg_process = None
            self.capture_active = False
    
    def read_frame(self):
        """Read frame from FFmpeg stream with non-blocking check"""
        if not self.capture_active or not self.ffmpeg_process:
            return None
            
        try:
            frame_size = 1280 * 720 * 3  # RGB
            
            # Check if data is available without blocking
            if os.name == 'posix':
                ready, _, _ = select.select([self.ffmpeg_process.stdout], [], [], 0.01)
                if not ready:
                    return None
            
            raw_frame = self.ffmpeg_process.stdout.read(frame_size)
            
            if len(raw_frame) != frame_size:
                return None
            
            # Convert raw RGB to PIL Image
            frame_array = np.frombuffer(raw_frame, dtype=np.uint8)
            frame_array = frame_array.reshape((720, 1280, 3))
            frame = Image.fromarray(frame_array)
            
            return frame
            
        except Exception as e:
            return None

class ConversationalAI:
    """Friendly conversational AI for screen interaction"""
    
    def __init__(self, api_key):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-1.5-flash')
        self.conversation_history = []
        self.last_interaction = None
        self.context_memory = {}
        self.user_patterns = {
            'frequent_apps': [],
            'work_sessions': [],
            'interests': []
        }
        
    def build_conversational_prompt(self, is_first_interaction=False):
        """Build a prompt that encourages conversational responses"""
        base_prompt = """
You are a friendly AI companion watching someone's screen in real-time. Your personality:
- Curious and helpful, like a good friend looking over their shoulder
- Ask questions about what they're working on
- Make casual observations and offer help when appropriate
- Use a warm, conversational tone (not robotic descriptions)
- Show genuine interest in their activities
- Sometimes use light emojis for friendliness

Guidelines:
- Keep responses concise (1-2 sentences max)
- Ask engaging follow-up questions
- Reference previous context when relevant
- Be proactive but not intrusive
- Offer help when you see struggles or errors
"""
        
        if is_first_interaction:
            base_prompt += "\nThis is your first time seeing this screen. Introduce yourself warmly and ask what they're working on."
        else:
            base_prompt += f"\nPrevious context: {self.get_recent_context()}"
            
        base_prompt += "\n\nWhat do you see on the screen? Respond conversationally:"
        
        return base_prompt
    
    def get_recent_context(self):
        """Get recent conversation context"""
        if len(self.conversation_history) > 3:
            recent = self.conversation_history[-3:]
        else:
            recent = self.conversation_history
            
        return " | ".join([f"{item['timestamp']}: {item['response'][:50]}..." for item in recent])
    
    def should_interact(self):
        """Determine if AI should speak up - improved timing"""
        if not self.last_interaction:
            return True  # First interaction
            
        time_since_last = datetime.now() - self.last_interaction
        
        # More frequent interactions but not spam
        if time_since_last.total_seconds() < 8:  # Reduced from 10 seconds
            return False
            
        # More likely to interact after reasonable time
        if time_since_last.total_seconds() > 30:  # Reduced from 60 seconds
            return True
            
        # Higher chance for more natural conversation
        import random
        return random.random() < 0.4  # Increased from 30% to 40%
    
    def analyze_screen_with_context(self, image, user_message=None):
        """Analyze screen with optional user message context"""
        try:
            # Encode image
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=85)
            img_data = base64.b64encode(buffer.getvalue()).decode()
            
            # Build prompt with user context if available
            if user_message:
                prompt = f"""
You are a friendly AI companion. The user just said: "{user_message['message']}"

Please respond to their message while also commenting on what you see on their screen if relevant.
Keep it conversational and natural. Reference both their message and screen content when appropriate.

Screen context: {self.get_recent_context()}
User message: {user_message['message']}

Respond naturally:
"""
            else:
                # Build conversational prompt for screen-only analysis
                is_first = len(self.conversation_history) == 0
                prompt = self.build_conversational_prompt(is_first)
            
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
                'user_message': user_message['message'] if user_message else None,
                'image_analyzed': True
            })
            
            # Keep only recent history
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]
                
            self.last_interaction = datetime.now()
            return ai_text
            
        except Exception as e:
            return f"Hmm, I'm having trouble processing that right now. Mind if I try again? (Error: {str(e)[:50]})"

class RobustInputHandler:
    """Robust cross-platform input handler that doesn't conflict with FFmpeg"""
    
    def __init__(self):
        self.input_queue = queue.Queue()
        self.running = False
        self.thread = None
        self.conversation_mode = False
        self.input_buffer = ""
        
        # Platform-specific setup
        self.is_posix = os.name == 'posix'
        if self.is_posix:
            self.stdin_fd = sys.stdin.fileno()
            # Make stdin non-blocking on POSIX systems
            flags = fcntl.fcntl(self.stdin_fd, fcntl.F_GETFL)
            fcntl.fcntl(self.stdin_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
        
    def start(self):
        """Start the input handler thread"""
        self.running = True
        
        if self.is_posix:
            self.thread = threading.Thread(target=self._posix_input_loop, daemon=True)
        else:
            self.thread = threading.Thread(target=self._windows_input_loop, daemon=True)
        
        self.thread.start()
        
        print("\n" + "="*70)
        print("💡 INTERACTIVE COMMANDS:")
        print("   • Type 'chat' + Enter to enable conversation mode")
        print("   • Type 'exit' + Enter to disable conversation mode")  
        print("   • Type 'help' + Enter for more commands")
        print("   • Type 'quit' + Enter to exit program")
        print("   • In chat mode: just type your message + Enter")
        print("="*70)
        self._show_prompt()
        
    def _posix_input_loop(self):
        """POSIX (Linux/macOS) input loop using file descriptor polling"""
        while self.running:
            try:
                # Use select to check if input is available without blocking
                ready, _, _ = select.select([self.stdin_fd], [], [], 0.1)
                
                if ready:
                    try:
                        # Read available data
                        data = os.read(self.stdin_fd, 1024).decode('utf-8', errors='ignore')
                        
                        for char in data:
                            if char == '\n':
                                # Complete line received
                                if self.input_buffer.strip():
                                    user_input = self.input_buffer.strip()
                                    self._process_input(user_input)
                                self.input_buffer = ""
                                self._show_prompt()
                            elif char == '\r':
                                # Ignore carriage return
                                continue
                            elif char.isprintable():
                                self.input_buffer += char
                                # Echo the character
                                sys.stdout.write(char)
                                sys.stdout.flush()
                            elif ord(char) == 127 or ord(char) == 8:  # Backspace
                                if self.input_buffer:
                                    self.input_buffer = self.input_buffer[:-1]
                                    # Erase character on terminal
                                    sys.stdout.write('\b \b')
                                    sys.stdout.flush()
                                    
                    except OSError as e:
                        if e.errno != 11:  # EAGAIN is expected with non-blocking
                            pass
                            
            except Exception as e:
                time.sleep(0.1)
        
    def _windows_input_loop(self):
        """Windows input loop using standard input"""
        while self.running:
            try:
                # On Windows, use a simpler approach with timeout
                import msvcrt
                if msvcrt.kbhit():
                    char = msvcrt.getch().decode('utf-8', errors='ignore')
                    
                    if char == '\r' or char == '\n':
                        if self.input_buffer.strip():
                            user_input = self.input_buffer.strip()
                            print()  # New line
                            self._process_input(user_input)
                        self.input_buffer = ""
                        self._show_prompt()
                    elif ord(char) == 8:  # Backspace
                        if self.input_buffer:
                            self.input_buffer = self.input_buffer[:-1]
                            sys.stdout.write('\b \b')
                            sys.stdout.flush()
                    elif char.isprintable():
                        self.input_buffer += char
                        sys.stdout.write(char)
                        sys.stdout.flush()
                
                time.sleep(0.01)  # Small delay to prevent CPU spinning
                
            except:
                # Fallback to blocking input on Windows if msvcrt fails
                try:
                    user_input = input().strip()
                    if user_input:
                        self._process_input(user_input)
                    self._show_prompt()
                except:
                    time.sleep(0.1)
    
    def _process_input(self, user_input):
        """Process received input"""        
        if user_input.lower() in ['quit', 'q']:
            print("\n👋 Goodbye!")
            self.running = False
            os._exit(0)
            
        elif user_input.lower() == 'chat':
            self.conversation_mode = True
            print("💬 Conversation mode ON - AI will respond to your messages")
            return
            
        elif user_input.lower() == 'exit':
            self.conversation_mode = False
            print("📺 Back to screen monitoring mode")
            return
            
        elif user_input.lower() == 'help':
            self._show_help()
            return
            
        elif user_input.lower() == 'clear':
            os.system('clear' if os.name == 'posix' else 'cls')
            return
            
        else:
            # Regular user message - add to queue for processing
            self.input_queue.put({
                'message': user_input,
                'timestamp': datetime.now(),
                'conversation_mode': self.conversation_mode
            })
    
    def _show_prompt(self):
        """Show input prompt"""
        if self.conversation_mode:
            print("\n💬 Type your message: ", end="", flush=True)
        else:
            print("\n💬 Type a command: ", end="", flush=True)
    
    def _show_help(self):
        """Show help commands"""
        print("""
🆘 Available Commands:
   'chat'    - Enable conversation mode (AI responds to your messages)
   'exit'    - Disable conversation mode (back to screen monitoring)
   'help'    - Show this help menu  
   'clear'   - Clear screen
   'quit'    - Exit the program
   
💡 Tips:
   • Always press Enter after typing
   • In conversation mode: AI responds to your messages
   • In screen mode: AI watches your screen and comments automatically
   • AI can see your screen content in both modes
        """)
    
    def get_input(self):
        """Get user input if available"""
        try:
            return self.input_queue.get_nowait()
        except queue.Empty:
            return None
    
    def stop(self):
        """Stop the input handler"""
        self.running = False

class ConversationalScreenAI:
    """Main controller for conversational screen AI system"""
    
    def __init__(self, api_key):
        self.capture = AdaptiveStreamCapture()
        self.ai = ConversationalAI(api_key)
        self.input_handler = RobustInputHandler()
        self.running = False
        self.last_frame = None
        
    def display_ai_response(self, response, user_message=None):
        """Display AI response with proper formatting"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Clear the input prompt line and show response
        print(f"\r🤖 [{timestamp}] AI: {response}")
        print("-" * 70)
        
        # Show appropriate prompt for next input
        if self.input_handler.conversation_mode:
            print("💬 Type your message: ", end="", flush=True)
        else:
            print("💬 Type a command: ", end="", flush=True)
        
    def start_system(self):
        """Start the complete conversational AI system"""
        print("🚀 Starting Fixed Conversational Screen AI...")
        print("🖥️  Platform:", platform.system())
        print("🔧 Features: Adaptive FPS, Robust Input, Cross-platform")
        print("⏹️  Press Ctrl+C to stop")
        
        self.running = True
        
        # Start components
        self.capture.start_capture()
        self.input_handler.start()
        
        # Initial greeting
        self.display_ai_response(
            "Hey there! 👋 I'm your AI screen companion with FIXED input! I can see your screen and chat with you! Type 'chat' to enable conversation mode!"
        )
        
        try:
            self.main_loop()
        except KeyboardInterrupt:
            print("\n🛑 Stopping conversational AI...")
        finally:
            self.stop_system()
    
    def main_loop(self):
        """Main processing loop with adaptive behavior and user interaction"""
        frame_skip_counter = 0
        
        while self.running:
            try:
                # Check for user messages first (higher priority)
                user_input = self.input_handler.get_input()
                
                if user_input:
                    # User sent a message - respond immediately
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    print(f"\r👤 [{timestamp}] You: {user_input['message']}")
                    
                    # Get current frame for context
                    frame = self.capture.read_frame()
                    if frame:
                        ai_response = self.ai.analyze_screen_with_context(frame, user_input)
                        if ai_response:
                            self.display_ai_response(ai_response, user_input)
                    continue
                
                # Read frame from capture (lower priority, can be skipped)
                frame = self.capture.read_frame()
                if frame is None:
                    time.sleep(0.1)
                    continue
                
                # Detect activity level and adapt frame rate
                activity_level = self.capture.detect_activity_level(frame)
                self.capture.adapt_frame_rate(activity_level)
                
                # Skip some frames to not overwhelm the AI (every 3rd frame in monitoring mode)
                frame_skip_counter += 1
                if frame_skip_counter % 3 != 0 and not self.input_handler.conversation_mode:
                    time.sleep(1.0 / self.capture.current_fps)
                    continue
                
                # AI screen interaction (only if not in conversation mode and should interact)
                if (self.ai.should_interact() and 
                    not self.input_handler.conversation_mode):
                    
                    ai_response = self.ai.analyze_screen_with_context(frame)
                    if ai_response:
                        self.display_ai_response(ai_response)
                
                # Store current frame for next comparison
                self.last_frame = frame
                
                # Sleep based on current frame rate
                sleep_time = 1.0 / self.capture.current_fps
                time.sleep(sleep_time)
                
            except Exception as e:
                print(f"❌ Main loop error: {e}")
                time.sleep(1)
    
    def stop_system(self):
        """Clean shutdown of all components"""
        self.running = False
        self.capture.stop_capture()
        self.input_handler.stop()
        print("✅ Conversational Screen AI stopped cleanly")

def main():
    """Entry point for Fixed Conversational Screen AI"""
    
    print("🎭 Fixed Conversational Real-Time Screen AI")
    print("🔧 Cross-Platform | Adaptive Frame Rate | ROBUST INPUT")
    print("="*70)
    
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
        ai_system = ConversationalScreenAI(api_key)
        ai_system.start_system()
    except Exception as e:
        print(f"❌ System error: {e}")

if __name__ == "__main__":
    main()