#!/usr/bin/env python3
"""
Conversational Real-Time Screen AI with Adaptive Frame Rate
Cross-platform screen sharing with friendly AI companion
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
    """Adaptive frame rate screen capture using FFmpeg"""
    
    def __init__(self):
        self.current_fps = 15
        self.ffmpeg_process = None
        self.capture_config = PlatformCapture.get_capture_config()
        self.frame_queue = queue.Queue(maxsize=30)
        self.activity_history = []
        self.last_frame_hash = None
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
            if hasattr(self, 'last_frame_array'):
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
    
    def start_capture(self):
        """Start FFmpeg screen capture process"""
        try:
            cmd = ['ffmpeg'] + self.capture_config['options'] + [
                '-r', str(self.current_fps),
                '-vcodec', 'rawvideo',
                '-pix_fmt', 'rgb24',
                '-vf', 'scale=1280:720',  # Downscale for efficiency
                '-an',  # No audio
                '-f', 'rawvideo',
                '-'  # Output to stdout
            ]
            
            self.ffmpeg_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=1280*720*3  # RGB frame size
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
        """Stop FFmpeg process"""
        if self.ffmpeg_process:
            self.ffmpeg_process.terminate()
            self.ffmpeg_process = None
            self.capture_active = False
    
    def read_frame(self):
        """Read frame from FFmpeg stream"""
        if not self.capture_active or not self.ffmpeg_process:
            return None
            
        try:
            frame_size = 1280 * 720 * 3  # RGB
            raw_frame = self.ffmpeg_process.stdout.read(frame_size)
            
            if len(raw_frame) != frame_size:
                return None
            
            # Convert raw RGB to PIL Image
            frame_array = np.frombuffer(raw_frame, dtype=np.uint8)
            frame_array = frame_array.reshape((720, 1280, 3))
            frame = Image.fromarray(frame_array)
            
            return frame
            
        except Exception as e:
            print(f"Frame read error: {e}")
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
    
    def analyze_screen(self, image):
        """Analyze screen with conversational AI"""
        try:
            # Encode image
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=85)
            img_data = base64.b64encode(buffer.getvalue()).decode()
            
            # Build conversational prompt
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
                'image_analyzed': True
            })
            
            # Keep only recent history
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]
                
            self.last_interaction = datetime.now()
            return ai_text
            
        except Exception as e:
            return f"Hmm, I'm having trouble seeing your screen right now. Mind if I try again? (Error: {str(e)[:50]})"
    
    def detect_interesting_events(self, image):
        """Detect events that warrant AI interaction"""
        # This is a simplified version - in practice you'd use computer vision
        # to detect specific UI elements, errors, notifications, etc.
        events = []
        
        # Placeholder logic - extend with actual CV detection
        current_time = datetime.now()
        
        # Check for potential "struggling" - same screen for too long
        if self.last_interaction:
            time_diff = current_time - self.last_interaction
            if time_diff.total_seconds() > 120:  # 2 minutes of same activity
                events.append("long_focus")
        
        return events

class ResponseManager:
    """Manage AI responses and conversation flow"""
    
    def __init__(self):
        self.response_queue = queue.Queue()
        self.display_active = True
        
    def add_response(self, response, priority="normal"):
        """Add AI response to display queue"""
        self.response_queue.put({
            'response': response,
            'priority': priority,
            'timestamp': datetime.now()
        })
    
    def display_responses(self):
        """Display AI responses in a conversational format"""
        while self.display_active:
            try:
                if not self.response_queue.empty():
                    item = self.response_queue.get(timeout=1)
                    timestamp = item['timestamp'].strftime("%H:%M:%S")
                    
                    print(f"\n🤖 [{timestamp}] AI: {item['response']}")
                    print("" + "="*60)
                else:
                    time.sleep(0.1)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Display error: {e}")
    
    def stop_display(self):
        """Stop the response display thread"""
        self.display_active = False

class ConversationalScreenAI:
    """Main controller for conversational screen AI system"""
    
    def __init__(self, api_key):
        self.capture = AdaptiveStreamCapture()
        self.ai = ConversationalAI(api_key)
        self.response_manager = ResponseManager()
        self.running = False
        self.last_frame = None
        
    def start_system(self):
        """Start the complete conversational AI system"""
        print("🚀 Starting Conversational Screen AI...")
        print("🖥️  Platform:", platform.system())
        print("🎯 Features: Adaptive FPS, Conversational AI, Cross-platform")
        print("⏹️  Press Ctrl+C to stop")
        print("="*60)
        
        self.running = True
        
        # Start components
        self.capture.start_capture()
        
        # Start response display thread
        display_thread = threading.Thread(target=self.response_manager.display_responses)
        display_thread.daemon = True
        display_thread.start()
        
        # Initial greeting
        self.response_manager.add_response(
            "Hey there! 👋 I'm your AI screen companion. I can see your screen and I'm here to chat about what you're working on. What's on the agenda today?"
        )
        
        try:
            self.main_loop()
        except KeyboardInterrupt:
            print("\n🛑 Stopping conversational AI...")
        finally:
            self.stop_system()
    
    def main_loop(self):
        """Main processing loop with adaptive behavior"""
        interaction_counter = 0
        
        while self.running:
            try:
                # Read frame from capture
                frame = self.capture.read_frame()
                if frame is None:
                    time.sleep(0.1)
                    continue
                
                # Detect activity level and adapt frame rate
                activity_level = self.capture.detect_activity_level(frame)
                self.capture.adapt_frame_rate(activity_level)
                
                # Decide whether to interact with AI
                if self.ai.should_interact():
                    interaction_counter += 1
                    
                    # Get conversational AI analysis
                    ai_response = self.ai.analyze_screen(frame)
                    
                    if ai_response:
                        self.response_manager.add_response(ai_response)
                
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
        self.response_manager.stop_display()
        print("✅ Conversational Screen AI stopped cleanly")

def main():
    """Entry point for Conversational Screen AI"""
    
    print("🎭 Conversational Real-Time Screen AI")
    print("🔧 Cross-Platform | Adaptive Frame Rate | Friendly AI")
    print("="*60)
    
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