import os
import time
import base64
from io import BytesIO
from mss import mss
from PIL import Image
import google.generativeai as genai

class RealTimeScreenAI:
    def __init__(self, api_key=None):
        # Step 1: Initialize Gemini API
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        if not self.api_key:
            raise ValueError("API key required! Set GEMINI_API_KEY environment variable or pass directly")
        
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-1.5-flash')  # Use available model
        self.screen_capture = mss()
        
    def capture_screen(self):
        """Step 2: Capture current screen"""
        try:
            # Capture entire screen (monitor 1)
            monitor = self.screen_capture.monitors[1]
            screenshot = self.screen_capture.grab(monitor)
            
            # Convert to PIL Image
            img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
            
            return img
        except Exception as e:
            print(f"Screen capture error: {e}")
            return None
    
    def encode_image(self, image, quality=85):
        """Step 3: Compress and encode image"""
        try:
            # Resize for efficiency (optional)
            # image = image.resize((1280, 720), Image.LANCZOS)
            
            # Convert to JPEG bytes
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=quality)
            img_bytes = buffer.getvalue()
            
            # Encode to base64
            encoded = base64.b64encode(img_bytes).decode('utf-8')
            return encoded
        except Exception as e:
            print(f"Image encoding error: {e}")
            return None
    
    def send_to_gemini(self, image_data, prompt="What do you see on this screen? Describe what's happening."):
        """Step 4: Send image to Gemini AI"""
        try:
            # Prepare the image for Gemini
            image_part = {
                "mime_type": "image/jpeg",
                "data": image_data
            }
            
            # Send to Gemini
            response = self.model.generate_content([prompt, image_part])
            return response.text
        except Exception as e:
            print(f"Gemini API error: {e}")
            return "Error processing image"
    
    def run_continuous_monitoring(self, interval=3, max_iterations=None):
        """Step 5: Main workflow loop"""
        print("🤖 Starting Real-Time Screen AI Monitoring...")
        print("Press Ctrl+C to stop\n")
        
        iteration = 0
        try:
            while True:
                if max_iterations and iteration >= max_iterations:
                    break
                
                print(f"--- Frame {iteration + 1} ---")
                
                # Step 2: Capture screen
                screen_image = self.capture_screen()
                if not screen_image:
                    continue
                
                # Step 3: Encode image
                encoded_image = self.encode_image(screen_image)
                if not encoded_image:
                    continue
                
                # Step 4: Get AI analysis
                ai_response = self.send_to_gemini(encoded_image)
                
                # Step 5: Display result
                print(f"🔍 AI Analysis: {ai_response}\n")
                
                iteration += 1
                time.sleep(interval)
                
        except KeyboardInterrupt:
            print("\n✅ Screen monitoring stopped by user")
        except Exception as e:
            print(f"❌ Unexpected error: {e}")

def main():
    """Complete Program Workflow"""
    
    # Step 1: Setup
    print("=== Real-Time Screen AI Setup ===")
    
    # Option 1: Use environment variable
    # export GEMINI_API_KEY="your_api_key_here"
    
    # Option 2: Pass directly (NOT recommended for production)
    # ai_assistant = RealTimeScreenAI(api_key="your_api_key_here")
    
    try:
        # Initialize with environment variable
        ai_assistant = RealTimeScreenAI()
        
        # Step 2-5: Run monitoring
        ai_assistant.run_continuous_monitoring(
            interval=5,  # Check screen every 5 seconds
            max_iterations=10  # Stop after 10 frames (remove for infinite)
        )
        
    except ValueError as e:
        print(f"❌ Setup Error: {e}")
        print("\n🔧 To fix this:")
        print("1. Get API key from: https://ai.google.dev")
        print("2. Set environment variable:")
        print("   export GEMINI_API_KEY='your_key_here'")
        print("3. Or pass API key directly to RealTimeScreenAI()")

if __name__ == "__main__":
    main()

# WORKFLOW SUMMARY:
# 1. Initialize Gemini API with your key
# 2. Capture screen using mss library
# 3. Compress image to JPEG and encode as base64
# 4. Send encoded image to Gemini with text prompt
# 5. Receive AI description and display
# 6. Repeat every few seconds
# 7. Handle interruptions and errors gracefully