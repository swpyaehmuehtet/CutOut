import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageTk
import tkinter as tk
import os

class VideoOverlayAI:
    def __init__(self, video_path):
        # Initialize MediaPipe
        self.mp_selfie_segmentation = mp.solutions.selfie_segmentation
        self.selfie_segmentation = self.mp_selfie_segmentation.SelfieSegmentation(model_selection=1)
        
        # Check if video file exists
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        # Open video
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError("Cannot open video file")
        
        # Get video properties
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        if self.fps == 0:
            self.fps = 30  # Default to 30fps if can't detect
        
        # Create transparent window
        self.root = tk.Tk()
        self.root.title("AI Video Overlay")
        self.root.attributes('-topmost', True)
        self.root.overrideredirect(True)
        self.root.attributes('-transparentcolor', 'black')
        
        # Set window size and position
        self.window_width = 400
        self.window_height = 600
        self.root.geometry(f"{self.window_width}x{self.window_height}+100+100")
        
        # Create label for video display
        self.label = tk.Label(self.root, bg='black')
        self.label.pack(fill='both', expand=True)
        
        # Control variables
        self.running = True
        
        # Bind mouse events for window movement
        self.label.bind("<Button-1>", self.start_move)
        self.label.bind("<B1-Motion>", self.on_move)
        self.drag_data = {"x": 0, "y": 0}
        
        # Start video processing
        self.update_frame()
        
        # Bind close event
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def start_move(self, event):
        """Start moving the window"""
        self.drag_data["x"] = event.x
        self.drag_data["y"] = event.y
    
    def on_move(self, event):
        """Move the window"""
        x = self.root.winfo_x() + event.x - self.drag_data["x"]
        y = self.root.winfo_y() + event.y - self.drag_data["y"]
        self.root.geometry(f"+{x}+{y}")
    
    def segment_person(self, frame):
        """Use MediaPipe to segment person from background"""
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.selfie_segmentation.process(rgb_frame)
            
            if results.segmentation_mask is not None:
                # Get the mask and ensure it's float32
                mask = results.segmentation_mask.astype(np.float32)
                
                # Resize mask to match frame dimensions
                mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
                
                # Threshold the mask (0.1 threshold)
                mask_binary = (mask_resized > 0.1).astype(np.uint8)
                
                # Create 3-channel mask
                mask_3channel = np.stack([mask_binary, mask_binary, mask_binary], axis=2)
                
                # Apply mask to original frame
                masked_frame = frame * mask_3channel
                
                return masked_frame
            else:
                # If segmentation fails, return frame with black background
                return frame
        except Exception as e:
            print(f"Segmentation error: {e}")
            return frame
    
    def update_frame(self):
        """Update video frame"""
        if not self.running:
            return
        
        ret, frame = self.cap.read()
        if ret:
            # Resize frame to fit window
            frame = cv2.resize(frame, (self.window_width, self.window_height))
            
            # Apply AI segmentation
            processed_frame = self.segment_person(frame)
            
            # Convert to PIL Image (avoiding problematic color conversion)
            pil_image = Image.fromarray(processed_frame)
            photo = ImageTk.PhotoImage(pil_image)
            
            # Update label
            self.label.configure(image=photo)
            self.label.image = photo  # Keep reference to prevent garbage collection
            
            # Schedule next frame update
            self.root.after(1000 // self.fps, self.update_frame)
        else:
            # Loop video
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.update_frame()
    
    def on_closing(self):
        """Clean up when closing"""
        self.running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()
    
    def run(self):
        """Start the overlay"""
        self.root.mainloop()

def main():
    # Path to your video file
    video_path = "dancing_girl.mp4"  # Change this to your video file
    
    try:
        # Create and run the overlay
        overlay = VideoOverlayAI(video_path)
        overlay.run()
    except FileNotFoundError:
        print(f"Error: Video file '{video_path}' not found!")
        print("Please place your video file in the same folder as this script.")
        print("Or change the video_path variable in the code.")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()