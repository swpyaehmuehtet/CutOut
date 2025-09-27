import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageTk
import tkinter as tk
import os
import random
from pathlib import Path

class VideoOverlayAI:
    def __init__(self, video_folder="videos"):
        # Initialize MediaPipe
        self.mp_selfie_segmentation = mp.solutions.selfie_segmentation
        self.selfie_segmentation = self.mp_selfie_segmentation.SelfieSegmentation(model_selection=1)
        
        # Get all video files from folder
        self.video_folder = video_folder
        self.video_files = self.get_video_files()
        
        if not self.video_files:
            raise FileNotFoundError(f"No video files found in '{video_folder}' folder")
        
        print(f"Found {len(self.video_files)} video files: {self.video_files}")
        
        # Select first video randomly
        self.current_video_index = 0
        self.video_path = self.video_files[self.current_video_index]
        
        # Open video
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video file: {self.video_path}")
        
        # Get video properties
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        if self.fps == 0:
            self.fps = 60  # Default to 30fps if can't detect
        
        # Create transparent window
        self.root = tk.Tk()
        self.root.title("AI Video Overlay - Multiple Videos")
        self.root.attributes('-topmost', True)
        self.root.overrideredirect(True)
        self.root.attributes('-transparentcolor', 'black')
        
        # Set window size and position
        self.window_width = 300
        self.window_height = 500
        self.root.geometry(f"{self.window_width}x{self.window_height}+100+100")
        
        # Create label for video display
        self.label = tk.Label(self.root, bg='black')
        self.label.pack(fill='both', expand=True)
        
        # Add video info display
        self.info_label = tk.Label(self.root, text=f"Video: {Path(self.video_path).name}", 
                                  bg='white', fg='black', font=('Arial', 8))
        self.info_label.pack(side='bottom', fill='x')
        
        # Control variables
        self.running = True
        
        # Bind mouse events for window movement
        self.label.bind("<Button-1>", self.start_move)
        self.label.bind("<B1-Motion>", self.on_move)
        
        # Bind double-click to switch to next video
        self.label.bind("<Double-Button-1>", self.next_video)
        
        # Bind right-click to switch to random video
        self.label.bind("<Button-3>", self.random_video)
        
        self.drag_data = {"x": 0, "y": 0}
        
        # Start video processing
        self.update_frame()
        
        # Bind close event
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def get_video_files(self):
        """Get all video files from the folder"""
        video_extensions = ['.mp4', '.mov', '.avi', '.mkv', '.wmv', '.flv', '.webm']
        video_folder = Path(self.video_folder)
        
        if not video_folder.exists():
            video_folder.mkdir(exist_ok=True)
            print(f"Created folder: {video_folder}")
            return []
        
        video_files = []
        for file_path in video_folder.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in video_extensions:
                video_files.append(str(file_path))
        
        return sorted(video_files)  # Sort alphabetically
    
    def next_video(self, event=None):
        """Switch to next video"""
        self.current_video_index = (self.current_video_index + 1) % len(self.video_files)
        self.change_video()
    
    def random_video(self, event=None):
        """Switch to random video"""
        self.current_video_index = random.randint(0, len(self.video_files) - 1)
        self.change_video()
    
    def change_video(self):
        """Change to the selected video"""
        self.video_path = self.video_files[self.current_video_index]
        print(f"Switching to video: {Path(self.video_path).name}")
        
        # Update info label
        self.info_label.config(text=f"Video: {Path(self.video_path).name}")
        
        # Release current video
        if self.cap:
            self.cap.release()
        
        # Open new video
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            print(f"Cannot open video file: {self.video_path}")
            return
        
        # Update FPS
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        if self.fps == 0:
            self.fps = 30
    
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
            # Convert BGR to RGB (OpenCV uses BGR, PIL uses RGB)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.selfie_segmentation.process(rgb_frame)
            
            if results.segmentation_mask is not None:
                # Get the mask and ensure it's float32
                mask = results.segmentation_mask.astype(np.float32)
                
                # Resize mask to match frame dimensions
                mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
                
                # Threshold the mask (0.1 threshold) - ensure it's uint8
                mask_binary = (mask_resized > 0.1).astype(np.uint8)
                
                # Create 3-channel mask
                mask_3channel = np.stack([mask_binary, mask_binary, mask_binary], axis=2)
                
                # Apply mask to RGB frame (not BGR)
                masked_frame = rgb_frame * mask_3channel
                
                return masked_frame
            else:
                # If segmentation fails, return RGB frame (not BGR)
                return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"Segmentation error: {e}")
            # Return RGB frame if there's an error
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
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
            
            # Convert to PIL Image (processed_frame is already RGB)
            pil_image = Image.fromarray(processed_frame)
            photo = ImageTk.PhotoImage(pil_image)
            
            # Update label
            self.label.configure(image=photo)
            self.label.image = photo  # Keep reference to prevent garbage collection
            
            # Schedule next frame update
            self.root.after(1000 // self.fps, self.update_frame)
        else:
            # Loop current video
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
    # Create videos folder if it doesn't exist
    videos_folder = "videos"
    os.makedirs(videos_folder, exist_ok=True)
    
    try:
        # Create and run the overlay
        overlay = VideoOverlayAI(videos_folder)
        overlay.run()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print(f"Please create a '{videos_folder}' folder and place your video files in it.")
        print("Supported formats: .mp4, .mov, .avi, .mkv, .wmv, .flv, .webm")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()