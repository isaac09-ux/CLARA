import cv2
import numpy as np
import os

def generate_synthetic_court(output_dir="tests/data"):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Create a 720p frame (Blueish floor)
    h, w = 720, 1280
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = [120, 80, 50] # BGR (Floor color)
    
    # 2. Draw the court (White lines)
    # Define a rectangle for the court floor
    court_poly = np.array([[200, 600], [1080, 600], [800, 200], [480, 200]], np.int32)
    cv2.fillPoly(frame, [court_poly], [160, 110, 70]) # Lighter court floor
    
    # Boundary lines (White)
    white = (240, 240, 240)
    cv2.polylines(frame, [court_poly], True, white, 4)
    
    # Net/Center line (White)
    cv2.line(frame, (640, 600), (640, 200), white, 4) # This is a simple vertical line in our perspective
    # Attack lines (White)
    cv2.line(frame, (480, 600), (480, 200), white, 4) # Distractor-like but part of vball
    
    # 3. Add Noise (Basketball lines - Yellow)
    yellow = (0, 220, 220)
    cv2.circle(frame, (640, 400), 150, yellow, 4) # Basketball center circle
    cv2.line(frame, (100, 100), (500, 100), yellow, 4) # Random yellow line
    
    # 4. Create SAM3 Mask (Just the court floor)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [court_poly], 255)
    
    # Save files
    cv2.imwrite(os.path.join(output_dir, "synthetic_court.jpg"), frame)
    cv2.imwrite(os.path.join(output_dir, "synthetic_mask.png"), mask)
    print(f"✓ Synthetic data generated in {output_dir}")

if __name__ == "__main__":
    generate_synthetic_court()
