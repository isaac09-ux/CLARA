import cv2
import numpy as np
import os

def create_synthetic_test_image(output_path="tests/data/synthetic_vball.jpg"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 1. Canvas (Gym floor color)
    h, w = 720, 1280
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = [100, 140, 180] # BGR (Wood-ish)
    
    # 2. Volleyball Court (White lines)
    # Correct 2:1 ratio in metric, distorted in perspective
    # [TL, TR, BR, BL]
    court_corners = np.array([[400, 250], [880, 250], [1100, 600], [180, 600]], np.int32)
    cv2.polylines(img, [court_corners], True, (240, 240, 240), 4, cv2.LINE_AA)
    
    # Center line
    cv2.line(img, (int((400+180)/2), int((250+600)/2)), (int((880+1100)/2), int((250+600)/2)), (240, 240, 240), 4)
    
    # Attack lines (~1/3 from center)
    # Near side
    cv2.line(img, (320, 480), (960, 480), (240, 240, 240), 4)
    # Far side
    cv2.line(img, (450, 320), (830, 320), (240, 240, 240), 4)
    
    # 3. Noise (Basketball distractor - Yellow)
    cv2.circle(img, (640, 425), 120, (0, 220, 220), 4, cv2.LINE_AA)
    cv2.line(img, (100, 100), (1180, 100), (0, 220, 220), 4)
    
    # 4. SAM Mask (Simulated)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [court_corners], 255)
    
    cv2.imwrite(output_path, img)
    cv2.imwrite(output_path.replace(".jpg", "_mask.png"), mask)
    print(f"✓ Synthetic test image created at {output_path}")

if __name__ == "__main__":
    create_synthetic_test_image()
