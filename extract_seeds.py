import cv2
import numpy as np
from pathlib import Path
import sys

# Agregar LocateAnything-3B al path
sys.path.append(str(Path("./LocateAnything-3B").absolute()))
sys.path.append(str(Path("./src").absolute()))

try:
    from court_detector import NVIDIALocator
except ImportError:
    from src.court_detector import NVIDIALocator

def get_seeds(video_path):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret: return
    
    print("Extracting seeds via NVIDIA LocateAnything...")
    locator = NVIDIALocator()
    # Mocking for testing if it fails
    try:
        res = locator.predict_all_lines(frame)
        print("Success! Seeds found.")
    except Exception as e:
        print(f"Failed: {e}")
        return

    # Visualizar las semillas (puntos de control)
    vis = frame.copy()
    for name, pts in res.items():
        if pts is not None:
            for p in pts:
                cv2.circle(vis, (int(p[0]), int(p[1])), 8, (0, 255, 0), -1)
                cv2.putText(vis, name[:4], (int(p[0])+10, int(p[1])), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    cv2.imwrite("out/seeds_visualization.jpg", vis)
    print("Seeds visualization saved to out/seeds_visualization.jpg")

if __name__ == "__main__":
    get_seeds(sys.argv[1])
