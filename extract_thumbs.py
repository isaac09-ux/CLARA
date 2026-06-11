import cv2
import os
from pathlib import Path

def extract_thumbnails(video_path, out_dir="debug_thumbs", count=5):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"Extracting {count} thumbnails from {video_path}...")
    for i in range(count):
        idx = int((total / count) * i)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            p = os.path.join(out_dir, f"frame_{idx:04d}.jpg")
            cv2.imwrite(p, frame)
            print(f"  - {p}")
    cap.release()

if __name__ == "__main__":
    import sys
    vid = sys.argv[1] if len(sys.argv) > 1 else "data/val_test_10s.mp4"
    extract_thumbnails(vid)
