import cv2
import sys
vid = r"C:\Users\isaac\Downloads\20260529_195308.mp4"
cap = cv2.VideoCapture(vid)
print(f"Open: {cap.isOpened()}")
print(f"Frames: {cap.get(cv2.CAP_PROP_FRAME_COUNT)}")
cap.release()
