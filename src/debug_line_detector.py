"""
Detector de lineas OpenCV + GeometricValidator - directo al frame.
"""
import sys, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, 'src')

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/isaac/Downloads/tests/VID-20260517-WA0005.mp4"
FRAME_IDX = int(sys.argv[2]) if len(sys.argv) > 2 else 100

cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_IDX)
ret, frame = cap.read()
cap.release()
print(f"Frame {FRAME_IDX}: {frame.shape[1]}x{frame.shape[0]}")

# 1. Preprocesar: ROI de la cancha (mitad inferior donde estan las lineas)
h, w = frame.shape[:2]
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
# Enfocar lineas blancas
_, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)

# 2. Canny
edges = cv2.Canny(gray, 50, 150)
cv2.imwrite("out/debug_canny.jpg", edges)
print(f"[1] Canny: {np.count_nonzero(edges)} pixeles de borde")

# 3. HoughLinesP  
lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=80, maxLineGap=30)
if lines is None:
    # Probar mas agresivo
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 30, minLineLength=50, maxLineGap=50)
    
if lines is not None:
    print(f"[2] HoughLinesP: {len(lines)} lineas candidatas")
else:
    print("[FAIL] Ni una linea detectada")
    sys.exit(1)

# 4. Dibujar todas las lineas (rojo)
hough_viz = frame.copy()
for line in lines:
    x1, y1, x2, y2 = line[0]
    cv2.line(hough_viz, (x1, y1), (x2, y2), (0, 0, 255), 1)
cv2.imwrite("out/debug_hough_all.jpg", hough_viz)

# 5. GeometricValidator
from geometric_validator import GeometricCourtValidator
from sam_court_calibration import CourtSegmenter

# Usar la mascara de cancha del YOLO court model
from court_segmentation import court_mask_from_result
from ultralytics import YOLO
model = YOLO("data/court_weights/court/weights/best.pt")
res = model.predict(frame, conf=0.25, verbose=False)[0]
mask = court_mask_from_result(res, frame.shape)
if mask is None:
    mask = np.zeros((h, w), dtype=np.uint8)
    print("[WARN] Sin mascara YOLO, usando GeometricValidator sin mascara")

validator = GeometricCourtValidator(frame, mask)
try:
    winning, score = validator.validate(lines)
    print(f"[3] GeometricValidator: {len(winning)} lineas ganadoras (score={score:.3f})")
    
    winning_viz = frame.copy()
    for line in winning:
        x1, y1, x2, y2 = line[0]
        cv2.line(winning_viz, (x1, y1), (x2, y2), (0, 255, 0), 2)
    # Dibujar esquinas detectadas si hay
    corners = validator.last_corners
    if corners is not None:
        for i, (cx, cy) in enumerate(corners.astype(int)):
            cv2.circle(winning_viz, (cx, cy), 10, (255, 0, 0), 2)
            cv2.putText(winning_viz, str(i+1), (cx+12, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.putText(winning_viz, f"GeoValidator: {len(winning)} lineas (score={score:.2f})",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imwrite("out/debug_hough_winners.jpg", winning_viz)
    
except Exception as e:
    print(f"[FAIL] GeometricValidator: {e}")
    import traceback
    traceback.print_exc()

print("\nArchivos en out/:")
print("  debug_canny.jpg         - Canny edge detection")
print("  debug_hough_all.jpg     - TODAS las lineas Hough (ROJO)")
print("  debug_hough_winners.jpg - Lineas GANADORAS + esquinas (VERDE + AZUL)")
