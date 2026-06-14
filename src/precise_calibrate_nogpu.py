"""
Calibracion precisa SIN GPU: YOLO court mask como ROI + OpenCV + GeometricValidator + interseccion de lineas.
"""
import sys, json, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, 'src')

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/isaac/Downloads/tests/VID-20260517-WA0005.mp4"
OUT = sys.argv[2] if len(sys.argv) > 2 else "calibration/wa0005_precise_cal.json"
FRAME_IDX = int(sys.argv[3]) if len(sys.argv) > 3 else 2053

PPM, COURT_W, COURT_L = 40, 9.0, 18.0
print(f"Video: {VIDEO} | Frame: {FRAME_IDX}")

# 1. YOLO court mask
print("[1/5] YOLO court mask...")
from court_segmentation import court_mask_from_result
from ultralytics import YOLO
cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_IDX)
ret, frame = cap.read()
cap.release()
model = YOLO("data/court_weights/court/weights/best.pt")
res = model.predict(frame, conf=0.25, verbose=False)[0]
mask = court_mask_from_result(res, frame.shape)
assert mask is not None, "No se detecto cancha"
print(f"  OK, {np.count_nonzero(mask)} px")

# 2. ROI masking
print("[2/5] Aplicando mask como ROI...")
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
masked = cv2.bitwise_and(gray, gray, mask=mask)

# 3. Canny
print("[3/5] Canny (dentro de cancha)...")
edges = cv2.Canny(masked, 40, 120)
cv2.imwrite("out/debug_canny_masked.jpg", edges)
print(f"  {np.count_nonzero(edges)} px borde")

# 4. HoughLinesP
print("[4/5] HoughLinesP...")
lines = cv2.HoughLinesP(edges, 1, np.pi/180, 40, minLineLength=50, maxLineGap=40)
if lines is None:
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 25, minLineLength=30, maxLineGap=60)
assert lines is not None, "Sin lineas"
print(f"  {len(lines)} candidatas")

vc = frame.copy()
for l in lines: cv2.line(vc, (l[0][0],l[0][1]), (l[0][2],l[0][3]), (0,0,255), 1)
cv2.putText(vc, f"Hough: {len(lines)} lineas filtradas", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
cv2.imwrite("out/debug_hough_masked.jpg", vc)

# 5. GeometricValidator + corners from line intersections
print("[5/5] GeometricValidator + esquinas...")
from geometric_validator import GeometricCourtValidator
validator = GeometricCourtValidator(frame, mask)
winning, score = validator.validate(lines)
print(f"  {len(winning)} ganadoras, score={score:.3f}")

hz, vt = [], []
for l in winning:
    x1,y1,x2,y2 = l
    dx, dy = abs(x2-x1), abs(y2-y1)
    if dy > dx*1.5: vt.append(l)
    elif dx > dy*1.5: hz.append(l)
print(f"  {len(hz)}H + {len(vt)}V")

hz.sort(key=lambda l: (l[1]+l[3])/2)
vt.sort(key=lambda l: (l[0]+l[2])/2)

def intersect(l1,l2):
    x1,y1,x2,y2 = l1; x3,y3,x4,y4 = l2
    d = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
    if abs(d) < 1e-9: return None
    px = ((x1*y2-y1*x2)*(x3-x4) - (x1-x2)*(x3*y4-y3*x4)) / d
    py = ((x1*y2-y1*x2)*(y3-y4) - (y1-y2)*(x3*y4-y3*x4)) / d
    return np.array([px,py])

# Estrategia mejorada: usar extremos de lineas horizontales para ancho
# en vez de depender de verticales que no llegan hasta arriba
corners = None
if len(hz) >= 2:
    h_top, h_bot = hz[0], hz[-1]
    
    def line_extent_x(l, y_target):
        """X en una linea horizontal para un Y dado (o el extremo mas cercano)"""
        x1,y1,x2,y2 = l
        if abs(y1-y2) < 1: return min(x1,x2), max(x1,x2)
        # Interpolar X al Y dado
        t = (y_target - y1) / (y2 - y1) if abs(y2-y1) > 0 else 0
        t = max(0, min(1, t))
        x = x1 + t*(x2-x1)
        return x, x  # min,max son el mismo punto en horizontal pura
    
    # Para cada horizontal, sus extremos X nos dan los bordes izquierdo/derecho
    def get_h_ends(l):
        x1,y1,x2,y2 = l
        return min(x1,x2), max(x1,x2), (y1+y2)/2
    
    # Usar TODAS las horizontales para estimar bordes por altura
    left_pts, right_pts = [], []
    for l in hz:
        lx, rx, my = get_h_ends(l)
        left_pts.append((lx, my))
        right_pts.append((rx, my))
    
    # Ajustar linea de borde izquierdo y derecho (regresion simple)
    if len(left_pts) >= 2 and len(right_pts) >= 2:
        left_pts = np.array(left_pts)
        right_pts = np.array(right_pts)
        
        # Recta de borde: ajuste lineal X = a*Y + b
        def fit_line(pts):
            y = pts[:,1]; x = pts[:,0]
            A = np.vstack([y, np.ones_like(y)]).T
            m, b = np.linalg.lstsq(A, x, rcond=None)[0]
            return m, b
        
        m_left, b_left = fit_line(left_pts)
        m_right, b_right = fit_line(right_pts)
        
        y_top = (h_top[1]+h_top[3])/2
        y_bot = (h_bot[1]+h_bot[3])/2
        
        tl = np.array([m_left*y_top + b_left, y_top])
        tr = np.array([m_right*y_top + b_right, y_top])
        br = np.array([m_right*y_bot + b_right, y_bot])
        bl = np.array([m_left*y_bot + b_left, y_bot])
        
        corners = np.array([tl, tr, br, bl], dtype=np.float32)
        print(f"  Esquinas (regresion bordes): {corners.astype(int).tolist()}")

if corners is None:
    from sam_court_calibration import quad_from_mask
    corners = quad_from_mask(mask)
    if corners is not None:
        print(f"  Esquinas (quad): {corners.astype(int).tolist()}")
assert corners is not None, "No corners"

# Viz final
vf = frame.copy()
mc = np.zeros_like(frame); mc[:,:,1] = mask*60
vf = cv2.addWeighted(vf, 1, mc, 0.3, 0)
for l in winning:
    cv2.line(vf, (l[0],l[1]), (l[2],l[3]), (0,255,0), 2)
for i,(cx,cy) in enumerate(corners.astype(int)):
    cv2.circle(vf, (cx,cy), 10, (0,0,255), 2)
    cv2.putText(vf, str(i+1), (cx+12,cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
cv2.putText(vf, f"Precise NO-GPU: {len(winning)} lineas, score={score:.2f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
cv2.imwrite("out/debug_geo_final.jpg", vf)

# Calibracion
H = cv2.getPerspectiveTransform(corners, np.float32([[0,0],[COURT_W*PPM,0],[COURT_W*PPM,COURT_L*PPM],[0,COURT_L*PPM]]))
cal = {
    "_comment": "Precise NO-GPU: YOLO mask ROI + OpenCV Canny/Hough + GeoValidator + line intersection",
    "video_reference": Path(VIDEO).name,
    "frame_shape": [int(frame.shape[0]), int(frame.shape[1])],
    "court_size_m": [COURT_W, COURT_L],
    "pixels_per_meter": PPM,
    "homography_matrix": [[float(v) for v in row] for row in H],
    "pixel_corners": corners.astype(int).tolist(),
    "auto_calibration": {"method": "nogpu_precise", "interior_score": round(float(score), 3)}
}
Path(OUT).parent.mkdir(parents=True, exist_ok=True)
with open(OUT, 'w') as f: json.dump(cal, f, indent=2)

print(f"\n[OK] {OUT}")
print("out/debug_canny_masked.jpg | out/debug_hough_masked.jpg | out/debug_geo_final.jpg")
