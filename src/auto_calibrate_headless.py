"""
Calibracion automatica headless con YOLO court model.
Usa data/court_weights/court/weights/best.pt para detectar esquinas.
No requiere GUI ni GPU - corre en CPU.
"""
import sys, json, cv2, numpy as np
from pathlib import Path

sys.path.insert(0, 'src')
from court_segmentation import court_mask_from_result, mask_quality
from court_constants import build_calibration_core
from ultralytics import YOLO

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/isaac/Downloads/tests/VID-20260517-WA0005.mp4"
OUT = sys.argv[2] if len(sys.argv) > 2 else "calibration/wa0005_auto_cal.json"
MODEL = "data/court_weights/court/weights/best.pt"

PPM = 40
COURT_W, COURT_L = 9.0, 18.0  # cancha completa

print(f"Video: {VIDEO}")
print(f"Modelo: {MODEL}")
print()

# Cargar modelo YOLO court
print("[1/3] Cargando modelo YOLO de cancha...")
model = YOLO(MODEL)
print(f"      [OK] Cargado")

# Buscar mejor frame (muestrear varios)
print("[2/3] Buscando mejor frame para calibrar...")
cap = cv2.VideoCapture(VIDEO)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

sample_frames = [total//4, total//2, total*3//4]  # 3 frames del video
best_score, best_frame, best_corners = -1, None, None

for fi in sample_frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    ok, frame = cap.read()
    if not ok:
        continue
    res = model.predict(frame, conf=0.25, verbose=False)[0]
    mask = court_mask_from_result(res, frame.shape)
    if mask is not None:
        score, corners = mask_quality(mask, frame.shape)
        print(f"  Frame {fi}: score={score:.3f}, corners={corners}")
        if score > best_score:
            best_score, best_frame, best_corners = score, frame, corners

cap.release()

if best_corners is None:
    print("[FAIL] No se detecto cancha en ningun frame. Usa calibrate_assisted.py para calibracion manual.")
    sys.exit(1)

print(f"\n  Mejor frame: score={best_score:.3f}")
print(f"  Esquinas detectadas: {best_corners.tolist()}")

# Construir homografia (núcleo consistente desde el SoT: detecta media/completa,
# red y reproyección; arregla el bug previo de frame_shape=primer elem de H).
print("[3/3] Construyendo calibracion...")
core = build_calibration_core(np.array(best_corners, dtype=np.float32),
                              (int(H), int(W)), PPM, frame=best_frame,
                              court_size="auto")
if core is None:
    print("[FAIL] Esquinas degeneradas (H singular). Usa calibrate_assisted.py.")
    sys.exit(1)
best_score_f = float(np.asarray(best_score).flat[0])
corners = np.array(core["pixel_corners"], dtype=np.int32)

cal = {
    "_comment": "Generado automaticamente con YOLO court model (headless)",
    "video_reference": Path(VIDEO).name,
    "frame_shape": [int(H), int(W)],
    **core,
    "court_horizon_y": None,
    "max_person_height_ratio": 0.55,
    "max_person_width_ratio": 0.40,
    "auto_calibration": {
        "method": "yolo_court_model_headless",
        "interior_score": round(best_score_f, 3),
        "reprojection_error_px": core["reprojection_error_px"],
        "audit": {"status": "GREEN" if best_score_f > 0.5 else "YELLOW",
                  "reason": f"YOLO court ({'HALF' if core['half_court'] else 'FULL'}, score={best_score_f:.3f})"}
    }
}

Path(OUT).parent.mkdir(parents=True, exist_ok=True)
with open(OUT, 'w') as f:
    json.dump(cal, f, indent=2)

# QC overlay
qc_path = Path(OUT).with_suffix('.jpg')
overlay = best_frame.copy()
cv2.polylines(overlay, [corners.astype(int).reshape(-1,1,2)], True, (0,255,0), 2)
for i, (x,y) in enumerate(corners.astype(int)):
    cv2.circle(overlay, (x,y), 8, (0,0,255), -1)
    cv2.putText(overlay, str(i+1), (x+10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
cv2.imwrite(str(qc_path), overlay)

print(f"\n[OK] Calibracion guardada: {OUT}")
print(f"[OK] QC overlay: {qc_path}")
print(f"  Esquinas: {corners.astype(int).tolist()}")
print(f"  Score: {best_score:.3f}")
print(f"\n  Para usar con el cache automatico, copia a:")
print(f"  {Path(VIDEO).with_suffix('.cal_cache.json')}")
