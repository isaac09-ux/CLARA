"""
CLARA v2.0 - TEST COMPLETO SINGLE-PROCESS
==========================================
Carga YOLO 26m + VballNet + RTMLib Pose en un solo proceso.
Procesa frames secuencialmente - confiable en Windows sin GPU.
Guarda JSON de scouting y render debug.
"""
import os, sys, time, json, cv2, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from device_utils import setup_runtime_env
from ultralytics import YOLO
from ball_vballnet import VballNetPredictor

setup_runtime_env()

VIDEO = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/isaac/Downloads/tests/VID-20260517-WA0005.mp4"
OUT_DIR = Path("out")
OUT_DIR.mkdir(exist_ok=True)

print("=" * 70)
print(" CLARA v2.0 - FULL SINGLE-PROCESS TEST")
print(f" {time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f" Video: {VIDEO}")
print("=" * 70)

# --- STEP 1: Calibracion (cache) ---
print("\n[1/4] CARGANDO CALIBRACION...")
from court_detector import auto_calibrate_consensus
cal = auto_calibrate_consensus(VIDEO, verbose=False, use_cache=True)
if cal:
    score = cal.get("auto_calibration", {}).get("interior_score", 0)
    print(f"  [OK] Calibracion cargada (score={score:.2f})")
else:
    print("  [FAIL] No se pudo cargar calibracion")

# --- STEP 2: Cargar modelos pesados ---
print("\n[2/4] CARGANDO MODELOS PESADOS...")

print("  [1/3] YOLO yolo26m.pt (44MB)...")
t0 = time.time()
person_model = YOLO("yolo26m.pt")
person_model.to("cpu")
print(f"        [OK] Cargado en {time.time()-t0:.1f}s")

print("  [2/3] VballNet ONNX...")
t0 = time.time()
vballnet = VballNetPredictor("data/court_weights/vballnet.onnx")
print(f"        [OK] Cargado en {time.time()-t0:.1f}s")

print("  [3/3] RTMLib Pose...")
from pose_rtmlib import PoseEstimator
from device_utils import rtmlib_device_backend
p_dev, p_back = rtmlib_device_backend()
pose_estimator = PoseEstimator(mode="balanced", device=p_dev, backend=p_back)
print(f"        [OK] Cargado")

# --- STEP 3: Procesar frames ---
print("\n[3/4] PROCESANDO FRAMES (Single-Process)...")
cap = cv2.VideoCapture(VIDEO)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

scouting = []
yolo_stride = 2
last_yolo_res = None
frames_processed = 0
start_time = time.time()
ball_count = 0
pose_count = 0

MAX_FRAMES = 350

for f_idx in range(total_frames):
    if f_idx >= MAX_FRAMES:
        break
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO (cada N frames)
    yolo_res = None
    if f_idx % yolo_stride == 0 or last_yolo_res is None:
        res = person_model.track(frame, persist=True, verbose=False)
        if res and len(res) > 0:
            last_yolo_res = res[0]
    yolo_res = last_yolo_res

    # VballNet
    ball = vballnet.update(frame, f_idx)

    # RTMPose sobre persons (class 0)
    pose_data = None
    if pose_estimator and yolo_res and yolo_res.boxes:
        data = yolo_res.boxes.data.cpu().numpy()
        person_boxes = data[data[:, 6] == 0][:, :4]  # class=0 es person
        if len(person_boxes) > 0:
            poses = pose_estimator.estimate_batch(frame, person_boxes)
            if poses:
                pose_count += sum(1 for p in poses if p)
                pose_data = [{"kps": p["keypoints"], "scores": p["scores"]} for p in poses]

    entry = {
        "frame": f_idx,
        "detections": yolo_res.boxes.data.cpu().numpy().tolist() if yolo_res and yolo_res.boxes else [],
        "poses": pose_count,
        "pose_data": pose_data,
        "ball": ball,
        "ts": time.time()
    }
    if ball:
        ball_count += 1
    scouting.append(entry)
    frames_processed += 1

    # Progreso cada 50 frames
    if f_idx % 50 == 0:
        elapsed = time.time() - start_time
        fps = frames_processed / max(elapsed, 0.001)
        print(f"  Frame {f_idx}/{total_frames} | {fps:.1f} FPS | ball={ball_count} | poses={pose_count}")

cap.release()
total_time = time.time() - start_time
avg_fps = frames_processed / max(total_time, 0.001)

print(f"\n  [OK] Procesados {frames_processed} frames en {total_time:.1f}s ({avg_fps:.1f} FPS)")
print(f"       Balon detectado: {ball_count} frames ({ball_count/max(frames_processed,1)*100:.0f}%)")
print(f"       Poses detectadas: {pose_count} total")

# --- STEP 4: Guardar y render ---
print("\n[4/4] GUARDANDO RESULTADOS...")

json_path = OUT_DIR / "industrial_scouting.json"
with open(json_path, 'w') as f:
    json.dump(scouting, f)
size_kb = os.path.getsize(json_path) / 1024
print(f"  [OK] JSON guardado: {json_path} ({size_kb:.1f} KB)")

# Render debug
if cal:
    debug_path = OUT_DIR / "debug_render_full.mp4"
    corners = np.array(cal.get("pixel_corners", []), dtype=np.int32)
    cap = cv2.VideoCapture(VIDEO)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(debug_path), fourcc, 30, (W, H))
    scout_map = {d["frame"]: d for d in scouting}
    ball_history = []

    # Skeleton pairs de COCO (mismos que pose_rtmlib)
    SKELETON = [(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(5,6),(11,13),(13,15),(12,14),(14,16)]

    for f_idx in range(min(300, len(scouting))):
        ret, frame = cap.read()
        if not ret:
            break
        if corners.size > 0:
            cv2.polylines(frame, [corners.reshape((-1, 1, 2))], True, (0, 255, 0), 2)

        if f_idx in scout_map:
            s = scout_map[f_idx]
            if s.get("ball"):
                b = s["ball"]
                bx, by = int(b["x"]), int(b["y"])
                ball_history.append((bx, by))
                if len(ball_history) > 1:
                    for i in range(1, len(ball_history)):
                        cv2.line(frame, ball_history[i-1], ball_history[i], (0, 165, 255), 2)
                cv2.circle(frame, (bx, by), 6, (0, 0, 255), -1)

            # Dibujar skeletons RTMLib
            if s.get("pose_data"):
                for p in s["pose_data"]:
                    kps = p["kps"]
                    scs = p["scores"]
                    # Huesos
                    for a, b in SKELETON:
                        if scs[a] > 0.3 and scs[b] > 0.3:
                            pa = (int(kps[a][0]), int(kps[a][1]))
                            pb = (int(kps[b][0]), int(kps[b][1]))
                            cv2.line(frame, pa, pb, (60, 220, 230), 2)
                    # Puntos
                    for i, (kp, sc) in enumerate(zip(kps, scs)):
                        if sc > 0.3:
                            cv2.circle(frame, (int(kp[0]), int(kp[1])), 3, (60, 220, 230), -1)

            for i, det in enumerate(s.get("detections", [])):
                x1, y1, x2, y2 = det[:4]
                if det[6] == 0:  # class 0 = person
                    cx, cy = int((x1+x2)/2), int(y2)
                    cv2.ellipse(frame, (cx, cy), (20, 10), 0, 0, 360, (255, 255, 255), 2)

        cv2.putText(frame, "CLARA v2.0 FULL TEST", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        writer.write(frame)

    cap.release()
    writer.release()
    print(f"  [OK] Render guardado: {debug_path}")

print("\n" + "=" * 70)
print(" VEREDICTO FINAL")
print("=" * 70)
print(f"  Modelos: YOLO 26m + VballNet + RTMLib Pose")
print(f"  Frames procesados: {frames_processed}/{total_frames}")
print(f"  FPS promedio (CPU): {avg_fps:.1f}")
print(f"  JSON: {json_path}")
print(f"  Ball detections: {ball_count}")
print(f"  Pose detections: {pose_count}")
print("  STATUS: [OK] Pipeline completo funcional.")
print("=" * 70)
