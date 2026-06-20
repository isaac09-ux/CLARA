"""
court_motion_calibration.py — Auto-calibración de CLARA por MOVIMIENTO (sin entrenar).
======================================================================================

Tercer backend de auto-calibración, hermano de court_segmentation.py y
court_keypoints.py. Pensado para gimnasios MULTIUSO / ángulos oblicuos donde la
segmentación de cancha pre-entrenada falla (la cancha sale con <6.5% del frame y
las líneas de basket confunden al modelo de apariencia).

IDEA: en vez de mirar cómo se VE la cancha, deducimos DÓNDE está a partir de
DÓNDE se mueven las jugadoras. Pasada ligera de YOLO26m sobre frames muestreados
→ punto de pie por jugadora → densidad 2D → la huella densa ES la cancha. Es
robusto a las líneas pintadas porque usa movimiento, no apariencia.

Produce EXACTAMENTE el mismo cal.json que court_segmentation.auto_calibrate_seg
(misma convención de coordenadas y mismas llaves), así que clara.py lo consume
igual y zone_for_court_pos sigue dando las zonas correctas. Reusa la geometría/QC
validada de court_segmentation.py (order_points, corners_from_mask, draw_qc_overlay).

Convención de coordenadas (idéntica a court_segmentation.py):
    cercana (abajo en imagen)  -> y = court_h   (cerca de cámara)
    lejana  (arriba en imagen) -> y = 0
    x: 0 lateral izquierda -> court_w lateral derecha

CPU y GPU: la pasada de YOLO26m usa el reparto iGPU+CPU FIJO de device_utils (la
GPU integrada corre la red; no se elige). Toda la geometría (densidad, esquinas,
homografía, Hough) es OpenCV/CPU e independiente del device.

Tamaño de cancha AUTO: detecta media (9×9) vs completa (9×18) por el ASPECTO
métrico del quad (rectificación desde un rectángulo con dos puntos de fuga). El
ancho es 9 m en ambos casos; el aspecto largo/corto (~1 media, ~2 completa) lo
discrimina. Funciona con cámara OBLICUA (el caso de este gimnasio); con cámara
centrada sobre el eje de la cancha el aspecto queda indeterminado y se asume FULL
avisando. Forzable siempre con --court-size {full,half}.

Uso standalone (cero cambios a clara.py):
    python court_motion_calibration.py video.mp4 --out cal_motion.json --qc cal_check.jpg
    python clara.py video.mp4 --calibration cal_motion.json --ball-model ...

LIMITACIÓN HONESTA: la envolvente puede incluir calentamiento/run-off (se mitiga
con el umbral por percentil), la línea de fondo cercana sale escorzada/ocluida, y
la detección media/completa es heurística (--court-size es el escape). SIEMPRE
revisa el cal_check.jpg: el perímetro verde debe pegar con la cancha real. Si la
auto falla, clara.py cae solo a la calibración manual.
"""

import json
import argparse
from pathlib import Path

import cv2
import numpy as np

# Reusa la geometría/QC validada del backend de segmentación. order_points y
# CORNER_METERS quedan disponibles por si se necesitan; corners_from_mask y
# draw_qc_overlay son el núcleo reutilizado.
from court_segmentation import (
    order_points,            # noqa: F401  (reexport / utilidad)
    corners_from_mask,
    draw_qc_overlay,
    CORNER_METERS,           # noqa: F401  (9x18, caso particular de _corner_meters)
    MIN_POINTS,
)
# Detectores de tamaño/orientación/red: SoT compartido (movidos desde aquí).
from court_constants import (  # noqa: F401  (re-export retrocompat)
    detect_orientation, detect_net_side, rectangle_aspect, detect_court_size,
)

DEFAULT_CONF = 0.25
PERSON_CLASS = 0             # clase 'person' en COCO/yolo26
# La cancha (huella de movimiento) debe ocupar al menos ~6% del frame para no
# calibrar sobre ruido (mismo criterio que court_segmentation.MIN_AREA_FRAC).
MIN_AREA_FRAC = 0.06


# ============================================================
#  HOMOGRAFÍA PARAMETRIZADA POR TAMAÑO DE CANCHA
# ============================================================
def _corner_meters(court_w, court_h):
    """Esquinas de cancha en metros [TL,TR,BR,BL] para un tamaño dado.

    Generaliza CORNER_METERS de court_segmentation (que fija 9×18) a media
    cancha 9×9. Mismo mapeo: TL->(0,0) lejana-izq, BR->(court_w,court_h)
    cercana-der.
    """
    return np.array([[0, 0], [court_w, 0], [court_w, court_h], [0, court_h]],
                    dtype=np.float32)


def build_homography(corners, court_w, court_h, ppm=40, flip_vertical=False):
    """corners imagen [TL,TR,BR,BL] -> homography_matrix (lista) para court_w×court_h.

    Versión parametrizada de court_segmentation.homography_from_corners (que es
    el caso court_w=9, court_h=18). flip_vertical=True si la cámara tiene la zona
    CERCANA arriba en la imagen.
    """
    if corners is None or len(corners) < MIN_POINTS:
        return None
    meters = _corner_meters(court_w, court_h)
    if flip_vertical:                      # intercambia cercana<->lejana
        meters = meters[[3, 2, 1, 0]]
    dst = (meters * ppm).astype(np.float32)
    src = np.asarray(corners, np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    if H is None:
        return None
    return H.tolist()


# ============================================================
#  1) PUNTOS DE ACTIVIDAD (espacio imagen)
# ============================================================
def _resolve_device(device=None):
    """Device de la pasada de YOLO: reparto iGPU+CPU FIJO (device_utils).

    No se elige: el argumento se ignora. Usa device_utils.pick_torch_device()
    (mps/xpu/cuda/cpu) para que la inferencia caiga en la GPU integrada cuando la
    haya. Fallback a solo-torch (cuda/cpu) si device_utils no está disponible.
    """
    try:
        import device_utils
        return device_utils.pick_torch_device()
    except Exception:
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"


def collect_foot_points(video_path, person_model="yolo26m.pt",
                        n_sample_frames=200, conf=DEFAULT_CONF,
                        device="auto", verbose=True):
    """Pasada ligera de YOLO26m sobre frames muestreados (sin ROI ni calibración).

    Devuelve (points, heights, frame_shape, qc_frame):
      - points:   (N,2) float32 punto de pie (bbox_cx, bbox_y2) por jugadora.
      - heights:  (N,)  alto del bbox en px (para inferir cercana/lejana).
      - frame_shape: (Hf, W).
      - qc_frame: un frame representativo (muestra central) para el overlay QC.
    """
    from ultralytics import YOLO   # import perezoso (igual que seg)
    dev = _resolve_device(device)
    model = YOLO(str(person_model))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No pude abrir video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    Hf = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if verbose:
        print(f"[motion-cal] Video {W}x{Hf}, muestreando {n_sample_frames} "
              f"frames (device={dev})...")

    idxs = np.linspace(0, max(total - 1, 0), n_sample_frames, dtype=int)
    mid_idx = idxs[len(idxs) // 2] if len(idxs) else 0
    pts, hts, qc_frame = [], [], None
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, frame = cap.read()
        if not ok:
            continue
        if int(fi) == int(mid_idx):
            qc_frame = frame.copy()
        res = model.predict(frame, classes=[PERSON_CLASS], conf=conf,
                            device=dev, verbose=False)[0]
        if res.boxes is None:
            continue
        for b in res.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = b[:4]
            pts.append([(x1 + x2) / 2.0, y2])   # punto de pie
            hts.append(y2 - y1)
    cap.release()
    if qc_frame is None and len(idxs):           # fallback: primer frame legible
        cap = cv2.VideoCapture(str(video_path))
        ok, qc_frame = cap.read()
        cap.release()

    points = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    heights = np.asarray(hts, dtype=np.float32).reshape(-1)
    if verbose:
        print(f"[motion-cal] {len(points)} puntos de pie recolectados.")
    return points, heights, (Hf, W), qc_frame


def collect_ball_points(video_path, vballnet_model, foot_bbox=None,
                        stride=2, verbose=True):
    """Opcional: puntos de balón (img_x,img_y) de VballNet como actividad extra.

    Sólo se conservan los que caen dentro del bounding box de los pies
    (foot_bbox = (xmin,ymin,xmax,ymax)) para descartar balones aéreos cerca del
    techo, que inflarían la envolvente hacia arriba. Devuelve (M,2) float32.
    """
    try:
        from ball_vballnet import detect_balls
    except Exception as e:
        if verbose:
            print(f"[motion-cal] VballNet no disponible ({e}); sigo sin balón.")
        return np.empty((0, 2), np.float32)
    dets = detect_balls(str(video_path), str(vballnet_model),
                        stride=stride, verbose=verbose)
    pts = np.array([[d["x"], d["y"]] for d in dets], dtype=np.float32) \
        if dets else np.empty((0, 2), np.float32)
    if foot_bbox is not None and len(pts):
        x0, y0, x1, y1 = foot_bbox
        keep = ((pts[:, 0] >= x0) & (pts[:, 0] <= x1) &
                (pts[:, 1] >= y0) & (pts[:, 1] <= y1))
        pts = pts[keep]
    if verbose:
        print(f"[motion-cal] {len(pts)} puntos de balón (dentro de la huella).")
    return pts


# ============================================================
#  2) ENVOLVENTE DE CANCHA (densidad de pies -> blob binario)
# ============================================================
def motion_envelope_mask(points, frame_shape, percentile=75, sigma=25.0,
                         extra_points=None, extra_weight=0.3):
    """Acumula puntos de pie en un heatmap, lo suaviza y umbraliza por percentil.

    El umbral por percentil tira el calentamiento/run-off disperso y deja la
    huella densa de la cancha. extra_points (p.ej. balón filtrado a la huella) se
    suman con peso bajo. Devuelve máscara uint8 (0/255) del tamaño del frame.
    """
    Hf, W = frame_shape
    acc = np.zeros((Hf, W), np.float32)
    if len(points):
        xs = np.clip(points[:, 0].astype(int), 0, W - 1)
        ys = np.clip(points[:, 1].astype(int), 0, Hf - 1)
        np.add.at(acc, (ys, xs), 1.0)
    if extra_points is not None and len(extra_points):
        xs = np.clip(extra_points[:, 0].astype(int), 0, W - 1)
        ys = np.clip(extra_points[:, 1].astype(int), 0, Hf - 1)
        np.add.at(acc, (ys, xs), extra_weight)

    acc = cv2.GaussianBlur(acc, (0, 0), sigmaX=sigma, sigmaY=sigma)
    pos = acc[acc > 0]
    if pos.size == 0:
        return np.zeros((Hf, W), np.uint8)
    thr = np.percentile(pos, percentile)
    mask = (acc >= thr).astype(np.uint8) * 255
    return mask


def corners_from_points(points, frame_shape, trim_pct=5.0):
    """Quad de cancha (con PERSPECTIVA) desde la nube de pies — robusto a outliers.

    Arregla los dos fallos del método por densidad: (a) el colapso a una caja
    alineada a ejes cuando el blob no es cuadrilátero, y (b) el estiramiento a los
    bordes del frame por pocos jugadores en run-off/banda. Pasos:
      1) recorta los extremos (percentil trim_pct en x e y) → tira los pocos
         puntos de run-off que pegarían el quad al borde del frame;
      2) casco convexo de los sobrevivientes (polígono convexo limpio);
      3) approxPolyDP creciente hasta 4 vértices → trapecio de cancha (minAreaRect
         solo como último recurso).
    Devuelve [TL,TR,BR,BL] o None.
    """
    if points is None or len(points) < 8:
        return None
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    lo = np.percentile(pts, trim_pct, axis=0)
    hi = np.percentile(pts, 100 - trim_pct, axis=0)
    keep = ((pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) &
            (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]))
    pts = pts[keep]
    if len(pts) < 8:
        return None
    hull = cv2.convexHull(pts.astype(np.float32))
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.01, 0.10, 12):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(-1, 2)
            break
    if quad is None:                       # último recurso: caja de área mínima
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    return order_points(quad.astype(np.float32))


# 3) ORIENTACIÓN + TAMAÑO: detect_orientation / detect_net_side /
#    rectangle_aspect / detect_court_size se movieron a court_constants
#    (SoT compartido por todos los backends). Se re-importan arriba.


# ============================================================
#  4) SNAP A LÍNEAS (opcional)
# ============================================================
def refine_corners_to_lines(frame, corners, band_px=40,
                            canny_lo=50, canny_hi=150, verbose=True):
    """Ajusta cada arista del quad a la línea de cancha real cercana (Hough).

    Para cada uno de los 4 bordes del quad, busca con HoughLinesP segmentos
    dentro de una banda estrecha alrededor del borde y de orientación parecida,
    ajusta una recta robusta y reemplaza el borde. Las esquinas finales son las
    intersecciones de los 4 bordes ajustados. Conservador: si algún borde no
    encuentra soporte, conserva el original. Devuelve corners [TL,TR,BR,BL].
    """
    if corners is None or len(corners) != 4:
        return corners
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, canny_lo, canny_hi)
    Hf, W = gray.shape[:2]

    def edge_line(p0, p1):
        """Recta (a,b,c) ax+by+c=0 ajustada a la línea de cancha cerca de p0-p1."""
        mask = np.zeros((Hf, W), np.uint8)
        cv2.line(mask, tuple(p0.astype(int)), tuple(p1.astype(int)), 255, band_px)
        local = cv2.bitwise_and(edges, edges, mask=mask)
        segs = cv2.HoughLinesP(local, 1, np.pi / 180, threshold=40,
                               minLineLength=int(0.2 * np.hypot(*(p1 - p0))),
                               maxLineGap=20)
        edge_dir = (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-9)
        xs, ys = [], []
        if segs is not None:
            for s in segs[:, 0, :]:
                d = np.array([s[2] - s[0], s[3] - s[1]], np.float32)
                d /= (np.linalg.norm(d) + 1e-9)
                if abs(float(np.dot(d, edge_dir))) > 0.85:   # orientación similar
                    xs += [s[0], s[2]]
                    ys += [s[1], s[3]]
        if len(xs) < 4:
            return None
        vx, vy, x0, y0 = cv2.fitLine(np.column_stack([xs, ys]).astype(np.float32),
                                     cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        # recta como ax+by+c=0
        return np.array([vy, -vx, vx * y0 - vy * x0], np.float32)

    TL, TR, BR, BL = [corners[i].astype(np.float32) for i in range(4)]
    edges_pts = [(TL, TR), (TR, BR), (BR, BL), (BL, TL)]   # top,right,bottom,left
    lines = [edge_line(a, b) for a, b in edges_pts]
    if any(l is None for l in lines):
        if verbose:
            print("[motion-cal] snap: soporte insuficiente, conservo quad rugoso.")
        return corners

    def intersect(l1, l2):
        a1, b1, c1 = l1
        a2, b2, c2 = l2
        d = a1 * b2 - a2 * b1
        if abs(d) < 1e-6:
            return None
        return np.array([(b1 * c2 - b2 * c1) / d, (c1 * a2 - c2 * a1) / d],
                        np.float32)

    top, right, bottom, left = lines
    new = [intersect(left, top), intersect(top, right),
           intersect(right, bottom), intersect(bottom, left)]
    if any(p is None for p in new):
        return corners
    return order_points(np.array(new, np.float32))


# ============================================================
#  AUTO-CALIBRACIÓN POR MOVIMIENTO
# ============================================================
def auto_calibrate_motion(video_path, person_model="yolo26m.pt",
                          vballnet_model=None, n_sample_frames=200,
                          conf=DEFAULT_CONF, ppm=40, court_size="auto",
                          density_percentile=75, snap_lines=False,
                          corner_method="hull", trim_pct=5.0,
                          flip_vertical=None, net_side="auto", device="auto",
                          qc_path=None, verbose=True):
    """Deduce la cancha de DÓNDE se mueven las jugadoras y arma la homografía.

    Devuelve un dict tipo cal.json compatible con clara.py (mismas llaves que
    court_segmentation.auto_calibrate_seg), o None si no se pudo calibrar
    (entonces clara.py cae a manual).
    """
    points, heights, frame_shape, qc_frame = collect_foot_points(
        video_path, person_model, n_sample_frames, conf, device, verbose)
    if len(points) < 8:
        if verbose:
            print("[motion-cal] ✗ Muy pocos puntos de movimiento. Usa manual.")
        return None

    # balón opcional, filtrado a la huella de pies para no inflar hacia el techo
    ball_pts = None
    if vballnet_model is not None:
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        ball_pts = collect_ball_points(video_path, vballnet_model,
                                       foot_bbox=(x0, y0, x1, y1), verbose=verbose)

    if corner_method == "hull":
        # Casco convexo de pies (robusto). El balón vuela alto -> NO entra al
        # quad del piso; queda solo como pista de densidad del método original.
        corners = corners_from_points(points, frame_shape, trim_pct=trim_pct)
        if corners is None:
            if verbose:
                print("[motion-cal] ✗ No pude sacar esquinas (casco convexo).")
            return None
    else:
        mask = motion_envelope_mask(points, frame_shape, density_percentile,
                                    extra_points=ball_pts)
        if mask.sum() < MIN_AREA_FRAC * frame_shape[0] * frame_shape[1] * 255:
            if verbose:
                print("[motion-cal] ✗ Envolvente de movimiento demasiado chica.")
            return None
        corners = corners_from_mask(mask)
        if corners is None:
            if verbose:
                print("[motion-cal] ✗ No pude sacar esquinas de la envolvente.")
            return None

    if snap_lines and qc_frame is not None:
        corners = refine_corners_to_lines(qc_frame, corners, verbose=verbose)

    flip = detect_orientation(points, heights, frame_shape) \
        if flip_vertical is None else flip_vertical

    court_w, court_h, half_court = detect_court_size(
        corners, frame_shape, court_size, verbose)

    H = build_homography(corners, court_w, court_h, ppm, flip)
    if H is None:
        if verbose:
            print("[motion-cal] ✗ No se pudo calcular homografía.")
        return None

    # Lado de la RED. Cancha completa: la red va al medio (court_h/2). Media
    # cancha: depende de desde dónde se grabó, así que se detecta (línea de
    # ataque) o se fuerza con net_side. far=red en y=0 (lejana a cámara tras el
    # flip), near=red en y=court_h.
    if not half_court:
        net_y = court_h / 2.0
    elif net_side == "far":
        net_y = 0.0
    elif net_side == "near":
        net_y = float(court_h)
    else:                                  # auto
        net_y = detect_net_side(qc_frame, H, court_w, court_h, ppm, verbose)
        if net_y is None:
            net_y = 0.0

    if verbose:
        print(f"[motion-cal] ✓ Calibrado: cancha {court_w:.0f}x{court_h:.0f}m "
              f"{'[HALF]' if half_court else '[FULL]'}, flip={flip}"
              f"{f', red en y={net_y:.0f}m' if half_court else ''}")
        print(f"[motion-cal]   Esquinas (px): {corners.astype(int).tolist()}")

    if qc_path is not None and qc_frame is not None:
        cv2.imwrite(str(qc_path),
                    draw_qc_overlay(qc_frame, H, ppm, (court_w, court_h), net_y))
        if verbose:
            print(f"[motion-cal]   QC overlay guardado en {qc_path} — REVÍSALO "
                  "(la línea naranja debe caer sobre la RED real).")

    return {
        "_comment": "Generado por court_motion_calibration.py (auto-cal por movimiento, sin entrenar)",
        "video_reference": Path(video_path).name,
        "frame_shape": [frame_shape[0], frame_shape[1]],
        "court_size_m": [court_w, court_h],
        "pixels_per_meter": ppm,
        "homography_matrix": H,
        "half_court": half_court,
        "net_y": net_y,
        "court_horizon_y": None,
        # pixel_corners a nivel raíz: activa el filtro de balón por imagen
        # (ball_valid_region en clara.py). El backend de segmentación lo omite.
        "pixel_corners": corners.astype(int).tolist(),
        "max_person_height_ratio": 0.55,
        "max_person_width_ratio": 0.40,
        "auto_calibration": {
            "method": "motion",
            "n_foot_points": int(len(points)),
            "n_ball_points": int(0 if ball_pts is None else len(ball_pts)),
            "density_percentile": density_percentile,
            "snap_lines": bool(snap_lines),
            "corners_px": corners.astype(int).tolist(),
            "flip_vertical": bool(flip),
        },
    }


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    p = argparse.ArgumentParser(
        description="Auto-calibración de cancha por MOVIMIENTO (sin entrenar)")
    p.add_argument("video")
    p.add_argument("--out", default="cal_motion.json")
    p.add_argument("--qc", default="cal_check.jpg",
                   help="ruta del overlay de control de calidad")
    p.add_argument("--person-model", default="yolo26m.pt",
                   help="modelo YOLO de personas (default yolo26m.pt)")
    p.add_argument("--vballnet-model", default=None,
                   help="modelo VballNet .onnx (opcional, actividad de balón)")
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--conf", type=float, default=DEFAULT_CONF)
    p.add_argument("--ppm", type=int, default=40)
    p.add_argument("--court-size", choices=["auto", "full", "half"], default="auto")
    p.add_argument("--density-percentile", type=float, default=75,
                   help="percentil de densidad para la envolvente (sube para "
                        "recortar calentamiento/run-off, baja si recorta cancha)")
    p.add_argument("--snap-lines", action="store_true",
                   help="ajusta el quad a líneas reales con Hough (experimental)")
    p.add_argument("--corner-method", choices=["hull", "density"], default="hull",
                   help="hull: casco convexo de pies, robusto (default). "
                        "density: envolvente por densidad (método original).")
    p.add_argument("--trim-pct", type=float, default=5.0,
                   help="recorte de outliers extremos (percentil) para el casco")
    p.add_argument("--flip-vertical", action="store_true",
                   help="fuerza zona CERCANA arriba (default: auto)")
    p.add_argument("--net-side", choices=["auto", "far", "near"], default="auto",
                   help="MEDIA cancha: extremo donde está la RED. auto=detecta "
                        "por la línea de ataque (default); far=lejana a cámara "
                        "(y=0); near=cercana a cámara (y=court_h). Si el QC no "
                        "cae sobre la red real, fuérzalo.")
    a = p.parse_args()

    cal = auto_calibrate_motion(
        a.video, person_model=a.person_model, vballnet_model=a.vballnet_model,
        n_sample_frames=a.frames, conf=a.conf, ppm=a.ppm, court_size=a.court_size,
        density_percentile=a.density_percentile, snap_lines=a.snap_lines,
        flip_vertical=True if a.flip_vertical else None, net_side=a.net_side,
        qc_path=a.qc)
    if cal is None:
        print("\n✗ Auto-calibración por movimiento falló. Usa calibración manual.")
        raise SystemExit(1)
    Path(a.out).write_text(json.dumps(cal, indent=2))
    print(f"\n✓ Calibración guardada en {a.out}")
    print("  Revisa el QC overlay antes de confiar en ella.")
