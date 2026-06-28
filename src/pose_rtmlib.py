"""
RTMPose wrapper for CLARA — body keypoints per tracked player.

Uses Tau-J/rtmlib (https://github.com/Tau-J/rtmlib): super lightweight pose
estimation based on RTMPose models. Apache 2.0.

Unlike YOLOv8-pose, RTMPose runs entirely via ONNX runtime without mmcv/mmpose
dependencies. CPU-friendly.

Body keypoints output: 17 COCO keypoints
  0=nose, 1=left_eye, 2=right_eye, 3=left_ear, 4=right_ear,
  5=left_shoulder, 6=right_shoulder, 7=left_elbow, 8=right_elbow,
  9=left_wrist, 10=right_wrist, 11=left_hip, 12=right_hip,
  13=left_knee, 14=right_knee, 15=left_ankle, 16=right_ankle

For CLARA we mainly use shoulders (5,6), wrists (9,10), hips (11,12),
knees (13,14), ankles (15,16) for biomechanical analysis:
  - Spike approach angle: torso lean = angle between shoulders and hips
  - Defensive stance: ankle-knee-hip alignment, base width
  - Set arm position: wrist relative to shoulders
"""
import cv2
import numpy as np
from pathlib import Path

try:
    from rtmlib import RTMPose
except ImportError as e:
    raise ImportError(
        "rtmlib no instalado. Instala con: pip install rtmlib"
    ) from e

_ROOT = Path(__file__).resolve().parent.parent

# Modelos RTMPose disponibles (todos ONNX, vía rtmlib). Cache local primero, zip
# suelto en la raíz como fallback, y la URL (descarga en la 1ª corrida) al final.
#   'body'      17 keypoints COCO — default, barato.
#   'wholebody' 133 keypoints (17 cuerpo + 6 pies + 68 cara + 2×21 manos). Es lo
#               que CANIBALIZAMOS de OpenPose (su único diferenciador real:
#               manos/cara/pies), pero por la vía correcta para CLARA — el modelo
#               RTMW corre en el MISMO runtime ONNX/DirectML, Apache 2.0, sin CUDA.
#               Los índices 0-16 son idénticos a COCO, así que TODAS las métricas
#               de cuerpo (torso/stance/rodilla/salto) siguen igual sin tocarlas.
_POSE_MODELS = {
    "body": {
        "url": ("https://download.openmmlab.com/mmpose/v1/projects/"
                "rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_"
                "420e-256x192-e48f03d0_20230504.zip"),
        "cache_name": "rtmpose-m_body7.zip",
        "input_size": (192, 256),
        "n_kpts": 17,
    },
    "wholebody": {
        # RTMW (cocktail14, 133 kp COCO-WholeBody). El rtmpose-m wholebody viejo
        # (rtmposev1/onnx_sdk/...-coco-wholebody_...20230123.zip) quedó 404 en
        # openmmlab; rtmlib ya migró su solución Wholebody a RTMW (rtmw/onnx_sdk).
        # Variante lightweight (dw-l-m, ~114 MB) porque RTMPose corre en CPU; para
        # más precisión en GPU está rtmw-dw-x-l (~203 MB, misma ruta). Los índices
        # 0-16 siguen siendo COCO → las métricas de cuerpo no cambian.
        "url": ("https://download.openmmlab.com/mmpose/v1/projects/"
                "rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_"
                "270e-256x192_20231122.zip"),
        "cache_name": "rtmw-dw-l-m_wholebody.zip",
        "input_size": (192, 256),
        "n_kpts": 133,
    },
}


def _resolve_pose_model(keypoint_set="body"):
    """Ruta al modelo del set pedido: cache en models/, zip suelto en la raíz, o URL."""
    spec = _POSE_MODELS[keypoint_set]
    cache = _ROOT / "models" / spec["cache_name"]
    if cache.exists():
        return str(cache)
    alt = _ROOT / spec["cache_name"]
    if alt.exists():
        return str(alt)
    return spec["url"]


# COCO 17 keypoint names (índice → nombre)
COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# Pares de skeleton para visualización
SKELETON_PAIRS = [
    (5, 7), (7, 9), (6, 8), (8, 10),       # brazos
    (5, 11), (6, 12), (11, 12), (5, 6),    # torso
    (11, 13), (13, 15), (12, 14), (14, 16) # piernas
]

# ── Wholebody (COCO-WholeBody 133): rangos de índices por región ──────────
# 0-16 cuerpo (= COCO), 17-22 pies, 23-90 cara, 91-111 mano izq, 112-132 mano der.
WB_BODY = range(0, 17)
WB_FEET = range(17, 23)
WB_FACE = range(23, 91)
WB_LEFT_HAND = range(91, 112)    # 21 keypoints (muñeca + 20 articulaciones)
WB_RIGHT_HAND = range(112, 133)  # 21 keypoints


def _hand_skeleton(base):
    """Pares de los 21 keypoints de una mano (5 dedos desde la muñeca) desde `base`."""
    chains = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
              (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]
    return [(base + a, base + b) for ch in chains for a, b in zip(ch, ch[1:])]


# Skeleton wholebody = cuerpo + ambas manos. La cara/pies NO se dibujan (demasiados
# puntos para la viz táctica), pero sí se estiman y exponen.
WB_SKELETON_PAIRS = SKELETON_PAIRS + _hand_skeleton(91) + _hand_skeleton(112)


class PoseEstimator:
    """Wrapper de RTMPose con caché de modelo y configuración por modo."""

    def __init__(self, mode="balanced", device="cpu", backend="onnxruntime",
                 keypoint_set="body"):
        """
        mode: 'performance' (más preciso, más lento)
              'balanced' (default — recomendado)
              'lightweight' (más rápido, menos preciso)
        device: 'cpu', 'cuda', 'mps'
        keypoint_set: 'body' (17 COCO, default) | 'wholebody' (133: + manos/cara/
              pies). wholebody es el diferenciador 'canibalizado' de OpenPose, vía
              el modelo RTMW (mismo ONNX/DirectML, Apache 2.0, sin CUDA). Las
              métricas de cuerpo NO cambian: los índices 0-16 son idénticos a COCO.
        """
        if keypoint_set not in _POSE_MODELS:
            raise ValueError(
                f"keypoint_set debe ser uno de {list(_POSE_MODELS)}")
        self.keypoint_set = keypoint_set
        spec = _POSE_MODELS[keypoint_set]
        self.n_kpts = spec["n_kpts"]
        model_path = _resolve_pose_model(keypoint_set)
        print(f"[RTMPose] Cargando modelo (set={keypoint_set}, "
              f"mode={mode}, device={device})...")
        print(f"[RTMPose]   modelo: {model_path}")
        try:
            self.pose_model = RTMPose(
                onnx_model=model_path,
                model_input_size=spec["input_size"],
                backend=backend,
                device=device,
            )
        except Exception as e:
            if model_path.startswith("http"):
                raise RuntimeError(
                    f"No se pudo descargar el modelo de pose ({keypoint_set}) "
                    f"desde {model_path}. Versión offline: descarga ese zip "
                    f"manualmente y colócalo en "
                    f"{_ROOT / 'models' / spec['cache_name']}. Error: {e}"
                ) from e
            raise

    def _validate_bbox(self, bbox, frame_h, frame_w):
        """Normaliza y recorta un bbox a los bordes del frame.
        Si el bbox es invalido (area <= 0 tras recorte), retorna None."""
        x1, y1, x2, y2 = bbox
        # Corregir bboxes invertidos (x1 > x2 o y1 > y2)
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        x1 = max(0, min(x1, frame_w - 1))
        y1 = max(0, min(y1, frame_h - 1))
        x2 = max(x1 + 1, min(x2, frame_w))
        y2 = max(y1 + 1, min(y2, frame_h))
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2, y2]

    def estimate_for_bbox(self, frame, bbox):
        """
        Estima keypoints para una persona dentro de un bbox.

        Args:
            frame: imagen BGR completa
            bbox: [x1, y1, x2, y2] de la persona

        Returns:
            dict con:
              keypoints: list de [x, y] (17 puntos en coords del frame original)
              scores: list de confianza por keypoint (0-1)
              avg_score: confianza promedio
        """
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        valid = self._validate_bbox(bbox, h, w)
        if valid is None:
            return {"keypoints": [], "scores": [], "avg_score": 0.0}
        x1, y1, x2, y2 = valid
        # RTMPose espera bbox en formato [x1, y1, x2, y2] como ndarray
        bboxes = np.array([[x1, y1, x2, y2]], dtype=np.float32)

        keypoints, scores = self.pose_model(frame, bboxes)
        # keypoints: (1, 17, 2), scores: (1, 17)
        kps = keypoints[0]
        scs = scores[0]

        return {
            "keypoints": kps.tolist(),
            "scores": scs.tolist(),
            "avg_score": float(scs.mean()),
        }

    def estimate_batch(self, frame, bboxes):
        """Estima keypoints para múltiples personas en un solo frame.
        Los bboxes invalidos se descartan silenciosamente."""
        if len(bboxes) == 0:
            return []
        h, w = frame.shape[:2]
        valid_bboxes = []
        for bb in bboxes:
            v = self._validate_bbox(bb, h, w)
            if v is not None:
                valid_bboxes.append(v)
        if not valid_bboxes:
            return []
        bboxes_arr = np.array(valid_bboxes, dtype=np.float32)
        keypoints, scores = self.pose_model(frame, bboxes_arr)
        out = []
        for kps, scs in zip(keypoints, scores):
            out.append({
                "keypoints": kps.tolist(),
                "scores": scs.tolist(),
                "avg_score": float(scs.mean()),
            })
        return out


# ============================================================
#  ANÁLISIS BIOMECÁNICO BÁSICO
# ============================================================
def torso_lean_angle(keypoints, scores, min_score=0.5):
    """
    Ángulo de inclinación del torso. Positivo = inclinado hacia adelante.
    Útil para evaluar aproximación al remate.

    Returns None si los keypoints no son confiables.
    """
    L_SH, R_SH, L_HIP, R_HIP = 5, 6, 11, 12
    needed = [L_SH, R_SH, L_HIP, R_HIP]
    if any(scores[i] < min_score for i in needed):
        return None

    shoulder_mid = np.array([
        (keypoints[L_SH][0] + keypoints[R_SH][0]) / 2,
        (keypoints[L_SH][1] + keypoints[R_SH][1]) / 2,
    ])
    hip_mid = np.array([
        (keypoints[L_HIP][0] + keypoints[R_HIP][0]) / 2,
        (keypoints[L_HIP][1] + keypoints[R_HIP][1]) / 2,
    ])
    # Vector del torso (hip → shoulder)
    torso_vec = shoulder_mid - hip_mid
    # Ángulo respecto a vertical (0 = vertical, positivo = inclinado adelante)
    angle_rad = np.arctan2(torso_vec[0], -torso_vec[1])
    return float(np.degrees(angle_rad))


def stance_width(keypoints, scores, min_score=0.5):
    """
    Ancho de base (distancia entre tobillos) en píxeles.
    Indicador de stance defensiva. Returns None si keypoints débiles.
    """
    L_ANK, R_ANK = 15, 16
    if scores[L_ANK] < min_score or scores[R_ANK] < min_score:
        return None
    dx = keypoints[L_ANK][0] - keypoints[R_ANK][0]
    dy = keypoints[L_ANK][1] - keypoints[R_ANK][1]
    return float(np.hypot(dx, dy))


def knee_flexion(keypoints, scores, side="left", min_score=0.5):
    """
    Ángulo de flexión de rodilla (180 = pierna estirada, <180 = flexionada).
    Indicador de stance defensiva profunda.
    """
    if side == "left":
        hip, knee, ankle = 11, 13, 15
    else:
        hip, knee, ankle = 12, 14, 16
    if any(scores[i] < min_score for i in [hip, knee, ankle]):
        return None

    p_hip = np.array(keypoints[hip])
    p_knee = np.array(keypoints[knee])
    p_ankle = np.array(keypoints[ankle])

    v1 = p_hip - p_knee
    v2 = p_ankle - p_knee
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    cos = np.clip(cos, -1, 1)
    return float(np.degrees(np.arccos(cos)))


def draw_pose(frame, keypoints, scores, min_score=0.5,
              kp_color=(60, 220, 230), bone_color=(40, 40, 165)):
    """Dibuja keypoints + skeleton. Soporta body (17) y wholebody (133): en
    wholebody añade ambas manos y omite la cara (demasiados puntos para la viz)."""
    wb = len(keypoints) >= 133
    pairs = WB_SKELETON_PAIRS if wb else SKELETON_PAIRS

    for a, b in pairs:
        if scores[a] >= min_score and scores[b] >= min_score:
            pa = (int(keypoints[a][0]), int(keypoints[a][1]))
            pb = (int(keypoints[b][0]), int(keypoints[b][1]))
            cv2.line(frame, pa, pb, bone_color, 2)

    for i, (kp, sc) in enumerate(zip(keypoints, scores)):
        if wb and i in WB_FACE:        # demasiados puntos de cara para la viz
            continue
        if sc >= min_score:
            r = 2 if (wb and (i in WB_LEFT_HAND or i in WB_RIGHT_HAND)) else 4
            cv2.circle(frame, (int(kp[0]), int(kp[1])), r, kp_color, -1)

    return frame


# ============================================================
#  MANOS (wholebody) — el diferenciador 'canibalizado' de OpenPose
# ============================================================
def hand_center(keypoints, scores, side="right", min_score=0.3, min_pts=5):
    """Centro robusto de la mano: promedio de sus 21 keypoints (wholebody).

    Más estable que la muñeca COCO sola y da la posición REAL de la mano —
    útil para contacto del balón y forma de colocación. Requiere keypoint_set
    'wholebody'. Returns ([x, y], conf) o (None, 0.0) si no hay suficientes
    puntos confiables (o si el set es 'body' = solo 17 keypoints)."""
    if len(keypoints) < 133:
        return None, 0.0
    idx = WB_RIGHT_HAND if side == "right" else WB_LEFT_HAND
    pts = [(keypoints[i], scores[i]) for i in idx if scores[i] >= min_score]
    if len(pts) < min_pts:
        return None, 0.0
    xs = float(np.mean([p[0][0] for p in pts]))
    ys = float(np.mean([p[0][1] for p in pts]))
    conf = float(np.mean([p[1] for p in pts]))
    return [xs, ys], conf


def hands_overhead(keypoints, scores, min_score=0.3):
    """Postura de manos sobre la cabeza (colocación / bloqueo) y su separación.

    Compara el centro de cada mano contra la nariz (kp 0); en coords de imagen
    `y` crece hacia abajo, así que 'sobre la cabeza' = y_mano < y_nariz. Devuelve
    un dict {overhead, both, separation_px, left, right} o None (set 'body', o
    nariz/manos no confiables). `separation_px` ≈ ancho de bloqueo/ventana de set."""
    if len(keypoints) < 133 or scores[0] < min_score:
        return None
    lc, _ = hand_center(keypoints, scores, "left", min_score)
    rc, _ = hand_center(keypoints, scores, "right", min_score)
    if lc is None and rc is None:
        return None
    nose_y = keypoints[0][1]
    above = [c[1] < nose_y for c in (lc, rc) if c is not None]
    sep = (float(np.hypot(lc[0] - rc[0], lc[1] - rc[1]))
           if lc is not None and rc is not None else None)
    return {
        "overhead": any(above),
        "both": len(above) == 2 and all(above),
        "separation_px": sep,
        "left": lc,
        "right": rc,
    }


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    import argparse
    p = argparse.ArgumentParser(description="Test RTMPose on a single image")
    p.add_argument("image")
    p.add_argument("--out", default="pose_test.jpg")
    p.add_argument("--wholebody", action="store_true",
                   help="usa el modelo de 133 keypoints (+ manos/cara/pies)")
    a = p.parse_args()

    # Reparto iGPU+CPU FIJO (device_utils): no se elige el dispositivo.
    try:
        import device_utils
        dev, backend = device_utils.rtmlib_device_backend()
    except ImportError:
        dev, backend = "cpu", "onnxruntime"
    kset = "wholebody" if a.wholebody else "body"
    pose = PoseEstimator(mode="balanced", device=dev, backend=backend,
                         keypoint_set=kset)
    frame = cv2.imread(a.image)
    h, w = frame.shape[:2]
    # bbox = whole image
    result = pose.estimate_for_bbox(frame, [0, 0, w, h])
    print(f"Avg keypoint score: {result['avg_score']:.2f}")
    if kset == "wholebody":
        oh = hands_overhead(result["keypoints"], result["scores"])
        if oh:
            print(f"Manos sobre la cabeza: {oh['overhead']} "
                  f"(ambas={oh['both']}, separación={oh['separation_px']})")
    drawn = draw_pose(frame, result["keypoints"], result["scores"])
    cv2.imwrite(a.out, drawn)
    print(f"✓ Guardado en {a.out}")
