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
except ImportError as _rtmlib_import_err:
    RTMPose = None
else:
    _rtmlib_import_err = None

try:
    from rtmlib.tools.pose_estimation.pre_processings import (
        bbox_xyxy2cs as _bbox_xyxy2cs,
        top_down_affine as _top_down_affine,
    )
except ImportError:
    _bbox_xyxy2cs = None
    _top_down_affine = None

_ROOT = Path(__file__).resolve().parent.parent
_UNSET = object()

# Modelos RTMPose disponibles (todos ONNX, vía rtmlib). Se busca primero el
# archivo .onnx extraído en models/ (montado desde gs://<BUCKET>/modelos/ en
# GCP), luego modelos/ o raíz, y al final la URL de OpenMMLab (que rtmlib
# descarga y descomprime). NUNCA pasamos un .zip local directo a RTMPose porque
# rtmlib.BaseTool solo descomprime si el archivo local NO existe.
#   'body'      17 keypoints COCO — lightweight (s), balanced (m), performance (x 384x288).
#   'wholebody' 133 keypoints (17 cuerpo + 6 pies + 68 cara + 2×21 manos).
_VALID_MODES = ("lightweight", "balanced", "performance")

_POSE_MODELS = {
    "body": {
        "lightweight": {
            "url": ("https://download.openmmlab.com/mmpose/v1/projects/"
                    "rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_"
                    "420e-256x192-acd4a1ef_20230504.zip"),
            "onnx_names": (
                "rtmpose-s_body7.onnx",
                "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.onnx",
            ),
            "input_size": (192, 256),
            "n_kpts": 17,
        },
        "balanced": {
            "url": ("https://download.openmmlab.com/mmpose/v1/projects/"
                    "rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_"
                    "420e-256x192-e48f03d0_20230504.zip"),
            "onnx_names": (
                "rtmpose-m_body7.onnx",
                "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.onnx",
            ),
            "input_size": (192, 256),
            "n_kpts": 17,
        },
        "performance": {
            "url": ("https://download.openmmlab.com/mmpose/v1/projects/"
                    "rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7_"
                    "700e-384x288-71d7b7e9_20230629.zip"),
            "onnx_names": (
                "rtmpose-x_body7.onnx",
                "rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.onnx",
            ),
            "input_size": (288, 384),
            "n_kpts": 17,
        },
    },
    "wholebody": {
        "lightweight": {
            "url": ("https://download.openmmlab.com/mmpose/v1/projects/"
                    "rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_"
                    "270e-256x192_20231122.zip"),
            "onnx_names": (
                "rtmw-dw-l-m_wholebody.onnx",
                "rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.onnx",
            ),
            "input_size": (192, 256),
            "n_kpts": 133,
        },
        "balanced": {
            "url": ("https://download.openmmlab.com/mmpose/v1/projects/"
                    "rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_"
                    "270e-256x192_20231122.zip"),
            "onnx_names": (
                "rtmw-dw-l-m_wholebody.onnx",
                "rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.onnx",
            ),
            "input_size": (192, 256),
            "n_kpts": 133,
        },
        "performance": {
            "url": ("https://download.openmmlab.com/mmpose/v1/projects/"
                    "rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_"
                    "270e-384x288_20231122.zip"),
            "onnx_names": (
                "rtmw-dw-x-l_wholebody.onnx",
                "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx",
            ),
            "input_size": (288, 384),
            "n_kpts": 133,
        },
    },
}


def _resolve_pose_model(keypoint_set="body", mode="balanced"):
    """Ruta al modelo .onnx del set y modo pedidos: models/, modelos/, raíz, o URL."""
    spec = _POSE_MODELS[keypoint_set][mode]
    for base_dir in (_ROOT / "models", _ROOT / "modelos", _ROOT):
        for fname in spec["onnx_names"]:
            cand = base_dir / fname
            if cand.is_file():
                return str(cand)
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
        if RTMPose is None:
            raise ImportError(
                "rtmlib no instalado. Instala con: pip install rtmlib"
            ) from _rtmlib_import_err
        if keypoint_set not in _POSE_MODELS:
            raise ValueError(
                f"keypoint_set debe ser uno de {list(_POSE_MODELS)}")
        if mode not in _VALID_MODES:
            raise ValueError(
                f"mode debe ser uno de {list(_VALID_MODES)} (recibido: {mode!r})")
        self.keypoint_set = keypoint_set
        self.mode = mode
        self.backend = backend
        self.device = device
        spec = _POSE_MODELS[keypoint_set][mode]
        self.n_kpts = spec["n_kpts"]
        self.input_size = spec["input_size"]
        model_path = _resolve_pose_model(keypoint_set, mode=mode)
        self.model_path = model_path
        print(f"[RTMPose] Cargando modelo (set={keypoint_set}, "
              f"mode={mode}, input={spec['input_size']}, device={device})...")
        print(f"[RTMPose]   modelo: {model_path}")

        if backend == "onnxruntime" and device == "cuda":
            try:
                import onnxruntime as ort
                preload = getattr(ort, "preload_dlls", None)
                if callable(preload):
                    preload()
            except Exception:
                pass

        try:
            self.pose_model = RTMPose(
                onnx_model=model_path,
                model_input_size=spec["input_size"],
                backend=backend,
                device=device,
            )
        except Exception as e:
            if device == "cuda":
                print(f"⚠ [RTMPose] Falló inicialización CUDA ({e}); reintentando en CPU.")
                try:
                    self.device = "cpu"
                    self.pose_model = RTMPose(
                        onnx_model=model_path,
                        model_input_size=spec["input_size"],
                        backend=backend,
                        device="cpu",
                    )
                except Exception as e2:
                    if model_path.startswith("http"):
                        raise RuntimeError(
                            f"No se pudo descargar/cargar el modelo de pose ({keypoint_set}/{mode}) "
                            f"desde {model_path}. Versión offline: coloca el .onnx extraído en "
                            f"{_ROOT / 'models' / spec['onnx_names'][0]}. Error: {e2}"
                        ) from e2
                    raise
            elif model_path.startswith("http"):
                raise RuntimeError(
                    f"No se pudo descargar el modelo de pose ({keypoint_set}/{mode}) "
                    f"desde {model_path}. Versión offline: coloca el .onnx extraído en "
                    f"{_ROOT / 'models' / spec['onnx_names'][0]}. Error: {e}"
                ) from e
            else:
                raise

        # rtmlib.BaseTool.__init__ crea su InferenceSession sin SessionOptions
        # (todos los vCPUs + busy-wait spinning activo). En CUDA reemplazamos
        # pose_model.session vía device_utils.make_ort_session para desactivar
        # el spin-lock y limitar intra/inter threads igual que VballNet.
        if self.backend == "onnxruntime" and self.device == "cuda":
            _resolved_onnx = getattr(self.pose_model, "onnx_model", None)
            if not _resolved_onnx and Path(str(model_path)).is_file():
                _resolved_onnx = str(model_path)
            if _resolved_onnx and Path(str(_resolved_onnx)).is_file():
                import device_utils
                self.pose_model.session = None
                self.pose_model.session = device_utils.make_ort_session(
                    _resolved_onnx, prefer="cuda"
                )

        self._dynamic_batch = False
        sess = getattr(self.pose_model, "session", None)
        if backend == "onnxruntime" and sess is not None:
            if hasattr(sess, "get_providers"):
                active_eps = sess.get_providers()
                print(f"[RTMPose]   providers activos: {active_eps}")
                if self.device == "cuda" and "CUDAExecutionProvider" not in active_eps:
                    print("⚠⚠ [RTMPose] Se pidió CUDA pero ORT activó solo "
                          f"{active_eps}. Revisa onnxruntime-gpu y CUDA/cuDNN.")
            if hasattr(sess, "get_inputs"):
                try:
                    shape = sess.get_inputs()[0].shape
                    d0 = shape[0] if shape else 1
                    self._dynamic_batch = (isinstance(d0, str) or d0 is None)
                except Exception:
                    self._dynamic_batch = False

        # Caché de preprocesado batch float32 (evita promoción float64 de rtmlib
        # y reallocaciones por frame en _run_ort_batch).
        self._norm_mean_ref = _UNSET
        self._norm_std_ref = _UNSET
        self._norm_cache_val = (None, None, None)
        self._batch_buf = None
        self._split_bufs = None
        self._ort_io_sess = None
        self._ort_in_name = None
        self._ort_out_names = None
        self._get_norm_params()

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

    def _get_norm_params(self):
        """Precomputa `mean` e `inv_std = 1/std` en float32 (+ LUTs de 256 entradas
        por canal para frames uint8 BGR) preservando la semántica exacta de
        `self.pose_model.mean` / `std`. Retorna `(mean_f32, inv_std_f32, luts)`
        o `False` si `mean`/`std` no son compatibles con la ruta rápida."""
        mean_raw = getattr(self.pose_model, "mean", None)
        std_raw = getattr(self.pose_model, "std", None)
        if (mean_raw is getattr(self, "_norm_mean_ref", _UNSET)
                and std_raw is getattr(self, "_norm_std_ref", _UNSET)):
            return self._norm_cache_val

        if mean_raw is None:
            val = (None, None, None)
        elif std_raw is None:
            val = False
        else:
            mean_arr = np.asarray(mean_raw, dtype=np.float32).ravel()
            std_arr = np.asarray(std_raw, dtype=np.float32).ravel()
            if mean_arr.size == 0 or mean_arr.size != std_arr.size:
                val = False
            else:
                inv_std_arr = (1.0 / std_arr).astype(np.float32)
                c = mean_arr.size
                mean_f32 = mean_arr.reshape(1, c, 1, 1)
                inv_std_f32 = inv_std_arr.reshape(1, c, 1, 1)
                luts = None
                if c == 3:
                    ramp = np.arange(256, dtype=np.float32)
                    luts = [
                        ((ramp - mean_arr[i]) * inv_std_arr[i]).reshape(256, 1)
                        for i in range(3)
                    ]
                val = (mean_f32, inv_std_f32, luts)

        self._norm_mean_ref = mean_raw
        self._norm_std_ref = std_raw
        self._norm_cache_val = val
        return val

    def _preprocess_ort_batch(self, frame, valid_bboxes):
        """Preprocesa N bboxes a un batch contiguo `(N, 3, H, W)` float32 sin
        promover cada recorte a float64 como hace `rtmlib.RTMPose.preprocess`.

        Nota: se invoca `_top_down_affine` directo sobre `frame` (sin recorte ROI
        previo) porque `cv2.warpAffine` hace muestreo inverso por píxel destino;
        microbenchmarks en 1080p y 4K confirmaron igual o menor latencia sin
        riesgo de deriva geométrica en bordes.
        """
        norm = (
            self._get_norm_params()
            if (_bbox_xyxy2cs is not None and _top_down_affine is not None)
            else False
        )
        if norm is False:
            prepped = [self.pose_model.preprocess(frame, bb) for bb in valid_bboxes]
            batch = np.stack(
                [np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32)
                 for img, _, _ in prepped],
                axis=0,
            )
            return batch, [c for _, c, _ in prepped], [s for _, _, s in prepped]

        mean_f32, inv_std_f32, luts = norm
        input_size = getattr(self.pose_model, "model_input_size", self.input_size)
        w, h = int(input_size[0]), int(input_size[1])
        n = len(valid_bboxes)
        centers, scales_in = _bbox_xyxy2cs(
            np.asarray(valid_bboxes, dtype=np.float64), padding=1.25
        )
        scales = []

        if frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8:
            buf = getattr(self, "_batch_buf", None)
            if buf is None or buf.shape[0] < n or buf.shape[1:] != (3, h, w):
                buf = np.empty((max(n, 16), 3, h, w), dtype=np.float32)
                self._batch_buf = buf
            batch = buf[:n]

            if luts is not None:
                sbufs = getattr(self, "_split_bufs", None)
                if sbufs is None or sbufs[0].shape != (h, w):
                    sbufs = [np.empty((h, w), dtype=np.uint8) for _ in range(3)]
                    self._split_bufs = sbufs
                s0, s1, s2 = sbufs
                lut0, lut1, lut2 = luts
                for i in range(n):
                    rimg, sc = _top_down_affine(
                        input_size, scales_in[i], centers[i], frame
                    )
                    cv2.split(rimg, sbufs)
                    cv2.LUT(s0, lut0, dst=batch[i, 0])
                    cv2.LUT(s1, lut1, dst=batch[i, 1])
                    cv2.LUT(s2, lut2, dst=batch[i, 2])
                    scales.append(sc)
                return batch, centers, scales

            crops = np.empty((n, h, w, 3), dtype=np.uint8)
            for i in range(n):
                crops[i], sc = _top_down_affine(
                    input_size, scales_in[i], centers[i], frame
                )
                scales.append(sc)
            batch[:] = crops.transpose(0, 3, 1, 2)
            if mean_f32 is not None:
                batch -= mean_f32
                batch *= inv_std_f32
            return batch, centers, scales

        crops_list = []
        for i in range(n):
            rimg, sc = _top_down_affine(
                input_size, scales_in[i], centers[i], frame
            )
            crops_list.append(rimg)
            scales.append(sc)
        crops = np.stack(crops_list, axis=0)
        batch = np.ascontiguousarray(crops.transpose(0, 3, 1, 2), dtype=np.float32)
        if mean_f32 is not None:
            batch -= mean_f32
            batch *= inv_std_f32
        return batch, centers, scales

    def _run_ort_batch(self, frame, valid_bboxes):
        """Ejecuta inferencia RTMPose en un solo batch ONNX (N, 3, H, W) cuando
        el modelo soporta eje batch dinámico (evita N kernel launches/frame)."""
        sess = self.pose_model.session
        batch, centers, scales = self._preprocess_ort_batch(frame, valid_bboxes)
        if getattr(self, "_ort_io_sess", None) is not sess:
            self._ort_in_name = sess.get_inputs()[0].name
            self._ort_out_names = [o.name for o in sess.get_outputs()]
            self._ort_io_sess = sess
        outputs = sess.run(self._ort_out_names, {self._ort_in_name: batch})
        simcc_x, simcc_y = outputs[0], outputs[1]
        kpts_list, scs_list = [], []
        for i, (center, scale) in enumerate(zip(centers, scales)):
            kpts, scs = self.pose_model.postprocess(
                [simcc_x[i:i + 1], simcc_y[i:i + 1]], center, scale
            )
            kpts_list.append(kpts)
            scs_list.append(scs)
        return np.concatenate(kpts_list, axis=0), np.concatenate(scs_list, axis=0)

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
        if (self._dynamic_batch and len(valid_bboxes) > 1
                and self.backend == "onnxruntime"
                and getattr(self.pose_model, "session", None) is not None):
            try:
                keypoints, scores = self._run_ort_batch(frame, valid_bboxes)
            except Exception as e:
                print(f"⚠ [RTMPose] Batch dinámico no soportado en runtime ({e}); "
                      "usando inferencia 1-a-1.")
                self._dynamic_batch = False
                keypoints, scores = self.pose_model(frame, bboxes_arr)
        else:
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


def draw_pose(frame, keypoints, scores, min_score=0.40,
              kp_color=(60, 220, 230), bone_color=(40, 40, 165),
              bbox_h=None):
    """Dibuja keypoints + skeleton escalados al tamaño de la jugadora.

    Soporta body (17) y wholebody (133): en wholebody añade ambas manos y omite
    la cara. `bbox_h` (alto del bbox en px) escala grosor de hueso y radio de
    keypoint para que jugadoras lejanas no queden cubiertas por puntos grandes.
    """
    wb = len(keypoints) >= 133
    pairs = WB_SKELETON_PAIRS if wb else SKELETON_PAIRS

    # Estimar escala vertical desde el bbox o los keypoints visibles
    if bbox_h is None or bbox_h <= 0:
        vis_y = [float(kp[1]) for kp, sc in zip(keypoints, scores) if sc >= min_score]
        bbox_h = (max(vis_y) - min(vis_y)) if len(vis_y) >= 2 else 150.0

    bone_thick = max(1, min(3, int(round(float(bbox_h) / 110.0))))
    kp_radius = max(1, min(4, int(round(float(bbox_h) / 75.0))))
    hand_radius = max(1, kp_radius - 1)

    for a, b in pairs:
        if scores[a] >= min_score and scores[b] >= min_score:
            pa = (int(round(keypoints[a][0])), int(round(keypoints[a][1])))
            pb = (int(round(keypoints[b][0])), int(round(keypoints[b][1])))
            cv2.line(frame, pa, pb, bone_color, bone_thick, cv2.LINE_AA)

    for i, (kp, sc) in enumerate(zip(keypoints, scores)):
        if wb and i in WB_FACE:        # demasiados puntos de cara para la viz
            continue
        if sc >= min_score:
            r = hand_radius if (wb and (i in WB_LEFT_HAND or i in WB_RIGHT_HAND)) else kp_radius
            cv2.circle(frame, (int(round(kp[0])), int(round(kp[1]))), r,
                       kp_color, -1, cv2.LINE_AA)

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
