"""Adaptadores nativos opcionales de RF-DETR para CLARA. Una instancia por video."""
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from ultralytics.engine.results import Boxes


class _IndexedBoxes(Boxes):
    """Conserva el índice original al separar detecciones fuertes y débiles."""
    def __init__(self, data, orig_shape):
        super().__init__(data, orig_shape)
        self.indices = np.arange(len(self))

    def __getitem__(self, index):
        subset = super().__getitem__(index)
        subset.indices = np.atleast_1d(self.indices[index])
        return subset


def validate_options(pose, person_path, imgsz, yolo_half, yolo_trt, ball, ball_path):
    """Validación antes del preprocesado, sin importar modelos ni descargar pesos."""
    if pose == "rfdetr":
        if imgsz is not None and imgsz not in (576, 888):
            raise ValueError("--pose rfdetr admite --imgsz 576 u 888")
        if yolo_half or yolo_trt:
            raise ValueError("--pose rfdetr usa PyTorch FP32. Quita --yolo-half y --yolo-trt.")
        if ball == "yolo" and not ball_path:
            raise ValueError("--pose rfdetr requiere un detector de balón separado. "
                             "Usa --ball-model o --ball-detector vballnet.")
        if person_path is not None:
            _checkpoint(person_path, "--person-model")
    if ball == "rfdetr":
        _checkpoint(ball_path, "--ball-model")


def _checkpoint(path, flag):
    if not path or Path(path).suffix.lower() != ".pth":
        raise ValueError(f"RF-DETR requiere {flag} con un checkpoint nativo .pth")
    file = Path(path).resolve()
    if not file.is_file():
        raise FileNotFoundError(f"{flag} no encontrado: {file}")
    return str(file)


def _package():
    try:
        import rfdetr
    except ImportError as exc:
        raise ImportError("RF-DETR requiere la imagen de scripts/gcp/validate_rfdetr.sh "
                          "o pip install rfdetr==1.13.2 supervision==0.34.0") from exc
    return rfdetr


def _array(value, shape, field, *, scores=False):
    data = np.asarray(value, dtype=np.float32)
    if (data.shape != shape or not np.isfinite(data).all()
            or (scores and ((data < 0).any() or (data > 1).any()))):
        raise ValueError(f"Salida RF-DETR inválida en {field}, se esperaba {shape}")
    return data


def _boxes(raw, scores, image_shape):
    """RF-DETR ya devuelve xyxy en píxeles del original. Recortar sin reescalar."""
    xyxy = _array(raw, (len(scores), 4), "xyxy").copy()
    height, width = image_shape
    xyxy[:, ::2] = xyxy[:, ::2].clip(0, width)
    xyxy[:, 1::2] = xyxy[:, 1::2].clip(0, height)
    keep = (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
    data = np.column_stack((xyxy, scores, np.zeros_like(scores)))
    return _IndexedBoxes(data[keep], image_shape), keep


class _NativeModel:
    def __init__(self, model, shape, device):
        self.model = model
        self.shape = tuple(shape)
        self.ckpt_path = str(Path(model.model_config.pretrain_weights).resolve(strict=True))
        self.name = type(model).__name__
        self.version = version("rfdetr")
        self.device = str(device)
        print(f"[RF-DETR] {self.name} {self.version} · {self.shape} · "
              f"PyTorch FP32 · {self.device} · {Path(self.ckpt_path).name}")

    def identity(self):
        from run_provenance import sha256_archivo
        return dict(nombre=self.name, version=self.version, backend="pytorch", precision="fp32",
                    input_shape=list(self.shape), checkpoint=Path(self.ckpt_path).name,
                    checkpoint_sha256=sha256_archivo(self.ckpt_path))

    def _forward(self, bgr, threshold):
        return self.model.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                  threshold=threshold, shape=self.shape,
                                  include_source_image=False)

    def warmup(self, frame_shape):
        # No avanzar ByteTrack con el cuadro de calentamiento.
        self._forward(np.zeros(frame_shape, dtype=np.uint8), 0.5)


class RFDetrPose(_NativeModel):
    def __init__(self, weights, size, device):
        options = {} if weights is None else {"pretrain_weights": _checkpoint(weights, "--person-model")}
        model = _package().RFDETRKeypointPreview(device=device, **options)
        super().__init__(model, (size, size), device)

    def start_tracker(self, config):
        from ultralytics.trackers.byte_tracker import BYTETracker

        class IndexedTracker(BYTETracker):
            def init_track(self, results, *args, **kwargs):
                # Versiones anteriores de Ultralytics 8.4 numeran cada subconjunto
                # desde cero. Nunca inferir la correspondencia por cercanía o score.
                detections = super().init_track(results, *args, **kwargs)
                if len(detections) != len(results.indices):
                    raise ValueError("ByteTrack descartó detecciones sin informar índices")
                for detection, index in zip(detections, results.indices):
                    detection.idx = int(index)
                return detections

        if config.get("tracker_type") != "bytetrack":
            raise ValueError("RF-DETR requiere la configuración de ByteTrack de CLARA")
        # build_runtime_tracker_cfg ya convirtió el buffer a frames del video.
        self.tracker = IndexedTracker(args=SimpleNamespace(**config))

    def track_frame(self, bgr, threshold):
        result = self._forward(bgr, threshold)
        n = len(result.xy)
        coords = _array(result.xy, (n, 17, 2), "xy")
        confidence = _array(result.keypoint_confidence, (n, 17), "keypoint_confidence", scores=True)
        scores = _array(result.detection_confidence, (n,), "detection_confidence", scores=True)
        boxes, keep = _boxes(result.data["xyxy"], scores, bgr.shape[:2])
        # Incluso con cero detecciones, avanza la edad de cada track.
        tracks = self.tracker.update(boxes, bgr)
        return _tracked_frame(bgr, tracks, coords[keep], confidence[keep])


def _tracked_frame(bgr, tracks, coords, confidence):
    """ByteTrack devuelve el índice de detección en la última columna, no en el ID."""
    import torch

    rows = np.asarray(tracks, dtype=np.float32)
    if rows.size == 0:
        rows = np.empty((0, 8), dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] != 8 or not np.isfinite(rows).all():
        raise ValueError("Salida incompatible de ByteTrack para RF-DETR")
    idx = rows[:, -1].astype(np.int64)
    if (not np.array_equal(idx, rows[:, -1]) or (idx < 0).any()
            or (idx >= len(coords)).any() or len(np.unique(idx)) != len(idx)):
        raise ValueError("Índice de detección inválido de ByteTrack para RF-DETR")
    data = rows[:, :7].copy()
    data[:, [0, 2]] = data[:, [0, 2]].clip(0, bgr.shape[1])
    data[:, [1, 3]] = data[:, [1, 3]].clip(0, bgr.shape[0])
    return SimpleNamespace(orig_img=bgr, boxes=Boxes(torch.from_numpy(data), bgr.shape[:2]),
                           keypoints=SimpleNamespace(xy=coords[idx], conf=confidence[idx]))


class RFDetrBall(_NativeModel):
    """Solo checkpoints de detección entrenados para una clase de balón."""
    def __init__(self, weights, device):
        checkpoint = _checkpoint(weights, "--ball-model")
        model = _package().from_checkpoint(checkpoint, device=device)
        labels = [s.strip().casefold() for s in model.class_names]
        if (getattr(model.model_config, "segmentation_head", False)
                or getattr(model.model_config, "use_grouppose_keypoints", False)
                or len(labels) != 1 or labels[0] not in {"volleyball", "ball", "balón", "balon"}):
            raise ValueError("--ball-model requiere RF-DETR de detección con una única clase "
                             "volleyball, ball o balón. Rechazado el checkpoint genérico o incompatible.")
        size = model.model_config.resolution
        super().__init__(model, (size, size) if isinstance(size, int) else size, device)

    def detect(self, bgr, threshold):
        result = self._forward(bgr, threshold)
        n = len(result.xyxy)
        scores = _array(result.confidence, (n,), "confidence", scores=True)
        if (_array(result.class_id, (n,), "class_id") != 0).any():
            raise ValueError("RF-DETR balón devolvió clases inesperadas")
        boxes, _ = _boxes(result.xyxy, scores, bgr.shape[:2])
        return boxes.xyxy, boxes.conf.tolist()
