"""YOLO26-pose por cuadros consecutivos (CUDA/TensorRT y Google Cloud TPU static-batch)."""

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.engine.results import Boxes, Results
from ultralytics.models.yolo.pose.predict import PosePredictor
from ultralytics.utils import nms, ops

import accelerator
from accelerator import RuntimeProfile


def warmup_yolo(model, frame_shape, *, is_trt, **kwargs):
    """Prepara el predictor que reutilizará track() en el mismo hilo CUDA."""
    if not str(kwargs.get("device")).startswith("cuda"):
        return False
    if getattr(model, "predictor", None) is not None or not hasattr(model, "predict"):
        return False

    # .to() puede borrar el predictor y conservar los callbacks de track(). En ese
    # caso hasta predict() crearía ByteTrack y avanzaría su contador con el dummy.
    from ultralytics.trackers.track import on_predict_start
    callbacks = getattr(model, "callbacks", {}).get("on_predict_start", ())
    if any(getattr(cb, "func", cb) is on_predict_start for cb in callbacks):
        return False

    dummy = np.zeros(frame_shape, dtype=np.uint8)
    first = dummy
    if not is_trt and kwargs.get("predictor") is SequentialPosePredictor:
        # Verificar la captura de CUDA Graph con dos entradas distintas. En TRT
        # el warmup interno de Ultralytics exige el batch estático del engine (1).
        first = [dummy, np.full_like(dummy, 127)]
    try:
        model.predict(first, **kwargs)
        model.predict(dummy, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize(kwargs["device"])
    except Exception:
        # setup_model puede haber dejado un predictor a medio inicializar.
        model.predictor = None
        raise
    return True


def _prediction(output):
    # En modo predict, Ultralytics descarta los mapas auxiliares de entrenamiento.
    return output[0] if isinstance(output, (tuple, list)) else output


class _SingleFrameGraph:
    """Captura solo el forward estático. El filtrado y ByteTrack son dinámicos."""

    def __init__(self, forward, sample):
        self.image = sample.clone()
        stream = torch.cuda.Stream(device=sample.device)
        current = torch.cuda.current_stream(sample.device)
        stream.wait_stream(current)
        # Algunas versiones del head crean los índices de top-k con torch.arange
        # sin device. Evitar una copia síncrona CPU→GPU dentro de la captura.
        with torch.cuda.stream(stream), torch.device(sample.device):
            for _ in range(3):
                forward(self.image)
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream), torch.device(sample.device):
            self.output = _prediction(forward(self.image))

    def __call__(self, image):
        if self.image.shape != image.shape or self.image.dtype != image.dtype:
            raise ValueError("Cambió el formato de entrada de YOLO durante la corrida")
        self.image.copy_(image)
        self.graph.replay()
        # El siguiente replay reutiliza la misma dirección.
        return self.output.clone()


class SequentialPosePredictor(PosePredictor):
    """Agrupa E/S y callbacks, sin cambiar el batch matemático de la red.

    Una lista de imágenes de un mismo video usa un único tracker en Ultralytics
    (dataset.mode == 'image'). El callback lo actualiza en orden, incluso en
    cuadros vacíos. Cada forward sigue recibiendo exactamente (1, 3, H, W).
    """

    graph = None
    _initialized = False
    _upload = None

    def preprocess(self, im):
        if self.device.type != "cuda":
            return super().preprocess(im)
        # Misma LetterBox de Ultralytics. Transferir BGR contiguo y reordenar
        # canales en CUDA evita la transposición con strides negativos en CPU.
        resized = self.pre_transform(im)
        shape = (len(resized), *resized[0].shape)
        if self._upload is None or self._upload.shape != shape:
            self._upload = torch.empty(shape, dtype=torch.uint8, device="cpu", pin_memory=True)
        # El mismo hilo completa el postprocesado en CPU antes de reutilizar
        # esta memoria para el grupo siguiente.
        np.stack(resized, out=self._upload.numpy())
        bgr = self._upload.to(self.device, non_blocking=True)
        x = bgr.permute(0, 3, 1, 2).flip(1).contiguous()
        x = x.half() if self.model.fp16 else x.float()
        x.div_(255)
        if not self._initialized:
            for i, frame in enumerate(im[:2]):
                reference = super().preprocess([frame])
                if x.dtype != reference.dtype or not torch.equal(x[i:i + 1], reference):
                    raise RuntimeError("La entrada de YOLO difiere del preprocesado original")
        return x

    def inference(self, im, *args, **kwargs):
        if not getattr(self.model, "end2end", False):
            raise ValueError("--yolo-group-size requiere un modelo YOLO-pose end-to-end")
        # El warmup en modo predict ocurre antes de registrar ByteTrack.
        if self.dataset.mode == "stream" or (
            self.args.mode != "predict" and len(getattr(self, "trackers", ())) != 1
        ):
            raise RuntimeError("Se requiere un único ByteTrack para todo el video")
        forward = super().inference
        frames = im.split(1)
        is_pt = getattr(self.model, "format", "pt") == "pt"
        if not is_pt:
            # En backends compilados (ej. TensorRT .engine), el tensor de salida es un
            # buffer estático reutilizado por ejecución: clonar cada salida antes de la siguiente.
            self._initialized = True
            return torch.cat([_prediction(forward(x, *args, **kwargs)).clone() for x in frames])
        if not self._initialized:
            self._initialized = True
            if im.is_cuda:
                # CLARA espera a que acabe esta primera llamada antes de lanzar
                # VballNet u otros trabajos CUDA en paralelo con la captura.
                try:
                    graph = _SingleFrameGraph(forward, frames[0])
                    for x in frames[:2]:
                        ref = _prediction(forward(x))
                        replay = graph(x)
                        if ref.dtype != replay.dtype or not torch.equal(ref, replay):
                            raise RuntimeError("la salida capturada difiere del forward original")
                    self.graph = graph
                    print("[YOLO] CUDA Graph activo y verificado, batch de red = 1")
                except RuntimeError as exc:
                    print(f"⚠ [YOLO] CUDA Graph no disponible ({exc}). Se conserva el forward original.")
        if self.graph is not None:
            return torch.cat([self.graph(x) for x in frames])
        return torch.cat([_prediction(forward(x, *args, **kwargs)) for x in frames])

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        results = super().postprocess(preds, img, orig_imgs, **kwargs)
        # ByteTrack reside en CPU. Mover las poses completas antes de indexar
        # evita enviar los índices a CUDA y volver a leer xy y conf por separado.
        return [result.cpu() for result in results] if img.is_cuda else results


# =============================================================================
#  TPU Static-Shape Batched YOLO26x-pose Adapter (TorchTPU / PyTorch-XLA)
# =============================================================================

def compute_static_letterbox_hw(
    frame_hw: tuple[int, int],
    imgsz: int,
    stride: int = 32,
) -> tuple[int, int]:
    """Calcula la forma espacial fija `(H_net, W_net)` alineada a múltiplo de `stride`.

    Ejemplo: video 1080x1920 con `imgsz=1280, stride=32` -> escala 2/3 -> (720, 1280)
    -> redondeado hacia arriba a múltiplo de 32 -> `(736, 1280)`.
    Mantiene la forma 100% constante durante todo el video (cero recompilaciones XLA).
    """
    h0, w0 = int(frame_hw[0]), int(frame_hw[1])
    if h0 <= 0 or w0 <= 0:
        raise ValueError(f"frame_hw inválido: {frame_hw!r}")
    target = max(int(stride), int(imgsz))
    st = max(1, int(stride))
    scale = float(target) / float(max(h0, w0))
    new_h = max(st, int(math.ceil(round(h0 * scale) / st) * st))
    new_w = max(st, int(math.ceil(round(w0 * scale) / st) * st))
    return (new_h, new_w)


class _IndexedBoxes(Boxes):
    """Conserva el índice de detección original al dividir cajas altas/bajas en ByteTrack."""

    def __init__(self, data, orig_shape):
        arr = data.detach().cpu().numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
        super().__init__(arr, orig_shape)
        self.indices = np.arange(len(self), dtype=np.int64)

    def __getitem__(self, index):
        subset = super().__getitem__(index)
        idx_np = index.detach().cpu().numpy() if isinstance(index, torch.Tensor) else index
        subset.indices = np.atleast_1d(self.indices[idx_np])
        return subset


def configure_reid_encoder_device(encoder, reid_device) -> bool:
    """Fija el dispositivo CUDA del encoder ReID de Deep OC-SORT (p.ej. `cuda:1` en g2-standard-24).

    Ultralytics `build_encoder()` inicializa `ReID(model)` sin pasar `device`, dejando
    `yolo26x-cls.pt` en `cuda:0` en competencia con YOLO26x-Pose. En máquinas multi-GPU
    (como `g2-standard-24`), esta función reubica el encoder en `reid_device` (`cuda:1`)
    sin alterar un solo peso ni cálculo matemático.
    """
    if encoder is None or reid_device is None:
        return False
    dev_str = str(reid_device).strip()
    if not dev_str:
        return False
    try:
        target_dev = torch.device(dev_str)
    except Exception:
        return False

    current_dev = getattr(encoder, "device", None)
    if current_dev is not None and str(current_dev) == str(target_dev):
        return False

    if getattr(encoder, "is_pt", False) and hasattr(encoder, "model"):
        model_obj = encoder.model
        inner = getattr(model_obj, "model", None)
        layers = getattr(inner, "model", None) if inner is not None else None
        if callable(model_obj) and layers is not None and len(layers) >= 2:
            encoder.device = target_dev
            embed_idx = [len(layers) - 2]
            dummy_crop = np.zeros((32, 32, 3), dtype=np.uint8)
            if target_dev.type == "cuda" and torch.cuda.is_available():
                with torch.cuda.device(target_dev):
                    model_obj(
                        dummy_crop, embed=embed_idx, device=str(target_dev),
                        verbose=False, save=False,
                    )
            else:
                model_obj(
                    dummy_crop, embed=embed_idx, device=str(target_dev),
                    verbose=False, save=False,
                )
            return True

    # Backend AutoBackend (.onnx/.engine) o stub de pruebas
    if hasattr(encoder, "device"):
        encoder.device = target_dev
        backend_mod = getattr(encoder, "model", None)
        to_fn = getattr(backend_mod, "to", None)
        if callable(to_fn):
            try:
                to_fn(target_dev)
            except Exception:
                pass
        return True
    return False


def route_ultralytics_tracker_reid_device(model, reid_device) -> bool:
    """Instala un callback idempotente en modelos Ultralytics `YOLO` para enrutar el
    encoder ReID de Deep OC-SORT a `reid_device` (`cuda:1`) justo tras `on_predict_start`."""
    if model is None or reid_device is None or not hasattr(model, "add_callback"):
        return False
    dev_str = str(reid_device).strip()
    if not dev_str:
        return False
    done = {"applied": False}

    def _on_start_route_reid(predictor):
        if done["applied"]:
            return
        trackers = getattr(predictor, "trackers", ()) or ()
        for trk in trackers:
            enc = getattr(trk, "encoder", None)
            if enc is not None:
                configure_reid_encoder_device(enc, dev_str)
                done["applied"] = True

    model.add_callback("on_predict_start", _on_start_route_reid)
    return True


def _build_indexed_tracker(tracker_cfg: dict, *, reid_device=None):
    """Instancia BYTETracker o DeepOCSORT preservando correspondencia exacta 1:1 caja <-> pose COCO-17.

    En `DeepOCSORT`:
      1. Si `use_byte` es False (perfil CLARA), omite el forward redundante de ReID sobre
         detecciones de baja confianza (`results_low`) que `_second_association` descarta
         sin usar (100% equivalente matemáticamente, 0 pérdida de calidad).
      2. Si `reid_device` se indica (p.ej. `cuda:1` en `g2-standard-24`), ubica el encoder
         ReID (`yolo26x-cls.pt`) en esa GPU para aislar GPU 0 al 100% para YOLO26x-Pose.
    """
    cfg = dict(tracker_cfg or {})
    tracker_type = str(cfg.get("tracker_type", "bytetrack") or "bytetrack").strip().lower()

    if tracker_type == "deepocsort":
        try:
            from ultralytics.trackers.deep_oc_sort import DeepOCSORT
        except ImportError as exc:
            raise RuntimeError(
                "Deep OC-SORT no disponible en esta versión de ultralytics "
                "(requiere ultralytics>=8.4.254)."
            ) from exc

        class IndexedDeepOCSORT(DeepOCSORT):
            def _split_detections(self, results):
                results_high, results_low, mask_high, mask_low = super()._split_detections(results)
                if not getattr(self, "use_byte", False) and len(results_low) > 0:
                    empty_mask = np.zeros(len(mask_low), dtype=bool)
                    return results_high, results[empty_mask], mask_high, empty_mask
                return results_high, results_low, mask_high, mask_low

            def init_track(self, results, *args, **kwargs):
                detections = super().init_track(results, *args, **kwargs)
                indices = getattr(results, "indices", None)
                if indices is not None:
                    if len(detections) != len(indices):
                        raise ValueError("Deep OC-SORT descartó detecciones sin informar índices")
                    for detection, idx_val in zip(detections, indices):
                        detection.idx = int(idx_val)
                return detections

        cfg.setdefault("track_high_thresh", 0.20)
        cfg.setdefault("track_low_thresh", 0.10)
        cfg.setdefault("new_track_thresh", 0.50)
        cfg.setdefault("track_buffer", 30)
        cfg.setdefault("match_thresh", 0.72)
        cfg.setdefault("fuse_score", True)
        cfg.setdefault("delta_t", 3)
        cfg.setdefault("inertia", 0.22)
        cfg.setdefault("use_byte", False)
        cfg.setdefault("gmc_method", "none")
        cfg.setdefault("with_reid", True)
        cfg.setdefault("proximity_thresh", 0.45)
        cfg.setdefault("appearance_thresh", 0.93)
        cfg.setdefault("alpha_fixed_emb", 0.95)
        if reid_device is not None and torch.cuda.is_available():
            try:
                _reid_dev = torch.device(str(reid_device))
            except Exception:
                _reid_dev = None
        else:
            _reid_dev = None
        if _reid_dev is not None and _reid_dev.type == "cuda":
            with torch.cuda.device(_reid_dev):
                tracker = IndexedDeepOCSORT(args=SimpleNamespace(**cfg))
        else:
            tracker = IndexedDeepOCSORT(args=SimpleNamespace(**cfg))
        if reid_device is not None and getattr(tracker, "encoder", None) is not None:
            configure_reid_encoder_device(tracker.encoder, reid_device)
        return tracker

    if tracker_type != "bytetrack":
        raise ValueError(
            f"Adaptador de pose soporta 'bytetrack' o 'deepocsort'; recibido tracker_type={tracker_type!r}."
        )

    from ultralytics.trackers.byte_tracker import BYTETracker

    class IndexedByteTracker(BYTETracker):
        def init_track(self, results, *args, **kwargs):
            detections = super().init_track(results, *args, **kwargs)
            indices = getattr(results, "indices", None)
            if indices is not None:
                if len(detections) != len(indices):
                    raise ValueError("ByteTrack descartó detecciones sin informar índices")
                for detection, idx_val in zip(detections, indices):
                    detection.idx = int(idx_val)
            return detections

    cfg.setdefault("tracker_type", "bytetrack")
    cfg.setdefault("track_high_thresh", 0.25)
    cfg.setdefault("track_low_thresh", 0.1)
    cfg.setdefault("new_track_thresh", 0.25)
    cfg.setdefault("track_buffer", 30)
    cfg.setdefault("match_thresh", 0.8)
    cfg.setdefault("fuse_score", True)
    return IndexedByteTracker(args=SimpleNamespace(**cfg))


def _available_dynamo_backends() -> set[str]:
    try:
        dynamo = getattr(torch, "_dynamo", None)
        list_fn = getattr(dynamo, "list_backends", None)
        if callable(list_fn):
            return {str(b).lower() for b in list_fn(exclude_tags=())}
    except TypeError:
        try:
            return {str(b).lower() for b in torch._dynamo.list_backends()}
        except Exception:
            return set()
    except Exception:
        return set()
    return set()


def compute_letterbox_geometry(
    orig_hw: tuple[int, int],
    net_hw: tuple[int, int],
) -> dict[str, float | int]:
    """Geometría exacta de Ultralytics `LetterBox(auto=False)` + `scale_boxes`/`scale_coords`."""
    h0, w0 = int(orig_hw[0]), int(orig_hw[1])
    hn, wn = int(net_hw[0]), int(net_hw[1])
    gain = min(float(hn) / float(h0), float(wn) / float(w0))
    unpad_h = max(1, int(round(h0 * gain)))
    unpad_w = max(1, int(round(w0 * gain)))
    dh = (hn - unpad_h) / 2.0
    dw = (wn - unpad_w) / 2.0
    pad_top = int(round(dh - 0.1))
    pad_bottom = hn - unpad_h - pad_top
    pad_left = int(round(dw - 0.1))
    pad_right = wn - unpad_w - pad_left
    # Ultralytics scale_boxes / scale_coords usa round((net - orig * gain)/2 - 0.1)
    unscale_pad_x = float(round((wn - w0 * gain) / 2.0 - 0.1))
    unscale_pad_y = float(round((hn - h0 * gain) / 2.0 - 0.1))
    return {
        "orig_h": h0,
        "orig_w": w0,
        "net_h": hn,
        "net_w": wn,
        "gain": gain,
        "unpad_h": unpad_h,
        "unpad_w": unpad_w,
        "pad_left": pad_left,
        "pad_right": pad_right,
        "pad_top": pad_top,
        "pad_bottom": pad_bottom,
        "unscale_pad_x": unscale_pad_x,
        "unscale_pad_y": unscale_pad_y,
    }


class _TPUStaticForwardWrapper(torch.nn.Module):
    """Grafo estático fusionado en TPU: preprocesado LetterBox + YOLO26x-pose + reescalado.

    Ejecuta dentro del chip TPU (en un único ejecutable XLA HLO sin formas dinámicas):
      1. Conversión vectorizada `BGR uint8 [B, H0, W0, 3]` -> `RGB bf16/fp32 [B, 3, H0, W0]` en [0, 1].
      2. Resize bilinear `F.interpolate` + `F.pad(114/255)` a forma fija `[B, 3, H_net, W_net]`.
      3. Forward pass estático de `yolo26x-pose` descartando mapas auxiliares (`DCE`).
      4. Reescalado vectorizado de cajas y 17 keypoints COCO de `(H_net, W_net)` a `(H0, W0)`
         en modelos `end2end`, liberando a la CPU del host de `cv2.resize` y `scale_coords`.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        *,
        dtype: torch.dtype,
        end2end: bool,
        num_keypoints: int,
    ):
        super().__init__()
        self.module = module
        self.dtype = dtype
        self.end2end = bool(end2end)
        self.num_keypoints = int(num_keypoints)
        self._geom: dict[str, float | int] | None = None

    def bind_geometry(self, orig_hw: tuple[int, int], net_hw: tuple[int, int]) -> None:
        self._geom = compute_letterbox_geometry(orig_hw, net_hw)

    def _unscale_end2end_predictions(self, y: torch.Tensor) -> torch.Tensor:
        if (
            not self.end2end
            or self._geom is None
            or y.ndim != 3
            or y.shape[-1] < 6
        ):
            return y
        g = self._geom
        inv_gain = 1.0 / float(g["gain"])
        pad_x = float(g["unscale_pad_x"])
        pad_y = float(g["unscale_pad_y"])
        w0 = float(g["orig_w"])
        h0 = float(g["orig_h"])

        yf = y.to(dtype=torch.float32)
        x1 = ((yf[..., 0:1] - pad_x) * inv_gain).clamp(0.0, w0)
        y1 = ((yf[..., 1:2] - pad_y) * inv_gain).clamp(0.0, h0)
        x2 = ((yf[..., 2:3] - pad_x) * inv_gain).clamp(0.0, w0)
        y2 = ((yf[..., 3:4] - pad_y) * inv_gain).clamp(0.0, h0)
        meta = yf[..., 4:6]

        kpt_cols = self.num_keypoints * 3
        if yf.shape[-1] >= 6 + kpt_cols and self.num_keypoints > 0:
            raw_k = yf[..., 6:6 + kpt_cols].reshape(yf.shape[0], yf.shape[1], self.num_keypoints, 3)
            kx = ((raw_k[..., 0:1] - pad_x) * inv_gain).clamp(0.0, w0)
            ky = ((raw_k[..., 1:2] - pad_y) * inv_gain).clamp(0.0, h0)
            kc = raw_k[..., 2:3]
            vis_mask = ((raw_k[..., 0:1] != 0.0) | (raw_k[..., 1:2] != 0.0)).to(dtype=torch.float32)
            scaled_k = torch.cat([kx * vis_mask, ky * vis_mask, kc], dim=-1).reshape(
                yf.shape[0], yf.shape[1], kpt_cols
            )
            tail = yf[..., 6 + kpt_cols:]
            return torch.cat([x1, y1, x2, y2, meta, scaled_k, tail], dim=-1)

        return torch.cat([x1, y1, x2, y2, meta, yf[..., 6:]], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Si recibe frames crudos BGR uint8 [B, H0, W0, 3], ejecuta LetterBox en TPU
        if x.dtype == torch.uint8 and x.ndim == 4 and x.shape[-1] == 3 and self._geom is not None:
            g = self._geom
            t = x.permute(0, 3, 1, 2).flip(1).to(dtype=self.dtype) * (1.0 / 255.0)
            uh, uw = int(g["unpad_h"]), int(g["unpad_w"])
            if (t.shape[2], t.shape[3]) != (uh, uw):
                t = torch.nn.functional.interpolate(
                    t, size=(uh, uw), mode="bilinear", align_corners=False
                )
            pl, pr, pt, pb = (
                int(g["pad_left"]),
                int(g["pad_right"]),
                int(g["pad_top"]),
                int(g["pad_bottom"]),
            )
            if (pl, pr, pt, pb) != (0, 0, 0, 0):
                t = torch.nn.functional.pad(
                    t, (pl, pr, pt, pb), mode="constant", value=114.0 / 255.0
                )
            out = _prediction(self.module(t))
            return self._unscale_end2end_predictions(out)

        # Fallback: tensor ya preprocesado [B, 3, H_net, W_net]
        return _prediction(self.module(x))


class TPUYoloPoseAdapter:
    """Adaptador de inferencia por lotes de forma estática `[B, 3, H, W]` para `yolo26x-pose` en TPU.

    Responsabilidades:
      - **TPU (`bf16` nativo o `fp32`)**: ejecuta únicamente el forward pass estático
        de `yolo26x-pose` con forma fija `[B, 3, H_net, W_net]` (rellenando con ceros
        el lote final `< B` para evitar recompilaciones de XLA) y transfiere el tensor
        de salida compacto a CPU una sola vez por lote tras `sync_device`.
      - **CPU**: rebanado a los `n` cuadros válidos, umbral/NMS, reescalado de cajas y
        17 keypoints COCO al frame original, y asociación secuencial cuadro a cuadro en
        `BYTETracker` preservando índices exactos para pose y cosecha OCR.
    """

    def __init__(
        self,
        weights_path: str | Path,
        runtime_profile: RuntimeProfile,
        *,
        imgsz: int = 1280,
        classes: list[int] | None = None,
        iou: float = 0.7,
        max_det: int = 300,
        tpu_compile: bool = True,
        xla_cache_dir: str | Path | None = None,
        yolo_cls=None,
    ):
        if yolo_cls is None:
            from ultralytics import YOLO
            yolo_ctor = YOLO
        else:
            yolo_ctor = yolo_cls

        self.weights_path = str(weights_path)
        self.ckpt_path = str(weights_path)
        self.runtime_profile = runtime_profile
        self.device = runtime_profile.torch_device
        self.batch_size = max(1, int(runtime_profile.yolo_batch_size))
        self.imgsz = int(imgsz)
        self.classes = list(classes) if classes is not None else [0]
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.dtype = (
            torch.bfloat16 if runtime_profile.precision == "bf16" else torch.float32
        )

        yolo_container = yolo_ctor(self.weights_path)
        task = str(getattr(yolo_container, "task", None) or "pose").lower()
        if task != "pose":
            raise ValueError(
                f"TPUYoloPoseAdapter requiere un modelo YOLO-pose (task='pose'), "
                f"pero '{weights_path}' reporta task={task!r}."
            )
        self.task = "pose"

        raw_mod = getattr(yolo_container, "model", None)
        if raw_mod is None or not isinstance(raw_mod, torch.nn.Module):
            raise ValueError(
                f"El contenedor YOLO para '{weights_path}' no expone un torch.nn.Module válido."
            )

        fuse_fn = getattr(raw_mod, "fuse", None)
        if callable(fuse_fn):
            try:
                fused = fuse_fn(verbose=False)
                if isinstance(fused, torch.nn.Module):
                    raw_mod = fused
            except TypeError:
                try:
                    fused = fuse_fn()
                    if isinstance(fused, torch.nn.Module):
                        raw_mod = fused
                except Exception:
                    pass
            except Exception:
                pass

        raw_mod.eval()
        for param in raw_mod.parameters():
            param.requires_grad_(False)

        self.names = dict(
            getattr(raw_mod, "names", None)
            or getattr(yolo_container, "names", None)
            or {0: "person"}
        )
        kpt_shape = getattr(raw_mod, "kpt_shape", None)
        if kpt_shape is None:
            model_seq = getattr(raw_mod, "model", None)
            if model_seq is not None and len(model_seq) > 0:
                kpt_shape = getattr(model_seq[-1], "kpt_shape", None)
        self.kpt_shape = tuple(kpt_shape) if kpt_shape is not None else (17, 3)
        self.end2end = bool(getattr(raw_mod, "end2end", False))

        # En modelos single-class (nc=1, 'person'), activar agnostic_nms en el head
        # evita `torch.arange(batch_size)` en CPU dentro de `Detect.get_topk_index`.
        model_seq = getattr(raw_mod, "model", None)
        if model_seq is not None and len(model_seq) > 0:
            head = model_seq[-1]
            if getattr(head, "nc", None) == 1 and hasattr(head, "agnostic_nms"):
                head.agnostic_nms = True
            if not self.end2end and getattr(head, "end2end", False):
                self.end2end = True

        raw_stride = getattr(raw_mod, "stride", 32)
        if isinstance(raw_stride, torch.Tensor):
            max_st = int(raw_stride.max().item())
        elif isinstance(raw_stride, (list, tuple)):
            max_st = int(max(raw_stride))
        else:
            max_st = int(raw_stride or 32)
        self.max_stride = max(32, max_st)

        self.xla_cache_dir = accelerator.configure_tpu_persistent_cache(
            runtime_profile, xla_cache_dir
        )
        raw_mod = raw_mod.to(device=self.device, dtype=self.dtype)
        self.raw_module = raw_mod
        self._eager_forward = _TPUStaticForwardWrapper(
            raw_mod,
            dtype=self.dtype,
            end2end=self.end2end,
            num_keypoints=int(self.kpt_shape[0]),
        )
        self._forward_fn = self._eager_forward
        self.compiled = False
        self.compile_backend = None

        if tpu_compile and callable(getattr(torch, "compile", None)):
            known_backends = _available_dynamo_backends()
            if runtime_profile.tpu_runtime == "torch_xla":
                preferred_backends = ("openxla",) if (not known_backends or "openxla" in known_backends) else ()
            else:
                preferred_backends = (None, "openxla") if (not known_backends or "openxla" in known_backends) else (None,)
            for backend_name in preferred_backends:
                try:
                    if backend_name is None:
                        self._forward_fn = torch.compile(self._eager_forward)
                        self.compile_backend = "torchtpu_default"
                    else:
                        self._forward_fn = torch.compile(
                            self._eager_forward, backend=backend_name
                        )
                        self.compile_backend = backend_name
                    self.compiled = True
                    break
                except Exception:
                    self._forward_fn = self._eager_forward
                    self.compiled = False
                    self.compile_backend = None

        self.tracker = None
        self.predictor = None
        self.orig_hw: tuple[int, int] | None = None
        self.static_hw: tuple[int, int] | None = None
        self._letterbox: LetterBox | None = None
        self._host_raw_bgr: np.ndarray | None = None
        self._host_batch_bgr: np.ndarray | None = None
        self.tpu_preprocess_offloaded = True
        self.warmed_up = False
        self.forward_calls = 0
        self.last_forward_shape: tuple[int, int, int, int] | None = None
        self._frame_seq = 0

    def start_tracker(self, tracker_cfg: dict) -> None:
        """Inicializa el tracker persistente en CPU (`BYTETracker` o `DeepOCSORT`) para toda la corrida."""
        self.tracker = _build_indexed_tracker(tracker_cfg)
        self.predictor = SimpleNamespace(
            trackers=[self.tracker],
            device=self.device,
            model=SimpleNamespace(fp16=False),
            graph=None,
        )
        self._frame_seq = 0

    def _ensure_static_buffers(self, frame_hw: tuple[int, int]) -> tuple[int, int]:
        h0, w0 = int(frame_hw[0]), int(frame_hw[1])
        if self.static_hw is None:
            self.orig_hw = (h0, w0)
            self.static_hw = compute_static_letterbox_hw(
                (h0, w0), self.imgsz, stride=self.max_stride
            )
            self._eager_forward.bind_geometry(self.orig_hw, self.static_hw)
            self._letterbox = LetterBox(
                self.static_hw,
                auto=False,
                stride=self.max_stride,
            )
            self._host_raw_bgr = np.zeros(
                (self.batch_size, h0, w0, 3),
                dtype=np.uint8,
            )
            self._host_batch_bgr = np.zeros(
                (self.batch_size, self.static_hw[0], self.static_hw[1], 3),
                dtype=np.uint8,
            )
        return self.static_hw

    def _execute_static_forward(self, batch_tensor: torch.Tensor) -> tuple[torch.Tensor, bool]:
        assert self.static_hw is not None and self.orig_hw is not None
        expected_nchw = (self.batch_size, 3, self.static_hw[0], self.static_hw[1])
        expected_raw = (self.batch_size, self.orig_hw[0], self.orig_hw[1], 3)
        is_raw_tpu_offload = (
            batch_tensor.dtype == torch.uint8 and tuple(batch_tensor.shape) == expected_raw
        )
        if not is_raw_tpu_offload and tuple(batch_tensor.shape) != expected_nchw:
            raise RuntimeError(
                f"Invariante de forma estática TPU violada: recibido {tuple(batch_tensor.shape)}, "
                f"esperado {expected_raw} (uint8) o {expected_nchw}."
            )
        with torch.no_grad():
            if self.compiled:
                try:
                    out = self._forward_fn(batch_tensor)
                except Exception as comp_exec_err:
                    print(
                        f"⚠ [TPU YOLO] Falló ejecución compilada ({comp_exec_err}); "
                        "cayendo a grafo XLA directo sin recompilar."
                    )
                    self._forward_fn = self._eager_forward
                    self.compiled = False
                    self.compile_backend = None
                    out = self._forward_fn(batch_tensor)
            else:
                out = self._forward_fn(batch_tensor)
            out = _prediction(out)
            accelerator.sync_device(self.runtime_profile)
            preds_cpu = out.detach().to(device="cpu", dtype=torch.float32)
        self.forward_calls += 1
        self.last_forward_shape = expected_nchw
        coords_scaled_on_tpu = bool(is_raw_tpu_offload and self.end2end)
        return preds_cpu, coords_scaled_on_tpu

    def warmup(self, frame_shape: tuple[int, int, int]) -> bool:
        """Pre-compila el grafo fusionado TPU (LetterBox + YOLO26x-pose + Unscale) UNA sola vez."""
        self._ensure_static_buffers((frame_shape[0], frame_shape[1]))
        assert self.orig_hw is not None
        dummy_raw = torch.zeros(
            (self.batch_size, self.orig_hw[0], self.orig_hw[1], 3),
            dtype=torch.uint8,
            device=self.device,
        )
        saved_calls = self.forward_calls
        _ = self._execute_static_forward(dummy_raw)
        self.forward_calls = saved_calls
        self.warmed_up = True
        return True

    def _preprocess_chunk_fixed_shape(self, chunk: list[np.ndarray]) -> torch.Tensor:
        n = len(chunk)
        if not (1 <= n <= self.batch_size):
            raise ValueError(f"Tamaño de sub-lote inválido: {n} (B={self.batch_size})")
        self._ensure_static_buffers(chunk[0].shape[:2])
        assert self.orig_hw is not None

        # Ruta rápida descargada a TPU: copia uint8 cruda [B, H0, W0, 3] sin cv2.resize en CPU
        if self.tpu_preprocess_offloaded and all(
            f.shape[:2] == self.orig_hw and f.dtype == np.uint8 for f in chunk
        ):
            assert self._host_raw_bgr is not None
            for idx, frame in enumerate(chunk):
                self._host_raw_bgr[idx] = frame
            if n < self.batch_size:
                self._host_raw_bgr[n:] = 0
            return torch.from_numpy(self._host_raw_bgr).to(device=self.device, non_blocking=True)

        # Fallback seguro si algún cuadro tuviese resolución heterogénea
        assert self._host_batch_bgr is not None and self._letterbox is not None
        for idx, frame in enumerate(chunk):
            self._host_batch_bgr[idx] = self._letterbox(image=frame)
        if n < self.batch_size:
            self._host_batch_bgr[n:] = 0
        host_t = torch.from_numpy(self._host_batch_bgr).permute(0, 3, 1, 2).flip(1).contiguous()
        return host_t.to(device=self.device, dtype=self.dtype) * (1.0 / 255.0)

    def _postprocess_and_track_chunk(
        self,
        valid_preds_cpu: torch.Tensor,
        chunk: list[np.ndarray],
        conf: float,
        *,
        coords_scaled_on_tpu: bool = False,
    ) -> list[Results]:
        assert self.static_hw is not None
        nms_list = nms.non_max_suppression(
            valid_preds_cpu,
            conf_thres=float(conf),
            iou_thres=self.iou,
            classes=self.classes,
            agnostic=(len(self.names) == 1),
            max_det=self.max_det,
            nc=len(self.names),
            end2end=self.end2end,
        )

        out_results: list[Results] = []
        num_kpt_vals = int(self.kpt_shape[0] * self.kpt_shape[1])

        for pred, orig_img in zip(nms_list, chunk):
            frame_id = self._frame_seq
            self._frame_seq += 1

            if pred is None or len(pred) == 0:
                empty_boxes = torch.zeros((0, 6), dtype=torch.float32)
                empty_kpts = torch.zeros((0, *self.kpt_shape), dtype=torch.float32)
                res = Results(
                    orig_img,
                    path=f"frame_{frame_id:08d}.jpg",
                    names=self.names,
                    boxes=empty_boxes,
                    keypoints=empty_kpts,
                )
                if self.tracker is not None:
                    self.tracker.update(_IndexedBoxes(empty_boxes, orig_img.shape[:2]), orig_img)
                out_results.append(res)
                continue

            pred = pred.clone()
            if not coords_scaled_on_tpu:
                pred[:, :4] = ops.scale_boxes(self.static_hw, pred[:, :4], orig_img.shape)
            boxes_6 = pred[:, :6]

            if pred.shape[1] >= 6 + num_kpt_vals:
                raw_kpts = pred[:, 6:6 + num_kpt_vals].view(len(pred), *self.kpt_shape)
                scaled_kpts = (
                    raw_kpts.clone()
                    if coords_scaled_on_tpu
                    else ops.scale_coords(self.static_hw, raw_kpts.clone(), orig_img.shape)
                )
            else:
                scaled_kpts = torch.zeros((len(pred), *self.kpt_shape), dtype=torch.float32)

            res = Results(
                orig_img,
                path=f"frame_{frame_id:08d}.jpg",
                names=self.names,
                boxes=boxes_6,
                keypoints=scaled_kpts,
            )

            if self.tracker is not None:
                indexed_boxes = _IndexedBoxes(boxes_6, orig_img.shape[:2])
                tracks = self.tracker.update(indexed_boxes, orig_img)
                if len(tracks) > 0:
                    tracks_arr = np.asarray(tracks, dtype=np.float32)
                    keep_idx = tracks_arr[:, -1].astype(np.int64)
                    res = res[keep_idx]
                    res.update(boxes=torch.as_tensor(tracks_arr[:, :-1], dtype=torch.float32))

            out_results.append(res)

        return out_results

    def track_batch(self, frames: list[np.ndarray], conf: float) -> list[Results]:
        """Procesa `frames` en lotes estáticos de tamaño `B` en TPU y asocia tracks en CPU.

        Si `len(frames) < B` (p.ej. lote final de 3 cuadros con `B=8`), rellena la
        entrada a `[B, 3, H_net, W_net]`, ejecuta el forward sin recompilación y
        rebana la salida exactamente a `len(frames)` resultados en el mismo orden.
        Si `len(frames) > B`, divide internamente en bloques de `B`.
        """
        if not frames:
            return []

        all_results: list[Results] = []
        for start in range(0, len(frames), self.batch_size):
            chunk = list(frames[start:start + self.batch_size])
            n_valid = len(chunk)
            batch_tensor = self._preprocess_chunk_fixed_shape(chunk)
            preds_cpu_full, coords_scaled = self._execute_static_forward(batch_tensor)
            valid_preds_cpu = preds_cpu_full[:n_valid]
            chunk_results = self._postprocess_and_track_chunk(
                valid_preds_cpu,
                chunk,
                conf,
                coords_scaled_on_tpu=coords_scaled,
            )
            all_results.extend(chunk_results)

        return all_results


# =============================================================================
#  NVIDIA CUDA / TensorRT Static-Batch Direct Pose Adapter (GPU 0 + CPU/GPU 1)
# =============================================================================

class CudaBatchedYoloPoseAdapter:
    """Adaptador directo CUDA/TensorRT de forma estática `[B, 3, H_net, W_net]` para `yolo26x-pose`.

    Diseñado para exprimir NVIDIA L4 (1x L4 en `g2-standard-8` o GPU 0 dedicada en `g2-standard-24`)
    sin sacrificar ni un píxel de resolución por jugadora ni saltar un solo frame:
      - **Preprocesado exacto**: aplica el mismo `LetterBox(auto=False)` de Ultralytics en paralelo
        en CPU directamente sobre un buffer pinned (`pin_memory=True`) -> transferencia H2D
        asíncrona (`non_blocking=True`) -> BGR->RGB + FP16 `/255` en GPU 0 (0.0 deriva de píxel).
      - **Forma rectangular estática opcional**: en 1080p 16:9 usa `(736, 1280)` en vez de
        `(1280, 1280)` (-42.5% FLOPs manteniendo exactamente la misma escala `2/3` por jugadora).
      - **Batching estático real en GPU (`B=1..16`)**: elimina el overhead de `YOLO.track()`
        (`get_cfg()`, `setup_source()`, 6x `torch.cuda.synchronize()` de `ops.Profile`), rellena
        con ceros el lote final `< B` y rebana `[:n_valid]` sin omitir jamás ningún cuadro.
      - **Desacoplo GPU 0 <-> CPU/GPU 1**: `forward_chunk()` ejecuta el forward en GPU 0 y copia
        solo el tensor compacto de predicciones a CPU (liberando el buffer estático de TensorRT
        para el lote `k+1`); `finish_track_chunk()` corre NMS, reescalado exacto y asociación
        cronológica estricta `0, 1, ..., N-1` en el hilo CPU dedicado (con ReID Deep OC-SORT
        aislado en GPU 1 cuando hay 2+ GPUs).
    """

    def __init__(
        self,
        model_source,
        *,
        device="cuda:0",
        batch_size: int = 4,
        imgsz: int = 1280,
        static_hw: tuple[int, int] | None = None,
        rect: bool = True,
        fp16: bool = True,
        classes: list[int] | None = None,
        iou: float = 0.7,
        max_det: int = 300,
        reid_device=None,
        backend_cls=None,
    ):
        self.device = torch.device(device)
        self.reid_device = None if reid_device is None else str(reid_device)
        self.batch_size = max(1, int(batch_size))
        self.imgsz = int(imgsz)
        self.rect = bool(rect)
        self.classes = list(classes) if classes is not None else [0]
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.task = "pose"

        # Resolver peso o nn.Module ya cargado (evita doble carga de .pt desde disco)
        ckpt_path = getattr(model_source, "ckpt_path", None)
        if ckpt_path is not None:
            self.ckpt_path = str(ckpt_path)
            raw_inner = getattr(model_source, "model", None)
            if isinstance(raw_inner, torch.nn.Module) and not str(ckpt_path).lower().endswith(".engine"):
                backend_input = raw_inner
            else:
                backend_input = str(ckpt_path)
        else:
            self.ckpt_path = str(model_source)
            backend_input = model_source

        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.set_device(self.device)
            except Exception:
                pass

        if backend_cls is None:
            from ultralytics.nn.autobackend import AutoBackend
            self.backend = AutoBackend(
                backend_input,
                device=self.device,
                fp16=bool(fp16),
                fuse=True,
                verbose=False,
            )
        else:
            self.backend = backend_cls(
                backend_input,
                device=self.device,
                fp16=bool(fp16),
            )

        self.format = str(getattr(self.backend, "format", "engine" if self.ckpt_path.lower().endswith(".engine") else "pt"))
        self.fp16 = bool(getattr(self.backend, "fp16", fp16))
        self.names = dict(getattr(self.backend, "names", None) or {0: "person"})

        kpt_shape = getattr(self.backend, "kpt_shape", None)
        if kpt_shape is None:
            inner_mod = getattr(self.backend, "model", None)
            kpt_shape = getattr(inner_mod, "kpt_shape", None)
            if kpt_shape is None:
                seq = getattr(inner_mod, "model", None)
                if seq is not None and len(seq) > 0:
                    kpt_shape = getattr(seq[-1], "kpt_shape", None)
        self.kpt_shape = tuple(kpt_shape) if kpt_shape is not None else (17, 3)

        self.end2end = bool(getattr(self.backend, "end2end", False))
        if not self.end2end:
            inner_mod = getattr(self.backend, "model", None)
            if getattr(inner_mod, "end2end", False):
                self.end2end = True
            else:
                seq = getattr(inner_mod, "model", None)
                if seq is not None and len(seq) > 0 and getattr(seq[-1], "end2end", False):
                    self.end2end = True

        raw_stride = getattr(self.backend, "stride", 32)
        if isinstance(raw_stride, torch.Tensor):
            max_st = int(raw_stride.max().item())
        elif isinstance(raw_stride, (list, tuple)):
            max_st = int(max(raw_stride))
        else:
            max_st = int(raw_stride or 32)
        self.max_stride = max(32, max_st)

        # Si el engine TensorRT compilado expone bindings estáticos exactos, alinear
        # batch y (H_net, W_net) al binding real para hacer imposible un mismatch de forma.
        binding_shape = None
        bindings = getattr(self.backend, "bindings", None)
        if isinstance(bindings, dict) and "images" in bindings:
            binding_shape = tuple(getattr(bindings["images"], "shape", ()))
        if binding_shape and len(binding_shape) == 4 and not getattr(self.backend, "dynamic", False):
            if int(binding_shape[0]) > 0:
                self.batch_size = int(binding_shape[0])
            if int(binding_shape[2]) > 0 and int(binding_shape[3]) > 0:
                static_hw = (int(binding_shape[2]), int(binding_shape[3]))

        self.static_hw: tuple[int, int] | None = (
            (int(static_hw[0]), int(static_hw[1])) if static_hw is not None else None
        )
        self._letterbox: LetterBox | None = None
        self._upload: torch.Tensor | None = None
        self._upload_np: np.ndarray | None = None
        self._prep_pool: ThreadPoolExecutor | None = None
        if self.batch_size > 1:
            self._prep_pool = ThreadPoolExecutor(
                max_workers=min(4, self.batch_size),
                thread_name_prefix="yolo-lb",
            )

        self.tracker = None
        self.predictor = None
        self.warmed_up = False
        self.forward_calls = 0
        self.last_forward_shape: tuple[int, int, int, int] | None = None
        self._frame_seq = 0
        self._device_bound = False

    def close(self) -> None:
        pool = self._prep_pool
        self._prep_pool = None
        if pool is not None:
            pool.shutdown(wait=False)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def start_tracker(self, tracker_cfg: dict) -> None:
        """Inicializa el tracker persistente (`BYTETracker` o `DeepOCSORT` con ReID en GPU 1)."""
        self.tracker = _build_indexed_tracker(tracker_cfg, reid_device=self.reid_device)
        self.predictor = SimpleNamespace(
            trackers=[self.tracker],
            device=self.device,
            model=SimpleNamespace(fp16=self.fp16),
            graph=None,
        )
        self._frame_seq = 0

    def _bind_cuda_device_for_thread(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.set_device(self.device)
            except Exception:
                pass
        self._device_bound = True

    def _ensure_static_buffers(self, frame_hw: tuple[int, int]) -> tuple[int, int]:
        if self.static_hw is None:
            if self.rect:
                self.static_hw = compute_static_letterbox_hw(
                    frame_hw, self.imgsz, stride=self.max_stride
                )
            else:
                st = self.max_stride
                sq = max(st, int(math.ceil(self.imgsz / st) * st))
                self.static_hw = (sq, sq)
        if self._letterbox is None:
            self._letterbox = LetterBox(
                self.static_hw,
                auto=False,
                stride=self.max_stride,
            )
        buf_shape = (self.batch_size, self.static_hw[0], self.static_hw[1], 3)
        if self._upload is None or tuple(self._upload.shape) != buf_shape:
            use_pin = (self.device.type == "cuda" and torch.cuda.is_available())
            self._upload = torch.empty(
                buf_shape,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=use_pin,
            )
            self._upload_np = self._upload.numpy()
        return self.static_hw

    def _prepare_batch_tensor(self, chunk: list[np.ndarray]) -> torch.Tensor:
        n = len(chunk)
        if not (1 <= n <= self.batch_size):
            raise ValueError(f"Tamaño de sub-lote inválido: {n} (B={self.batch_size})")
        self._ensure_static_buffers(chunk[0].shape[:2])
        assert self._letterbox is not None and self._upload is not None and self._upload_np is not None

        lb = self._letterbox
        dst = self._upload_np
        if n > 1 and self._prep_pool is not None:
            def _resize_one(pair):
                idx, img = pair
                dst[idx] = lb(image=img)

            list(self._prep_pool.map(_resize_one, enumerate(chunk)))
        else:
            for idx, img in enumerate(chunk):
                dst[idx] = lb(image=img)

        if n < self.batch_size:
            dst[n:] = 0

        bgr = self._upload.to(self.device, non_blocking=(self.device.type == "cuda"))
        x = bgr.permute(0, 3, 1, 2).flip(1).contiguous()
        x = x.half() if self.fp16 else x.float()
        x.div_(255.0)
        return x

    def warmup(self, frame_shape: tuple[int, int, int]) -> bool:
        """Calienta el engine TensorRT/CUDA con la forma estática exacta `[B, 3, H_net, W_net]`."""
        self._bind_cuda_device_for_thread()
        hw = self._ensure_static_buffers((int(frame_shape[0]), int(frame_shape[1])))
        dummy = torch.zeros(
            (self.batch_size, 3, hw[0], hw[1]),
            dtype=(torch.float16 if self.fp16 else torch.float32),
            device=self.device,
        )
        with torch.no_grad():
            for _ in range(2):
                out = _prediction(self.backend(dummy))
                _ = out[:1].detach().to(device="cpu", dtype=torch.float32)
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.synchronize(self.device)
            except TypeError:
                torch.cuda.synchronize()
        self.warmed_up = True
        return True

    def forward_chunk(self, chunk: list[np.ndarray]) -> torch.Tensor:
        """Ejecuta el forward estático en GPU 0 y devuelve solo `[:n_valid]` en CPU float32.

        La copia D2H síncrona del tensor compacto garantiza que el buffer de entrada `_upload`
        y el binding de salida de TensorRT quedan 100% libres antes del siguiente lote `k+1`.
        """
        if not chunk:
            raise ValueError("forward_chunk recibió un lote vacío")
        if not self._device_bound:
            self._bind_cuda_device_for_thread()
        n_valid = len(chunk)
        x = self._prepare_batch_tensor(chunk)
        assert self.static_hw is not None
        expected = (self.batch_size, 3, self.static_hw[0], self.static_hw[1])
        if tuple(x.shape) != expected:
            raise RuntimeError(
                f"Invariante de forma estática CUDA/TRT violada: {tuple(x.shape)} != {expected}"
            )
        with torch.no_grad():
            out = _prediction(self.backend(x))
            preds_cpu = out[:n_valid].detach().to(device="cpu", dtype=torch.float32)
        self.forward_calls += 1
        self.last_forward_shape = expected
        return preds_cpu

    def finish_track_chunk(
        self,
        valid_preds_cpu: torch.Tensor,
        chunk: list[np.ndarray],
        conf: float,
    ) -> list[Results]:
        """Postprocesado exacto (NMS + `scale_boxes`/`scale_coords`) y tracking secuencial 0..N-1.

        Corre en CPU (con Deep OC-SORT ReID en GPU 1 si aplica) solapado con el forward `k+1` en GPU 0.
        """
        assert self.static_hw is not None
        nms_list = nms.non_max_suppression(
            valid_preds_cpu,
            conf_thres=float(conf),
            iou_thres=self.iou,
            classes=self.classes,
            agnostic=(len(self.names) == 1),
            max_det=self.max_det,
            nc=len(self.names),
            end2end=self.end2end,
        )

        out_results: list[Results] = []
        num_kpt_vals = int(self.kpt_shape[0] * self.kpt_shape[1])

        for pred, orig_img in zip(nms_list, chunk):
            frame_id = self._frame_seq
            self._frame_seq += 1

            if pred is None or len(pred) == 0:
                empty_boxes = torch.zeros((0, 6), dtype=torch.float32)
                empty_kpts = torch.zeros((0, *self.kpt_shape), dtype=torch.float32)
                res = Results(
                    orig_img,
                    path=f"frame_{frame_id:08d}.jpg",
                    names=self.names,
                    boxes=empty_boxes,
                    keypoints=empty_kpts,
                )
                if self.tracker is not None:
                    self.tracker.update(_IndexedBoxes(empty_boxes, orig_img.shape[:2]), orig_img)
                out_results.append(res)
                continue

            pred = pred.clone()
            pred[:, :4] = ops.scale_boxes(self.static_hw, pred[:, :4], orig_img.shape)
            boxes_6 = pred[:, :6]

            if pred.shape[1] >= 6 + num_kpt_vals:
                raw_kpts = pred[:, 6:6 + num_kpt_vals].view(len(pred), *self.kpt_shape)
                scaled_kpts = ops.scale_coords(self.static_hw, raw_kpts.clone(), orig_img.shape)
            else:
                scaled_kpts = torch.zeros((len(pred), *self.kpt_shape), dtype=torch.float32)

            res = Results(
                orig_img,
                path=f"frame_{frame_id:08d}.jpg",
                names=self.names,
                boxes=boxes_6,
                keypoints=scaled_kpts,
            )

            if self.tracker is not None:
                indexed_boxes = _IndexedBoxes(boxes_6, orig_img.shape[:2])
                tracks = self.tracker.update(indexed_boxes, orig_img)
                if len(tracks) > 0:
                    tracks_arr = np.asarray(tracks, dtype=np.float32)
                    keep_idx = tracks_arr[:, -1].astype(np.int64)
                    res = res[keep_idx]
                    res.update(boxes=torch.as_tensor(tracks_arr[:, :-1], dtype=torch.float32))

            out_results.append(res)

        return out_results

    def track_batch(self, frames: list[np.ndarray], conf: float) -> list[Results]:
        """Procesa `frames` en bloques de `batch_size` (forward GPU 0 + tracking secuencial)."""
        if not frames:
            return []
        all_results: list[Results] = []
        for start in range(0, len(frames), self.batch_size):
            chunk = list(frames[start:start + self.batch_size])
            valid_preds_cpu = self.forward_chunk(chunk)
            all_results.extend(self.finish_track_chunk(valid_preds_cpu, chunk, conf))
        return all_results

