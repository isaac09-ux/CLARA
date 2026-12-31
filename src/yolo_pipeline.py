"""YOLO26-pose por cuadros consecutivos y batch estático CUDA/TensorRT."""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import math
from types import SimpleNamespace

import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.engine.results import Boxes, Results
from ultralytics.models.yolo.pose.predict import PosePredictor
from ultralytics.utils import nms, ops


def _image_binding(backend):
    """Ultralytics expone los bindings directamente o bajo AutoBackend.backend."""
    for target in (getattr(backend, "backend", None), backend):
        bindings = getattr(target, "bindings", None)
        if not isinstance(bindings, Mapping):
            continue
        name = getattr(target, "input", None)
        names = getattr(target, "input_names", None)
        if not isinstance(name, str):
            name = names[0] if isinstance(names, (list, tuple)) and len(names) == 1 else "images"
        if name in bindings:
            return bindings[name]
    return None


def trt_input_precision(backend):
    """Devuelve (tipo de entrada, fuente). La precisión de las capas es independiente."""
    binding = _image_binding(backend)
    dtype = getattr(binding, "dtype", None)
    if dtype is None:
        dtype = getattr(getattr(binding, "data", None), "dtype", None)
    if dtype is not None:
        if dtype in (torch.float16, np.float16, "float16", "fp16"):
            return "fp16", "binding"
        if dtype in (torch.float32, np.float32, "float32", "fp32"):
            return "fp32", "binding"
        raise ValueError(f"Tipo de entrada TensorRT de YOLO no soportado: {dtype}")
    for target in (getattr(backend, "backend", None), backend):
        half = getattr(target, "fp16", None)
        if isinstance(half, (bool, np.bool_)):
            return ("fp16" if half else "fp32"), "backend.fp16"
    return None, None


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
#  Helpers de forma estática y tracking indexado (CUDA/TensorRT + CPU)
# =============================================================================

def compute_static_letterbox_hw(
    frame_hw: tuple[int, int],
    imgsz: int,
    stride: int = 32,
) -> tuple[int, int]:
    """Calcula la forma espacial fija `(H_net, W_net)` alineada a múltiplo de `stride`.

    Ejemplo: video 1080x1920 con `imgsz=1280, stride=32` -> escala 2/3 -> (720, 1280)
    -> redondeado hacia arriba a múltiplo de 32 -> `(736, 1280)`.
    Mantiene la forma 100% constante durante todo el video para engines TensorRT rectangulares.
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
        self.input_source = None
        if self.format == "engine" or self.ckpt_path.lower().endswith(".engine"):
            dtype, self.input_source = trt_input_precision(self.backend)
            if dtype is None:
                raise ValueError("YOLO TensorRT no informó el tipo de entrada del motor")
            self.fp16 = dtype == "fp16"
            # AutoBackend puede convertir a half antes de invocar el motor.
            inner = getattr(self.backend, "backend", None)
            if not self.fp16 and getattr(inner, "fp16", getattr(self.backend, "fp16", False)):
                raise ValueError("YOLO TensorRT requiere entrada FP32 pero AutoBackend fuerza FP16")
        else:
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
        binding_shape = tuple(getattr(_image_binding(self.backend), "shape", ()))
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
        self._bgr_gpu: torch.Tensor | None = None
        self._input_gpu: torch.Tensor | None = None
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

    def restore_tracker_state(self, state: dict, restore_fn) -> None:
        """Restaura el tracker persistente desde un checkpoint antes del siguiente lote."""
        if self.tracker is None:
            raise RuntimeError("No hay tracker inicializado para restaurar checkpoint")
        restore_fn(self.tracker, state)
        self._frame_seq = int(state["frame"])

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
            self._bgr_gpu = torch.empty(
                buf_shape,
                dtype=torch.uint8,
                device=self.device,
            )
            self._input_gpu = torch.empty(
                (self.batch_size, 3, self.static_hw[0], self.static_hw[1]),
                dtype=(torch.float16 if self.fp16 else torch.float32),
                device=self.device,
            )
        return self.static_hw

    def _prepare_batch_tensor(self, chunk: list[np.ndarray]) -> torch.Tensor:
        n = len(chunk)
        if not (1 <= n <= self.batch_size):
            raise ValueError(f"Tamaño de sub-lote inválido: {n} (B={self.batch_size})")
        self._ensure_static_buffers(chunk[0].shape[:2])
        assert (
            self._letterbox is not None and self._upload is not None
            and self._upload_np is not None and self._bgr_gpu is not None
            and self._input_gpu is not None
        )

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

        self._bgr_gpu.copy_(self._upload, non_blocking=(self.device.type == "cuda"))
        self._input_gpu.copy_(self._bgr_gpu.permute(0, 3, 1, 2).flip(1))
        self._input_gpu.div_(255.0)
        return self._input_gpu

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
        *,
        checkpoint_snapshot_fn=None,
    ) -> list[Results]:
        """Postprocesado exacto (NMS + `scale_boxes`/`scale_coords`) y tracking secuencial 0..N-1.

        Corre en CPU (con Deep OC-SORT ReID en GPU 1 si aplica) solapado con el forward `k+1` en GPU 0.
        Si `checkpoint_snapshot_fn` se provee, captura el estado del tracker en este mismo hilo
        justo al cerrar cada frontera de bloque (evitando carreras con lotes adelantados en vuelo).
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
                    if checkpoint_snapshot_fn is not None:
                        snap = checkpoint_snapshot_fn(self.tracker, self._frame_seq)
                        if snap is not None:
                            res._checkpoint_state = snap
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
                if checkpoint_snapshot_fn is not None:
                    snap = checkpoint_snapshot_fn(self.tracker, self._frame_seq)
                    if snap is not None:
                        res._checkpoint_state = snap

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

