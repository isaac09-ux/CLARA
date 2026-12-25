"""YOLO26-pose por cuadros consecutivos (CUDA/TensorRT y Google Cloud TPU static-batch)."""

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


def _build_indexed_tracker(tracker_cfg: dict):
    """Instancia BYTETracker o DeepOCSORT preservando correspondencia exacta 1:1 caja <-> pose COCO-17."""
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
        return IndexedDeepOCSORT(args=SimpleNamespace(**cfg))

    if tracker_type != "bytetrack":
        raise ValueError(
            f"TPUYoloPoseAdapter soporta 'bytetrack' o 'deepocsort'; recibido tracker_type={tracker_type!r}."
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


class _TPUStaticForwardWrapper(torch.nn.Module):
    """Descarta mapas auxiliares de entrenamiento dentro del grafo para DCE en XLA."""

    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        self._eager_forward = _TPUStaticForwardWrapper(raw_mod)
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
        self.static_hw: tuple[int, int] | None = None
        self._letterbox: LetterBox | None = None
        self._host_batch_bgr: np.ndarray | None = None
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
            self.static_hw = compute_static_letterbox_hw(
                (h0, w0), self.imgsz, stride=self.max_stride
            )
            self._letterbox = LetterBox(
                self.static_hw,
                auto=False,
                stride=self.max_stride,
            )
            self._host_batch_bgr = np.zeros(
                (self.batch_size, self.static_hw[0], self.static_hw[1], 3),
                dtype=np.uint8,
            )
        return self.static_hw

    def _execute_static_forward(self, batch_tensor: torch.Tensor) -> torch.Tensor:
        expected = (
            self.batch_size,
            3,
            self.static_hw[0],
            self.static_hw[1],
        )
        if tuple(batch_tensor.shape) != expected:
            raise RuntimeError(
                f"Invariante de forma estática TPU violada: recibido {tuple(batch_tensor.shape)}, "
                f"esperado {expected}."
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
        self.last_forward_shape = expected
        return preds_cpu

    def warmup(self, frame_shape: tuple[int, int, int]) -> bool:
        """Pre-compila el grafo XLA/TorchTPU UNA sola vez con `[B, 3, H_net, W_net]` antes del loop."""
        net_h, net_w = self._ensure_static_buffers((frame_shape[0], frame_shape[1]))
        dummy = torch.zeros(
            (self.batch_size, 3, net_h, net_w),
            dtype=self.dtype,
            device=self.device,
        )
        saved_calls = self.forward_calls
        _ = self._execute_static_forward(dummy)
        self.forward_calls = saved_calls
        self.warmed_up = True
        return True

    def _preprocess_chunk_fixed_shape(self, chunk: list[np.ndarray]) -> torch.Tensor:
        n = len(chunk)
        if not (1 <= n <= self.batch_size):
            raise ValueError(f"Tamaño de sub-lote inválido: {n} (B={self.batch_size})")
        self._ensure_static_buffers(chunk[0].shape[:2])
        assert self._host_batch_bgr is not None and self._letterbox is not None

        for idx, frame in enumerate(chunk):
            self._host_batch_bgr[idx] = self._letterbox(image=frame)
        if n < self.batch_size:
            # Relleno con ceros hasta B para mantener forma estática exacta [B, 3, H_net, W_net]
            self._host_batch_bgr[n:] = 0

        # Vectorizado BGR uint8 [B, H, W, 3] -> RGB normalizado [B, 3, H, W]
        host_t = torch.from_numpy(self._host_batch_bgr).permute(0, 3, 1, 2).flip(1).contiguous()
        dev_t = host_t.to(device=self.device, dtype=self.dtype)
        dev_t = dev_t * (1.0 / 255.0)
        return dev_t

    def _postprocess_and_track_chunk(
        self,
        valid_preds_cpu: torch.Tensor,
        chunk: list[np.ndarray],
        conf: float,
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
            preds_cpu_full = self._execute_static_forward(batch_tensor)
            valid_preds_cpu = preds_cpu_full[:n_valid]
            chunk_results = self._postprocess_and_track_chunk(valid_preds_cpu, chunk, conf)
            all_results.extend(chunk_results)

        return all_results

