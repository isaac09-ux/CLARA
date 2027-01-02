"""
VballNet ball detector wrapper for CLARA.

Adapter around asigatchov/fast-volleyball-tracking-inference's VballNet ONNX models.
Supports pinned temporal grayscale contracts:
  - V1 (`v1_seq9_prob9`): input FP32 [B,9,288,512] -> output FP32 [B,9,288,512]
    (9 Sigmoid probability planes; central ball probability at out[0, 4]).
  - V4c (`v4c_seq9_prob9_radius9`): input FP32 [B,9,288,512] -> output FP32 [B,18,288,512]
    (channels 0..8 are Sigmoid probability maps, channels 9..17 are Exp radius maps;
    central ball probability at out[0, 4], central radius at out[0, 13]).

Reads video or streams frames, returns list of (frame_idx, x, y, radius, ...) ball detections.

Usage:
    from ball_vballnet import detect_balls
    detections = detect_balls("game.mp4", "VballNet.onnx")
    # detections: list of {"frame": int, "x": float, "y": float, "radius": float, ...}
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import math
import os as _os
from pathlib import Path
import queue
import re as _re
import shutil as _shutil
import threading
from types import SimpleNamespace as _SimpleNamespace

import cv2
import numpy as np

import device_utils

try:
    import onnxruntime as ort  # noqa: F401
except ImportError as e:
    raise ImportError(
        "onnxruntime no instalado. Instala con: pip install onnxruntime"
    ) from e


# Constantes del modelo VballNet preentrenado
SEQ_LEN = 9              # frames consecutivos en input
MODEL_H = 288            # altura del input al modelo
MODEL_W = 512            # ancho del input
HEATMAP_THRESHOLD = 0.5  # umbral de heatmap para detectar balón

# Versión del preprocesamiento + decodificador (entra a la clave del caché crudo)
PREPROC_DECODER_VERSION = "vballnet_gray_area_fp32_subpix_v2"

# Contratos explícitos soportados (la forma del tensor por sí sola no prueba la semántica)
CONTRACT_V1_PROB9 = "v1_seq9_prob9"
CONTRACT_V4C_PROB9_RADIUS9 = "v4c_seq9_prob9_radius9"
SUPPORTED_CONTRACTS = (CONTRACT_V1_PROB9, CONTRACT_V4C_PROB9_RADIUS9)
SUPPORTED_PRED_STEPS = (1, 3)

# Artefactos upstream verificados (referencia para validación de contrato/identidad)
PINNED_VBALLNET_V1_FILENAME = "VballNetV1_seq9_grayscale_148_h288_w512.onnx"
PINNED_VBALLNET_V1_BYTES = 196799
PINNED_VBALLNET_V1_SHA256 = (
    "81ee27fe68d3e9b1e991e3d17ef529af85708609c482d3b6397bfbd9becda884"
)

PINNED_VBALLNET_V4C_FILENAME = "VballNetV4c_seq9_grayscale_20260908_213829.onnx"
PINNED_VBALLNET_V4C_BYTES = 987155
PINNED_VBALLNET_V4C_SHA256 = (
    "8eea11cc5c881fa008ec55b0f5732ab79f2e0e1833d7f586e680f3aaa98e4b8c"
)

_FP32_ORT_TYPE = "tensor(float)"

# Deshake: por debajo de este desplazamiento (px del frame original) no
# se toca el frame. Ver _alinear_ventana. Env para barrerlo sin editar.
# Deshake — parámetros calibrados por barrido (ab_deshake, 2026-08-03).
# Ambos en su valor perdedor por env, para poder rebarrer sin editar.
#
#   zona muerta │ ESTABLE (control) │ MOVIDO
#   ────────────┼───────────────────┼──────────────────
#      0.0 px   │  94%   (-6)       │ 26% -> 49%  (+22)
#      1.0 px   │ 100%              │ 26% -> 30%  (+3)
#      2.0 px   │ 100%              │ 26% -> 28%  (+2)
#
# Todo el valor vive en correcciones de ±1 px. Ninguna zona muerta las
# separa de las espurias, porque son la misma magnitud: la diferencia es
# que en material movido son señal y en fijo son ruido.
ZONA_MUERTA_PX = float(_os.environ.get("VBALL_ZONA_MUERTA", "0.0"))
# Ajustar una parábola a los 9 desplazamientos suena bien (el ruido no
# es suave, el movimiento sí) y MIDIÓ -1.1 puntos contra +22.2 en crudo:
# el temblor de una mano es de alta frecuencia, así que suavizar borra
# la señal junto con el ruido. Queda apagado, y queda escrito por qué.
SUAVIZAR = _os.environ.get("VBALL_SUAVIZAR", "0") == "1"


@dataclass(frozen=True)
class VballNetModelSpec:
    """Descripción validada e inmutable del contrato ONNX de un modelo VballNet."""
    model_name: str
    contract: str
    verified_by: str
    input_name: str
    input_shape: tuple
    input_dtype: str
    output_name: str
    output_shape: tuple
    output_dtype: str
    output_channels: int
    has_radius_maps: bool
    file_sha256: str | None = None
    file_bytes: int | None = None

    def to_metadata_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "contract": self.contract,
            "verified_by": self.verified_by,
            "input_name": self.input_name,
            "input_shape": [
                int(d) if isinstance(d, (int, np.integer)) and not isinstance(d, bool)
                else (str(d) if d is not None else None)
                for d in self.input_shape
            ],
            "input_dtype": self.input_dtype,
            "output_name": self.output_name,
            "output_shape": [
                int(d) if isinstance(d, (int, np.integer)) and not isinstance(d, bool)
                else (str(d) if d is not None else None)
                for d in self.output_shape
            ],
            "output_dtype": self.output_dtype,
            "output_channels": int(self.output_channels),
            "has_radius_maps": bool(self.has_radius_maps),
            "sha256": self.file_sha256,
            "bytes": self.file_bytes,
            "preproc_decoder_version": PREPROC_DECODER_VERSION,
        }


def compute_file_sha256_and_size(path) -> tuple[str | None, int | None]:
    """Devuelve `(sha256_hex, size_bytes)` si `path` es un archivo existente, si no `(None, None)`."""
    if not path:
        return None, None
    p = Path(path)
    if not p.is_file():
        return None, None
    h = hashlib.sha256()
    size = 0
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            size += len(chunk)
            h.update(chunk)
    return h.hexdigest(), size


def validate_pred_step(pred_step) -> int:
    """Valida el paso de predicción temporal soportado (`1` o `3`)."""
    if isinstance(pred_step, bool):
        raise ValueError(
            f"vballnet_pred_step inválido: {pred_step!r} (valores soportados: 1 o 3)."
        )
    try:
        step = int(pred_step)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"vballnet_pred_step inválido: {pred_step!r} (valores soportados: 1 o 3)."
        ) from exc
    if step not in SUPPORTED_PRED_STEPS:
        raise ValueError(
            f"vballnet_pred_step inválido: {step!r} (valores soportados: 1 o 3)."
        )
    return step


def _is_concrete_int(val) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _is_valid_batch_dim(dim) -> bool:
    """Acepta dimensión batch simbólica (`None`, `str`, `-1`) o fija igual a `1`."""
    if dim is None or isinstance(dim, str):
        return True
    if _is_concrete_int(dim):
        return int(dim) in (1, -1)
    return False


def _dim_is_dynamic_batch(dim) -> bool:
    if dim is None or isinstance(dim, str):
        return True
    if _is_concrete_int(dim):
        return int(dim) == -1
    return False


def _build_vballnet_trt_engine_filename(
    model_path,
    gpu_name: str,
    trt_version: str,
    *,
    max_batch: int = 4,
    file_sha256: str | None = None,
) -> str:
    """Nombre determinista del `.engine` TensorRT FP32 para VBallNet."""
    stem = Path(str(model_path)).stem
    gpu_slug = _re.sub(r"[^a-z0-9]+", "-", str(gpu_name or "").strip().lower()).strip("-") or "gpu"
    nums = _re.findall(r"\d+", str(trt_version or ""))
    trt_ver = f"{int(nums[0])}.{int(nums[1])}" if len(nums) >= 2 else (f"{int(nums[0])}.0" if nums else "unknown")
    sha_tag = f"_{file_sha256[:8]}" if file_sha256 else ""
    return f"{stem}{sha_tag}_{gpu_slug}_b{max(1, int(max_batch))}_fp32_trt{trt_ver}.engine"


class _VballNetTrtSession:
    """Sesión TensorRT nativa **estrictamente FP32** para VBallNet en un CUDA Stream dedicado.

    - Comparte el contexto CUDA de PyTorch (elimina la contención de contextos ORT<->PyTorch
      en una sola NVIDIA L4) y ejecuta en un `torch.cuda.Stream` no bloqueante para solaparse
      vía Hyper-Q con YOLO26x-Pose.
    - Desactiva FP16 y TF32 para preservar precisión IEEE-754 FP32 en mapas Sigmoid/Exp.
    - Expone exactamente la interfaz de `ort.InferenceSession` (`run`, `get_inputs`,
      `get_outputs`, `get_providers`) para que `inspect_vballnet_model` valide el contrato
      V1/V4c sin cambios.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        max_batch: int = 4,
        device_id: int = 0,
        cache_dir: str | Path | None = None,
        file_sha256: str | None = None,
    ):
        import tensorrt as trt
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("VBallNet TensorRT requiere CUDA disponible.")
        self.onnx_path = Path(str(onnx_path))
        self.max_batch = max(1, int(max_batch))
        self.device_id = max(0, int(device_id))
        self.device = torch.device(f"cuda:{self.device_id}")
        self.trt_version = str(getattr(trt, "__version__", "unknown"))
        self.gpu_name = str(torch.cuda.get_device_name(self.device_id) or "cuda")
        self.file_sha256 = file_sha256

        if cache_dir is not None and str(cache_dir).strip():
            eff_cache = Path(str(cache_dir).strip())
        elif (_os.environ.get("CLARA_TRT_CACHE_DIR") or "").strip():
            eff_cache = Path(_os.environ["CLARA_TRT_CACHE_DIR"].strip())
        else:
            eff_cache = self.onnx_path.resolve().parent
        eff_cache.mkdir(parents=True, exist_ok=True)
        self.engine_path = eff_cache / _build_vballnet_trt_engine_filename(
            self.onnx_path,
            self.gpu_name,
            self.trt_version,
            max_batch=self.max_batch,
            file_sha256=self.file_sha256,
        )

        torch.cuda.set_device(self.device)
        logger = trt.Logger(trt.Logger.WARNING)
        if not (self.engine_path.is_file() and self.engine_path.stat().st_size > 0):
            self._build_engine_file(trt, logger)
            print(
                f"[VballNet TRT] Engine FP32 compilado y cacheado: {self.engine_path.name} "
                f"(GPU={self.gpu_name}, max_batch={self.max_batch}, TRT={self.trt_version})"
            )
        else:
            print(
                f"[VballNet TRT] Cache HIT: {self.engine_path.name} "
                f"(GPU={self.gpu_name}, max_batch={self.max_batch})"
            )

        with open(self.engine_path, "rb") as fh, trt.Runtime(logger) as runtime:
            self._engine = runtime.deserialize_cuda_engine(fh.read())
        if self._engine is None:
            # Engine corrupto o de otra versión: recompilar una vez
            self.engine_path.unlink(missing_ok=True)
            self._build_engine_file(trt, logger)
            with open(self.engine_path, "rb") as fh, trt.Runtime(logger) as runtime:
                self._engine = runtime.deserialize_cuda_engine(fh.read())
        if self._engine is None:
            raise RuntimeError(f"No se pudo deserializar engine TensorRT: {self.engine_path}")

        self._context = self._engine.create_execution_context()
        self._is_trt10 = not hasattr(self._engine, "num_bindings")
        in_name = None
        out_name = None
        in_shape = None
        out_shape = None
        if self._is_trt10:
            for i in range(self._engine.num_io_tensors):
                name = self._engine.get_tensor_name(i)
                mode = self._engine.get_tensor_mode(name)
                shape = tuple(self._engine.get_tensor_shape(name))
                if mode == trt.TensorIOMode.INPUT:
                    in_name, in_shape = name, shape
                else:
                    out_name, out_shape = name, shape
        else:
            for i in range(self._engine.num_bindings):
                name = self._engine.get_binding_name(i)
                shape = tuple(self._engine.get_binding_shape(i))
                if self._engine.binding_is_input(i):
                    in_name, in_shape = name, shape
                else:
                    out_name, out_shape = name, shape

        if in_name is None or out_name is None or in_shape is None or out_shape is None:
            raise RuntimeError("Engine TensorRT VBallNet sin tensor de entrada/salida válido.")

        self._in_name = str(in_name)
        self._out_name = str(out_name)
        self._in_shape_raw = tuple(in_shape)
        self._dynamic_batch = (int(in_shape[0]) == -1)
        if not self._dynamic_batch:
            self.max_batch = max(1, int(in_shape[0]))
        if self._is_trt10:
            if self._dynamic_batch:
                self._context.set_input_shape(
                    self._in_name, (self.max_batch, SEQ_LEN, MODEL_H, MODEL_W)
                )
            resolved_out = tuple(self._context.get_tensor_shape(self._out_name))
        else:
            if self._dynamic_batch:
                in_idx = self._engine.get_binding_index(self._in_name)
                self._context.set_binding_shape(
                    in_idx, (self.max_batch, SEQ_LEN, MODEL_H, MODEL_W)
                )
            out_idx = self._engine.get_binding_index(self._out_name)
            resolved_out = tuple(self._context.get_binding_shape(out_idx))

        self._out_c = int(resolved_out[1])
        self._out_h = int(resolved_out[2])
        self._out_w = int(resolved_out[3])
        self._in_shape_meta = (
            ("batch" if self._dynamic_batch else self.max_batch),
            SEQ_LEN,
            MODEL_H,
            MODEL_W,
        )
        self._out_shape_meta = (
            ("batch" if self._dynamic_batch else self.max_batch),
            self._out_c,
            self._out_h,
            self._out_w,
        )

        # Stream CUDA dedicado + buffers reutilizables en GPU y memoria pinned CPU
        self._torch = torch
        self._stream = torch.cuda.Stream(device=self.device)
        self._in_gpu = torch.empty(
            (self.max_batch, SEQ_LEN, MODEL_H, MODEL_W), dtype=torch.float32, device=self.device
        )
        self._out_gpu = torch.empty(
            (self.max_batch, self._out_c, self._out_h, self._out_w),
            dtype=torch.float32,
            device=self.device,
        )
        self._in_pin = torch.empty(
            (self.max_batch, SEQ_LEN, MODEL_H, MODEL_W),
            dtype=torch.float32,
            device="cpu",
            pin_memory=True,
        )
        self._out_pin = torch.empty(
            (self.max_batch, self._out_c, self._out_h, self._out_w),
            dtype=torch.float32,
            device="cpu",
            pin_memory=True,
        )
        self._valid_mask_gpu = None
        self._valid_mask_empty = False
        self._u8_gpu = None
        self._ring_tmp = None
        self._peak_gpu = None
        self._peak_pin = None
        self._b_idx = None
        self._neg_inf_gpu = None
        self._nan_gpu = None

    def _build_engine_file(self, trt, logger) -> None:
        builder = trt.Builder(logger)
        config = builder.create_builder_config()
        if hasattr(config, "set_memory_pool_limit"):
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        # Precisión FP32 estricta (sin FP16 ni TF32) para no alterar picos Sigmoid/Exp.
        if hasattr(trt, "BuilderFlag") and hasattr(trt.BuilderFlag, "TF32"):
            try:
                config.clear_flag(trt.BuilderFlag.TF32)
            except Exception:
                pass
        trt_major = int(str(trt.__version__).split(".", 1)[0])
        flag = 0 if trt_major >= 10 else (1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        network = builder.create_network(flag)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(self.onnx_path)):
            errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TRT OnnxParser falló en {self.onnx_path}: {errs}")
        inp = network.get_input(0)
        if int(inp.shape[0]) == -1:
            profile = builder.create_optimization_profile()
            profile.set_shape(
                inp.name,
                min=(1, SEQ_LEN, MODEL_H, MODEL_W),
                opt=(self.max_batch, SEQ_LEN, MODEL_H, MODEL_W),
                max=(self.max_batch, SEQ_LEN, MODEL_H, MODEL_W),
            )
            config.add_optimization_profile(profile)
        if hasattr(builder, "build_serialized_network"):
            serialized = builder.build_serialized_network(network, config)
        else:
            eng = builder.build_engine(network, config)
            serialized = None if eng is None else eng.serialize()
        if serialized is None:
            raise RuntimeError("TensorRT no pudo compilar el engine FP32 de VBallNet.")
        tmp_path = self.engine_path.parent / f".{self.engine_path.name}.{_os.getpid()}.tmp"
        try:
            with open(tmp_path, "wb") as fh:
                fh.write(bytes(serialized))
            _os.replace(str(tmp_path), str(self.engine_path))
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def get_inputs(self):
        return [
            _SimpleNamespace(
                name=self._in_name, shape=list(self._in_shape_meta), type=_FP32_ORT_TYPE
            )
        ]

    def get_outputs(self):
        return [
            _SimpleNamespace(
                name=self._out_name, shape=list(self._out_shape_meta), type=_FP32_ORT_TYPE
            )
        ]

    def get_providers(self):
        return ["TensorrtExecutionProvider", "CUDAExecutionProvider"]

    def _run_chunk(self, arr: np.ndarray) -> np.ndarray:
        bsz = int(arr.shape[0])
        if not self._dynamic_batch and bsz != self.max_batch:
            raise ValueError(f"VBallNet TRT estático exige batch={self.max_batch}, recibido {bsz}")
        np.copyto(self._in_pin[:bsz].numpy(), arr)
        # run() conserva la propiedad del resultado incluso al concatenar varios chunks.
        return self._execute(bsz, compact=False).copy()

    def compact_input(self, batch: int) -> np.ndarray:
        """Vista pinned para B ventanas consecutivas de V4c (B+8 planos únicos)."""
        if not self._dynamic_batch or not 1 <= batch <= self.max_batch:
            raise ValueError("Lote compacto fuera del perfil dinámico de VBallNet")
        if tuple(self._out_gpu.shape[1:]) != (2 * SEQ_LEN, MODEL_H, MODEL_W):
            raise ValueError("La ruta compacta requiere los 18 mapas de V4c")
        return self._in_pin.view(-1, MODEL_H, MODEL_W)[:batch + SEQ_LEN - 1].numpy()

    def set_valid_mask(self, mask_bool: np.ndarray | None) -> None:
        """Sube una sola vez la máscara booleana `ball_valid_region` a GPU para decodificación directa."""
        if mask_bool is None:
            self._valid_mask_gpu = None
            self._valid_mask_empty = False
            return
        arr = np.asarray(mask_bool, dtype=bool)
        if not np.any(arr):
            self._valid_mask_gpu = None
            self._valid_mask_empty = True
            return
        import torch as _t
        self._valid_mask_empty = False
        self._valid_mask_gpu = _t.as_tensor(arr, dtype=_t.bool, device=self.device)

    def _ensure_ring_decode_buffers(self, hh: int, hw: int) -> None:
        import torch as _t
        ring_len = self.max_batch + SEQ_LEN - 1
        planes = self._in_pin.view(-1, MODEL_H, MODEL_W)
        if getattr(self, "_unique_gpu", None) is None or tuple(self._unique_gpu.shape) != (ring_len, MODEL_H, MODEL_W):
            self._unique_gpu = self._torch.empty_like(planes[:ring_len], device=self.device)
        if getattr(self, "_ring_tmp", None) is None or tuple(self._ring_tmp.shape) != (SEQ_LEN - 1, MODEL_H, MODEL_W):
            self._ring_tmp = _t.empty((SEQ_LEN - 1, MODEL_H, MODEL_W), dtype=_t.float32, device=self.device)
        if getattr(self, "_u8_gpu", None) is None or tuple(self._u8_gpu.shape) != (self.max_batch, MODEL_H, MODEL_W):
            self._u8_gpu = _t.empty((self.max_batch, MODEL_H, MODEL_W), dtype=_t.uint8, device=self.device)
        if getattr(self, "_peak_gpu", None) is None or tuple(self._peak_gpu.shape) != (self.max_batch, 9):
            use_pin = (str(self.device).startswith("cuda") and _t.cuda.is_available())
            self._peak_gpu = _t.empty((self.max_batch, 9), dtype=_t.float32, device=self.device)
            self._peak_pin = _t.empty((self.max_batch, 9), dtype=_t.float32, device="cpu", pin_memory=use_pin)
            self._b_idx = _t.arange(self.max_batch, dtype=_t.long, device=self.device)
            self._neg_inf_gpu = _t.tensor(float("-inf"), dtype=_t.float32, device=self.device)
            self._nan_gpu = _t.tensor(float("nan"), dtype=_t.float32, device=self.device)

    def execute_ring_and_decode(
        self,
        u8_pin_tensor,
        bsz: int,
        *,
        start_offset: int = 0,
        seed_planes: np.ndarray | None = None,
        threshold: float = HEATMAP_THRESHOLD,
        has_radius: bool = True,
    ) -> np.ndarray | None:
        """Ejecuta B ventanas deslizantes FP32 desde anillo GPU + subida uint8 mínima y devuelve [B, 9] picos.

        - H2D: solo `bsz` planos uint8 (`589 KB` para B=4 vs `7.1 MB` compact / `21.2 MB` base).
        - D2H: solo `[bsz, 9]` escalares FP32 (`144 bytes` para B=4 vs `4.7 MB` compact / `42.5 MB` base).
        - Mantiene estrictamente el binding TRT FP32 `[B, 9, H, W]` y la misma aritmética IEEE-754.
        """
        if not self._dynamic_batch or not 1 <= bsz <= self.max_batch:
            raise ValueError("Lote compacto fuera del perfil dinámico de VBallNet")
        if tuple(self._out_gpu.shape[1:]) != (2 * SEQ_LEN, MODEL_H, MODEL_W):
            raise ValueError("La ruta compacta requiere los 18 mapas de V4c")
        import torch as _t
        hh, hw = int(self._out_gpu.shape[2]), int(self._out_gpu.shape[3])
        self._ensure_ring_decode_buffers(hh, hw)

        hist = SEQ_LEN - 1
        with self._torch.cuda.device(self.device), self._torch.cuda.stream(self._stream):
            if seed_planes is not None:
                seed_view = self._in_pin.view(-1, MODEL_H, MODEL_W)[:hist]
                np.copyto(seed_view.numpy(), seed_planes)
                self._unique_gpu[:hist].copy_(seed_view, non_blocking=True)

            u8_src = u8_pin_tensor[start_offset:start_offset + bsz]
            u8_dst = self._u8_gpu[:bsz]
            u8_dst.copy_(u8_src, non_blocking=True)
            _t.div(u8_dst, 255.0, out=self._unique_gpu[hist:hist + bsz])

            in_view = self._in_gpu[:bsz]
            out_view = self._out_gpu[:bsz]
            unique = self._unique_gpu[:hist + bsz]
            in_view.copy_(unique.unfold(0, SEQ_LEN, 1).movedim(-1, 1))

            if self._is_trt10:
                if self._dynamic_batch:
                    self._context.set_input_shape(
                        self._in_name, (bsz, SEQ_LEN, MODEL_H, MODEL_W)
                    )
                self._context.set_tensor_address(self._in_name, int(in_view.data_ptr()))
                self._context.set_tensor_address(self._out_name, int(out_view.data_ptr()))
                if not self._context.execute_async_v3(self._stream.cuda_stream):
                    raise RuntimeError("TensorRT execute_async_v3 falló en VBallNet")
            else:
                if self._dynamic_batch:
                    in_idx = self._engine.get_binding_index(self._in_name)
                    self._context.set_binding_shape(
                        in_idx, (bsz, SEQ_LEN, MODEL_H, MODEL_W)
                    )
                if not self._context.execute_async_v2(
                    [int(in_view.data_ptr()), int(out_view.data_ptr())],
                    self._stream.cuda_stream,
                ):
                    raise RuntimeError("TensorRT execute_async_v2 falló en VBallNet")

            # Desplazar los últimos 8 planos vía buffer intermedio (evita solapamiento UB en CUDA).
            self._ring_tmp.copy_(self._unique_gpu[bsz:bsz + hist])
            self._unique_gpu[:hist].copy_(self._ring_tmp)

            if getattr(self, "_valid_mask_empty", False):
                self._stream.synchronize()
                return None

            center_slot = SEQ_LEN // 2
            prob = out_view[:, center_slot]  # [bsz, hh, hw]
            rad = out_view[:, SEQ_LEN + center_slot] if has_radius else None
            vmask = getattr(self, "_valid_mask_gpu", None)
            if vmask is not None:
                if tuple(vmask.shape) != (hh, hw):
                    raise ValueError(
                        f"valid_mask incompatible: shape={tuple(vmask.shape)} != heatmap {(hh, hw)}"
                    )
                eff = _t.where(vmask, prob, self._neg_inf_gpu)
            else:
                eff = prob

            flat = eff.reshape(bsz, -1)
            peaks, flat_idx = flat.max(dim=1)
            has_nan = _t.isnan(flat).any(dim=1)
            peaks = _t.where(has_nan, self._nan_gpu, peaks)

            areas = (prob > (float(threshold) * 0.5)).sum(dim=(1, 2))
            ys = _t.div(flat_idx, hw, rounding_mode="floor")
            xs = flat_idx - ys * hw
            b_idx = self._b_idx[:bsz]

            pk = self._peak_gpu[:bsz]
            pk[:, 0] = peaks
            pk[:, 1] = ys.to(_t.float32)
            pk[:, 2] = xs.to(_t.float32)
            pk[:, 3] = prob[b_idx, ys, (xs - 1).clamp(min=0)]
            pk[:, 4] = prob[b_idx, ys, (xs + 1).clamp(max=hw - 1)]
            pk[:, 5] = prob[b_idx, (ys - 1).clamp(min=0), xs]
            pk[:, 6] = prob[b_idx, (ys + 1).clamp(max=hh - 1), xs]
            pk[:, 7] = areas.to(_t.float32)
            pk[:, 8] = rad[b_idx, ys, xs] if rad is not None else -1.0

            dest = self._peak_pin[:bsz]
            dest.copy_(pk, non_blocking=True)
        self._stream.synchronize()
        return dest.numpy()

    def _execute(self, bsz: int, *, compact: bool) -> np.ndarray:
        """Usa los buffers de la sesión. La vista devuelta vence en la próxima llamada."""
        torch = self._torch
        with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
            in_view = self._in_gpu[:bsz]
            out_view = self._out_gpu[:bsz]
            if compact:
                # El transporte cambia, el binding de TRT sigue siendo FP32 [B,9,H,W].
                planes = self._in_pin.view(-1, MODEL_H, MODEL_W)
                if getattr(self, "_unique_gpu", None) is None:
                    self._unique_gpu = torch.empty_like(
                        planes[:self.max_batch + SEQ_LEN - 1], device=self.device
                    )
                count = bsz + SEQ_LEN - 1
                unique = self._unique_gpu[:count]
                unique.copy_(planes[:count], non_blocking=True)
                in_view.copy_(unique.unfold(0, SEQ_LEN, 1).movedim(-1, 1))
            else:
                in_view.copy_(self._in_pin[:bsz], non_blocking=True)
            if self._is_trt10:
                if self._dynamic_batch:
                    self._context.set_input_shape(
                        self._in_name, (bsz, SEQ_LEN, MODEL_H, MODEL_W)
                    )
                self._context.set_tensor_address(self._in_name, int(in_view.data_ptr()))
                self._context.set_tensor_address(self._out_name, int(out_view.data_ptr()))
                if not self._context.execute_async_v3(self._stream.cuda_stream):
                    raise RuntimeError("TensorRT execute_async_v3 falló en VBallNet")
            else:
                if self._dynamic_batch:
                    in_idx = self._engine.get_binding_index(self._in_name)
                    self._context.set_binding_shape(
                        in_idx, (bsz, SEQ_LEN, MODEL_H, MODEL_W)
                    )
                if not self._context.execute_async_v2(
                    [int(in_view.data_ptr()), int(out_view.data_ptr())],
                    self._stream.cuda_stream,
                ):
                    raise RuntimeError("TensorRT execute_async_v2 falló en VBallNet")
            if compact:
                # Empaquetar en GPU antes del D2H. Sólo se consumen los slots 4 y 13.
                out_view = out_view.view(bsz, 2, SEQ_LEN, MODEL_H, MODEL_W)
                out_view = out_view[:, :, SEQ_LEN // 2].contiguous()
                dest = self._out_pin.view(-1, 2, MODEL_H, MODEL_W)[:bsz]
            else:
                dest = self._out_pin[:bsz]
            dest.copy_(out_view, non_blocking=True)
        self._stream.synchronize()
        return dest.numpy()

    def run(self, output_names, feed_dict):
        arr = np.ascontiguousarray(feed_dict[self._in_name], dtype=np.float32)
        bsz = int(arr.shape[0])
        if bsz <= self.max_batch and (self._dynamic_batch or bsz == self.max_batch):
            return [self._run_chunk(arr)]
        chunks = [
            self._run_chunk(arr[s:s + self.max_batch])
            for s in range(0, bsz, self.max_batch)
        ]
        return [np.concatenate(chunks, axis=0)]

    def close(self) -> None:
        """Libera stream, buffers GPU/pinned y contexto/engine TensorRT en orden seguro."""
        stream = getattr(self, "_stream", None)
        if stream is not None:
            try:
                stream.synchronize()
            except Exception:
                pass
        self._stream = None
        # En TensorRT el execution context debe soltarse antes que el engine.
        self._context = None
        self._engine = None
        self._in_gpu = None
        self._out_gpu = None
        self._in_pin = None
        self._out_pin = None
        self._unique_gpu = None
        self._ring_tmp = None
        self._u8_gpu = None
        self._valid_mask_gpu = None
        self._peak_gpu = None
        self._peak_pin = None
        self._b_idx = None
        self._neg_inf_gpu = None
        self._nan_gpu = None


def _format_shape(shape) -> str:
    return "[" + ",".join("?" if d is None else str(d) for d in shape) + "]"


def inspect_vballnet_model(
    session,
    model_path,
    *,
    model_contract: str | None = None,
    file_sha256: str | None = None,
    file_bytes: int | None = None,
) -> VballNetModelSpec:
    """Inspecciona y valida UNA sola vez el contrato ONNX de una sesión VballNet.

    Verifica estrictamente:
      - Exactamente 1 input y 1 output (rechaza recurrentes como V1c con 'h0').
      - Ambos dtypes son FP32 (`tensor(float)`).
      - Input 4D `[B, 9, MODEL_H, MODEL_W]` con B simbólico o 1 (rechaza RGB, 5D, Grid).
      - Output 4D `[B, C, H_out, W_out]` con B simbólico o 1 y `C in {9, 18}`.
      - Rechaza nombres de salida de logits (CLARA no adivina activaciones ni aplica doble sigmoid).
      - Para 18 planos exige semántica verificada por el SHA-256 pinneado de V4c o por
        `model_contract="v4c_seq9_prob9_radius9"` explícito.
    """
    name = Path(str(model_path)).name
    if model_contract is not None and model_contract not in SUPPORTED_CONTRACTS:
        raise ValueError(
            f"Contrato VballNet desconocido para {name}: {model_contract!r}. "
            f"Contratos soportados: {', '.join(SUPPORTED_CONTRACTS)}."
        )

    if file_sha256 is None or file_bytes is None:
        disk_sha, disk_bytes = compute_file_sha256_and_size(model_path)
        if file_sha256 is None:
            file_sha256 = disk_sha
        if file_bytes is None:
            file_bytes = disk_bytes

    get_inputs = getattr(session, "get_inputs", None)
    if not callable(get_inputs):
        raise ValueError(
            f"Sesión ONNX inválida para {name}: falta get_inputs()."
        )
    inputs = list(get_inputs())
    if len(inputs) == 0:
        raise ValueError(
            f"Modelo VballNet incompatible ({name}): no declara ningún input."
        )
    if len(inputs) > 1:
        extra = [getattr(i, "name", "?") for i in inputs[1:]]
        raise ValueError(
            f"Modelo VballNet incompatible: {name} pide inputs extra {extra} "
            f"(recurrente tipo V1c con estado 'h0'). El adapter de CLARA solo "
            f"soporta modelos de UN input temporal grayscale [B,{SEQ_LEN},{MODEL_H},{MODEL_W}]."
        )

    get_outputs = getattr(session, "get_outputs", None)
    if not callable(get_outputs):
        raise ValueError(
            f"Sesión ONNX inválida para {name}: falta get_outputs() para verificar "
            f"el contrato de salida (canales y dtype FP32)."
        )
    outputs = list(get_outputs())
    if len(outputs) != 1:
        out_names = [getattr(o, "name", "?") for o in outputs]
        raise ValueError(
            f"Modelo VballNet incompatible: {name} declara {len(outputs)} outputs "
            f"{out_names}. El adapter de CLARA exige exactamente UN output."
        )

    inp = inputs[0]
    out = outputs[0]
    in_name = getattr(inp, "name", None)
    out_name = getattr(out, "name", None)
    in_shape = tuple(getattr(inp, "shape", ()) or ())
    out_shape = tuple(getattr(out, "shape", ()) or ())
    in_dtype = getattr(inp, "type", None)
    out_dtype = getattr(out, "type", None)

    if not in_name or not out_name:
        raise ValueError(
            f"Modelo VballNet incompatible ({name}): nombres de input/output "
            f"incompletos (in={in_name!r}, out={out_name!r})."
        )

    if in_dtype != _FP32_ORT_TYPE or out_dtype != _FP32_ORT_TYPE:
        raise ValueError(
            f"Modelo VballNet incompatible ({name}): CLARA requiere FP32 "
            f"({_FP32_ORT_TYPE}) en input y output; recibido input={in_dtype!r}, "
            f"output={out_dtype!r}."
        )

    if len(in_shape) != 4:
        raise ValueError(
            f"Modelo VballNet incompatible ({name}): input '{in_name}' tiene rango "
            f"{len(in_shape)}D ({_format_shape(in_shape)}); se requiere tensor 4D "
            f"[B,{SEQ_LEN},{MODEL_H},{MODEL_W}] (no se admiten entradas 3D/5D)."
        )
    if not _is_valid_batch_dim(in_shape[0]):
        raise ValueError(
            f"Modelo VballNet incompatible ({name}): input '{in_name}' exige "
            f"batch={in_shape[0]!r}; CLARA ejecuta batch=1 (o batch simbólico)."
        )
    if not _is_concrete_int(in_shape[1]) or int(in_shape[1]) != SEQ_LEN:
        raise ValueError(
            f"Modelo VballNet incompatible ({name}): input '{in_name}' espera "
            f"canales={in_shape[1]!r} en {_format_shape(in_shape)}; CLARA solo "
            f"soporta {SEQ_LEN} frames grayscale consecutivos (no RGB ni 3x{SEQ_LEN})."
        )
    if (not _is_concrete_int(in_shape[2]) or not _is_concrete_int(in_shape[3])
            or (int(in_shape[2]), int(in_shape[3])) != (MODEL_H, MODEL_W)):
        raise ValueError(
            f"Modelo VballNet incompatible ({name}): input '{in_name}' espera "
            f"resolución {in_shape[2]}x{in_shape[3]}, pero el adapter preprocesa "
            f"a {MODEL_H}x{MODEL_W} (los modelos Grid usan otra resolución)."
        )

    if len(out_shape) != 4:
        raise ValueError(
            f"Modelo VballNet incompatible ({name}): output '{out_name}' tiene rango "
            f"{len(out_shape)}D ({_format_shape(out_shape)}); se requiere tensor 4D "
            f"[B,C,H,W] con C={SEQ_LEN} (V1) o C={2 * SEQ_LEN} (V4c)."
        )
    if not _is_valid_batch_dim(out_shape[0]):
        raise ValueError(
            f"Modelo VballNet incompatible ({name}): output '{out_name}' tiene "
            f"batch={out_shape[0]!r}; CLARA requiere batch=1 o simbólico."
        )
    for axis_name, dim in (("H", out_shape[2]), ("W", out_shape[3])):
        if _is_concrete_int(dim) and int(dim) <= 0:
            raise ValueError(
                f"Modelo VballNet incompatible ({name}): dimensión espacial inválida "
                f"{axis_name}={dim} en output '{out_name}' {_format_shape(out_shape)}."
            )

    if "logit" in str(out_name).lower():
        raise ValueError(
            f"Modelo VballNet incompatible ({name}): el output '{out_name}' sugiere "
            f"logits sin activación; CLARA requiere mapas de probabilidad Sigmoid "
            f"directos y nunca aplica una segunda sigmoid ni infiere activaciones."
        )

    out_c = out_shape[1]
    if not _is_concrete_int(out_c) or int(out_c) not in (SEQ_LEN, 2 * SEQ_LEN):
        raise ValueError(
            f"Modelo VballNet incompatible ({name}): output '{out_name}' tiene "
            f"canales={out_c!r} en {_format_shape(out_shape)}; solo se soportan "
            f"{SEQ_LEN} planos de probabilidad (V1) o {2 * SEQ_LEN} planos "
            f"verificados (V4c: 9 prob + 9 radio)."
        )
    out_channels = int(out_c)

    if out_channels == SEQ_LEN:
        if model_contract == CONTRACT_V4C_PROB9_RADIUS9:
            raise ValueError(
                f"Contrato VballNet inconsistente ({name}): se pidió "
                f"'{CONTRACT_V4C_PROB9_RADIUS9}' (18 canales), pero el output "
                f"'{out_name}' solo tiene {out_channels} canales."
            )
        if file_sha256 == PINNED_VBALLNET_V4C_SHA256:
            raise ValueError(
                f"Modelo VballNet inconsistente ({name}): el SHA-256 corresponde a "
                f"V4c (18 canales), pero la sesión reporta {out_channels} canales."
            )
        verified_by = (
            "pinned_v1_sha256" if file_sha256 == PINNED_VBALLNET_V1_SHA256
            else ("explicit_contract" if model_contract == CONTRACT_V1_PROB9
                  else "v1_compatible_9ch")
        )
        return VballNetModelSpec(
            model_name=name,
            contract=CONTRACT_V1_PROB9,
            verified_by=verified_by,
            input_name=str(in_name),
            input_shape=in_shape,
            input_dtype=str(in_dtype),
            output_name=str(out_name),
            output_shape=out_shape,
            output_dtype=str(out_dtype),
            output_channels=out_channels,
            has_radius_maps=False,
            file_sha256=file_sha256,
            file_bytes=file_bytes,
        )

    # out_channels == 2 * SEQ_LEN (18 planos): la forma sola NO prueba semántica.
    if model_contract == CONTRACT_V1_PROB9:
        raise ValueError(
            f"Contrato VballNet inconsistente ({name}): se pidió "
            f"'{CONTRACT_V1_PROB9}' (9 canales), pero el output '{out_name}' "
            f"tiene {out_channels} canales."
        )
    if file_sha256 == PINNED_VBALLNET_V1_SHA256:
        raise ValueError(
            f"Modelo VballNet inconsistente ({name}): el SHA-256 corresponde a "
            f"V1 (9 canales), pero la sesión reporta {out_channels} canales."
        )
    if file_sha256 == PINNED_VBALLNET_V4C_SHA256:
        verified_by = "pinned_v4c_sha256"
    elif model_contract == CONTRACT_V4C_PROB9_RADIUS9:
        verified_by = "explicit_contract"
    else:
        raise ValueError(
            f"Modelo VballNet de 18 canales ambiguo/no verificado ({name}): "
            f"output '{out_name}' {_format_shape(out_shape)}. La forma [B,18,H,W] "
            f"por sí sola no demuestra que los canales 0..8 sean probabilidades "
            f"Sigmoid y 9..17 sean mapas de radio Exp. Usa el checkpoint V4c "
            f"pinneado (sha256={PINNED_VBALLNET_V4C_SHA256[:16]}...) o declara "
            f"explícitamente model_contract='{CONTRACT_V4C_PROB9_RADIUS9}'."
        )

    return VballNetModelSpec(
        model_name=name,
        contract=CONTRACT_V4C_PROB9_RADIUS9,
        verified_by=verified_by,
        input_name=str(in_name),
        input_shape=in_shape,
        input_dtype=str(in_dtype),
        output_name=str(out_name),
        output_shape=out_shape,
        output_dtype=str(out_dtype),
        output_channels=out_channels,
        has_radius_maps=True,
        file_sha256=file_sha256,
        file_bytes=file_bytes,
    )


def _check_compatible_model(session, model_path, *, model_contract=None):
    """Wrapper compatible hacia atrás que delega en inspect_vballnet_model()."""
    return inspect_vballnet_model(session, model_path, model_contract=model_contract)


def _log_vballnet_model_once(spec: VballNetModelSpec, providers, *,
                             threshold: float, input_stride: int,
                             pred_step: int, ort_device_id: int | None = None) -> None:
    """Imprime una sola línea estructurada con el contrato y configuración activos."""
    dev_suffix = f" cuda_device={int(ort_device_id)}" if ort_device_id is not None else ""
    print(
        f"[VballNet] model={spec.model_name} contract={spec.contract} "
        f"({spec.verified_by}) "
        f"in={spec.input_name}{_format_shape(spec.input_shape)}:{spec.input_dtype} "
        f"out={spec.output_name}{_format_shape(spec.output_shape)}:{spec.output_dtype} "
        f"providers={list(providers)}{dev_suffix} threshold={float(threshold)} "
        f"stride={int(input_stride)} pred_step={int(pred_step)}"
    )


def _a_entrada(gray):
    """Gris (resolución original) -> tensor de entrada del modelo."""
    resized = cv2.resize(gray, (MODEL_W, MODEL_H), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


def _preprocess_frame(frame_bgr):
    """Convierte un frame BGR a grayscale normalizado y reescalado al input del modelo."""
    return _a_entrada(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))


def _desplazamiento(anterior, actual):
    """Traslación global de `actual` respecto de `anterior`, en píxeles del
    input del modelo. Correlación de fase: subpíxel, robusta a cambios de
    iluminación y ~1 ms a 288x512."""
    (dx, dy), _ = cv2.phaseCorrelate(anterior, actual)
    return dx, dy


def _trasladar(img, dx, dy):
    """Traslación a píxel ENTERO, sin interpolación.

    Medido (ab_deshake, 2026-08-03): con warpAffine + INTER_LINEAR el
    deshake tiraba el recall de 100% a 79% en material ESTABLE. La causa
    no es el alineado sino el subpíxel: interpolar con pesos (0.7, 0.3)
    es un paso-bajo, y aplicado a 8 de cada 9 frames desdibuja el balón,
    que son 3-5 px de alta frecuencia. El error residual de redondear
    (≤0.5 px) daña mucho menos que emborronar cada frame.

    Redondear también da dead-zone gratis: en cámara fija los
    desplazamientos estimados caen a 0 y la ventana queda intacta.
    """
    dx, dy = int(round(dx)), int(round(dy))
    if dx == 0 and dy == 0:
        return img
    h, w = img.shape
    if abs(dx) >= w or abs(dy) >= h:
        return img
    # np.roll + reparación de los bordes que dieron la vuelta: replicar
    # el borde en vez de dejar contenido del lado opuesto, que sería
    # movimiento falso justo donde el modelo lo busca.
    sal = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
    if dy > 0:
        sal[:dy, :] = sal[dy:dy + 1, :]
    elif dy < 0:
        sal[dy:, :] = sal[dy - 1:dy, :]
    if dx > 0:
        sal[:, :dx] = sal[:, dx:dx + 1]
    elif dx < 0:
        sal[:, dx:] = sal[:, dx - 1:dx]
    return sal


def _alinear_ventana(grises, procesados, centro, escala_x, escala_y):
    """Alinea los SEQ_LEN frames de la ventana al frame CENTRAL."""
    ancla = procesados[centro]
    n = len(procesados)
    crudo = np.zeros((n, 2))
    for i, proc in enumerate(procesados):
        if i == centro:
            continue
        dx, dy = _desplazamiento(ancla, proc)
        crudo[i] = (-dx * escala_x, -dy * escala_y)

    if SUAVIZAR:
        t = np.arange(n, dtype=np.float64) - centro
        for eje in (0, 1):
            crudo[:, eje] = np.polyval(
                np.polyfit(t, crudo[:, eje], 2), t)
        crudo[centro] = 0.0

    salida = []
    for i, (gris, proc) in enumerate(zip(grises, procesados)):
        dx, dy = crudo[i]
        if i == centro or dx * dx + dy * dy < ZONA_MUERTA_PX ** 2:
            salida.append(proc)
        else:
            salida.append(_a_entrada(_trasladar(gris, int(round(dx)),
                                                int(round(dy)))))
    return salida


def _subpixel_offset(left, center, right):
    """Offset sub-píxel del vértice de la parábola que pasa por (left, center, right).

    `center` es el valor en el pico (argmax), así que es >= left y >= right y la
    parábola abre hacia abajo (denominador <= 0). `left`/`right` son None en el
    borde del heatmap → no refinamos en ese eje (offset 0). El resultado se acota
    a [-0.5, 0.5] (el pico real no puede caer en otra celda).
    """
    if left is None or right is None:
        return 0.0
    left = float(left)
    right = float(right)
    center = float(center)
    denom = left + right - 2.0 * center
    if abs(denom) < 1e-6:
        return 0.0
    off = 0.5 * (left - right) / denom
    return max(-0.5, min(0.5, float(off)))


def _decode_peak_scalars(
    row: np.ndarray,
    hh: int,
    hw: int,
    threshold: float,
    orig_w=None,
    orig_h=None,
    *,
    has_radius: bool = False,
):
    """Construye el dict de detección exacto a partir de los 9 escalares extraídos en GPU."""
    peak = float(row[0])
    if not math.isfinite(peak) or peak < threshold:
        return None
    y_idx = int(row[1])
    x_idx = int(row[2])
    dx = _subpixel_offset(
        float(row[3]) if x_idx > 0 else None,
        peak,
        float(row[4]) if x_idx < hw - 1 else None,
    )
    dy = _subpixel_offset(
        float(row[5]) if y_idx > 0 else None,
        peak,
        float(row[6]) if y_idx < hh - 1 else None,
    )
    x_sub = float(x_idx) + dx
    y_sub = float(y_idx) + dy

    area = int(row[7])
    radius_model = max(2.0, math.sqrt(area / math.pi)) if area > 0 else 3.0
    if orig_w is not None and orig_h is not None:
        x = x_sub * orig_w / hw
        y = y_sub * orig_h / hh
        radius = float(radius_model) * orig_w / hw
    else:
        x = x_sub
        y = y_sub
        radius = float(radius_model)

    det = {
        "x": x,
        "y": y,
        "radius": radius,
        "confidence": peak,
        "area": area,
        "peak": peak,
    }
    if has_radius:
        r_raw = float(row[8])
        if math.isfinite(r_raw) and r_raw >= 0.0:
            scale_w = float(orig_w) if orig_w is not None else float(hw)
            det["v4c_radius_px"] = r_raw * scale_w
    return det


def _mask_rectangular_bbox(mask_bool: np.ndarray | None) -> tuple[int, int, int, int] | None:
    """Devuelve `(y0, y1, x0, x1)` si `mask_bool` es un rectángulo exacto no vacío, si no None."""
    if mask_bool is None or mask_bool.ndim != 2:
        return None
    ys, xs = np.nonzero(mask_bool)
    if ys.size == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if ys.size == (y1 - y0) * (x1 - x0):
        return (y0, y1, x0, x1)
    return None


def _postprocess_heatmap(heatmap, threshold=HEATMAP_THRESHOLD,
                          orig_w=None, orig_h=None, radius_map=None,
                          valid_mask=None, *, valid_bbox=None):
    """Convierte un mapa de probabilidad del modelo en (x, y, radius) en coords originales.

    Returns None si no hay detección sobre el umbral.

    Si se provee `valid_mask` (máscara booleana 2D de `ball_valid_region` en resolución
    del heatmap), se aplica ANTES del `argmax` para que un balón botando en una cancha
    vecina con pico más alto nunca eclipse al balón en juego dentro de nuestra cancha.

    Invariante de V4c:
      - `radius_map` (si se provee) JAMÁS participa en el umbral, argmax,
        refinamiento sub-píxel, `radius`, `area` ni `peak`.
      - Solo tras aprobar el umbral sobre `heatmap`, se muestrea opcionalmente
        `radius_map[y_idx, x_idx]` en el pico entero y se escala por `orig_w`
        (o `hw` si `orig_w` es None) bajo el campo separado `v4c_radius_px`.
      - Nunca aplica una segunda sigmoid ni infiere activaciones del rango.
    """
    if heatmap.ndim != 2 or heatmap.size == 0:
        raise ValueError(
            f"Heatmap de probabilidad inválido: shape={getattr(heatmap, 'shape', None)}"
        )

    hh, hw = heatmap.shape[:2]
    y_off = 0
    x_off = 0
    eff_map = heatmap
    if valid_bbox is not None:
        y0, y1, x0, x1 = valid_bbox
        eff_map = heatmap[y0:y1, x0:x1]
        y_off, x_off = y0, x0
    elif valid_mask is not None:
        if valid_mask.shape != heatmap.shape:
            raise ValueError(
                f"valid_mask incompatible: shape={valid_mask.shape} != heatmap {heatmap.shape}"
            )
        if not np.any(valid_mask):
            return None
        eff_map = np.where(valid_mask, heatmap, -np.inf)

    # Un solo barrido: en NumPy `argmax` devuelve el índice del primer NaN si existe,
    # así que `eff_map.flat[flat_idx]` reproduce exactamente `eff_map.max()` + `argmax`.
    flat_idx = int(np.argmax(eff_map))
    peak = float(eff_map.flat[flat_idx])
    if not np.isfinite(peak) or peak < threshold:
        return None

    # Pico del cluster más fuerte dentro de la región válida: argmax entero + refinamiento sub-píxel.
    ey, ex = divmod(flat_idx, eff_map.shape[1])
    y_idx = ey + y_off
    x_idx = ex + x_off

    # Refinamiento sub-píxel: ajusta una parábola 1D a los 3 vecinos del pico en
    # cada eje y toma su vértice. Quita el ruido de cuantización (~0.5px) del
    # argmax — gratis, sin inferencia extra. NO usamos la máscara threshold*0.5
    # para el centroide: un segundo blob (reflejo, segunda jugadora) la corre del
    # pico real. La máscara queda SOLO para estimar el radio.
    dx = _subpixel_offset(heatmap[y_idx, x_idx - 1] if x_idx > 0 else None,
                          peak,
                          heatmap[y_idx, x_idx + 1] if x_idx < hw - 1 else None)
    dy = _subpixel_offset(heatmap[y_idx - 1, x_idx] if y_idx > 0 else None,
                          peak,
                          heatmap[y_idx + 1, x_idx] if y_idx < hh - 1 else None)
    x_sub = float(x_idx) + dx
    y_sub = float(y_idx) + dy

    # Estimar radio basado en cuántos píxeles superan threshold * 0.5
    mask = heatmap > (threshold * 0.5)
    area = int(mask.sum())
    if area > 0:
        radius_model = max(2.0, np.sqrt(area / np.pi))
    else:
        radius_model = 3.0

    # Reescalar usando las dimensiones REALES del mapa de probabilidad (hh, hw).
    # En 288x512 esto es idéntico a MODEL_H/MODEL_W; en salidas reescaladas
    # sintéticas mantiene la escala exacta sin desfase.
    if orig_w is not None and orig_h is not None:
        x = x_sub * orig_w / hw
        y = y_sub * orig_h / hh
        radius = float(radius_model) * orig_w / hw
    else:
        x = x_sub
        y = y_sub
        radius = float(radius_model)

    det = {
        "x": x,
        "y": y,
        "radius": radius,
        "confidence": peak,
        "area": area,
        "peak": peak,
    }
    if radius_map is not None:
        if radius_map.shape != heatmap.shape:
            raise ValueError(
                f"Mapa de radio V4c incompatible: shape={radius_map.shape} != "
                f"prob shape={heatmap.shape}"
            )
        r_raw = float(radius_map[y_idx, x_idx])
        if np.isfinite(r_raw) and r_raw >= 0.0:
            scale_w = float(orig_w) if orig_w is not None else float(hw)
            det["v4c_radius_px"] = r_raw * scale_w
    return det


def _validate_runtime_output(output, spec: VballNetModelSpec, *, expected_batch: int = 1) -> np.ndarray:
    """Valida el tensor devuelto por session.run() contra el contrato inspeccionado."""
    arr = np.asarray(output)
    if arr.dtype != np.float32:
        raise ValueError(
            f"Salida ONNX inválida en {spec.model_name}: se esperaba float32, "
            f"recibido {arr.dtype}."
        )
    if arr.ndim != 4 or arr.shape[0] != int(expected_batch) or arr.shape[1] != spec.output_channels:
        raise ValueError(
            f"Forma de salida ONNX inválida en {spec.model_name}: recibido "
            f"{tuple(arr.shape)}, esperado ({int(expected_batch)}, {spec.output_channels}, H, W)."
        )
    return arr


def build_heatmap_valid_mask(polygon_img, orig_w: int, orig_h: int,
                             heatmap_h: int = MODEL_H, heatmap_w: int = MODEL_W) -> np.ndarray | None:
    """Rasteriza un polígono `ball_valid_region` (en píxeles de imagen) a máscara `(heatmap_h, heatmap_w)`."""
    if polygon_img is None or len(polygon_img) < 3 or not orig_w or not orig_h:
        return None
    pts = np.asarray(polygon_img, dtype=np.float64).reshape(-1, 2).copy()
    pts[:, 0] *= float(heatmap_w) / float(orig_w)
    pts[:, 1] *= float(heatmap_h) / float(orig_h)
    mask = np.zeros((int(heatmap_h), int(heatmap_w)), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask.astype(bool)


def decode_vballnet_slot(output: np.ndarray, slot: int, spec: VballNetModelSpec,
                         threshold: float, orig_w=None, orig_h=None, *, batch_idx: int = 0,
                         valid_mask=None, valid_bbox=None):
    """Decodifica un plano temporal `slot` (0..SEQ_LEN-1) según el contrato validado."""
    if not 0 <= slot < SEQ_LEN:
        raise ValueError(f"Slot temporal fuera de rango: {slot} (esperado 0..{SEQ_LEN - 1})")
    heatmap = output[batch_idx, slot]
    radius_map = output[batch_idx, SEQ_LEN + slot] if spec.has_radius_maps else None
    return _postprocess_heatmap(
        heatmap, threshold=threshold, orig_w=orig_w, orig_h=orig_h,
        radius_map=radius_map, valid_mask=valid_mask, valid_bbox=valid_bbox,
    )


class _VballPrepSlot:
    """Buffer pinned uint8 `[max_batch, MODEL_H, MODEL_W]` reutilizable para preprocesado asíncrono."""

    __slots__ = ("tensor", "np")

    def __init__(self, max_batch: int, h: int, w: int, *, pin_memory: bool):
        if pin_memory:
            import torch as _t
            self.tensor = _t.empty((max_batch, h, w), dtype=_t.uint8, device="cpu", pin_memory=True)
            self.np = self.tensor.numpy()
        else:
            self.np = np.empty((max_batch, h, w), dtype=np.uint8)
            self.tensor = None


class _PreparedVballBatch:
    """Lote CPU ya convertido a gris + INTER_AREA (uint8) listo para VBallNet."""

    __slots__ = ("slot", "shapes", "n", "released")

    def __init__(self, slot: _VballPrepSlot, shapes: list[tuple[int, int]], n: int):
        self.slot = slot
        self.shapes = shapes
        self.n = int(n)
        self.released = False


class VballNetPredictor:
    def __init__(
        self,
        model_path,
        threshold=HEATMAP_THRESHOLD,
        device=None,
        pred_step=1,
        *,
        input_stride=1,
        model_contract=None,
        file_sha256=None,
        file_bytes=None,
        verbose=True,
        ort_device_id=None,
        use_trt=False,
        trt_cache_dir=None,
        batch_size=1,
    ):
        """Predictor de VballNet para procesamiento frame a frame (V1 y V4c).

        Mantiene un buffer circular contiguo de 9 frames cronológicos grayscale.
        - `pred_step=1`: una predicción central (slot 4) por ventana completa.
          `update()` devuelve `dict | None` (compatibilidad exacta con V1).
          `update_batch()` ejecuta `B` ventanas deslizantes consecutivas en un
          solo forward `[B, 9, 288, 512]` (100% idéntico matemáticamente a `pred_step=1`).
        - `pred_step=3`: ventanas completas en 0, 3, 6, ... decodificando slots
          3, 4, 5 restringidos exactamente al rango elegible [4, N-5].
        - `use_trt=True`: compila/usa un engine TensorRT nativo estrictamente FP32
          en un CUDA Stream dedicado (fallback transparente a ORT CUDA si falla).
        """
        self.pred_step = validate_pred_step(pred_step)
        self.input_stride = max(1, int(input_stride))
        self.model_path = Path(str(model_path))
        self.ort_device_id = None if ort_device_id is None else int(ort_device_id)
        self.batch_size = max(1, int(batch_size))
        self.trt_active = False
        self.trt_engine_path = None

        if use_trt:
            try:
                trt_sess = _VballNetTrtSession(
                    self.model_path,
                    max_batch=self.batch_size,
                    device_id=(0 if self.ort_device_id is None else self.ort_device_id),
                    cache_dir=trt_cache_dir,
                    file_sha256=file_sha256,
                )
                self.session = trt_sess
                self.trt_active = True
                self.trt_engine_path = trt_sess.engine_path
            except Exception as trt_err:
                print(
                    f"⚠ [VballNet TRT] No se pudo activar TensorRT FP32 ({trt_err}); "
                    "continuando con ONNX Runtime."
                )

        if not self.trt_active:
            ort_kw = {}
            if self.ort_device_id is not None:
                ort_kw["device_id"] = self.ort_device_id
            self.session = device_utils.make_ort_session(
                model_path, prefer=device, **ort_kw
            )
        self.model_spec = inspect_vballnet_model(
            self.session,
            model_path,
            model_contract=model_contract,
            file_sha256=file_sha256,
            file_bytes=file_bytes,
        )
        self.input_name = self.model_spec.input_name
        self.output_name = self.model_spec.output_name
        self.threshold = float(threshold)
        self.providers = (
            list(self.session.get_providers())
            if hasattr(self.session, "get_providers") else []
        )
        self._supports_dynamic_batch = _dim_is_dynamic_batch(self.model_spec.input_shape[0])
        self._compact = (
            _os.environ.get("CLARA_VBALLNET_COMPACT", "1") != "0"
            and self.trt_active and self._supports_dynamic_batch
            and self.model_spec.has_radius_maps and self.input_stride == self.pred_step == 1
        )
        self.compact_windows = 0
        self.compact_batches = 0
        self._batch_buf: np.ndarray | None = None
        self._prep_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=min(4, self.batch_size), thread_name_prefix="vball-pre")
            if self.batch_size > 1 else None
        )
        self._tls = threading.local()
        self._prep_slots: list[_VballPrepSlot] | None = None
        self._free_prep_slots: queue.Queue | None = None
        self._prep_slot_cap = 0

        # Anillo con copia contigua: cada ventana de nueve planos es una vista
        # C-contigua. Solo se escribe el plano nuevo en vez de apilar los nueve.
        self._planes = np.empty((2 * SEQ_LEN, MODEL_H, MODEL_W), dtype=np.float32)
        self._planes_u8 = np.empty((2 * SEQ_LEN, MODEL_H, MODEL_W), dtype=np.uint8)
        self._planes_f32_dirty: set[int] = set()
        self._gpu_ring_synced = False
        self._next = 0
        self.buffer_indices = []
        self._buffer_shapes = []
        self.center = SEQ_LEN // 2

        # Contadores exactos (excluyen warmup; incluyen EOF flush)
        self.admitted_frames = 0
        self.forward_calls = 0
        self.eligible_frames = 0
        self.distinct_detections = 0

        # Estado para paso 3 (frontera pendiente, solapes deterministas y flush único)
        self._last_evaluated_admitted = -1
        self._pending_boundary = None  # tuple(admitted_idx, det_or_None) | None
        self._flushed = False
        self._valid_mask = None        # máscara opcional de ball_valid_region en (MODEL_H, MODEL_W)
        self._valid_mask_empty = False
        self._valid_bbox = None        # (y0, y1, x0, x1) si _valid_mask es rectángulo exacto

        if verbose:
            _log_vballnet_model_once(
                self.model_spec,
                self.providers,
                threshold=self.threshold,
                input_stride=self.input_stride,
                pred_step=self.pred_step,
                ort_device_id=self.ort_device_id,
            )

    def set_valid_region(self, polygon_img, orig_w: int, orig_h: int) -> None:
        """Restringe el `argmax` del heatmap al polígono `ball_valid_region` de nuestra cancha."""
        mask = build_heatmap_valid_mask(
            polygon_img, int(orig_w), int(orig_h), MODEL_H, MODEL_W
        )
        self._valid_mask = mask
        self._valid_mask_empty = bool(mask is not None and not np.any(mask))
        self._valid_bbox = _mask_rectangular_bbox(mask)
        if hasattr(self.session, "set_valid_mask"):
            self.session.set_valid_mask(mask)

    def model_metadata(self) -> dict:
        """Metadatos serializables del modelo/contrato validado."""
        meta = self.model_spec.to_metadata_dict()
        meta["providers"] = list(self.providers)
        if self.ort_device_id is not None:
            meta["ort_device_id"] = int(self.ort_device_id)
        if self.trt_active:
            meta["trt_active"] = True
            if self.trt_engine_path is not None:
                meta["trt_engine"] = Path(self.trt_engine_path).name
        if self.batch_size > 1:
            meta["batch_size"] = int(self.batch_size)
        meta["threshold"] = float(self.threshold)
        meta["input_stride"] = int(self.input_stride)
        meta["pred_step"] = int(self.pred_step)
        return meta

    def close(self) -> None:
        pool = getattr(self, "_prep_pool", None)
        self._prep_pool = None
        if pool is not None:
            pool.shutdown(wait=True)
        sess = getattr(self, "session", None)
        self.session = None
        if sess is not None and hasattr(sess, "close"):
            try:
                sess.close()
            except Exception:
                pass
        self._prep_slots = None
        self._free_prep_slots = None
        self._planes = None
        self._planes_u8 = None
        self._batch_buf = None
        self._valid_mask = None
        tls = getattr(self, "_tls", None)
        if tls is not None and hasattr(tls, "gray_buf"):
            try:
                delattr(tls, "gray_buf")
            except Exception:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def warmup(self):
        """Calienta la sesión (TensorRT FP32 u ORT CUDA) sin avanzar el anillo ni los contadores del video."""
        get_providers = getattr(self.session, "get_providers", None)
        providers_now = list(get_providers()) if callable(get_providers) else []
        is_trt = bool(getattr(self, "trt_active", False))
        is_cuda = is_trt or ("CUDAExecutionProvider" in providers_now)
        if not is_cuda:
            return False
        warm_b = (
            self.batch_size
            if (getattr(self, "_supports_dynamic_batch", False) and self.batch_size > 1)
            else 1
        )
        compact = is_trt and getattr(self, "_compact", False)
        if compact:
            self.session.compact_input(warm_b).fill(0)
        else:
            dummy = np.zeros((warm_b, SEQ_LEN, MODEL_H, MODEL_W), dtype=self._planes.dtype)
        for _ in range(2):
            if compact:
                self.session._execute(warm_b, compact=True)
            else:
                self.session.run(None, {self.input_name: dummy})
            if callable(get_providers):
                self.providers = list(get_providers())
            if not is_trt and "CUDAExecutionProvider" not in self.providers:
                raise RuntimeError(f"ORT desactivó CUDA durante el warmup. Activo: {self.providers}")
        self._gpu_ring_synced = False
        return True

    def _ensure_planes_f32(self) -> None:
        # Los cuadros recuperados tras Spot pueden existir únicamente en FP32.
        for i in self._planes_f32_dirty:
            np.divide(self._planes_u8[i], 255.0, out=self._planes[i], dtype=np.float32)
            self._planes[i + SEQ_LEN] = self._planes[i]
        self._planes_f32_dirty.clear()

    def _run_current_window(self) -> np.ndarray:
        self._ensure_planes_f32()
        input_tensor = self._planes[None, self._next:self._next + SEQ_LEN]
        raw_out = self.session.run(None, {self.input_name: input_tensor})[0]
        self.forward_calls += 1
        return _validate_runtime_output(raw_out, self.model_spec, expected_batch=1)

    def _push_preprocessed(self, proc: np.ndarray, frame_idx: int, shape_hw: tuple[int, int]):
        if self._flushed:
            raise RuntimeError(
                "VballNetPredictor.update() llamado después de flush()."
            )
        self._ensure_planes_f32()
        self._planes[self._next] = proc
        self._planes[self._next + SEQ_LEN] = proc
        self._next = (self._next + 1) % SEQ_LEN
        self.buffer_indices.append(int(frame_idx))
        self._buffer_shapes.append((int(shape_hw[0]), int(shape_hw[1])))
        if len(self.buffer_indices) > SEQ_LEN:
            self.buffer_indices.pop(0)
            self._buffer_shapes.pop(0)
        self.admitted_frames += 1
        self._gpu_ring_synced = False

    def _push_preprocessed_u8(self, proc_u8: np.ndarray, frame_idx: int, shape_hw: tuple[int, int]):
        if self._flushed:
            raise RuntimeError(
                "VballNetPredictor.update() llamado después de flush()."
            )
        self._planes_u8[self._next] = proc_u8
        self._planes_u8[self._next + SEQ_LEN] = proc_u8
        self._planes_f32_dirty.add(self._next)
        self._next = (self._next + 1) % SEQ_LEN
        self.buffer_indices.append(int(frame_idx))
        self._buffer_shapes.append((int(shape_hw[0]), int(shape_hw[1])))
        if len(self.buffer_indices) > SEQ_LEN:
            self.buffer_indices.pop(0)
            self._buffer_shapes.pop(0)
        self.admitted_frames += 1

    def _ensure_prep_slots(self, min_cap: int) -> queue.Queue:
        cap = max(int(min_cap), int(self.batch_size))
        if getattr(self, "_free_prep_slots", None) is None or self._prep_slot_cap < cap:
            use_pin = False
            if self.trt_active:
                try:
                    import torch as _t
                    use_pin = bool(_t.cuda.is_available() and str(getattr(self.session, "device", "")).startswith("cuda"))
                except Exception:
                    use_pin = False
            slots = [_VballPrepSlot(cap, MODEL_H, MODEL_W, pin_memory=use_pin) for _ in range(4)]
            free_q: queue.Queue = queue.Queue(maxsize=len(slots))
            for s in slots:
                free_q.put(s)
            self._prep_slots = slots
            self._free_prep_slots = free_q
            self._prep_slot_cap = cap
        return self._free_prep_slots

    def _preprocess_to_u8(self, frame_bgr: np.ndarray, dst_u8: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        gray_buf = getattr(self._tls, "gray_buf", None)
        if gray_buf is None or gray_buf.shape != (h, w):
            gray_buf = np.empty((h, w), dtype=np.uint8)
            self._tls.gray_buf = gray_buf
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY, dst=gray_buf)
        cv2.resize(gray_buf, (MODEL_W, MODEL_H), dst=dst_u8, interpolation=cv2.INTER_AREA)

    def prepare_batch(
        self,
        frames: list[np.ndarray],
        *,
        abort_event: threading.Event | None = None,
    ) -> _PreparedVballBatch:
        """Convierte y reescala un lote a uint8 `(n, MODEL_H, MODEL_W)` sobre un slot pinned libre."""
        n = len(frames)
        free_q = self._ensure_prep_slots(max(1, n))
        while True:
            if abort_event is not None and abort_event.is_set():
                raise RuntimeError("Preparación de lote VBallNet cancelada por error en el pipeline")
            try:
                slot = free_q.get(timeout=0.05)
                break
            except queue.Empty:
                continue
        try:
            shapes = [(int(f.shape[0]), int(f.shape[1])) for f in frames]
            dst = slot.np
            if n > 1 and self._prep_pool is not None:
                def _one(pair):
                    idx, img = pair
                    self._preprocess_to_u8(img, dst[idx])

                list(self._prep_pool.map(_one, enumerate(frames)))
            else:
                for idx, img in enumerate(frames):
                    self._preprocess_to_u8(img, dst[idx])
        except BaseException:
            free_q.put(slot)
            raise
        return _PreparedVballBatch(slot, shapes, n)

    def release_prepared(self, prepared: _PreparedVballBatch | None) -> None:
        """Devuelve un slot uint8 al pool de forma idempotente."""
        if prepared is None or prepared.released:
            return
        prepared.released = True
        free_q = getattr(self, "_free_prep_slots", None)
        if free_q is not None:
            free_q.put(prepared.slot)

    def _push_frame(self, frame, frame_idx):
        self._push_preprocessed(
            _preprocess_frame(frame), int(frame_idx), (int(frame.shape[0]), int(frame.shape[1]))
        )

    def _release_pending_if_eligible(self, max_eligible_admitted: int, emitted: list):
        if self._pending_boundary is None:
            return
        pend_adm, pend_det = self._pending_boundary
        if pend_adm <= max_eligible_admitted:
            self._pending_boundary = None
            self.eligible_frames += 1
            if pend_det is not None:
                self.distinct_detections += 1
                emitted.append(pend_det)

    def _decode_window_step3(self, output: np.ndarray, window_start_admitted: int,
                             max_eligible_admitted: int, emitted: list,
                             *, allow_pending: bool):
        """Decodifica slots 3, 4, 5 de una ventana completa respetando elegibilidad y solapes.

        Nunca reemplaza una posición ya evaluada (incluso si fue miss).
        """
        for slot in (3, 4, 5):
            adm_idx = window_start_admitted + slot
            if adm_idx < self.center:
                # Índice < 4: nunca elegible (no hay 4 frames de contexto pasado)
                continue
            if adm_idx <= self._last_evaluated_admitted:
                # Solape determinista: ya evaluado en una ventana previa (hit o miss)
                continue
            if adm_idx > max_eligible_admitted and not allow_pending:
                # Fuera del rango elegible final [4, N-5] en EOF
                continue

            orig_h, orig_w = self._buffer_shapes[slot]
            if self._valid_mask_empty:
                det = None
            else:
                det = decode_vballnet_slot(
                    output, slot, self.model_spec, self.threshold, orig_w, orig_h,
                    valid_mask=self._valid_mask, valid_bbox=self._valid_bbox,
                )
            if det is not None:
                det["frame"] = self.buffer_indices[slot]

            self._last_evaluated_admitted = adm_idx
            if adm_idx <= max_eligible_admitted:
                self.eligible_frames += 1
                if det is not None:
                    self.distinct_detections += 1
                    emitted.append(det)
            else:
                # Slot 5 (adm_idx == m - 4): retener hasta que llegue 1 frame más
                self._pending_boundary = (adm_idx, det)

    def update_many(self, frame, frame_idx) -> list[dict]:
        """Procesa un frame admitido y devuelve una lista ordenada de 0, 1 o más detecciones."""
        self._push_frame(frame, frame_idx)
        m = self.admitted_frames
        max_eligible = m - 1 - self.center  # == m - 5

        if self.pred_step == 1:
            if len(self.buffer_indices) < SEQ_LEN:
                return []
            output = self._run_current_window()
            orig_h, orig_w = self._buffer_shapes[self.center]
            if self._valid_mask_empty:
                det = None
            else:
                det = decode_vballnet_slot(
                    output, self.center, self.model_spec, self.threshold, orig_w, orig_h,
                    valid_mask=self._valid_mask, valid_bbox=self._valid_bbox,
                )
            self.eligible_frames += 1
            self._last_evaluated_admitted = max_eligible
            if det is not None:
                det["frame"] = self.buffer_indices[self.center]
                self.distinct_detections += 1
                return [det]
            return []

        # pred_step == 3
        emitted: list[dict] = []
        # 1. Liberar cualquier predicción de frontera que acaba de entrar al rango elegible
        self._release_pending_if_eligible(max_eligible, emitted)

        # 2. Correr ventanas regulares iniciadas en 0, 3, 6, ... (completadas en m=9, 12, 15, ...)
        if len(self.buffer_indices) == SEQ_LEN and (m - SEQ_LEN) % 3 == 0:
            window_start = m - SEQ_LEN
            output = self._run_current_window()
            self._decode_window_step3(
                output, window_start, max_eligible, emitted, allow_pending=True
            )
        return emitted

    def update_prepared_batch(
        self,
        prepared: _PreparedVballBatch,
        frame_indices: list[int],
    ) -> list[list[dict]]:
        """Ejecuta VBallNet sobre un lote ya preprocesado (`prepare_batch`) y recicla el slot."""
        try:
            n = prepared.n
            if n == 0:
                return []
            if n != len(frame_indices):
                raise ValueError("frames y frame_indices deben tener la misma longitud")
            if n > 1 and not self._supports_dynamic_batch:
                raise ValueError("El modelo requiere lote fijo de 1. Usa update_batch para procesarlo en serie.")
            per_frame: list[list[dict]] = [[] for _ in range(n)]
            u8_arr = prepared.slot.np[:n]
            shapes = prepared.shapes

            use_ring_decode = (
                self._compact
                and n <= self.session.max_batch
                and hasattr(self.session, "execute_ring_and_decode")
            )

            if use_ring_decode:
                hist = SEQ_LEN - 1
                win_meta: list[tuple[int, int, int, int]] = []
                seed_planes: np.ndarray | None = None
                for j, (shape_hw, fidx) in enumerate(zip(shapes, frame_indices)):
                    if not self._gpu_ring_synced and len(self.buffer_indices) >= hist and not win_meta:
                        # Capturar los 8 planos previos exactos ANTES de sobreescribir el plano más viejo.
                        self._ensure_planes_f32()
                        if len(self.buffer_indices) == hist:
                            start_ring = (self._next - hist) % SEQ_LEN
                        else:
                            # len == SEQ_LEN: los 8 más recientes están en [self._next + 1 : self._next + SEQ_LEN]
                            start_ring = (self._next + 1) % SEQ_LEN
                        seed_planes = self._planes[start_ring:start_ring + hist].copy()
                    self._push_preprocessed_u8(u8_arr[j], int(fidx), shape_hw)
                    if len(self.buffer_indices) == SEQ_LEN:
                        orig_h, orig_w = self._buffer_shapes[self.center]
                        win_meta.append((j, self.buffer_indices[self.center], orig_h, orig_w))

                w_count = len(win_meta)
                if w_count == 0:
                    return per_frame

                import torch as _t
                u8_tensor = (
                    prepared.slot.tensor
                    if prepared.slot.tensor is not None
                    else _t.from_numpy(prepared.slot.np)
                )
                scalars = self.session.execute_ring_and_decode(
                    u8_tensor,
                    w_count,
                    start_offset=n - w_count,
                    seed_planes=seed_planes,
                    threshold=self.threshold,
                    has_radius=self.model_spec.has_radius_maps,
                )
                self._gpu_ring_synced = True
                self.compact_windows += w_count
                self.compact_batches += 1
                self.forward_calls += 1

                hh = int(self.session._out_gpu.shape[2])
                hw = int(self.session._out_gpu.shape[3])
                for w_idx, (out_pos, center_fidx, orig_h, orig_w) in enumerate(win_meta):
                    det = (
                        None if scalars is None else _decode_peak_scalars(
                            scalars[w_idx], hh, hw, self.threshold, orig_w, orig_h,
                            has_radius=self.model_spec.has_radius_maps,
                        )
                    )
                    self.eligible_frames += 1
                    self._last_evaluated_admitted = self.admitted_frames - (n - out_pos) - self.center
                    if det is not None:
                        det["frame"] = center_fidx
                        self.distinct_detections += 1
                        per_frame[out_pos].append(det)
                return per_frame

            # Ruta estándar (non-compact, ORT CUDA/CPU, o lote > max_batch)
            procs = u8_arr.astype(np.float32) / 255.0
            unique = None
            if self._compact and n <= self.session.max_batch:
                unique = self.session.compact_input(n)
            elif self._batch_buf is None or self._batch_buf.shape[0] < n:
                self._batch_buf = np.empty((max(n, self.batch_size), SEQ_LEN, MODEL_H, MODEL_W), dtype=np.float32)

            win_meta = []
            for j, (shape_hw, fidx) in enumerate(zip(shapes, frame_indices)):
                proc = procs[j]
                self._push_preprocessed(proc, int(fidx), shape_hw)
                if len(self.buffer_indices) == SEQ_LEN:
                    w_idx = len(win_meta)
                    if unique is None:
                        self._batch_buf[w_idx] = self._planes[self._next:self._next + SEQ_LEN]
                    elif w_idx == 0:
                        unique[:SEQ_LEN] = self._planes[self._next:self._next + SEQ_LEN]
                    else:
                        unique[SEQ_LEN - 1 + w_idx] = proc
                    orig_h, orig_w = self._buffer_shapes[self.center]
                    win_meta.append((j, self.buffer_indices[self.center], orig_h, orig_w))

            w_count = len(win_meta)
            if w_count == 0:
                return per_frame

            if unique is not None:
                output = self.session._execute(w_count, compact=True)
                self.compact_windows += w_count
                self.compact_batches += 1
            else:
                raw_out = self.session.run(None, {self.input_name: self._batch_buf[:w_count]})[0]
                output = _validate_runtime_output(raw_out, self.model_spec, expected_batch=w_count)
            self.forward_calls += 1

            for w_idx, (out_pos, center_fidx, orig_h, orig_w) in enumerate(win_meta):
                if self._valid_mask_empty:
                    det = None
                elif unique is not None:
                    det = _postprocess_heatmap(
                        output[w_idx, 0], threshold=self.threshold, orig_w=orig_w, orig_h=orig_h,
                        radius_map=output[w_idx, 1], valid_mask=self._valid_mask,
                        valid_bbox=self._valid_bbox,
                    )
                else:
                    det = decode_vballnet_slot(
                        output, self.center, self.model_spec, self.threshold, orig_w, orig_h,
                        batch_idx=w_idx, valid_mask=self._valid_mask, valid_bbox=self._valid_bbox,
                    )
                self.eligible_frames += 1
                self._last_evaluated_admitted = self.admitted_frames - (n - out_pos) - self.center
                if det is not None:
                    det["frame"] = center_fidx
                    self.distinct_detections += 1
                    per_frame[out_pos].append(det)

            return per_frame
        finally:
            self.release_prepared(prepared)

    def update_batch(self, frames: list[np.ndarray], frame_indices: list[int]) -> list[list[dict]]:
        """Procesa un lote cronológico de frames con ventanas deslizantes en UN solo forward `[W, 9, 288, 512]`.

        Devuelve `per_frame` de longitud `len(frames)` donde `per_frame[j]` es la lista
        exacta de detecciones emitidas al admitir `frames[j]` — 100% idéntico a llamar
        `update_many(frames[j], frame_indices[j])` frame a frame (cero cuadros saltados).
        """
        n = len(frames)
        if n == 0:
            return []
        if n != len(frame_indices):
            raise ValueError("frames y frame_indices deben tener la misma longitud")
        if self.pred_step != 1 or n == 1 or not self._supports_dynamic_batch:
            return [self.update_many(f, i) for f, i in zip(frames, frame_indices)]

        prepared = self.prepare_batch(frames)
        return self.update_prepared_batch(prepared, frame_indices)

    def update(self, frame, frame_idx):
        """Procesa un frame admitido.

        - Con `pred_step=1`: preserva exactamente la firma pública histórica
          (`dict | None`, devolviendo `None` durante inicialización y misses).
        - Con `pred_step=3`: devuelve `list[dict]` (0, 1 o 2 detecciones ordenadas).
        """
        dets = self.update_many(frame, frame_idx)
        if self.pred_step == 1:
            return dets[0] if dets else None
        return dets

    def replay_step1(self, frame, frame_idx, detections, *, materialize_pixels: bool = True):
        """Recrear el anillo de nueve cuadros sin inferencia ni doble conteo.

        Con `materialize_pixels=False` (cuadros anteriores a `resume_at - SEQ_LEN`),
        valida y avanza los contadores exactos en O(1) sin ejecutar BGR→gris ni resize.
        """
        if self.pred_step != 1 or self.input_stride != 1 or frame_idx != self.admitted_frames:
            raise ValueError("Checkpoint VballNet fuera de secuencia")
        eligible = frame_idx >= SEQ_LEN - 1
        if detections and (not eligible or len(detections) != 1
                           or detections[0]["frame"] != frame_idx - self.center):
            raise ValueError("Checkpoint VballNet con detección desfasada")
        if materialize_pixels:
            self._push_frame(frame, frame_idx)
        else:
            self._next = (self._next + 1) % SEQ_LEN
            self.buffer_indices.append(int(frame_idx))
            self._buffer_shapes.append((int(frame.shape[0]), int(frame.shape[1])))
            if len(self.buffer_indices) > SEQ_LEN:
                self.buffer_indices.pop(0)
                self._buffer_shapes.pop(0)
            self.admitted_frames += 1
        if eligible:
            self.eligible_frames += 1
            self._last_evaluated_admitted = frame_idx - self.center
            self.distinct_detections += len(detections)

    def flush(self) -> list[dict]:
        """Drena predicciones pendientes en EOF de forma idempotente.

        Para `pred_step=3`, si quedaron índices elegibles en [4, N-5] sin cubrir
        por las ventanas regulares (ocurre exactamente cuando N >= 9 y N % 3 == 2),
        procesa UNA vez la última ventana completa [N-9 .. N-1] y descarta
        cualquier predicción de frontera fuera de [4, N-5].
        Llamadas repetidas devuelven siempre `[]`.
        """
        if self._flushed:
            return []
        self._flushed = True

        if self.pred_step == 1 or self.admitted_frames < SEQ_LEN:
            self._pending_boundary = None
            return []

        m = self.admitted_frames
        max_eligible = m - 1 - self.center  # == N - 5
        emitted: list[dict] = []

        # Si hubiera una predicción pendiente dentro de [4, N-5], liberarla;
        # si cayó en N-4 (> N-5), descartarla sin contarla como elegible.
        self._release_pending_if_eligible(max_eligible, emitted)
        self._pending_boundary = None

        # Solo ejecutar la última ventana completa si falta algún índice elegible
        if self._last_evaluated_admitted < max_eligible:
            window_start = m - SEQ_LEN
            output = self._run_current_window()
            self._decode_window_step3(
                output, window_start, max_eligible, emitted, allow_pending=False
            )
        return emitted


def detect_balls_with_metadata(
    video_path,
    model_path,
    threshold=HEATMAP_THRESHOLD,
    stride=1,
    verbose=True,
    device=None,
    deshake=False,
    pred_step=1,
    *,
    model_contract=None,
    file_sha256=None,
    file_bytes=None,
) -> tuple[list[dict], dict]:
    """Corre VballNet offline sobre un video y devuelve `(detections, metadata)`.

    Usa exactamente la misma descripción validada del modelo y el mismo decodificador
    que `VballNetPredictor`.
    """
    eff_step = validate_pred_step(pred_step)
    eff_stride = max(1, int(stride))
    if deshake and eff_step != 1:
        raise ValueError(
            "deshake=True solo está soportado con pred_step=1 porque "
            "_alinear_ventana alinea los planos no centrales al frame central."
        )

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modelo VballNet no encontrado en {model_path}. "
            f"Descárgalo de https://github.com/asigatchov/fast-volleyball-tracking-inference"
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No pude abrir video: {video_path}")

    try:
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not deshake:
            predictor = VballNetPredictor(
                model_path,
                threshold=threshold,
                device=device,
                pred_step=eff_step,
                input_stride=eff_stride,
                model_contract=model_contract,
                file_sha256=file_sha256,
                file_bytes=file_bytes,
                verbose=verbose,
            )
            try:
                if verbose:
                    print(
                        f"[VballNet] Video: {orig_w}x{orig_h}, {total} frames "
                        f"(stride={eff_stride}, pred_step={eff_step})"
                    )

                detections = []
                frame_idx = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if eff_stride > 1 and frame_idx % eff_stride != 0:
                        frame_idx += 1
                        continue
                    emitted = predictor.update_many(frame, frame_idx)
                    if emitted:
                        detections.extend(emitted)
                    frame_idx += 1
                    if verbose and frame_idx % 500 == 0:
                        print(
                            f"[VballNet] frame {frame_idx}/{total} | "
                            f"detecciones: {len(detections)}"
                        )
                flushed = predictor.flush()
                if flushed:
                    detections.extend(flushed)

                expected_frames = int(total) if total > 0 else None
                decoded_frames = int(frame_idx)
                if expected_frames is not None:
                    decode_complete = bool(decoded_frames == expected_frames and decoded_frames > 0)
                else:
                    decode_complete = None

                meta = {
                    "model_meta": predictor.model_metadata(),
                    "decoded_frames": decoded_frames,
                    "expected_frames": expected_frames,
                    "decode_complete": decode_complete,
                    "admitted_frames": int(predictor.admitted_frames),
                    "eligible_frames": int(predictor.eligible_frames),
                    "forward_calls": int(predictor.forward_calls),
                    "distinct_detections": int(predictor.distinct_detections),
                }
                if verbose:
                    rate = len(detections) / max(predictor.eligible_frames, 1) * 100
                    print(
                        f"[VballNet] ✓ {len(detections)} balones / "
                        f"{predictor.eligible_frames} frames elegibles "
                        f"({rate:.1f}%, {predictor.forward_calls} forwards) "
                        f"— video={frame_idx} frames"
                    )
                return detections, meta
            finally:
                predictor.close()

        # Ruta deshake=True (solo pred_step=1): usa el mismo contrato/decodificador
        session = device_utils.make_ort_session(model_path, prefer=device)
        spec = inspect_vballnet_model(
            session,
            model_path,
            model_contract=model_contract,
            file_sha256=file_sha256,
            file_bytes=file_bytes,
        )
        providers = (
            list(session.get_providers())
            if hasattr(session, "get_providers") else []
        )
        if verbose:
            _log_vballnet_model_once(
                spec,
                providers,
                threshold=float(threshold),
                input_stride=eff_stride,
                pred_step=eff_step,
            )
            print(
                f"[VballNet] Video: {orig_w}x{orig_h}, {total} frames "
                f"(stride={eff_stride}, pred_step={eff_step}, deshake=True)"
            )

        detections = []
        buffer = []
        buffer_indices = []
        grises = []
        escala_x = orig_w / MODEL_W
        escala_y = orig_h / MODEL_H
        frame_idx = 0
        admitted = 0
        evaluated = 0
        center = SEQ_LEN // 2

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if eff_stride > 1 and frame_idx % eff_stride != 0:
                frame_idx += 1
                continue

            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            proc = _a_entrada(gris)
            grises.append(gris)
            if len(grises) > SEQ_LEN:
                grises.pop(0)
            buffer.append(proc)
            buffer_indices.append(frame_idx)
            if len(buffer) > SEQ_LEN:
                buffer.pop(0)
                buffer_indices.pop(0)
            admitted += 1

            if len(buffer) == SEQ_LEN:
                ventana = _alinear_ventana(grises, buffer, center,
                                           escala_x, escala_y)
                input_tensor = np.stack(ventana, axis=0)[np.newaxis, ...]
                raw_out = session.run(None, {spec.input_name: input_tensor})[0]
                output = _validate_runtime_output(raw_out, spec)
                evaluated += 1

                det = decode_vballnet_slot(
                    output, center, spec, float(threshold), orig_w, orig_h
                )
                if det is not None:
                    det["frame"] = buffer_indices[center]
                    detections.append(det)

            frame_idx += 1
            if verbose and frame_idx % 500 == 0:
                print(
                    f"[VballNet] frame {frame_idx}/{total} | "
                    f"detecciones: {len(detections)}"
                )

        expected_frames = int(total) if total > 0 else None
        decoded_frames = int(frame_idx)
        if expected_frames is not None:
            decode_complete = bool(decoded_frames == expected_frames and decoded_frames > 0)
        else:
            decode_complete = None

        model_meta = spec.to_metadata_dict()
        model_meta["providers"] = providers
        model_meta["threshold"] = float(threshold)
        model_meta["input_stride"] = eff_stride
        model_meta["pred_step"] = eff_step
        meta = {
            "model_meta": model_meta,
            "decoded_frames": decoded_frames,
            "expected_frames": expected_frames,
            "decode_complete": decode_complete,
            "admitted_frames": int(admitted),
            "eligible_frames": int(evaluated),
            "forward_calls": int(evaluated),
            "distinct_detections": int(len(detections)),
        }
        if verbose:
            rate = len(detections) / max(evaluated, 1) * 100
            print(
                f"[VballNet] ✓ {len(detections)} balones / {evaluated} frames "
                f"evaluados ({rate:.1f}%) — video={frame_idx} frames"
            )
        return detections, meta
    finally:
        cap.release()


def detect_balls(video_path, model_path, threshold=HEATMAP_THRESHOLD,
                 stride=1, verbose=True, device=None, deshake=False,
                 pred_step=1, *, model_contract=None):
    """
    Corre VballNet en un video y devuelve detecciones de balón frame por frame.

    Args:
        video_path: ruta al video .mp4
        model_path: ruta al modelo VballNet .onnx
        device: prefer de dispositivo (auto|cpu|gpu|cuda|openvino|dml|...).
        threshold: umbral del heatmap (0-1). Default 0.5.
        stride: 1 evalúa todos los frames; >1 alimenta el buffer de 9 frames
            sólo cada N frames del video.
        deshake: alinea los 9 frames de cada ventana al central antes de
            inferir (solo soportado con pred_step=1). OPT-IN: default False.
        pred_step: paso de predicción temporal (1=central por ventana,
            3=ventanas cada 3 frames decodificando slots 3,4,5). Default 1.
        model_contract: contrato explícito opcional para modelos no pinneados.
        verbose: imprimir progreso.

    Returns:
        List of {"frame": int, "x": float, "y": float, "radius": float,
                 "confidence": float, "area": int, "peak": float, ...}
    """
    detections, _ = detect_balls_with_metadata(
        video_path,
        model_path,
        threshold=threshold,
        stride=stride,
        verbose=verbose,
        device=device,
        deshake=deshake,
        pred_step=pred_step,
        model_contract=model_contract,
    )
    return detections


def load_balls_from_csv(csv_path):
    """
    Lee un ball.csv generado por el repo asigatchov directamente.
    Útil si ya pre-procesaste el video por separado.

    Formato esperado: Frame,Visibility,X,Y,Radius
    """
    detections = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["Visibility"]) == 1:
                detections.append({
                    "frame": int(row["Frame"]),
                    "x": float(row["X"]),
                    "y": float(row["Y"]),
                    "radius": float(row["Radius"]),
                    "confidence": 1.0,
                })
    return detections


if __name__ == "__main__":
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    p = argparse.ArgumentParser(description="VballNet ball detector standalone")
    p.add_argument("video")
    p.add_argument("--model", required=True, help="Ruta al .onnx de VballNet")
    p.add_argument("--out", default="vballnet_detections.csv",
                   help="CSV de salida")
    p.add_argument("--threshold", type=float, default=HEATMAP_THRESHOLD)
    p.add_argument("--stride", type=int, default=1,
                   help="Submuestreo del buffer (1=todos los frames). "
                        "Subir reduce inferencias y RAM a costa de recall.")
    p.add_argument("--pred-step", type=int, choices=[1, 3], default=1,
                   help="Paso de predicción temporal (1=ventana por frame, "
                        "3=avance de 3 frames decodificando slots 3,4,5).")
    p.add_argument("--deshake", action="store_true",
                   help="Alinea cada ventana al frame central (solo pred-step=1).")
    a = p.parse_args()

    # Reparto iGPU+CPU FIJO (device_utils): no se elige el dispositivo.
    dets = detect_balls(a.video, a.model, threshold=a.threshold,
                        stride=a.stride, device=None, deshake=a.deshake,
                        pred_step=a.pred_step)

    with open(a.out, "w", newline="") as f:
        campos = list(dets[0].keys()) if dets else [
            "frame", "x", "y", "radius", "confidence"]
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(dets)
    print(f"✓ Guardado en {a.out}")
