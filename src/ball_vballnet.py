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
from dataclasses import dataclass
import hashlib
import os as _os
from pathlib import Path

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
                             pred_step: int) -> None:
    """Imprime una sola línea estructurada con el contrato y configuración activos."""
    print(
        f"[VballNet] model={spec.model_name} contract={spec.contract} "
        f"({spec.verified_by}) "
        f"in={spec.input_name}{_format_shape(spec.input_shape)}:{spec.input_dtype} "
        f"out={spec.output_name}{_format_shape(spec.output_shape)}:{spec.output_dtype} "
        f"providers={list(providers)} threshold={float(threshold)} "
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


def _postprocess_heatmap(heatmap, threshold=HEATMAP_THRESHOLD,
                          orig_w=None, orig_h=None, radius_map=None):
    """Convierte un mapa de probabilidad del modelo en (x, y, radius) en coords originales.

    Returns None si no hay detección sobre el umbral.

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

    peak = float(heatmap.max())
    if not np.isfinite(peak) or peak < threshold:
        return None

    # Pico del cluster más fuerte: argmax entero + refinamiento sub-píxel.
    y_idx, x_idx = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    hh, hw = heatmap.shape[:2]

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


def _validate_runtime_output(output, spec: VballNetModelSpec) -> np.ndarray:
    """Valida el tensor devuelto por session.run() contra el contrato inspeccionado."""
    arr = np.asarray(output)
    if arr.dtype != np.float32:
        raise ValueError(
            f"Salida ONNX inválida en {spec.model_name}: se esperaba float32, "
            f"recibido {arr.dtype}."
        )
    if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[1] != spec.output_channels:
        raise ValueError(
            f"Forma de salida ONNX inválida en {spec.model_name}: recibido "
            f"{tuple(arr.shape)}, esperado (1, {spec.output_channels}, H, W)."
        )
    return arr


def decode_vballnet_slot(output: np.ndarray, slot: int, spec: VballNetModelSpec,
                         threshold: float, orig_w=None, orig_h=None):
    """Decodifica un plano temporal `slot` (0..SEQ_LEN-1) según el contrato validado."""
    if not 0 <= slot < SEQ_LEN:
        raise ValueError(f"Slot temporal fuera de rango: {slot} (esperado 0..{SEQ_LEN - 1})")
    heatmap = output[0, slot]
    radius_map = output[0, SEQ_LEN + slot] if spec.has_radius_maps else None
    return _postprocess_heatmap(
        heatmap, threshold=threshold, orig_w=orig_w, orig_h=orig_h,
        radius_map=radius_map,
    )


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
        vballnet_backend=None,
    ):
        """Predictor de VballNet para procesamiento frame a frame (V1 y V4c).

        Mantiene un buffer circular contiguo de 9 frames cronológicos grayscale.
        - `pred_step=1`: una predicción central (slot 4) por ventana completa.
          `update()` devuelve `dict | None` (compatibilidad exacta con V1).
        - `pred_step=3`: ventanas completas en 0, 3, 6, ... decodificando slots
          3, 4, 5 restringidos exactamente al rango elegible [4, N-5]. Retiene
          predicciones de frontera hasta que sean elegibles y ejecuta la última
          ventana completa en `flush()` solo cuando falta cubrir el extremo EOF.
          `update()` devuelve `list[dict]`.
        """
        self.pred_step = validate_pred_step(pred_step)
        self.input_stride = max(1, int(input_stride))
        self.model_path = Path(str(model_path))
        self.vballnet_backend = vballnet_backend
        if vballnet_backend is not None:
            self.session = device_utils.make_ort_session(
                model_path, prefer=device, vballnet_backend=vballnet_backend
            )
        else:
            self.session = device_utils.make_ort_session(model_path, prefer=device)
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

        # Anillo con copia contigua: cada ventana de nueve planos es una vista
        # C-contigua. Solo se escribe el plano nuevo en vez de apilar los nueve.
        self._planes = np.empty((2 * SEQ_LEN, MODEL_H, MODEL_W), dtype=np.float32)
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

        if verbose:
            _log_vballnet_model_once(
                self.model_spec,
                self.providers,
                threshold=self.threshold,
                input_stride=self.input_stride,
                pred_step=self.pred_step,
            )

    def model_metadata(self) -> dict:
        """Metadatos serializables del modelo/contrato validado."""
        meta = self.model_spec.to_metadata_dict()
        meta["providers"] = list(self.providers)
        meta["threshold"] = float(self.threshold)
        meta["input_stride"] = int(self.input_stride)
        meta["pred_step"] = int(self.pred_step)
        return meta

    def warmup(self):
        """Calienta la sesión ORT (CUDA o pool paralelo CPU de TPU) sin avanzar el anillo."""
        get_providers = getattr(self.session, "get_providers", None)
        providers_now = list(get_providers()) if callable(get_providers) else []
        is_cuda = "CUDAExecutionProvider" in providers_now
        is_tpu_cpu_parallel = getattr(self, "vballnet_backend", None) == "ort_cpu_parallel"
        if not (is_cuda or is_tpu_cpu_parallel):
            return False
        dummy = np.zeros((1, SEQ_LEN, MODEL_H, MODEL_W), dtype=self._planes.dtype)
        n_runs = 2 if is_cuda else 1
        for _ in range(n_runs):
            self.session.run(None, {self.input_name: dummy})
            if callable(get_providers):
                self.providers = list(get_providers())
            if is_cuda and "CUDAExecutionProvider" not in self.providers:
                raise RuntimeError(f"ORT desactivó CUDA durante el warmup. Activo: {self.providers}")
        return True

    def _run_current_window(self) -> np.ndarray:
        input_tensor = self._planes[None, self._next:self._next + SEQ_LEN]
        raw_out = self.session.run(None, {self.input_name: input_tensor})[0]
        self.forward_calls += 1
        return _validate_runtime_output(raw_out, self.model_spec)

    def _push_frame(self, frame, frame_idx):
        if self._flushed:
            raise RuntimeError(
                "VballNetPredictor.update() llamado después de flush()."
            )
        proc = _preprocess_frame(frame)
        self._planes[self._next] = proc
        self._planes[self._next + SEQ_LEN] = proc
        self._next = (self._next + 1) % SEQ_LEN
        self.buffer_indices.append(int(frame_idx))
        self._buffer_shapes.append((int(frame.shape[0]), int(frame.shape[1])))
        if len(self.buffer_indices) > SEQ_LEN:
            self.buffer_indices.pop(0)
            self._buffer_shapes.pop(0)
        self.admitted_frames += 1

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
            det = decode_vballnet_slot(
                output, slot, self.model_spec, self.threshold, orig_w, orig_h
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
            det = decode_vballnet_slot(
                output, self.center, self.model_spec, self.threshold, orig_w, orig_h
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

    def replay_step1(self, frame, frame_idx, detections):
        """Recrear el anillo de nueve cuadros sin inferencia ni doble conteo."""
        if self.pred_step != 1 or self.input_stride != 1 or frame_idx != self.admitted_frames:
            raise ValueError("Checkpoint VballNet fuera de secuencia")
        eligible = frame_idx >= SEQ_LEN - 1
        if detections and (not eligible or len(detections) != 1
                           or detections[0]["frame"] != frame_idx - self.center):
            raise ValueError("Checkpoint VballNet con detección desfasada")
        self._push_frame(frame, frame_idx)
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
    checkpoint=None,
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
            if verbose:
                print(
                    f"[VballNet] Video: {orig_w}x{orig_h}, {total} frames "
                    f"(stride={eff_stride}, pred_step={eff_step})"
                )

            detections = []
            frame_idx = 0
            if checkpoint is not None:
                from spot_checkpoint import Bucket, CheckpointError, Journal
                if eff_step != 1 or eff_stride != 1 or "CUDAExecutionProvider" not in predictor.providers:
                    raise CheckpointError("Se requiere VBallNet CUDA paso 1 para H17")
                uri, contract = checkpoint
                journal = Journal(Bucket(uri), contract, total)
                try:
                    for emitted in journal.ball_stream(cap, predictor):
                        detections.extend(emitted)
                        frame_idx += 1
                finally:
                    journal.close()
            else:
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
                **({"replayed_frames": journal.resume_at} if checkpoint is not None else {}),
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
