"""
video_preprocessor.py — Pre-procesamiento automático y acelerado de video para CLARA.

La ADUANA de video del pipeline: todo video pasa por aquí antes de la
inferencia y sale listo para OpenCV/YOLO/VballNet/C-RADIOv4/Clef/ballistics_3d.

Correcciones automáticas en una sola pasada (con pipeline escalonado GPU/CPU
y degradación automática ante codecs/filtros no soportados):

  - HDR → SDR: los teléfonos graban HEVC 10-bit HDR10/HLG (BT.2020/PQ) y
    OpenCV lo decodifica LAVADO — mata contraste de balón, líneas y dorsales.
    Se escala ANTES del tonemap (en GPU 10-bit `scale_cuda` o CPU `zscale` en
    luz lineal) y se tonemapea a BT.709 8-bit (`hable:desat=0`).
  - >4K → 4K (o `--max-height 1080`): escala preservando aspect ratio con
    interpolación Lanczos / Spline36.
  - VFR → CFR: normaliza tasa de cuadros variable (`|avg_fps - r_fps| > 1%`)
    para evitar deriva temporal en `ballistics_3d` y fallos de seek exacto en
    `appearance_recovery` / `identity_switch`.
  - Stream copy en recortes SDR H.264 8-bit CFR y en audio AAC (`-c:a copy`).
  - GOP acotado (≤ 2 s), etiquetas BT.709 explícitas y Spatial AQ en NVENC.
  - Paralelización opcional por segmentos (`--workers auto`) + `concat -c copy`
    para partidos largos (≥ 5 min).

Usa ffprobe/ffmpeg vía subprocess.

Uso principal:
    from video_preprocessor import prepare_for_clara
    result = prepare_for_clara(Path("data/video_8k.mp4"))
    # result = {"processed_path": Path(...), "imgsz": 1280, "was_processed": True}
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

logger = logging.getLogger("clara.preprocessor")

# ── Constantes ────────────────────────────────────────────────────────────────
_FALLBACK_FPS = 30.0
_DURATION_TOLERANCE_S = 0.5
_MIN_FREE_SPACE_RATIO = 2.0   # advertir si el disco libre es < 2x el tamaño esperado
_CLARA_SUFFIX = "_clara.mp4"
_DEFAULT_TIMEOUT_S = 7200
_VALID_ENCODERS = ("auto", "nvenc", "cpu")

_VFR_RATIO_THRESHOLD = 0.01   # >1 % diferencia entre avg_frame_rate y r_frame_rate
_MAX_VALID_FPS = 240.0        # ignora timebases absurdos como 90000/1
_MIN_PARALLEL_DURATION_S = 300.0
_MAX_PARALLEL_WORKERS = 8
_CHUNK_VIDEO_TIMESCALE = 90000

_STANDARD_SDR_PIX_FMTS = frozenset({"yuv420p", "yuvj420p", "nv12"})
_NVDEC_SUPPORTED_CODECS = frozenset({
    "h264", "hevc", "vp9", "av1", "mpeg2video", "vc1", "mpeg4",
})
_NVDEC_UNSUPPORTED_PIX_FMT_TOKENS = ("422", "444", "rgb", "bgr", "gbr")

# Tonemap HDR→SDR (BT.2020/PQ o HLG → BT.709 8-bit limitado). hable conserva
# sombras y no quema los ventanales del gimnasio; desat=0 evita lavar uniformes.
_HDR_TONEMAP_FILTER = (
    "zscale=t=linear:npl=100,format=gbrpf32le,tonemap=hable:desat=0,"
    "zscale=p=bt709:t=bt709:m=bt709:r=tv,format=yuv420p"
)

_FFMPEG_CAPS_CACHE: dict[str, dict] = {}


@dataclass(frozen=True)
class TranscodeTier:
    """Plan concreto de decodificación, filtrado y codificación para una pasada."""

    name: str
    codec: str  # "copy" | "h264_nvenc" | "libx264"
    vf_chain: str
    hwaccel_args: tuple[str, ...] = ()
    stream_copy: bool = False
    hw_output_frames: bool = False
    description: str = ""


def _format_timedelta(seconds: float) -> str:
    """Devuelve 'Xm Ys' legible para humanos."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def _parse_fps_fraction(fps_str: str | None) -> float | None:
    """Parsea una fracción de ffprobe ('30000/1001', '60/1', '59.94') a float."""
    if not fps_str:
        return None
    text = str(fps_str).strip()
    if not text:
        return None
    try:
        if "/" in text:
            num_s, den_s = text.split("/", 1)
            den_val = float(den_s)
            if den_val == 0:
                return None
            val = float(num_s) / den_val
        else:
            val = float(text)
    except (ValueError, ZeroDivisionError):
        return None
    if val <= 0:
        return None
    return val


def _extract_rotation_deg(video_stream: dict) -> int:
    """Extrae la rotación del stream de video (tags.rotate o side_data_list)."""
    rot = None
    tags = video_stream.get("tags")
    if isinstance(tags, dict) and tags.get("rotate") is not None:
        rot = tags.get("rotate")
    if rot is None:
        for sd in video_stream.get("side_data_list") or []:
            if isinstance(sd, dict) and sd.get("rotation") is not None:
                rot = sd.get("rotation")
                break
    if rot is None:
        return 0
    try:
        return int(round(float(rot))) % 360
    except (TypeError, ValueError):
        return 0


def _resolve_target_fps(info: dict) -> float:
    """Elige el FPS nominal objetivo al normalizar VFR→CFR o calcular GOP."""
    r_fps = info.get("r_fps")
    fps = info.get("fps")
    if (
        info.get("is_vfr")
        and isinstance(r_fps, (int, float))
        and 10.0 <= float(r_fps) <= _MAX_VALID_FPS
    ):
        return float(r_fps)
    if isinstance(fps, (int, float)) and 1.0 <= float(fps) <= _MAX_VALID_FPS:
        return float(fps)
    if isinstance(r_fps, (int, float)) and 1.0 <= float(r_fps) <= _MAX_VALID_FPS:
        return float(r_fps)
    return _FALLBACK_FPS


# ═══════════════════════════════════════════════════════════════════════════════
#  FFPROBE — extracción de metadatos del video
# ═══════════════════════════════════════════════════════════════════════════════

def get_video_info(video_path: Path) -> dict:
    """Extrae metadatos del video usando ffprobe.

    Args:
        video_path: Ruta al archivo de video.

    Returns:
        dict con keys: width, height, duration, fps, r_fps, is_vfr, codec,
        size_mb, bitrate, pix_fmt, color_transfer, color_primaries, is_hdr,
        is_nonstandard_pix_fmt, audio_codec, has_audio, rotation.
        Valores faltantes (ej. bitrate no disponible) se reportan como None.

    Raises:
        FileNotFoundError: si el video no existe.
        RuntimeError: si ffprobe no está instalado o falla la extracción.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video no encontrado: {video_path}")

    # Verificar que ffprobe existe
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None:
        raise RuntimeError(
            "ffprobe no encontrado en el PATH. Instala ffmpeg:\n"
            "  Windows: winget install ffmpeg   o   choco install ffmpeg\n"
            "  Linux:   sudo apt install ffmpeg\n"
            "  macOS:   brew install ffmpeg"
        )

    # ── JSON probe con los streams ────────────────────────────────────────
    cmd = [
        ffprobe_bin, "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"ffprobe excedió el tiempo límite analizando {video_path.name}")
    except FileNotFoundError:
        raise RuntimeError(
            "ffprobe no encontrado en el PATH. Instala ffmpeg:\n"
            "  Windows: winget install ffmpeg   o   choco install ffmpeg\n"
            "  Linux:   sudo apt install ffmpeg\n"
            "  macOS:   brew install ffmpeg"
        )

    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe falló al analizar {video_path.name}.\n"
            f"stderr: {result.stderr.strip()}"
        )

    try:
        probe = json.loads(result.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(
            f"ffprobe devolvió JSON inválido para {video_path.name}.\n"
            f"stdout (primeros 500 chars): {result.stdout[:500]}"
        )

    # ── Buscar primer stream de video y primer stream de audio ─────────────
    video_stream = None
    audio_stream = None
    streams = probe.get("streams", [])
    for s in streams:
        ctype = s.get("codec_type")
        if ctype == "video" and video_stream is None:
            video_stream = s
        elif ctype == "audio" and audio_stream is None:
            audio_stream = s

    if video_stream is None:
        raise RuntimeError(
            f"No se encontró stream de video en {video_path.name}. "
            f"El archivo podría estar corrupto."
        )

    # ── Extraer campos ─────────────────────────────────────────────────────
    width = video_stream.get("width")
    height = video_stream.get("height")

    # duration: preferir la del stream; fallback a la del container
    duration_str = video_stream.get("duration") or probe.get("format", {}).get("duration")
    duration = float(duration_str) if duration_str else None

    # fps: avg_frame_rate vs r_frame_rate (detección VFR)
    avg_fps = _parse_fps_fraction(video_stream.get("avg_frame_rate"))
    r_fps = _parse_fps_fraction(video_stream.get("r_frame_rate"))

    fps = avg_fps if (avg_fps is not None and avg_fps > 0) else r_fps
    if fps is None or fps <= 0:
        fps = _FALLBACK_FPS

    is_vfr = False
    if (
        avg_fps is not None
        and r_fps is not None
        and r_fps <= _MAX_VALID_FPS
        and abs(avg_fps - r_fps) / max(r_fps, 1.0) > _VFR_RATIO_THRESHOLD
    ):
        is_vfr = True

    codec = video_stream.get("codec_name")

    # size en MB desde el container
    size_bytes_str = probe.get("format", {}).get("size")
    size_mb = float(size_bytes_str) / (1024 * 1024) if size_bytes_str else None

    # bitrate en bps desde el container
    bitrate_str = probe.get("format", {}).get("bit_rate")
    bitrate = int(bitrate_str) if bitrate_str else None

    # HDR: transferencia PQ (HDR10) o HLG; fallback conservador para archivos
    # sin metadata de transferencia: primarias BT.2020 + pixel format de 10 bits.
    pix_fmt = video_stream.get("pix_fmt") or ""
    color_transfer = video_stream.get("color_transfer")
    color_primaries = video_stream.get("color_primaries")
    is_hdr = (
        color_transfer in ("smpte2084", "arib-std-b67")
        or (color_primaries == "bt2020" and "10" in pix_fmt)
    )
    is_nonstandard_pix_fmt = bool(pix_fmt) and (
        pix_fmt.lower() not in _STANDARD_SDR_PIX_FMTS
    )

    has_audio = audio_stream is not None
    audio_codec = audio_stream.get("codec_name") if audio_stream else None
    rotation = _extract_rotation_deg(video_stream)

    return {
        "width": width,
        "height": height,
        "duration": duration,
        "fps": fps,
        "r_fps": r_fps,
        "frame_count": (int(video_stream["nb_frames"])
                        if str(video_stream.get("nb_frames", "")).isdigit() else None),
        "start_time": (float(video_stream["start_time"])
                       if video_stream.get("start_time") not in (None, "N/A") else None),
        "is_vfr": is_vfr,
        "codec": codec,
        "size_mb": size_mb,
        "bitrate": bitrate,
        "pix_fmt": pix_fmt or None,
        "color_transfer": color_transfer,
        "color_primaries": color_primaries,
        "is_hdr": is_hdr,
        "is_nonstandard_pix_fmt": is_nonstandard_pix_fmt,
        "audio_codec": audio_codec,
        "has_audio": has_audio,
        "rotation": rotation,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  DETECCIÓN DE NECESIDAD DE PRE-PROCESAMIENTO Y CADENA DE FILTROS
# ═══════════════════════════════════════════════════════════════════════════════

def _preprocess_reasons(
    info: dict,
    target_width: int = 3840,
    max_height: int | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    fix_vfr: bool = True,
) -> list[str]:
    """Motivos (lista de str) por los que un video debe pre-procesarse.

    Vacía = el video entra directo al pipeline. Motivos posibles:
      - "hdr": transferencia HDR (PQ/HLG) — OpenCV lo decodifica lavado.
      - "escala": ancho mayor al límite del pipeline (4K) o alto > max_height.
      - "vfr": tasa de cuadros variable (desincroniza física 3D y seeks).
      - "pix_fmt": formato de píxel SDR no estándar (ej. 10-bit SDR o 4:2:2).
      - "rotacion": metadata de rotación no nula.
      - "recorte": se pidió recortar un tramo (--desde / --hasta).
    """
    reasons: list[str] = []
    if info.get("is_hdr"):
        reasons.append("hdr")
    width = info.get("width")
    height = info.get("height")
    needs_scale = False
    if width is None:
        logger.warning("No se pudo determinar el ancho del video; asumiendo "
                       "que NO necesita escalado.")
    elif width > target_width:
        needs_scale = True
    if max_height is not None and height is not None and height > max_height:
        needs_scale = True
    if needs_scale:
        reasons.append("escala")
    if fix_vfr and info.get("is_vfr"):
        reasons.append("vfr")
    if not info.get("is_hdr") and info.get("is_nonstandard_pix_fmt"):
        reasons.append("pix_fmt")
    if int(info.get("rotation") or 0) % 360 != 0:
        reasons.append("rotacion")
    if start_s is not None or end_s is not None:
        reasons.append("recorte")
    return reasons


def needs_preprocessing(
    video_path: Path,
    target_width: int = 3840,
    max_height: int | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    fix_vfr: bool = True,
) -> bool:
    """Determina si el video requiere pre-proceso antes de la inferencia
    (>4K de ancho, >max_height, VFR, HDR, pix_fmt no estándar, rotación o recorte)."""
    return bool(
        _preprocess_reasons(
            get_video_info(video_path),
            target_width=target_width,
            max_height=max_height,
            start_s=start_s,
            end_s=end_s,
            fix_vfr=fix_vfr,
        )
    )


def _compute_scale_dims(
    info: dict,
    target_width: int = 3840,
    max_height: int | None = None,
) -> tuple[str, str] | None:
    """Calcula `(w_expr, h_expr)` si el video requiere escalado, o `None`."""
    width = info.get("width")
    height = info.get("height")
    needs_scale = False
    if width is not None and width > target_width:
        needs_scale = True
    if max_height is not None and height is not None and height > max_height:
        needs_scale = True
    if not needs_scale:
        return None
    if max_height is not None and height is not None and height > max_height:
        scaled_w = (width * max_height / height) if width else 0
        if not width or scaled_w <= target_width:
            # width=-2: ffmpeg calcula el ancho a múltiplo de 2
            return ("-2", str(max_height))
        return (str(target_width), "-2")
    # height=-2: ffmpeg calcula la altura a múltiplo de 2 (libx264/nvenc)
    return (str(target_width), "-2")


def _hdr_zscale_linear_in(
    info: dict,
    scale_dims: tuple[str, str] | None = None,
) -> str:
    """Prefijo zscale hacia luz lineal (fusionando escala spline36 si aplica)."""
    parts: list[str] = []
    if scale_dims is not None:
        w, h = scale_dims
        parts.extend([f"w={w}", f"h={h}", "f=spline36"])
    if not info.get("color_transfer"):
        parts.extend(["tin=smpte2084", "pin=bt2020", "min=bt2020nc"])
    parts.extend(["t=linear", "npl=100"])
    return "zscale=" + ":".join(parts)


def _build_filter_chain(
    info: dict,
    target_width: int = 3840,
    max_height: int | None = None,
) -> str:
    """Cadena -vf CPU según los motivos: escala ANTES de tonemap en luz lineal.

    Devuelve "" si el video no necesita filtros (pura, testeable sin ffmpeg).
    """
    reasons = _preprocess_reasons(
        info, target_width=target_width, max_height=max_height, fix_vfr=False
    )
    scale_dims = _compute_scale_dims(
        info, target_width=target_width, max_height=max_height
    )
    if "hdr" in reasons:
        # Fusiona escala spline36 + linearización en un solo paso libzimg (sin
        # buffer intermedio 4K/8K float32; ~2.35x más rápido en CPU que tonemap 4K).
        hdr_in = _hdr_zscale_linear_in(info, scale_dims=scale_dims)
        return (
            f"{hdr_in},format=gbrpf32le,"
            "tonemap=hable:desat=0,"
            "zscale=p=bt709:t=bt709:m=bt709:r=tv,format=yuv420p"
        )

    parts: list[str] = []
    if scale_dims is not None:
        w, h = scale_dims
        parts.append(f"scale={w}:{h}:flags=lanczos")
    if "pix_fmt" in reasons:
        parts.append("format=yuv420p")
    return ",".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
#  DETECCIÓN DE GPU, CAPACIDADES DE FFMPEG Y PLANIFICACIÓN POR TIERS
# ═══════════════════════════════════════════════════════════════════════════════

def _nvidia_gpu_count() -> int:
    """Devuelve el número de GPUs NVIDIA CUDA visibles (best-effort, nunca lanza)."""
    try:
        import torch
        if torch.cuda.is_available() and not getattr(torch.version, "hip", None):
            return int(torch.cuda.device_count())
    except Exception:
        pass
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            r = subprocess.run(
                [nvidia_smi, "-L"], capture_output=True, text=True, timeout=5
            )
            if r.returncode == 0 and r.stdout:
                return sum(
                    1 for line in r.stdout.splitlines() if line.strip().startswith("GPU ")
                )
        except Exception:
            pass
    return 0


def _has_nvidia_cuda() -> bool:
    """True si hay GPU NVIDIA CUDA disponible (best-effort, nunca lanza)."""
    return _nvidia_gpu_count() > 0


def _ffmpeg_has_nvenc(ffmpeg_bin: str) -> bool:
    """True si el binario ffmpeg soporta h264_nvenc."""
    try:
        r = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=10,
        )
        return r.returncode == 0 and "h264_nvenc" in (r.stdout or "")
    except Exception:
        return False


def _clear_capabilities_cache() -> None:
    """Limpia el cache de capacidades de ffmpeg (útil en tests)."""
    _FFMPEG_CAPS_CACHE.clear()


def _probe_ffmpeg_capabilities(ffmpeg_bin: str) -> dict:
    """Detecta y cachea capacidades de aceleración y filtros del binario ffmpeg."""
    key = str(ffmpeg_bin)
    cached = _FFMPEG_CAPS_CACHE.get(key)
    if cached is not None:
        return cached

    hwaccels: set[str] = set()
    filters_out = ""
    encoders_out = ""

    try:
        r_hw = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-hwaccels"],
            capture_output=True, text=True, timeout=10,
        )
        if r_hw.returncode == 0 and r_hw.stdout:
            for line in r_hw.stdout.splitlines():
                tok = line.strip().lower()
                if tok and not tok.endswith(":"):
                    hwaccels.add(tok)
    except Exception:
        pass

    try:
        r_flt = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True, text=True, timeout=10,
        )
        if r_flt.returncode == 0 and r_flt.stdout:
            filters_out = r_flt.stdout
    except Exception:
        pass

    try:
        r_enc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=10,
        )
        if r_enc.returncode == 0 and r_enc.stdout:
            encoders_out = r_enc.stdout
    except Exception:
        pass

    caps = {
        "hwaccels": frozenset(hwaccels),
        "has_cuda": "cuda" in hwaccels,
        "has_vulkan": "vulkan" in hwaccels,
        "has_scale_cuda": " scale_cuda " in filters_out,
        "has_libplacebo": " libplacebo " in filters_out,
        "has_zscale": " zscale " in filters_out,
        "has_tonemap": " tonemap " in filters_out,
        "has_hwdownload": " hwdownload " in filters_out,
        "has_nvenc": "h264_nvenc" in encoders_out,
        "has_libx264": "libx264" in encoders_out,
    }
    _FFMPEG_CAPS_CACHE[key] = caps
    return caps


def _is_nvdec_compatible(codec: str | None, pix_fmt: str | None) -> bool:
    """True si el stream es decodificable por hardware NVDEC en GPUs NVIDIA."""
    c = (codec or "").strip().lower()
    pf = (pix_fmt or "").strip().lower()
    if c not in _NVDEC_SUPPORTED_CODECS:
        return False
    if any(tok in pf for tok in _NVDEC_UNSUPPORTED_PIX_FMT_TOKENS):
        return False
    # NVDEC (Turing/Ampere/Ada) no soporta H.264 10/12-bit (Hi10P); sí HEVC/VP9/AV1 10-bit
    if c == "h264" and ("10" in pf or "12" in pf):
        return False
    return True


def _resolve_video_encoder(encoder: str, ffmpeg_bin: str) -> str:
    """Resuelve el codec de video ('h264_nvenc' o 'libx264') con fallback seguro."""
    mode = (encoder or "auto").strip().lower()
    if mode not in _VALID_ENCODERS:
        raise ValueError(
            f"encoder inválido: {encoder!r} (usa uno de {_VALID_ENCODERS})"
        )
    if mode == "cpu":
        return "libx264"
    if mode == "nvenc":
        if not _ffmpeg_has_nvenc(ffmpeg_bin):
            raise RuntimeError(
                "Se pidió --encoder nvenc, pero ffmpeg no tiene soporte para h264_nvenc."
            )
        return "h264_nvenc"
    # mode == "auto"
    if _has_nvidia_cuda() and _ffmpeg_has_nvenc(ffmpeg_bin):
        return "h264_nvenc"
    return "libx264"


def _default_nvenc_gpu() -> int | None:
    """Devuelve GPU 1 automáticamente cuando hay >=2 GPUs NVIDIA (ej. g2-standard-24),
    o el valor explícito de `CLARA_NVENC_GPU`, o None en sistemas de 1 GPU."""
    raw = str(os.environ.get("CLARA_NVENC_GPU", "") or "").strip()
    if raw:
        try:
            idx = int(raw)
            if idx >= 0:
                return idx
        except ValueError:
            pass
    if _nvidia_gpu_count() >= 2:
        return 1
    return None


def _can_stream_copy(info: dict, reasons: list[str], allow_stream_copy: bool) -> bool:
    """True si un recorte SDR H.264 8-bit CFR puede hacerse sin re-codificar."""
    if not allow_stream_copy or reasons != ["recorte"]:
        return False
    codec = (info.get("codec") or "").strip().lower()
    if codec != "h264":
        return False
    pix_fmt = (info.get("pix_fmt") or "yuv420p").strip().lower()
    if pix_fmt not in ("yuv420p", "yuvj420p"):
        return False
    if info.get("is_vfr") or info.get("is_hdr"):
        return False
    if int(info.get("rotation") or 0) % 360 != 0:
        return False
    return True


def _plan_transcode_tiers(
    info: dict,
    reasons: list[str],
    *,
    target_width: int = 3840,
    max_height: int | None = None,
    preferred_codec: str = "libx264",
    caps: dict | None = None,
    allow_stream_copy: bool = True,
    nvenc_gpu: int | None = None,
) -> list[TranscodeTier]:
    """Construye la escalera ordenada de tiers (más rápido → fallback más seguro)."""
    caps = caps or {}
    tiers: list[TranscodeTier] = []
    cpu_vf = _build_filter_chain(
        info, target_width=target_width, max_height=max_height
    )
    scale_dims = _compute_scale_dims(
        info, target_width=target_width, max_height=max_height
    )
    is_hdr = "hdr" in reasons
    rotation = int(info.get("rotation") or 0) % 360

    # Tier 0: Stream copy sin pérdida para recortes SDR H.264 8-bit CFR
    if _can_stream_copy(info, reasons, allow_stream_copy):
        tiers.append(
            TranscodeTier(
                name="stream_copy",
                codec="copy",
                vf_chain="",
                stream_copy=True,
                description="Stream copy sin re-codificación (-c:v copy)",
            )
        )

    if preferred_codec == "h264_nvenc":
        gpu_dev_args = (
            ("-hwaccel_device", str(int(nvenc_gpu)))
            if nvenc_gpu is not None
            else ()
        )
        can_nvdec = (
            bool(caps.get("has_cuda"))
            and _is_nvdec_compatible(info.get("codec"), info.get("pix_fmt"))
            and rotation == 0
        )

        if not is_hdr:
            # Tier 1: Zero-copy VRAM completo para SDR (NVDEC -> scale_cuda -> NVENC)
            if can_nvdec:
                if scale_dims is not None and caps.get("has_scale_cuda"):
                    w, h = scale_dims
                    tiers.append(
                        TranscodeTier(
                            name="gpu_zerocopy_sdr",
                            codec="h264_nvenc",
                            vf_chain=(
                                f"scale_cuda=w={w}:h={h}:format=nv12:"
                                "interp_algo=lanczos"
                            ),
                            hwaccel_args=(
                                "-hwaccel", "cuda",
                                "-hwaccel_output_format", "cuda",
                                *gpu_dev_args,
                            ),
                            hw_output_frames=True,
                            description="Zero-copy VRAM (NVDEC -> scale_cuda lanczos -> NVENC)",
                        )
                    )
                elif scale_dims is None and "pix_fmt" not in reasons:
                    tiers.append(
                        TranscodeTier(
                            name="gpu_zerocopy_sdr",
                            codec="h264_nvenc",
                            vf_chain="",
                            hwaccel_args=(
                                "-hwaccel", "cuda",
                                "-hwaccel_output_format", "cuda",
                                *gpu_dev_args,
                            ),
                            hw_output_frames=True,
                            description="Zero-copy VRAM (NVDEC -> NVENC)",
                        )
                    )
        else:
            # Tier 1-HDR: Tonemap + escala en GPU vía libplacebo (si disponible)
            if caps.get("has_libplacebo") and caps.get("has_vulkan"):
                if scale_dims is not None:
                    w, h = scale_dims
                    lp_vf = (
                        f"libplacebo=w={w}:h={h}:downscaler=lanczos:"
                        "tonemapping=hable:colorspace=bt709:"
                        "color_primaries=bt709:color_trc=bt709:"
                        "range=tv:format=yuv420p"
                    )
                else:
                    lp_vf = (
                        "libplacebo=tonemapping=hable:colorspace=bt709:"
                        "color_primaries=bt709:color_trc=bt709:"
                        "range=tv:format=yuv420p"
                    )
                lp_hw = ("-hwaccel", "cuda", *gpu_dev_args) if can_nvdec else ()
                tiers.append(
                    TranscodeTier(
                        name="gpu_zerocopy_hdr",
                        codec="h264_nvenc",
                        vf_chain=lp_vf,
                        hwaccel_args=lp_hw,
                        hw_output_frames=False,
                        description="GPU HDR (NVDEC -> libplacebo hable -> NVENC)",
                    )
                )

            # Tier 2: Híbrido 10-bit (stock Ubuntu 24.04): NVDEC + scale_cuda p010le
            # reduce 4x-16x los píxeles ANTES de descargar a CPU para zscale+hable.
            if can_nvdec:
                if (
                    scale_dims is not None
                    and caps.get("has_scale_cuda")
                    and caps.get("has_hwdownload")
                ):
                    w, h = scale_dims
                    hdr_in = _hdr_zscale_linear_in(info)
                    hybrid_vf = (
                        f"scale_cuda=w={w}:h={h}:format=p010le:interp_algo=lanczos,"
                        f"hwdownload,format=p010le,{hdr_in},format=gbrpf32le,"
                        "tonemap=hable:desat=0,"
                        "zscale=p=bt709:t=bt709:m=bt709:r=tv,format=yuv420p"
                    )
                    tiers.append(
                        TranscodeTier(
                            name="gpu_hybrid_hdr",
                            codec="h264_nvenc",
                            vf_chain=hybrid_vf,
                            hwaccel_args=(
                                "-hwaccel", "cuda",
                                "-hwaccel_output_format", "cuda",
                                *gpu_dev_args,
                            ),
                            hw_output_frames=False,
                            description="Híbrido GPU 10-bit (NVDEC -> scale_cuda p010le -> zscale/hable -> NVENC)",
                        )
                    )
                else:
                    tiers.append(
                        TranscodeTier(
                            name="gpu_nvdec_hdr",
                            codec="h264_nvenc",
                            vf_chain=cpu_vf,
                            hwaccel_args=("-hwaccel", "cuda", *gpu_dev_args),
                            hw_output_frames=False,
                            description="NVDEC -> zscale/hable CPU -> NVENC",
                        )
                    )

        # Tier 3a: Fallback NVENC con decodificación/filtros CPU
        tiers.append(
            TranscodeTier(
                name="cpu_vf_nvenc",
                codec="h264_nvenc",
                vf_chain=cpu_vf,
                hwaccel_args=(),
                hw_output_frames=False,
                description="Decode/filtros CPU -> h264_nvenc",
            )
        )

    # Tier 3b: Fallback universal CPU libx264 (siempre disponible)
    tiers.append(
        TranscodeTier(
            name="cpu_linear_hdr" if is_hdr else "cpu_x264",
            codec="libx264",
            vf_chain=cpu_vf,
            hwaccel_args=(),
            hw_output_frames=False,
            description="Decode/filtros CPU -> libx264",
        )
    )
    return tiers


def _resolve_workers(
    workers: int | str,
    expected_duration: float | None,
    codec: str,
    *,
    gpu_count: int = 0,
    allow_parallel: bool = True,
) -> int:
    """Resuelve el número efectivo de workers paralelos por segmentos."""
    if isinstance(workers, str):
        raw = workers.strip().lower()
        if raw == "auto":
            if (
                not allow_parallel
                or expected_duration is None
                or expected_duration < _MIN_PARALLEL_DURATION_S
            ):
                return 1
            if codec == "h264_nvenc":
                if gpu_count >= 2:
                    return min(4, gpu_count * 2)
                return 2
            # En CPU libx264 escala bien hasta ~12-16 hilos en un solo proceso;
            # paralelizar chunks solo conviene en >=16 vCPUs (con -threads acotado).
            cpus = os.cpu_count() or 4
            if cpus < 16:
                return 1
            return max(2, min(4, cpus // 8))
        try:
            n = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"workers inválido: {workers!r} (usa 'auto' o entero 1..{_MAX_PARALLEL_WORKERS})"
            ) from exc
    elif isinstance(workers, int):
        n = workers
    else:
        raise ValueError(
            f"workers inválido: {workers!r} (usa 'auto' o entero 1..{_MAX_PARALLEL_WORKERS})"
        )

    if n < 1 or n > _MAX_PARALLEL_WORKERS:
        raise ValueError(
            f"workers fuera de rango: {n} (permitido 1..{_MAX_PARALLEL_WORKERS})"
        )
    if n > 1 and (
        not allow_parallel
        or expected_duration is None
        or expected_duration < 10.0
    ):
        return 1
    return n


def _build_ffmpeg_cmd(
    ffmpeg_bin: str,
    video_path: Path,
    output_path: Path,
    vf_chain: str,
    codec: str,
    crf: int = 18,
    preset: str = "fast",
    start_s: float | None = None,
    end_s: float | None = None,
    faststart: bool = True,
    output_height: int | None = None,
    nvenc_gpu: int | None = None,
    *,
    hwaccel_args: tuple[str, ...] | list[str] = (),
    stream_copy: bool = False,
    hw_output_frames: bool = False,
    audio_codec: str | None = None,
    has_audio: bool | None = None,
    target_fps: float | None = None,
    force_cfr: bool = False,
    gop_frames: int | None = None,
    video_timescale: int | None = None,
    threads: int | None = None,
    filter_threads: int | None = None,
) -> list[str]:
    """Construye el comando ffmpeg completo (puro, testeable sin ejecutar)."""
    is_copy = stream_copy or codec == "copy"
    cmd: list[str] = [ffmpeg_bin, "-y", "-v", "error"]

    if not is_copy and hwaccel_args:
        cmd += list(hwaccel_args)

    # -ss ANTES de -i para fast-seek sin decodificar desde t=0 (clave en >50 GB)
    if start_s is not None and start_s > 0:
        cmd += ["-ss", f"{start_s:g}"]
    cmd += ["-i", str(video_path)]
    if end_s is not None:
        clip_dur = end_s - (start_s or 0.0)
        cmd += ["-t", f"{clip_dur:g}"]

    if is_copy:
        cmd += ["-c:v", "copy"]
        if has_audio is False:
            cmd += ["-an"]
        else:
            cmd += ["-c:a", "copy"]
        cmd += ["-avoid_negative_ts", "make_zero"]
    else:
        if vf_chain:
            cmd += ["-vf", vf_chain]
            if filter_threads is not None and filter_threads > 0 and not hw_output_frames:
                cmd += ["-filter_threads", str(int(filter_threads))]
        if force_cfr:
            cmd += ["-fps_mode", "cfr"]
            if target_fps is not None and target_fps > 0:
                fps_str = f"{target_fps:.3f}".rstrip("0").rstrip(".")
                cmd += ["-r", fps_str]

        if gop_frames is None:
            fps_ref = (
                target_fps
                if (target_fps is not None and target_fps > 0)
                else _FALLBACK_FPS
            )
            gop_frames = min(120, max(30, int(round(fps_ref * 2.0))))

        if codec == "h264_nvenc":
            # Tope de bitrate sensato según resolución para controlar peso en nube
            if output_height is not None and output_height <= 1080:
                maxrate, bufsize = "12M", "24M"
            else:
                maxrate, bufsize = "25M", "50M"
            gpu_args = ["-gpu", str(int(nvenc_gpu))] if nvenc_gpu is not None else []
            cmd += [
                "-c:v", "h264_nvenc",
                *gpu_args,
                "-preset", "p4",
                "-tune", "hq",
                "-rc", "vbr",
                "-cq", "20",
                "-b:v", "0",
                "-spatial-aq", "1",
                "-aq-strength", "8",
                "-rc-lookahead", "20",
                "-maxrate", maxrate,
                "-bufsize", bufsize,
                "-g", str(int(gop_frames)),
                "-bf", "2",
            ]
        else:
            cmd += [
                "-c:v", "libx264",
                "-crf", str(crf),
                "-preset", preset,
                "-g", str(int(gop_frames)),
                "-bf", "2",
            ]
            if threads is not None and threads > 0:
                cmd += ["-threads", str(int(threads))]

        if not hw_output_frames:
            cmd += ["-pix_fmt", "yuv420p"]

        cmd += [
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-color_range", "tv",
        ]

        if video_timescale is not None:
            cmd += ["-video_track_timescale", str(int(video_timescale))]

        if has_audio is False:
            cmd += ["-an"]
        elif (audio_codec or "").strip().lower() == "aac":
            cmd += ["-c:a", "copy"]
        else:
            cmd += ["-c:a", "aac", "-b:a", "128k"]

    if faststart:
        cmd += ["-movflags", "+faststart"]
    cmd += ["-progress", "pipe:1", "-nostats", str(output_path)]
    return cmd


# ═══════════════════════════════════════════════════════════════════════════════
#  YOLO IMSZ ÓPTIMO
# ═══════════════════════════════════════════════════════════════════════════════

def get_optimal_imgsz(width: int) -> int:
    """Devuelve el imgsz óptimo para YOLO según el ancho del video de entrada.

    Reglas:
        width <= 1920  → 640
        width <= 3840  → 1280
        width >  3840  → 1280 (nunca procesa 8K directo; se espera pre-escalado)
    """
    if width <= 1920:
        return 640
    return 1280


# ═══════════════════════════════════════════════════════════════════════════════
#  EJECUCIÓN FFMPEG (SINGLE + FALLBACK DE TIERS + CHUNKS PARALELOS)
# ═══════════════════════════════════════════════════════════════════════════════

def _run_ffmpeg_process(
    cmd: list[str],
    video_name: str,
    expected_duration: float | None,
    wait_timeout: int | None,
    *,
    show_progress: bool = True,
) -> None:
    """Ejecuta un comando ffmpeg drenando stdout/stderr fusionados."""
    stderr_tail: deque[str] = deque(maxlen=40)
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
    )
    last_pct = -1
    try:
        for line in process.stdout:
            line = line.strip()
            if line and "=" not in line:
                stderr_tail.append(line)
            if show_progress and line.startswith("out_time_us="):
                try:
                    time_us = int(line.split("=")[1])
                except ValueError:
                    continue
                if expected_duration and expected_duration > 0:
                    pct = min(100, (time_us / 1_000_000) / expected_duration * 100)
                    if int(pct) != last_pct:
                        last_pct = int(pct)
                        sys.stdout.write(
                            f"\r    ⏳ [preprocessor] Progreso: {last_pct}%"
                        )
                        sys.stdout.flush()

        process.wait(timeout=wait_timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        raise RuntimeError(
            f"ffmpeg excedió el tiempo límite procesando {video_name}. "
            f"El video podría ser demasiado largo o el preset demasiado lento."
        )
    finally:
        if show_progress and last_pct >= 0:
            sys.stdout.write("\r" + " " * 50 + "\r")
            sys.stdout.flush()

    if process.returncode != 0:
        raise RuntimeError(
            f"ffmpeg falló con código {process.returncode} al procesar "
            f"{video_name}.\nstderr: {' | '.join(stderr_tail)[:1000]}"
        )


def _matches_trim(info: dict, duration: float | None, fps: float) -> bool:
    """Para un corte CFR, comprobar inicio, duración y cuadros antes de reutilizarlo."""
    if not duration or fps <= 0 or not info.get("duration") or info.get("start_time") is None:
        return False
    count = info.get("frame_count")
    return (abs(info["start_time"]) * fps <= .5
            and abs(info["duration"] - duration) * fps <= 1.01
            and count is not None and abs(count - duration * fps) <= 1.01)


def _execute_tiers_with_fallback(
    tiers: list[TranscodeTier],
    *,
    ffmpeg_bin: str,
    video_path: Path,
    output_path: Path,
    crf: int,
    preset: str,
    start_s: float | None,
    end_s: float | None,
    faststart: bool,
    output_height: int | None,
    nvenc_gpu: int | None,
    audio_codec: str | None,
    has_audio: bool | None,
    target_fps: float,
    force_cfr: bool,
    expected_duration: float | None,
    wait_timeout: int | None,
    show_progress: bool = True,
    video_timescale: int | None = None,
    threads: int | None = None,
    filter_threads: int | None = None,
) -> TranscodeTier:
    """Ejecuta la escalera de tiers en orden y cae al siguiente si ffmpeg falla."""
    last_err: Exception | None = None
    for idx, tier in enumerate(tiers):
        eff_gpu = nvenc_gpu if tier.codec == "h264_nvenc" else None
        cmd = _build_ffmpeg_cmd(
            ffmpeg_bin=ffmpeg_bin,
            video_path=video_path,
            output_path=output_path,
            vf_chain=tier.vf_chain,
            codec=tier.codec,
            crf=crf,
            preset=preset,
            start_s=start_s,
            end_s=end_s,
            faststart=faststart,
            output_height=output_height,
            nvenc_gpu=eff_gpu,
            hwaccel_args=tier.hwaccel_args,
            stream_copy=tier.stream_copy,
            hw_output_frames=tier.hw_output_frames,
            audio_codec=audio_codec,
            has_audio=has_audio,
            target_fps=target_fps,
            force_cfr=force_cfr,
            video_timescale=video_timescale,
            threads=threads,
            filter_threads=filter_threads,
        )
        try:
            _run_ffmpeg_process(
                cmd,
                video_name=video_path.name,
                expected_duration=expected_duration,
                wait_timeout=wait_timeout,
                show_progress=show_progress,
            )
            if not output_path.exists() or output_path.stat().st_size == 0:
                raise RuntimeError(
                    f"ffmpeg terminó sin error pero {output_path.name} no existe "
                    f"o está vacío."
                )
            if tier.stream_copy and not _matches_trim(get_video_info(output_path), expected_duration, target_fps):
                raise RuntimeError("Copia directa fuera del intervalo solicitado. Se recodificará el corte.")
            return tier
        except RuntimeError as exc:
            last_err = exc
            if "excedió el tiempo límite" in str(exc):
                raise
            if output_path != video_path:
                try:
                    output_path.unlink(missing_ok=True)
                except OSError:
                    pass
            if idx + 1 < len(tiers):
                next_tier = tiers[idx + 1]
                logger.warning(
                    "⚠ [preprocessor] Tier '%s' falló (%s). Reintentando con "
                    "fallback '%s'...",
                    tier.name,
                    str(exc).splitlines()[0][:240],
                    next_tier.name,
                )
                continue
            raise
    assert last_err is not None
    raise last_err


def _escape_concat_path(path: Path) -> str:
    """Escapa una ruta para ffmpeg concat demuxer (`file '...'`)."""
    raw = str(path.resolve()).replace("\\", "/")
    return raw.replace("'", "'\\''")


def _run_parallel_chunks(
    *,
    info: dict,
    reasons: list[str],
    ffmpeg_bin: str,
    video_path: Path,
    output_path: Path,
    target_width: int,
    max_height: int | None,
    preferred_codec: str,
    caps: dict,
    crf: int,
    preset: str,
    start_s: float | None,
    end_s: float | None,
    expected_duration: float,
    faststart: bool,
    output_height: int | None,
    nvenc_gpu: int | None,
    gpu_count: int,
    target_fps: float,
    force_cfr: bool,
    wait_timeout: int | None,
    workers: int,
) -> str:
    """Divide un video largo en N segmentos paralelos y concatena con `-c copy`."""
    t0 = start_s or 0.0
    t_end = end_s if end_s is not None else (t0 + expected_duration)
    chunk_len = (t_end - t0) / workers
    segments: list[tuple[int, float, float]] = []
    for i in range(workers):
        seg_start = t0 + i * chunk_len
        seg_end = t_end if i == workers - 1 else (t0 + (i + 1) * chunk_len)
        segments.append((i, seg_start, seg_end))

    tmp_dir = Path(
        tempfile.mkdtemp(
            prefix=f".clara_chunks_{video_path.stem}_",
            dir=str(output_path.parent),
        )
    )
    try:
        chunk_paths: list[Path | None] = [None] * workers
        used_tiers: list[str] = [""] * workers

        per_worker_threads = max(2, (os.cpu_count() or 4) // workers)

        def _process_chunk(seg: tuple[int, float, float]) -> tuple[int, Path, str]:
            idx, seg_start, seg_end = seg
            if preferred_codec == "h264_nvenc":
                if nvenc_gpu is not None:
                    worker_gpu = nvenc_gpu
                elif gpu_count >= 2:
                    worker_gpu = idx % gpu_count
                else:
                    worker_gpu = None
            else:
                worker_gpu = None

            chunk_tiers = _plan_transcode_tiers(
                info,
                reasons,
                target_width=target_width,
                max_height=max_height,
                preferred_codec=preferred_codec,
                caps=caps,
                allow_stream_copy=False,
                nvenc_gpu=worker_gpu,
            )
            chunk_out = tmp_dir / f"chunk_{idx:03d}.mp4"
            tier = _execute_tiers_with_fallback(
                chunk_tiers,
                ffmpeg_bin=ffmpeg_bin,
                video_path=video_path,
                output_path=chunk_out,
                crf=crf,
                preset=preset,
                start_s=seg_start,
                end_s=seg_end,
                faststart=False,
                output_height=output_height,
                nvenc_gpu=worker_gpu,
                audio_codec=info.get("audio_codec"),
                has_audio=info.get("has_audio"),
                target_fps=target_fps,
                force_cfr=force_cfr,
                expected_duration=max(0.0, seg_end - seg_start),
                wait_timeout=wait_timeout,
                show_progress=False,
                video_timescale=_CHUNK_VIDEO_TIMESCALE,
                threads=per_worker_threads,
                filter_threads=per_worker_threads,
            )
            return idx, chunk_out, tier.name

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_process_chunk, seg) for seg in segments]
            for fut in as_completed(futures):
                idx, cpath, tname = fut.result()
                chunk_paths[idx] = cpath
                used_tiers[idx] = tname

        list_file = tmp_dir / "concat_list.txt"
        lines = [
            f"file '{_escape_concat_path(p)}'"
            for p in chunk_paths
            if p is not None
        ]
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        concat_cmd = [
            ffmpeg_bin, "-y", "-v", "error",
            "-f", "concat", "-safe", "0",
            "-i", str(list_file),
            "-c", "copy",
        ]
        if faststart:
            concat_cmd += ["-movflags", "+faststart"]
        concat_cmd += [str(output_path)]

        _run_ffmpeg_process(
            concat_cmd,
            video_name=output_path.name,
            expected_duration=expected_duration,
            wait_timeout=wait_timeout,
            show_progress=False,
        )
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(
                f"ffmpeg concat terminó sin error pero {output_path.name} "
                f"no existe o está vacío."
            )
        unique_tiers = sorted(set(used_tiers))
        return "+".join(unique_tiers)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PRE-PROCESAMIENTO CON FFMPEG
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess_video(
    video_path: Path,
    target_width: int = 3840,
    crf: int = 18,
    preset: str = "fast",
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    max_height: int | None = None,
    encoder: str = "auto",
    faststart: bool = True,
    timeout_s: int | None = _DEFAULT_TIMEOUT_S,
    strict_disk: bool = False,
    nvenc_gpu: int | None = None,
    fix_vfr: bool = True,
    allow_stream_copy: bool = True,
    workers: int | str = "auto",
    stats: dict | None = None,
) -> Path:
    """Corrige un video para el pipeline con UNA pasada de ffmpeg: recorte
    opcional (--desde/--hasta), tonemap HDR→SDR, escalado y normalización VFR→CFR.

    El archivo de salida se guarda como {nombre_original}_clara.mp4 (o con
    sufijo de tramo si hay recorte) en el mismo directorio. Si ya existe un
    archivo procesado con la misma duración esperada (dentro de 0.5 s), se
    salta el re-proceso.

    Args:
        video_path: Ruta al video original.
        target_width: Ancho máximo objetivo en píxeles (default 3840 = 4K).
        crf: Constant Rate Factor para libx264 (default 18, visually lossless).
        preset: Preset de velocidad de libx264 (default 'fast').
        start_s: Segundo inicial para recorte previo (-ss antes de -i).
        end_s: Segundo final para recorte previo.
        max_height: Alto máximo opcional (ej. 1080 para bajar 4K→1080p).
        encoder: 'auto' (NVENC si hay NVIDIA + soporte, si no libx264),
                 'nvenc' o 'cpu'.
        faststart: Si True añade -movflags +faststart (False evita doble
                   escritura en corridas batch con archivos >50 GB).
        timeout_s: Timeout en segundos para ffmpeg (None o 0 = sin límite).
        strict_disk: Si True aborta si el espacio libre es < 2x el tamaño esperado.
        nvenc_gpu: Índice de GPU NVIDIA para NVDEC/NVENC (-gpu N).
        fix_vfr: Si True normaliza videos VFR a CFR automáticamente.
        allow_stream_copy: Permite copia directa solo para cortes SDR H.264 CFR desde el inicio.
        stats: Recibe la ruta y los trabajadores utilizados tras cualquier recuperación.
        workers: 'auto' o entero 1..8 para transcodificación paralela por segmentos.

    Returns:
        Path al archivo procesado (_clara.mp4).

    Raises:
        ValueError: si los parámetros de recorte, encoder o workers son inválidos.
        RuntimeError: si ffmpeg falla, falta espacio crítico o no hay fallback.
    """
    if start_s is not None and start_s < 0:
        raise ValueError(f"start_s debe ser >= 0 (recibido: {start_s})")
    if end_s is not None and end_s <= 0:
        raise ValueError(f"end_s debe ser > 0 (recibido: {end_s})")
    if start_s is not None and end_s is not None and end_s <= start_s:
        raise ValueError(f"end_s ({end_s}) debe ser mayor que start_s ({start_s})")

    video_path = Path(video_path)
    info = get_video_info(video_path)
    original_duration = info.get("duration")

    # Duración esperada del tramo de salida (para progreso y skip de caché)
    if start_s is not None or end_s is not None:
        t0 = start_s or 0.0
        t1 = end_s if end_s is not None else original_duration
        expected_duration = max(0.0, t1 - t0) if t1 is not None else None
    else:
        expected_duration = original_duration

    # ── Nombre de salida ──────────────────────────────────────────────────
    stem = video_path.stem  # nombre sin extensión
    if start_s is not None or end_s is not None:
        s_tag = f"{start_s:g}" if start_s is not None else "0"
        e_tag = f"{end_s:g}" if end_s is not None else "end"
        output_path = video_path.with_name(f"{stem}_t{s_tag}_{e_tag}_clara.mp4")
    else:
        output_path = video_path.with_name(f"{stem}_clara.mp4")

    # ── Skip si ya existe y tiene la misma duración esperada ──────────────
    if output_path.exists():
        try:
            existing_info = get_video_info(output_path)
            existing_duration = existing_info.get("duration")
            if (
                expected_duration is not None
                and existing_duration is not None
                and abs(expected_duration - existing_duration) <= _DURATION_TOLERANCE_S
                and ((start_s is None and end_s is None)
                     or _matches_trim(existing_info, expected_duration, _resolve_target_fps(info)))
            ):
                logger.warning(
                    "⚠ [preprocessor] %s ya existe con la misma duración "
                    "(esp %.1fs, exist %.1fs). Saltando re-proceso.",
                    output_path.name,
                    expected_duration,
                    existing_duration,
                )
                if stats is not None:
                    stats.update(used_tier="cache", used_workers=0)
                return output_path
        except Exception:
            logger.warning(
                "⚠ [preprocessor] No se pudo leer %s; se re-procesará.",
                output_path.name,
            )

    # ── Motivos ───────────────────────────────────────────────────────────
    orig_w = info.get("width") or 1920
    orig_h = info.get("height") or 1080
    reasons = _preprocess_reasons(
        info,
        target_width=target_width,
        max_height=max_height,
        start_s=start_s,
        end_s=end_s,
        fix_vfr=fix_vfr,
    )
    if not reasons:
        logger.info(
            "[preprocessor] El video ya es SDR y dentro de los límites. "
            "No necesita pre-proceso."
        )
        if stats is not None:
            stats.update(used_tier="original", used_workers=0)
        return video_path

    # ── Verificar espacio en disco ────────────────────────────────────────
    if info.get("size_mb") is not None:
        est_size_mb = info["size_mb"]
        if (
            original_duration
            and expected_duration is not None
            and expected_duration < original_duration
        ):
            est_size_mb = info["size_mb"] * (expected_duration / original_duration)
        _check_disk_space(video_path, est_size_mb, strict_disk=strict_disk)

    # ── Resolver binario, capacidades, tiers y workers ───────────────────
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError(
            "ffmpeg no encontrado en el PATH. Instala ffmpeg:\n"
            "  Windows: winget install ffmpeg   o   choco install ffmpeg\n"
            "  Linux:   sudo apt install ffmpeg\n"
            "  macOS:   brew install ffmpeg"
        )

    codec = _resolve_video_encoder(encoder, ffmpeg_bin)
    gpu_count = _nvidia_gpu_count() if codec == "h264_nvenc" else 0
    eff_nvenc_gpu = (
        (nvenc_gpu if nvenc_gpu is not None else _default_nvenc_gpu())
        if codec == "h264_nvenc"
        else None
    )
    caps = _probe_ffmpeg_capabilities(ffmpeg_bin)
    tiers = _plan_transcode_tiers(
        info,
        reasons,
        target_width=target_width,
        max_height=max_height,
        preferred_codec=codec,
        caps=caps,
        # Con -ss antes de -i, la copia puede conservar todo el GOP anterior.
        allow_stream_copy=allow_stream_copy and not start_s,
        nvenc_gpu=eff_nvenc_gpu,
    )
    primary_tier = tiers[0]
    eff_workers = _resolve_workers(
        workers,
        expected_duration,
        primary_tier.codec,
        gpu_count=gpu_count,
        allow_parallel=not primary_tier.stream_copy,
    )

    out_h = min(orig_h, max_height) if (max_height and orig_h) else orig_h
    target_fps = _resolve_target_fps(info)
    force_cfr = "vfr" in reasons
    wait_timeout = None if (timeout_s is None or timeout_s <= 0) else timeout_s

    logger.info(
        "🎬 [preprocessor] Pre-proceso (%s): %dx%d %s (tier=%s, codec=%s, "
        "workers=%d, faststart=%s).\n    Origen:  %s\n    Destino: %s",
        " + ".join(reasons),
        orig_w,
        orig_h,
        f"[{info.get('color_transfer') or info.get('pix_fmt') or '?'}]"
        if info.get("is_hdr") else "",
        primary_tier.name,
        primary_tier.codec,
        eff_workers,
        faststart,
        video_path.name,
        output_path.name,
    )

    t_start = time.monotonic()

    if eff_workers > 1 and expected_duration is not None:
        used_tier_name = _run_parallel_chunks(
            info=info,
            reasons=reasons,
            ffmpeg_bin=ffmpeg_bin,
            video_path=video_path,
            output_path=output_path,
            target_width=target_width,
            max_height=max_height,
            preferred_codec=codec,
            caps=caps,
            crf=crf,
            preset=preset,
            start_s=start_s,
            end_s=end_s,
            expected_duration=expected_duration,
            faststart=faststart,
            output_height=out_h,
            nvenc_gpu=nvenc_gpu,
            gpu_count=gpu_count,
            target_fps=target_fps,
            force_cfr=force_cfr,
            wait_timeout=wait_timeout,
            workers=eff_workers,
        )
    else:
        used_tier = _execute_tiers_with_fallback(
            tiers,
            ffmpeg_bin=ffmpeg_bin,
            video_path=video_path,
            output_path=output_path,
            crf=crf,
            preset=preset,
            start_s=start_s,
            end_s=end_s,
            faststart=faststart,
            output_height=out_h,
            nvenc_gpu=eff_nvenc_gpu,
            audio_codec=info.get("audio_codec"),
            has_audio=info.get("has_audio"),
            target_fps=target_fps,
            force_cfr=force_cfr,
            expected_duration=expected_duration,
            wait_timeout=wait_timeout,
            show_progress=True,
        )
        used_tier_name = used_tier.name

    wall_s = max(1e-6, time.monotonic() - t_start)
    output_info = get_video_info(output_path)
    if stats is not None:
        stats.update(used_tier=used_tier_name, used_workers=eff_workers)
    out_dur = output_info.get("duration") or expected_duration or 0.0
    out_fps = output_info.get("fps") or info.get("fps") or 0.0
    realtime_x = (out_dur / wall_s) if out_dur > 0 else 0.0
    preproc_fps = (out_dur * out_fps / wall_s) if (out_dur > 0 and out_fps > 0) else 0.0

    logger.info(
        "✓ [preprocessor] Pre-proceso completado [tier=%s | workers=%d | %.1fs | "
        "%.2fx RT | %.1f fps]: %dx%d@%.1ffps → %dx%d@%.1ffps | "
        "%.1f MB (orig %.1f MB) | %s",
        used_tier_name,
        eff_workers,
        wall_s,
        realtime_x,
        preproc_fps,
        orig_w,
        orig_h,
        info.get("fps") or 0.0,
        output_info.get("width") or 0,
        output_info.get("height") or 0,
        output_info.get("fps") or 0.0,
        output_info.get("size_mb") or 0.0,
        info.get("size_mb") or 0.0,
        output_path.name,
    )
    return output_path


def _check_disk_space(
    video_path: Path, size_mb: float, strict_disk: bool = False
) -> None:
    """Verifica espacio libre antes de transcodificar.

    Aborta con RuntimeError si el espacio libre es críticamente menor al tamaño
    de entrada (free < size_mb), o si strict_disk=True y free < 2x size_mb.
    En otro caso bajo (< 2x), emite una advertencia.
    """
    try:
        disk_usage = shutil.disk_usage(video_path.parent)
    except Exception:
        return
    free_mb = disk_usage.free / (1024 * 1024)
    needed_mb = size_mb * _MIN_FREE_SPACE_RATIO
    if free_mb < size_mb or (strict_disk and free_mb < needed_mb):
        raise RuntimeError(
            f"ESPACIO INSUFICIENTE EN DISCO en {video_path.parent}: "
            f"{free_mb:.0f} MB libres vs {size_mb:.0f} MB estimados "
            f"(recomendado {needed_mb:.0f} MB). Libera espacio, recorta con "
            f"--desde/--hasta o baja resolución con --max-height."
        )
    if free_mb < needed_mb:
        logger.warning(
            "⚠ [preprocessor] ESPACIO BAJO EN DISCO: %.0f MB libres, "
            "se necesitan ~%.0f MB (%.1fx el tamaño estimado de %.0f MB). "
            "El procesamiento puede fallar si se llena el disco.",
            free_mb,
            needed_mb,
            _MIN_FREE_SPACE_RATIO,
            size_mb,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  FUNCIÓN PRINCIPAL — orquestación del pre-procesamiento
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_for_clara(
    video_path: Path,
    skip_preprocess: bool = False,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    max_height: int | None = None,
    encoder: str = "auto",
    faststart: bool = True,
    timeout_s: int | None = _DEFAULT_TIMEOUT_S,
    strict_disk: bool = False,
    fix_vfr: bool = True,
    allow_stream_copy: bool = True,
    workers: int | str = "auto",
) -> dict:
    """Función principal de pre-procesamiento para CLARA.

    Detecta la resolución/HDR/VFR del video, aplica recorte/tonemap/escala/CFR
    si es necesario, y devuelve la ruta procesada junto con el imgsz óptimo.
    """
    video_path = Path(video_path)

    # ── 1. Extraer metadatos ──────────────────────────────────────────────
    try:
        info = get_video_info(video_path)
    except RuntimeError as e:
        logger.error("❌ [preprocessor] Error al leer metadatos: %s", e)
        raise

    width = info.get("width", 0)
    duration = info.get("duration", 0)

    logger.info(
        "[preprocessor] Video detectado: %dx%d @ %.1f fps | %s | %s",
        width,
        info.get("height", 0),
        info.get("fps", 0),
        _format_timedelta(duration) if duration else "duración desconocida",
        f"{info.get('size_mb', 0):.1f} MB" if info.get("size_mb") else "tamaño desconocido",
    )

    # ── 2. Determinar imgsz óptimo ────────────────────────────────────────
    imgsz = get_optimal_imgsz(width)
    logger.info("[preprocessor] imgsz recomendado para YOLO: %d", imgsz)

    # ── 3. Pre-procesar si necesario ──────────────────────────────────────
    processed_path = video_path
    was_processed = False

    reasons = _preprocess_reasons(
        info,
        max_height=max_height,
        start_s=start_s,
        end_s=end_s,
        fix_vfr=fix_vfr,
    )
    if skip_preprocess:
        logger.info("[preprocessor] --skip-preprocess activo: se omite el pre-proceso.")
        if "hdr" in reasons:
            logger.warning(
                "⚠ [preprocessor] El video es HDR (%s) y NO se tonemapeará: "
                "OpenCV lo decodificará lavado (balón/líneas/dorsales con "
                "menos contraste).",
                info.get("color_transfer") or info.get("pix_fmt"),
            )
    elif reasons:
        logger.info(
            "[preprocessor] Video %s necesita pre-proceso (%s). Iniciando...",
            video_path.name,
            " + ".join(reasons),
        )
        try:
            extra_kw: dict = {}
            if not fix_vfr:
                extra_kw["fix_vfr"] = False
            if not allow_stream_copy:
                extra_kw["allow_stream_copy"] = False
            if workers != "auto":
                extra_kw["workers"] = workers
            processed_path = preprocess_video(
                video_path,
                start_s=start_s,
                end_s=end_s,
                max_height=max_height,
                encoder=encoder,
                faststart=faststart,
                timeout_s=timeout_s,
                strict_disk=strict_disk,
                **extra_kw,
            )
            was_processed = (processed_path != video_path)
            if was_processed:
                processed_info = get_video_info(processed_path)
                imgsz = get_optimal_imgsz(processed_info.get("width", width))
                logger.info(
                    "[preprocessor] Video pre-procesado desde %d px → %s. "
                    "Nuevo imgsz: %d",
                    width,
                    processed_path.name,
                    imgsz,
                )
        except RuntimeError as e:
            logger.warning(
                "⚠ [preprocessor] Falló el pre-proceso: %s. Continuando con "
                "el video original.",
                e,
            )
    else:
        logger.info(
            "[preprocessor] Video SDR y dentro del límite 4K (%d px). "
            "No necesita pre-proceso.",
            width,
        )

    return {
        "processed_path": processed_path,
        "imgsz": imgsz,
        "was_processed": was_processed,
        "original_info": info,
    }


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="video_preprocessor.py",
        description="Aduana de video CLARA (recorte, HDR→SDR, escala, VFR→CFR, NVDEC/NVENC).",
    )
    p.add_argument("video", help="Ruta al video de entrada.")
    p.add_argument("--desde", type=float, default=None, dest="start_s",
                   help="Segundo inicial para recortar (-ss antes de -i).")
    p.add_argument("--hasta", type=float, default=None, dest="end_s",
                   help="Segundo final del recorte.")
    p.add_argument("--encoder", choices=list(_VALID_ENCODERS), default="auto",
                   help="Encoder de video: auto (NVENC si hay NVIDIA), nvenc o cpu.")
    p.add_argument("--max-height", type=int, default=None, dest="max_height",
                   help="Alto máximo de salida (ej. 1080 para bajar 4K a 1080p).")
    p.add_argument("--target-width", type=int, default=3840, dest="target_width",
                   help="Ancho máximo de salida (default: 3840).")
    p.add_argument("--no-faststart", action="store_true",
                   help="Omite -movflags +faststart (evita doble escritura en >50 GB).")
    p.add_argument("--timeout", type=int, default=_DEFAULT_TIMEOUT_S, dest="timeout_s",
                   help="Timeout en segundos para ffmpeg (0 = sin límite).")
    p.add_argument("--strict-disk", action="store_true",
                   help="Aborta si el espacio libre es < 2x el tamaño estimado.")
    p.add_argument("--crf", type=int, default=18, help="CRF para libx264 (default 18).")
    p.add_argument("--preset", default="fast", help="Preset para libx264 (default fast).")
    p.add_argument("--nvenc-gpu", type=int, default=None, dest="nvenc_gpu",
                   help="Índice de GPU NVIDIA para NVDEC/NVENC (-gpu N; auto=1 en >=2 GPUs).")
    p.add_argument("--workers", default="auto",
                   help="Workers en paralelo por segmentos para videos largos: auto o 1..8.")
    p.add_argument("--no-fix-vfr", action="store_true", dest="no_fix_vfr",
                   help="Desactiva la normalización automática VFR → CFR.")
    p.add_argument("--no-stream-copy", action="store_true", dest="no_stream_copy",
                   help="Fuerza re-codificación exacta al cuadro en recortes SDR.")
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _build_argparser().parse_args()
    out = preprocess_video(
        Path(args.video),
        target_width=args.target_width,
        crf=args.crf,
        preset=args.preset,
        start_s=args.start_s,
        end_s=args.end_s,
        max_height=args.max_height,
        encoder=args.encoder,
        faststart=not args.no_faststart,
        timeout_s=args.timeout_s,
        strict_disk=args.strict_disk,
        nvenc_gpu=args.nvenc_gpu,
        fix_vfr=not args.no_fix_vfr,
        allow_stream_copy=not args.no_stream_copy,
        workers=args.workers,
    )
    print(f"[preprocessor] Listo: {out}")


if __name__ == "__main__":
    main()
