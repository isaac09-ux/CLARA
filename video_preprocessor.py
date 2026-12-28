"""
video_preprocessor.py — Pre-procesamiento automático de video para CLARA.

La ADUANA de video del pipeline: todo video pasa por aquí antes de la
inferencia y sale listo para OpenCV/YOLO/SAM3/OCR. Dos correcciones
automáticas (una pasada de ffmpeg aunque apliquen ambas):

  - HDR → SDR: los teléfonos graban HEVC 10-bit HDR10/HLG (BT.2020/PQ) y
    OpenCV lo decodifica LAVADO — mata contraste de balón, líneas y dorsales.
    Se tonemapea a BT.709 8-bit (zscale+hable, receta validada frame a frame
    con el scouting del ISSSTE 2026-07-05).
  - >4K → 4K: escala preservando aspect ratio (límite del pipeline).

Usa ffprobe/ffmpeg vía subprocess.

Uso principal:
    from video_preprocessor import prepare_for_clara
    result = prepare_for_clara(Path("data/video_8k.mp4"))
    # result = {"processed_path": Path(...), "imgsz": 1280, "was_processed": True}
"""

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger("clara.preprocessor")

# ── Constantes ────────────────────────────────────────────────────────────────
_FALLBACK_FPS = 30.0
_DURATION_TOLERANCE_S = 0.5
_MIN_FREE_SPACE_RATIO = 2.0   # advertir si el disco libre es < 2x el tamaño esperado
_CLARA_SUFFIX = "_clara.mp4"
_DEFAULT_TIMEOUT_S = 7200
_VALID_ENCODERS = ("auto", "nvenc", "cpu")

# Tonemap HDR→SDR (BT.2020/PQ o HLG → BT.709 8-bit). hable conserva sombras y
# no quema los ventanales del gimnasio; desat=0 evita lavar los uniformes.
_HDR_TONEMAP_FILTER = ("zscale=t=linear:npl=100,tonemap=hable:desat=0,"
                       "zscale=p=bt709:t=bt709:m=bt709,format=yuv420p")


def _format_timedelta(seconds: float) -> str:
    """Devuelve 'Xm Ys' legible para humanos."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


# ═══════════════════════════════════════════════════════════════════════════════
#  FFPROBE — extracción de metadatos del video
# ═══════════════════════════════════════════════════════════════════════════════

def get_video_info(video_path: Path) -> dict:
    """Extrae metadatos del video usando ffprobe.

    Args:
        video_path: Ruta al archivo de video.

    Returns:
        dict con keys: width, height, duration, fps, codec, size_mb, bitrate.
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

    # ── Buscar el primer stream de video ───────────────────────────────────
    video_stream = None
    streams = probe.get("streams", [])
    for s in streams:
        if s.get("codec_type") == "video":
            video_stream = s
            break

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

    # fps: avg_frame_rate suele ser una fracción "30000/1001" o "30/1"
    fps_str = video_stream.get("avg_frame_rate", "0/1")
    fps = None
    if fps_str and "/" in fps_str:
        try:
            num, den = fps_str.split("/")
            den_val = int(den)
            if den_val != 0:
                fps = float(num) / den_val
        except (ValueError, ZeroDivisionError):
            pass
    if fps is None or fps <= 0:
        # fallback: r_frame_rate
        r_fps_str = video_stream.get("r_frame_rate", "0/1")
        try:
            num, den = r_fps_str.split("/")
            den_val = int(den)
            if den_val != 0:
                fps = float(num) / den_val
        except (ValueError, ZeroDivisionError):
            pass
    if fps is None or fps <= 0:
        fps = _FALLBACK_FPS

    codec = video_stream.get("codec_name")

    # size en MB desde el container
    size_bytes_str = probe.get("format", {}).get("size")
    size_mb = float(size_bytes_str) / (1024 * 1024) if size_bytes_str else None

    # bitrate en kbps desde el container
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

    return {
        "width": width,
        "height": height,
        "duration": duration,
        "fps": fps,
        "codec": codec,
        "size_mb": size_mb,
        "bitrate": bitrate,
        "pix_fmt": pix_fmt or None,
        "color_transfer": color_transfer,
        "color_primaries": color_primaries,
        "is_hdr": is_hdr,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  DETECCIÓN DE NECESIDAD DE PRE-PROCESAMIENTO
# ═══════════════════════════════════════════════════════════════════════════════

def _preprocess_reasons(
    info: dict,
    target_width: int = 3840,
    max_height: int | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
) -> list:
    """Motivos (lista de str) por los que un video debe pre-procesarse.

    Vacía = el video entra directo al pipeline. Motivos posibles:
      - "hdr": transferencia HDR (PQ/HLG) — OpenCV lo decodifica lavado.
      - "escala": ancho mayor al límite del pipeline (4K) o alto > max_height.
      - "recorte": se pidió recortar un tramo (--desde / --hasta).
    """
    reasons = []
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
    if start_s is not None or end_s is not None:
        reasons.append("recorte")
    return reasons


def needs_preprocessing(
    video_path: Path,
    target_width: int = 3840,
    max_height: int | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
) -> bool:
    """Determina si el video requiere pre-proceso antes de la inferencia
    (>4K de ancho, >max_height, recorte o HDR que hay que tonemapear a SDR)."""
    return bool(
        _preprocess_reasons(
            get_video_info(video_path),
            target_width=target_width,
            max_height=max_height,
            start_s=start_s,
            end_s=end_s,
        )
    )


def _build_filter_chain(
    info: dict,
    target_width: int = 3840,
    max_height: int | None = None,
) -> str:
    """Cadena -vf según los motivos: tonemap HDR→SDR y/o escalado.
    Devuelve "" si el video no necesita filtros (pura, testeable sin ffmpeg)."""
    reasons = _preprocess_reasons(info, target_width=target_width, max_height=max_height)
    parts = []
    if "hdr" in reasons:
        parts.append(_HDR_TONEMAP_FILTER)
    if "escala" in reasons:
        width = info.get("width")
        height = info.get("height")
        if max_height is not None and height is not None and height > max_height:
            scaled_w = (width * max_height / height) if width else 0
            if not width or scaled_w <= target_width:
                # width=-2: ffmpeg calcula el ancho a múltiplo de 2
                parts.append(f"scale=-2:{max_height}")
            else:
                parts.append(f"scale={target_width}:-2")
        else:
            # height=-2: ffmpeg calcula la altura a múltiplo de 2 (libx264/nvenc)
            parts.append(f"scale={target_width}:-2")
    return ",".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
#  DETECCIÓN DE ENCODER (NVIDIA NVENC vs CPU libx264)
# ═══════════════════════════════════════════════════════════════════════════════

def _has_nvidia_cuda() -> bool:
    """True si hay GPU NVIDIA CUDA disponible (best-effort, nunca lanza)."""
    try:
        import torch
        if torch.cuda.is_available() and not getattr(torch.version, "hip", None):
            return True
    except Exception:
        pass
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            r = subprocess.run(
                [nvidia_smi, "-L"], capture_output=True, text=True, timeout=5
            )
            if r.returncode == 0 and "GPU " in (r.stdout or ""):
                return True
        except Exception:
            pass
    return False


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
    import os
    raw = str(os.environ.get("CLARA_NVENC_GPU", "") or "").strip()
    if raw:
        try:
            idx = int(raw)
            if idx >= 0:
                return idx
        except ValueError:
            pass
    try:
        import torch
        if (torch.cuda.is_available()
                and not getattr(torch.version, "hip", None)
                and torch.cuda.device_count() >= 2):
            return 1
    except Exception:
        pass
    return None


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
) -> list[str]:
    """Construye el comando ffmpeg completo (puro, testeable sin ejecutar)."""
    cmd = [ffmpeg_bin, "-y", "-v", "error"]
    # -ss ANTES de -i para fast-seek sin decodificar desde t=0 (clave en >50 GB)
    if start_s is not None and start_s > 0:
        cmd += ["-ss", f"{start_s:g}"]
    cmd += ["-i", str(video_path)]
    if end_s is not None:
        clip_dur = end_s - (start_s or 0.0)
        cmd += ["-t", f"{clip_dur:g}"]
    if vf_chain:
        cmd += ["-vf", vf_chain]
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
            "-rc", "vbr",
            "-cq", "20",
            "-b:v", "0",
            "-maxrate", maxrate,
            "-bufsize", bufsize,
        ]
    else:
        cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", preset]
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

    Args:
        width: Ancho en píxeles del frame de entrada.

    Returns:
        imgsz recomendado para YOLO.
    """
    if width <= 1920:
        return 640
    return 1280


# ═══════════════════════════════════════════════════════════════════════════════
#  PRE-PROCESAMIENTO CON FFMpeg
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
) -> Path:
    """Corrige un video para el pipeline con UNA pasada de ffmpeg: recorte
    opcional (--desde/--hasta), tonemap HDR→SDR y/o escalado.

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

    Returns:
        Path al archivo procesado (_clara.mp4).

    Raises:
        ValueError: si los parámetros de recorte o encoder son inválidos.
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
            ):
                logger.warning(
                    "⚠ [preprocessor] %s ya existe con la misma duración "
                    "(esp %.1fs, exist %.1fs). Saltando re-proceso.",
                    output_path.name,
                    expected_duration,
                    existing_duration,
                )
                return output_path
        except Exception:
            # Si falla la lectura del existente, re-procesamos
            logger.warning(
                "⚠ [preprocessor] No se pudo leer %s; se re-procesará.",
                output_path.name,
            )

    # ── Motivos y cadena de filtros ───────────────────────────────────────
    orig_w = info.get("width", 1920)
    orig_h = info.get("height", 1080)
    reasons = _preprocess_reasons(
        info,
        target_width=target_width,
        max_height=max_height,
        start_s=start_s,
        end_s=end_s,
    )
    if not reasons:
        logger.info(
            "[preprocessor] El video ya es SDR y dentro de los límites. "
            "No necesita pre-proceso."
        )
        return video_path  # devolver el original; no necesita _clara.mp4

    vf_chain = _build_filter_chain(
        info, target_width=target_width, max_height=max_height
    )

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

    # ── Comando ffmpeg ────────────────────────────────────────────────────
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError(
            "ffmpeg no encontrado en el PATH. Instala ffmpeg:\n"
            "  Windows: winget install ffmpeg   o   choco install ffmpeg\n"
            "  Linux:   sudo apt install ffmpeg\n"
            "  macOS:   brew install ffmpeg"
        )

    codec = _resolve_video_encoder(encoder, ffmpeg_bin)
    eff_nvenc_gpu = (
        (nvenc_gpu if nvenc_gpu is not None else _default_nvenc_gpu())
        if codec == "h264_nvenc"
        else None
    )
    out_h = min(orig_h, max_height) if (max_height and orig_h) else orig_h
    cmd = _build_ffmpeg_cmd(
        ffmpeg_bin=ffmpeg_bin,
        video_path=video_path,
        output_path=output_path,
        vf_chain=vf_chain,
        codec=codec,
        crf=crf,
        preset=preset,
        start_s=start_s,
        end_s=end_s,
        faststart=faststart,
        output_height=out_h,
        nvenc_gpu=eff_nvenc_gpu,
    )

    logger.info(
        "🎬 [preprocessor] Pre-proceso (%s): %dx%d %s (codec=%s, faststart=%s).\n"
        "    Origen:  %s\n    Destino: %s",
        " + ".join(reasons),
        orig_w,
        orig_h,
        f"[{info.get('color_transfer') or info.get('pix_fmt') or '?'}]"
        if info.get("is_hdr") else "",
        codec,
        faststart,
        video_path.name,
        output_path.name,
    )

    wait_timeout = None if (timeout_s is None or timeout_s <= 0) else timeout_s

    try:
        # stderr FUSIONADO a stdout: con stderr=PIPE sin drenar, ffmpeg se
        # bloquea al llenarse el buffer del pipe (deadlock visto en vivo con
        # el tonemap HDR) — el padre solo leía stdout. Se guarda una cola de
        # líneas no-progreso para reportar errores.
        from collections import deque
        stderr_tail = deque(maxlen=40)
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
        )

        # ── Parsear progreso desde stdout ─────────────────────────────────
        last_pct = -1
        for line in process.stdout:
            line = line.strip()
            if line and "=" not in line:
                stderr_tail.append(line)
            if line.startswith("out_time_us="):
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

        # Limpiar línea de progreso
        if last_pct >= 0:
            sys.stdout.write("\r" + " " * 50 + "\r")
            sys.stdout.flush()

        if process.returncode != 0:
            raise RuntimeError(
                f"ffmpeg falló con código {process.returncode} al procesar "
                f"{video_path.name}.\nstderr: "
                f"{' | '.join(stderr_tail)[:1000]}"
            )

        # ── Verificar que el archivo de salida sea válido ─────────────────
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(
                f"ffmpeg terminó sin error pero {output_path.name} no existe "
                f"o está vacío."
            )

        output_info = get_video_info(output_path)
        logger.info(
            "✓ [preprocessor] Pre-proceso completado: %dx%d@%.1ffps → "
            "%dx%d@%.1ffps | %.1f MB (orig %.1f MB) | %s",
            orig_w,
            orig_h,
            info.get("fps", 0),
            output_info.get("width", 0),
            output_info.get("height", 0),
            output_info.get("fps", 0),
            output_info.get("size_mb", 0),
            info.get("size_mb", 0),
            output_path.name,
        )
        return output_path

    except subprocess.TimeoutExpired:
        process.kill()
        raise RuntimeError(
            f"ffmpeg excedió el tiempo límite procesando {video_path.name}. "
            f"El video podría ser demasiado largo o el preset demasiado lento."
        )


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
        # No bloqueante: si no podemos consultar el disco, seguimos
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
) -> dict:
    """Función principal de pre-procesamiento para CLARA.

    Detecta la resolución/HDR del video, aplica recorte/tonemap/escala si es
    necesario, y devuelve la ruta procesada junto con el imgsz óptimo para YOLO.

    Args:
        video_path: Ruta al video original.
        skip_preprocess: Si True, no pre-procesa el video aunque lo necesite.
        start_s: Segundo inicial opcional para recorte previo.
        end_s: Segundo final opcional para recorte previo.
        max_height: Alto máximo opcional (ej. 1080).
        encoder: 'auto' | 'nvenc' | 'cpu'.
        faststart: Si False omite -movflags +faststart (batch en nube).
        timeout_s: Timeout en segundos (0 o None = sin límite).
        strict_disk: Si True exige 2x espacio libre en disco.

    Returns:
        dict con:
            processed_path: Path al video listo para inferencia
                           (el original o el _clara.mp4 procesado).
            imgsz: Tamaño de entrada recomendado para YOLO.
            was_processed: True si se creó un _clara.mp4 nuevo en esta llamada.
            original_info: dict con metadatos del video original.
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
            processed_path = preprocess_video(
                video_path,
                start_s=start_s,
                end_s=end_s,
                max_height=max_height,
                encoder=encoder,
                faststart=faststart,
                timeout_s=timeout_s,
                strict_disk=strict_disk,
            )
            was_processed = (processed_path != video_path)
            if was_processed:
                # Recalcular imgsz después del escalado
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
            # Conservar original y continuar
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
        description="Aduana de video CLARA (recorte, HDR→SDR, escala, NVENC).",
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
                   help="Índice de GPU NVIDIA para h264_nvenc (-gpu N; auto=1 en máquinas >=2 GPUs).")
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
    )
    print(f"[preprocessor] Listo: {out}")


if __name__ == "__main__":
    main()
