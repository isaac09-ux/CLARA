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
_MIN_FREE_SPACE_RATIO = 2.0   # advertir si el disco libre es < 2x el tamaño original
_CLARA_SUFFIX = "_clara.mp4"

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

def _preprocess_reasons(info: dict, target_width: int = 3840) -> list:
    """Motivos (lista de str) por los que un video debe pre-procesarse.

    Vacía = el video entra directo al pipeline. Motivos posibles:
      - "hdr": transferencia HDR (PQ/HLG) — OpenCV lo decodifica lavado.
      - "escala": ancho mayor al límite del pipeline (4K).
    """
    reasons = []
    if info.get("is_hdr"):
        reasons.append("hdr")
    width = info.get("width")
    if width is None:
        logger.warning("No se pudo determinar el ancho del video; asumiendo "
                       "que NO necesita escalado.")
    elif width > target_width:
        reasons.append("escala")
    return reasons


def needs_preprocessing(video_path: Path) -> bool:
    """Determina si el video requiere pre-proceso antes de la inferencia
    (>4K de ancho, o HDR que hay que tonemapear a SDR)."""
    return bool(_preprocess_reasons(get_video_info(video_path)))


def _build_filter_chain(info: dict, target_width: int = 3840) -> str:
    """Cadena -vf según los motivos: tonemap HDR→SDR y/o escalado a 4K.
    Devuelve "" si el video no necesita nada (pura, testeable sin ffmpeg)."""
    reasons = _preprocess_reasons(info, target_width)
    parts = []
    if "hdr" in reasons:
        parts.append(_HDR_TONEMAP_FILTER)
    if "escala" in reasons:
        # height=-2: ffmpeg calcula la altura a múltiplo de 2 (libx264)
        parts.append(f"scale={target_width}:-2")
    return ",".join(parts)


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
) -> Path:
    """Corrige un video para el pipeline con UNA pasada de ffmpeg: tonemap
    HDR→SDR si es HDR, y/o escalado a target_width si excede 4K.

    El archivo de salida se guarda como {nombre_original}_clara.mp4 en el mismo
    directorio. Si ya existe un archivo procesado con la misma duración (dentro
    de 0.5 s), se salta el re-proceso.

    Args:
        video_path: Ruta al video original.
        target_width: Ancho objetivo en píxeles (default 3840 = 4K).
        crf: Constant Rate Factor para libx264 (default 18, visually lossless).
        preset: Preset de velocidad de libx264 (default 'fast').

    Returns:
        Path al archivo procesado (_clara.mp4).

    Raises:
        RuntimeError: si ffmpeg falla y no hay fallback posible.
    """
    video_path = Path(video_path)
    info = get_video_info(video_path)
    original_duration = info.get("duration")
    original_width = info.get("width", 0)

    # ── Nombre de salida ──────────────────────────────────────────────────
    stem = video_path.stem  # nombre sin extensión
    output_path = video_path.with_name(f"{stem}_clara.mp4")

    # ── Skip si ya existe y tiene la misma duración ───────────────────────
    if output_path.exists():
        try:
            existing_info = get_video_info(output_path)
            existing_duration = existing_info.get("duration")
            if (
                original_duration is not None
                and existing_duration is not None
                and abs(original_duration - existing_duration) <= _DURATION_TOLERANCE_S
            ):
                logger.warning(
                    "⚠ [preprocessor] %s ya existe con la misma duración "
                    "(orig %.1fs, exist %.1fs). Saltando re-proceso.",
                    output_path.name,
                    original_duration,
                    existing_duration,
                )
                return output_path
        except Exception:
            # Si falla la lectura del existente, re-procesamos
            logger.warning(
                "⚠ [preprocessor] No se pudo leer %s; se re-procesará.",
                output_path.name,
            )

    # ── Verificar espacio en disco ────────────────────────────────────────
    if info.get("size_mb") is not None:
        _check_disk_space(video_path, info["size_mb"])

    # ── Cadena de filtros según lo que el video necesite ──────────────────
    orig_w = info.get("width", 1920)
    orig_h = info.get("height", 1080)
    vf_chain = _build_filter_chain(info, target_width)
    if not vf_chain:
        logger.info(
            "[preprocessor] El video ya es SDR y ≤ %d px de ancho. "
            "No necesita pre-proceso.",
            target_width,
        )
        return video_path  # devolver el original; no necesita _clara.mp4

    # ── Comando ffmpeg ────────────────────────────────────────────────────
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError(
            "ffmpeg no encontrado en el PATH. Instala ffmpeg:\n"
            "  Windows: winget install ffmpeg   o   choco install ffmpeg\n"
            "  Linux:   sudo apt install ffmpeg\n"
            "  macOS:   brew install ffmpeg"
        )

    cmd = [
        ffmpeg_bin,
        "-y",                           # sobrescribir si existe
        "-v", "error",                  # solo errores a stderr (va fusionado)
        "-i", str(video_path),
        "-vf", vf_chain,
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", preset,
        "-c:a", "aac",                  # audio AAC (compatible universalmente)
        "-b:a", "128k",
        "-movflags", "+faststart",      # optimiza para streaming/web
        "-progress", "pipe:1",          # progreso parseable por stdout
        "-nostats",                     # no imprimir estadísticas duplicadas
        str(output_path),
    ]

    logger.info(
        "🎬 [preprocessor] Pre-proceso (%s): %dx%d %s (CRF=%d, preset=%s).\n"
        "    Origen:  %s\n    Destino: %s",
        " + ".join(_preprocess_reasons(info, target_width)),
        orig_w,
        orig_h,
        f"[{info.get('color_transfer') or info.get('pix_fmt') or '?'}]"
        if info.get("is_hdr") else "",
        crf,
        preset,
        video_path.name,
        output_path.name,
    )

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
                if original_duration and original_duration > 0:
                    pct = min(100, (time_us / 1_000_000) / original_duration * 100)
                    if int(pct) != last_pct:
                        last_pct = int(pct)
                        sys.stdout.write(
                            f"\r    ⏳ [preprocessor] Progreso: {last_pct}%"
                        )
                        sys.stdout.flush()

        process.wait(timeout=7200)  # timeout de 2 horas para videos largos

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


def _check_disk_space(video_path: Path, size_mb: float) -> None:
    """Advierte si el disco tiene menos de 2x el tamaño del video original."""
    try:
        disk_usage = shutil.disk_usage(video_path.parent)
        free_mb = disk_usage.free / (1024 * 1024)
        needed_mb = size_mb * _MIN_FREE_SPACE_RATIO
        if free_mb < needed_mb:
            logger.warning(
                "⚠ [preprocessor] ESPACIO BAJO EN DISCO: %.0f MB libres, "
                "se necesitan ~%.0f MB (%.1fx el tamaño del video original "
                "de %.0f MB). El procesamiento puede fallar si se llena el disco.",
                free_mb,
                needed_mb,
                _MIN_FREE_SPACE_RATIO,
                size_mb,
            )
    except Exception:
        # No bloqueante: si no podemos verificar el disco, seguimos
        pass


# ═══════════════════════════════════════════════════════════════════════════════
#  FUNCIÓN PRINCIPAL — orquestación del pre-procesamiento
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_for_clara(video_path: Path, skip_preprocess: bool = False) -> dict:
    """Función principal de pre-procesamiento para CLARA.

    Detecta la resolución del video, lo escala si es necesario, y devuelve
    la ruta procesada junto con el imgsz óptimo para YOLO.

    Args:
        video_path: Ruta al video original.
        skip_preprocess: Si True, no escala el video aunque lo necesite.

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

    reasons = _preprocess_reasons(info)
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
            processed_path = preprocess_video(video_path)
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
