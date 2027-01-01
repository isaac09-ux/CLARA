#!/usr/bin/env python3
"""
lucia_pipeline.py — Orquestador principal CLARA → LUCIA.

Flujo completo:
  1. Pre-procesamiento de video (escalado de >4K a 4K) vía video_preprocessor
  2. Calibración de cancha (auto o manual)
  3. Detección y pose single-pass YOLO26x-pose (GPU) + seguimiento ByteTrack / Deep OC-SORT (CPU)
  4. VballNet detección de balón + post-procesado biomecánico en CPU
  5. Scouting cognitivo (juez VLM opcional)

Uso:
    python lucia_pipeline.py data/video.mp4 --calibration data/cal.json
    python lucia_pipeline.py data/video_8k.mp4 --court-consensus
    python lucia_pipeline.py data/video.mp4 --calibration cal.json --force
    python lucia_pipeline.py data/video.mp4 --skip-preprocess --imgsz 960
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# ── Asegurar que src/ está en el path para importar módulos internos ──────────
_SCRIPT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _SCRIPT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# ── Pre-procesador de video ───────────────────────────────────────────────────
from video_preprocessor import prepare_for_clara, get_video_info

# ── Módulos internos de CLARA ─────────────────────────────────────────────────
import device_utils
import player_tracking
from radio_embedder import RADIO_MODEL

# Configurar logging con el mismo formato que el resto del proyecto
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# En consolas Windows, forzar utf-8 para los caracteres de caja y emojis
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

logger = logging.getLogger("lucia.pipeline")

# ── Constantes de modo scouting ──────────────────────────────────────────
# Umbral mínimo de score de homografía que el modo scouting acepta
# (más laxo que el normal porque no necesitamos precisión milimétrica para
# scouting rival — nos basta con zonas de ataque aproximadas).
_SCOUTING_CAL_MIN_SCORE = 0.45
_DEFAULT_SCOUTING_GPU_POSE_MODEL = "yolo26x-pose.pt"


def _cuda_acceleration_active() -> bool:
    """True si PyTorch tiene aceleración CUDA activa en este host."""
    try:
        return str(device_utils.pick_torch_device()).startswith("cuda")
    except Exception:
        return False


def _tensorrt_importable() -> bool:
    """True si `tensorrt` está disponible en este entorno Python."""
    try:
        import tensorrt as trt
        return bool(trt is not None and getattr(trt, "__version__", None))
    except Exception:
        return False


def _resolve_yolo_trt_default(
    *,
    mode: str,
    yolo_trt: bool | None,
    eff_yolo_half: bool,
    yolo_half_raw: bool | None = None,
    cuda_active: bool | None = None,
    trt_available: bool | None = None,
) -> bool:
    """Resuelve el flag efectivo de TensorRT FP16 para YOLO:
    - Si se pidió `--no-yolo-half` (`yolo_half_raw is False`), TRT FP16 queda desactivado.
    - Si el usuario pasó `--yolo-trt` o `--no-yolo-trt` explícito, se respeta.
    - Si se omitió (`yolo_trt is None`), auto-activa `True` en `--mode scouting`
      con CUDA activo, `eff_yolo_half=True` y `tensorrt` importable."""
    if yolo_half_raw is False:
        if yolo_trt is True:
            logger.warning(
                "⚠ [lucia] --yolo-trt ignorado porque se pidió --no-yolo-half (FP32)."
            )
        return False
    if yolo_trt is not None:
        return bool(yolo_trt)
    if cuda_active is None:
        cuda_active = _cuda_acceleration_active()
    if trt_available is None:
        trt_available = _tensorrt_importable()
    return bool(mode == "scouting" and cuda_active and eff_yolo_half and trt_available)


def _resolve_scouting_gpu_defaults(
    *,
    mode: str,
    pose_mode: str | None,
    person_model_path: str | None,
    ball_detector: str,
    ball_model_path: str | None,
    yolo_half: bool | None,
    cuda_active: bool | None = None,
) -> tuple[str, str | None, bool, bool]:
    """Resuelve los defaults de producción GPU para `--mode scouting`.

    Cuando `--mode scouting` corre con aceleración CUDA activa y el usuario NO
    pasó explícitamente `--pose` ni `--person-model` (y el detector de balón es
    compatible con YOLO-pose, es decir NO es `--ball-detector yolo` sin
    `--ball-model`), promueve automáticamente:
      - `pose_mode = "yolo"`
      - `person_model_path = "yolo26x-pose.pt"`
      - `yolo_half = True` (respetando `--no-yolo-half` / `yolo_half=False`)

    En cualquier otro caso (CPU, `--mode normal`, `--pose` o `--person-model`
    explícitos, o `--ball-detector yolo` sin `--ball-model`), mantiene los
    defaults históricos (`pose_mode="none"`, `yolo_half=False`).

    Returns:
        `(eff_pose_mode, eff_person_model_path, eff_yolo_half, auto_applied)`
    """
    if cuda_active is None:
        cuda_active = _cuda_acceleration_active()

    ball_compat = not (ball_detector == "yolo" and not ball_model_path)
    auto_applied = (
        mode == "scouting"
        and bool(cuda_active)
        and pose_mode is None
        and person_model_path is None
        and ball_compat
    )
    if auto_applied:
        eff_pose = "yolo"
        eff_person_model: str | None = _DEFAULT_SCOUTING_GPU_POSE_MODEL
        eff_yolo_half = True if yolo_half is None else bool(yolo_half)
    else:
        eff_pose = "none" if pose_mode is None else pose_mode
        eff_person_model = person_model_path
        eff_yolo_half = bool(yolo_half) if yolo_half is not None else False

    return eff_pose, eff_person_model, eff_yolo_half, auto_applied

# ═══════════════════════════════════════════════════════════════════════════════
#  CALIBRATION GUARD
# ═══════════════════════════════════════════════════════════════════════════════

def _validate_calibration_input(args: argparse.Namespace, mode: str = "normal") -> None:
    """Valida que tengamos una fuente de calibración o --force.

    La calibración (homografía) es obligatoria para proyectar coordenadas de
    imagen a metros de cancha. Sin ella, las analíticas espaciales (posición
    de jugadoras, zona de cancha, trayectoria del balón) no son posibles.

    --force permite correr SIN calibración para testing/diagnóstico rápido.

    En modo scouting, la guarda se relaja:
      - Si NO hay ninguna fuente de calibración, se activa --force
        automáticamente (corremos igual, el reporte lo marca).
      - Si hay calibración previa del venue, se usa aunque el score
        interior sea bajo (≥0.45), porque para scouting rival nos basta
        con zonas de ataque aproximadas.
    """
    has_cal = any([
        args.calibration is not None,
        args.court_model is not None,
        args.court_seg_model is not None,
        args.court_sam is not None,
    ])

    # ── Modo scouting: permitir pase sin calibración con --force automático ──
    if mode == "scouting":
        logger.info(
            "[lucia] Modo scouting activo: aplica la misma validación geométrica "
            "estricta si hay calibración, o --force automático si no hay cal."
        )
        if not has_cal and not args.force:
            logger.warning(
                "⚠ [lucia] Modo scouting sin calibración — ejecutando pase CV "
                "completo en coordenadas de imagen (sin homografía/zonas de cancha)."
            )
            args.force = True

    if not has_cal and not args.force:
        print(
            "\n❌ [lucia] ERROR: Se requiere calibración de cancha.\n"
            "   Opciones:\n"
            "     --calibration cal.json         (manual, vía MIRA)\n"
            "     --court-model modelo.pt        (auto, keypoints)\n"
            "     --court-seg-model best.pt      (auto, segmentación)\n"
            "     --court-sam sam3.pt            (auto, SAM3)\n"
            "     --force                        (omitir calibración, solo diagnóstico)\n"
            "     --mode scouting                (corre pase CV sin calibración)\n"
        )
        sys.exit(1)

    if has_cal and args.force:
        logger.info(
            "[lucia] --force activo con calibración presente: "
            "la calibración se usará normalmente."
        )

    if not has_cal and args.force and mode != "scouting":
        logger.warning(
            "⚠ [lucia] Ejecutando SIN calibración (--force). "
            "Las analíticas espaciales estarán DESACTIVADAS. "
            "Esto es solo para diagnóstico rápido."
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  SCOUTING REPORT — formato de salida para modo scouting rival
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_homography_score(calibration_path: str | None) -> float | None:
    """Extrae el interior_score de un cal.json si existe."""
    if not calibration_path:
        return None
    cal_file = Path(calibration_path)
    if not cal_file.exists():
        return None
    try:
        cal_data = json.loads(cal_file.read_text())
        return cal_data.get("auto_calibration", {}).get("interior_score")
    except (json.JSONDecodeError, OSError):
        return None


def _build_scouting_report(
    clara_output_dir: Path,
    *,
    homography_score: float | None = None,
    forced: bool = False,
    data: dict | None = None,
) -> dict:
    """Transforma la salida de CLARA en un reporte de scouting con equipos
    posicionales (team_a / team_b por lado de cancha).

    Formato de salida obligatorio:
      {
        "mode": "scouting",
        "venue": {"homography_score": float, "forced": bool},
        "team_a": {"side": "left|right", "metrics_per_player": {}},
        "team_b": {"side": "right|left", "metrics_per_player": {}},
        "tactical_flags": {}
      }

    team_a y team_b NO tienen nombre — son posicionales. El caller decide
    cómo etiquetarlos después.
    """
    report: dict = {
        "mode": "scouting",
        "venue": {
            "homography_score": homography_score,
            "forced": forced,
        },
        "team_a": {"side": "left", "metrics_per_player": {}},
        "team_b": {"side": "right", "metrics_per_player": {}},
        "tactical_flags": {},
    }

    if data is None:
        scouting_json = clara_output_dir / "scouting_data.json"
        if not scouting_json.exists():
            logger.warning(
                "[lucia] No se encontró scouting_data.json en %s — "
                "reporte scouting sin métricas de jugadoras.",
                clara_output_dir,
            )
            report["_warning"] = "CLARA no produjo scouting_data.json"
            return report

        try:
            data = json.loads(scouting_json.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            logger.error("[lucia] Error leyendo scouting_data.json: %s", e)
            report["_warning"] = f"Error de lectura: {e}"
            return report

    # ── Extraer datos base ─────────────────────────────────────────────
    is_calibrated = bool(data.get("calibrated", True))
    report["venue"]["calibrated"] = is_calibrated
    tracks = data.get("tracks", [])
    touches = data.get("touches", [])
    rallies = data.get("rallies", [])
    court_size = data.get("court_size_m") or [9, 18]
    frame_size = data.get("frame_size_px") or []
    frame_w = float(frame_size[0]) if len(frame_size) >= 1 and frame_size[0] else None

    if not tracks:
        logger.warning("[lucia] scouting_data.json sin tracks — reporte vacío.")
        report["_warning"] = "CLARA no detectó tracks de jugadoras"
        return report

    # ── Separar jugadoras en dos equipos por LADO DE LA RED ─────────────
    # Los equipos se separan por el eje Y respecto a la RED (no por el ancho X:
    # ambos equipos abarcan todo el ancho). Se usa el campo `side` (A/B) que
    # clara ya calcula (mediana de court_y vs court_h/2); fallback a la mediana
    # de Y vs net_y. Sin calibración se cae a team (ViT) o mitad izq/der de la
    # imagen. En MEDIA cancha sólo hay UN equipo en cuadro -> todo va a team_a.
    half = bool(data.get("half_court", False))
    court_l = float(court_size[1]) if len(court_size) > 1 else 18.0
    net_y = data.get("net_y")
    ref_y = float(net_y) if net_y is not None else court_l / 2.0
    samples_by_track: dict = {}
    for ts in data.get("track_samples", []):
        tid = ts.get("id")
        if tid is not None:
            samples_by_track[tid] = ts.get("samples", [])

    left_tracks: dict = {}   # lado A
    right_tracks: dict = {}  # lado B (vacío en media cancha)
    for track in tracks:
        tid = track.get("id")
        if tid is None:
            continue
        side = track.get("side")
        if side not in ("A", "B"):
            ys = [float(s["court_y"]) for s in samples_by_track.get(tid, [])
                  if s.get("court_y") is not None]
            if not ys:
                avg = track.get("avg_court_pos_m")
                ys = [float(avg[1])] if avg and len(avg) >= 2 else []
            if ys:
                side = "A" if sorted(ys)[len(ys) // 2] <= ref_y else "B"
            elif track.get("team") in ("A", "B"):
                side = track["team"]
            elif (frame_w is not None
                  and isinstance(track.get("avg_img_pos_px"), list)
                  and len(track["avg_img_pos_px"]) >= 1):
                side = "A" if float(track["avg_img_pos_px"][0]) <= frame_w / 2.0 else "B"
            else:
                side = "A"          # sin datos -> equipo analizado
        if half:
            side = "A"              # media cancha: un solo equipo en cuadro
        (left_tracks if side == "A" else right_tracks)[tid] = track

    # ── Construir metrics_per_player por equipo ─────────────────────────
    def _player_metrics(track_entry: dict) -> dict:
        """Extrae métricas individuales de un track de CLARA."""
        n_samples = track_entry.get("samples", 0)
        dom_zone = track_entry.get("dominant_zone")
        zone_pct = track_entry.get("zone_profile_pct", {})
        avg_pos = track_entry.get("avg_court_pos_m")
        dist = track_entry.get("distance_m")
        speed = track_entry.get("avg_speed_m_per_s")
        entry = {
            "n_samples": n_samples,
            "seconds_tracked": track_entry.get("seconds_tracked"),
            "dominant_zone": dom_zone,
            "zone_profile_pct": zone_pct,
            "avg_court_pos_m": avg_pos,
            "distance_m": dist,
            "avg_speed_m_per_s": speed,
            "reliability": track_entry.get("reliability"),
        }
        if "player_id" in track_entry:
            entry.update(player_id=track_entry["player_id"], player_status=track_entry["player_status"])
        if track_entry.get("avg_img_pos_px") is not None:
            entry["avg_img_pos_px"] = track_entry["avg_img_pos_px"]
        if track_entry.get("pose_stats") is not None:
            entry["pose_stats"] = track_entry["pose_stats"]
        return entry

    report["team_a"]["metrics_per_player"] = {
        str(tid): _player_metrics(t) for tid, t in left_tracks.items()
    }
    report["team_b"]["metrics_per_player"] = {
        str(tid): _player_metrics(t) for tid, t in right_tracks.items()
    }

    # ── Flags tácticos (dict, no list) ──────────────────────────────────
    n_rallies = len(rallies)
    tactical: dict = {}

    # Nunca emitir `fast_offense` con 0 toques cuando no corrió un detector de
    # contactos: sin `touches` reales, `0.0 toques/rally` es ausencia de dato.
    if n_rallies > 0 and len(touches) > 0:
        avg_touches_per_rally = len(touches) / n_rallies
        if avg_touches_per_rally < 3:
            tactical["fast_offense"] = (
                f"Promedio de {avg_touches_per_rally:.1f} toques por rally "
                f"— ataque rápido (sideout en ≤2 toques)."
            )
        elif avg_touches_per_rally > 6:
            tactical["long_rallies"] = (
                f"Promedio de {avg_touches_per_rally:.1f} toques por rally "
                f"— rallies largos, posible defensa sólida."
            )
    elif n_rallies > 0:
        tactical["touches_status"] = "pending_contact_detection"

    # Zona más frecuentada por ocupación de jugadoras (NO indica zona de ataque)
    all_zones: dict = {}
    for t in tracks:
        zprof = t.get("zone_profile_pct", {}) or {}
        for z, pct in zprof.items():
            try:
                all_zones[z] = all_zones.get(z, 0) + int(pct)
            except (TypeError, ValueError):
                pass   # pct nulo/no numérico -> ignorar (no romper el reporte)
    if all_zones:
        top_zone = max(all_zones, key=all_zones.get)
        tactical["zone_preference"] = (
            f"Zona con mayor ocupación registrada: {top_zone} ({all_zones[top_zone]}% acumulado)."
        )

    # Conteo por equipo
    tactical["n_left_players"] = len(left_tracks)
    tactical["n_right_players"] = len(right_tracks)
    if "player_registry" in data:
        # Keep the legacy track-keyed metrics, expose distinct confirmed IDs separately.
        report["player_registry"] = data["player_registry"]
        for label, rows in (("left", left_tracks), ("right", right_tracks)):
            tactical[f"n_{label}_confirmed_players"] = len({
                t["player_id"] for t in rows.values() if t.get("player_status") == "confirmed"
            })
    tactical["n_rallies"] = n_rallies
    tactical["quality_score"] = data.get("quality_score")

    if touches:
        try:
            from tactical_analytics import compute_tactical_summary
            summary = compute_tactical_summary(data)
            report["tactical_analytics"] = summary
            if summary.get("setters"):
                tactical["setters_detected"] = {
                    team: info.get("actor_id")
                    for team, info in summary["setters"].items()
                }
            rec_by_team = (summary.get("reception_quality") or {}).get("by_team") or {}
            if rec_by_team:
                tactical["reception_avg_0_3"] = {
                    team: stats.get("avg_rating_0_3")
                    for team, stats in rec_by_team.items()
                }
        except Exception as exc:  # noqa: BLE001 — degradación limpia si falta algún insumo
            logger.warning("[lucia] No se pudo calcular tactical_analytics: %s", exc)

    report["tactical_flags"] = tactical

    return report


# ═══════════════════════════════════════════════════════════════════════════════
#  INGEST MATCH — punto de entrada de video a LUCIA
# ═══════════════════════════════════════════════════════════════════════════════

def ingest_match(
    video_path: Path,
    calibration_path: str | None = None,
    output_dir: str = "out",
    stride: int = 5,
    person_conf: float = 0.4,
    ball_conf: float = 0.10,
    *,
    # ── Pre-procesamiento ─────────────────────────────────────────────────
    skip_preprocess: bool = False,
    imgsz_override: int | None = None,
    # ── Auto-calibración ──────────────────────────────────────────────────
    court_model: str | None = None,
    court_seg_model: str | None = None,
    court_sam: str | None = None,
    # ── Detector de personas / balón ──────────────────────────────────────
    person_model_path: str | None = None,
    ball_detector: str = "yolo",
    ball_model_path: str | None = None,
    ball_imgsz: int | None = None,
    ball_classes: str | None = None,
    vballnet_model: str | None = None,
    vballnet_stride: int = 1,
    vballnet_threshold: float = 0.5,
    vballnet_cache: bool = True,
    vballnet_pred_step: int = 1,
    vballnet_trt: bool = False,
    vballnet_batch: int = 1,
    # ── Pose ──────────────────────────────────────────────────────────────
    pose_mode: str | None = None,
    pose_stride: int = 1,
    # ── Apariencia / Identificación ───────────────────────────────────────
    vit: bool = False,
    vit_model: str = RADIO_MODEL,
    identify: bool = False,
    roster_path: str | None = None,
    id_model: str = "gemini-helium",
    gcp_project: str | None = None,
    gcp_location: str = "global",
    save_ocr_crops: bool = False,
    id_max_workers: int = 8,
    id_stride: int | None = None,
    id_engine: str | None = None,
    # ── Filtros ───────────────────────────────────────────────────────────
    min_track_samples: int = 15,
    roi_margin_m: float = 2.0,
    use_roi: bool = True,
    track_court: bool = False,
    annotate: bool = True,
    fg_filter: bool = True,
    yolo_half: bool | None = None,
    yolo_group_size: int = 1,
    yolo_trt: bool | None = None,
    trt_cache_dir: str | None = None,
    yolo_trt_rect: bool = False,
    yolo_trt_batch: int = 1,
    # ── Forzar ejecución sin calibración ──────────────────────────────────
    force: bool = False,
    # ── Modo de operación ─────────────────────────────────────────────────
    mode: str = "normal",
    player_tracker: str = "bytetrack",
    reid_model: str | None = None,
    human_review: bool = False,
    set_boundaries: str | list[int] | None = None,
    audio: bool = False,
    rally_engine: bool = False,
    rally_engine_backend: str = "biomechanical",
    scorer_weights: str | None = None,
    dump_windows: str | None = None,
) -> dict:
    """Punto de entrada principal: ingesta de video a LUCIA.

    Orquesta el pipeline completo:
      1. Pre-procesamiento (escalado) si el video > 4K
      2. Calibración de cancha (auto o manual)
      3. Inferencia: YOLO26x-pose (GPU) + ByteTrack/Deep OC-SORT (CPU) + VballNet + Juez VLM

    En modo "scouting", adicionalmente:
      - Relaja la guarda de calibración (acepta --force automático si no hay cal)
      - Produce un JSON compacto de scouting rival con métricas por jugadora
        y flags tácticos en vez del análisis completo de equipo propio

    Args:
        video_path: Ruta al video de entrada.
        calibration_path: cal.json manual (de MIRA).
        output_dir: Directorio de salida para analíticas.
        stride: Submuestreo de frames para analítica.
        person_conf: Confianza mínima de detección de jugadoras.
        ball_conf: Confianza mínima de detección de balón.
        skip_preprocess: Si True, omite el escalado del video.
        imgsz_override: Si se da, fuerza este imgsz para YOLO.
        force: Si True, corre sin calibración (solo diagnóstico).
        mode: "normal" (default) o "scouting" (rival).

    Returns:
        dict con metadata de la ejecución:
            processed_path, imgsz_used, was_preprocessed,
            original_resolution, duration_s, calibration_source,
            mode, scouting_report_path (solo en modo scouting)
    """
    video_path = Path(video_path)
    start_ts = time.time()

    cuda_active_now = _cuda_acceleration_active()
    eff_pose_mode, eff_person_model, eff_yolo_half, scouting_gpu_auto = (
        _resolve_scouting_gpu_defaults(
            mode=mode,
            pose_mode=pose_mode,
            person_model_path=person_model_path,
            ball_detector=ball_detector,
            ball_model_path=ball_model_path,
            yolo_half=yolo_half,
            cuda_active=cuda_active_now,
        )
    )
    if yolo_trt is True and yolo_half is None and cuda_active_now:
        eff_yolo_half = True
    eff_yolo_trt = _resolve_yolo_trt_default(
        mode=mode,
        yolo_trt=yolo_trt,
        eff_yolo_half=eff_yolo_half,
        yolo_half_raw=yolo_half,
        cuda_active=cuda_active_now,
    )
    if eff_pose_mode not in ("none", "yolo", "rfdetr"):
        raise ValueError(
            f"pose_mode inválido: {eff_pose_mode!r} (válidos: 'none', 'yolo', 'rfdetr')."
        )
    player_tracking.validate_tracker(player_tracker, eff_pose_mode, reid_model)
    if eff_pose_mode == "rfdetr" or ball_detector == "rfdetr":
        from rfdetr_backend import validate_options
        validate_options(eff_pose_mode, eff_person_model, imgsz_override,
                         yolo_half, yolo_trt, ball_detector, ball_model_path)
    if eff_pose_mode == "yolo" and ball_detector == "yolo" and not ball_model_path:
        raise ValueError(
            "--pose yolo usa un modelo YOLO-pose (solo clase 0 'person', sin clase 32 "
            "'sports ball'). Usa --ball-detector vballnet (con --vballnet-model) o pasa "
            "un detector de balón separado con --ball-model <ruta .pt>."
        )
    if scouting_gpu_auto:
        logger.info(
            "[lucia] Scouting GPU (CUDA): default single-pass pose=yolo "
            "(%s, yolo_half=%s).",
            eff_person_model, eff_yolo_half,
        )

    # ═══════════════════════════════════════════════════════════════════════
    # FASE 0: Pre-procesamiento de video
    # ═══════════════════════════════════════════════════════════════════════
    print("\n┌─ LUCIA Pipeline ─────────────────────────────")
    print(f"│ {time.ctime()}")
    print(f"│ Video: {video_path.name}")
    print("├──────────────────────────────────────────────")

    preprocess_result = prepare_for_clara(video_path, skip_preprocess=skip_preprocess)
    processed_path = preprocess_result["processed_path"]
    recommended_imgsz = preprocess_result["imgsz"]
    was_preprocessed = preprocess_result["was_processed"]
    original_info = preprocess_result["original_info"]

    if was_preprocessed:
        print(
            f"│ ⚡ PRE-PROCESADO: {original_info.get('width')}px → "
            f"{get_video_info(processed_path).get('width')}px "
            f"(archivo: {processed_path.name})"
        )
    else:
        print(f"│ Resolución: {original_info.get('width')}x{original_info.get('height')} "
              f"(sin escalado necesario)")

    # ── Determinar imgsz final ────────────────────────────────────────────
    effective_imgsz = imgsz_override if imgsz_override is not None else recommended_imgsz
    if eff_pose_mode == "rfdetr":
        effective_imgsz = 576 if imgsz_override is None else imgsz_override
    detector_name = "RF-DETR" if eff_pose_mode == "rfdetr" else "YOLO"
    print(f"│ imgsz {detector_name}: {effective_imgsz}", end="")
    if imgsz_override is not None and eff_pose_mode != "rfdetr":
        print(f" (manual, recomendado era {recommended_imgsz})", end="")
    print()

    print(f"│ Skip preprocess: {skip_preprocess}")
    print(f"│ Force (sin cal): {force}")
    print(f"│ Mode: {mode}")
    if mode == "scouting":
        print("│ === MODO SCOUTING ACTIVO === team_a: left | team_b: right")
    if scouting_gpu_auto:
        print(f"│ GPU Scouting default: pose={eff_pose_mode} "
              f"({eff_person_model}, yolo_half={eff_yolo_half})")
    print("└──────────────────────────────────────────────\n")

    # ═══════════════════════════════════════════════════════════════════════
    # FASE 1-5: Delegar a clara.run() el pipeline de inferencia
    # ═══════════════════════════════════════════════════════════════════════
    has_auto_cal = any([court_model, court_seg_model, court_sam])
    has_cal = (calibration_path is not None) or has_auto_cal

    # En modo normal, --force sin calibración solo reporta metadata y sale.
    # En modo scouting, sin calibración corre el pase CV completo (YOLO + balón
    # + pose) desactivando únicamente la homografía/analíticas espaciales.
    if force and mode != "scouting" and not has_cal:
        print("[lucia] --force sin calibración: reportando metadata del video solamente.")
        video_info = get_video_info(processed_path)
        duration_s = video_info.get("duration", 0)
        print(f"[lucia]   Duración: {duration_s:.1f}s")
        print(f"[lucia]   Codec: {video_info.get('codec')}")
        print(f"[lucia]   Tamaño: {video_info.get('size_mb', 0):.1f} MB")
        elapsed = time.time() - start_ts
        print(f"\n✓ [lucia] Diagnóstico completado en {elapsed:.1f}s.")
        return {
            "processed_path": str(processed_path),
            "imgsz_used": effective_imgsz,
            "was_preprocessed": was_preprocessed,
            "original_resolution": f"{original_info.get('width')}x{original_info.get('height')}",
            "duration_s": duration_s,
            "calibration_source": None,
            "force_no_cal": True,
        }

    allow_uncalibrated = (mode == "scouting")
    effective_use_roi = use_roi if has_cal else False
    effective_track_court = track_court if has_cal else False
    if allow_uncalibrated and not has_cal:
        logger.info(
            "[lucia] Modo scouting sin calibración: ejecutando pase CV completo "
            "(detección + balón + pose) sin homografía de cancha."
        )

    # ── Delegar a clara.run() ─────────────────────────────────────────────
    from clara import run as clara_run

    logger.info("[lucia] Delegando a CLARA v0.8 pipeline de inferencia...")

    clara_metrics = None
    try:
        clara_metrics = clara_run(
            str(processed_path),
            calibration_path,
            output_dir,
            stride,
            person_conf,
            ball_conf,
            min_track_samples=min_track_samples,
            person_model_path=eff_person_model,
            player_tracker=player_tracker,
            reid_model=reid_model,
            ball_detector=ball_detector,
            ball_model_path=ball_model_path,
            ball_imgsz=ball_imgsz,
            ball_classes=ball_classes,
            vballnet_model=vballnet_model,
            vballnet_stride=vballnet_stride,
            vballnet_threshold=vballnet_threshold,
            vballnet_cache=vballnet_cache,
            vballnet_pred_step=vballnet_pred_step,
            vballnet_trt=bool(vballnet_trt),
            vballnet_batch=int(vballnet_batch),
            pose_mode=eff_pose_mode,
            pose_stride=pose_stride,
            court_model=court_model,
            court_seg_model=court_seg_model,
            court_sam=court_sam,
            vit=vit,
            vit_model=vit_model,
            identify=identify, human_review=human_review,
            set_boundaries=set_boundaries,
            roster_path=roster_path,
            id_model=id_model,
            gcp_project=gcp_project,
            gcp_location=gcp_location,
            save_ocr_crops=save_ocr_crops,
            id_max_workers=id_max_workers,
            id_stride=id_stride,
            id_engine=id_engine,
            roi_margin_m=roi_margin_m,
            use_roi=effective_use_roi,
            track_court=effective_track_court,
            person_imgsz=effective_imgsz,
            allow_uncalibrated=allow_uncalibrated,
            annotate=annotate,
            audio=audio,
            fg_filter=fg_filter,
            yolo_half=eff_yolo_half,
            yolo_group_size=yolo_group_size,
            yolo_trt=eff_yolo_trt,
            trt_cache_dir=trt_cache_dir,
            yolo_trt_rect=bool(yolo_trt_rect),
            yolo_trt_batch=int(yolo_trt_batch),
        )
    except device_utils.NoAcceleratorError as e:
        print(f"\n{e}")
        raise SystemExit(2)
    except Exception as e:
        logger.error("❌ [lucia] Error en el pipeline CLARA: %s", e)
        raise

    elapsed = time.time() - start_ts
    print(f"\n✓ [lucia] Pipeline completado en {elapsed:.1f}s.")
    print(f"   Video procesado: {processed_path.name}")
    print(f"   imgsz usado: {effective_imgsz}")

    result: dict = {
        "processed_path": str(processed_path),
        "imgsz_used": effective_imgsz,
        "was_preprocessed": was_preprocessed,
        "original_resolution": f"{original_info.get('width')}x{original_info.get('height')}",
        "duration_s": original_info.get("duration", 0),
        "calibration_source": calibration_path or ("auto" if has_auto_cal else None),
        "force_no_cal": not has_cal,
        "mode": mode,
    }

    # ── Motor Balístico-Probabilístico de Rally (opcional en pipeline) ──
    if rally_engine or dump_windows:
        out_dir = Path(output_dir)
        scouting_json = out_dir / "scouting_data.json"
        if scouting_json.exists():
            from rally_engine import InteractionScorerConfig, RallyEngineConfig, run_rally_engine
            re_cfg = RallyEngineConfig(
                scorer=InteractionScorerConfig(
                    backend=rally_engine_backend,
                    scorer_weights=scorer_weights,
                )
            )
            enriched_path = out_dir / "scouting_data_enriched.json"
            enriched = run_rally_engine(
                scouting_json,
                out_path=enriched_path,
                audio_events_path=out_dir / "audio_events.json",
                config=re_cfg,
                dump_windows_dir=dump_windows,
                match_id=video_path.stem,
                device="cuda" if cuda_active_now else "cpu",
            )
            clara_metrics = enriched
            result["enriched_path"] = str(enriched_path)
            result["rally_engine_summary"] = enriched.get("rally_engine_summary")
            print(f"🏐 [lucia] RallyEngine completado: {enriched_path}")

    # ── Modo scouting: generar reporte compacto posicional ──────────────
    if mode == "scouting":
        out = Path(output_dir)
        # Extraer score de homografía desde el cal.json
        homography_score = _extract_homography_score(calibration_path)
        try:
            scouting_report = _build_scouting_report(
                out,
                homography_score=homography_score,
                forced=(force or not has_cal),
                data=clara_metrics if isinstance(clara_metrics, dict) else None,
            )
            scouting_path = out / "scouting_rival.json"
            scouting_path.write_text(
                json.dumps(scouting_report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"🔭 [lucia] Reporte de scouting rival: {scouting_path}")
            result["scouting_report_path"] = str(scouting_path)
            result["scouting_report"] = scouting_report
        except Exception as e:
            logger.error(
                "❌ [lucia] Error generando reporte de scouting: %s", e
            )
            result["scouting_error"] = str(e)

    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def _build_argparser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos de LUCIA pipeline."""
    p = argparse.ArgumentParser(
        description="LUCIA Pipeline — Orquestador CLARA→LUCIA con pre-procesamiento de video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python lucia_pipeline.py data/video.mp4 --calibration data/cal.json
  python lucia_pipeline.py data/video_8k.mp4 --court-consensus
  python lucia_pipeline.py data/video.mp4 --calibration cal.json --force
  python lucia_pipeline.py data/video.mp4 --skip-preprocess --imgsz 960 --calibration cal.json
        """,
    )

    # ── Argumentos posicionales ───────────────────────────────────────────
    p.add_argument(
        "video",
        help="Video de entrada (.mp4)."
    )

    # ── Calibración ───────────────────────────────────────────────────────
    p.add_argument(
        "--calibration", default=None,
        help="cal.json manual (de MIRA)."
    )
    p.add_argument(
        "--court-model", default=None,
        help="Modelo YOLO-pose de cancha para auto-calibracion."
    )
    p.add_argument(
        "--court-seg-model", default=None,
        help="Modelo YOLO-seg de cancha para auto-calibracion por segmentacion."
    )
    p.add_argument(
        "--court-sam", default=None,
        help="Pesos SAM3 para auto-calibracion por segmentacion del piso."
    )
    p.add_argument(
        "--force", action="store_true",
        help="Ejecutar SIN calibracion de cancha (solo diagnostico)."
    )
    p.add_argument(
        "--mode", choices=["normal", "scouting"], default="normal",
        help="Modo de operación: 'normal' (análisis completo de equipo propio, "
             "default) o 'scouting' (relaja calibración, produce JSON compacto "
             "de scouting rival con métricas por jugadora y flags tácticos)."
    )

    # ── Pre-procesamiento de video ────────────────────────────────────────
    p.add_argument(
        "--skip-preprocess", action="store_true",
        help="Omite el escalado automatico del video (util si ya tienes _clara.mp4)."
    )
    p.add_argument(
        "--imgsz", type=int, default=None, dest="imgsz_override",
        help="Resolución de personas (RF-DETR 576 u 888, default 576). Si no se da, se calcula "
             "automaticamente segun la resolucion del video."
    )

    # ── Salida ────────────────────────────────────────────────────────────
    p.add_argument(
        "--out", default="out",
        help="Directorio de salida (default: out/)."
    )

    # ── Pipeline ──────────────────────────────────────────────────────────
    p.add_argument(
        "--stride", type=int, default=5,
        help="Submuestreo de frames para analitica (default 5)."
    )
    p.add_argument(
        "--person-conf", type=float, default=0.4,
        help="Confianza minima de deteccion de jugadoras (default 0.4)."
    )
    p.add_argument(
        "--person-model",
        default=None,
        help="Pesos RF-DETR Keypoint (.pth, opcional) o YOLO de jugadoras (default: $CLARA_YOLO_MODEL o yolo26m.pt; con --pose yolo: yolo26x-pose.pt)."
    )
    p.add_argument(
        "--ball-conf", type=float, default=0.10,
        help="Confianza minima de deteccion de balon (default 0.10)."
    )
    p.add_argument(
        "--min-track-samples", type=int, default=15,
        help="Minimo de samples para que un track sobreviva el filtrado (default 15; en stride=1 @ 60fps considerar 60+)."
    )

    # ── Balón ─────────────────────────────────────────────────────────────
    p.add_argument(
        "--ball-detector", choices=["yolo", "vballnet", "rfdetr"], default="yolo",
        help="Detector de balón: yolo, vballnet o rfdetr con --ball-model."
    )
    p.add_argument("--ball-model", default=None, help="YOLO de balón (.pt) o RF-DETR de una clase (.pth).")
    p.add_argument("--ball-imgsz", type=int, default=None,
                   help="Resolucion imgsz para --ball-model (default: imgsz del modelo o 640).")
    p.add_argument("--ball-class", default=None, dest="ball_classes",
                   help="Mapeo explicito de clase(s) de balon para --ball-model (ID o nombre, separado por comas).")
    p.add_argument("--vballnet-model", default=None, help="Modelo VballNet (.onnx).")
    p.add_argument("--vballnet-stride", type=int, default=1)
    p.add_argument("--vballnet-pred-step", type=int, choices=[1, 3], default=1,
                   help="Paso de prediccion temporal de VballNet (1 o 3; default 1).")
    p.add_argument("--vballnet-threshold", type=float, default=0.5)
    p.add_argument("--no-vballnet-cache", action="store_true")
    vb_trt_grp = p.add_mutually_exclusive_group()
    vb_trt_grp.add_argument(
        "--vballnet-trt", dest="vballnet_trt", action="store_true", default=False,
        help="Usa/compila engine TensorRT nativo estrictamente FP32 para VBallNet en CUDA Stream dedicado."
    )
    vb_trt_grp.add_argument(
        "--no-vballnet-trt", dest="vballnet_trt", action="store_false",
        help="Usa ONNX Runtime estándar para VBallNet."
    )
    p.add_argument(
        "--vballnet-batch", type=int, default=1,
        help="Batch de ventanas deslizantes consecutivas [B, 9, 288, 512] (1–16) para VBallNet (pred_step=1 exacto)."
    )

    # ── Pose ──────────────────────────────────────────────────────────────
    p.add_argument(
        "--pose", choices=["none", "yolo", "rfdetr"], default=None,
        help="Keypoints por jugadora: yolo (single-pass yolo26x-pose COCO-17 en GPU + post-procesado CPU; default en --mode scouting con CUDA), rfdetr (opt-in Keypoint Preview, --imgsz 576 u 888) o none (default en CPU / modo normal)."
    )
    p.add_argument(
        "--pose-stride", type=int, default=1,
        help="Desempaca y guarda keypoints en CPU 1 de cada N muestras procesadas (default 1 = todas; YOLO tracking y VballNet siguen a tasa completa)."
    )

    # ── Apariencia / Identificación ───────────────────────────────────────
    p.add_argument("--vit", action="store_true", help="Embeddings de apariencia (ViT).")
    p.add_argument("--vit-model", default=RADIO_MODEL, help=f"Modelo para --vit (default {RADIO_MODEL})")
    p.add_argument("--human-review", action="store_true",
                   help="Con --identify, separar tramos dudosos y generar revision.html")
    p.add_argument("--set-boundaries", default=None,
                   help="Cuadros separados por comas de cambio de set o lado de cancha (ej. 36000,72000).")
    p.add_argument("--identify", action="store_true",
                   help="Identificar números de jersey post-stitch con Vertex AI Gemini Helium.")
    p.add_argument("--id-model", default="gemini-helium",
                   help="Modelo Vertex AI para OCR de jersey (default: gemini-helium).")
    p.add_argument("--gcp-project", default=None,
                   help="Proyecto GCP para Vertex AI paid tier (default: $GOOGLE_CLOUD_PROJECT).")
    p.add_argument("--gcp-location", default="global",
                   help="Ubicación Vertex AI (default: global).")
    p.add_argument("--roster", default=None,
                   help="roster.json opcional {num: nombre} como contexto de desambiguación.")
    p.add_argument("--save-ocr-crops", action="store_true",
                   help="Guarda PNGs seleccionados por track en <out_dir>/ocr_crops/ para ocr_review_ui.py.")
    p.add_argument("--id-max-workers", type=int, default=8,
                   help="Workers concurrentes hacia Vertex AI (default: 8).")
    p.add_argument("--id-stride", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--id-engine", default=None, help=argparse.SUPPRESS)

    # ── Filtros ───────────────────────────────────────────────────────────
    p.add_argument("--roi-margin", type=float, default=2.0)
    p.add_argument("--no-roi", action="store_true")
    p.add_argument("--track-court", action="store_true")
    p.add_argument("--no-annotate", action="store_true",
                   help="Omite la generacion de annotated.mp4 (ahorra re-codificacion CPU en partidos largos 60fps).")
    p.add_argument("--audio", action="store_true",
                   help="Extrae eventos de audio (silbatos y golpes al balón) en scouting_data.json.")
    p.add_argument("--no-fg-filter", action="store_true",
                   help="Desactiva el filtro de oclusores en primer plano (borde inferior / cajas gigantes).")
    half_grp = p.add_mutually_exclusive_group()
    half_grp.add_argument(
        "--yolo-half", dest="yolo_half", action="store_true", default=None,
        help="Ejecuta YOLO en FP16 (Tensor Cores) en CUDA (activo por defecto en --mode scouting CUDA con single-pass yolo26x-pose; VballNet queda en FP32)."
    )
    half_grp.add_argument(
        "--no-yolo-half", dest="yolo_half", action="store_false",
        help="Desactiva FP16 en YOLO (fuerza FP32 incluso en --mode scouting CUDA)."
    )
    trt_grp = p.add_mutually_exclusive_group()
    trt_grp.add_argument(
        "--yolo-trt", dest="yolo_trt", action="store_true", default=None,
        help="Usa/exporta engine TensorRT FP16 cacheado para YOLO en CUDA "
             "(activo por defecto en --mode scouting CUDA cuando tensorrt está disponible y yolo_half=True; "
             "cae a .pt FP16 si TensorRT falta o falla la exportación)."
    )
    trt_grp.add_argument(
        "--no-yolo-trt", dest="yolo_trt", action="store_false",
        help="Desactiva TensorRT en YOLO (fuerza PyTorch .pt incluso en --mode scouting CUDA)."
    )
    p.add_argument(
        "--trt-cache-dir", default=None,
        help="Directorio de caché para engines TensorRT (default: $CLARA_TRT_CACHE_DIR o junto al peso .pt)."
    )
    trt_rect_grp = p.add_mutually_exclusive_group()
    trt_rect_grp.add_argument(
        "--yolo-trt-rect", dest="yolo_trt_rect", action="store_true", default=False,
        help="Engine TensorRT rectangular (ej. 736x1280 en 1080p 16:9: -42.5%% FLOPs, misma escala por jugadora) "
             "con adaptador directo y tracker CPU desacoplado."
    )
    trt_rect_grp.add_argument(
        "--no-yolo-trt-rect", dest="yolo_trt_rect", action="store_false",
        help="Desactiva TensorRT rectangular y usa forma cuadrada estándar."
    )
    p.add_argument(
        "--yolo-trt-batch", type=int, default=1,
        help="Batch estático en GPU [B, 3, H, W] (1–16) para YOLO26x-pose directo CUDA/TensorRT "
             "(rellena el lote final y rebana sin saltar frames)."
    )
    player_tracking.add_tracker_args(p)
    p.add_argument("--yolo-group-size", type=int, default=1,
                   help="Agrupa 1–16 cuadros consecutivos de YOLO26-pose. 1 conserva la ruta original. "
                        "Con 4 se solapa la analítica y se usa CUDA Graph si pasa la verificación.")
    p.add_argument("--device", default=None,
                   help="Dispositivo de inferencia legado (por defecto autodetección GPU+CPU).")
    p.add_argument("--no-gpu", action="store_true",
                   help="Rechazado en hardware no-AMD (igual que clara.py).")

    p.add_argument(
        "--rally-engine", action="store_true",
        help="Ejecuta el Motor Balístico-Probabilístico 3D de Rally (scouting_data_enriched.json)."
    )
    p.add_argument(
        "--scorer-backend",
        "--rally-engine-backend",
        dest="rally_engine_backend",
        choices=["biomechanical", "shadow", "neural", "biomechanical_prior", "cross_attention"],
        default="biomechanical",
        help="Backend del puntuador Balón-Esqueleto para --rally-engine (default: biomechanical)."
    )
    p.add_argument(
        "--scorer-weights",
        default=None,
        help="Ruta al checkpoint .safetensors del InteractionScorer neural (modos neural o shadow)."
    )
    p.add_argument(
        "--dump-windows",
        default=None,
        help="Directorio donde exportar ventanas normalizadas (<match_id>_windows.npz + _meta.jsonl)."
    )

    return p


def main() -> None:
    """Punto de entrada CLI de LUCIA Pipeline."""
    parser = _build_argparser()
    args = parser.parse_args()

    # ── Validar entrada ───────────────────────────────────────────────────
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"❌ [lucia] Video no encontrado: {args.video}")
        sys.exit(1)

    # ── Validar calibración ───────────────────────────────────────────────
    _validate_calibration_input(args, mode=args.mode)

    # ── Reparto iGPU+CPU obligatorio ──────────────────────────────────────
    try:
        device_utils.reject_cpu_only("cpu" if args.no_gpu else args.device)
    except device_utils.CpuOnlyForbiddenError as e:
        print(f"\n{e}")
        raise SystemExit(2)

    # ── Ejecutar pipeline ─────────────────────────────────────────────────
    try:
        ingest_match(
            video_path=video_path,
            calibration_path=args.calibration,
            output_dir=args.out,
            stride=args.stride,
            person_conf=args.person_conf,
            ball_conf=args.ball_conf,
            skip_preprocess=args.skip_preprocess,
            imgsz_override=args.imgsz_override,
            court_model=args.court_model,
            court_seg_model=args.court_seg_model,
            court_sam=args.court_sam,
            person_model_path=args.person_model,
            player_tracker=args.player_tracker,
            reid_model=args.reid_model,
            ball_detector=args.ball_detector,
            ball_model_path=args.ball_model,
            ball_imgsz=args.ball_imgsz,
            ball_classes=args.ball_classes,
            vballnet_model=args.vballnet_model,
            vballnet_stride=args.vballnet_stride,
            vballnet_threshold=args.vballnet_threshold,
            vballnet_cache=not args.no_vballnet_cache,
            vballnet_pred_step=args.vballnet_pred_step,
            vballnet_trt=args.vballnet_trt,
            vballnet_batch=args.vballnet_batch,
            pose_mode=args.pose,
            pose_stride=args.pose_stride,
            vit=args.vit,
            vit_model=args.vit_model,
            identify=args.identify, human_review=args.human_review,
            set_boundaries=args.set_boundaries,
            roster_path=args.roster,
            id_model=args.id_model,
            gcp_project=args.gcp_project,
            gcp_location=args.gcp_location,
            save_ocr_crops=args.save_ocr_crops,
            id_max_workers=args.id_max_workers,
            id_stride=args.id_stride,
            id_engine=args.id_engine,
            min_track_samples=args.min_track_samples,
            roi_margin_m=args.roi_margin,
            use_roi=not args.no_roi,
            track_court=args.track_court,
            annotate=not args.no_annotate,
            audio=args.audio,
            rally_engine=args.rally_engine,
            rally_engine_backend=args.rally_engine_backend,
            scorer_weights=args.scorer_weights,
            dump_windows=args.dump_windows,
            fg_filter=not args.no_fg_filter,
            yolo_half=args.yolo_half,
            yolo_group_size=args.yolo_group_size,
            yolo_trt=args.yolo_trt,
            trt_cache_dir=args.trt_cache_dir,
            yolo_trt_rect=args.yolo_trt_rect,
            yolo_trt_batch=args.yolo_trt_batch,
            force=args.force,
            mode=args.mode,
        )
    except device_utils.NoAcceleratorError as e:
        print(f"\n{e}")
        raise SystemExit(2)
    except KeyboardInterrupt:
        print("\n⚠ [lucia] Interrumpido por el usuario.")
        sys.exit(130)


if __name__ == "__main__":
    main()
