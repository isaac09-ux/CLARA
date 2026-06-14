#!/usr/bin/env python3
"""
lucia_pipeline.py — Orquestador principal CLARA → LUCIA.

Flujo completo:
  1. Pre-procesamiento de video (escalado de >4K a 4K) vía video_preprocessor
  2. Calibración de cancha (auto o manual)
  3. Detección YOLO26m + ByteTrack tracking
  4. RTMPose pose estimation + VballNet detección de balón
  5. Scouting cognitivo (juez VLM opcional)

Uso:
    python lucia_pipeline.py data/video.mp4 --calibration data/cal.json
    python lucia_pipeline.py data/video_8k.mp4 --court-consensus
    python lucia_pipeline.py data/video.mp4 --calibration cal.json --force
    python lucia_pipeline.py data/video.mp4 --skip-preprocess --imgsz 960
"""

import argparse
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


# ═══════════════════════════════════════════════════════════════════════════════
#  CALIBRATION GUARD
# ═══════════════════════════════════════════════════════════════════════════════

def _validate_calibration_input(args: argparse.Namespace) -> None:
    """Valida que tengamos una fuente de calibración o --force.

    La calibración (homografía) es obligatoria para proyectar coordenadas de
    imagen a metros de cancha. Sin ella, las analíticas espaciales (posición
    de jugadoras, zona de cancha, trayectoria del balón) no son posibles.

    --force permite correr SIN calibración para testing/diagnóstico rápido.
    """
    has_cal = any([
        args.calibration is not None,
        args.court_model is not None,
        args.court_seg_model is not None,
        args.court_motion,
        args.court_sam is not None,
        args.court_consensus,
    ])

    if not has_cal and not args.force:
        print(
            "\n❌ [lucia] ERROR: Se requiere calibración de cancha.\n"
            "   Opciones:\n"
            "     --calibration cal.json         (manual, vía MIRA)\n"
            "     --court-model modelo.pt        (auto, keypoints)\n"
            "     --court-seg-model best.pt      (auto, segmentación)\n"
            "     --court-motion                 (auto, movimiento)\n"
            "     --court-sam sam3.pt            (auto, SAM3)\n"
            "     --court-consensus              (auto, SAM3+lineas+juez)\n"
            "     --force                        (omitir calibración, solo diagnóstico)\n"
        )
        sys.exit(1)

    if has_cal and args.force:
        logger.info(
            "[lucia] --force activo con calibración presente: "
            "la calibración se usará normalmente."
        )

    if not has_cal and args.force:
        logger.warning(
            "⚠ [lucia] Ejecutando SIN calibración (--force). "
            "Las analíticas espaciales estarán DESACTIVADAS. "
            "Esto es solo para diagnóstico rápido."
        )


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
    court_motion: bool = False,
    court_sam: str | None = None,
    court_consensus: bool = False,
    # ── Detector de balón ─────────────────────────────────────────────────
    ball_detector: str = "yolo",
    ball_model_path: str | None = None,
    vballnet_model: str | None = None,
    vballnet_stride: int = 1,
    vballnet_threshold: float = 0.5,
    vballnet_cache: bool = True,
    # ── Pose ──────────────────────────────────────────────────────────────
    pose_mode: str = "none",
    # ── Apariencia / Identificación ───────────────────────────────────────
    vit: bool = False,
    vit_model: str = "google/siglip-base-patch16-224",
    identify: bool = False,
    roster_path: str | None = None,
    id_stride: int = 1,
    id_engine: str = "cascade",
    # ── Filtros ───────────────────────────────────────────────────────────
    roi_margin_m: float = 2.0,
    use_roi: bool = True,
    track_court: bool = False,
    # ── Juez VLM ──────────────────────────────────────────────────────────
    judge_host: str | None = None,
    judge_model: str | None = None,
    usar_juez: bool = True,
    locator_model: str | None = None,
    # ── Forzar ejecución sin calibración ──────────────────────────────────
    force: bool = False,
    # ── Industrial ────────────────────────────────────────────────────────
    industrial: bool = False,
) -> dict:
    """Punto de entrada principal: ingesta de video a LUCIA.

    Orquesta el pipeline completo:
      1. Pre-procesamiento (escalado) si el video > 4K
      2. Calibración de cancha (auto o manual)
      3. Inferencia: YOLO + ByteTrack + VballNet + RTMPose + Juez VLM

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

    Returns:
        dict con metadata de la ejecución:
            processed_path, imgsz_used, was_preprocessed,
            original_resolution, duration_s, calibration_source
    """
    video_path = Path(video_path)
    start_ts = time.time()

    # ═══════════════════════════════════════════════════════════════════════
    # FASE 0: Pre-procesamiento de video
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n┌─ LUCIA Pipeline ─────────────────────────────")
    print(f"│ {time.ctime()}")
    print(f"│ Video: {video_path.name}")
    print(f"├──────────────────────────────────────────────")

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
    print(f"│ imgsz YOLO: {effective_imgsz}", end="")
    if imgsz_override is not None:
        print(f" (manual, recomendado era {recommended_imgsz})", end="")
    print()

    print(f"│ Skip preprocess: {skip_preprocess}")
    print(f"│ Force (sin cal): {force}")
    print(f"└──────────────────────────────────────────────\n")

    # ═══════════════════════════════════════════════════════════════════════
    # FASE 1-5: Delegar a clara.run() el pipeline de inferencia
    # ═══════════════════════════════════════════════════════════════════════
    # Si hay --force sin calibración, solo reportamos metadata y salimos.
    if force and calibration_path is None and not any([
        court_model, court_seg_model, court_motion, court_sam, court_consensus,
    ]):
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

    # ── Delegar a clara.run() ─────────────────────────────────────────────
    from clara import run as clara_run

    logger.info("[lucia] Delegando a CLARA v0.8 pipeline de inferencia...")

    try:
        clara_run(
            str(processed_path),
            calibration_path,
            output_dir,
            stride,
            person_conf,
            ball_conf,
            ball_detector=ball_detector,
            ball_model_path=ball_model_path,
            vballnet_model=vballnet_model,
            vballnet_stride=vballnet_stride,
            vballnet_threshold=vballnet_threshold,
            vballnet_cache=vballnet_cache,
            pose_mode=pose_mode,
            court_model=court_model,
            court_seg_model=court_seg_model,
            court_motion=court_motion,
            court_sam=court_sam,
            vit=vit,
            vit_model=vit_model,
            identify=identify,
            roster_path=roster_path,
            id_stride=id_stride,
            id_engine=id_engine,
            roi_margin_m=roi_margin_m,
            use_roi=use_roi,
            track_court=track_court,
            person_imgsz=effective_imgsz,
            court_consensus=court_consensus,
            judge_host=judge_host,
            judge_model=judge_model,
            usar_juez=usar_juez,
            locator_model=locator_model,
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

    return {
        "processed_path": str(processed_path),
        "imgsz_used": effective_imgsz,
        "was_preprocessed": was_preprocessed,
        "original_resolution": f"{original_info.get('width')}x{original_info.get('height')}",
        "duration_s": original_info.get("duration", 0),
        "calibration_source": calibration_path or "auto",
        "force_no_cal": False,
    }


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
        "--court-motion", action="store_true",
        help="Auto-calibracion por movimiento (sin entrenar)."
    )
    p.add_argument(
        "--court-sam", default=None,
        help="Pesos SAM3 para auto-calibracion por segmentacion del piso."
    )
    p.add_argument(
        "--court-consensus", action="store_true",
        help="Auto-calibracion por CONSENSO (SAM3 + lineas + juez VLM)."
    )
    p.add_argument(
        "--force", action="store_true",
        help="Ejecutar SIN calibracion de cancha (solo diagnostico)."
    )

    # ── Pre-procesamiento de video ────────────────────────────────────────
    p.add_argument(
        "--skip-preprocess", action="store_true",
        help="Omite el escalado automatico del video (util si ya tienes _clara.mp4)."
    )
    p.add_argument(
        "--imgsz", type=int, default=None, dest="imgsz_override",
        help="Override manual del imgsz para YOLO. Si no se da, se calcula "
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
        "--ball-conf", type=float, default=0.10,
        help="Confianza minima de deteccion de balon (default 0.10)."
    )

    # ── Balón ─────────────────────────────────────────────────────────────
    p.add_argument(
        "--ball-detector", choices=["yolo", "vballnet"], default="yolo",
        help="Detector de balon: yolo o vballnet (motion-based)."
    )
    p.add_argument("--ball-model", default=None, help="Modelo YOLO custom de balon (.pt).")
    p.add_argument("--vballnet-model", default=None, help="Modelo VballNet (.onnx).")
    p.add_argument("--vballnet-stride", type=int, default=1)
    p.add_argument("--vballnet-threshold", type=float, default=0.5)
    p.add_argument("--no-vballnet-cache", action="store_true")

    # ── Pose ──────────────────────────────────────────────────────────────
    p.add_argument(
        "--pose", choices=["none", "rtmlib"], default="none",
        help="Keypoints por jugadora: rtmlib (RTMPose, 17 pts COCO) o none."
    )

    # ── Apariencia / Identificación ───────────────────────────────────────
    p.add_argument("--vit", action="store_true", help="Embeddings de apariencia (ViT).")
    p.add_argument("--vit-model", default="google/siglip-base-patch16-224")
    p.add_argument("--identify", action="store_true", help="Identificar numeros de jersey.")
    p.add_argument("--roster", default=None, help="roster.json {num: nombre}.")
    p.add_argument("--id-stride", type=int, default=1)
    p.add_argument("--id-engine", choices=["cascade", "parseq", "glm"], default="cascade")

    # ── Filtros ───────────────────────────────────────────────────────────
    p.add_argument("--roi-margin", type=float, default=2.0)
    p.add_argument("--no-roi", action="store_true")
    p.add_argument("--track-court", action="store_true")

    # ── Juez VLM ──────────────────────────────────────────────────────────
    p.add_argument("--judge-host", default=None)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--locator-model", default="nvidia/LocateAnything-3B")

    # ── Industrial ────────────────────────────────────────────────────────
    p.add_argument(
        "--industrial", action="store_true",
        help="Activa el Motor Industrial CLARA v2.0 (Multiprocessing + Shared Memory)."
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
    _validate_calibration_input(args)

    # ── Reparto iGPU+CPU obligatorio ──────────────────────────────────────
    try:
        device_utils.reject_cpu_only("cpu")
    except device_utils.CpuOnlyForbiddenError as e:
        print(f"\n{e}")
        raise SystemExit(2)

    # ── Ejecutar pipeline ─────────────────────────────────────────────────
    try:
        result = ingest_match(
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
            court_motion=args.court_motion,
            court_sam=args.court_sam,
            court_consensus=args.court_consensus,
            ball_detector=args.ball_detector,
            ball_model_path=args.ball_model,
            vballnet_model=args.vballnet_model,
            vballnet_stride=args.vballnet_stride,
            vballnet_threshold=args.vballnet_threshold,
            vballnet_cache=not args.no_vballnet_cache,
            pose_mode=args.pose,
            vit=args.vit,
            vit_model=args.vit_model,
            identify=args.identify,
            roster_path=args.roster,
            id_stride=args.id_stride,
            id_engine=args.id_engine,
            roi_margin_m=args.roi_margin,
            use_roi=not args.no_roi,
            track_court=args.track_court,
            judge_host=args.judge_host,
            judge_model=args.judge_model,
            usar_juez=not args.no_judge,
            locator_model=args.locator_model,
            force=args.force,
            industrial=args.industrial,
        )
    except device_utils.NoAcceleratorError as e:
        print(f"\n{e}")
        raise SystemExit(2)
    except KeyboardInterrupt:
        print("\n⚠ [lucia] Interrumpido por el usuario.")
        sys.exit(130)


if __name__ == "__main__":
    main()
