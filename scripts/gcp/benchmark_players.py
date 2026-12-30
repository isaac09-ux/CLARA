"""One isolated L4 measurement on frames 3600–5399. No accuracy claim without labels."""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def extract(video, clip):
    # Frame 3600 isn't a keyframe. Stream copy would include pre-roll packets.
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", "60", "-i", str(video),
                    "-map", "0:v:0", "-frames:v", "1800", "-c:v", "libx264", "-preset", "ultrafast",
                    "-qp", "0", "-threads", "4", "-pix_fmt", "yuv420p", str(clip)], check=True)


def audit(data):
    """Independent integrity check on the serialized links and actual frames."""
    rows = {r["id"]: r for r in data["tracks"]}
    registry = data["player_registry"]
    owners, numbers, occupied = {}, set(), set()
    for player in registry["players"]:
        pid = player["player_id"]
        if not pid or pid in occupied or not player["track_ids"]:
            raise ValueError("ID vacío, repetido o sin tramos")
        occupied.add(pid)
        if player["status"] == "confirmed":
            key = (player["scope"], player["number"])
            if not all(key) or key in numbers:
                raise ValueError("Dorsal confirmado duplicado o sin alcance")
            numbers.add(key)
        elif player["number"] is not None:
            raise ValueError("Un ID provisional recibió dorsal")
        for tid in player["track_ids"]:
            if tid in owners or rows[tid]["player_status"] != player["status"]:
                raise ValueError("Asignación contradictoria")
            owners[tid] = pid
    for tid in registry["unresolved_track_ids"]:
        if tid in owners or rows[tid]["player_status"] != "unresolved":
            raise ValueError("Mezcla con ID")
        owners[tid] = None
    if not rows or len(rows) != len(data["tracks"]) or owners.keys() != rows.keys():
        raise ValueError("Hay tramos sin registrar")
    seen, frames = set(), 0
    pending = dict(owners)
    for group in data["track_samples"]:
        t = group["id"]
        pid = pending.pop(t)
        if (pid != group["player_id"] or pid != rows[t]["player_id"]
                or not group["samples"] or len(group["samples"]) != rows[t]["samples"]):
            raise ValueError("Las muestras no corresponden a los IDs")
        for s in group["samples"]:
            key = pid, s["frame"]
            if not 0 <= s["frame"] < 1800 or (pid and key in seen):
                raise ValueError("Cuadro fuera del clip o jugadora simultánea")
            seen.add(key)
            frames += 1
    if pending:
        raise ValueError("Faltan muestras")
    return dict(tramos=len(rows), observaciones=frames, ids_confirmados=len(numbers),
                tramos_por_estado=dict(Counter(r["player_status"] for r in rows.values())),
                tramos_con_vector_visual=sum(bool(r.get("appearance_embedding")) for r in rows.values()),
                ids_con_varios_tramos=sum(len(p["source_track_ids"]) > 1 for p in registry["players"]),
                sin_id=len(registry["unresolved_track_ids"]))


def summarize(summary, data):
    counts = audit(data)
    stats = data["ocr_resolve_stats"] or {}
    ocr = data["run"]["modelos"]["ocr"]
    issues = []
    if not (data.get("identify") and ocr.get("backend") == "vertex_ai"
            and ocr.get("modelo") == data["id_model"] == "gemini-helium"
            and stats.get("requests", 0) > 0 and stats.get("max_workers") == 4):
        issues.append("No se verificó Gemini Helium por Vertex")
    for key in ("failures", "throttling", "prep_failures"):
        if stats.get(key) != 0:
            issues.append(f"OCR {key} = {stats.get(key)}")
    if not counts["tramos_con_vector_visual"]:
        issues.append("Sin vectores de apariencia")
    if not counts["ids_confirmados"] or counts["tramos_por_estado"].get("conflict"):
        issues.append("Sin IDs confirmados o con dorsales en conflicto")
    fps = 1800 / summary["timing"]["loop_wall_s"]
    return dict(**counts, incidencias=issues, estadisticas_ocr=stats, calidad_interna=summary["quality"],
                fps_bucle=round(fps, 3), fps_tras_post=round(summary["fps_final"], 3),
                fps_proceso=round(summary["fps_process"], 3), minimo_bucle_21=fps >= 21,
                objetivo_bucle_24=fps >= 24, exactitud_ids="pendiente de revisión visual")


def run(bench, argv, args, torch):
    if not (torch.cuda.device_count() == 1 and args.video == argv[0] and args.skip_preprocess
            and args.device == "cuda" and args.out and args.identify and args.vit and args.no_annotate
            and args.gcp_project and args.gcp_location == "global" and args.id_model == "gemini-helium"
            and args.id_max_workers == 4 and args.player_tracker == "bytetrack" and not args.human_review
            and args.yolo_trt and args.yolo_trt_rect and args.vballnet_trt
            and args.yolo_trt_batch == args.vballnet_batch == 4 and args.vballnet_pred_step == 1):
        raise SystemExit("Se necesita el perfil de run_etapa3_l4.sh y una sola L4")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(mode="etapa3_ids", git_sha=os.environ.get("CLARA_GIT_SHA"), passed=False,
                  criterio="integridad y rendimiento, exactitud pendiente", intervalo_s=[60, 90])
    try:
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / "clip.mp4"
            print("[etapa3] Extrayendo 1800 cuadros sin pérdida", flush=True)
            extract(args.video, clip)
            report["clip_sha256"] = bench._digest(clip)
            dest = out / "con_ocr"
            dest.mkdir()
            flags = bench._strip_flag_with_value(argv[1:], "--out")
            cmd = [sys.executable, str(bench.ROOT / "lucia_pipeline.py"), str(clip), *flags,
                   "--out", str(dest), "--stride", "1", "--pose-stride", "1",
                   "--vballnet-stride", "1", "--no-vballnet-cache"]
            print("[etapa3] Una pasada con apariencia y Gemini Helium", flush=True)
            start = time.perf_counter()
            subprocess.run(cmd, check=True, env=dict(os.environ, CLARA_VBALLNET_COMPACT="1"))
            summary, data = bench._measure_stage1(dest, time.perf_counter()-start, True, identify=True)
            result = report["resumen"] = summarize(summary, data)
            report["passed"] = result["objetivo_bucle_24"] and not result["incidencias"]
    except Exception as exc:
        report["error"] = str(exc)
    return bench._save_report(out, report, torch)
