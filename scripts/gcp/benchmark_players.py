"""One isolated L4 measurement on frames 3600–5399. No accuracy claim without labels."""
from collections import Counter
import math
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
    if any(type(r["id"]) is not int for r in data["tracks"]):
        raise ValueError("ID de tramo inválido")
    registry = data["player_registry"]
    owners, numbers, occupied = {}, set(), set()
    for player in registry["players"]:
        pid = player["player_id"]
        if not isinstance(pid, str) or not pid or pid in occupied or not player["track_ids"]:
            raise ValueError("ID vacío, repetido o sin tramos")
        occupied.add(pid)
        if player["status"] == "confirmed":
            key = (player["scope"], player["number"])
            if not key[0] or type(key[1]) is not int or not 1 <= key[1] <= 99 or key in numbers:
                raise ValueError("Dorsal confirmado duplicado o sin alcance")
            numbers.add(key)
        elif player["status"] not in ("review", "provisional", "conflict", "appearance"):
            raise ValueError("Estado de jugadora desconocido")
        elif player["number"] is not None:
            raise ValueError("Un ID provisional recibió dorsal")
        for tid in player["track_ids"]:
            if type(tid) is not int or tid not in rows or tid in owners or rows[tid]["player_status"] != player["status"]:
                raise ValueError("Asignación contradictoria")
            if player["status"] == "confirmed":
                row = rows[tid]
                ident = row.get("identity") or {}
                if (type(ident.get("number")) is not int or ident["number"] != player["number"]
                        or not ident.get("scope_stable") or not ident.get("identity_scope")
                        or player["scope"].split(":epoch:")[0] != ident["identity_scope"].split(":epoch:")[0]
                        or (player["scope"].startswith("side:") and row.get("side") != player["scope"].split(":")[1])
                        or any(ident.get(k) for k in ("mixed_identities", "needs_review", "continuity_pending"))):
                    raise ValueError("Confirmación incompatible con la trayectoria")
            owners[tid] = pid
    for tid in registry["unresolved_track_ids"]:
        if type(tid) is not int or tid not in rows or tid in owners or rows[tid]["player_status"] != "unresolved":
            raise ValueError("Mezcla con ID")
        owners[tid] = None
    if not rows or len(rows) != len(data["tracks"]) or owners.keys() != rows.keys():
        raise ValueError("Hay tramos sin registrar")
    seen, frames = set(), 0
    coverage, occupancy = Counter(), Counter()
    pending = dict(owners)
    for group in data["track_samples"]:
        t = group["id"]
        if type(t) is not int or t not in pending:
            raise ValueError("Grupo de muestras repetido o sin tramo")
        pid = pending.pop(t)
        if (pid != group["player_id"] or pid != rows[t]["player_id"]
                or not group["samples"] or len(group["samples"]) != rows[t]["samples"]):
            raise ValueError("Las muestras no corresponden a los IDs")
        for s in group["samples"]:
            key = pid or t, s["frame"]
            if type(s["frame"]) is not int or not 0 <= s["frame"] < 1800 or key in seen:
                raise ValueError("Cuadro fuera del clip o jugadora simultánea")
            seen.add(key)
            coverage[rows[t]["player_status"]] += 1
            occupancy[s["frame"]] += 1
            frames += 1
    if pending:
        raise ValueError("Faltan muestras")
    suggestions = registry.get("appearance_suggestions", [])
    by_track = {g["id"]: g["samples"] for g in data["track_samples"]}
    for link in suggestions:
        a, b = link["provisional_track_id"], link["confirmed_track_id"]
        if (rows[a]["player_status"] != "provisional" or rows[b]["player_status"] != "confirmed"
                or owners[a] == owners[b] or owners[b] != link["candidate_player_id"]
                or rows[a].get("side") != rows[b].get("side")
                or rows[a].get("team") != rows[b].get("team")
                or not .95 <= link["cosine"] <= 1):
            raise ValueError("Propuesta visual incompatible con los IDs")
        # Independently verify the actual stored boundary frames and the whole
        # candidate identity. No single endpoint may stand for an internal gap.
        body, host = by_track[a], by_track[b]
        if any((owners[b], s["frame"]) in seen for s in body):
            raise ValueError("Propuesta visual con jugadoras simultáneas")
        lo, hi = body[0]["frame"], body[-1]["frame"]
        left = [s["frame"] for s in host if s["frame"] < lo]
        right = [s["frame"] for s in host if s["frame"] > hi]
        expected = []
        if left:
            expected.append((left[-1], lo))
        if right:
            expected.append((hi, right[0]))
        saved = [(link.get("end_frame"), link.get("start_frame"))]
        if "return_end_frame" in link or "return_start_frame" in link:
            saved.append((link.get("return_end_frame"), link.get("return_start_frame")))
        if (len(left) + len(right) != len(host) or saved != expected
                or any(not 0 < y-x <= .25*data["fps"] for x, y in expected)):
            raise ValueError("Extremos de la propuesta visual incompatibles con las muestras")
    long_suggestions = registry.get("long_absence_suggestions", [])
    for link in long_suggestions:
        a = link["provisional_track_id"]
        pid_target = link["candidate_player_id"]
        c_tracks = link.get("confirmed_track_ids") or []
        if (rows[a]["player_status"] != "provisional"
                or not c_tracks
                or any(rows[b]["player_status"] != "confirmed" or owners[b] != pid_target
                       or rows[a].get("side") != rows[b].get("side")
                       or rows[a].get("team") != rows[b].get("team")
                       for b in c_tracks)
                or owners[a] == pid_target
                or link.get("review_required") is not True
                or not .92 <= link.get("raw_cosine", -1) <= 1
                or not .55 <= link.get("centered_cosine", -1) <= 1
                or link.get("margin", 0) < .15
                or link.get("gap_frames", 0) <= .25 * data["fps"]):
            raise ValueError("Propuesta de ausencia larga incompatible con los IDs")
        if any((pid_target, s["frame"]) in seen for s in by_track[a]):
            raise ValueError("Propuesta de ausencia larga con jugadoras simultáneas")
    states = Counter(r["player_status"] for r in rows.values())
    return dict(tramos=len(rows), observaciones=frames, ids_confirmados=len(numbers),
                tramos_por_estado=dict(states), observaciones_por_estado=dict(coverage),
                cobertura_tramos=states["confirmed"]/len(rows),
                cobertura_observaciones=coverage["confirmed"]/frames,
                cuadros_por_ocupacion=dict(Counter(occupancy[f] for f in range(1800))),
                tramos_con_vector_visual=sum(bool(r.get("appearance_embedding")) for r in rows.values()),
                propuestas_visuales=suggestions,
                propuestas_ausencia_larga=long_suggestions,
                ids_con_varios_tramos=sum(len(p["track_ids"]) > 1 for p in registry["players"]),
                sin_id=len(registry["unresolved_track_ids"]))


MIN_OCR_WORKERS = 4
MAX_OCR_WORKERS = 16


def _court_report(data, dynamic, expected_sha, issues):
    record = data["run"].get("calibracion") or {}
    gate = record.get("gate_score") or {}
    sha = record.get("artefacto_sha256")
    tracking = data.get("court_tracking") or {}
    metrics = data.get("ball_metrics") or {}
    snapshots = metrics.get("homography_snapshots")
    actual = data.get("track_court", False)
    signed = data.get("run_signature", {}).get("params", {}).get("track_court", False)
    if actual is not dynamic or signed is not dynamic:
        issues.append("El modo de seguimiento de cancha difiere del solicitado")
    if dynamic:
        if not (data.get("calibrated") is True and expected_sha and sha == expected_sha
                and gate.get("track_court") is True and gate.get("reference_frame") == 0):
            issues.append("No se verificó la calibración inicial de la cancha")
        if gate.get("marked_residual_warn") or record.get("visual_qc") is False:
            issues.append("Revisar marcas o validación visual de la calibración")
        if gate.get("interior_error") or "interior" not in gate or gate.get("interior_warn") is not False:
            issues.append("Revisar alineación inicial de las líneas de cancha")
        # 900 controles, incluido el ancla 0, y luego los pares 2 a 1798. Una cámara fija puede tener una sola H.
        if not (tracking.get("updates") == tracking.get("accepted") == 900
                and tracking.get("held") == 0 and tracking.get("lost") is False
                and type(snapshots) is int and 1 <= snapshots <= 900
                and metrics.get("moving_camera_homography_corrected") is True):
            issues.append("Seguimiento de cancha incompleto o con actualizaciones descartadas")
    return dict(solicitada="dinámica" if dynamic else "fija", track_court=actual,
                artefacto_sha256=sha, gate_score=gate, visual_qc=record.get("visual_qc"),
                homografias=snapshots, seguimiento=tracking)


def summarize(summary, data, *, expected_workers=None, track_court=False, expected_cal_sha=None):
    from src.radio_embedder import RADIO_MODEL, RADIO_REVISION, RADIO_DIM, RADIO_HW
    counts = audit(data)
    stats = data["ocr_resolve_stats"] or {}
    ocr = data["run"]["modelos"]["ocr"]
    issues = []
    court = _court_report(data, track_court, expected_cal_sha, issues)
    workers = stats.get("max_workers")
    workers_ok = (
        type(workers) is int
        and MIN_OCR_WORKERS <= workers <= MAX_OCR_WORKERS
        and (expected_workers is None or workers == expected_workers)
    )
    if not (data.get("identify") and ocr.get("backend") == "vertex_ai"
            and ocr.get("modelo") == data["id_model"] == "gemini-helium"
            and stats.get("requests", 0) > 0 and workers_ok):
        issues.append("No se verificó Gemini Helium por Vertex")
    for key in ("failures", "throttling", "prep_failures"):
        if stats.get(key) != 0:
            issues.append(f"OCR {key} = {stats.get(key)}")
    if not counts["tramos_con_vector_visual"]:
        issues.append("Sin vectores de apariencia")
    visual = data["run"]["modelos"].get("apariencia") or {}
    performance = data.get("appearance_stats") or {}
    recorded = data.get("run_signature", {}).get("params", {}).get("appearance") or {}
    if (visual.get("habilitado") is not True or visual.get("nombre") != RADIO_MODEL
            or visual.get("revision") != RADIO_REVISION or visual.get("dim") != RADIO_DIM
            or visual.get("input_hw") != list(RADIO_HW) or visual.get("descriptor") != "summary_l2"
            or visual.get("precision") not in ("bf16", "fp32")
            or dict(recorded, habilitado=True) != visual
            or not str(performance.get("device")).startswith("cuda")
            or performance.get("valid_crops", 0) <= 0 or performance.get("embedding_s", 0) <= 0):
        issues.append("No se verificó C-RADIOv4-SO400M en CUDA")
    for row in data["tracks"]:
        vector = row.get("appearance_embedding")
        if vector is not None and (len(vector) != RADIO_DIM or not math.isclose(
                math.hypot(*vector), 1.0, abs_tol=.003)):
            issues.append("Vector de apariencia inválido")
            break
    fps = 1800 / summary["timing"]["loop_wall_s"]
    post_breakdown = summary["timing"].get("post_loop_breakdown_s")
    return dict(**counts, cobertura_completa=counts["cobertura_observaciones"] == 1,
                calibracion=court, apariencia=visual, estadisticas_apariencia=performance,
                recuperacion_visual=(data.get("tracking_continuity") or {}).get("appearance_recovery"),
                incidencias=issues, estadisticas_ocr=stats, calidad_interna=summary["quality"],
                desglose_post_s=dict(post_breakdown) if isinstance(post_breakdown, dict) else {},
                fps_bucle=round(fps, 3), fps_tras_post=round(summary["fps_final"], 3),
                fps_proceso=round(summary["fps_process"], 3), minimo_bucle_21=fps >= 21,
                objetivo_bucle_24=fps >= 24, exactitud_ids="pendiente de revisión visual")


def run(bench, argv, args, torch, *, expected_cal_sha=None):
    from src.radio_embedder import RADIO_MODEL
    if not (args.vit_model == RADIO_MODEL and torch.cuda.device_count() == 1
            and args.video == argv[0] and args.skip_preprocess
            and args.device == "cuda" and args.out and args.identify and args.vit and args.no_annotate
            and args.gcp_project and args.gcp_location == "global" and args.id_model == "gemini-helium"
            and MIN_OCR_WORKERS <= args.id_max_workers <= MAX_OCR_WORKERS
            and args.player_tracker == "bytetrack" and not args.human_review
            and args.yolo_trt and args.yolo_trt_rect and args.vballnet_trt
            and args.yolo_trt_batch == args.vballnet_batch == 4 and args.vballnet_pred_step == 1):
        raise SystemExit("Se necesita el perfil de run_etapa3_l4.sh y una sola L4")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(mode="etapa3_ids", git_sha=os.environ.get("CLARA_GIT_SHA"), passed=False,
                  vcpus_visibles=os.cpu_count(), track_court_solicitado=args.track_court,
                  passed_technical=False, estado_calidad="sin_medicion",
                  criterio="24 FPS, OCR e integridad, cobertura completa y revisión visual de la muestra",
                  intervalo_s=[60, 90])
    try:
        if args.track_court:
            report["calibracion_sha256_esperado"] = expected_cal_sha
            if not args.calibration or not expected_cal_sha or bench._digest(Path(args.calibration)) != expected_cal_sha:
                raise ValueError("La calibración de la VM no coincide con la validada al lanzar la etapa 3")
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
            print("[etapa3] Una pasada con C-RADIOv4-SO400M y Gemini Helium", flush=True)
            start = time.perf_counter()
            subprocess.run(cmd, check=True, env=dict(os.environ, CLARA_VBALLNET_COMPACT="1"))
            summary, data = bench._measure_stage1(dest, time.perf_counter()-start, True, identify=True)
            result = report["resumen"] = summarize(
                summary, data, expected_workers=args.id_max_workers,
                track_court=args.track_court, expected_cal_sha=expected_cal_sha,
            )
            report["scouting_sha256"] = bench._digest(dest / "scouting_data.json")
            report["passed_technical"] = result["objetivo_bucle_24"] and not result["incidencias"]
            report["estado_calidad"] = ("pendiente_revision" if report["passed_technical"]
                                        and result["cobertura_completa"] else "rechazada")
    except Exception as exc:
        report["error"] = str(exc)
    # A pending visual review is a completed measurement, never an approval.
    rc = bench._save_report(out, report, torch)
    return 0 if report["estado_calidad"] == "pendiente_revision" else rc
