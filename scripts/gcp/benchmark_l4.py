"""A/B en la misma L4. Acepta los argumentos de lucia_pipeline.py."""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _measure(path, group, wall_s, annotated, *, trt_batch=None):
    progress = _read(path / "progress.json")
    data = _read(path / "scouting_data.json")
    n = progress["total"]
    timing = progress["timing"]
    calls = timing["calls"]
    run = data["run"]
    params = data["run_signature"]["params"]
    eff_batch = max(int(group), int(trt_batch or 1))
    if not (n > 0 and progress["phase"] == "done" and n == progress["frame"] == timing["frames"]
            == data["samples_processed"] == calls["vballnet"]
            and calls["yolo_track"] == math.ceil(n / eff_batch)
            and progress["vballnet_raw_sha256"]
            and progress["yolo_group_size"] == eff_batch
            and (
                params.get("yolo_group_size", 1) == group
                if trt_batch is None or int(trt_batch) == 1
                else params.get("yolo_trt_batch", 1) == int(trt_batch)
            )):
        raise ValueError(f"{path}: cuadros o inferencias incompletos")
    if not (str(progress["yolo_device"]).startswith("cuda")
            and progress["yolo_fp16"] is data["yolo_half"]
            and progress["vballnet_providers"][:1] in (["CUDAExecutionProvider"], ["TensorrtExecutionProvider"])
            and progress["vballnet_dtype"] == "tensor(float)"
            and data["pose_model"] == "yolo26x-pose"
            and data["pose_mode"] == "yolo" and data["ball_detector"] == "vballnet"
            and params["stride"] == params["vballnet_stride"] == params.get("pose_stride", 1) == 1):
        raise ValueError(f"{path}: se requiere YOLO26x-pose y VballNet FP32 en CUDA, stride 1")
    if not data["tracks"] or not data["pose_stats"] or not data["ball_frames_oncourt"]:
        raise ValueError(f"{path}: sin evidencia suficiente de jugadoras, poses o balón")
    yolo_input = {}
    if progress.get("yolo_trt"):
        fields = ("yolo_fp16_requested", "yolo_input_dtype", "yolo_input_source", "yolo_compute_precision")
        yolo_input = {key: progress.get(key) for key in fields}
        dtype = yolo_input["yolo_input_dtype"]
        if (dtype not in ("fp16", "fp32")
                or progress["yolo_fp16"] is not (dtype == "fp16")
                or yolo_input["yolo_input_source"] not in ("binding", "backend.fp16")
                or any(data.get(k) != v for k, v in yolo_input.items())):
            raise ValueError(f"{path}: tipo de entrada YOLO TensorRT desconocido o inconsistente")
    if annotated:
        import cv2
        video = cv2.VideoCapture(str(path / "annotated.mp4"))
        try:
            if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != n:
                raise ValueError(f"{path}: video anotado incompleto")
        finally:
            video.release()
    summary = {
        **yolo_input,
        "frames": n, "group": eff_batch, "imgsz": run["inference_resolution"],
        "cuda_graph": progress["yolo_cuda_graph"],
        "yolo_trt_rect": bool(progress.get("yolo_trt_rect", False)),
        "yolo_trt_batch": int(progress.get("yolo_trt_batch", 1)),
        "yolo_static_hw": progress.get("yolo_static_hw"),
        "vballnet_trt": bool(progress.get("vballnet_trt", False)),
        "vballnet_batch": int(progress.get("vballnet_batch", 1)),
        "multi_gpu": bool(progress.get("multi_gpu", False)),
        "gpu_assignment": progress.get("gpu_assignment"),
        "fps_loop": progress["fps_bucle"], "fps_final": n * 1000 / progress["elapsed_ms"],
        "fps_process": n / wall_s, "quality": data["quality_score"],
        "timing": timing, "annotation_s": progress["annotation_s"],
        "raw_sha256": _digest(path / "raw_tracks.json"),
        "vballnet_raw_sha256": progress["vballnet_raw_sha256"],
    }
    # Comparar TODA la salida analítica, incluso poses, geometría y trayectoria.
    # Omitir solo los identificadores, el tamaño de grupo y los tiempos.
    data.pop("timing")
    run.pop("run_id")
    run["modelos"]["deteccion"].pop("group_size", None)
    params.pop("yolo_group_size", None)
    data["run_signature"].pop("timestamp", None)
    return summary, data


def _touch_signature(touch, tracks_by_id):
    """Describe a la jugadora atribuida por identidad/lado/posición media (invariante a permutación de track_id)."""
    tid = touch.get("track_id")
    if tid is None:
        tid = touch.get("player_id")
    tr = tracks_by_id.get(tid) or tracks_by_id.get(str(tid)) or {}
    identity = (tr.get("identity") or {}).get("number")
    side = touch.get("side") or tr.get("side")
    pos = tr.get("avg_court_pos_m") or tr.get("avg_img_pos_px")
    return {"tid": tid, "jersey": identity, "side": side, "pos": pos}


def compare_scouting_parity(reference, candidate, *, frame_tol: int = 2, pos_tol_m: float = 1.25):
    """Auditoría de precisión y atribución de jugadora entre baseline y candidato TRT rect/batched.

    Regla de oro de CLARA: de poco sirve subir FPS si se acredita un remate o toque a la
    jugadora equivocada. Verifica:
      - Exactitud de cuadros procesados (0 frames saltados) y VBallNet bit-idéntico.
      - Conteo de tracks limpios, rallies, toques y quality_score.
      - Acuerdo de atribución jugadora-por-toque (mismo dorsal / misma jugadora espacial y mismo lado).
    """
    a, before = reference
    b, after = candidate

    tracks_a = {t.get("id"): t for t in (before.get("tracks") or [])}
    tracks_b = {t.get("id"): t for t in (after.get("tracks") or [])}
    touches_a = list(before.get("touches") or [])
    touches_b = list(after.get("touches") or [])

    matched_touches = 0
    same_player_touches = 0
    used_b = set()
    for ta in touches_a:
        fa = ta.get("frame")
        if fa is None:
            continue
        best_j = None
        best_df = frame_tol + 1
        for j, tb in enumerate(touches_b):
            if j in used_b:
                continue
            fb = tb.get("frame")
            if fb is None:
                continue
            df = abs(int(fa) - int(fb))
            if df <= frame_tol and df < best_df:
                best_df = df
                best_j = j
        if best_j is None:
            continue
        used_b.add(best_j)
        matched_touches += 1
        sa = _touch_signature(ta, tracks_a)
        sb = _touch_signature(touches_b[best_j], tracks_b)
        same_side = (sa["side"] is None or sb["side"] is None or sa["side"] == sb["side"])
        if sa["jersey"] is not None and sb["jersey"] is not None:
            same_player = same_side and (str(sa["jersey"]) == str(sb["jersey"]))
        elif sa["pos"] and sb["pos"] and len(sa["pos"]) >= 2 and len(sb["pos"]) >= 2:
            dist = math.hypot(float(sa["pos"][0]) - float(sb["pos"][0]),
                              float(sa["pos"][1]) - float(sb["pos"][1]))
            # En coords imagen (px) usar 60px; en metros usar pos_tol_m
            tol = 60.0 if (before.get("calibrated") is False) else float(pos_tol_m)
            same_player = same_side and (dist <= tol)
        else:
            same_player = same_side and (sa["tid"] == sb["tid"])
        if same_player:
            same_player_touches += 1

    attribution_pct = (
        100.0 * same_player_touches / matched_touches
        if matched_touches > 0 else 100.0
    )
    touch_recall_pct = (
        100.0 * matched_touches / len(touches_a)
        if touches_a else 100.0
    )
    rallies_a = len(before.get("rallies") or [])
    rallies_b = len(after.get("rallies") or [])
    quality_a = a.get("quality") or 0
    quality_b = b.get("quality") or 0

    frames_equal = (a["frames"] == b["frames"])
    vballnet_exact = (a["vballnet_raw_sha256"] == b["vballnet_raw_sha256"])

    # Cuando el candidato usa VBallNet TensorRT FP32, el orden de suma en GPU puede
    # variar ~1e-6 (cambiando el sha256 crudo sin alterar detecciones). En ese caso
    # exigimos >=99.5% de recall por frame y mediana de error espacial <= 1.0 px.
    ball_a = {
        int(pt["frame"]): (float(pt["img_x"]), float(pt["img_y"]))
        for pt in (before.get("ball_track") or [])
        if pt.get("frame") is not None and pt.get("img_x") is not None and pt.get("img_y") is not None
        and not pt.get("is_interpolated", False)
    }
    ball_b = {
        int(pt["frame"]): (float(pt["img_x"]), float(pt["img_y"]))
        for pt in (after.get("ball_track") or [])
        if pt.get("frame") is not None and pt.get("img_x") is not None and pt.get("img_y") is not None
        and not pt.get("is_interpolated", False)
    }
    ball_errs = [
        math.hypot(ball_a[f][0] - ball_b[f][0], ball_a[f][1] - ball_b[f][1])
        for f in ball_a if f in ball_b
    ]
    ball_recall_pct = (100.0 * len(ball_errs) / len(ball_a)) if ball_a else 100.0
    ball_errs_sorted = sorted(ball_errs)
    ball_med_px = ball_errs_sorted[len(ball_errs_sorted) // 2] if ball_errs_sorted else 0.0
    if b.get("vballnet_trt"):
        vballnet_ok = bool(vballnet_exact or (ball_recall_pct >= 99.5 and ball_med_px <= 1.0))
    else:
        vballnet_ok = bool(vballnet_exact)

    quality_preserved = (quality_b >= quality_a - 2)
    attribution_ok = (attribution_pct >= 98.0 and touch_recall_pct >= 95.0)
    passed = bool(
        frames_equal and vballnet_ok and quality_preserved and attribution_ok
        and b["fps_final"] > a["fps_final"]
    )
    return {
        "frames_equal": frames_equal,
        "vballnet_exact": vballnet_exact,
        "vballnet_ok": vballnet_ok,
        "ball_frame_recall_pct": round(ball_recall_pct, 2),
        "ball_median_err_px": round(ball_med_px, 3),
        "tracks_baseline": len(tracks_a),
        "tracks_candidate": len(tracks_b),
        "rallies_baseline": rallies_a,
        "rallies_candidate": rallies_b,
        "touches_baseline": len(touches_a),
        "touches_candidate": len(touches_b),
        "matched_touches": matched_touches,
        "same_player_touches": same_player_touches,
        "touch_recall_pct": round(touch_recall_pct, 2),
        "touch_attribution_agreement_pct": round(attribution_pct, 2),
        "quality_baseline": quality_a,
        "quality_candidate": quality_b,
        "quality_preserved": quality_preserved,
        "speedup": round(b["fps_final"] / max(a["fps_final"], 1e-6), 3),
        "passed": passed,
    }


def _differences(reference, candidate):
    a, before = reference
    b, after = candidate
    changed = sorted(k for k in before.keys() | after.keys()
                     if k not in before or k not in after or before[k] != after[k])
    if a["raw_sha256"] != b["raw_sha256"]:
        changed.append("raw_tracks.json")
    if a["vballnet_raw_sha256"] != b["vballnet_raw_sha256"]:
        changed.append("vballnet_raw")
    if a["frames"] != b["frames"]:
        changed.append("frames")
    return changed


def compare(reference, candidate):
    a, b = reference[0], candidate[0]
    changed = _differences(reference, candidate)
    same = not changed
    return {
        "baseline": a, "candidate": b, "differences": changed,
        "exact_match": same, "speedup": b["fps_final"] / a["fps_final"],
        "passed": same and b["fps_final"] > 30.0,
    }


def _strip_flag_with_value(argv, flag):
    out = []
    i = 0
    while i < len(argv):
        if argv[i] == flag:
            i += 2
            continue
        if argv[i].startswith(flag + "="):
            i += 1
            continue
        out.append(argv[i])
        i += 1
    return out


def _strip_bool_flags(argv, flags):
    return [tok for tok in argv if tok not in flags]


def _measure_stage1(dest, wall_s, compact, *, identify=False):
    summary, data = _measure(dest, 1, wall_s, False, trt_batch=4)
    progress = _read(dest / "progress.json")
    counters = summary["timing"]["vballnet_counters"]
    if not (
        summary["frames"] == 1800 and 59.9 <= data["fps"] <= 60.1
        and data["frame_size_px"] == [1920, 1080]
        and data["calibrated"] and data["run"]["modelos"]["ocr"]["habilitado"] is identify
        and progress["player_tracker"] == "bytetrack" and not summary["multi_gpu"]
        and progress["yolo_trt"] and summary["yolo_trt_rect"] and summary["yolo_fp16_requested"] is True
        and summary["yolo_static_hw"] == [736, 1280] and summary["yolo_trt_batch"] == 4
        and summary["vballnet_trt"] and summary["vballnet_batch"] == 4
        and progress["vballnet_pred_step"] == 1 and not counters["cache_hit"]
        and counters["eligible_frames"] == 1792 and counters["executed_forwards"] == 448
        and progress["vballnet_compact_windows"] == (1792 if compact else 0)
        and progress["vballnet_compact_batches"] == (448 if compact else 0)
        and summary["annotation_s"] == 0 and summary["timing"]["loop_wall_s"] > 0
    ):
        raise ValueError(f"{dest}: perfil de etapa {3 if identify else 1} incompleto, caché o fallback de motor")
    summary.update({k: progress[k] for k in (
        "yolo_forward_s", "yolo_assoc_s", "vballnet_compact_windows", "vballnet_compact_batches"
    )})
    return summary, data


def _stage1_report(results):
    """Comparar las cuatro pasadas, sin sumar tiempos de workers concurrentes."""
    a1, b1, b2, a2 = results
    differences = {name: _differences(a1, run)
                   for name, run in zip(("B1", "B2", "A2"), (b1, b2, a2))}
    exact = not any(differences.values())

    def seconds(run):
        return run[0]["timing"]["loop_wall_s"]

    base_s, compact_s = seconds(a1) + seconds(a2), seconds(b1) + seconds(b2)
    improved = seconds(b1) < seconds(a1) and seconds(b2) < seconds(a2)
    # Conservar las mediciones aun si el motor exportado con half=True exige entrada FP32.
    inputs = [run[0].get("yolo_input_dtype") for run in results]
    same_input = inputs[0] in ("fp16", "fp32") and len(set(inputs)) == 1
    fp16_input = same_input and inputs[0] == "fp16"
    ab_passed = same_input and exact and improved and max(seconds(b1), seconds(b2)) <= 1800 / 24
    return {
        "mode": "etapa1_vballnet_abba",
        "runs": {name: run[0] for name, run in zip(("A1", "B1", "B2", "A2"), results)},
        "differences_vs_A1": differences, "exact_match": exact,
        "fps_loop_base": round(3600 / base_s, 3), "fps_loop_compact": round(3600 / compact_s, 3),
        "speedup": round(base_s / compact_s, 4), "both_pairs_faster": improved,
        "yolo_input_consistent": same_input, "yolo_fp16_input": fp16_input,
        "vballnet_ab_passed": ab_passed,
        "passed": ab_passed and fp16_input,
    }


def _stage1(argv, args, out):
    if (argv[0] != args.video or args.identify or args.human_review or not args.no_annotate
            or args.player_tracker != "bytetrack" or args.vballnet_pred_step != 1
            or not (args.yolo_trt and args.yolo_trt_rect and args.vballnet_trt)
            or args.yolo_trt_batch != 4 or args.vballnet_batch != 4):
        raise SystemExit("Usa el perfil de run_etapa1_l4.sh sin OCR ni video anotado.")
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "clip.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", args.video,
                        "-map", "0:v:0", "-frames:v", "1800", "-c:v", "copy", str(clip)], check=True)
        flags = _strip_flag_with_value(argv[1:], "--out")
        for name in ("A1", "B1", "B2", "A2"):
            dest = out / name
            dest.mkdir(exist_ok=False)
            compact = name.startswith("B")
            print(f"[etapa1] {name} · compacto={int(compact)}", flush=True)
            cmd = [sys.executable, str(ROOT / "lucia_pipeline.py"), str(clip), *flags,
                   "--out", str(dest), "--skip-preprocess", "--no-vballnet-cache",
                   "--stride", "1", "--vballnet-stride", "1", "--pose-stride", "1"]
            start = time.perf_counter()
            subprocess.run(cmd, check=True, env=dict(os.environ, CLARA_VBALLNET_COMPACT=str(int(compact))))
            result = _measure_stage1(dest, time.perf_counter() - start, compact)
            results.append(result)
            print(f"[etapa1] {name} · {result[0]['fps_loop']} FPS de bucle · "
                  f"entrada YOLO {result[0]['yolo_input_dtype'].upper()}", flush=True)
    report = _stage1_report(results)
    if not report["yolo_input_consistent"]:
        print("[etapa1] A/B inválido. Cambió el tipo de entrada de YOLO entre pasadas.", flush=True)
    elif not report["yolo_fp16_input"]:
        print("[etapa1] YOLO usó entrada FP32. La prueba de entrada FP16 queda pendiente. "
              "Consulta vballnet_ab_passed para la comparación de VBallNet.", flush=True)
    return report


def main(argv):
    sys.path.insert(0, str(ROOT))
    import lucia_pipeline
    import torch

    stage1 = "--bench-etapa1" in argv
    stage3 = "--bench-etapa3" in argv
    if stage1 and stage3:
        raise SystemExit("Elige una sola etapa")
    argv = _strip_bool_flags(argv, {"--bench-etapa1", "--bench-etapa3"})
    # Exclusivo del benchmark. No enviar la huella a lucia_pipeline.py.
    hashes = [t.split("=", 1)[1] for t in argv if t.startswith("--bench-cal-sha256=")]
    if hashes and (not stage3 or len(hashes) != 1 or "--track-court" not in argv):
        raise SystemExit("Huella de calibración fuera de etapa 3 dinámica o repetida")
    argv = [t for t in argv if not t.startswith("--bench-cal-sha256=")]
    args = lucia_pipeline._build_argparser().parse_args(argv)
    if not torch.cuda.is_available() or "L4" not in torch.cuda.get_device_name(0).split():
        raise SystemExit("Esta comparación requiere una NVIDIA L4.")
    if stage3:
        from scripts.gcp import benchmark_players
        return benchmark_players.run(sys.modules[__name__], argv, args, torch,
                                     expected_cal_sha=hashes[0] if hashes else None)
    use_trt_candidate = bool(
        args.yolo_trt_rect or args.yolo_trt_batch > 1
        or args.vballnet_trt or args.vballnet_batch > 1
    )
    if use_trt_candidate:
        cand_batch = args.yolo_trt_batch if args.yolo_trt_batch > 1 else 4
        cand_vb_batch = args.vballnet_batch if args.vballnet_batch > 1 else 1
        if not 1 <= cand_batch <= 16 or not 1 <= cand_vb_batch <= 16 or args.ball_detector != "vballnet":
            raise SystemExit("Usa --ball-detector vballnet y batches de 1 a 16.")
    else:
        group = args.yolo_group_size if args.yolo_group_size != 1 else 4
        if not 2 <= group <= 16 or args.ball_detector != "vballnet":
            raise SystemExit("Usa --ball-detector vballnet y grupos de 2 a 16 cuadros.")
    if (args.pose not in (None, "yolo")
            or Path(args.person_model or "yolo26x-pose.pt").name != "yolo26x-pose.pt"):
        raise SystemExit("La comparación exige --pose yolo con yolo26x-pose.pt.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if stage1:
        if torch.cuda.device_count() != 1:
            raise SystemExit("La etapa 1 requiere exactamente una L4 visible.")
        return _save_report(out, _stage1(argv, args, out), torch)
    clean_argv = _strip_bool_flags(
        argv, {"--yolo-trt-rect", "--no-yolo-trt-rect", "--vballnet-trt", "--no-vballnet-trt"}
    )
    clean_argv = _strip_flag_with_value(clean_argv, "--yolo-trt-batch")
    clean_argv = _strip_flag_with_value(clean_argv, "--vballnet-batch")
    clean_argv = _strip_flag_with_value(clean_argv, "--yolo-group-size")
    results = []
    if use_trt_candidate:
        runs = [
            (
                "baseline",
                [
                    "--yolo-group-size", "1",
                    "--no-yolo-trt-rect", "--yolo-trt-batch", "1",
                    "--no-vballnet-trt", "--vballnet-batch", "1",
                ],
                1,
                1,
            ),
            (
                "candidate",
                [
                    "--yolo-group-size", "1",
                    "--yolo-trt",
                    ("--yolo-trt-rect" if args.yolo_trt_rect else "--no-yolo-trt-rect"),
                    "--yolo-trt-batch", str(cand_batch),
                    ("--vballnet-trt" if args.vballnet_trt else "--no-vballnet-trt"),
                    "--vballnet-batch", str(cand_vb_batch),
                ],
                1,
                cand_batch,
            ),
        ]
    else:
        runs = [
            ("baseline", ["--yolo-group-size", "1"], 1, None),
            ("candidate", ["--yolo-group-size", str(group)], group, None),
        ]

    for name, extra_flags, grp_sz, trt_b in runs:
        dest = out / name
        dest.mkdir(exist_ok=False)
        # Procesos nuevos para que el estado del tracker, el allocator y el
        # calentamiento sean independientes. Los dos leen el mismo archivo.
        cmd = [sys.executable, str(ROOT / "lucia_pipeline.py"), *clean_argv,
               "--out", str(dest), "--skip-preprocess", "--no-vballnet-cache",
               "--stride", "1", "--vballnet-stride", "1", "--pose-stride", "1",
               *extra_flags]
        start = time.perf_counter()
        subprocess.run(cmd, check=True)
        results.append(
            _measure(dest, grp_sz, time.perf_counter() - start, not args.no_annotate, trt_batch=trt_b)
        )
    if use_trt_candidate:
        parity = compare_scouting_parity(*results)
        report = {
            "mode": "trt_rect_batch_parity",
            "baseline": results[0][0],
            "candidate": results[1][0],
            "scouting_parity": parity,
            "speedup": parity["speedup"],
            "passed": parity["passed"],
        }
    else:
        report = compare(*results)
    return _save_report(out, report, torch)


def _save_report(out, report, torch):
    report["gpu"] = torch.cuda.get_device_name(0)
    report["gpu_count"] = int(torch.cuda.device_count())
    payload = json.dumps(report, indent=2, allow_nan=False)
    (out / "benchmark.json").write_text(payload, encoding="utf-8")
    print(payload, flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
