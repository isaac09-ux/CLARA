"""Comparación de posiciones con dorsal humano. Implementado por OpenAI Codex."""
import csv
import hashlib
import io
import json
import os
import zipfile
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ALL_NAMES = ("l4_byte", "hibrido_byte", "hibrido_deep")
MODEL_SHA = "8eea11cc5c881fa008ec55b0f5732ab79f2e0e1833d7f586e680f3aaa98e4b8c"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(value, why):
    if not value:
        raise ValueError("Comparación inválida. " + why)


def reference():
    ref = defaultdict(list)
    if not os.environ.get("CLARA_REFERENCIA"):
        return ref
    path = Path(os.environ["CLARA_REFERENCIA"])
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            require(z.getinfo("referencia.csv").file_size < 500000, "Referencia demasiado grande")
            data = z.read("referencia.csv")
    else:
        data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == "bd00980fa4f167970ae548d5959cdb2110fdd4ef968cf667fc3f52855881fedd",
            "La referencia no corresponde al ensayo H17")
    with io.StringIO(data.decode("utf-8")) as stream:
        for i, r in enumerate(csv.DictReader(stream)):
            box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            ref[int(r["frame"])].append((i, box, r["lado"], int(r["dorsal_humano"])))
    require(len(ref) == 1114 and sum(map(len, ref.values())) == 2269, "Referencia incompleta")
    return ref


def iou(a, b):
    intersection = (max(0, min(a[2], b[2]) - max(a[0], b[0])) *
                    max(0, min(a[3], b[3]) - max(a[1], b[1])))
    area = sum((c[2]-c[0]) * (c[3]-c[1]) for c in (a, b))
    return intersection / max(1e-9, area - intersection)


def clear_best(scores):
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    if not order or scores[order[0]] < .60:
        return None
    if len(order) > 1 and scores[order[0]] - scores[order[1]] < .10:
        return None
    return order[0]


def evaluate(folder, ref):
    data = read(folder / "scouting_data.json")
    raw = read(folder / "raw_tracks.json")
    by_frame = defaultdict(list)
    for t in data["tracks"]:
        ident = t.get("identity") or {}
        number = None if ident.get("mixed_identities") else ident.get("number")
        for rid, start, end in t["raw_spans"]:
            for point in raw[str(rid)]:
                f = int(point["frame"])
                if start <= f <= end and f in ref:
                    by_frame[f].append((point["bbox"], t.get("side"), number, t["id"]))
    results = {}
    for f, refs in ref.items():
        targets = by_frame[f]
        scores = [[iou(r[1], t[0]) for t in targets] for r in refs]
        for j, (idx, box, side, jersey) in enumerate(refs):
            k = clear_best(scores[j])
            tag = "sin_pareja"
            pred, tid, pred_side = None, None, None
            if k is not None and clear_best([row[k] for row in scores]) == j:
                _, pred_side, pred, tid = targets[k]
                if pred is None or pred_side not in ("A", "B"):
                    tag = "abstiene"
                elif int(pred) == jersey and pred_side == side:
                    tag = "acierto"
                else:
                    tag = "error"
            results[idx] = (tag, f, side, jersey, tid, pred_side, pred)
    return results


def counts(results, ids):
    c = Counter(results[i][0] for i in ids)
    return {k: c[k] for k in ("acierto", "error", "abstiene", "sin_pareja")}


def combined_seconds(start_l4, end_l4, start_tpu, tpu_seconds):
    """Span of both processes, including exchange, wait and video encoding."""
    require(all(math.isfinite(t) for t in (start_l4, end_l4, start_tpu, tpu_seconds))
            and start_l4 < end_l4 and 0 < tpu_seconds and start_tpu < end_l4
            and start_tpu + tpu_seconds > start_l4, "Cronología híbrida imposible")
    return max(end_l4, start_tpu + tpu_seconds) - min(start_l4, start_tpu)


def report(folder):
    run = read(folder / "prueba.json")
    require(run["variante"] == "h17_e2e" and run["deep"] in (0, 1) and run["solo_l4"] in (0, 1), "Otra versión de prueba")
    solo = bool(run["solo_l4"])
    require(not (solo and run["deep"]), "Deep necesita la TPU")
    names = ("l4_base", "l4_byte") if solo else (ALL_NAMES if run["deep"] else ALL_NAMES[:2])
    if solo and not run.get("comparar_l4", 1):
        names = ("l4_base",)
    control = names[0]
    candidate = names[1] if len(names) > 1 else None
    setup = read(folder / "preparacion.json")
    for role, times in setup.get("arranque", {}).items():
        require(times["imagen"] == run[role], "Digest de arranque distinto para " + role)
        def duration(key):
            value = times.get(key)
            return "s/d" if value is None else f"{value:.2f}s"
        print(f"{role} · {times['origen']} · descarga {duration('descarga_s')} · "
              f"descompresión {duration('descompresion_s')} · carga local {duration('carga_local_s')} · "
              f"imagen total {duration('total_imagen_s')} · descarga de entradas {duration('entradas_s')}")
    print(f"Preparación del intento {setup.get('intento', 1)}. Previos {setup['previos_s']}s | imágenes {setup['imagenes_s']}s | máquinas {setup['hosts_s']}s")
    if not solo:
        gpu = read(folder / "nvidia_worker_done.json")
        require(gpu["video_sha256"] == run["clip_sha256"] and gpu["vballnet_model_sha256"] == MODEL_SHA
                and "CUDAExecutionProvider" in gpu["vballnet_providers"] and gpu["vballnet_detections"] > 0,
                "Worker de balón sin evidencia de CUDA o datos incorrectos")
    recovered = setup.get("intento", 1) > 1 or (not solo and bool(gpu.get("replayed_frames")))
    summaries, results = {}, {}
    ref = reference()
    for name in names:
        d = folder / name
        p = read(d / "progress.json")
        hybrid = name.startswith("hibrido_")
        deep = name == ALL_NAMES[2]
        require(p["phase"] == "done" and p["frame"] == p["total"] == 1800, name + " incompleto")
        require(p["player_tracker"] == ("deepocsort" if deep else "bytetrack")
                and (not deep or p["reid_verified"] is True), name + " tracker/ReID")
        require(p["accelerator"] == ("tpu" if hybrid else "cuda")
                and p["precision"] == ("bf16" if hybrid else "fp16")
                and bool(p.get("hybrid_mode")) == hybrid
                and (hybrid or p["yolo_trt"] is True), name + " acelerador/precisión")
        checkpoint = p.get("checkpoint") or {}
        replayed = checkpoint.get("replayed_frames", 0)
        if checkpoint:
            require(0 <= replayed <= 1800 and replayed + checkpoint["new_frames"] == 1800
                    and checkpoint["vballnet_replayed_forwards"] == (0 if hybrid else max(0, replayed - 8)),
                    name + " checkpoint fuera de secuencia")
        recovered |= bool(replayed)
        require("CUDAExecutionProvider" in p["vballnet_providers"] and p["vballnet_pred_step"] == 1
                and p["vballnet_cache_hit"] is hybrid and p["vballnet_executed_forwards"] == (0 if hybrid else 1792 - max(0, replayed - 8))
                and p["vballnet_raw_sha256"] not in (None, "", hashlib.sha256(b"[]").hexdigest()),
                name + " ejecución de V4c")
        meta = read(d / "scouting_data.json")
        prov, ball = meta["run"], meta["vballnet"]
        require(prov["source_video_sha256"] == run["clip_sha256"]
                and prov["calibracion"]["artefacto_sha256"] == run["cal_sha256"]
                and prov["inference_resolution"] == 1280 and meta["fps"] == 60 and meta["stride"] == 1
                and prov["modelos"]["deteccion"]["checkpoint_sha256"] ==
                "08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d"
                and ball["model_sha256"] == MODEL_SHA and ball["input_stride"] == 1
                and ball["threshold"] == .5 and p["vballnet_raw_sha256"] == ball["raw_sha256"],
                name + " datos o modelos diferentes a los previstos")
        require(meta["identify"] and meta["id_max_workers"] == (12 if name == "l4_base" else 16)
                and meta["id_model"] == "gemini-helium", name + " configuración OCR")
        require(prov["clara_commit"] == run["git_base"], name + " revisión sin verificar")
        ocr = meta.get("ocr_resolve_stats") or {}
        require(p["bench_prefetch"] is (name != "l4_base"), name + " perfil de lectura")
        if not deep:
            video = read(d / "video.json")
            require(int(video["nb_read_packets"]) == 1800 and video["codec_name"] == "h264"
                    and (video["width"], video["height"]) == (1920, 1080), name + " video incompleto")
        results[name] = evaluate(d, ref) if ref else {}
        fps = float(p["fps_bucle"])
        wall = float((d / "wall_s.txt").read_text())
        require(all(math.isfinite(x) and x > 0 for x in (fps, p["fps_efectivo"], wall)), name + " tiempos")
        observed = p.get("timing", {}).get("total_ms", {})
        inference = {k: round(observed[k] / 1000, 4)
                     for k in ("yolo_track", "vballnet") if k in observed and not (hybrid and k == "vballnet")}
        summaries[name] = dict(inferencia_s=inference,
            checkpoint=checkpoint, fps_bucle=fps, fps_clara=p["fps_efectivo"], pared_proceso_s=wall,
            espera_balon_s=p.get("hybrid_vballnet_wait_s"), sha_balon=p["vballnet_raw_sha256"],
            umbral_bucle="objetivo" if fps >= 24 else ("mínimo" if fps >= 21 else "bajo"),
            bucle_s=p["bench_loop_s"], ocr_s=p["bench_ocr_s"], calentamiento_s=p["bench_warm_s"],
            render_s=(None if deep else (gpu["nvenc_render_s"] if hybrid else p["annotation_s"])),
            peticiones_ocr=ocr.get("requests"),
            ocr=ocr, **(counts(results[name], results[name]) if ref else {}))
    if not solo:
        serial = read(folder / "serie" / "perfil.json")
        parallel = read(folder / "hibrido_byte" / "perfil.json")
        for name, profile in [("serial", serial), ("parallel", parallel)]:
            restored = profile.get("replayed_frames", 0)
            require(0 <= restored <= 1800 and restored % 8 == 0, name + " checkpoint TPU")
            recovered |= bool(restored)
            require(profile["mode"] == name and profile["tracker"] == "bytetrack"
                    and profile["frames"] == 1800 and profile["batch"] == 8 and profile["forwards"] + restored // 8 == 225
                    and profile["precision"] == "bf16" and profile["video"] == run["clip_sha256"]
                    and profile["vball"] == summaries["hibrido_byte"]["sha_balon"]
                    and math.isfinite(profile["loop_s"]) and profile["loop_s"] > 0, name + " perfil TPU")
        require(serial["runtime"] == parallel["runtime"] and serial["compiled"] == parallel["compiled"]
                and serial["backend"] == parallel["backend"], "Distinto modo de compilación en los dos pases")
        raw_sha = hashlib.sha256((folder / "hibrido_byte" / "raw_tracks.json").read_bytes()).hexdigest()
        require(serial["tracks"] == parallel["tracks"] == raw_sha,
                "La TPU produjo tracks diferentes en serie y en paralelo. No adoptar el cambio.")
        if run["deep"]:
            require(summaries["hibrido_deep"]["sha_balon"] == summaries["hibrido_byte"]["sha_balon"],
                    "Balón distinto entre híbridos")
        summaries["hibrido_byte"]["inferencia_s"] = dict(
            pose_y_transferencia=parallel["pose_transfer_s"], vballnet=gpu.get("vballnet_elapsed_s"))
        print("Control de ByteTrack superado. Los tracks en serie y en paralelo son idénticos.")
        if not recovered:
            print(f"TPU en serie {1800/serial['loop_s']:.2f} fps | en paralelo {1800/parallel['loop_s']:.2f} fps")
            print(f"Pose y transferencias {parallel['pose_transfer_s']:.2f}s | CPU y asociación {parallel['association_s']:.2f}s"
                  f" | tiempo simultáneo {parallel['overlap_s']:.2f}s")
        require(gpu["annotated_path"] and gpu["nvenc_render_s"] > 0, "Falta el render de la L4")
        if not recovered:
            summaries[candidate]["pared_proceso_s"] = combined_seconds(
                float((folder / "start_gpu.txt").read_text()), float((folder / "end_gpu.txt").read_text()),
                float((folder / candidate / "inicio.txt").read_text()), summaries[candidate]["pared_proceso_s"])
    elif candidate:
        hashes = [hashlib.sha256((folder / n / "raw_tracks.json").read_bytes()).hexdigest() for n in names]
        require(hashes[0] == hashes[1], "Las dos pasadas L4 produjeron tracks distintos")
    base, test = summaries[control], summaries.get(candidate)
    common = {i for i in results[control] if all(results[n][i][0] != "sin_pareja" for n in names[:2])}
    warnings = []
    if not ref:
        warnings.append("Sin etiquetas humanas. No se ha comprobado la precisión.")
    if ref and not common:
        warnings.append("No hay posiciones comunes. No decidir por precisión.")
    for n, metrics in summaries.items():
        for stage, seconds in metrics["inferencia_s"].items():
            if seconds is not None:
                print(f"{n} · inferencia {stage} {seconds:.2f} s")
    if recovered:
        warnings.append("Recuperación tras interrupción. FPS y ahorro no comparables.")
        delta = None
        for name, row in summaries.items():
            cp = row["checkpoint"]
            print(f"{name} · {cp.get('replayed_frames', 0)} cuadros recuperados · "
                  f"{cp.get('replay_s', 0)} s de reconstrucción · {row['pared_proceso_s']:.2f} s en su última ejecución")
            for field in ("fps_bucle", "fps_clara", "umbral_bucle"):
                row[field] = None
    else:
        if not solo and parallel["overlap_s"] <= 0:
            warnings.append("Sin solapamiento CPU/TPU medible.")
        print("Tiempo desde el inicio del proceso hasta la salida con video anotado")
        print("Corrida           Bucle FPS    OCR s   Video s    Total s   FPS efectivos")
        for n, s in summaries.items():
            if n == "hibrido_deep":
                print(f"Deep sin segundo render ni inferencia de balón. Sólo bucle {s['fps_bucle']:.2f} FPS y dorsales.")
            else:
                require(math.isfinite(s["render_s"]) and s["render_s"] > 0, n + " sin tiempo de render")
                s["fps_efectivos"] = round(1800 / s["pared_proceso_s"], 3)
                print(f"{n:16} {s['fps_bucle']:10.2f} {s['ocr_s']:8.2f} {s['render_s']:9.2f}"
                      f" {s['pared_proceso_s']:10.2f} {s['fps_efectivos']:15.2f}")
            if s["fps_bucle"] < 21:
                warnings.append(n + " por debajo del mínimo de 21 FPS de bucle.")
        delta = None
        if test:
            delta = base["pared_proceso_s"] - test["pared_proceso_s"]
            if delta <= 0:
                warnings.append("La variante no redujo el tiempo de proceso.")
            print(f"Ahorro de {candidate} frente a {control} en 30 s de video {delta:+.2f} s")
            print(f"Diferencias por fase · bucle {base['bucle_s'] - test['bucle_s']:+.2f} s"
                  f" · OCR {base['ocr_s'] - test['ocr_s']:+.2f} s · video {base['render_s'] - test['render_s']:+.2f} s")
    for n, s in summaries.items():
        if s["sha_balon"] != base["sha_balon"]:
            warnings.append(n + " con detecciones de balón distintas. Revisar antes de adoptar.")
        if (not s["ocr_s"] > 0 or not s["peticiones_ocr"]
                or any(s["ocr"].get(k) != 0 for k in ("failures", "prep_failures", "throttling"))):
            warnings.append(n + " con OCR incompleto o limitado. No adoptar por velocidad.")
        if ref:
            s["comun"] = counts(results[n], common)
    if ref:
        print("Aciertos, errores, abstenciones y posiciones sin pareja en la referencia completa")
        for n in names:
            print(n, counts(results[n], results[n]))
        if test and (test["error"] > base["error"] or test["acierto"] < base["acierto"]
                or test["sin_pareja"] > base["sin_pareja"] or test["comun"]["error"] > base["comun"]["error"]
                or test["comun"]["acierto"] < base["comun"]["acierto"]):
            warnings.append("Retroceso de dorsal o cobertura en la muestra.")
    for n in names:
        s = summaries[n]
        print(f"{n} · {s['peticiones_ocr']} consultas · calentamiento {s['calentamiento_s']:.2f}s"
              f" · espera de balón {s['espera_balon_s'] or 0:.2f}s · bucle {s['umbral_bucle'] or 'recuperado'}")
    if test and base["peticiones_ocr"] != test["peticiones_ocr"]:
        warnings.append("Distinta carga OCR. No atribuir el cambio a la concurrencia sin repetir.")
    for line in warnings:
        print("AVISO", line)
    payload = dict(preparacion=setup, benchmark_eligible=not recovered,
                   delta_s=round(delta, 3) if delta is not None else None, control=control, candidato=candidate,
                   prueba=run, posiciones=sum(map(len, ref.values())), cuadros_con_referencia=len(ref),
                   comunes=len(common), resultados=summaries, avisos=warnings)
    if not solo:
        payload.update(control_serie=serial, perfil_paralelo=parallel, gpu=gpu)
    (folder / "resumen.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    with (folder / "posiciones.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["corrida", "id_ref", "resultado", "frame", "lado", "dorsal", "track", "lado_pred", "dorsal_pred"])
        for n in names:
            for i, row in sorted(results[n].items()):
                w.writerow([n, i, *row])


if __name__ == "__main__":
    if sys.argv[1] == "--referencia":
        print("Referencia local verificada para", len(reference()), "cuadros.")
    else:
        report(Path(sys.argv[1]))
