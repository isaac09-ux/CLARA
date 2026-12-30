"""Reproducir en CPU los cuatro casos revisados de etapa 2. Sin VM, modelos ni OCR."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from identity_switch import detect, torso_center  # noqa: E402

# Solo para la evaluación de este clip. Los cortes nunca se pasan al detector.
CLIP = "c487008c6ed7449766e2a6b271a91d6a5f78d329216a391b89409ad38e0ecb31"
RUN = "clara-ocr-20261229-023036-069273"
# Primera revisión y segunda revisión con cajas superpuestas. Se cuenta desde
# cero y se marca la primera muestra observada de la segunda jugadora.
ORIGINAL_LABELS = {5: 831, 11: 73, 29: 887, 21: None}
LABELS = {5: 830, 11: 121, 29: 887, 21: 454}


def reconstruct(data, raw):
    tracks, identities = {}, {}
    groups = {item["id"]: item["samples"] for item in data["track_samples"]}
    lookup = {int(i): {s["frame"]: s for s in samples} for i, samples in raw.items()}
    for row in data["tracks"]:
        # Do not feed the post-OCR merges back into the pre-merge detector.
        if len(row["source_track_ids"]) != 1:
            continue
        tid = row["id"]
        origins = {}
        for rid, start, stop in row["raw_spans"]:
            for frame in range(start, stop+1):
                if frame in origins:
                    raise ValueError("Tramos superpuestos")
                origins[frame] = rid
        if sorted(origins) != [s["frame"] for s in groups[tid]]:
            raise ValueError("Muestras desalineadas")
        tracks[tid] = [dict(lookup[origins[s["frame"]]][s["frame"]], _fragment=s["fragment"])
                       for s in groups[tid]]
        identities[tid] = row["identity"]
    return tracks, identities


def score(events):
    results = {}
    for tid, expected in LABELS.items():
        prediction = events.get(tid, {})
        cut = prediction.get("cut")
        results[tid] = {
            "esperado": expected, "corte": cut, "motivo": prediction.get("reason", "sin_corte_detectado"),
            "intervalo": [prediction["start"], prediction["end"]] if prediction else None,
            "error_cuadros": cut-expected if cut is not None and expected is not None else None,
            "exacto": cut == expected and (expected is not None or not prediction),
        }
        if prediction.get("supporting_track") is not None:
            results[tid]["trayectoria_de_apoyo"] = prediction["supporting_track"]
        hint = prediction.get("review_gap") or prediction.get("reappearance")
        if hint:
            key = "revision_sugerida" if cut is None else "evidencia_reaparicion"
            results[tid][key] = dict(
                observaciones_antes=hint["before"], observaciones_despues=hint["after"],
                sin_muestras=hint["missing"], distancia_bgr_mediana=hint["median_bgr_distance"])
            source = hint.get("possible_source")
            if source:
                results[tid][key]["posible_continuacion_de"] = dict(
                    id=source["track"], ultimo_cuadro=source["end"], reaparicion=source["resume"],
                    lectura_sin_confirmar=source["reading"], lecturas_previas=source["votes"],
                    iou=source["iou"], error_prediccion_px=source["forward_px"],
                    error_prediccion_inversa_px=source["backward_px"])
    return results


def save_signals(path, tracks, identities, colors, fps, stride, foot_colors=None):
    """Only numeric detector inputs. No video, individual joints, OCR prose or labels."""
    rows = {}
    for tid, samples in tracks.items():
        ident = identities.get(tid) or {}
        votes = [{k: v.get(k) for k in ("frame", "legible", "reading")}
                 for v in ident.get("per_image") or ()]
        rows[tid] = dict(
            mixed=bool(ident.get("mixed_identities")), votes=votes,
            samples=[[s["frame"], s["_fragment"], s["bbox"], torso_center(s),
                      colors.get(tid, {}).get(s["frame"])] for s in samples])
    payload = json.dumps(dict(version=2, clip_sha256=CLIP, run=RUN, fps=fps,
                              stride=stride, tracks=rows, foot_colors=foot_colors or {}),
                         allow_nan=False, separators=(",", ":"))
    with open(path, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
        out.write(payload)


def replay_signals(path):
    data = json.loads(path.read_bytes())
    if (data.get("version") not in (1, 2) or data.get("clip_sha256") != CLIP or data.get("run") != RUN
            or data["stride"] != 1 or not abs(data["fps"]-60) <= .1):
        raise ValueError("Las señales no corresponden a la prueba de etapa 3")
    tracks, identities, colors = {}, {}, {}
    for key, row in data["tracks"].items():
        tid = int(key)
        identities[tid] = dict(mixed_identities=row["mixed"], per_image=row["votes"])
        tracks[tid], colors[tid] = [], {}
        for f, fragment, box, center, mean in row["samples"]:
            tracks[tid].append(dict(frame=f, _fragment=fragment, bbox=box, _torso_xy=center))
            if mean is not None:
                colors[tid][f] = mean
    foot = {}
    if data["version"] == 2:
        foot = {int(k): {int(f): v for f, v in group.items()} for k, group in data["foot_colors"].items()}
    else:
        print("Señales v1 sin color del calzado. Los casos que lo necesiten quedarán pendientes.", file=sys.stderr)
    return evaluate(tracks, identities, data["fps"], data["stride"], colors=colors, foot_colors=foot)


def replay(folder, video, save=None):
    bench = json.loads((folder / "benchmark.json").read_bytes())
    data = json.loads((folder / "scouting_data.json").read_bytes())
    raw = (folder / "raw_tracks.json").read_bytes()
    if (bench.get("clip_sha256") != CLIP or sha256(raw).hexdigest() != bench["runs"]["con_ocr"]["raw_sha256"]
            or data["stride"] != 1 or not data["identify"] or data["samples_processed"] != 1800):
        raise ValueError("El benchmark o las trayectorias no corresponden al clip revisado")
    tracks, identities = reconstruct(data, json.loads(raw))
    return evaluate(tracks, identities, data["fps"], data["stride"], str(video), save=save)


def print_misses(report, tracks, colors):
    """Compact diagnostics for pasting from Cloud Shell after scoring."""
    for tid, row in report.items():
        if row["exacto"]:
            continue
        anchor = row["esperado"] if row["esperado"] is not None else row["corte"]
        if anchor is None:
            continue
        samples = tracks[tid]
        i = next((j for j, s in enumerate(samples) if s["frame"] >= anchor), len(samples))
        snippet = []
        for s in samples[max(0, i-5):i+5]:
            f = s["frame"]
            bgr = colors.get(tid, {}).get(f)
            snippet.append([f, list(map(round, bgr)) if bgr else None])
        print(f"T{tid} [cuadro, BGR del torso] {json.dumps(snippet)}", file=sys.stderr)


def evaluate(tracks, identities, fps, stride, video=None, save=None, colors=None, foot_colors=None):
    if not LABELS.keys() <= tracks.keys() or any(not tracks[t] for t in LABELS):
        raise ValueError("Faltan casos revisados")
    if colors is None:
        colors = {}
    if foot_colors is None:
        foot_colors = {}
    start = time.perf_counter()
    events = detect(tracks, identities, fps, stride, video, shirt_colors=colors, foot_colors=foot_colors)
    elapsed = time.perf_counter()-start
    if save is not None:
        save_signals(save, tracks, identities, colors, fps, stride, foot_colors)
        print(f"Señales guardadas en {save}", file=sys.stderr)
    report = score(events)
    for tid, row in report.items():
        cut = row["corte"]
        if cut is not None:
            frames = [s["frame"] for s in tracks[tid]]
            if cut not in frames or cut <= frames[0]:
                raise ValueError(f"T{tid} no tiene un corte entre dos muestras observadas")
            prev = frames[frames.index(cut)-1]
            row["ultimo_anterior"] = prev
            row["sin_muestras"] = [prev+1, cut-1] if cut-prev > 1 else None
    passed = all(row["exacto"] for row in report.values())
    if not passed:
        print_misses(report, tracks, colors)
    pending = sorted({t for t, e in events.items() if e["cut"] is None}
                     | {t for t, row in report.items() if row["esperado"] is not None and row["corte"] is None})
    print(json.dumps(dict(coinciden_cuatro=passed, fuente="video" if video else "senales",
                          referencia="primera_muestra_observada_v2", marcas_originales=ORIGINAL_LABELS,
                          exactos=sum(r["exacto"] for r in report.values()), pendientes_de_corte=pending,
                          casos=report,
                          otros_eventos_sin_etiqueta={t: e for t, e in events.items() if t not in LABELS},
                          tiempo_detector_cpu_s=round(elapsed, 3)), ensure_ascii=False, indent=2))
    return 0 if passed else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--opencv-temporal", action="store_true", help="Si falta OpenCV, instalarlo en una carpeta temporal")
    p.add_argument("--bucket", help="Nombre del bucket sin gs://. Por defecto se usa el proyecto activo")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--guardar-senales", type=Path, metavar="JSON",
                      help="Guardar medidas sin imágenes en un archivo nuevo, incluso si hay discrepancias")
    mode.add_argument("--desde-senales", type=Path, metavar="JSON",
                      help="Repetir el detector sin descargar datos ni importar OpenCV")
    args = p.parse_args()
    if args.desde_senales is not None:
        return replay_signals(args.desde_senales)
    if args.guardar_senales is not None and args.guardar_senales.exists():
        p.error("El archivo ya existe. Usa --desde-senales o elige otro nombre")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        try:
            import cv2
        except ImportError:
            if not args.opencv_temporal:
                p.error("Falta OpenCV. Usa --opencv-temporal")
            libs = folder / "libs"
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--only-binary=:all:",
                            "--target", str(libs), "opencv-python-headless"], check=True)
            sys.path.insert(0, str(libs))
            import cv2
        bucket = args.bucket or "clara-scouting-" + subprocess.check_output(
            ["gcloud", "config", "get-value", "project"], text=True).strip()
        for key in ("benchmarks/"+RUN+"/benchmark.json", "benchmarks/"+RUN+"/con_ocr/scouting_data.json",
                    "benchmarks/"+RUN+"/con_ocr/raw_tracks.json", "preproc/smoke_20261010_clara.mp4"):
            subprocess.run(["gcloud", "storage", "cp", "gs://"+bucket+"/"+key,
                            str(folder / Path(key).name), "--quiet"], check=True)
        video = folder / "smoke_20261010_clara.mp4"
        cap = cv2.VideoCapture(str(video))
        try:
            if (not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) != 1920
                    or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != 1080
                    or abs(cap.get(cv2.CAP_PROP_FPS)-60) > .1 or cap.get(cv2.CAP_PROP_FRAME_COUNT) < 1800):
                raise ValueError("El video no coincide con el perfil de la prueba")
        finally:
            cap.release()
        return replay(folder, video, args.guardar_senales)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"No se pudo reproducir la prueba. {exc}")
