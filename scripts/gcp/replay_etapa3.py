"""Reproducir en CPU los cuatro casos revisados de etapa 2. Sin VM, modelos ni OCR."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from identity_switch import detect  # noqa: E402

# Solo para la evaluación de este clip. Los cortes nunca se pasan al detector.
CLIP = "c487008c6ed7449766e2a6b271a91d6a5f78d329216a391b89409ad38e0ecb31"
RUN = "clara-ocr-20261229-023036-069273"
LABELS = {5: 831, 11: 73, 29: 887, 21: None}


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
            "esperado": expected, "corte": cut, "motivo": prediction.get("reason", "sin_cambio"),
            "intervalo": [prediction["start"], prediction["end"]] if prediction else None,
            "error_cuadros": cut-expected if cut is not None and expected is not None else None,
            "exacto": cut == expected and (expected is not None or not prediction),
        }
    return results


def replay(folder, video):
    bench = json.loads((folder / "benchmark.json").read_bytes())
    data = json.loads((folder / "scouting_data.json").read_bytes())
    raw = (folder / "raw_tracks.json").read_bytes()
    if (bench.get("clip_sha256") != CLIP or sha256(raw).hexdigest() != bench["runs"]["con_ocr"]["raw_sha256"]
            or data["stride"] != 1 or not data["identify"] or data["samples_processed"] != 1800):
        raise ValueError("El benchmark o las trayectorias no corresponden al clip revisado")
    tracks, identities = reconstruct(data, json.loads(raw))
    if not LABELS.keys() <= tracks.keys():
        raise ValueError("Faltan casos revisados")
    start = time.perf_counter()
    events = detect(tracks, identities, data["fps"], data["stride"], str(video))
    elapsed = time.perf_counter()-start
    report = score(events)
    passed = all(row["exacto"] for row in report.values())
    print(json.dumps(dict(coinciden_cuatro=passed, casos=report,
                          otros_eventos_sin_etiqueta={t: e for t, e in events.items() if t not in LABELS},
                          tiempo_detector_cpu_s=round(elapsed, 3)), ensure_ascii=False, indent=2))
    return 0 if passed else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--opencv-temporal", action="store_true", help="Si falta OpenCV, instalarlo en una carpeta temporal")
    p.add_argument("--bucket", help="Nombre del bucket sin gs://. Por defecto se usa el proyecto activo")
    args = p.parse_args()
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
        return replay(folder, video)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"No se pudo reproducir la prueba. {exc}")
