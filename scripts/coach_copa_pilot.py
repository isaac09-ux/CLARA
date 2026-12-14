"""Espera el ajuste del coach en MIRA y analiza 05:00–05:30 de la copa.

El video completo permanece disponible. Este piloto comprueba el flujo antes
de extenderlo a una grabación con paneos y cambios de encuadre.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/copa_20261010"
CAL = OUT / "cal_coach.json"
CLIP = OUT / "piloto_300_330.mp4"
PUBLIC = ROOT / "mira/public/clara"
CATALOG = PUBLIC / "coach-sources.json"
SOURCE_ID = "copa-20261010"


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def status(state, **details):
    atomic_json(OUT / "coach_job.json", {"state": state, "source_id": SOURCE_ID,
                                        "analysis_window_s": [300, 330], **details})
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    for source in catalog["sources"]:
        if source["id"] == SOURCE_ID:
            source["analysis_status"] = state
            if state == "pilot_ready":
                source["review_url"] = "/clara/coach-copa20261010.html"
                source["review_revision"] = details["calibration_sha256"]
                source["analysis_window_s"] = [300, 330]
    atomic_json(CATALOG, catalog)
    print(state, flush=True)


def command(args, logfile):
    with logfile.open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, *map(str, args)], cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for path in (CLIP, ROOT / "VballNetV1_seq9_grayscale_148_h288_w512.onnx",
                 ROOT / "yolo26m.pt"):
        if not path.is_file():
            raise RuntimeError(f"Falta {path}")
    status("awaiting_calibration")
    once = "--once" in sys.argv
    previous_sha = None
    deadline = time.monotonic() + 24 * 3600
    while time.monotonic() < deadline:
        if not CAL.is_file():
            if once:
                return
            time.sleep(1)
            continue
        raw = CAL.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha == previous_sha:
            time.sleep(1)
            continue
        try:
            cal = json.loads(raw)
        except json.JSONDecodeError:
            time.sleep(1)
            continue
        previous_sha = sha
        try:
            if cal.get("frame_shape") != [1080, 1920]:
                raise ValueError("El ajuste debe corresponder al frame de 1920×1080 preparado.")
            if cal.get("video_reference") != CLIP.name:
                raise ValueError("El ajuste corresponde a otro video.")
            frozen_cal = OUT / f"cal_used_{sha[:12]}.json"
            frozen_cal.write_bytes(raw)
            status("analyzing", calibration_sha256=sha)
            analysis = OUT / "pilot_analysis"
            command([ROOT / "src/clara.py", CLIP, "--calibration", frozen_cal,
                     "--out", analysis, "--no-preprocess", "--track-court",
                     "--person-imgsz", "960", "--ball-detector", "vballnet",
                     "--vballnet-model", ROOT / "VballNetV1_seq9_grayscale_148_h288_w512.onnx"],
                    OUT / "pilot_analysis.log")
            command([ROOT / "src/touch_machine.py", analysis / "scouting_data.json"],
                    OUT / "pilot_touches.log")
            enriched = analysis / "scouting_data_enriched.json"
            sys.path.insert(0, str(ROOT / "src"))
            from coach_zones import generate_review
            result = generate_review(enriched, PUBLIC / "coach-copa20261010.html",
                                     video_url="/clara/copa-20261010.mp4",
                                     video_offset_seconds=300)
            data = json.loads(enriched.read_text(encoding="utf-8"))
            status("pilot_ready", review=str(result), n_candidates=len(data.get("touches", [])),
                   calibration_sha256=sha)
            return
        except Exception as exc:
            status("awaiting_calibration", last_error=str(exc))
            print(f"No se publicó un resultado: {exc}", flush=True)
            if once:
                return
    status("awaiting_calibration", last_error="Terminó la espera de 24 horas.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status("error", last_error=str(exc))
        raise
