"""Reproduce el filtro de red sobre los recortes de la etapa 3, sin OCR ni GPU."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jersey_id import extract_torso_variants
from jersey_net import continuous_net_start, net_over_print

# Referencias de evaluación para el smoke de 60 a 90 s. No entran al detector.
SOURCE_SHA = "12bc6ce136ed77d5ec19e89c2cf12cde490e9093ce8b1d7f48e27dc733583740"
CLIP_SHA = "55b2058c9b28fc18302c230249b320e47a22c6f5f5fc294a1c7149434f4eefa8"


def plan(data, raw, ids):
    """Follow the final track back to each measured source box, including splits."""
    tasks = defaultdict(list)
    rows = {row["id"]: row for row in data["tracks"]}
    indices = {}
    for tid in ids:
        row = rows[tid]
        ident = row.get("identity") or {}
        # Blocked crops never reached OCR, so per_image alone cannot replay them.
        frames = {int(f): set() for f in ident.get("net_blocked_frames") or ()}
        for item in ident.get("per_image") or ():
            f = int(item["frame"])
            frames.setdefault(f, set())
            if item.get("legible") and item.get("reading") is not None:
                frames[f].add(item["reading"])
        if not frames:
            raise ValueError(f"T{tid} sin cuadros OCR")
        for f, numbers in sorted(frames.items()):
            matches = [r for r, a, b in row["raw_spans"] if a <= f <= b]
            if len(matches) != 1 or not 0 <= f < 1800:
                raise ValueError(f"T{tid}, cuadro {f} sin origen único")
            r = matches[0]
            if r not in indices:
                samples = raw[str(r)]
                indices[r] = {s["frame"]: s for s in samples}
                if len(indices[r]) != len(samples):
                    raise ValueError(f"Cuadros duplicados en el ID original {r}")
            tasks[f].append((tid, sorted(numbers), indices[r][f]))
    return tasks


def check_motion(data, raw, ids):
    """Replay only the necessary physical condition, never restore erased confidence."""
    rows = {row["id"]: row for row in data["tracks"]}
    for tid in ids:
        row = rows[tid]
        ident = row.get("identity") or {}
        blocked = sorted(set(ident.get("net_blocked_frames") or ()))
        number = ident.get("number") or ident.get("proposed_number")
        votes = {e["frame"] for e in ident.get("per_image") or ()
                 if number is not None and e.get("legible") and e.get("reading") == number}
        spans = row["raw_spans"]
        samples = []
        if len(spans) == 1:
            source, start, end = spans[0]
            samples = [dict(s, _fragment=source) for s in raw[str(source)]
                       if start <= s["frame"] <= end]
            if len(samples) != end - start + 1 or len(samples) != row["samples"]:
                raise ValueError(f"T{tid} sin cobertura del tramo original")
        yield dict(id=tid, tramos=len(spans), bloqueados=blocked, votos=sorted(votes),
                   solo_condicion_fisica=continuous_net_start(samples, blocked, votes, data["fps"]))


def replay(video, tasks):
    results = defaultdict(lambda: dict(bloqueados=[], conservados=[], sin_pose=[], sin_recorte=[]))
    cap = cv2.VideoCapture(str(video))
    try:
        first = min(tasks)
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, 3600 + first):
            raise ValueError("No se pudo abrir o posicionar el video")
        for f in range(first, max(tasks) + 1):
            if not cap.grab():
                raise ValueError(f"No se pudo leer el cuadro {f}")
            if f not in tasks:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError(f"No se pudo decodificar el cuadro {f}")
            for tid, numbers, sample in tasks[f]:
                out = results[tid]
                # The frames already passed harvest. Replay only the crop geometry.
                crop = extract_torso_variants(image, sample["bbox"], sample.get("pose"),
                                              min_crop_px=12, check_quality=False)
                if crop is None:
                    out["sin_recorte"].append(f)
                    continue
                if not crop.pose_used:
                    out["sin_pose"].append(f)
                key = "bloqueados" if net_over_print(crop.wide_bgr) else "conservados"
                out[key].append([f, numbers])
    finally:
        cap.release()
    return dict(results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--tracks", type=int, nargs="+", required=True)
    p.add_argument("--video", type=Path, help="Copia local del video preprocesado completo")
    p.add_argument("--solo-continuidad", action="store_true",
                   help="Solo comprueba movimiento y cuadros. No lee video ni confirma dorsales.")
    args = p.parse_args()
    if not re.fullmatch(r"clara-ids-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}", args.run):
        p.error("Nombre de ejecución inválido")
    try:
        project = os.getenv("PROJECT_ID") or subprocess.check_output(
            ["gcloud", "config", "get-value", "project"], text=True).strip()
        bucket = "gs://" + os.getenv("BUCKET", "clara-scouting-" + project)
        base = f"{bucket}/benchmarks/{args.run}"

        def read(name):
            return subprocess.check_output(["gcloud", "storage", "cat", f"{base}/{name}"])

        report = json.loads(read("benchmark.json"))
        payload = read("con_ocr/scouting_data.json")
        if (report["mode"] != "etapa3_ids" or report["intervalo_s"] != [60, 90]
                or report["clip_sha256"] != CLIP_SHA
                or report["scouting_sha256"] != hashlib.sha256(payload).hexdigest()):
            raise ValueError("El clip o el scouting no corresponden al benchmark de referencia")
        data = json.loads(payload)
        raw = json.loads(read("con_ocr/raw_tracks.json"))
        ids = sorted(set(args.tracks))
        if args.solo_continuidad:
            for result in check_motion(data, raw, ids):
                print(json.dumps(result, ensure_ascii=False))
            return
        tasks = plan(data, raw, ids)
        with tempfile.TemporaryDirectory() as tmp:
            video = args.video or Path(tmp) / "smoke.mp4"
            if not args.video:
                subprocess.run(["gcloud", "storage", "cp",
                                f"{bucket}/preproc/smoke_20261010_clara.mp4", str(video)],
                               check=True, stdout=sys.stderr)
            digest = hashlib.sha256()
            with video.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != SOURCE_SHA:
                raise ValueError("El video no coincide con el original revisado")
            for tid, result in sorted(replay(video, tasks).items()):
                print(json.dumps(dict(id=tid, **result), ensure_ascii=False))
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError, cv2.error) as exc:
        p.error(f"No se pudo verificar el caso ({exc})")


if __name__ == "__main__":
    main()
