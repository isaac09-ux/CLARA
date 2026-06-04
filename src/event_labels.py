#!/usr/bin/env python3
"""event_labels.py v0.1 — Bootstrap de labels para Precise Event Spotting.

CLARA detecta contactos del balón hoy con `touch_machine.py` (picos de
aceleración → jugadora más cercana). Es una heurística que (a) depende del recall
del balón y (b) no clasifica el TIPO de contacto. El upgrade real es un modelo de
spotting aprendido — E2E-Spot (simple, una GPU) → T-DEED (SOTA, 1º en SoccerNet
Ball Action Spotting 2024) — que marca el evento desde el video, independiente de
ver la pelota, y lo clasifica.

Pero entrenar necesita LABELS. Este post-procesador los **bootstrapea**: convierte
los `touches[]` que ya produce `touch_machine` en el formato de labels de
E2E-Spot y/o SoccerNet (el que consume T-DEED). Etiquetas DÉBILES para arrancar:
las revisas/corriges en un labeler y entrenas — el modelo entrenado luego supera
a la heurística que lo parió.

Plan completo: docs/event_spotting.md.

Pipeline previo (este script lee el JSON enriquecido):
    python touch_machine.py results/scouting_data.json     # -> *_enriched.json (touches[])
    python event_labels.py results/scouting_data_enriched.json --format both

Lógica pura, testeable sin el stack pesado.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

VERSION = "0.1"

DEFAULT_LABEL = "contact"   # clase honesta por defecto (la heurística no sabe más)
SERVE_LABEL = "serve"       # el 1er toque de cada rally SÍ se infiere razonable


# ─── Lógica pura ────────────────────────────────────────────────────────

def touches_to_events(touches, label_serves=True,
                      default_label=DEFAULT_LABEL, serve_label=SERVE_LABEL):
    """`touches[]` de touch_machine → eventos {frame, label, track_id}.

    Honesto a propósito: una sola clase `contact`, salvo el PRIMER toque de cada
    rally (`seq_in_rally == 0`), que se marca `serve` — lo único que la
    heurística puede inferir con confianza. Remate/colocada/bloqueo/recepción se
    dejan para que los etiquetes a mano sobre esta base (o los aprenda el modelo).
    """
    events = []
    for t in sorted(touches, key=lambda d: d["frame"]):
        if "frame" not in t:
            continue
        label = default_label
        if label_serves and t.get("seq_in_rally") == 0:
            label = serve_label
        events.append({
            "frame": int(t["frame"]),
            "label": label,
            "track_id": t.get("track_id"),
        })
    return events


def _meta(data):
    """fps y num_frames del JSON de CLARA (num_frames de duration_s×fps)."""
    fps = data.get("fps")
    if not fps:
        fps = 60.0
    num_frames = data.get("num_frames")
    if not num_frames and data.get("duration_s"):
        num_frames = int(round(float(data["duration_s"]) * float(fps)))
    return float(fps), int(num_frames or 0)


def to_e2espot(data, events, video_name=None):
    """Entrada de dataset para E2E-Spot (jhong93/spot).

    El archivo de labels de E2E-Spot es una LISTA de estas entradas (una por
    video); este devuelve una. width/height sólo se incluyen si el JSON los trae
    (CLARA no los guarda hoy) — E2E-Spot los usa para resize, complétalos si hace
    falta.
    """
    fps, num_frames = _meta(data)
    entry = {
        "video": video_name or data.get("video") or "video",
        "num_frames": num_frames,
        "num_events": len(events),
        "fps": round(fps, 3),
        "events": [
            {"frame": e["frame"], "label": e["label"],
             "comment": (f"track_{e['track_id']}"
                         if e.get("track_id") is not None else "")}
            for e in events
        ],
    }
    if data.get("width") and data.get("height"):
        entry["width"] = int(data["width"])
        entry["height"] = int(data["height"])
    return entry


def frame_to_gametime(frame, fps):
    """(gameTime 'half - MM:SS', position_ms str) al estilo SoccerNet."""
    total_s = frame / fps
    mm = int(total_s // 60)
    ss = int(total_s % 60)
    position_ms = str(int(round(frame / fps * 1000)))
    return f"1 - {mm:02d}:{ss:02d}", position_ms


def to_soccernet(data, events):
    """Labels-ball.json al estilo SoccerNet (lo que consume T-DEED).

    Un solo "tiempo" (1) porque un clip de CLARA no tiene mitades. `team` y
    `visibility` se rellenan con placeholders que el formato exige.
    """
    fps, _ = _meta(data)
    annotations = []
    for e in events:
        game_time, position = frame_to_gametime(e["frame"], fps)
        annotations.append({
            "gameTime": game_time,
            "label": e["label"],
            "position": position,
            "team": "not applicable",
            "visibility": "visible",
        })
    return {
        "UrlLocal": data.get("video") or "video",
        "annotations": annotations,
    }


def label_histogram(events):
    return dict(Counter(e["label"] for e in events))


# ─── Orquestación ────────────────────────────────────────────────────────

def run(scouting_path, out_format="both", out_path=None, label_serves=True):
    import device_utils
    device_utils.enable_utf8_stdout()
    scouting_path = Path(scouting_path)
    with open(scouting_path) as f:
        data = json.load(f)

    touches = data.get("touches")
    if not touches:
        raise ValueError(
            "El JSON no trae `touches`. Corre primero touch_machine.py sobre el "
            "scouting_data.json (genera *_enriched.json con touches[]).")

    events = touches_to_events(touches, label_serves=label_serves)
    hist = label_histogram(events)
    fps, num_frames = _meta(data)
    print(f"▸ toques → eventos: {len(events)}  ({num_frames} frames @ {fps:.1f}fps)")
    print(f"▸ clases: {hist}")
    if not label_serves:
        print("▸ (--no-serves: todo etiquetado como 'contact')")

    stem = scouting_path.stem.replace("_enriched", "")
    written = []

    def write(name, obj):
        p = (Path(out_path) if out_path and out_format != "both"
             else scouting_path.with_name(name))
        p.write_text(json.dumps(obj, indent=2))
        written.append(p)
        print(f"✓ {p}")

    if out_format in ("e2espot", "both"):
        # archivo de labels de E2E-Spot = LISTA de entradas por video
        write(f"{stem}_e2espot.json", [to_e2espot(data, events)])
    if out_format in ("soccernet", "both"):
        write(f"{stem}_soccernet_labels.json", to_soccernet(data, events))

    print("\n⚠ LABELS DÉBILES (bootstrap): nacidas de la heurística de "
          "touch_machine, que depende del recall del balón y solo separa "
          "serve/contact. Revísalas/corrígelas en un labeler antes de entrenar. "
          "Ver docs/event_spotting.md.")
    return written


def main():
    p = argparse.ArgumentParser(description=f"event_labels v{VERSION}")
    p.add_argument("scouting_json",
                   help="*_enriched.json de touch_machine (con touches[])")
    p.add_argument("--format", choices=["e2espot", "soccernet", "both"],
                   default="both", help="formato de labels de salida")
    p.add_argument("--out", default=None,
                   help="ruta de salida (sólo si --format no es 'both')")
    p.add_argument("--no-serves", action="store_true",
                   help="no inferir 'serve' del 1er toque del rally (todo 'contact')")
    args = p.parse_args()
    run(args.scouting_json, args.format, args.out, label_serves=not args.no_serves)


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()
    main()
