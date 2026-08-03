# -*- coding: utf-8 -*-
"""
censo_cadaveres.py — ¿qué runs viejos fueron declarados fracaso por
código viejo y merecen re-medición? (lección 2026-08-02: el video de
mayo pasó de 1.1% a 67.5% de detección de balón solo con el VballNet
de hoy — el material nunca estuvo roto).

Marca sospechosos por: detección de balón baja, cero tracks, muchos
rechazos fg_outside_roi (síntoma de calibración vieja), quality_score 0.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")

filas = []
for sc in sorted((RAIZ / "out").glob("*/scouting_data.json")):
    try:
        d = json.loads(sc.read_text(encoding="utf-8"))
    except Exception as e:
        filas.append((sc.parent.name, None, f"ILEGIBLE {type(e).__name__}"))
        continue
    rej = d.get("rejected_detections") or {}
    filas.append((sc.parent.name, {
        "video": (d.get("video") or "?"),
        "min": d.get("duration_min") or 0,
        "balon": d.get("ball_detection_rate") or 0,
        "tracks": d.get("filtered_tracks") or 0,
        "q": d.get("quality_score") or 0,
        "fuera_roi": rej.get("fg_outside_roi", 0),
        "mtime": sc.stat().st_mtime,
    }, None))

print(f"{'out':34s} {'min':>5s} {'balón':>7s} {'trk':>4s} {'Q':>4s} "
      f"{'fuera_roi':>10s}  veredicto")
print("-" * 92)
sospechosos = []
for nombre, d, err in sorted(filas, key=lambda t: (t[1] or {}).get("balon", 9)):
    if err:
        print(f"{nombre:34s} {err}")
        continue
    marcas = []
    if d["balon"] < 0.30:
        marcas.append("BALÓN BAJO")
    if d["tracks"] == 0:
        marcas.append("CERO TRACKS")
    if d["fuera_roi"] > 50000:
        marcas.append("CAL VIEJA")
    if d["q"] == 0:
        marcas.append("Q=0")
    ver = " · ".join(marcas) if marcas else "ok"
    if marcas:
        sospechosos.append((nombre, d, marcas))
    print(f"{nombre:34s} {d['min']:5.0f} {d['balon']:6.1%} {d['tracks']:4d} "
          f"{d['q']:4.0f} {d['fuera_roi']:10d}  {ver}")

print(f"\n=== SOSPECHOSOS: {len(sospechosos)} de {len(filas)} ===")
for nombre, d, marcas in sospechosos:
    v = Path(d["video"]).name if d["video"] != "?" else "?"
    existe = (RAIZ / "data" / "videos" / v).exists()
    print(f"  {nombre:32s} {d['min']:4.0f} min · video "
          f"{'EN DISCO' if existe else 'FALTA'} ({v[:38]})")
