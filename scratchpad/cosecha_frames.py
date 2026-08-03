# -*- coding: utf-8 -*-
"""
cosecha_frames.py — Fase 1b del plan Gemma: cosecha de frame-packs.

v2 (2026-07-30, corrección de geometría): 12 frames en ±1.5s a 640px —
la MISMA geometría temporal del careo donde el maestro acredita 18/22.
La v1 (4 frames ±0.25s) quedó DEBAJO del umbral perceptual: el pico de
trayectoria trae rezago vs el contacto visual y 0.5s no lo absorbe
(play-rate 10% vs el ~47% esperado; validado con ojo propio).
Reanudable (salta packs v2 completos = tienen f11.jpg).

Uso: cosecha_frames.py [nombre_video.mp4]   (sin arg: todos los de disco)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

sys.stdout.reconfigure(encoding="utf-8")
import os
RAIZ = Path(r"C:\Users\isaac\CLARA")
# override por env (2026-08-03): la cosecha de rescate usa su propio
# manifiesto y su propia carpeta, para no mezclarse con el corpus
# congelado de la ola.
MANIFIESTO = Path(os.environ.get(
    "COSECHA_MANIFIESTO", RAIZ / "scratchpad" / "manifiesto_ventanas.jsonl"))
VIDEOS = RAIZ / "data" / "videos"
DESTINO = Path(os.environ.get(
    "COSECHA_DESTINO", RAIZ / "dataset_gemma" / "frames"))
DESTINO.mkdir(parents=True, exist_ok=True)

filas = [json.loads(x) for x in
         MANIFIESTO.read_text(encoding="utf-8").splitlines() if x.strip()]
por_video = defaultdict(list)
for f in filas:
    if f.get("video"):
        por_video[f["video"]].append(f)

solo = sys.argv[1] if len(sys.argv) > 1 else None
total_hechos = total_saltados = 0
for video, vents in sorted(por_video.items(), key=lambda kv: -len(kv[1])):
    if solo and video != solo:
        continue
    ruta = VIDEOS / video
    if not ruta.exists():
        continue
    pend = []
    for w in vents:
        d = DESTINO / w["id"].replace(":", "_")
        if (d / "f11.jpg").exists():          # pack v2 completo
            total_saltados += 1
        else:
            pend.append(w)
    if not pend:
        continue
    print(f"{video}: {len(pend)} packs por cosechar "
          f"({len(vents) - len(pend)} ya hechos)", flush=True)
    cap = cv2.VideoCapture(str(ruta))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # v2: 12 frames equiespaciados en ±1.5s (geometría del careo 18/22)
    offsets = [-1.5 + i * (3.0 / 11) for i in range(12)]
    # orden por frame => seek casi secuencial
    for w in sorted(pend, key=lambda x: x["frame"]):
        d = DESTINO / w["id"].replace(":", "_")
        # limpiar pack v1 (4 frames angostos) si existe
        if d.exists():
            for viejo in d.glob("f*.jpg"):
                viejo.unlink()
        d.mkdir(parents=True, exist_ok=True)
        ok_pack = True
        for i, dt in enumerate(offsets):
            fr_idx = max(0, int(w["frame"] + dt * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr_idx)
            ok, fr = cap.read()
            if not ok:
                ok_pack = False
                break
            h, wd = fr.shape[:2]
            esc = 640.0 / wd
            fr = cv2.resize(fr, (640, int(h * esc)))
            cv2.imwrite(str(d / f"f{i}.jpg"), fr,
                        [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok_pack:
            total_hechos += 1
            if total_hechos % 250 == 0:
                print(f"  [cosecha] {total_hechos} packs", flush=True)
    cap.release()
print(f"COSECHA: {total_hechos} nuevos, {total_saltados} ya existían",
      flush=True)
