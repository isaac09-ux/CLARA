# -*- coding: utf-8 -*-
"""Frames pre-redimensionados a 1056x576 (divisible entre 48, ~608K px =
exacto al budget default 280 de Gemma 4). Receta de la investigación de
Isaac 2026-07-31: mejor NUESTRO resize de calidad que el doble-resize del
servidor. Fuente: video 1080p de p1, 8 frames en 3s por ventana."""
import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
FUENTE = RAIZ / "data" / "videos" / \
    "20260712_p1_kioto-izq_ensalada-der_clara.mp4"
BATERIA = RAIZ / "scratchpad" / "bateria_v3_congelada.json"
DESTINO = RAIZ / "out" / "scout_20260712_p1" / "frames_careo_1056"
FPS_FUENTE = 60.0

b = json.loads(BATERIA.read_text(encoding="utf-8"))
for w in b["windows"]:
    wid = w["window_id"]
    d = DESTINO / wid
    d.mkdir(parents=True, exist_ok=True)
    if len(list(d.glob("f*.jpg"))) >= 8:
        continue
    inicio = max(0.0, w["frame"] / FPS_FUENTE - 1.5)
    subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{inicio:.3f}", "-i", str(FUENTE),
         "-t", "3", "-vf",
         "fps=8/3,scale=1056:576:flags=lanczos", "-q:v", "2",
         str(d / "f%02d.jpg")],
        capture_output=True)
    n = len(list(d.glob("f*.jpg")))
    print(f"{wid}: {n}" + ("" if n >= 8 else " ¡INCOMPLETO!"), flush=True)
print("extracción 1056x576 terminada")
