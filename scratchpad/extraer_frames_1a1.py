# -*- coding: utf-8 -*-
"""Frames 1:1 para el examen de bases (doctrina de Isaac: cercano a la
resolución original). Los clips del juez nacieron a 640x360 — aquí se
extrae directo del VIDEO FUENTE de p1 (1920x1080@60): 8 frames en 3s
centrados en el frame de cada ventana de la batería congelada."""
import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
FUENTE = RAIZ / "data" / "videos" / \
    "20260712_p1_kioto-izq_ensalada-der_clara.mp4"
BATERIA = RAIZ / "scratchpad" / "bateria_v3_congelada.json"
DESTINO = RAIZ / "out" / "scout_20260712_p1" / "frames_careo_1a1"
FPS_FUENTE = 60.0

b = json.loads(BATERIA.read_text(encoding="utf-8"))
for w in b["windows"]:
    wid = w["window_id"]
    d = DESTINO / wid
    d.mkdir(parents=True, exist_ok=True)
    if len(list(d.glob("f*.jpg"))) >= 8:
        print(f"{wid}: ya listo")
        continue
    inicio = max(0.0, w["frame"] / FPS_FUENTE - 1.5)
    r = subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{inicio:.3f}", "-i", str(FUENTE),
         "-t", "3", "-vf", "fps=8/3", "-q:v", "2",
         str(d / "f%02d.jpg")],
        capture_output=True)
    n = len(list(d.glob("f*.jpg")))
    print(f"{wid}: {n} frames" + ("" if n >= 8 else "  ¡INCOMPLETO!"))
print("extracción 1:1 terminada")
