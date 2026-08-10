# -*- coding: utf-8 -*-
"""recortar_bateria_real.py — re-corta las 22 ventanas de la batería desde
el VIDEO FUENTE a resolución real (2026-08-09).

Hallazgo que lo motiva (pregunta de Isaac "¿en qué resolución le mandaste
las imágenes?"): los clips de `clips_judge/` son **640×360**. O sea que el
"960 HD" (CAREO_SCALE=960) que llevamos meses mandando a TODO el establo es
un UPSCALE 1.5× de 640 — píxeles interpolados, cero información nueva.
Medido con detalle-por-píxel (gradiente medio):

    batería @960  (upscale de 640)     5.73
    batería @1920 (upscale ×3)         2.99   ← más píxeles, MENOS detalle
    pool nuevo @960 (de 1920 real)    12.07   ← 2× la información

Y la consecuencia dura: una jugadora mediana de p1 mide ~206 px en el
fuente 1920 → ~69 px reales en el clip de 640. El bracket de León dice
**≤73 px = régimen muerto**. Llevamos todo el examen operando ahí.

El experimento (tres brazos, pareado sobre las MISMAS 22 ventanas):
  A. frames_careo_v2       960 upscaleado de 640   (lo que siempre mandamos)
  B. frames_real960        960 desde el fuente     (mismos píxeles, 2× info)
  C. frames_real1920      1920 desde el fuente     (todo)
A vs B aísla INFORMACIÓN a píxeles constantes; B vs C aísla PÍXELES a
información constante. Sin los tres brazos no se puede saber si el techo
de 18-21/22 del establo es del modelo o del material.

CANDADO: se reproduce EXACTO el corte original (fps 59.988 del scouting,
clip de 3 s centrado en el frame, con el mismo clamp a 0) y se verifica
equivalencia contra los frames viejos — si el contenido no calza, el A/B
no sería pareado y no valdría nada.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path(r"C:\Users\isaac\CLARA")
BASE = RAIZ / "out/scout_20260712_p1"
FROZEN = RAIZ / "scratchpad/bateria_v3_congelada.json"
VIEJO = BASE / "frames_careo_v2"
N_FRAMES, DUR = 12, 3.0
sys.stdout.reconfigure(encoding="utf-8")


def detalle(a):
    return (np.abs(np.diff(a, axis=0)[:, :-1])
            + np.abs(np.diff(a, axis=1)[:-1, :])).mean()


def main():
    d = json.loads(FROZEN.read_text(encoding="utf-8"))
    fuente = RAIZ / d["video_path"]
    fps = d["params"]["fps"]
    assert fuente.exists(), f"falta el fuente: {fuente}"
    ventanas = [w for w in d["windows"]
                if isinstance(w.get("juez"), dict) and "error" not in w["juez"]]
    print(f"fuente: {fuente.name} · fps {fps} · {len(ventanas)} ventanas")

    for escala, dirname in ((960, "frames_real960"), (1920, "frames_real1920")):
        dest = BASE / dirname
        n = 0
        for w in ventanas:
            wid = w["window_id"]
            dst = dest / wid
            if len(sorted(dst.glob("f*.jpg"))) >= N_FRAMES:
                continue
            dst.mkdir(parents=True, exist_ok=True)
            # MISMO corte que el original: 3 s centrado en el frame, clamp a 0
            t0 = max(0.0, w["frame"] / fps - DUR / 2)
            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{t0:.4f}", "-i", str(fuente),
                 "-t", f"{DUR}", "-vf",
                 f"fps={N_FRAMES}/{DUR:g},scale={escala}:-2", "-q:v", "2",
                 "-frames:v", str(N_FRAMES), str(dst / "f%02d.jpg")],
                capture_output=True, check=True)
            n += 1
        print(f"  {dirname}: {n} ventanas nuevas")

    # --- test de equivalencia: ¿es el MISMO momento del partido?
    print("\nequivalencia contra los frames viejos (correlación del frame 06,"
          " todo a 960 gris):")
    malas = []
    for w in ventanas:
        wid = w["window_id"]
        a = np.asarray(Image.open(VIEJO / wid / "f06.jpg")
                       .convert("L").resize((480, 270)), dtype=float)
        b = np.asarray(Image.open(BASE / "frames_real960" / wid / "f06.jpg")
                       .convert("L").resize((480, 270)), dtype=float)
        r = np.corrcoef(a.ravel(), b.ravel())[0, 1]
        if r < 0.90:
            malas.append((wid, round(float(r), 3)))
    print(f"  ventanas con r<0.90: {len(malas)}" +
          (f" → {malas}" if malas else "  ✓ corte pareado"))

    print("\ndetalle por píxel (gradiente medio, control_f10 f06):")
    for dirname, lbl in ((VIEJO.name, "A  960 upscale de 640"),
                         ("frames_real960", "B  960 desde fuente"),
                         ("frames_real1920", "C 1920 desde fuente")):
        a = np.asarray(Image.open(BASE / dirname / "control_f10" / "f06.jpg")
                       .convert("L"), dtype=float)
        print(f"  {lbl:24s} {str(a.shape):14s} {detalle(a):6.2f}")


if __name__ == "__main__":
    main()
