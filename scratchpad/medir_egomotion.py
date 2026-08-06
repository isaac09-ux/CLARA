# -*- coding: utf-8 -*-
"""
medir_egomotion.py — ¿cuánto tiembla la cámara? (hipótesis de Isaac
2026-08-02: el 1.1% de balón del video de mayo sería temblor, no
encuadre — la ablación midió 87% estable vs 4% con jitter ±8px).

Mide el desplazamiento global entre frames consecutivos por correlación
de fase sobre el gris reducido. Devuelve mediana y p95 en píxeles de
frame original. Referencia de la ablación: el jitter que mató el recall
era ±8 px por frame.

Uso: medir_egomotion.py <video1> [video2 ...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
N_SEGS = 6
LARGO = 90          # frames por segmento
ESCALA = 0.25       # reduce para acelerar (y se corrige al reportar)


def medir(ruta):
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        return None
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    desplaz = []
    for k in range(N_SEGS):
        cap.set(cv2.CAP_PROP_POS_FRAMES,
                int(total * (k + 1) / (N_SEGS + 1)))
        prev = None
        for _ in range(LARGO):
            ok, fr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (0, 0), fx=ESCALA, fy=ESCALA).astype(np.float32)
            # Hay videos que cambian de resolución a media reproducción
            # (nac_183WwxRkPW): comparar tamaños distintos revienta
            # phaseCorrelate. Se salta el par y se reancla.
            if prev is not None and prev.shape == g.shape:
                (dx, dy), _ = cv2.phaseCorrelate(prev, g)
                desplaz.append(((dx ** 2 + dy ** 2) ** 0.5) / ESCALA)
            prev = g
    cap.release()
    if not desplaz:
        return None
    d = np.array(desplaz)
    return {"w": W, "h": H, "fps": fps, "min": total / fps / 60,
            "n": len(d), "mediana": float(np.median(d)),
            "p95": float(np.percentile(d, 95)),
            "max": float(d.max()),
            "pct_sobre_3px": float((d > 3).mean())}


print(f"{'video':42s} {'mediana':>8s} {'p95':>7s} {'max':>7s} {'>3px':>6s}")
print("-" * 76)
for arg in sys.argv[1:]:
    r = medir(Path(arg))
    if r is None:
        print(f"{Path(arg).name[:42]:42s}  no se pudo leer")
        continue
    print(f"{Path(arg).name[:42]:42s} {r['mediana']:7.2f}p {r['p95']:6.2f}p "
          f"{r['max']:6.1f}p {r['pct_sobre_3px']:5.0%}")
print("\nreferencia ablación: jitter de ±8 px por frame -> recall 4%")
print("                     cámara fija            -> recall 87%")
