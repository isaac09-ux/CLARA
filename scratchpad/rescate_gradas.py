# -*- coding: utf-8 -*-
"""
rescate_gradas.py — el "cómo sí" del video de mayo (1.1% de balón).

Tres brazos PAREADOS sobre los MISMOS frames, con el VballNet de HOY:
  A) original          -> ¿era el código viejo? (hipótesis Isaac-1)
  B) estabilizado      -> ¿era el temblor?      (hipótesis Isaac-2)
  C) estab + recorte   -> ¿era el encuadre?     (hipótesis Claude)

La estabilización quita la traslación global cuadro a cuadro por
correlación de fase (lo que la ablación probó letal: jitter ±8px ->
recall 4%). Reporta el temblor medido de cada segmento, así el
diagnóstico y la cura salen de la misma corrida.

Uso: rescate_gradas.py <video> [--crop x0,y0,x1,y1] [--segs 6]
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\isaac\CLARA\src")
from ball_vballnet import MODEL_H, MODEL_W, SEQ_LEN  # noqa: E402
import device_utils  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
MODELO = RAIZ / "VballNetV1_seq9_grayscale_148_h288_w512_fp16.onnx"
LARGO = 150
UMBRAL = 0.5
ESC_MEDIDA = 0.25

video = Path(sys.argv[1])
N_SEGS = int(sys.argv[sys.argv.index("--segs") + 1]) if "--segs" in sys.argv else 6

cap = cv2.VideoCapture(str(video))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
TOTAL = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
FPS = cap.get(cv2.CAP_PROP_FPS) or 30.0
print(f"{video.name}: {W}x{H} · {TOTAL} frames · {FPS:.0f}fps "
      f"({TOTAL/FPS/60:.0f} min)")

if "--crop" in sys.argv:
    x0, y0, x1, y1 = [int(v) for v in
                      sys.argv[sys.argv.index("--crop") + 1].split(",")]
else:
    x0, y0, x1, y1 = int(W * .25), int(H * .50), int(W * .75), H
print(f"recorte: ({x0},{y0})-({x1},{y1}) = {x1-x0}x{y1-y0}\n")

session = device_utils.make_ort_session(str(MODELO))
inp = session.get_inputs()[0].name
centro = SEQ_LEN // 2


def estabilizar(crudos):
    """Quita la traslación global respecto al primer frame."""
    ref = cv2.resize(cv2.cvtColor(crudos[0], cv2.COLOR_BGR2GRAY),
                     (0, 0), fx=ESC_MEDIDA, fy=ESC_MEDIDA).astype(np.float32)
    salida, despl = [crudos[0]], []
    for fr in crudos[1:]:
        g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (0, 0),
                       fx=ESC_MEDIDA, fy=ESC_MEDIDA).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(ref, g)
        dx, dy = dx / ESC_MEDIDA, dy / ESC_MEDIDA
        despl.append((dx ** 2 + dy ** 2) ** 0.5)
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        salida.append(cv2.warpAffine(fr, M, (W, H),
                                     borderMode=cv2.BORDER_REPLICATE))
    return salida, despl


def correr(frames, recortar):
    proc = []
    for fr in frames:
        img = fr[y0:y1, x0:x1] if recortar else fr
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        proc.append(cv2.resize(g, (MODEL_W, MODEL_H),
                               interpolation=cv2.INTER_AREA
                               ).astype(np.float32) / 255.0)
    hits = n = 0
    for i in range(len(proc) - SEQ_LEN + 1):
        t = np.stack(proc[i:i + SEQ_LEN], axis=0)[np.newaxis, ...]
        if session.run(None, {inp: t})[0][0, centro].max() >= UMBRAL:
            hits += 1
        n += 1
    return hits, n


tot = {"A original": [0, 0], "B estabilizado": [0, 0],
       "C estab+recorte": [0, 0]}
jitters = []
t0 = time.time()
for k in range(N_SEGS):
    a = int(TOTAL * (k + 1) / (N_SEGS + 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    crudos = []
    for _ in range(LARGO):
        ok, fr = cap.read()
        if not ok:
            break
        crudos.append(fr)
    if len(crudos) < SEQ_LEN + 4:
        continue
    estab, despl = estabilizar(crudos)
    med = float(np.median(despl)) if despl else 0.0
    p95 = float(np.percentile(despl, 95)) if despl else 0.0
    jitters.append((med, p95))
    for etiqueta, frames, rec in (("A original", crudos, False),
                                  ("B estabilizado", estab, False),
                                  ("C estab+recorte", estab, True)):
        h, n = correr(frames, rec)
        tot[etiqueta][0] += h
        tot[etiqueta][1] += n
    print(f"  seg {k+1}/{N_SEGS} (f{a}) · temblor med {med:.1f}px p95 "
          f"{p95:.1f}px · " +
          " · ".join(f"{e.split()[0]}:{tot[e][0]}/{tot[e][1]}"
                     for e in tot), flush=True)
cap.release()

print(f"\n=== RESCATE ({(time.time()-t0)/60:.0f} min) ===")
if jitters:
    m = np.median([j[0] for j in jitters])
    p = np.median([j[1] for j in jitters])
    print(f"TEMBLOR del video: mediana {m:.1f}px · p95 {p:.1f}px por frame")
    print("  (la ablación mató el recall con ±8px; cámara fija = 87%)\n")
base = None
for e, (h, n) in tot.items():
    r = h / max(n, 1)
    if base is None:
        base = r
    print(f"  {e:16s}: {h:4d}/{n:4d} = {r:6.1%}"
          + (f"   ({r-base:+.1%} vs original)" if r != base else "   <- base"))
