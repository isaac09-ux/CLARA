# -*- coding: utf-8 -*-
"""
ab_encuadre_gradas.py — ¿el 1.1% de detección de balón en vista-gradas
es culpa del ENCUADRE? (hipótesis 2026-08-02, tras ver que la cancha
ocupa ~1/3 del cuadro en 20260529_195308.mp4).

A/B PAREADO sobre los MISMOS frames: VballNet con el cuadro completo
(reescalado a 512x288 como siempre) vs con un RECORTE a la zona de
cancha (mismo destino 512x288 ⇒ el balón ocupa más píxeles del input).

Uso: ab_encuadre_gradas.py <video.mp4> [--crop x0,y0,x1,y1] [--segs 6]
Sin --crop usa un recorte por defecto (mitad inferior, 80% central) y
lo IMPRIME para que Isaac lo valide con la muestra visual.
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
LARGO = 120          # frames por segmento (~2-4 s)
UMBRAL = 0.5

video = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if video is None or not video.exists():
    sys.exit("uso: ab_encuadre_gradas.py <ruta al video>")
N_SEGS = int(sys.argv[sys.argv.index("--segs") + 1]) if "--segs" in sys.argv else 6

cap = cv2.VideoCapture(str(video))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
TOTAL = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
FPS = cap.get(cv2.CAP_PROP_FPS) or 30.0
print(f"{video.name}: {W}x{H}, {TOTAL} frames, {FPS:.0f} fps "
      f"({TOTAL/FPS/60:.0f} min)")

if "--crop" in sys.argv:
    x0, y0, x1, y1 = [int(v) for v in
                      sys.argv[sys.argv.index("--crop") + 1].split(",")]
else:
    x0, y0, x1, y1 = int(W * .10), int(H * .45), int(W * .90), H
print(f"RECORTE: ({x0},{y0})-({x1},{y1})  "
      f"= {x1-x0}x{y1-y0} px ({(x1-x0)*(y1-y0)/(W*H):.0%} del cuadro)")

# muestra visual del recorte para que Isaac lo valide
cap.set(cv2.CAP_PROP_POS_FRAMES, TOTAL // 3)
ok, fr = cap.read()
if ok:
    viz = fr.copy()
    cv2.rectangle(viz, (x0, y0), (x1, y1), (0, 255, 255), 4)
    dst = RAIZ / "scratchpad" / "muestras_vista" / f"crop_{video.stem[:20]}.jpg"
    dst.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(cv2.resize(viz, (1100, int(H * 1100 / W))) is not None
                    and str(dst) or str(dst)),
                cv2.resize(viz, (1100, int(H * 1100 / W))),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"muestra del recorte: {dst.name}")

session = device_utils.make_ort_session(str(MODELO))
inp = session.get_inputs()[0].name
centro = SEQ_LEN // 2


def correr(crudos, recortar):
    proc = []
    for fr in crudos:
        img = fr[y0:y1, x0:x1] if recortar else fr
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        proc.append(cv2.resize(g, (MODEL_W, MODEL_H),
                               interpolation=cv2.INTER_AREA
                               ).astype(np.float32) / 255.0)
    n = hits = 0
    picos = []
    for i in range(len(proc) - SEQ_LEN + 1):
        t = np.stack(proc[i:i + SEQ_LEN], axis=0)[np.newaxis, ...]
        hm = session.run(None, {inp: t})[0][0, centro]
        n += 1
        if hm.max() >= UMBRAL:
            hits += 1
            picos.append(float(hm.max()))
    return hits, n, (sum(picos) / len(picos) if picos else 0.0)


inicios = [int(TOTAL * (k + 1) / (N_SEGS + 1)) for k in range(N_SEGS)]
tot = {"completo": [0, 0, []], "recorte": [0, 0, []]}
t0 = time.time()
for k, a in enumerate(inicios, 1):
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    crudos = []
    for _ in range(LARGO):
        ok, fr = cap.read()
        if not ok:
            break
        crudos.append(fr)
    if len(crudos) < SEQ_LEN + 4:
        continue
    for modo, recortar in (("completo", False), ("recorte", True)):
        h, n, p = correr(crudos, recortar)
        tot[modo][0] += h
        tot[modo][1] += n
        if p:
            tot[modo][2].append(p)
    print(f"  seg {k}/{N_SEGS} (f{a}): "
          f"completo {tot['completo'][0]}/{tot['completo'][1]} · "
          f"recorte {tot['recorte'][0]}/{tot['recorte'][1]}", flush=True)
cap.release()

print(f"\n=== A/B DE ENCUADRE ({(time.time()-t0)/60:.0f} min) ===")
for modo in ("completo", "recorte"):
    h, n, ps = tot[modo]
    conf = sum(ps) / len(ps) if ps else 0
    print(f"  {modo:9s}: {h}/{n} = {h/max(n,1):.1%} de detección "
          f"· confianza media {conf:.2f}")
base = tot["completo"][0] / max(tot["completo"][1], 1)
crop = tot["recorte"][0] / max(tot["recorte"][1], 1)
print(f"\n  DELTA: {crop-base:+.1%} "
      f"({'ENCUADRE CONFIRMADO' if crop > base + 0.10 else 'el encuadre NO explica el fallo'})")
