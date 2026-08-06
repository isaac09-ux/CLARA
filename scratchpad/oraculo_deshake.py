# -*- coding: utf-8 -*-
"""
oraculo_deshake.py — ¿el estimador de desplazamiento acierta?

Antes de concluir nada del deshake hay que probar que el estimador
funciona. El movimiento del video sintético lo inventamos nosotros, así
que la respuesta correcta se conoce al píxel: si la correlación de fase
la recupera, el problema está en otro lado; si no, el "hallazgo" sería
un bug disfrazado.

Mide, para cada ventana de 9 frames:
  residual = |desplazamiento_estimado - desplazamiento_verdadero|
en píxeles del frame original.

Uso: oraculo_deshake.py   (usa el clip que dejó ab_deshake.py)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\isaac\CLARA\src")
sys.stdout.reconfigure(encoding="utf-8")
from ball_vballnet import (MODEL_H, MODEL_W, SEQ_LEN, _a_entrada,  # noqa
                           _desplazamiento)
sys.path.insert(0, r"C:\Users\isaac\CLARA\scratchpad")
from ab_deshake import perfil_movimiento  # noqa: E402

TMP = Path(r"C:\Users\isaac\CLARA\scratchpad\deshake_tmp")
N = 200
NIVEL = "real"

off = perfil_movimiento(N, NIVEL)
cap = cv2.VideoCapture(str(TMP / f"movido_{NIVEL}.mp4"))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
ex, ey = W / MODEL_W, H / MODEL_H
print(f"video movido: {W}x{H} · escala a modelo: {ex:.2f}x")

procs = []
while True:
    ok, fr = cap.read()
    if not ok:
        break
    procs.append(_a_entrada(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)))
cap.release()
print(f"frames leídos: {len(procs)}")

centro = SEQ_LEN // 2
res, verd, est = [], [], []
for w0 in range(0, len(procs) - SEQ_LEN, 7):
    ancla = procs[w0 + centro]
    for i in range(SEQ_LEN):
        if i == centro:
            continue
        dx, dy = _desplazamiento(ancla, procs[w0 + i])
        # lo que el código aplica para devolver el frame i al central
        px, py = -dx * ex, -dy * ey
        # la verdad: el frame i lleva off[i], el central off[centro]
        vx = off[w0 + centro, 0] - off[w0 + i, 0]
        vy = off[w0 + centro, 1] - off[w0 + i, 1]
        res.append(((px - vx) ** 2 + (py - vy) ** 2) ** 0.5)
        verd.append((vx ** 2 + vy ** 2) ** 0.5)
        est.append((px ** 2 + py ** 2) ** 0.5)

res, verd, est = np.array(res), np.array(verd), np.array(est)
print(f"\npares evaluados: {len(res)}")
print(f"desplazamiento VERDADERO  : mediana {np.median(verd):6.2f}px · "
      f"p95 {np.percentile(verd, 95):6.2f}px · max {verd.max():6.1f}px")
print(f"desplazamiento ESTIMADO   : mediana {np.median(est):6.2f}px · "
      f"p95 {np.percentile(est, 95):6.2f}px · max {est.max():6.1f}px")
print(f"RESIDUAL |est - verdad|   : mediana {np.median(res):6.2f}px · "
      f"p95 {np.percentile(res, 95):6.2f}px · max {res.max():6.1f}px")
print(f"  residual < 2px en {(res < 2).mean():.0%} de los pares")
print(f"  residual > 8px en {(res > 8).mean():.0%}  "
      f"(8px fue el jitter que mató el recall en F0.1)")

if np.median(res) < 2:
    print("\n=> el estimador ACIERTA. Si el deshake no ayuda, la causa "
          "no es medir mal el movimiento.")
else:
    print("\n=> el estimador FALLA. Cualquier conclusión sobre el deshake "
          "sería un bug disfrazado de hallazgo.")
