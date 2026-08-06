# -*- coding: utf-8 -*-
"""
respuesta_correlacion.py — ¿la confianza de phaseCorrelate distingue
movimiento real de ruido de estimación?

El barrido de zona muerta mostró que el valor y el daño del deshake
vienen ambos de correcciones de ±1 px: en material movido son señal, en
material estable son ruido. La magnitud no los separa. phaseCorrelate
devuelve un segundo valor (nitidez del pico) que hasta ahora se
descartaba — si separa, es el discriminador que falta.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\isaac\CLARA\src")
sys.stdout.reconfigure(encoding="utf-8")
from ball_vballnet import MODEL_H, MODEL_W, SEQ_LEN, _a_entrada  # noqa

TMP = Path(r"C:\Users\isaac\CLARA\scratchpad\deshake_tmp")
centro = SEQ_LEN // 2


def perfilar(ruta, etiqueta, n=200):
    cap = cv2.VideoCapture(str(ruta))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    procs = []
    while len(procs) < n:
        ok, fr = cap.read()
        if not ok:
            break
        procs.append(_a_entrada(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)))
    cap.release()
    esc = W / MODEL_W
    resp, mag = [], []
    for w0 in range(0, len(procs) - SEQ_LEN, 3):
        ancla = procs[w0 + centro]
        for i in range(SEQ_LEN):
            if i == centro:
                continue
            (dx, dy), r = cv2.phaseCorrelate(ancla, procs[w0 + i])
            resp.append(r)
            mag.append(((dx * esc) ** 2 + (dy * esc) ** 2) ** 0.5)
    resp, mag = np.array(resp), np.array(mag)
    print(f"{etiqueta:<10} n={len(resp)}")
    print(f"  respuesta : p05 {np.percentile(resp,5):.4f} · "
          f"mediana {np.median(resp):.4f} · p95 {np.percentile(resp,95):.4f}")
    print(f"  magnitud  : mediana {np.median(mag):5.2f}px · "
          f"p95 {np.percentile(mag,95):5.2f}px")
    # de las correcciones que redondean a >=1 px (las que actúan),
    # ¿cómo se reparte la respuesta?
    act = resp[np.round(mag) >= 1]
    if len(act):
        print(f"  de las que ACTÚAN ({len(act)}/{len(resp)} = "
              f"{len(act)/len(resp):.0%}): respuesta mediana "
              f"{np.median(act):.4f}")
    return resp, mag


print("¿separa la respuesta el movimiento real del ruido?\n")
r_est, m_est = perfilar(TMP / "limpio.mp4", "ESTABLE")
print()
r_mov, m_mov = perfilar(TMP / "movido_real.mp4", "MOVIDO")

print("\n=== ¿hay umbral que deje pasar el movido y frene el estable? ===")
a_est = r_est[np.round(m_est) >= 1]
a_mov = r_mov[np.round(m_mov) >= 1]
print(f"{'umbral':>8}{'pasa estable':>15}{'pasa movido':>14}")
for u in (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
    pe = (a_est > u).mean() if len(a_est) else 0
    pm = (a_mov > u).mean() if len(a_mov) else 0
    print(f"{u:>8.2f}{pe:>14.0%}{pm:>14.0%}")
print("\nQueremos 'pasa estable' bajo y 'pasa movido' alto. Si bajan "
      "juntos, la respuesta NO separa\ny el compromiso hay que aceptarlo "
      "tal cual.")
