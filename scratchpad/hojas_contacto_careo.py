# -*- coding: utf-8 -*-
"""Hojas de contacto de lo que ve el examen por frames: los 8 jpg de cada
ventana en cuadricula 4x2, tal cual viajan al modelo."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(r"C:\Users\isaac\CLARA\out\scout_20260712_p1\frames_careo_grok")
DEST = Path(r"C:\Users\isaac\CLARA\scratchpad\hojas_contacto")
DEST.mkdir(exist_ok=True)

VENTANAS = ["control_f1422", "control_f8976", "control_f13488",
            "sonda_f9775"]

for wid in VENTANAS:
    d = BASE / wid
    imgs = [cv2.imread(str(p)) for p in sorted(d.glob("f*.jpg"))[:8]]
    if len(imgs) < 8 or any(i is None for i in imgs):
        print(f"{wid}: frames incompletos ({len(imgs)})")
        continue
    h = min(i.shape[0] for i in imgs)
    imgs = [cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h))
            for i in imgs]
    for n, i in enumerate(imgs):
        cv2.putText(i, f"f{n}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 0), 2)
    fila1 = np.hstack(imgs[:4])
    fila2 = np.hstack(imgs[4:8])
    hoja = np.vstack([fila1, fila2])
    cv2.putText(hoja, wid, (10, hoja.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
    salida = DEST / f"hoja_{wid}.jpg"
    cv2.imwrite(str(salida), hoja, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{wid}: {hoja.shape[1]}x{hoja.shape[0]} -> {salida.name}")
