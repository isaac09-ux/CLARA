# -*- coding: utf-8 -*-
"""Saca un frame de muestra por cada VISTA del manifiesto, para que
Isaac confirme la clasificación con ojo propio."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
DEST = RAIZ / "scratchpad" / "muestras_vista"
DEST.mkdir(exist_ok=True)

por_vista = defaultdict(list)
for x in open(RAIZ / "scratchpad" / "manifiesto_ventanas.jsonl",
              encoding="utf-8"):
    if x.strip():
        m = json.loads(x)
        if m.get("video"):
            por_vista[m.get("vista", "?")].append(m)

for vista, items in sorted(por_vista.items()):
    vistos = set()
    for m in items:
        v = m["video"]
        if v in vistos:
            continue
        ruta = RAIZ / "data" / "videos" / v
        if not ruta.exists():
            continue
        vistos.add(v)
        cap = cv2.VideoCapture(str(ruta))
        cap.set(cv2.CAP_PROP_POS_FRAMES, m["frame"])
        ok, fr = cap.read()
        cap.release()
        if not ok:
            continue
        h, w = fr.shape[:2]
        esc = 900.0 / w
        fr = cv2.resize(fr, (900, int(h * esc)))
        cv2.putText(fr, f"{vista}", (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(fr, v[:40], (12, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        salida = DEST / f"{vista}__{v[:24].replace('.mp4','')}.jpg"
        cv2.imwrite(str(salida), fr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{vista}: {salida.name}")
        if len(vistos) >= 2:
            break
