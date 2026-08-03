# -*- coding: utf-8 -*-
"""Dibuja el polígono de cancha de cada cal sobre un frame real del
segmento correspondiente. Ojo propio antes de tocar nada."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
VID = RAIZ / "data" / "videos"
DEST = RAIZ / "scratchpad" / "cal_hormigas"
DEST.mkdir(exist_ok=True)
BASE = "20260721_kioto_vs_hormigas_RAW_{}_kioto-vs-hormigas_estab.mp4"
SEGS = (("segA", "scout_20260721_h_segA", 0),
        ("segB", "scout_20260721_h_segB", 0),
        ("segC", "scout_20260721_h_segC", 63),
        ("segE", "scout_20260721_h_segE", 28))

for seg, out, tracks in SEGS:
    cal = json.loads((RAIZ / "out" / out / "cal_mira.json")
                     .read_text(encoding="utf-8"))
    ruta = VID / BASE.format(seg)
    if not ruta.exists():
        print(f"{seg}: falta video"); continue
    cap = cv2.VideoCapture(str(ruta))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 3)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        print(f"{seg}: no pude leer frame"); continue

    pc = np.array(cal["pixel_corners"], dtype=np.int32)
    viz = fr.copy()
    cv2.polylines(viz, [pc], True, (0, 255, 255), 4)
    for i, (px, py) in enumerate(pc):
        cv2.circle(viz, (int(px), int(py)), 12, (0, 128, 255), -1)
        cv2.putText(viz, str(i), (int(px) + 16, int(py)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 128, 255), 3)
    mp = cal.get("marked_points") or []
    for p in mp:
        q = p.get("pixel") if isinstance(p, dict) else p
        if q and len(q) >= 2:
            cv2.circle(viz, (int(q[0]), int(q[1])), 8, (0, 255, 0), -1)
    estado = "FUNCIONO" if tracks else "CERO TRACKS"
    cv2.putText(viz, f"{seg}  {estado} ({tracks} tracks)", (20, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                (0, 255, 0) if tracks else (0, 0, 255), 3)
    salida = DEST / f"cal_{seg}.jpg"
    h, w = viz.shape[:2]
    cv2.imwrite(str(salida), cv2.resize(viz, (1100, int(h * 1100 / w))),
                [cv2.IMWRITE_JPEG_QUALITY, 86])
    print(f"{seg}: {salida.name} · esquinas {pc.tolist()}")
