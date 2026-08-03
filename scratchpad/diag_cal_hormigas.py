# -*- coding: utf-8 -*-
"""Salud del polígono de cancha por segmento de Hormigas: por qué segA
y segB dieron 0 tracks y segC/segE sí funcionaron."""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
SEGS = (("segA", "scout_20260721_h_segA"), ("segB", "scout_20260721_h_segB"),
        ("segC", "scout_20260721_h_segC"), ("segE", "scout_20260721_h_segE"))

for seg, out in SEGS:
    p = RAIZ / "out" / out / "cal_mira.json"
    c = json.loads(p.read_text(encoding="utf-8"))
    fs = c.get("frame_shape")
    H, W = (fs[0], fs[1]) if fs else (1080, 1920)
    pc = np.array(c["pixel_corners"], dtype=float)
    x, y = pc[:, 0], pc[:, 1]
    cruz = np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))
    area = 0.5 * abs(cruz)
    dentro = int(((x >= 0) & (x <= W) & (y >= 0) & (y <= H)).sum())
    print(f"{seg}: frame {W}x{H} · esquinas dentro {dentro}/4 · "
          f"área {area/(W*H):.0%} del cuadro · "
          f"{'horaria' if cruz > 0 else 'antihoraria'}")
    print(f"     horizonte_y={c.get('court_horizon_y')} "
          f"half_court={c.get('half_court')} "
          f"marcados={len(c.get('marked_points') or [])}")
    hm = c.get("homography_matrix")
    if hm:
        Hm = np.array(hm, dtype=float)
        # proyecta las 4 esquinas de cancha (0,0)-(9,18) a píxeles
        esq = np.array([[0, 0, 1], [9, 0, 1], [9, 18, 1], [0, 18, 1]],
                       dtype=float).T
        proy = Hm @ esq
        proy = (proy[:2] / proy[2]).T
        print("     cancha->píxel:",
              [[int(v) for v in pt] for pt in proy])
