# -*- coding: utf-8 -*-
"""¿En qué dirección y unidades vive homography_matrix? Se prueba con
las marcas humanas, que son la verdad (pixel <-> court_px)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")


def aplica(M, p):
    v = M @ np.array([p[0], p[1], 1.0])
    return v[:2] / v[2] if abs(v[2]) > 1e-9 else np.array([np.nan, np.nan])


for out in ("scout_20260712_p1", "scout_20260721_h_segC"):
    p = RAIZ / "out" / out / "cal_mira.json"
    if not p.exists():
        continue
    c = json.loads(p.read_text(encoding="utf-8"))
    H = np.array(c["homography_matrix"], dtype=float)
    mp = c.get("marked_points") or []
    print(f"\n=== {out} ({len(mp)} marcas) ===")
    print(f"  court_size_m: {c.get('court_size_m')}")
    if mp:
        cx = [m["court_px"][0] for m in mp]
        cy = [m["court_px"][1] for m in mp]
        print(f"  rango court_px: x {min(cx)}-{max(cx)} · y {min(cy)}-{max(cy)}")
    err_dir, err_inv = [], []
    Hi = np.linalg.inv(H)
    for m in mp[:6]:
        px = np.array(m["pixel"], dtype=float)
        cp = np.array(m["court_px"], dtype=float)
        err_dir.append(np.linalg.norm(aplica(H, px) - cp))     # H: px->court
        err_inv.append(np.linalg.norm(aplica(Hi, px) - cp))    # H^-1: px->court
    print(f"  error con H (px->court)   : {np.nanmedian(err_dir):8.1f} unidades")
    print(f"  error con H^-1 (px->court): {np.nanmedian(err_inv):8.1f} unidades")
    buena = H if np.nanmedian(err_dir) < np.nanmedian(err_inv) else Hi
    etiqueta = "H" if buena is H else "H^-1"
    print(f"  => la que mapea píxel->cancha es {etiqueta}")
    # escala vertical en el centro del cuadro
    fs = c.get("frame_shape") or [1080, 1920]
    x0, y0 = fs[1] / 2, fs[0] * 0.6
    a, b = aplica(buena, (x0, y0)), aplica(buena, (x0, y0 + 1))
    d = float(np.linalg.norm(b - a))
    # unidades: si court_px llega a 360x720 para 9x18 m => 40 u/m
    print(f"  1 píxel = {d:.2f} unidades de cancha "
          f"= {d/40*100:.2f} cm  (si 40 u/m)")
