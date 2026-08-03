# -*- coding: utf-8 -*-
"""
auditar_cosecha.py — ¿la cal permisiva trajo balón de la CANCHA VECINA?

Al quitar el polígono, el detector puede engancharse a balones de otras
canchas (el gimnasio del nacional tiene decenas). Esta auditoría compara
la distribución ESPACIAL del ball_track del run cosechado contra un run
con cal buena del MISMO partido (segC/segE), donde el polígono sí filtró.

Si el rescatado ocupa mucha más área o vive en zonas donde el bueno
nunca estuvo, hay contaminación.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")


def traza(out):
    p = RAIZ / "out" / out / "scouting_data.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    pts = np.array([[b["img_x"], b["img_y"]]
                    for b in (d.get("ball_track") or [])
                    if not b.get("is_interpolated")
                    and b.get("img_x") is not None])
    return pts, d.get("duration_min") or 0


print(f"{'run':26s} {'n':>7s} {'x p5-p95':>16s} {'y p5-p95':>16s} {'area':>7s}")
print("-" * 78)
for out in ("cosecha_h_segA", "cosecha_h_segB",
            "scout_20260721_h_segC", "scout_20260721_h_segE"):
    r = traza(out)
    if r is None or len(r[0]) == 0:
        print(f"{out:26s}  sin traza")
        continue
    pts, mins = r
    x5, x95 = np.percentile(pts[:, 0], [5, 95])
    y5, y95 = np.percentile(pts[:, 1], [5, 95])
    area = (x95 - x5) * (y95 - y5) / (1920 * 1080)
    print(f"{out:26s} {len(pts):7d} {x5:6.0f}-{x95:<6.0f}   "
          f"{y5:6.0f}-{y95:<6.0f}   {area:6.0%}")

# ¿cuántos toques caen en la mitad superior (donde viven las otras canchas)?
print("\ntoques por zona vertical (arriba = canchas del fondo):")
for out in ("cosecha_h_segA", "cosecha_h_segB"):
    p = RAIZ / "out" / out / "scouting_data_enriched.json"
    if not p.exists():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    bt = {int(b["frame"]): (b.get("img_x"), b.get("img_y"))
          for b in (d.get("ball_track") or [])}
    ys = [bt[t["frame"]][1] for t in (d.get("touches") or [])
          if t["frame"] in bt and bt[t["frame"]][1] is not None]
    if not ys:
        continue
    ys = np.array(ys)
    print(f"  {out}: {len(ys)} toques · "
          f"y<400 (fondo): {(ys < 400).mean():.0%} · "
          f"400-700: {((ys >= 400) & (ys < 700)).mean():.0%} · "
          f"y>=700 (cerca): {(ys >= 700).mean():.0%}")
