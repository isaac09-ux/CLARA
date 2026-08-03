# -*- coding: utf-8 -*-
"""
gravedad_como_regla.py — ¿se puede sacar la escala metros/píxel SIN
homografía, usando que el balón siempre cae a 9.81 m/s²?

Idea de Isaac (2026-08-03). Método: cada VUELO libre del balón es una
parábola. Ajustando y(t) = c + b·t + a/2·t² sobre los píxeles reales
(sin interpolados), la aceleración medida `a` [px/s²] cumple
    a [px/s²] = 9.81 [m/s²] / escala [m/px]
=> escala = 9.81 / a.

Validación: en videos BIEN calibrados se compara contra la escala que
da la homografía en el mismo punto de la imagen. Si coinciden, tenemos
calibrador de escala automático para cualquier video con balón en vuelo.

CAVEAT declarado: la escala depende de la PROFUNDIDAD, así que se
reporta contra la altura en imagen (img_y), no como número único. La
homografía mapea el PISO y el balón vuela por encima: la comparación es
de orden de magnitud y de TENDENCIA, no exacta.

Uso: gravedad_como_regla.py [out1 out2 ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
G = 9.81
MIN_PUNTOS = 9          # puntos reales por vuelo
MAX_GAP = 3             # frames de hueco tolerados dentro de un vuelo
MAX_RESID = 3.0         # px de residual medio para aceptar la parábola

DEFECTO = ["scout_20260721_h_segE", "scout_20260721_hp8_segE",
           "scout_20260722_tb_s1f", "scout_nac_14qm4ceip9T",
           "scout_20260712_p1", "scout_20260721_h_segC"]


def cargar(out):
    p = RAIZ / "out" / out / "scouting_data.json"
    if not p.exists():
        return None, None, None
    d = json.loads(p.read_text(encoding="utf-8"))
    fps = d.get("fps") or 30.0
    pts = [(int(b["frame"]), float(b["img_x"]), float(b["img_y"]))
           for b in (d.get("ball_track") or [])
           if not b.get("is_interpolated") and b.get("img_x") is not None]
    cal = None
    for nombre in ("cal_mira.json", "cal.json"):
        q = RAIZ / "out" / out / nombre
        if q.exists():
            cal = json.loads(q.read_text(encoding="utf-8"))
            break
    return pts, fps, cal


def vuelos(pts):
    """Parte la traza en tramos contiguos (huecos <= MAX_GAP)."""
    tramos, actual = [], []
    for p in sorted(pts):
        if actual and p[0] - actual[-1][0] > MAX_GAP:
            if len(actual) >= MIN_PUNTOS:
                tramos.append(actual)
            actual = []
        actual.append(p)
    if len(actual) >= MIN_PUNTOS:
        tramos.append(actual)
    return tramos


def escala_homografia(cal, x, y):
    """metros por píxel VERTICAL en (x,y), según la cal. None si no se
    puede determinar la dirección de la homografía."""
    hm = cal.get("homography_matrix") if cal else None
    if not hm:
        return None
    H = np.array(hm, dtype=float)
    pc = np.array(cal.get("pixel_corners") or [], dtype=float)
    if pc.shape[0] != 4:
        return None

    def aplica(M, p):
        v = M @ np.array([p[0], p[1], 1.0])
        return v[:2] / v[2] if abs(v[2]) > 1e-9 else None

    # ¿H mapea píxel->cancha? Las esquinas deben caer cerca del rectángulo
    proy = [aplica(H, p) for p in pc]
    if any(q is None for q in proy):
        return None
    ext = np.array(proy)
    plaus = (ext[:, 0].min() > -200 and ext[:, 0].max() < 600
             and ext[:, 1].min() > -300 and ext[:, 1].max() < 1000)
    M = H if plaus else np.linalg.inv(H)
    a = aplica(M, (x, y))
    b = aplica(M, (x, y + 1.0))
    if a is None or b is None:
        return None
    # court_px está en centímetros (360x720 = 9x18 m)
    return float(np.linalg.norm(b - a)) / 100.0


filas = []
for out in (sys.argv[1:] or DEFECTO):
    pts, fps, cal = cargar(out)
    if not pts:
        print(f"{out}: sin ball_track")
        continue
    n_ok = 0
    for tramo in vuelos(pts):
        f = np.array([p[0] for p in tramo], dtype=float)
        x = np.array([p[1] for p in tramo], dtype=float)
        y = np.array([p[2] for p in tramo], dtype=float)
        t = (f - f[0]) / fps
        try:
            coef, resid, *_ = np.polyfit(t, y, 2, full=True)
        except Exception:
            continue
        a_px = 2.0 * coef[0]                    # px/s² (y crece hacia abajo)
        pred = np.polyval(coef, t)
        rms = float(np.sqrt(np.mean((y - pred) ** 2)))
        if a_px <= 0 or rms > MAX_RESID:
            continue
        esc_g = G / a_px                        # metros por píxel
        esc_h = escala_homografia(cal, float(x.mean()), float(y.mean()))
        filas.append({"out": out, "n": len(tramo), "img_y": float(y.mean()),
                      "a_px": a_px, "esc_g": esc_g, "esc_h": esc_h,
                      "rms": rms})
        n_ok += 1
    print(f"{out}: {len(vuelos(pts))} tramos · {n_ok} parábolas limpias")

if not filas:
    sys.exit("\nsin parábolas utilizables")

print(f"\n=== {len(filas)} vuelos con parábola limpia ===")
eg = np.array([f["esc_g"] for f in filas])
print(f"escala por GRAVEDAD: mediana {np.median(eg)*100:.2f} cm/px "
      f"· p25-p75 {np.percentile(eg,25)*100:.2f}-{np.percentile(eg,75)*100:.2f}")

pares = [f for f in filas if f["esc_h"]]
if pares:
    g = np.array([f["esc_g"] for f in pares])
    h = np.array([f["esc_h"] for f in pares])
    r = g / h
    print(f"\ncontra HOMOGRAFÍA ({len(pares)} vuelos con cal):")
    print(f"  escala homografía: mediana {np.median(h)*100:.2f} cm/px")
    print(f"  razón grav/homog : mediana {np.median(r):.2f} "
          f"· p25-p75 {np.percentile(r,25):.2f}-{np.percentile(r,75):.2f}")
    if len(pares) > 5:
        c = np.corrcoef(np.log(g), np.log(h))[0, 1]
        print(f"  correlación log-log: {c:.2f}  "
              f"({'HAY SEÑAL' if c > 0.5 else 'sin señal clara'})")

# ¿la escala varía con la profundidad, como debe?
ys = np.array([f["img_y"] for f in filas])
if len(filas) > 8:
    c2 = np.corrcoef(ys, eg)[0, 1]
    print(f"\nescala vs altura en imagen: r={c2:.2f} "
          f"(negativo = más cerca -> más px/m, que es lo físicamente esperado)")
    for lo, hi in ((0, 400), (400, 700), (700, 1200)):
        sel = eg[(ys >= lo) & (ys < hi)]
        if len(sel) >= 3:
            print(f"  img_y {lo:4d}-{hi:4d}: {len(sel):3d} vuelos · "
                  f"mediana {np.median(sel)*100:.2f} cm/px")
