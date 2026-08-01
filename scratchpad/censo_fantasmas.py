# -*- coding: utf-8 -*-
"""
censo_fantasmas.py — paso 0 del detector de balón (tarea #17): ¿cuánto
tiempo pasa ball_track abrazado a un FANTASMA estático (marcador, lona,
cortina)? El balón real jamás se queda quieto; un track clavado >=2s en
el mismo pixel es un falso por definición.

Métrica v0 (sin cal, universal): rachas donde el desplazamiento en
ventana de 1s es < UMBRAL_PX sostenidas >= MIN_S segundos. Reporta % de
frames-fantasma por out + los hotspots (dónde vive cada fantasma).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
UMBRAL_PX = 4.0     # menos de esto en ~1s = quieto
MIN_S = 2.0         # quieto sostenido >= 2s = fantasma


def censar(sc_path):
    data = json.loads(sc_path.read_text(encoding="utf-8"))
    fps = data.get("fps") or 30.0
    bt = data.get("ball_track") or []
    pos = {}
    fuera = 0
    lx, ly = (data.get("court_size_m") or [18.0, 9.0])[:2]
    for p in bt:
        if p.get("is_interpolated"):
            continue
        if p.get("img_x") is not None and p.get("img_y") is not None:
            pos[int(p["frame"])] = (float(p["img_x"]), float(p["img_y"]))
            cx, cy = p.get("court_x"), p.get("court_y")
            if cx is not None and not (-2 <= cx <= lx + 2
                                       and -2 <= cy <= ly + 2):
                fuera += 1
    if len(pos) < 60:
        return None
    frames = sorted(pos)
    win = max(1, int(round(fps)))
    quieto = []
    for f in frames:
        a, b = pos.get(f), pos.get(f - win)
        if a and b:
            d = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
            quieto.append((f, d < UMBRAL_PX, a))
    # rachas de quieto sostenido
    fantasma = 0
    hotspots = defaultdict(int)
    racha = []
    min_frames = int(MIN_S * fps)
    for f, q, xy in quieto + [(None, False, None)]:
        if q:
            racha.append((f, xy))
        else:
            if len(racha) >= min_frames:
                fantasma += len(racha)
                cx = sum(p[1][0] for p in racha) / len(racha)
                cy = sum(p[1][1] for p in racha) / len(racha)
                hotspots[(round(cx / 40) * 40, round(cy / 40) * 40)] += \
                    len(racha)
            racha = []
    n = len(quieto)
    top = sorted(hotspots.items(), key=lambda kv: -kv[1])[:3]
    return {"frames_con_balon": n, "fantasma_pct": fantasma / n,
            "seg_fantasma": round(fantasma / fps, 1),
            "fuera_cancha_pct": fuera / len(pos),
            "hotspots": [{"x": k[0], "y": k[1],
                          "seg": round(v / fps, 1)} for k, v in top]}


def main():
    salida = {}
    for sc in sorted((RAIZ / "out").glob("*/scouting_data.json")):
        try:
            r = censar(sc)
        except Exception as e:
            r = {"error": f"{type(e).__name__}: {e}"}
        if r:
            salida[sc.parent.name] = r
    print(f"{'out':40s} {'balon(f)':>9s} {'fantasma':>9s} {'seg':>7s}")
    for o, r in salida.items():
        if "error" in r:
            print(f"{o:40s} ERROR {r['error']}")
            continue
        print(f"{o:40s} {r['frames_con_balon']:>9d} "
              f"{r['fantasma_pct']:>8.1%} {r['seg_fantasma']:>7.1f}")
    dst = RAIZ / "scratchpad" / "censo_fantasmas.json"
    dst.write_text(json.dumps(salida, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n→ {dst}")


if __name__ == "__main__":
    main()
