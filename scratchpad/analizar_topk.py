# -*- coding: utf-8 -*-
"""
analizar_topk.py — verdugos F0.1 sobre los volcados top-5 de VballNet:

1. CENSO CRUDO: hotspots del peak-1 (bins de 40px donde el pico #1 vive
   demasiado tiempo casi quieto) → ghost_rate_crudo.
2. ORÁCULO PROXY: en rachas donde peak-1 está clavado en hotspot, ¿algún
   peak 2-5 fuera de hotspots se mueve como balón (cadena coherente ≥5
   frames, desplazamiento 3-90 px/frame)? → techo de recuperación top-K
   sin GT humano (proxy declarado; el GT del piloto lo refina en F0.2).

Uso: analizar_topk.py [archivo.jsonl ...]  (default: todos en topk_cel/)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
DIR = RAIZ / "scratchpad" / "topk_cel"
BIN = 40.0
HOT_MIN_FRAC = 0.02      # bin con >2% de los frames = hotspot
QUIETO_PX = 6.0
RACHA_MIN = 5
D_MIN, D_MAX = 3.0, 90.0  # desplazamiento balístico plausible px/frame


def analizar(ruta):
    filas = [json.loads(x) for x in ruta.read_text(encoding="utf-8")
             .splitlines() if x.strip()]
    n = len(filas)
    if not n:
        print(f"{ruta.name}: vacío")
        return
    # --- censo de hotspots del peak-1 ---
    bins = Counter()
    for f in filas:
        if f["peaks"]:
            p = f["peaks"][0]
            bins[(int(p["x"] // BIN), int(p["y"] // BIN))] += 1
    hots = {b for b, c in bins.items() if c / n > HOT_MIN_FRAC}

    def en_hot(p):
        return (int(p["x"] // BIN), int(p["y"] // BIN)) in hots

    clavado = [bool(f["peaks"] and en_hot(f["peaks"][0])) for f in filas]
    ghost_crudo = sum(clavado) / n

    # --- rachas clavadas + oráculo proxy ---
    rachas = []
    ini = None
    for i, c in enumerate(clavado + [False]):
        if c and ini is None:
            ini = i
        elif not c and ini is not None:
            if i - ini >= RACHA_MIN:
                rachas.append((ini, i))
            ini = None

    # frames ACTIVOS: peak-1 fuera de hotspot moviéndose balísticamente
    # (cadena sobre peak-1). Una racha clavada solo cuenta para el
    # oráculo si hay actividad de balón a ≤2s de su inicio (interrumpe
    # juego); las de tiempo muerto no tienen balón que rescatar.
    activo = [False] * n
    prev = None
    for i, f in enumerate(filas):
        p = f["peaks"][0] if f["peaks"] else None
        if p and not en_hot(p) and prev is not None:
            d = ((p["x"] - prev["x"]) ** 2
                 + (p["y"] - prev["y"]) ** 2) ** 0.5
            if D_MIN <= d <= D_MAX:
                activo[i] = True
        prev = p
    # VUELO = racha de ≥5 frames activos CONSECUTIVOS (un frame activo
    # suelto es jitter de gente/cancha vecina, no balón).
    vuelo = [False] * n
    corr = 0
    for i, a_ in enumerate(activo):
        corr = corr + 1 if a_ else 0
        if corr >= RACHA_MIN:
            for j in range(i - corr + 1, i + 1):
                vuelo[j] = True
    VENT = 60  # ~2s a 30fps
    rachas_juego = [(a, b) for a, b in rachas
                    if any(vuelo[max(0, a - VENT):a])]

    rescatables = 0
    total_rachas = len(rachas_juego)
    for a, b in rachas_juego:
        # cadena greedy sobre peaks 2-5 fuera de hotspots
        cadena = 0
        prev = None
        mejor = 0
        for f in filas[a:b]:
            cands = [p for p in f["peaks"][1:] if not en_hot(p)]
            paso = None
            if prev is not None:
                for p in cands:
                    d = ((p["x"] - prev["x"]) ** 2
                         + (p["y"] - prev["y"]) ** 2) ** 0.5
                    if D_MIN <= d <= D_MAX:
                        paso = p
                        break
            if paso is not None:
                cadena += 1
                prev = paso
            else:
                mejor = max(mejor, cadena)
                cadena = 0
                prev = cands[0] if cands else None
        mejor = max(mejor, cadena)
        if mejor >= RACHA_MIN:
            rescatables += 1

    det_rate = sum(1 for f in filas if f["peaks"]
                   and f["peaks"][0]["p"] >= 0.5) / n
    print(f"\n=== {ruta.stem} ({n} frames) ===")
    print(f"detection rate @0.5 (peak-1): {det_rate:.1%}")
    print(f"hotspots detectados: {len(hots)} · "
          f"ghost_rate_crudo (peak-1 clavado): {ghost_crudo:.1%}")
    print(f"frames activos sueltos: {sum(activo) / n:.1%} · "
          f"en VUELO (rachas ≥{RACHA_MIN}): {sum(vuelo) / n:.1%}")
    print(f"rachas clavadas ≥{RACHA_MIN}: {len(rachas)} · "
          f"de JUEGO (activity ≤2s antes): {total_rachas}")
    if total_rachas:
        print(f"ORÁCULO: balón rescatable en top-5 en "
              f"{rescatables}/{total_rachas} rachas de juego "
              f"({rescatables / total_rachas:.0%})")
    top = sorted(((c, b) for b, c in bins.items() if b in hots),
                 reverse=True)[:4]
    for c, (bx, by) in top:
        print(f"   hotspot ({bx * BIN:.0f},{by * BIN:.0f})px: "
              f"{c / n:.1%} de los frames")


if __name__ == "__main__":
    rutas = ([Path(a) for a in sys.argv[1:]] or sorted(DIR.glob("*.jsonl")))
    for r in rutas:
        analizar(r)
