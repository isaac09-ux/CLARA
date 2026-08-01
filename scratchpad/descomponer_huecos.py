# -*- coding: utf-8 -*-
"""
descomponer_huecos.py — paso 0 de la escalera del detector (tarea #17):
cada hueco del mapa se clasifica en:
  - "balon_ausente": ball_track sin detecciones crudas a ±0.5s del
    frame del hueco → recall del DETECTOR río arriba (lo que un
    detector nuevo compraría).
  - "pico_dormido": balón presente pero detect_touches no disparó →
    curable con umbrales (flags de Fase A) o física.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
MAPA = RAIZ / "scratchpad" / "calibracion_touch" / "mapa_huecos.json"
VENTANA_S = 0.5

mapa = json.loads(MAPA.read_text(encoding="utf-8"))
resumen = Counter()
detalle = []
for out, r in mapa["por_out"].items():
    if not r.get("huecos"):
        continue
    sc = RAIZ / "out" / out / "scouting_data.json"
    data = json.loads(sc.read_text(encoding="utf-8"))
    fps = data.get("fps") or 30.0
    crudos = sorted(int(p["frame"]) for p in (data.get("ball_track") or [])
                    if not p.get("is_interpolated"))
    margen = int(VENTANA_S * fps)
    for h in r["huecos"]:
        f = h["frame"]
        import bisect
        i = bisect.bisect_left(crudos, f - margen)
        presente = i < len(crudos) and crudos[i] <= f + margen
        n_cerca = bisect.bisect_right(crudos, f + margen) - i
        clase = "pico_dormido" if presente else "balon_ausente"
        resumen[clase] += 1
        detalle.append({"out": out, "frame": f, "vista": h.get("vista"),
                        "tier": h.get("tier"), "clase": clase,
                        "detecciones_cercanas": n_cerca,
                        "dt_conocido": h.get("dt_conocido")})

print(f"huecos totales: {sum(resumen.values())}")
for c, n in resumen.most_common():
    print(f"  {c}: {n} ({n / sum(resumen.values()):.0%})")
print("\npor out (ausente/dormido):")
por_out = {}
for d in detalle:
    a, p = por_out.get(d["out"], (0, 0))
    if d["clase"] == "balon_ausente":
        a += 1
    else:
        p += 1
    por_out[d["out"]] = (a, p)
for o, (a, p) in sorted(por_out.items(), key=lambda kv: -sum(kv[1])):
    print(f"  {o:34s} ausente {a:2d} · dormido {p:2d}")
dst = RAIZ / "scratchpad" / "calibracion_touch" / "huecos_descompuestos.json"
dst.write_text(json.dumps({"resumen": dict(resumen), "detalle": detalle},
                          ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n→ {dst}")
