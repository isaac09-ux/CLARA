# -*- coding: utf-8 -*-
"""Flip-rate de glm-4.6v (thinking ON) entre las dos corridas."""
import json
from pathlib import Path

BASE = Path(r"C:\Users\isaac\CLARA\out\scout_20260712_p1")
A = json.loads((BASE / "careo_frames_glm-46v_v3real1920think.json")
               .read_text("utf-8"))["casos"]
B = json.loads((BASE / "careo_frames_glm-46v_v3real1920think2.json")
               .read_text("utf-8"))["casos"]
verdad = json.loads(
    Path(r"C:\Users\isaac\CLARA\scratchpad\vara_v3_verdad_humana.json")
    .read_text("utf-8"))
V = {}
for bloque in ("_ronda2_fps_correcto", "_sondas_verdad_humana"):
    for w, val in verdad.get(bloque, {}).items():
        if isinstance(val, dict) and val.get("clase") in ("JUEGO", "CHATARRA"):
            V[w] = val["clase"] == "JUEGO"

comunes = [w for w in A if w in B and isinstance(V.get(w), bool)
           and "error" not in A[w] and "error" not in B[w]]
flips = [w for w in comunes if A[w].get("contact") != B[w].get("contact")]
cuestan = [w for w in flips
           if (A[w].get("contact") == V[w]) != (B[w].get("contact") == V[w])]
print(f"comparables {len(comunes)} · FLIPS {len(flips)} "
      f"({round(100 * len(flips) / max(len(comunes), 1))}%) · "
      f"cuestan {len(cuestan)}")
for w in flips:
    marca = "CUESTA" if w in cuestan else "empata"
    print(f"  {w}: verdad={'JUEGO' if V[w] else 'CHAT'} · "
          f"A={A[w].get('contact')} B={B[w].get('contact')} ({marca})")
