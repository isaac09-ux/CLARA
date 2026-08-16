# -*- coding: utf-8 -*-
"""r5_27b_flip.py — flip-rate real del 27B: qué ventanas cambian y si CUESTAN.

El total puede empatar mientras por dentro se mueve todo (lección r5_analisis):
lo que importa no es 17 vs 16, es cuántos dictámenes cambiaron y cuántos de
esos cambios cuestan aciertos contra la verdad.
"""
import json
from pathlib import Path

BASE = Path(r"C:\Users\isaac\CLARA\out\scout_20260712_p1")
A = json.loads((BASE / "careo_frames_qwen38-27b_v3real1920.json")
               .read_text("utf-8"))["casos"]
B = json.loads((BASE / "careo_frames_qwen38-27b_v3real1920rep.json")
               .read_text("utf-8"))["casos"]
verdad = json.loads(
    Path(r"C:\Users\isaac\CLARA\scratchpad\vara_v3_verdad_humana.json")
    .read_text("utf-8"))
# la verdad vive como dict por ventana; el booleano esta en 'contact_real'
# o se deriva del veredicto de Isaac. Se toma solo lo inequivoco.
# mismas fuentes que el scorer oficial: ronda2 con fps correcto + sondas
V = {}
for bloque in ("_ronda2_fps_correcto", "_sondas_verdad_humana"):
    for w, val in verdad.get(bloque, {}).items():
        if isinstance(val, dict) and val.get("clase") in ("JUEGO", "CHATARRA"):
            V[w] = val["clase"] == "JUEGO"

comunes = [w for w in A if w in B and isinstance(V.get(w), bool)]
flips, cuestan = [], []
for w in comunes:
    a, b = A[w].get("contact"), B[w].get("contact")
    if a != b:
        flips.append(w)
        if (a == V[w]) != (b == V[w]):
            cuestan.append((w, "A acierta" if a == V[w] else "B acierta"))

print(f"ventanas comparables: {len(comunes)}")
print(f"FLIPS: {len(flips)} ({round(100*len(flips)/len(comunes))}%) -> {flips}")
print(f"de esos, CUESTAN aciertos: {len(cuestan)}")
for w, quien in cuestan:
    print(f"   {w}: verdad={V[w]} · A={A[w].get('contact')} "
          f"B={B[w].get('contact')} ({quien})")
