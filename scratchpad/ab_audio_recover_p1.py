# -*- coding: utf-8 -*-
"""
ab_audio_recover_p1.py — Fase C del plan touch_machine v3: ¿--audio-recover
recupera los toques de juego que el balón ocluido escondió en p1?

Vara: las 4 ventanas-juego con verdad humana (f7305/f8310/f9775/f15710).
NO pisa el enriched canónico. offset_unreliable = negativo VÁLIDO.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
SC = RAIZ / "out/scout_20260712_p1/scouting_data.json"
CANONICO = RAIZ / "out/scout_20260712_p1/scouting_data_enriched.json"
SALIDA = RAIZ / "scratchpad/ab_audio_recover/p1_enriched_ar.json"
VENTANAS_JUEGO = {7305: 30, 8310: 30, 9775: 30, 15710: 30}  # frame: ±margen*2
FPS_P1 = 59.988  # se re-lee del JSON abajo (lección fps)

sys.path.insert(0, str(RAIZ / "src"))
from rally_intervals import construir_intervalos_auditables, dentro_de_intervalo  # noqa: E402

# 0. PRE-CHECK
sc = json.loads(SC.read_text(encoding="utf-8"))
ae = sc.get("audio_events") or {}
hits = ae.get("hits") or []
fps = sc.get("fps") or FPS_P1
if not hits:
    print("NEGATIVO POR FALTA DE DATO: scouting sin audio_events.hits — "
          "no hay A/B de audio-recover para p1.")
    sys.exit(0)
print(f"pre-check: {len(hits)} hits de audio · fps={fps}")

# 1. corrida A/B
SALIDA.parent.mkdir(parents=True, exist_ok=True)
cmd = [str(RAIZ / ".venv/Scripts/python.exe"), str(RAIZ / "src/touch_machine.py"),
       str(SC), "--audio-fusion", "--audio-recover", "--out", str(SALIDA)]
r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(RAIZ))
if not SALIDA.exists():
    print("corrida fallo:", (r.stdout or "")[-400:], (r.stderr or "")[-400:])
    sys.exit(1)

ar = json.loads(SALIDA.read_text(encoding="utf-8"))
diag = ar.get("touch_audio_fusion") or {}
if diag.get("offset_reliable") is False or diag.get("reason") == "offset_unreliable":
    print("NEGATIVO VALIDO: audio-recover no aplicable en p1 — offset "
          f"audio-video no fiable ({json.dumps(diag)[:200]})")
    sys.exit(0)

can = json.loads(CANONICO.read_text(encoding="utf-8"))
recuperados = [t for t in ar["touches"] if t.get("source") == "audio_recovered"]
print(f"toques canonico: {len(can['touches'])} · con audio-recover: "
      f"{len(ar['touches'])} · recuperados: {len(recuperados)}")
print(f"diag fusion: {json.dumps({k: v for k, v in diag.items() if not isinstance(v, list)}, ensure_ascii=False)[:300]}")

# 2. ¿entraron a las ventanas-juego?
margen_f = int(1.5 * fps)  # la ventana del juez es ±1.5s del frame central
por_ventana = {}
for fc in VENTANAS_JUEGO:
    dentro = [t for t in recuperados if abs(t["frame"] - fc) <= margen_f]
    por_ventana[fc] = len(dentro)
    print(f"  ventana-juego f{fc}: {len(dentro)} recuperado(s) dentro")
ganadas = sum(1 for v in por_ventana.values() if v > 0)
print(f"VENTANAS-JUEGO GANADAS: {ganadas}/4 (criterio plan: >=3)")

# 3. dentro/fuera de rally
fr = construir_intervalos_auditables(ar)
if fr["source"] == "none":
    print("rally_source=none — fuera_de_rally_pct: null (no se evalua "
          "chatarra por rally)")
else:
    n_fuera = sum(1 for t in recuperados
                  if not dentro_de_intervalo(t["frame"], fr["intervalos"]))
    pct = (100.0 * n_fuera / len(recuperados)) if recuperados else 0.0
    print(f"fuera de rally ({fr['source']}): {n_fuera}/{len(recuperados)} "
          f"= {pct:.0f}% (criterio: <=20%)")

# 4. muestra determinista para el juez (dentro-de-rally primero, luego
#    por fuerza de onset desc, tope 12) — se imprime, el juez corre aparte
def clave(t):
    en_rally = (fr["source"] != "none"
                and dentro_de_intervalo(t["frame"], fr["intervalos"]))
    return (0 if en_rally else 1, -(t.get("audio_onset_strength") or 0))

muestra = sorted(recuperados, key=clave)[:12]
print("muestra juez (frames):", [t["frame"] for t in muestra])
json.dump({"recuperados": len(recuperados), "por_ventana": por_ventana,
           "muestra_frames": [t["frame"] for t in muestra],
           "rally_source": fr["source"]},
          open(RAIZ / "scratchpad/ab_audio_recover/resumen.json", "w",
               encoding="utf-8"), indent=2)
print("resumen: scratchpad/ab_audio_recover/resumen.json")
