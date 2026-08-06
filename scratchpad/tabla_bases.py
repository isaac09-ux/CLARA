# -*- coding: utf-8 -*-
"""
tabla_bases.py — careo de bases candidatas para Alba (Empleo A).

Regla de honestidad: todas las alumnas se puntúan sobre EL MISMO conjunto
de ventanas (la intersección de las que todas alcanzaron a juzgar). Un
marcador sobre 93 no se compara con uno sobre 85: la diferencia podría
ser el examen, no la alumna.

Verdad = semillas donde gemini y qwen coinciden en la clase-y3.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
DG = RAIZ / "dataset_gemma"


def y3(f):
    if f.get("contact") and f.get("contact_type") == "play":
        return "play"
    if f.get("contact") and f.get("contact_type") == "junk":
        return "junk"
    return "none"


import os
SEMILLAS = os.environ.get("TABLA_SEMILLAS", "semillas_acuerdo.jsonl")
SUFIJO = "_v2" if "_v2" in SEMILLAS else ""


def verdad_consenso():
    por_id = defaultdict(dict)
    for x in (DG / SEMILLAS).read_text(
            encoding="utf-8").splitlines():
        if x.strip():
            j = json.loads(x)
            if not j.get("error"):
                por_id[j["id"]][j["alias"]] = j
    return {w: y3(d["gemini"]) for w, d in por_id.items()
            if "gemini" in d and "qwen" in d and y3(d["gemini"]) == y3(d["qwen"])}


VERDAD = verdad_consenso()
MIN_COBERTURA = int(sys.argv[1]) if len(sys.argv) > 1 else 50

alumnas = {}
LATENCIA = {}
for f in sorted(DG.glob(f"sanity_a_*{SUFIJO}.jsonl")):
    nombre = f.stem[len("sanity_a_"):]
    # los exámenes de la vara chica y la grande no se mezclan
    if SUFIJO and not nombre.endswith(SUFIJO):
        continue
    if not SUFIJO and nombre.endswith("_v2"):
        continue
    preds, errs, lats = {}, 0, []
    for x in f.read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        try:
            j = json.loads(x)
        except Exception:
            continue
        if j.get("error"):
            errs += 1
        elif j["id"] in VERDAD:
            preds[j["id"]] = y3(j)
            if j.get("lat"):
                lats.append(j["lat"])
    LATENCIA[nombre] = sorted(lats)[len(lats) // 2] if lats else None
    # Piso de cobertura: un examen abandonado con 3 filas encoge el
    # terreno común de todos a 3 y la tabla entera deja de significar
    # nada. Se excluye y se dice en voz alta.
    if len(preds) >= MIN_COBERTURA:
        alumnas[nombre] = (preds, errs)
    elif preds or errs:
        print(f"[fuera: {nombre} sólo juzgó {len(preds)} — bajo el piso "
              f"de {MIN_COBERTURA}]")

if not alumnas:
    sys.exit("sin exámenes")

comun = set.intersection(*(set(p) for p, _ in alumnas.values()))
print(f"verdad de consenso: {len(VERDAD)} ventanas")
print(f"terreno común (todas las juzgaron): {len(comun)} · "
      f"{dict(Counter(VERDAD[w] for w in comun))}\n")

fil = []
for nombre, (preds, errs) in alumnas.items():
    ok = sum(preds[w] == VERDAD[w] for w in comun)
    # play es la clase que importa: es la que Alba tiene que rescatar
    tp = sum(1 for w in comun if VERDAD[w] == "play" and preds[w] == "play")
    fp = sum(1 for w in comun if VERDAD[w] != "play" and preds[w] == "play")
    fn = sum(1 for w in comun if VERDAD[w] == "play" and preds[w] != "play")
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fil.append((f1, nombre, ok, prec, rec, errs, len(preds)))

fil.sort(reverse=True)
# La latencia NO es decorativa: Alba es un FILTRO que tiene que pasar
# miles de ventanas. Una alumna que acierta más pero tarda 6 min por
# ventana no es un filtro, es un juez — y ya tenemos jueces.
print(f"{'alumna':<34}{'acierto':>10}{'P':>6}{'R':>6}{'F1':>6}"
      f"{'lat':>8}{'err':>5}  dónde")
print("-" * 84)
for f1, nombre, ok, prec, rec, errs, n in fil:
    lat = LATENCIA.get(nombre)
    donde = "nube" if "_nube" in nombre else "LAP"
    slat = f"{lat:.0f}s" if lat else "-"
    print(f"{nombre:<34}{ok}/{len(comun)} ({ok/len(comun):.0%})"
          f"{prec:>6.2f}{rec:>6.2f}{f1:>6.2f}{slat:>8}{errs:>5}  {donde}")
print("\nlat = mediana por ventana. LAP y nube NO son comparables entre sí "
      "(hardware distinto);\nsí lo son entre alumnas del mismo carril.")
