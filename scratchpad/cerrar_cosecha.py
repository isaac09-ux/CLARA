# -*- coding: utf-8 -*-
"""
cerrar_cosecha.py — cierre de las 866 ventanas rescatadas (segA/segB con
cal permisiva) y censo de cuánta verdad de consenso podríamos tener.

Dos preguntas:
  1. ¿Qué salió de la cosecha? (play/junk/none, por vista, zona dudosa)
  2. ¿Cuántas ventanas de la OLA tienen etiqueta de gemini Y de qwen?
     La vara del careo de bases vive de esas coincidencias y hoy son 93
     — con 12 play en el terreno común, no alcanza para ordenar nada.
"""
import glob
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


# ---------- 1. la cosecha ----------
filas, errs = {}, 0
for f in DG.glob("etiquetas_cosecha_qwen*.jsonl"):
    for x in f.read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        try:
            j = json.loads(x)
        except Exception:
            continue
        if j.get("error"):
            errs += 1
        else:
            filas[j["id"]] = j

man = {}
mf = RAIZ / "scratchpad" / "manifiesto_cosecha.jsonl"
if mf.exists():
    for x in mf.read_text(encoding="utf-8").splitlines():
        if x.strip():
            j = json.loads(x)
            # el manifiesto usa "run:tN" pero las carpetas de frames no
            # pueden llevar ':' en Windows -> se guardaron como "run_tN"
            man[j["id"].replace(":", "_")] = j

print(f"=== COSECHA: {len(filas)} etiquetadas · {errs} errores ===")
print("  clases:", dict(Counter(y3(j) for j in filas.values())))
print("  acciones:", dict(Counter(
    j.get("action") for j in filas.values() if y3(j) == "play")))
print("  visibilidad:", dict(Counter(
    j.get("visibility") for j in filas.values())))

# el cruce que importa: ¿los 'play' caen en la zona dudosa del fondo?
por_zona = Counter()
for wid, j in filas.items():
    m = man.get(wid)
    if m:
        por_zona[(y3(j), bool(m.get("_zona_dudosa")))] += 1
print("\n  play/none × zona dudosa (balón sobre y<380 = ¿cancha del fondo?):")
for (clase, dudosa), n in sorted(por_zona.items()):
    print(f"    {clase:5s} · {'DUDOSA' if dudosa else 'ok    '} : {n}")
play_d = por_zona[("play", True)]
play_ok = por_zona[("play", False)]
if play_ok + play_d:
    print(f"    -> {play_d/(play_ok+play_d):.0%} de los play vienen de la "
          f"zona dudosa")

# ---------- 2. cuánta verdad de consenso hay disponible ----------
print("\n=== CENSO DE CONSENSO EN LA OLA ===")
# Se excluyen a propósito:
#  - consolidadas: es un DERIVADO de las demás. Contarlo es hacer que un
#    maestro se dé la razón a sí mismo (el primer censo dio x53 por esto).
#  - v1_ANGOSTA: prompt v1, otro contrato. Mezclarlo con verdad v3 es
#    comparar respuestas a preguntas distintas.
EXCLUIR = ("cosecha", "consolidadas", "v1_ANGOSTA")
por_id = defaultdict(dict)
for f in glob.glob(str(DG / "etiquetas_*.jsonl")):
    if any(e in f for e in EXCLUIR):
        continue
    for x in Path(f).read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        try:
            j = json.loads(x)
        except Exception:
            continue
        if j.get("error"):
            continue
        mod = (j.get("modelo") or "?").split("-")[0].split(".")[0]
        por_id[j["id"]][mod] = y3(j)

multi = {w: d for w, d in por_id.items() if len(d) >= 2}
print(f"  ventanas con >=2 maestros: {len(multi)} (de {len(por_id)})")
if multi:
    print("  parejas más comunes:",
          dict(Counter(tuple(sorted(d)) for d in multi.values()).most_common(4)))
    acuerdo = {w: list(d.values())[0] for w, d in multi.items()
               if len(set(d.values())) == 1}
    print(f"  con ACUERDO unánime: {len(acuerdo)} "
          f"({len(acuerdo)/len(multi):.0%}) · {dict(Counter(acuerdo.values()))}")
    sem = DG / "semillas_acuerdo.jsonl"
    if sem.exists():
        n_sem = len({json.loads(x)["id"]
                     for x in sem.read_text(encoding="utf-8").splitlines()
                     if x.strip()})
        print(f"  la vara actual usa {n_sem} -> margen de crecimiento: "
              f"x{len(acuerdo)/max(n_sem,1):.1f}")
