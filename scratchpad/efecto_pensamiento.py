# -*- coding: utf-8 -*-
"""
efecto_pensamiento.py — ¿la bandera de razonamiento hizo algo?

Compara pareado, ventana por ventana, el examen amordazado contra el
razonado del MISMO modelo. Si las predicciones son idénticas, el
proveedor ignoró la bandera y el careo "con pensamiento" es una copia
cara del anterior — hay que saberlo antes de sacar conclusiones.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
DG = Path(r"C:\Users\isaac\CLARA\dataset_gemma")


def y3(f):
    if f.get("contact") and f.get("contact_type") == "play":
        return "play"
    if f.get("contact") and f.get("contact_type") == "junk":
        return "junk"
    return "none"


def leer(nombre):
    f = DG / f"sanity_a_{nombre}.jsonl"
    if not f.exists():
        return {}
    d = {}
    for x in f.read_text(encoding="utf-8").splitlines():
        if x.strip():
            try:
                j = json.loads(x)
            except Exception:
                continue
            if not j.get("error"):
                d[j["id"]] = (y3(j), j.get("lat"))
    return d


def verdad():
    por_id = defaultdict(dict)
    for x in (DG / "semillas_acuerdo.jsonl").read_text(
            encoding="utf-8").splitlines():
        if x.strip():
            j = json.loads(x)
            if not j.get("error"):
                por_id[j["id"]][j["alias"]] = j
    return {w: y3(d["gemini"]) for w, d in por_id.items()
            if "gemini" in d and "qwen" in d
            and y3(d["gemini"]) == y3(d["qwen"])}


V = verdad()
PARES = [("qwen3.5-9b_nube", "qwen3.5-9b_nube_r"),
         ("gemma-4-26b-a4b-it_nube", "gemma-4-26b-a4b-it_nube_r")]

for mudo, pensante in PARES:
    a, b = leer(mudo), leer(pensante)
    comun = sorted(set(a) & set(b) & set(V))
    if not comun:
        print(f"{pensante}: sin terreno común todavía\n")
        continue
    igual = sum(a[w][0] == b[w][0] for w in comun)
    la = [a[w][1] for w in comun if a[w][1]]
    lb = [b[w][1] for w in comun if b[w][1]]
    oa = sum(a[w][0] == V[w] for w in comun)
    ob = sum(b[w][0] == V[w] for w in comun)
    print(f"=== {mudo.replace('_nube','')} · {len(comun)} ventanas pareadas")
    print(f"  predicciones idénticas : {igual}/{len(comun)} "
          f"({igual/len(comun):.0%})")
    print(f"  latencia mediana       : mudo {sorted(la)[len(la)//2]:.0f}s "
          f"· pensante {sorted(lb)[len(lb)//2]:.0f}s")
    print(f"  acierto                : mudo {oa}/{len(comun)} "
          f"· pensante {ob}/{len(comun)}")
    if igual == len(comun):
        print("  >>> LA BANDERA NO HIZO NADA: el proveedor la ignoró.")
    else:
        # McNemar barato: dónde cambió y en qué dirección
        gano = sum(1 for w in comun
                   if b[w][0] == V[w] and a[w][0] != V[w])
        perdio = sum(1 for w in comun
                     if a[w][0] == V[w] and b[w][0] != V[w])
        print(f"  pensar arregló {gano}, rompió {perdio}")
    print()
