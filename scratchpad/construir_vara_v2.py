# -*- coding: utf-8 -*-
"""
construir_vara_v2.py — funde las etiquetas de gemini (ola, contrato v3)
con las del 2º lector qwen sobre las mismas ventanas, y emite la vara
grande en el formato que ya consumen sanity_empleo_a.py y tabla_bases.py
(una fila por (ventana, alias)).

Verdad = las ventanas donde AMBOS coinciden en la clase-y3. Las
discrepancias se reportan pero NO entran: una vara con casos dudosos
mide la vara, no a la alumna.
"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
DG = Path(r"C:\Users\isaac\CLARA\dataset_gemma")
SALIDA = DG / "semillas_acuerdo_v2.jsonl"
CAMPOS = ("contact", "contact_type", "action", "visibility", "description")


def y3(f):
    if f.get("contact") and f.get("contact_type") == "play":
        return "play"
    if f.get("contact") and f.get("contact_type") == "junk":
        return "junk"
    return "none"


ids = set(json.loads((DG / "vara_v2_ids.json").read_text(encoding="utf-8")))

gem = {}
for nombre in ("etiquetas_maestro.jsonl", "etiquetas_maestro_b.jsonl"):
    f = DG / nombre
    if f.exists():
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                j = json.loads(x)
                if j["id"] in ids and not j.get("error"):
                    gem[j["id"]] = j

qw = {}
for f in glob.glob(str(DG / "etiquetas_vara_qwen*.jsonl")):
    for x in Path(f).read_text(encoding="utf-8").splitlines():
        if x.strip():
            try:
                j = json.loads(x)
            except Exception:
                continue
            if not j.get("error"):
                qw[j["id"]] = j

pareadas = sorted(set(gem) & set(qw))
acuerdo = [w for w in pareadas if y3(gem[w]) == y3(qw[w])]
print(f"muestra: {len(ids)} · gemini {len(gem)} · qwen {len(qw)} · "
      f"pareadas {len(pareadas)}")
print(f"ACUERDO: {len(acuerdo)} ({len(acuerdo)/max(len(pareadas),1):.0%}) · "
      f"{dict(Counter(y3(gem[w]) for w in acuerdo))}")

desac = Counter((y3(gem[w]), y3(qw[w])) for w in pareadas
                if y3(gem[w]) != y3(qw[w]))
if desac:
    print("desacuerdos (gemini -> qwen), fuera de la vara:")
    for (a, b), n in desac.most_common():
        print(f"    {a:5s} -> {b:5s} : {n}")

filas = []
for w in acuerdo:
    for alias, j in (("gemini", gem[w]), ("qwen", qw[w])):
        fila = {"id": w, "alias": alias}
        fila.update({c: j.get(c) for c in CAMPOS})
        filas.append(fila)
SALIDA.write_text("\n".join(json.dumps(f, ensure_ascii=False)
                            for f in filas) + "\n", encoding="utf-8")
print(f"\n-> {SALIDA.name} · {len(acuerdo)} ventanas de consenso")

vieja = DG / "semillas_acuerdo.jsonl"
if vieja.exists():
    n_v = len({json.loads(x)["id"]
               for x in vieja.read_text(encoding="utf-8").splitlines()
               if x.strip()})
    print(f"   vara vieja: {n_v} ventanas -> crecimiento x"
          f"{len(acuerdo)/max(n_v,1):.1f}")
