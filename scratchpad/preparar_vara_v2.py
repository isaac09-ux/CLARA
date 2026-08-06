# -*- coding: utf-8 -*-
"""
preparar_vara_v2.py — agrandar la vara del careo de bases.

Problema: el careo de bases se decide sobre 93 ventanas de consenso, de
las cuales solo ~12 son 'play' en el terreno común. Con ese denominador,
diferencias de 0.05-0.10 en F1 son ruido y solo los extremos se resuelven.

Por qué no hay consenso gratis: la ola particionó por md5 % N para que
las aulas NO duplicaran trabajo — resultado, 7 ventanas con dos maestros
independientes en 7,002. El consenso hay que fabricarlo.

Cómo sí, a costo cero: gemini ya etiquetó miles. El plan de Aliyun es
cuota fija, así que pasar qwen3.8-max por ventanas que gemini YA vio
cuesta tiempo de máquina, no dinero.

Muestra ALEATORIA (no estratificada) para conservar la proporción natural
de play — así la precisión medida es la de despliegue y no hay que
corregir por prior.

Salida: dataset_gemma/frames_vara/<wid>/f0..f11.jpg + lista de ids.
"""
import json
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
DG = RAIZ / "dataset_gemma"
BUNDLE = DG / "alba_v2_bundle.zip"
DESTINO = DG / "frames_vara"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400

# Solo archivos de maestro con el contrato v3. v1_ANGOSTA y el derivado
# consolidadas quedan fuera (otro prompt / no es un maestro).
FUENTES = ["etiquetas_maestro.jsonl", "etiquetas_maestro_b.jsonl"]
YA = ["etiquetas_qwen_paralelo.jsonl", "semillas_acuerdo.jsonl"]


def y3(f):
    if f.get("contact") and f.get("contact_type") == "play":
        return "play"
    if f.get("contact") and f.get("contact_type") == "junk":
        return "junk"
    return "none"


gemini = {}
for nombre in FUENTES:
    f = DG / nombre
    if not f.exists():
        continue
    for x in f.read_text(encoding="utf-8").splitlines():
        if x.strip():
            j = json.loads(x)
            if not j.get("error"):
                gemini[j["id"]] = y3(j)

vistos = set()
for nombre in YA:
    f = DG / nombre
    if f.exists():
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                vistos.add(json.loads(x)["id"])

z = zipfile.ZipFile(BUNDLE)
cuenta = Counter()
for n in z.namelist():
    p = n.split("/")
    if len(p) == 3 and p[0] == "frames" and p[2].endswith(".jpg"):
        cuenta[p[1]] += 1
completas = {w for w, c in cuenta.items() if c >= 12}

candidatas = sorted(w for w in gemini if w not in vistos and w in completas)
print(f"gemini v3 etiquetó {len(gemini)} · ya con 2º lector {len(vistos)} · "
      f"con frames completos en el bundle {len(completas)}")
print(f"candidatas: {len(candidatas)} · "
      f"{dict(Counter(gemini[w] for w in candidatas))}")

if len(candidatas) < N:
    N = len(candidatas)
random.seed(20260803)
elegidas = sorted(random.sample(candidatas, N))
print(f"\nmuestra aleatoria de {N}: "
      f"{dict(Counter(gemini[w] for w in elegidas))}")

DESTINO.mkdir(exist_ok=True)
nuevas = 0
for w in elegidas:
    d = DESTINO / w
    if (d / "f11.jpg").exists():
        continue
    d.mkdir(exist_ok=True)
    for i in range(12):
        (d / f"f{i}.jpg").write_bytes(z.read(f"frames/{w}/f{i}.jpg"))
    nuevas += 1

lista = DG / "vara_v2_ids.json"
lista.write_text(json.dumps(elegidas), encoding="utf-8")
mb = sum(p.stat().st_size for p in DESTINO.rglob("*.jpg")) / 1e6
print(f"\nextraídas {nuevas} ventanas nuevas -> {DESTINO.name} ({mb:.0f} MB)")
print(f"ids -> {lista.name}")
print(f"\nSiguiente: qwen3.8-max sobre {DESTINO.name} (cuota fija, $0). "
      f"A ~5 vent/min con 6 obreros: ~{N/5/60:.1f} h")
