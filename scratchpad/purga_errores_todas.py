# -*- coding: utf-8 -*-
"""Purga filas error de las 4 salidas de aulas para que la repesca las
rebarra (las ids con error cuentan como 'hechas' en _pendientes y jamás
reintentan solas). Conserva las buenas tal cual."""
import json
from pathlib import Path

DG = Path(r"C:\Users\isaac\CLARA\dataset_gemma")
ARCHIVOS = ["etiquetas_maestro.jsonl", "etiquetas_maestro_b.jsonl",
            "etiquetas_qwen_paralelo.jsonl", "etiquetas_mimo_paralelo.jsonl"]

for nombre in ARCHIVOS:
    ruta = DG / nombre
    if not ruta.exists():
        continue
    filas, rotas = [], 0
    for x in ruta.read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        try:
            filas.append(json.loads(x))
        except json.JSONDecodeError:
            rotas += 1
    buenas = [f for f in filas if not f.get("error")]
    with ruta.open("w", encoding="utf-8") as fh:
        for f in buenas:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    print(f"{nombre}: {len(filas)} -> {len(buenas)} buenas "
          f"(purgadas {len(filas) - len(buenas)}, rotas {rotas})")
