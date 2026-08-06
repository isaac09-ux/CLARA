# -*- coding: utf-8 -*-
"""
medir_tokseg.py — medir tok/s REAL de la laptop, para dejar de estimar.

La recomendación de RAM (2º módulo -> doble canal) se apoyó en un modelo
de ancho de banda: generar tokens está limitado por cuántos GB de pesos
hay que leer por token, no por CPU. La predicción era ~3 tok/s con un
solo canal DDR4-3200.

Esto lo mide. Prompt corto (para que domine la generación, no el
prefill), salida larga, sin imágenes. Un modelo denso y —si está— uno
más chico, para ver si tok/s escala con el inverso del tamaño: si escala,
el cuello ES el ancho de banda y el 2º módulo paga.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
URL = "http://localhost:1234/v1/chat/completions"
LM = Path.home() / ".lmstudio" / "models"

PROMPT = ("Escribe una lista numerada de 40 conceptos de voleibol, uno por "
          "línea, con una frase de explicación cada uno. Sin preámbulo.")


def peso_gb(model_id):
    """GB en disco del modelo = GB que hay que leer por token (denso)."""
    for d in LM.rglob("*"):
        if d.is_dir() and d.name.lower().replace("-", "") == \
                model_id.split("/")[-1].lower().replace("-", ""):
            b = sum(f.stat().st_size for f in d.rglob("*")
                    if f.suffix in (".gguf", ".safetensors"))
            if b:
                return b / 1e9
    return None


def medir(model_id, max_tok=400):
    cuerpo = json.dumps({
        "model": model_id, "max_tokens": max_tok, "temperature": 0.7,
        # sin pensamiento: queremos medir generación, no deliberación
        "messages": [{"role": "user", "content": PROMPT}],
    }).encode()
    req = urllib.request.Request(
        URL, data=cuerpo, method="POST",
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    dt = time.time() - t0
    u = d.get("usage") or {}
    salida = u.get("completion_tokens")
    entrada = u.get("prompt_tokens")
    return salida, entrada, dt


modelos = sys.argv[1:] or ["gemma-4-12b-it-qat-ud", "nvidia/nemotron-3-nano-4b"]
print(f"{'modelo':<32}{'GB':>7}{'tok':>7}{'seg':>8}{'tok/s':>8}"
      f"{'GB/s implicados':>17}")
print("-" * 79)
for m in modelos:
    try:
        tok, ent, dt = medir(m)
    except Exception as e:
        print(f"{m:<32}  error: {type(e).__name__}: {str(e)[:34]}")
        continue
    gb = peso_gb(m)
    tps = tok / dt if tok and dt else 0
    bw = gb * tps if gb else None
    print(f"{m:<32}{gb if gb else 0:>7.1f}{tok:>7}{dt:>8.1f}{tps:>8.2f}"
          f"{(f'{bw:.1f}' if bw else '-'):>17}")

print("\nGB/s implicados = GB del modelo x tok/s. Si se acerca al techo "
      "teórico del\ncanal (25.6 GB/s con uno, 51.2 con dos), el cuello ES "
      "la memoria y el 2º\nmódulo paga. Si queda MUY por debajo, el cuello "
      "es otro y no paga igual.")
