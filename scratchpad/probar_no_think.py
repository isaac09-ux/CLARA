# -*- coding: utf-8 -*-
"""
probar_no_think.py — ¿cómo se apaga el pensamiento en LM Studio?

El baseline salió a 342 s/ventana, casi idéntico a los 351 s razonando:
señal de que `chat_template_kwargs: {enable_thinking: false}` lo ignora.
Antes de gastar 22 h midiendo lo que no queremos, se prueban las tres
formas conocidas sobre una pregunta de texto (rápida) y se compara
cuántos tokens de salida gasta cada una.
"""
import json
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
URL = "http://localhost:1234/v1/chat/completions"
MODELO = "qwen3.5-9b-ud"
PREGUNTA = ("¿Cuánto es 17 por 23? Responde SOLO el número, sin "
            "explicación.")


def llamar(etiqueta, mensaje, extra):
    cuerpo = {"model": MODELO, "max_tokens": 900, "temperature": 0.0,
              "messages": [{"role": "user", "content": mensaje}]}
    cuerpo.update(extra)
    req = urllib.request.Request(
        URL, data=json.dumps(cuerpo).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.loads(r.read())
    except Exception as e:
        print(f"{etiqueta:<34} ERROR {type(e).__name__}: {str(e)[:50]}")
        return
    u = d.get("usage") or {}
    txt = (d["choices"][0]["message"].get("content") or "")
    razon = d["choices"][0]["message"].get("reasoning") or ""
    piensa = "<think" in txt.lower() or bool(razon)
    print(f"{etiqueta:<34} {u.get('completion_tokens', '?'):>5} tok · "
          f"{time.time()-t0:5.1f}s · {'PIENSA' if piensa else 'directo':>7} "
          f"· {txt.strip()[:34]!r}")


print(f"modelo: {MODELO}\npregunta: {PREGUNTA}\n")
print(f"{'variante':<34}{'tokens':>9}{'tiempo':>9}{'modo':>9}  respuesta")
print("-" * 92)
llamar("1. tal cual (referencia)", PREGUNTA, {})
llamar("2. chat_template_kwargs", PREGUNTA,
       {"chat_template_kwargs": {"enable_thinking": False}})
llamar("3. /no_think en el prompt", PREGUNTA + " /no_think", {})
llamar("4. reasoning.enabled=false", PREGUNTA,
       {"reasoning": {"enabled": False}})
llamar("5. reasoning_effort=none", PREGUNTA, {"reasoning_effort": "none"})
print("\nLa que gaste MENOS tokens y diga 'directo' es la buena.")
