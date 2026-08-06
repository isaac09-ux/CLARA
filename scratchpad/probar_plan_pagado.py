# -*- coding: utf-8 -*-
"""
probar_plan_pagado.py â€” Â¿quÃ© del plan que Isaac YA paga sabe ver?

El plan de Aliyun (cuota fija) sirve modelos grandes alojados. Los chicos
de pesos abiertos dan 404 ahÃ­, asÃ­ que no sirven de base para Alba. Pero
en el mismo catÃ¡logo hay modelos que nunca hemos usado â€” y si aceptan
imÃ¡genes, son jueces fuertes a costo marginal CERO.

Prueba: una ventana real de 12 frames con el contrato v3.
"""
import base64
import json
import sys
import time
import urllib.request
import winreg
import zipfile

sys.path.insert(0, r"C:\Users\isaac\CLARA\scratchpad")
sys.stdout.reconfigure(encoding="utf-8")
from maestro_etiquetas import PROMPT_V3, parsear  # noqa: E402

BASE = ("https://token-plan.ap-southeast-1.maas.aliyuncs.com"
        "/compatible-mode/v1/chat/completions")
ZIP = zipfile.ZipFile(r"C:\Users\isaac\CLARA\dataset_gemma\alba_v2_bundle.zip")
WID = "scout_093011_t0"          # verdad = play

with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
    KEY = winreg.QueryValueEx(h, "QWEN_API_KEY")[0]

cont = [{"type": "text", "text": PROMPT_V3}]
for i in range(12):
    b64 = base64.b64encode(ZIP.read(f"frames/{WID}/f{i}.jpg")).decode()
    cont.append({"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})


def probar(modelo):
    payload = json.dumps({
        "model": modelo, "max_tokens": 400, "temperature": 0.1,
        "messages": [{"role": "user", "content": cont}]}).encode()
    req = urllib.request.Request(
        BASE, data=payload, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read())
    except Exception as e:
        cuerpo = ""
        if hasattr(e, "read"):
            try:
                cuerpo = e.read().decode()[:120]
            except Exception:
                pass
        print(f"{modelo:<26} âœ— {type(e).__name__} {str(e)[:40]} {cuerpo}")
        return
    txt = d["choices"][0]["message"].get("content") or ""
    j = parsear(txt)
    seg = time.time() - t0
    if j:
        print(f"{modelo:<26} âœ“ VE Â· {seg:5.1f}s Â· contact={j.get('contact')} "
              f"tipo={j.get('contact_type')} accion={j.get('action')} "
              f"(verdad: play)")
    else:
        print(f"{modelo:<26} ? responde pero no parsea Â· {seg:5.1f}s Â· "
              f"{txt.strip()[:70]!r}")


print(f"ventana {WID} (verdad = play), 12 imÃ¡genes, contrato v3\n")
print(f"{'modelo':<26} resultado")
print("-" * 92)
for m in ("deepseek-v4-flash-0731",):
    probar(m)
print("\nLos que digan VE son jueces disponibles a costo marginal cero.")

