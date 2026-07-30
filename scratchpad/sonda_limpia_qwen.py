# -*- coding: utf-8 -*-
"""¿Los qwen del Token Plan tienen oídos? Misma sonda neutra."""
import base64
import json
import sys
import urllib.request
import winreg
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
SP = Path(r"C:\Users\isaac\CLARA\scratchpad")
BASE = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"

key = None
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
    for nombre in ("QWEN_API_KEY", "DASHSCOPE_API_KEY"):
        try:
            key = winreg.QueryValueEx(h, nombre)[0]
            break
        except OSError:
            continue

contenido = [{"type": "text", "text": (
    "Te doy 4 imágenes y un clip de audio del mismo momento. PRIMERO "
    "lista TODO lo que se OYE en el audio (cada sonido, en orden). "
    "DESPUÉS describe qué se ve. Si un sonido no calza con lo visible, "
    "dilo.")}]
for i in range(4):
    b = base64.b64encode((SP / f"fr_limpio_{i}.jpg").read_bytes()).decode()
    contenido.append({"type": "image_url",
                      "image_url": {"url": f"data:image/jpeg;base64,{b}"}})
wav = base64.b64encode((SP / "sonda_limpia.wav").read_bytes()).decode()
# dialecto DashScope: audio como data-URI en audio_url
contenido.append({"type": "audio_url",
                  "audio_url": {"url": f"data:audio/wav;base64,{wav}"}})

for modelo in ("qwen3.8-max-preview", "qwen3.7-plus"):
    body = json.dumps({"model": modelo, "max_tokens": 1500,
                       "messages": [{"role": "user",
                                     "content": contenido}]}).encode()
    req = urllib.request.Request(
        BASE + "/chat/completions", data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=240) as r:
            d = json.loads(r.read())
        texto = d["choices"][0]["message"].get("content") or "[vacio]"
        print(f"== {modelo}: ACEPTA AUDIO ==")
        print(texto[:600])
    except urllib.error.HTTPError as e:
        cuerpo = e.read().decode("utf-8", "replace")[:200]
        print(f"== {modelo}: HTTP {e.code} — {cuerpo}")
    except Exception as e:
        print(f"== {modelo}: {type(e).__name__}: {str(e)[:150]}")
    print()
