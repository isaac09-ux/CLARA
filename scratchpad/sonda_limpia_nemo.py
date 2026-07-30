# -*- coding: utf-8 -*-
"""La misma sonda de oídos neutra, ahora a nemotron-nano-omni (:free)."""
import base64
import json
import sys
import urllib.request
import winreg
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
SP = Path(r"C:\Users\isaac\CLARA\scratchpad")

with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
    key = winreg.QueryValueEx(h, "OPENROUTER_API_KEY")[0]

contenido = [{"type": "text", "text": (
    "Te doy 4 imágenes y un clip de audio del mismo momento. PRIMERO "
    "lista TODO lo que se OYE en el audio (cada sonido, en orden). "
    "DESPUÉS describe qué se ve. NO asumas que los sonidos corresponden "
    "a lo visible — si un sonido no calza con lo que ves, dilo.")}]
for i in range(4):
    b = base64.b64encode((SP / f"fr_limpio_{i}.jpg").read_bytes()).decode()
    contenido.append({"type": "image_url",
                      "image_url": {"url": f"data:image/jpeg;base64,{b}"}})
wav = base64.b64encode((SP / "sonda_limpia.wav").read_bytes()).decode()
contenido.append({"type": "input_audio",
                  "input_audio": {"data": wav, "format": "wav"}})
body = json.dumps({
    "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "max_tokens": 3000,
    "messages": [{"role": "user", "content": contenido}]}).encode()
req = urllib.request.Request(
    "https://openrouter.ai/api/v1/chat/completions", data=body,
    method="POST", headers={"Content-Type": "application/json",
                            "Authorization": f"Bearer {key}"})
try:
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    msg = d["choices"][0]["message"]
    texto = msg.get("content") or ""
    if not texto and msg.get("reasoning"):
        texto = "[solo reasoning] " + msg["reasoning"][-500:]
    print(texto[:1100])
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read().decode("utf-8", "replace")[:300])
