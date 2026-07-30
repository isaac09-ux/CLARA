# -*- coding: utf-8 -*-
"""Sonda de oídos NEUTRA sobre el video de cancha única de Isaac."""
import base64
import json
import subprocess
import sys
import urllib.request
import winreg
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
SP = Path(r"C:\Users\isaac\CLARA\scratchpad")
VID = SP / "vid_isaac_oidos.mp4"

subprocess.run(["ffmpeg", "-y", "-ss", "298", "-i", str(VID), "-t", "5",
                "-vn", "-ac", "1", "-ar", "16000", "-f", "wav",
                str(SP / "sonda_limpia.wav")], capture_output=True)
for i in range(4):
    t = 298 + i * 1.5
    subprocess.run(["ffmpeg", "-y", "-ss", str(t), "-i", str(VID),
                    "-frames:v", "1", "-vf", "scale=640:-2",
                    str(SP / f"fr_limpio_{i}.jpg")], capture_output=True)

with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
    key = winreg.QueryValueEx(h, "LUCIA_LLM_API_KEY")[0]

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
body = json.dumps({"model": "mimo-v2.5", "max_tokens": 3000,
                   "messages": [{"role": "user",
                                 "content": contenido}]}).encode()
req = urllib.request.Request(
    "https://api.xiaomimimo.com/v1/chat/completions", data=body,
    method="POST", headers={"Content-Type": "application/json",
                            "Authorization": f"Bearer {key}"})
with urllib.request.urlopen(req, timeout=240) as r:
    d = json.loads(r.read())
print(d["choices"][0]["message"]["content"][:1000])
