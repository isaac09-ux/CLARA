# -*- coding: utf-8 -*-
"""¿El endpoint OpenAI-compat de AI Studio respeta 'detail' para subir el
patch budget de Gemma 4? usage.prompt_tokens delata el budget real:
~280 tokens/img = default, ~1120 = high. Investigación de Isaac 2026-07-31."""
import base64
import json
import os
import sys
import urllib.request
import winreg
from pathlib import Path

import cv2

sys.stdout.reconfigure(encoding="utf-8")
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
    KEY = winreg.QueryValueEx(h, "GEMINI_API_KEY")[0]
URL = ("https://generativelanguage.googleapis.com/v1beta/openai"
       "/chat/completions")
F = Path(r"C:\Users\isaac\CLARA\out\scout_20260712_p1"
         r"\frames_careo_1a1\control_f1422\f04.jpg")


def llamar(b64, detail=None):
    img = {"url": f"data:image/jpeg;base64,{b64}"}
    if detail:
        img["detail"] = detail
    body = {"model": "gemma-4-26b-a4b-it", "max_tokens": 30,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": img},
                {"type": "text", "text": "¿Qué deporte es? Una palabra."},
            ]}]}
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    u = d.get("usage", {})
    return u.get("prompt_tokens"), (d["choices"][0]["message"]["content"]
                                    or "").strip()[:30]


crudo = base64.b64encode(F.read_bytes()).decode()
img = cv2.imread(str(F))
chico = cv2.resize(img, (1056, 576))
b64_chico = base64.b64encode(
    cv2.imencode(".jpg", chico, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]).decode()

for nombre, b64, det in [("1080p sin detail", crudo, None),
                         ("1080p detail=high", crudo, "high"),
                         ("1080p detail=low", crudo, "low"),
                         ("1056x576 (div48) sin detail", b64_chico, None)]:
    try:
        toks, resp = llamar(b64, det)
        print(f"{nombre:30s} prompt_tokens={toks}  resp={resp}")
    except Exception as e:
        print(f"{nombre:30s} ERROR {str(e)[:80]}")
