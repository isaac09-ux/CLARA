# -*- coding: utf-8 -*-
"""sonda_crudo_27b.py — ¿por que 10/22 salieron "sin JSON"? (regla v4.1 #6:
ante resultado sorprendente, leer las respuestas CRUDAS antes que el marcador).

El harness no persiste el texto literal; esta sonda repite 2 ventanas rotas
tal cual y muestra content, reasoning y finish_reason.
"""
import base64
import json
import time
import urllib.request
import winreg
from pathlib import Path

FR = Path(r"C:\Users\isaac\CLARA\out\scout_20260712_p1\frames_real1920")
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
    K = winreg.QueryValueEx(h, "OPENROUTER_API_KEY")[0]

PROMPT = (
    "Analiza esta secuencia de 12 fotogramas de un partido de voleibol "
    "(0.25 s entre cada uno). Pregunta: ¿alguna jugadora hace un TOQUE DE "
    "JUEGO sobre el balón (saque, recepción, colocada, remate, bloqueo o "
    "defensa) hacia la MITAD de la secuencia? Responde SOLO este JSON: "
    '{"contact": true|false, "contact_type": "hard|soft|none", '
    '"action": "serve|reception|set|attack|block|dig|none", '
    '"visibility": "good|partial|poor", "description": "una frase"}'
)

for wid in ("control_f10", "sonda_f7305"):
    parts = [{"type": "text", "text": PROMPT}]
    for f in sorted((FR / wid).glob("f*.jpg"))[:12]:
        b64 = base64.b64encode(f.read_bytes()).decode()
        parts.append({"type": "image_url",
                      "image_url": {"url": "data:image/jpeg;base64," + b64}})
    body = {"model": "qwen/qwen3.8-27b", "temperature": 0.2,
            "max_tokens": 6000,
            "messages": [{"role": "user", "content": parts}],
            "provider": {"data_collection": "deny"},
            "usage": {"include": True}}
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + K})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message", {})
    uso = d.get("usage", {})
    print(f"=== {wid} · {round(time.time()-t0,1)}s · "
          f"finish={ch.get('finish_reason')} · "
          f"prompt_tokens={uso.get('prompt_tokens')} "
          f"completion={uso.get('completion_tokens')}")
    print("  content   :", repr((msg.get("content") or "")[:300]))
    print("  reasoning :", repr((msg.get("reasoning") or
                                 msg.get("reasoning_content") or "")[:300]))
    print()
    time.sleep(2)
