# -*- coding: utf-8 -*-
"""sonda_perillas_27b.py — apagar el pensamiento del 27B (o darle cancha).

Tres variantes sobre la MISMA ventana rota, para elegir la barata:
  A  chat_template_kwargs.enable_thinking=false  (dialecto Qwen)
  B  reasoning.enabled=false                     (dialecto OpenRouter)
  C  max_tokens 24000                            (dejarlo pensar)
"""
import base64
import json
import time
import urllib.error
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

WID = "control_f10"   # verdad: JUEGO (saque en el fotograma 1)
parts = [{"type": "text", "text": PROMPT}]
for f in sorted((FR / WID).glob("f*.jpg"))[:12]:
    parts.append({"type": "image_url", "image_url": {
        "url": "data:image/jpeg;base64,"
               + base64.b64encode(f.read_bytes()).decode()}})

VARIANTES = {
    "A_enable_thinking_false": {
        "max_tokens": 6000,
        "chat_template_kwargs": {"enable_thinking": False}},
    "B_reasoning_disabled": {
        "max_tokens": 6000, "reasoning": {"enabled": False}},
    "C_max_tokens_24000": {"max_tokens": 24000},
}

for etq, extra in VARIANTES.items():
    body = {"model": "qwen/qwen3.8-27b", "temperature": 0.2,
            "messages": [{"role": "user", "content": parts}],
            "provider": {"data_collection": "deny"},
            "usage": {"include": True}}
    body.update(extra)
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + K})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.loads(r.read())
        ch = (d.get("choices") or [{}])[0]
        cont = (ch.get("message", {}).get("content") or "").strip()
        uso = d.get("usage", {})
        print(f"{etq}: {round(time.time()-t0,1)}s · finish="
              f"{ch.get('finish_reason')} · completion="
              f"{uso.get('completion_tokens')} · costo={uso.get('cost')}")
        print("   ->", repr(cont[:200]) if cont else "CONTENT VACIO")
    except urllib.error.HTTPError as e:
        print(etq, "HTTP", e.code, e.read().decode("utf-8", "replace")[:150])
    print()
    time.sleep(2)
