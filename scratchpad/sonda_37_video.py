# -*- coding: utf-8 -*-
"""sonda_37_video.py — clip real de 5 s al 3.7-flash y su gemelo EAP de video.

Pedido de Isaac (2026-08-15): "mándale un vid a 3.7". Sonda, no examen:
1 clip (el control JUEGO firmado: toque de colocadora en t~1.0-1.1 s,
consenso 4 jueces + ojo humano). Va por la key PAGADA (no entrena).
El muestreo real se mide por promptTokenCount (~258 tokens/fotograma en
la linea Gemini 3), no preguntandole al modelo.
"""
import base64
import json
import time
import urllib.error
import urllib.request
import winreg
from pathlib import Path

CLIP = Path(r"C:\Users\isaac\CLARA\scratchpad\sonda_37_control.mp4")
SALIDA = Path(r"C:\Users\isaac\CLARA\scratchpad\sonda_37_video_resultados.json")

with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
    KEY = winreg.QueryValueEx(h, "GEMINI_API_KEY")[0]

MODELOS = ["gemini-3.7-flash", "gemini-3.7-flash-video-understanding-eap"]

PROMPT = (
    "Clip de voleibol de 5 segundos. Pregunta: ¿en ALGÚN momento del clip "
    "una jugadora hace un toque de JUEGO sobre el balón (saque, recepción, "
    "colocada, remate, bloqueo o defensa)? Responde SOLO este JSON: "
    '{"contact": true|false, "t_del_toque_s": numero con decimales o null, '
    '"action": "serve|reception|set|attack|block|dig|none", '
    '"rally_vivo": true|false, "visibility": "good|partial|poor", '
    '"description": "una frase"}'
)

b64 = base64.b64encode(CLIP.read_bytes()).decode()
res = {}
for modelo in MODELOS:
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{modelo}:generateContent?key={KEY}")
    body = {
        "contents": [{"parts": [
            {"inline_data": {"mime_type": "video/mp4", "data": b64}},
            {"text": PROMPT},          # video ANTES, texto DESPUÉS (manual)
        ]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 2000},
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read())
        lat = round(time.time() - t0, 1)
        uso = d.get("usageMetadata", {})
        texto = "".join(p.get("text", "") for c in d.get("candidates", [])
                        for p in c.get("content", {}).get("parts", []))
        pt = uso.get("promptTokenCount")
        fila = {"latencia_s": lat, "prompt_tokens": pt,
                "fotogramas_estimados": round(pt / 258) if pt else None,
                "respuesta": texto[:600]}
        print(f"{modelo}:\n  {lat}s · prompt_tokens={pt} "
              f"(~{fila['fotogramas_estimados']} fotogramas)\n  {texto[:250]}",
              flush=True)
    except urllib.error.HTTPError as e:
        fila = {"error": f"HTTP {e.code}: "
                + e.read().decode("utf-8", "replace")[:200]}
        print(f"{modelo}: {fila['error']}", flush=True)
    res[modelo] = fila
    time.sleep(2)

SALIDA.write_text(json.dumps(res, ensure_ascii=False, indent=2),
                  encoding="utf-8")
print("guardado", SALIDA, flush=True)
