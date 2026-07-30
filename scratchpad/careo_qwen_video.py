# -*- coding: utf-8 -*-
"""
careo_qwen_video.py — qwen3.8-max-preview en VIDEO NATIVO (Token Plan
soporta video_url/video, descubierto 2026-07-30). Batería congelada de 22;
clips ya cortados en out/scout_20260712_p1/clips_careo. Compara contra su
17/22 de frames (¿el handicap temporal escondía puntos... o alucina, como
predice Isaac?). Sonda de dialecto integrada: intenta video_url data-URI
y cae a type "video" (lista de frames) si el primero no pasa.
"""
import base64
import json
import sys
import time
import urllib.request
import winreg
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
BASE_OUT = RAIZ / "out/scout_20260712_p1"
CLIPS = BASE_OUT / "clips_careo"
FRAMES = BASE_OUT / "frames_careo_v2"
BATERIA = RAIZ / "scratchpad/bateria_v3_congelada.json"
SALIDA = BASE_OUT / "careo_frames_qwen38-video_v3video.json"
API = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1/chat/completions"
MODELO = "qwen3.8-max-preview"

key = None
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
    for nombre in ("QWEN_API_KEY", "DASHSCOPE_API_KEY"):
        try:
            key = winreg.QueryValueEx(h, nombre)[0]
            break
        except OSError:
            continue

PROMPT = (
    "Este clip (~3s) muestra un momento de un partido de voleibol. "
    "Pregunta: ¿alguna jugadora hace un TOQUE DE JUEGO al balón (saque, "
    "recepción, acomodo, remate, bloqueo o defensa)? NO cuentan: agarrar "
    "el balón, botes antes del saque, balón en la red, patadas fuera de "
    "jugada, balón muerto o rodando, pases entre rallies. Golpe con el "
    "pie DENTRO de jugada SÍ es legal. Responde SOLO JSON: "
    '{"contact": true/false, "contact_type": "hard"|"soft"|"none", '
    '"action": "serve"|"reception"|"set"|"attack"|"block"|"dig"|"none", '
    '"visibility": "clear"|"partial"|"poor", "description": "una frase"}'
)


def llamar(contenido, max_tokens=1500, reintentos=3):
    body = json.dumps({"model": MODELO, "max_tokens": max_tokens,
                       "temperature": 0.1,
                       "messages": [{"role": "user",
                                     "content": contenido}]}).encode()
    for i in range(reintentos):
        req = urllib.request.Request(API, data=body, method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read())
            return d["choices"][0]["message"].get("content") or "", None
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:150]}"
            if e.code in (429,) or e.code >= 500:
                time.sleep(10 * (i + 1))
                continue
            return None, err
        except Exception as e:
            err = type(e).__name__
            time.sleep(10 * (i + 1))
    return None, err


def contenido_video_url(wid):
    clip = CLIPS / f"{wid}.mp4"
    b = base64.b64encode(clip.read_bytes()).decode()
    return [{"type": "text", "text": PROMPT},
            {"type": "video_url",
             "video_url": {"url": f"data:video/mp4;base64,{b}"}}]


def contenido_video_frames(wid):
    d = FRAMES / wid
    urls = []
    for p in sorted(d.glob("f*.jpg"))[:12]:
        b = base64.b64encode(p.read_bytes()).decode()
        urls.append(f"data:image/jpeg;base64,{b}")
    return [{"type": "text", "text": PROMPT},
            {"type": "video", "video": urls}]


def parsear(texto):
    if not texto:
        return None
    a, b = texto.find("{"), texto.rfind("}")
    if a < 0:
        return None
    try:
        return json.loads(texto[a:b + 1])
    except Exception:
        return None


# sonda de dialecto con la primera ventana
bateria = json.loads(BATERIA.read_text(encoding="utf-8"))
vents = bateria.get("windows") or bateria.get("findings") or []
wid0 = vents[0]["window_id"]
modo = None
for nombre, fabrica in (("video_url", contenido_video_url),
                        ("video-frames", contenido_video_frames)):
    texto, err = llamar(fabrica(wid0))
    if texto and parsear(texto):
        modo = (nombre, fabrica)
        print(f"dialecto que funciona: {nombre}", flush=True)
        break
    print(f"dialecto {nombre}: {err or 'sin JSON'}", flush=True)
if not modo:
    sys.exit("ningún dialecto de video funcionó — se declara")

nombre_modo, fabrica = modo
casos = {}
if SALIDA.exists():
    casos = json.loads(SALIDA.read_text(encoding="utf-8")).get("casos", {})
for i, w in enumerate(vents, 1):
    wid = w["window_id"]
    if wid in casos:
        continue
    texto, err = llamar(fabrica(wid))
    dic = parsear(texto)
    if dic:
        casos[wid] = dic
        print(f"[{i}/22] {wid}: {dic.get('contact')} "
              f"{dic.get('contact_type')} {dic.get('action')}", flush=True)
    else:
        casos[wid] = {"error": err or "sin_json"}
        print(f"[{i}/22] {wid}: ERROR {err or 'sin_json'}", flush=True)
    SALIDA.write_text(json.dumps({"modelo": f"{MODELO}+{nombre_modo}",
                                  "casos": casos}, ensure_ascii=False,
                                 indent=2), encoding="utf-8")
print(f"listo: {SALIDA}")
