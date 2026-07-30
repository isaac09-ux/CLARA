# -*- coding: utf-8 -*-
"""
careo_mimo_omni.py — El JUEZ CON OÍDOS: mimo-v2.5 con frames + AUDIO por
ventana (batería congelada de 22). Primera audición audio+visión de la
historia de la casa (2026-07-30; el sueño muse-spark en créditos Xiaomi).

Compara contra su propio 17/22 de solo-ojos. fps SIEMPRE del scouting.
Salida compatible con verdad_final_y_rescore (careo_frames_*_TAG.json).
"""
import base64
import json
import subprocess
import sys
import time
import urllib.request
import winreg
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
BASE = RAIZ / "out/scout_20260712_p1"
VIDEO = RAIZ / "data/videos/20260712_p1_kioto-izq_ensalada-der_clara.mp4"
BATERIA = RAIZ / "scratchpad/bateria_v3_congelada.json"
FRAMES = BASE / "frames_careo_v2"
SALIDA = BASE / "careo_frames_mimo-v25-omni_v3hd_omni.json"
WAV_DIR = RAIZ / "scratchpad/wavs_omni"
# Generalizado (2026-07-30): OMNI_MODEL/OMNI_BASE/OMNI_KEYNAME por env —
# el mismo examen de oídos+ojos para cualquier omni OpenAI-compatible.
import os
MODELO = os.environ.get("OMNI_MODEL", "mimo-v2.5")
API_BASE = os.environ.get("OMNI_BASE", "https://api.xiaomimimo.com/v1")
_KEYNAME = os.environ.get("OMNI_KEYNAME", "LUCIA_LLM_API_KEY")
_slug = MODELO.split("/")[-1].replace(".", "").replace(":", "_")
SALIDA = BASE / f"careo_frames_{_slug}-omni_v3hd_omni.json"

with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
    KEY = winreg.QueryValueEx(h, _KEYNAME)[0]

sc = json.loads((BASE / "scouting_data.json").read_text(encoding="utf-8"))
FPS = sc.get("fps") or 59.988

PROMPT = (
    "Estas 12 imágenes consecutivas (~1.5s antes y después del momento "
    "central) Y este clip de AUDIO son el MISMO instante de un partido de "
    "voleibol. Usa AMBOS sentidos: el golpe seco del balón confirma "
    "contacto; el silbato del árbitro suele marcar pausa entre jugadas. "
    "Pregunta: ¿alguna jugadora hace un TOQUE DE JUEGO al balón (saque, "
    "recepción, acomodo, remate, bloqueo o defensa)? NO cuentan: agarrar "
    "el balón, botes antes del saque, balón en la red, patadas fuera de "
    "jugada, balón muerto o rodando, pases entre rallies. El golpe con "
    "el pie DENTRO de jugada SÍ es legal. Responde SOLO JSON: "
    '{"contact": true/false, "contact_type": "hard"|"soft"|"none", '
    '"action": "serve"|"reception"|"set"|"attack"|"block"|"dig"|"none", '
    '"visibility": "clear"|"partial"|"poor", "description": "una frase"}'
)


def wav_de(frame):
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    out = WAV_DIR / f"f{frame}.wav"
    if not out.exists():
        t0 = max(0.0, frame / FPS - 1.5)
        subprocess.run(["ffmpeg", "-y", "-ss", f"{t0:.3f}", "-i", str(VIDEO),
                        "-t", "3", "-vn", "-ac", "1", "-ar", "16000",
                        "-f", "wav", str(out)],
                       capture_output=True)
    return out


def juzgar(win_id, frame):
    d = FRAMES / win_id
    imgs = sorted(d.glob("f*.jpg"))[:12]
    contenido = [{"type": "text", "text": PROMPT}]
    for p in imgs:
        b = base64.b64encode(p.read_bytes()).decode()
        contenido.append({"type": "image_url",
                          "image_url": {"url": f"data:image/jpeg;base64,{b}"}})
    wav = wav_de(frame)
    contenido.append({"type": "input_audio", "input_audio": {
        "data": base64.b64encode(wav.read_bytes()).decode(),
        "format": "wav"}})
    body = json.dumps({"model": MODELO, "max_tokens": 2500,
                       "temperature": 0.1,
                       "messages": [{"role": "user",
                                     "content": contenido}]}).encode()
    for intento in range(3):
        req = urllib.request.Request(
            "https://api.xiaomimimo.com/v1/chat/completions", data=body,
            method="POST", headers={"Content-Type": "application/json",
                                    "Authorization": f"Bearer {KEY}"})
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                resp = json.loads(r.read())
            texto = resp["choices"][0]["message"]["content"] or ""
            a, b2 = texto.find("{"), texto.rfind("}")
            if a >= 0:
                return json.loads(texto[a:b2 + 1]), None
            return None, "sin_json"
        except Exception as e:
            err = f"{type(e).__name__}"
            time.sleep(8 * (intento + 1))
    return None, err


bateria = json.loads(BATERIA.read_text(encoding="utf-8"))
vents = bateria.get("windows") or bateria.get("findings") or []
casos = {}
if SALIDA.exists():
    casos = json.loads(SALIDA.read_text(encoding="utf-8")).get("casos", {})
for i, w in enumerate(vents, 1):
    wid = w.get("window_id")
    if wid in casos:
        continue
    frame = int(wid.split("_f")[1])
    dic, err = juzgar(wid, frame)
    if dic:
        casos[wid] = dic
        print(f"[{i}/{len(vents)}] {wid}: {dic.get('contact')} "
              f"{dic.get('contact_type')} {dic.get('action')}", flush=True)
    else:
        casos[wid] = {"error": err}
        print(f"[{i}/{len(vents)}] {wid}: ERROR {err}", flush=True)
    SALIDA.write_text(json.dumps({"modelo": f"{MODELO}+audio",
                                  "casos": casos}, ensure_ascii=False,
                                 indent=2), encoding="utf-8")
print(f"listo: {SALIDA}")
