# -*- coding: utf-8 -*-
"""careo_muse_video.py — el examen de muse-spark-1.2 en SU cancha: VIDEO.

Gemelo de careo_juez_video.py (mismos casos, mismos clips, mismo prompt)
pero contra el Meta Model API en formato OpenAI-compatible. El esquema
de video se descubrió empíricamente 2026-08-07: item `video_url` con
data-URI base64 — la extensión estándar de OpenAI.

En frames muse dio 3/11 JUEGO · 11/11 CHATARRA (14/22). El hándicap
frames-vs-video está medido en ~4-6 pts para modelos temporales: este
careo mide si el nativo de video recupera esos puntos.

Reanudable (checkpoint por caso). Salida: careo_muse_video.json.
"""
import base64
import json
import subprocess
import sys
import time
import urllib.request
import winreg
from pathlib import Path

sys.path.insert(0, r"C:\Users\isaac\CLARA\scratchpad")
sys.stdout.reconfigure(encoding="utf-8")

BASE = Path("out/scout_20260712_p1")
VIDEO = "data/videos/20260712_p1_kioto-izq_ensalada-der_clara.mp4"
MODELO = "muse-spark-1.2"
URL = "https://api.meta.ai/v1/chat/completions"
CLIPS = BASE / "clips_careo"
SALIDA = BASE / "careo_muse_video.json"
N_CONTROL = N_SONDA = 15

import os
KEY = os.environ.get("META_API_KEY")
if not KEY:
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
        KEY = winreg.QueryValueEx(h, "META_API_KEY")[0]

PROMPT = (
    "Clip de voleibol de 3 segundos. Hacia la MITAD del clip, ¿alguna "
    "jugadora hace contacto con el balón? Responde SOLO este JSON: "
    '{"contact": bool, "contact_type": "hard|soft|none", '
    '"action": "serve|reception|set|attack|block|dig|none", '
    '"description": "una frase"}')

# ── casos: idénticos al careo del titular (funciones COPIADAS de
# careo_juez_video.py — importarlas ejecutaría su examen completo, que
# corre a nivel de módulo y además pide GEMINI_API_KEY) ──
RADIO_M = 1.5
VENTANA_F = 90


def _dataset():
    d = json.loads((BASE / "scouting_data_enriched.json").read_text(
        encoding="utf-8"))
    fps = d["fps"]
    touches = sorted(d["touches"], key=lambda t: t["frame"])
    t_frames = [t["frame"] for t in touches]
    paso = max(1, len(touches) // N_CONTROL)
    controles = touches[::paso][:N_CONTROL]
    jugadoras = {}
    for tr in d.get("track_samples", []):
        for s in tr.get("samples", []):
            if s.get("court_x") is not None:
                jugadoras.setdefault(s["frame"], []).append(
                    (s["court_x"], s["court_y"]))
    import bisect
    sondas, ultimo = [], -10**9
    for b in d.get("ball_track", []):
        f, bx, by = b.get("frame"), b.get("court_x"), b.get("court_y")
        if f is None or bx is None or f - ultimo < 240:
            continue
        i = bisect.bisect_left(t_frames, f - VENTANA_F)
        con_toque = i < len(t_frames) and t_frames[i] <= f + VENTANA_F
        if con_toque:
            continue
        cerca = any((bx - px) ** 2 + (by - py) ** 2 <= RADIO_M ** 2
                    for px, py in jugadoras.get(f, []))
        if cerca:
            sondas.append({"frame": f})
            ultimo = f
        if len(sondas) >= N_SONDA:
            break
    casos = ([{"tipo": "control", "frame": t["frame"],
               "seq": t.get("seq_in_rally")} for t in controles]
             + [{"tipo": "sonda", **s} for s in sondas])
    return casos, fps


def _cortar(frame, fps, destino):
    if destino.exists():
        return True
    t0 = max(0.0, frame / fps - 1.5)
    r = subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{t0:.2f}", "-t", "3", "-i", VIDEO,
         "-vf", "scale=640:-2", "-c:v", "libx264", "-crf", "30", "-an",
         str(destino)], capture_output=True)
    return r.returncode == 0 and destino.exists()


def _juzgar(ruta, reintentos=5):
    b64 = base64.b64encode(ruta.read_bytes()).decode()
    body = {
        "model": MODELO, "max_tokens": 6000, "temperature": 0.2,
        "messages": [{"role": "user", "content": [
            {"type": "video_url",
             "video_url": {"url": f"data:video/mp4;base64,{b64}"}},
            {"type": "text", "text": PROMPT}]}],
    }
    for i in range(reintentos):
        t0 = time.time()
        req = urllib.request.Request(
            URL, data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {KEY}"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read())
            texto = d["choices"][0]["message"].get("content") or ""
            ms = int((time.time() - t0) * 1000)
            j = texto[texto.find("{"):texto.rfind("}") + 1]
            return {**json.loads(j), "ms": ms}
        except urllib.error.HTTPError as e:
            if e.code == 429 and i < reintentos - 1:
                time.sleep(15 * (i + 1))
                continue
            return {"error": f"HTTP {e.code}"}
        except Exception as ex:
            return {"error": str(ex)[:100]}
    return {"error": "reintentos agotados"}


casos, fps = _dataset()
if SALIDA.exists():
    previo = {c["frame"]: c for c in
              json.loads(SALIDA.read_text(encoding="utf-8"))["casos"]}
    for c in casos:
        if c["frame"] in previo and "juez" in previo[c["frame"]]:
            c["juez"] = previo[c["frame"]]["juez"]
    print(f"[resume] {sum(1 for c in casos if 'juez' in c)}/{len(casos)}",
          flush=True)

print(f"{len(casos)} casos ({N_CONTROL} controles + {len(casos)-N_CONTROL} "
      f"sondas) → {MODELO} VIDEO", flush=True)
for i, c in enumerate(casos):
    if "juez" in c:
        continue
    clip = CLIPS / f"{c['tipo']}_f{c['frame']}.mp4"
    if not _cortar(c["frame"], fps, clip):
        c["juez"] = {"error": "corte falló"}
        continue
    c["juez"] = _juzgar(clip)
    SALIDA.write_text(json.dumps({"modelo": MODELO, "casos": casos},
                                 ensure_ascii=False), encoding="utf-8")
    j = c["juez"]
    print(f"  [{i+1}/{len(casos)}] {c['tipo']} f{c['frame']}: "
          f"contact={j.get('contact')} {j.get('contact_type')} "
          f"{j.get('action')} {j.get('error', '')}", flush=True)

ctrl = [c for c in casos if c["tipo"] == "control" and "error" not in c["juez"]]
snd = [c for c in casos if c["tipo"] == "sonda" and "error" not in c["juez"]]
conf = sum(1 for c in ctrl if c["juez"].get("contact"))
hall = [c for c in snd if c["juez"].get("contact")]
suaves = [c for c in hall if c["juez"].get("contact_type") == "soft"]
print(f"\nCONTROLES confirmados: {conf}/{len(ctrl)} (sensibilidad en VIDEO; "
      f"en frames dio 3/11)")
print(f"SONDAS con contacto hallado: {len(hall)}/{len(snd)} "
      f"— de ellos SUAVES: {len(suaves)}")
