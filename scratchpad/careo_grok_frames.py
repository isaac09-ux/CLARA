"""Careo de Grok 4.5 como juez de video — vara completa por FRAMES.

Grok 4.5 no acepta video en OpenRouter (input: text, image, file — censo
2026-07-20), así que va por la tubería de frames del sondeo Kimi: 8 frames
a 640px por ventana. Misma vara que el titular: 22 ventanas de p1
(15 controles = verdad del detector, 7 sondas = veredicto humano 5/5).

CAVEAT declarado: frames muestreados ≠ clip completo — el careo mide al
modelo EN ESTA TUBERÍA, la misma que usaría cualquier juez imagen-only
(Cosmos-Reason local incluido). Primera sonda (f9775, colocada): FALLÓ.

Checkpoint por ventana en careo_grok_frames.json; costo ~$0.011/dictamen.
"""
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Override por env (2026-07-25): cualquier endpoint OpenAI-compatible
# (Qwen Token Plan, etc.) via CAREO_BASE_URL + CAREO_API_KEY.
KEY = (os.environ.get("CAREO_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
       or sys.exit("falta CAREO_API_KEY u OPENROUTER_API_KEY"))
URL = (os.environ.get("CAREO_BASE_URL", "https://openrouter.ai/api/v1")
       + "/chat/completions")
# Modelo por argv (2026-07-21): el careo por frames ya es harness multi-juez.
MODELO = sys.argv[1] if len(sys.argv) > 1 else "x-ai/grok-4.5"
BASE = Path("out/scout_20260712_p1")
# Lección Maverick (2026-07-30, regla v4.1 #2): la batería del examen debe
# ser un SNAPSHOT CONGELADO — el findings vivo muta con cada corrida del
# juez (la Fase D lo dejó en 15 ventanas y contaminó un examen). Default:
# la batería congelada de 22; CAREO_FINDINGS la sobreescribe si hace falta.
FINDINGS = Path(os.environ.get(
    "CAREO_FINDINGS", "scratchpad/bateria_v3_congelada.json"))
_slug = MODELO.split("/")[-1].replace(":", "_").replace(".", "")
SALIDA = BASE / (f"careo_frames_{_slug}.json" if len(sys.argv) > 1
                 else "careo_grok_frames.json")
# Tuberia parametrizable (2026-07-25, experimento de honestidad de Isaac):
# CAREO_N_FRAMES / CAREO_SCALE / CAREO_FRAMES_DIR / CAREO_TAG permiten medir
# si los reprobados eran input-limited (frames 640x8 borrosos) o model-limited.
FRAMES_BASE = BASE / os.environ.get("CAREO_FRAMES_DIR", "frames_careo_grok")
N_FRAMES = int(os.environ.get("CAREO_N_FRAMES", "8"))
_SCALE = os.environ.get("CAREO_SCALE", "640")
_CLIP_S = float(os.environ.get("CAREO_CLIP_S", "3"))
_TAG = os.environ.get("CAREO_TAG", "")
if _TAG:
    SALIDA = SALIDA.with_name(SALIDA.stem + f"_{_TAG}.json")

if os.environ.get("CAREO_V4"):
    # PROMPT v4 (2026-08-10, hallazgo de Isaac firmando el pool): la v3
    # anclaba la pregunta a "hacia la MITAD de la secuencia" y con eso
    # CASTIGABA AL JUEZ PRECISO — mimo contestó "no" en una ventana
    # explicando que "el remate se realiza en el penúltimo fotograma". Vio
    # el toque y obedeció la pregunta; nosotros lo contamos como fallo de
    # recall. El ancla existía para no re-pagar la misma jugada
    # (sep_min_f), y eso se resuelve MEJOR pidiendo el número de fotograma:
    # el juez reporta DÓNDE ocurrió y NOSOTROS decidimos si cuenta.
    PROMPT = (
        f"Estos son {N_FRAMES} fotogramas consecutivos (en orden, numerados "
        f"1 a {N_FRAMES}) de un clip de voleibol. Pregunta: ¿en ALGÚN "
        "momento de la secuencia alguna jugadora ejecuta un TOQUE DE JUEGO "
        "del rally (saque, recepción, acomodo/colocada, remate, bloqueo o "
        "defensa)? NO cuentan como toque de juego: agarrar o cargar el "
        "balón, botes pre-saque, balón tocando la red, patear un balón "
        "muerto, balón rodando, festejos, o pasarse el balón entre rallies. "
        "Si el rally está vivo pero NINGÚN contacto es visible dentro de "
        'estos fotogramas, responde contact=false y rally_vivo=true. '
        "Responde SOLO este JSON: "
        '{"contact": bool, "frame_del_toque": int, "rally_vivo": bool, '
        '"contact_type": "hard|soft|none", '
        '"action": "serve|reception|set|attack|block|dig|none", '
        '"visibility": "clear|partial|poor", "description": "una frase"}. '
        "frame_del_toque es el número (1-based) del fotograma donde ocurre "
        "el contacto, o 0 si no hay.")
elif os.environ.get("CAREO_V3"):
    # EXAMEN v3 (2026-07-26, tras el barrido de verdad humana de Isaac):
    # pregunta PRECISA de toque DE JUEGO — la vieja pregunta literal
    # ("¿hace contacto?") contaba agarrar/botes/red como acierto.
    PROMPT = (
        f"Estos son {N_FRAMES} fotogramas consecutivos (en orden) de un "
        "clip de voleibol de 3 segundos. Pregunta: hacia la MITAD de la "
        "secuencia, ¿alguna jugadora ejecuta un TOQUE DE JUEGO del rally "
        "(saque, recepción, acomodo/colocada, remate, bloqueo o defensa)? "
        "NO cuentan como toque de juego: agarrar o cargar el balón, botes "
        "pre-saque, balón tocando la red, patear un balón muerto, balón "
        "rodando, o pasarse el balón entre rallies. Si no puedes "
        "distinguirlo, dilo en visibility. Responde SOLO este JSON: "
        '{"contact": bool, "contact_type": "hard|soft|none", '
        '"action": "serve|reception|set|attack|block|dig|none", '
        '"visibility": "clear|partial|poor", "description": "una frase"}')
else:
    PROMPT = (
        f"Estos son {N_FRAMES} fotogramas consecutivos (en orden, ~0.4s entre "
        "cada uno) de un clip de voleibol de 3 segundos. Hacia la MITAD de la "
        "secuencia, ¿alguna jugadora hace contacto con el balón? Responde SOLO "
        'este JSON: {"contact": bool, "contact_type": "hard|soft|none", '
        '"action": "serve|reception|set|attack|block|dig|none", '
        '"description": "una frase"}')


import re

_PENSAMIENTOS = re.compile(r"<(thought|think)>.*?</\1>", re.DOTALL)


def _parsear_json(texto):
    """Parser robusto (2026-07-31): Gemma 4 razona con <thought> (con
    llaves adentro — sondeo_budget_gemma lo destapó) y envuelve el JSON
    con fences/cola. Primero fuera pensamientos, luego raw_decode desde
    la primera llave (ignora texto posterior)."""
    t = _PENSAMIENTOS.sub("", texto)
    for tag in ("</thought>", "</think>"):
        if tag in t:                      # apertura sin cierre pareado
            t = t.split(tag)[-1]
    t = t.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.startswith("json"):
            t = t[4:]
    a = t.find("{")
    if a < 0:
        raise ValueError("sin JSON en la respuesta")
    obj, _fin = json.JSONDecoder().raw_decode(t[a:])
    return obj


def frames_de(clip, wid):
    destino = FRAMES_BASE / wid
    destino.mkdir(parents=True, exist_ok=True)
    listos = sorted(destino.glob("f*.jpg"))
    if len(listos) >= N_FRAMES:
        return listos[:N_FRAMES]
    # CANDADO ANTI-UPSCALE (2026-08-09, orden de Isaac "todo a resolución
    # real, nada de upscale"): antes era `scale={_SCALE}:-2` a secas, así que
    # un clip de 640×360 salía "HD 960" — interpolación pura sobre
    # información ya tirada. `min(iw,S)` solo puede BAJAR de escala.
    # CAREO_CLIP_S (2026-08-10): la duración del clip dejó de estar clavada
    # en 3 s. Isaac notó firmando el pool que los jueces decían "no" con la
    # jugada cortada; con 5 s el toque cabe con holgura. La densidad
    # temporal se sostiene en N_FRAMES/CLIP_S fps.
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(clip), "-vf",
         f"fps={N_FRAMES}/{_CLIP_S:g},scale='min(iw,{_SCALE})':-2",
         "-q:v", "2", str(destino / "f%02d.jpg")],
        capture_output=True, check=True)
    return sorted(destino.glob("f*.jpg"))[:N_FRAMES]


def juzgar(clip, wid, reintentos=3):
    parts = []
    for f in frames_de(clip, wid):
        b64 = base64.b64encode(f.read_bytes()).decode()
        parts.append({"type": "image_url",
                      "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    parts.append({"type": "text", "text": PROMPT})
    # CAREO_TEMP (2026-07-31, investigación Isaac): Gemma 4 está tuneada
    # a temp 1.0 — medirla a 0.2 la saca de su zona. Default histórico 0.2.
    body = {"model": MODELO,
            "messages": [{"role": "user", "content": parts}],
            "temperature": float(os.environ.get("CAREO_TEMP", "0.2")),
            "max_tokens": 6000}
    # CAREO_REASONING=low|medium|high (2026-07-26): esfuerzo explicito.
    # OpenAI-compat estandar (Google nativo y OpenRouter lo aceptan);
    # endpoints que no lo soporten lo ignoran o 400ean — medir, no asumir.
    _re = os.environ.get("CAREO_REASONING")
    if _re:
        body["reasoning_effort"] = _re
    # CAREO_EXTRA_BODY (2026-08-11): campos extra del proveedor. Nació para
    # el candado de menores en OpenRouter — {"provider":{"data_collection":
    # "deny"}} restringe la petición a proveedores que NO recolectan datos.
    # Va aquí y no hardcodeado porque cada carril tiene su propio dialecto.
    _extra = os.environ.get("CAREO_EXTRA_BODY")
    if _extra:
        body.update(json.loads(_extra))
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {KEY}"})
    for i in range(reintentos):
        t0 = time.time()
        try:
            with urllib.request.urlopen(
                    req, timeout=int(os.environ.get("CAREO_TIMEOUT",
                                                    "180"))) as r:
                d = json.loads(r.read())
            _msg = d["choices"][0]["message"]
            texto = _msg.get("content") or ""
            # RAZONADORES (2026-08-09): nemotron perdía 27% de las ventanas
            # con "sin JSON en la respuesta". Llamado directo SÍ contesta bien
            # -> el fallo es intermitente: cuando el razonamiento se come el
            # presupuesto, `content` llega vacío y el dictamen queda dentro de
            # `reasoning_content`. El parser solo miraba content y tiraba la
            # ventana. Ahora la busca también ahí antes de rendirse.
            if not texto.strip():
                texto = (_msg.get("reasoning_content")
                         or _msg.get("reasoning") or "")
            uso = d.get("usage", {})
            # CANDADO DE TRUNCADO (2026-08-16): hermano del de ceguera. Un
            # razonador que quema el presupuesto pensando devuelve content
            # VACIO con finish_reason='length' — y el marcador que sale de
            # ahi mide NUESTRO techo de tokens, no al modelo. Paso dos veces
            # (nemotron-lightning 08-12: 2/6 falso; qwen3.8-27b 08-16: 10/22
            # rotas y 1/15 falso). No se puntua: se grita y se pide perilla.
            if (d["choices"][0].get("finish_reason") == "length"
                    and not (_msg.get("content") or "").strip()):
                print(f"  ⚠ TRUNCADO: el razonamiento se comió los "
                      f"{uso.get('completion_tokens')} tokens y content quedó "
                      f"vacío. FICHA NULA: apaga el pensamiento "
                      f"(CAREO_EXTRA_BODY con reasoning.enabled=false) o sube "
                      f"max_tokens — no reportes este score", flush=True)
            # CANDADO DE CEGUERA (2026-08-09): el gateway de Aliyun acepta
            # partes image_url para modelos TEXTO-ONLY y las TIRA EN SILENCIO
            # (sin 400). El modelo entonces contesta JSON bien formado, sin
            # errores y perfectamente puntuable... a ciegas. Así entró
            # deepseek-v4-flash-0731 al expediente con 0/11/11 (recall 0,
            # especificidad 1.0 — la firma exacta del ciego que dice "no").
            # Huella: N frames a 960px cuestan miles de tokens de prompt; el
            # texto solo cuesta ~60. Se guarda y se grita.
            pt = (uso.get("prompt_tokens")
                  or uso.get("input_tokens")
                  or (uso.get("prompt_tokens_details") or {}).get("text_tokens"))
            ciego = isinstance(pt, int) and pt < 60 * N_FRAMES
            if ciego:
                print(f"  ⚠ CEGUERA: prompt_tokens={pt} con {N_FRAMES} frames "
                      f"— el modelo NO recibió las imágenes; la ficha no vale",
                      flush=True)
            return {**_parsear_json(texto),
                    "ms": int((time.time() - t0) * 1000),
                    "cost": uso.get("cost"),
                    "prompt_tokens": pt,
                    **({"CIEGO": True} if ciego else {})}
        except urllib.error.HTTPError as e:
            # 5xx tambien es transitorio (los 503 de Gemini con varios
            # procesos en paralelo) — se reintenta igual que el 429.
            # Y el 404: NIM lo tira transitorio en despliegues de dia uno
            # (medido 08-12 con nemotron-lightning: 404,404 → 8/8 OK).
            if (e.code in (404, 429) or 500 <= e.code < 600) and i < reintentos - 1:
                time.sleep(20 * (i + 1))
                continue
            return {"error": f"HTTP {e.code}"}
        except Exception as ex:
            # RED TRANSITORIA (2026-08-09): un corte de DNS a media corrida
            # tumbó 62 ventanas de 150 con `getaddrinfo failed`, porque solo
            # se reintentaba ante 429 y cualquier otra excepción se daba por
            # perdida al primer intento. Un examen de horas no puede morir
            # por un parpadeo de red: se reintenta con espera creciente.
            msg = str(ex)
            transitoria = any(s in msg for s in (
                "getaddrinfo", "timed out", "Remote end closed",
                "Connection reset", "connection attempt failed",
                "Temporary failure", "urlopen error"))
            if transitoria and i < reintentos - 1:
                time.sleep(15 * (i + 1))
                continue
            return {"error": msg[:120]}
    return {"error": "reintentos agotados"}


def main():
    findings = json.loads(FINDINGS.read_text(encoding="utf-8"))
    clips_dir = BASE / findings["clips_dir"]
    ventanas = [w for w in findings["windows"]
                if isinstance(w.get("juez"), dict) and "error" not in w["juez"]]

    estado = json.loads(SALIDA.read_text(encoding="utf-8")) if SALIDA.exists() else {}
    casos = estado.setdefault("casos", {})

    pend = [w for w in ventanas
            if not (isinstance(casos.get(w["window_id"]), dict)
                    and "error" not in casos[w["window_id"]])]
    print(f"### {MODELO} por frames — {len(pend)} por juzgar", flush=True)
    # RITMO DEL CARRIL (2026-08-11, petición de Isaac "que cada corrida lleve
    # su ritmo"): pausa entre ventanas, tomada de carriles.json. El Token Plan
    # nos dio 60/60 HTTP 429 corriendo a toda velocidad y 60/60 OK con pausa.
    _ritmo = float(os.environ.get("CAREO_RITMO_S", "0"))
    for i, w in enumerate(pend):
        wid = w["window_id"]
        if _ritmo and i:
            time.sleep(_ritmo)
        casos[wid] = juzgar(clips_dir / f"{wid}.mp4", wid)
        SALIDA.write_text(json.dumps(estado, ensure_ascii=False, indent=1),
                          encoding="utf-8")
        m = casos[wid]
        print(f"  [{i + 1}/{len(pend)}] {wid} ({w['tipo']}): "
              f"{m.get('contact')} {m.get('contact_type')} {m.get('action')} "
              f"{m.get('error', '')}", flush=True)

    ctrl = [w for w in ventanas if w["tipo"] == "control"]
    snd = [w for w in ventanas if w["tipo"] == "sonda"]
    ok = lambda w: (isinstance(casos.get(w["window_id"]), dict)
                    and "error" not in casos[w["window_id"]])
    sens = sum(1 for w in ctrl if ok(w) and casos[w["window_id"]].get("contact"))
    hall = sum(1 for w in snd if ok(w) and casos[w["window_id"]].get("contact"))
    rotas = sum(1 for w in ventanas if not ok(w))
    costo = sum(c.get("cost") or 0 for c in casos.values()
                if isinstance(c, dict))
    ciegas = sum(1 for c in casos.values()
                 if isinstance(c, dict) and c.get("CIEGO"))
    print(f"\n=== {MODELO} (frames): sens {sens}/{len(ctrl)} · "
          f"sondas {hall}/{len(snd)} · rotas {rotas} · costo ${costo:.3f} ===")
    if ciegas:
        print(f"### FICHA NULA: {ciegas}/{len(ventanas)} ventanas sin imagen "
              f"(modelo texto-only vía gateway permisivo). NO puntuar. "
              f"Corre scratchpad/oraculo_vision.py antes de volver a gastar.")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
