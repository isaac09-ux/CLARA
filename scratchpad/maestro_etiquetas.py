# -*- coding: utf-8 -*-
"""
maestro_etiquetas.py — Fase 2 del plan Gemma: el MAESTRO etiqueta.

gemini-3.5-flash-lite FLAT (18/22 humano, el campeón por frames) dictamina
cada frame-pack cosechado con el contrato v3 de producción. Checkpoint
JSONL por ventana (reanudable); endpoint nativo OpenAI-compat (créditos
AI Studio que expiran ~08-03 — por eso esta ola corre YA).

Salida por ventana: {"id", "contact", "contact_type", "action",
"visibility", "description", "modelo", "lat"}.
"""
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
# AULA_FRAMES (2026-08-03): la cosecha de rescate vive en su propia
# carpeta para no mezclarse con el corpus congelado de la ola.
import os as _os
FRAMES = Path(_os.environ.get("AULA_FRAMES",
                              RAIZ / "dataset_gemma" / "frames"))
# Fábrica multi-maestro (Isaac 2026-07-30): TODO por env — un script,
# N lanzamientos. Partición determinista md5(id) % N_PART.
import os
MODELO = os.environ.get("AULA_MODELO", "gemini-3.5-flash-lite")
BASE = os.environ.get(
    "AULA_BASE", "https://generativelanguage.googleapis.com/v1beta/openai")
_KEYNAME = os.environ.get("AULA_KEYNAME", "GEMINI_API_KEY")
SALIDA = RAIZ / "dataset_gemma" / os.environ.get(
    "AULA_SALIDA", "etiquetas_maestro.jsonl")


def api_key():
    k = os.environ.get(_KEYNAME)
    if k:
        return k
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
        for nombre in _KEYNAME.split(","):
            try:
                return winreg.QueryValueEx(h, nombre)[0]
            except OSError:
                continue
    raise SystemExit(f"sin key {_KEYNAME}")


KEY = api_key()

PROMPT_V3 = (
    "Eres juez de voleibol. Estas 12 imágenes consecutivas (~1.5s antes y "
    "después del momento central) muestran un momento de un partido. Pregunta: ¿alguna jugadora hace un TOQUE DE "
    "JUEGO al balón (saque, recepción, acomodo/colocación, remate, bloqueo "
    "o defensa)? NO cuentan: agarrar/cargar el balón, botes antes del "
    "saque, balón tocando la red, patear el balón fuera de jugada, balón "
    "muerto o rodando, pases entre rallies. Golpe con el pie DENTRO de "
    "jugada SÍ es legal. Responde SOLO JSON: "
    '{"contact": true/false, "contact_type": "play"|"junk"|"none", '
    '"action": "serve"|"reception"|"set"|"attack"|"block"|"dig"|null, '
    '"visibility": "clear"|"partial"|"poor", '
    '"description": "una frase"}'
)


def llamar(imgs, reintentos=3):
    contenido = [{"type": "text", "text": PROMPT_V3}]
    for p in imgs:
        b64 = base64.b64encode(p.read_bytes()).decode()
        contenido.append({"type": "image_url", "image_url": {
            "url": f"data:image/jpeg;base64,{b64}"}})
    payload = json.dumps({
        "model": MODELO,
        # razonadores (MiMo) queman presupuesto pensando: 300 los asfixia
        # (399 parse-errors medidos) — configurable por aula
        "max_tokens": int(os.environ.get("AULA_MAXTOK", "300")),
        "temperature": 0.1,
        "messages": [{"role": "user", "content": contenido}],
    }).encode()
    ultimo = None
    for i in range(1, reintentos + 1):
        req = urllib.request.Request(
            BASE + "/chat/completions", data=payload, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {KEY}"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read())
            texto = d["choices"][0]["message"]["content"] or ""
            return texto, round(time.time() - t0, 1), None
        except urllib.error.HTTPError as e:
            ultimo = f"HTTP {e.code}"
            if e.code == 429 or e.code >= 500:
                time.sleep(10 * i)
                continue
            break
        except Exception as e:
            ultimo = f"{type(e).__name__}"
            time.sleep(10 * i)
    return None, None, ultimo


def parsear(texto):
    if not texto:
        return None
    t = texto.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.startswith("json"):
            t = t[4:]
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b < 0:
        return None
    try:
        return json.loads(t[a:b + 1])
    except Exception:
        return None


import hashlib

# Partición determinista md5 % N_PART; cada aula lee TODOS los archivos
# de salida para jamás duplicar trabajo entre maestros.
PARTITION = int(os.environ.get("AULA_PART", "0"))
N_PART = int(os.environ.get("AULA_NPART", "4"))
# Glob en vez de lista fija (2026-08-03): con la lista hardcodeada, dar
# a cada obrero SU archivo lo volvía ciego al trabajo de los demás y se
# duplicaba la cosecha. Se re-globa en CADA ronda porque los obreros
# hermanos crean sus archivos después de que este arrancó.
# AULA_GRUPO acota qué archivos cuentan como "ya hecho". Por defecto
# TODOS: dos maestros no repiten trabajo. Pero para fabricar consenso
# (2º lector sobre lo que otro ya vio) hay que acotarlo al grupo propio,
# o el aula ve la etiqueta de gemini y se salta justo lo que debe rehacer.
_GRUPO = os.environ.get("AULA_GRUPO", "etiquetas_*")


def otras_salidas():
    return sorted(f for f in (RAIZ / "dataset_gemma").glob(f"{_GRUPO}.jsonl")
                  if f != SALIDA)


def _mitad(nombre):
    return int(hashlib.md5(nombre.encode()).hexdigest(), 16) % N_PART


def _pendientes():
    hechas = set()
    for f in [SALIDA] + otras_salidas():
        if f.exists():
            for x in f.read_text(encoding="utf-8").splitlines():
                if x.strip():
                    try:
                        hechas.add(json.loads(x)["id"])
                    except Exception:
                        # línea a medio escribir por un obrero hermano:
                        # se ignora esta ronda, no se tumba el obrero
                        pass
    packs = sorted(d for d in FRAMES.iterdir()
                   if d.is_dir() and (d / "f11.jpg").exists())
    return [d for d in packs
            if d.name not in hechas and _mitad(d.name) == PARTITION], \
        len(packs), len(hechas)


def main():
    rondas_vacias = 0
    n = errs = 0
    while rondas_vacias < 2:
        pend, n_packs, n_hechas = _pendientes()
        print(f"packs: {n_packs} · etiquetados (ambos): {n_hechas} · "
              f"míos pendientes: {len(pend)}", flush=True)
        if not pend:
            rondas_vacias += 1
            time.sleep(240)   # la cosecha sigue produciendo — esperar
            continue
        rondas_vacias = 0
        _procesar(pend, n, errs)
        n += len(pend)
    print(f"MAESTRO: rondas agotadas", flush=True)


def _procesar(pend, n, errs):
    with SALIDA.open("a", encoding="utf-8") as fh:
        for d in pend:
            imgs = [d / f"f{i}.jpg" for i in range(12)]
            texto, lat, err = llamar(imgs)
            j = parsear(texto)
            fila = {"id": d.name, "modelo": MODELO, "lat": lat}
            if j:
                for k in ("contact", "contact_type", "action",
                          "visibility", "description"):
                    fila[k] = j.get(k)
            else:
                fila["error"] = err or "parse"
                errs += 1
            fh.write(json.dumps(fila, ensure_ascii=False) + "\n")
            fh.flush()
            n += 1
            if n % 100 == 0:
                print(f"  [maestro] {n}/{len(pend)} · errores {errs}",
                      flush=True)
            if errs > 50 and errs > n * 0.5:
                print("DEMASIADOS ERRORES — me detengo (¿key/créditos?)",
                      flush=True)
                break
    print(f"MAESTRO: {n} etiquetadas, {errs} errores", flush=True)


if __name__ == "__main__":
    main()
