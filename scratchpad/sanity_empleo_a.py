# -*- coding: utf-8 -*-
"""
sanity_empleo_a.py — sanity del filtro play/junk/none (Empleo A del plan
Alba) contra el ÚNICO consenso real disponible: semillas donde gemini y
qwen coinciden en la clase-y3. Alumnas servidas por LM Studio (:1234).

Uso:
  sanity_empleo_a.py <model_id> [--limit N]
  (model_id p.ej. google/gemma-4-12b-qat · qwen/qwen3-vl-8b)
"""
import base64
import json
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, r"C:\Users\isaac\CLARA\scratchpad")
from maestro_etiquetas import PROMPT_V3, parsear as _parsear_base  # noqa: E402

import re
_PENSAMIENTOS = re.compile(r"<(thought|think)>.*?</\1>", re.DOTALL)


def parsear(texto):
    """Gemma 4 piensa con <thought> (llaves adentro): extirpar antes."""
    if not texto:
        return None
    t = _PENSAMIENTOS.sub("", texto)
    for tag in ("</thought>", "</think>"):
        if tag in t:
            t = t.split(tag)[-1]
    return _parsear_base(t)

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
FRAMES = RAIZ / "dataset_gemma" / "frames"
BUNDLE = RAIZ / "dataset_gemma" / "alba_v2_bundle.zip"
import os as _os0
SEMILLAS = RAIZ / "dataset_gemma" / _os0.environ.get(
    "SANITY_SEMILLAS", "semillas_acuerdo.jsonl")

# Los frames sueltos se borraron para liberar disco (2026-08-02): si no
# están, se leen directo del bundle (sin desempacar 3.7 GB).
import zipfile
_ZIP = zipfile.ZipFile(BUNDLE) if (BUNDLE.exists()
                                   and not FRAMES.exists()) else None


def _completas_en_zip():
    """Ventanas con LAS 12 imágenes. Contar sólo el id no basta: hay
    ventanas a medias en el bundle y el examen reventó de madrugada con
    KeyError en f0.jpg de scout_113312_v2_t160."""
    cuenta = Counter()
    for n in _ZIP.namelist():
        p = n.split("/")
        if len(p) == 3 and p[0] == "frames" and p[2].endswith(".jpg"):
            cuenta[p[1]] += 1
    return {w for w, c in cuenta.items() if c >= 12}


_EN_ZIP = _completas_en_zip() if _ZIP is not None else None


def hay_frames(wid):
    """El bundle no trae TODAS las semillas (las 'poor' y las del hueco
    temporal del split quedaron fuera). Sin esto, el examen revienta a
    media corrida en vez de saltarlas."""
    if _EN_ZIP is not None:
        return wid in _EN_ZIP
    return all((FRAMES / wid / f"f{i}.jpg").exists() for i in range(12))


def leer_frame(wid, i):
    if _ZIP is not None:
        return _ZIP.read(f"frames/{wid}/f{i}.jpg")
    return (FRAMES / wid / f"f{i}.jpg").read_bytes()
# Carril configurable (2026-08-03): local (LM Studio) o nube. La nube
# corre en minutos lo que la lap tarda horas; la local mide la config de
# despliegue REAL (Q4). Correr ambas mide el costo de la cuantización.
import os as _os2
URL = _os2.environ.get("SANITY_URL",
                       "http://localhost:1234/v1/chat/completions")
_APIKEY = _os2.environ.get("SANITY_KEY")
if _APIKEY and _APIKEY.startswith("$"):      # nombre de variable de entorno
    _APIKEY = _os2.environ.get(_APIKEY[1:])
MAXTOK = int(_os2.environ.get("SANITY_MAXTOK", "2000"))
MODEL = sys.argv[1] if len(sys.argv) > 1 else "google/gemma-4-12b-qat"
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) \
    if "--limit" in sys.argv else 0
RAZONA = _os2.environ.get("SANITY_RAZONA") == "1"
# Variantes de formulación (2026-08-06, curiosidad de Isaac: ¿el formato
# del prompt que recomienda cada casa cambia el resultado?):
#   SANITY_ORDEN=imgs_primero -> imágenes antes del texto (los ejemplos
#     de Model Studio ponen el texto DESPUÉS de las imágenes)
#   SANITY_VIDEO=1 -> las 12 imágenes como UN item {"type":"video",
#     "fps":4} (el formato nativo de frames de la doc de Aliyun; fps=4
#     porque la ventana son 12 frames en ~3 s)
ORDEN = _os2.environ.get("SANITY_ORDEN", "texto_primero")
VIDEO = _os2.environ.get("SANITY_VIDEO") == "1"
# La vara va en el nombre: mezclar notas de la vara chica (93) con las de
# la grande (301) en el mismo archivo sería comparar exámenes distintos.
_VARA = "_v2" if "_v2" in SEMILLAS.name else ""
_slug = (MODEL.split("/")[-1] + ("_nube" if "localhost" not in URL else "")
         + ("_r" if RAZONA else "") + _VARA
         + ("_vid" if VIDEO else "")
         + ("_ip" if ORDEN == "imgs_primero" else ""))
SALIDA = RAIZ / "dataset_gemma" / f"sanity_a_{_slug}.jsonl"


def y3(f):
    if f.get("contact") and f.get("contact_type") == "play":
        return "play"
    if f.get("contact") and f.get("contact_type") == "junk":
        return "junk"
    return "none"


def verdad_consenso():
    por_id = defaultdict(dict)
    for x in SEMILLAS.read_text(encoding="utf-8").splitlines():
        if x.strip():
            j = json.loads(x)
            if not j.get("error"):
                por_id[j["id"]][j["alias"]] = j
    verdad = {}
    for wid, d in por_id.items():
        if "gemini" in d and "qwen" in d and y3(d["gemini"]) == y3(d["qwen"]):
            verdad[wid] = y3(d["gemini"])
    return verdad


_GASTO = [0.0]   # dólares acumulados (solo lo reporta OpenRouter)


def juzgar(wid, reintentos=2):
    uris = [f"data:image/jpeg;base64,"
            f"{base64.b64encode(leer_frame(wid, i)).decode()}"
            for i in range(12)]
    if VIDEO:
        # formato nativo de frames (doc Aliyun): video primero, texto
        # después, igual que su ejemplo oficial
        contenido = [{"type": "video", "video": uris, "fps": 4},
                     {"type": "text", "text": PROMPT_V3}]
    elif ORDEN == "imgs_primero":
        contenido = [{"type": "image_url", "image_url": {"url": u}}
                     for u in uris] + [{"type": "text", "text": PROMPT_V3}]
    else:
        contenido = [{"type": "text", "text": PROMPT_V3}] + \
            [{"type": "image_url", "image_url": {"url": u}} for u in uris]
    cuerpo = {
        # Los razonadores piensan ANTES de contestar: si el presupuesto
        # se acaba a media idea, content vuelve vacío (Gemma con
        # <thought> a 400; qwen3.5-9b quemó 1733 tokens de reasoning y
        # devolvió '' a 2000). Es el mismo bug MiMo-300 de la fábrica.
        "model": MODEL, "max_tokens": MAXTOK, "temperature": 1.0,
        "messages": [{"role": "user", "content": contenido}],
    }
    if "openrouter" in URL:
        # Son caras de menores: OpenRouter es un broker, así que se le
        # prohíbe enrutar a proveedores que guarden o entrenen con lo
        # que reciben. Sin esto la nube barata sale cara en otra moneda.
        cuerpo["provider"] = {"data_collection": "deny"}
        cuerpo["usage"] = {"include": True}
    # El pensamiento NO es un lujo: medido en las mismas 52 ventanas,
    # qwen3.5-9b da F1 0.81 razonando y 0.44 amordazado. Pero Alba tiene
    # que contestar DIRECTO para ser filtro, así que el baseline honesto
    # contra el que se juzga un fine-tune es el AMORDAZADO. Vale para
    # nube y para local (LM Studio también respeta chat_template_kwargs).
    if not RAZONA:
        if "openrouter" in URL:
            cuerpo["reasoning"] = {"enabled": False}
        cuerpo["chat_template_kwargs"] = {"enable_thinking": False}
    payload = json.dumps(cuerpo).encode()
    for _ in range(reintentos):
        cab = {"Content-Type": "application/json"}
        if _APIKEY:
            cab["Authorization"] = f"Bearer {_APIKEY}"
        req = urllib.request.Request(
            URL, data=payload, method="POST", headers=cab)
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                d = json.loads(r.read())
            _GASTO[0] += float((d.get("usage") or {}).get("cost") or 0.0)
            ch = d["choices"][0]
            texto = ch["message"].get("content") or ""
            # Sin esto, un truncado se reporta como "parse" y parece que
            # la alumna no sabe contestar, cuando el error es MÍO.
            if not texto.strip() and ch.get("finish_reason") == "length":
                return None, round(time.time() - t0, 1), \
                    f"trunco@{MAXTOK}tok"
            return texto, round(time.time() - t0, 1), None
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:80]}"
    return None, None, err


def main():
    verdad = verdad_consenso()
    n0 = len(verdad)
    verdad = {w: v for w, v in verdad.items() if hay_frames(w)}
    print(f"consenso gem-qwen: {len(verdad)} ventanas "
          f"(de {n0}; {n0-len(verdad)} sin frames en el bundle) · "
          f"{dict(Counter(verdad.values()))}")
    hechas = set()
    if SALIDA.exists():
        for x in SALIDA.read_text(encoding="utf-8").splitlines():
            if x.strip():
                j = json.loads(x)
                if not j.get("error"):
                    hechas.add(j["id"])
    # LIMIT define un SUBCONJUNTO FIJO (las primeras N de la vara
    # ordenada), no "las primeras N que me faltan". Si se aplicara a lo
    # pendiente, un brazo que ya lleva 3 hechas tomaría las ventanas
    # 4..103 y el otro las 1..100: dejaría de ser un careo pareado.
    todas = sorted(verdad)
    if LIMIT:
        todas = todas[:LIMIT]
    pend = [w for w in todas if w not in hechas]
    print(f"[{MODEL}] por juzgar: {len(pend)}")
    with SALIDA.open("a", encoding="utf-8") as fh:
        for k, wid in enumerate(pend, 1):
            texto, lat, err = juzgar(wid)
            j = parsear(texto) if texto else None
            fila = {"id": wid, "modelo": MODEL, "lat": lat}
            if j:
                for c in ("contact", "contact_type", "action",
                          "visibility"):
                    fila[c] = j.get(c)
                pred = y3(fila)
            else:
                fila["error"] = err or "parse"
                pred = "?"
            fh.write(json.dumps(fila, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"  [{k}/{len(pend)}] {wid}: pred={pred} "
                  f"verdad={verdad[wid]} · {lat}s "
                  f"{fila.get('error', '')}", flush=True)

    # matriz sobre TODO lo acumulado
    preds = {}
    for x in SALIDA.read_text(encoding="utf-8").splitlines():
        if x.strip():
            j = json.loads(x)
            if not j.get("error"):
                preds[j["id"]] = y3(j)
    clases = ["play", "junk", "none"]
    cm = {v: Counter() for v in clases}
    ok = tot = 0
    for wid, v in verdad.items():
        if wid in preds:
            cm[v][preds[wid]] += 1
            tot += 1
            ok += (preds[wid] == v)
    if tot:
        print(f"\n=== {MODEL}: {ok}/{tot} ({ok / tot:.0%}) ===")
        print(f"{'':8s}" + "".join(f"{c:>7s}" for c in clases))
        for v in clases:
            print(f"{v:8s}" + "".join(f"{cm[v][c]:>7d}" for c in clases))


if __name__ == "__main__":
    main()
