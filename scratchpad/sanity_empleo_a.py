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
SEMILLAS = RAIZ / "dataset_gemma" / "semillas_acuerdo.jsonl"

# Los frames sueltos se borraron para liberar disco (2026-08-02): si no
# están, se leen directo del bundle (sin desempacar 3.7 GB).
import zipfile
_ZIP = zipfile.ZipFile(BUNDLE) if (BUNDLE.exists()
                                   and not FRAMES.exists()) else None


def leer_frame(wid, i):
    if _ZIP is not None:
        return _ZIP.read(f"frames/{wid}/f{i}.jpg")
    return (FRAMES / wid / f"f{i}.jpg").read_bytes()
URL = "http://localhost:1234/v1/chat/completions"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "google/gemma-4-12b-qat"
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) \
    if "--limit" in sys.argv else 0
_slug = MODEL.split("/")[-1]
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


def juzgar(wid, reintentos=2):
    contenido = [{"type": "text", "text": PROMPT_V3}]
    for i in range(12):
        b64 = base64.b64encode(leer_frame(wid, i)).decode()
        contenido.append({"type": "image_url", "image_url": {
            "url": f"data:image/jpeg;base64,{b64}"}})
    payload = json.dumps({
        # 2000: Gemma piensa con <thought> — 400 la asfixiaba a media
        # idea (mismo bug MiMo-300 de la fábrica)
        "model": MODEL, "max_tokens": 2000, "temperature": 1.0,
        "messages": [{"role": "user", "content": contenido}],
    }).encode()
    for _ in range(reintentos):
        req = urllib.request.Request(
            URL, data=payload, method="POST",
            headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                d = json.loads(r.read())
            texto = d["choices"][0]["message"]["content"] or ""
            return texto, round(time.time() - t0, 1), None
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:80]}"
    return None, None, err


def main():
    verdad = verdad_consenso()
    print(f"consenso gem-qwen: {len(verdad)} ventanas · "
          f"{dict(Counter(verdad.values()))}")
    hechas = set()
    if SALIDA.exists():
        for x in SALIDA.read_text(encoding="utf-8").splitlines():
            if x.strip():
                j = json.loads(x)
                if not j.get("error"):
                    hechas.add(j["id"])
    pend = sorted(w for w in verdad if w not in hechas)
    if LIMIT:
        pend = pend[:LIMIT]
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
