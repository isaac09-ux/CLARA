# -*- coding: utf-8 -*-
"""
semillas_acuerdo.py — acuerdo inter-maestro REAL (punto 3 de la ronda
Opus 2026-07-31): la partición disjunta de la fábrica no produce pares
comparables; aquí 100 ventanas sembradas se etiquetan por LOS TRES
modelos (gemini/qwen/mimo) con el mismo PROMPT_V3. Archivo aparte —
jamás toca las salidas de las aulas ni su dedup.

Estratificación fija (seed 20260731): C 65 · NEG 25 · B 10.
Salida: dataset_gemma/semillas_acuerdo.jsonl (id, modelo, dictamen).
Reanudable por par (id, modelo).
"""
import base64
import json
import random
import sys
import time
import urllib.error
import urllib.request
import winreg
from pathlib import Path

sys.path.insert(0, r"C:\Users\isaac\CLARA\scratchpad")
from maestro_etiquetas import PROMPT_V3, parsear  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
FRAMES = RAIZ / "dataset_gemma" / "frames"
MANIFIESTO = RAIZ / "scratchpad" / "manifiesto_ventanas.jsonl"
SALIDA = RAIZ / "dataset_gemma" / "semillas_acuerdo.jsonl"
CUPOS = {"C": 65, "NEG": 25, "B": 10}


def _key(*nombres):
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
        for n in nombres:
            try:
                return winreg.QueryValueEx(h, n)[0]
            except OSError:
                continue
    raise SystemExit(f"sin key {nombres}")


MAESTROS = [
    {"alias": "gemini", "modelo": "gemini-3.5-flash-lite",
     "base": "https://generativelanguage.googleapis.com/v1beta/openai",
     "key": _key("GEMINI_API_KEY"), "maxtok": 300},
    {"alias": "qwen", "modelo": "qwen3.8-max-preview",
     "base": "https://token-plan.ap-southeast-1.maas.aliyuncs.com"
             "/compatible-mode/v1",
     "key": _key("QWEN_API_KEY", "DASHSCOPE_API_KEY"), "maxtok": 300},
    {"alias": "mimo", "modelo": "mimo-v2.5",
     "base": "https://api.xiaomimimo.com/v1",
     "key": _key("LUCIA_LLM_API_KEY"), "maxtok": 2500},
]


def llamar(m, imgs, reintentos=3):
    contenido = [{"type": "text", "text": PROMPT_V3}]
    for p in imgs:
        b64 = base64.b64encode(p.read_bytes()).decode()
        contenido.append({"type": "image_url", "image_url": {
            "url": f"data:image/jpeg;base64,{b64}"}})
    payload = json.dumps({
        "model": m["modelo"], "max_tokens": m["maxtok"],
        "temperature": 0.1,
        "messages": [{"role": "user", "content": contenido}],
    }).encode()
    ultimo = None
    for i in range(1, reintentos + 1):
        req = urllib.request.Request(
            m["base"] + "/chat/completions", data=payload, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {m['key']}"})
        try:
            with urllib.request.urlopen(req, timeout=150) as r:
                d = json.loads(r.read())
            return d["choices"][0]["message"]["content"] or "", None
        except urllib.error.HTTPError as e:
            ultimo = f"HTTP {e.code}"
            if e.code == 429 or e.code >= 500:
                time.sleep(12 * i)
                continue
            break
        except Exception as e:
            ultimo = type(e).__name__
            time.sleep(12 * i)
    return None, ultimo


def main():
    filas = [json.loads(x) for x in
             MANIFIESTO.read_text(encoding="utf-8").splitlines()
             if x.strip()]
    por_tier = {"C": [], "NEG": [], "B": []}
    for f in filas:
        wid = f["id"].replace(":", "_")
        if f.get("tier") in por_tier and (FRAMES / wid / "f11.jpg").exists():
            por_tier[f["tier"]].append(wid)
    rng = random.Random(20260731)
    semillas = []
    for tier, cupo in CUPOS.items():
        pool = sorted(por_tier[tier])
        rng.shuffle(pool)
        semillas += pool[:cupo]
    print(f"semillas: {len(semillas)} "
          f"(C {CUPOS['C']} · NEG {CUPOS['NEG']} · B {CUPOS['B']})",
          flush=True)

    hechas = set()
    if SALIDA.exists():
        for x in SALIDA.read_text(encoding="utf-8").splitlines():
            if x.strip():
                j = json.loads(x)
                if not j.get("error"):
                    hechas.add((j["id"], j["alias"]))

    with SALIDA.open("a", encoding="utf-8") as fh:
        for m in MAESTROS:
            pend = [s for s in semillas if (s, m["alias"]) not in hechas]
            print(f"[{m['alias']}] pendientes: {len(pend)}", flush=True)
            n_err = 0
            for k, wid in enumerate(pend, 1):
                imgs = [FRAMES / wid / f"f{i}.jpg" for i in range(12)]
                texto, err = llamar(m, imgs)
                j = parsear(texto)
                fila = {"id": wid, "alias": m["alias"],
                        "modelo": m["modelo"]}
                if j:
                    for c in ("contact", "contact_type", "action",
                              "visibility", "description"):
                        fila[c] = j.get(c)
                else:
                    fila["error"] = err or "parse"
                    n_err += 1
                fh.write(json.dumps(fila, ensure_ascii=False) + "\n")
                fh.flush()
                if k % 25 == 0:
                    print(f"  [{m['alias']}] {k}/{len(pend)} "
                          f"(err {n_err})", flush=True)
                if n_err > 20 and n_err > k * 0.5:
                    print(f"  [{m['alias']}] DEMASIADOS ERRORES — salto "
                          "al siguiente maestro", flush=True)
                    break
            print(f"[{m['alias']}] listo (err {n_err})", flush=True)
    print("SEMILLAS COMPLETAS", flush=True)


if __name__ == "__main__":
    main()
