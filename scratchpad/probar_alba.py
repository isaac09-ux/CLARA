# -*- coding: utf-8 -*-
"""
probar_alba.py — banco de pruebas LOCAL de Alba. Qué sabe hacer y qué no.

Alba corre en la laptop vía llama-server (LM Studio trae el binario):
    scratchpad\\servir_alba.cmd          -> Alba (base + LoRA)  puerto 1235
    scratchpad\\servir_alba.cmd base     -> el base solo, mismo todo

Modos:
  resumen           tabla pareada Alba vs base sobre lo ya medido
  acciones          ¿acierta el TIPO de golpe? (Empleo B, nunca medido)
  ejemplos [N]      hojas de contacto de los casos donde discrepan
  una <id>          corre UNA ventana en vivo y enseña la respuesta cruda
  libre "<texto>"   pregunta arbitraria sobre una ventana (sondear capacidad)
"""
import base64
import json
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, r"C:\Users\isaac\CLARA\scratchpad")
sys.stdout.reconfigure(encoding="utf-8")
from maestro_etiquetas import PROMPT_V3, parsear  # noqa: E402

RAIZ = Path(r"C:\Users\isaac\CLARA")
DG = RAIZ / "dataset_gemma"
BUNDLE = DG / "alba_v2_bundle.zip"
URL = "http://localhost:1235/v1/chat/completions"
SALIDA_IMG = RAIZ / "scratchpad" / "alba_ejemplos"
_ZIP = zipfile.ZipFile(BUNDLE)


def y3(f):
    if f.get("contact") and f.get("contact_type") == "play":
        return "play"
    if f.get("contact") and f.get("contact_type") == "junk":
        return "junk"
    return "none"


def leer(nombre):
    f = DG / f"sanity_a_{nombre}_v2.jsonl"
    if not f.exists():
        return {}
    d = {}
    for x in f.read_text(encoding="utf-8").splitlines():
        if x.strip():
            try:
                d[json.loads(x)["id"]] = json.loads(x)
            except Exception:
                pass
    return d


def verdad():
    """La vara: dos maestros de acuerdo. Se guarda la fila completa
    porque para medir ACCIÓN hace falta más que la clase."""
    por_id = defaultdict(dict)
    for x in (DG / "semillas_acuerdo_v2.jsonl").read_text(
            encoding="utf-8").splitlines():
        if x.strip():
            j = json.loads(x)
            por_id[j["id"]][j["alias"]] = j
    return {w: d["gemini"] for w, d in por_id.items() if "gemini" in d}


V = verdad()


def resumen():
    alba, base = leer("alba-v1"), leer("base-v1")
    print(f"vara: {len(V)} ventanas · Alba juzgó {len(alba)} · "
          f"base {len(base)}")
    comun = sorted(set(alba) & set(base) & set(V))
    if not comun:
        print("\nsin terreno común todavía — el careo sigue corriendo.")
        solo = sorted(set(alba) & set(V))
        if solo:
            _tabla({w: alba[w] for w in solo}, "ALBA (parcial, sin pareja)")
        return
    print(f"terreno común pareado: {len(comun)}\n")
    _tabla({w: alba[w] for w in comun}, "ALBA (base + LoRA)")
    _tabla({w: base[w] for w in comun}, "BASE (mismo GGUF, sin LoRA)")
    # dónde cambió el fine-tune la respuesta
    gano = [w for w in comun
            if y3(alba[w]) == y3(V[w]) and y3(base[w]) != y3(V[w])]
    perdio = [w for w in comun
              if y3(base[w]) == y3(V[w]) and y3(alba[w]) != y3(V[w])]
    print(f"el fine-tune ARREGLÓ {len(gano)} · ROMPIÓ {len(perdio)} "
          f"· neto {len(gano)-len(perdio):+d}")


def _tabla(preds, etiqueta):
    clases = ["play", "junk", "none"]
    cm = {c: Counter() for c in clases}
    rotos = 0
    lats = []
    for w, j in preds.items():
        if j.get("error"):
            rotos += 1
            continue
        cm[y3(V[w])][y3(j)] += 1
        if j.get("lat"):
            lats.append(j["lat"])
    tp = cm["play"]["play"]
    fp = sum(cm[c]["play"] for c in clases if c != "play")
    fn = sum(cm["play"][c] for c in clases if c != "play")
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    ok = sum(cm[c][c] for c in clases)
    tot = sum(sum(cm[c].values()) for c in clases)
    lat = sorted(lats)[len(lats) // 2] if lats else 0
    print(f"  {etiqueta}")
    print(f"    acierto {ok}/{tot} ({ok/max(tot,1):.0%}) · "
          f"P(play) {p:.2f} · R(play) {r:.2f} · "
          f"F1 {2*p*r/max(p+r,1e-9):.2f} · roto {rotos} · {lat:.0f}s/vent")


def acciones():
    """Empleo B: ¿acierta el TIPO de golpe? El plan lo declaró bloqueado
    porque los maestros solo concuerdan 28-50% entre ellos. Aquí se mide
    si Alba al menos coincide con el maestro en las que SÍ son play."""
    alba = leer("alba-v1")
    pares = [(V[w].get("action"), alba[w].get("action")) for w in alba
             if w in V and not alba[w].get("error")
             and y3(V[w]) == "play" and y3(alba[w]) == "play"]
    if not pares:
        print("todavía no hay ventanas play acertadas por ambos.")
        return
    ok = sum(a == b for a, b in pares)
    print(f"ventanas donde maestro y Alba coinciden en 'play': {len(pares)}")
    print(f"y ADEMÁS coinciden en la acción: {ok} ({ok/len(pares):.0%})")
    print("  (referencia: los maestros entre sí concuerdan 28-50% en "
          "acción — por eso Empleo B está bloqueado)")
    print("\n  maestro -> Alba:")
    for (a, b), n in Counter(pares).most_common(12):
        marca = "==" if a == b else "  "
        print(f"   {marca} {str(a):10s} -> {str(b):10s} : {n}")


def _hoja(wid, ruta, titulo):
    import cv2
    import numpy as np
    fs = []
    for i in range(0, 12, 2):          # 6 de las 12, para que quepan
        buf = np.frombuffer(_ZIP.read(f"frames/{wid}/f{i}.jpg"), np.uint8)
        im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        fs.append(cv2.resize(im, (320, 180)))
    hoja = np.vstack([np.hstack(fs[:3]), np.hstack(fs[3:])])
    barra = np.zeros((46, hoja.shape[1], 3), np.uint8)
    cv2.putText(barra, titulo[:110], (8, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(ruta), np.vstack([barra, hoja]))


def ejemplos(n=6):
    alba, base = leer("alba-v1"), leer("base-v1")
    comun = [w for w in sorted(set(alba) & set(V)) if not alba[w].get("error")]
    interes = [w for w in comun if y3(alba[w]) != y3(V[w])] or comun
    SALIDA_IMG.mkdir(exist_ok=True)
    for k, w in enumerate(interes[:n], 1):
        b = f" · base={y3(base[w])}" if w in base else ""
        t = (f"{w} | verdad={y3(V[w])} · ALBA={y3(alba[w])}{b} | "
             f"{(alba[w].get('description') or '')[:60]}")
        _hoja(w, SALIDA_IMG / f"{k:02d}_{w}.jpg", t)
        print(f"  {k}. {t}")
    print(f"\n-> {SALIDA_IMG}")


def preguntar(wid, texto=None, modelo="alba-v1"):
    cont = [{"type": "text", "text": texto or PROMPT_V3}]
    for i in range(12):
        b64 = base64.b64encode(_ZIP.read(f"frames/{wid}/f{i}.jpg")).decode()
        cont.append({"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    payload = json.dumps({"model": modelo, "max_tokens": 600,
                          "temperature": 0.0,
                          "messages": [{"role": "user", "content": cont}]
                          }).encode()
    req = urllib.request.Request(URL, data=payload, method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"], round(time.time() - t0, 1)


def main():
    modo = sys.argv[1] if len(sys.argv) > 1 else "resumen"
    if modo == "resumen":
        resumen()
    elif modo == "acciones":
        acciones()
    elif modo == "ejemplos":
        ejemplos(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif modo == "una":
        wid = sys.argv[2]
        txt, lat = preguntar(wid)
        print(f"=== {wid} · verdad={y3(V[wid]) if wid in V else '?'} "
              f"· {lat}s ===\n{txt}")
    elif modo == "libre":
        wid, preg = sys.argv[2], sys.argv[3]
        txt, lat = preguntar(wid, preg)
        print(f"=== {wid} · {lat}s ===\nP: {preg}\nR: {txt}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
