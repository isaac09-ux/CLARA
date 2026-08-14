# -*- coding: utf-8 -*-
"""sonda_loc_qwen.py — R6 de localización para qwen3.8-max (2026-08-13).

Dispara el manual de Roboflow (link de Isaac): (A) pedir cajas en SU
formato nativo (XYXY normalizado 0-1000) sobre fotogramas nativos de las
3 vistas; (B) careo pareado de anclaje en el fotograma del toque firmado:
caja DIBUJADA sobre la imagen vs la misma caja dada en texto.

Salidas: scratchpad/sonda_loc/*.jpg (cajas rendereadas para ojo propio,
NUNCA se entregan sin inspección) + sonda_loc_resultados.json.
Costo: $0 (Token Plan). Carril: 1 concurrente, gap 3 s.
"""
import base64
import json
import os
import re
import time
import urllib.request
import winreg
from pathlib import Path

from PIL import Image, ImageDraw

RAIZ = Path(r"C:\Users\isaac\CLARA")
FRAMES = RAIZ / "out/bateria_nueva/frames_v43"
SALIDA = RAIZ / "scratchpad/sonda_loc"
SALIDA.mkdir(exist_ok=True)

with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
    KEY = winreg.QueryValueEx(h, "QWEN_API_KEY")[0]
URL = ("https://token-plan.ap-southeast-1.maas.aliyuncs.com"
       "/compatible-mode/v1/chat/completions")
MODELO = "qwen3.8-max"

# A: un fotograma candidato (f11) por vista
CASOS_A = {
    "lateral-piso-madera": "n_scout_115746_neg11",
    "detras": "n_scout_20260720_kh_seg1_juez36_neg7",
    "lateral-elevada": "n_scout_20260712_p2_neg0",
}
# B: el control JUEGO con toque firmado en f05 por consenso 4-jueces+humano
CASO_B, FRAME_B = "n_scout_115746_neg25", "f05.jpg"

PROMPT_A = (
    "Detecta en la imagen a TODAS las jugadoras de voleibol visibles y al "
    "balon si es visible. Responde SOLO este JSON: "
    '{"jugadoras": [[x1,y1,x2,y2], ...], "balon": [x1,y1,x2,y2] o null} '
    "con coordenadas XYXY normalizadas a 0-1000 (0,0 = esquina superior "
    "izquierda; 1000,1000 = inferior derecha)."
)


def llamar(b64, prompt, max_tokens=3000):
    body = {"model": MODELO, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": "data:image/jpeg;base64," + b64}},
            ]}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    texto = d["choices"][0]["message"].get("content") or ""
    pt = d.get("usage", {}).get("prompt_tokens")
    return texto, round(time.time() - t0, 1), pt


def parse_json(texto):
    m = re.search(r"\{.*\}", texto, re.DOTALL)
    return json.loads(m.group(0)) if m else None


def descala(caja, w, h):
    x1, y1, x2, y2 = caja
    return (x1 * w / 1000, y1 * h / 1000, x2 * w / 1000, y2 * h / 1000)


def render(img_path, cajas_jug, caja_balon, destino):
    im = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(im)
    w, h = im.size
    for c in cajas_jug:
        d.rectangle(descala(c, w, h), outline=(255, 40, 40), width=4)
    if caja_balon:
        d.rectangle(descala(caja_balon, w, h), outline=(40, 220, 255), width=4)
    im.save(destino, quality=90)


def b64_de(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def main():
    res = {"A": {}, "B": {}}

    # ---- A: cajas por vista -------------------------------------------------
    for vista, wid in CASOS_A.items():
        src = FRAMES / wid / "f11.jpg"
        print(f"A {vista}: llamando...", flush=True)
        texto, lat, pt = llamar(b64_de(src), PROMPT_A, max_tokens=1500)
        obj = parse_json(texto)
        fila = {"caso": wid, "latencia_s": lat, "prompt_tokens": pt,
                "crudo": texto[:500]}
        if obj and isinstance(obj.get("jugadoras"), list):
            fila["n_jugadoras"] = len(obj["jugadoras"])
            fila["balon"] = bool(obj.get("balon"))
            out = SALIDA / f"A_{vista}.jpg"
            render(src, obj["jugadoras"], obj.get("balon"), out)
            fila["render"] = str(out)
        else:
            fila["error"] = "sin JSON parseable"
        res["A"][vista] = fila
        print(f"A {vista}: {fila.get('n_jugadoras', '?')} jugadoras · "
              f"balon={fila.get('balon')} · {lat}s", flush=True)
        time.sleep(3)

    # ---- B: caja dibujada vs coordenadas en texto ---------------------------
    # Cajas marcadas tras INSPECCION VISUAL propia del f05 (2026-08-13):
    #   tocadora  = colocadora de negro EN EL AIRE, balon sobre las manos.
    #               Caja apretada porque la #21 esta parada debajo-derecha
    #               y se traslapan; verdad: tocando=True, dorsal ilegible.
    #   veinte    = la #20 de negro, de espaldas, separada del resto.
    #               Verdad: tocando=False, dorsal 20 legible.
    src = FRAMES / CASO_B / FRAME_B
    im0 = Image.open(src).convert("RGB")
    w, h = im0.size
    SUJETOS = {
        "tocadora": {"caja": (1100, 318, 1205, 555),
                     "verdad": {"tocando": True, "dorsal": None}},
        "veinte": {"caja": (825, 425, 910, 665),
                   "verdad": {"tocando": False, "dorsal": "20"}},
    }
    preg = ('En la imagen hay una accion de voleibol. {ref} Responde SOLO '
            'este JSON: {{"tocando_balon": true|false, "dorsal": "numero o '
            'null", "color_uniforme": "..."}} sobre ESA jugadora.')
    for suj, info in SUJETOS.items():
        im = im0.copy()
        ImageDraw.Draw(im).rectangle(info["caja"], outline=(255, 230, 0),
                                     width=6)
        marcado = SALIDA / f"B_{suj}_marcado.jpg"
        im.save(marcado, quality=90)
        variantes = {
            "dibujada": (b64_de(marcado),
                         preg.format(ref="Fijate en la jugadora dentro del "
                                     "RECUADRO AMARILLO dibujado en la "
                                     "imagen.")),
            "texto": (b64_de(src),
                      preg.format(ref=("Fijate en la jugadora dentro de la "
                                       f"caja XYXY en pixeles "
                                       f"{list(info['caja'])} (imagen de "
                                       f"{w}x{h})."))),
        }
        res["B"][suj] = {"verdad": info["verdad"]}
        for nombre, (b64, p) in variantes.items():
            print(f"B {suj}/{nombre}: llamando...", flush=True)
            texto, lat, pt = llamar(b64, p, max_tokens=1000)
            res["B"][suj][nombre] = {"latencia_s": lat,
                                     "respuesta": parse_json(texto),
                                     "crudo": texto[:300]}
            print(f"B {suj}/{nombre}: {res['B'][suj][nombre]['respuesta']}"
                  f" · {lat}s", flush=True)
            time.sleep(3)

    (RAIZ / "scratchpad/sonda_loc_resultados.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("guardado scratchpad/sonda_loc_resultados.json", flush=True)


if __name__ == "__main__":
    main()
