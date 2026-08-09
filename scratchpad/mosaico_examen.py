# -*- coding: utf-8 -*-
"""mosaico_examen.py — láminas de enseñanza de la batería (12 frames por
ventana en una imagen), con la VERDAD VÁLIDA (ronda 2 + sondas humanas).

Nace de un bug (reforma v4.2, 2026-08-09): un mosaico previo leyó la capa
ANULADA del nivel superior de vara_v3_verdad_humana.json y etiquetó f13488
como CHATARRA. La verdad congelada es JUEGO (recepción con la punta del pie,
defensa legal exótica). Este generador SOLO lee las capas válidas:
  _ronda2_fps_correcto  +  _sondas_verdad_humana

Uso: mosaico_examen.py [wid1 wid2 ...]   (default: el trío de enseñanza)
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

RAIZ = Path(r"C:\Users\isaac\CLARA")
BASE = RAIZ / "out/scout_20260712_p1"
FRAMES = BASE / "frames_careo_v2"
OUT = RAIZ / "scratchpad/mosaicos_examen"
OUT.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")

_d = json.loads((RAIZ / "scratchpad/vara_v3_verdad_humana.json")
                .read_text(encoding="utf-8"))
VERDAD = {}   # wid -> (clase, veredicto)
for _capa in ("_ronda2_fps_correcto", "_sondas_verdad_humana"):
    for _w, _v in _d[_capa].items():
        VERDAD[_w] = (_v["clase"], _v.get("veredicto_isaac", ""))

# Trío de enseñanza por defecto (elegido con la verdad VÁLIDA):
#  - JUEGO limpio: rally completo
#  - CHATARRA clara: agarrar y aventar (entre rallies)
#  - EXÓTICO LEGAL: parece chatarra pero es toque legal — el cazador de
#    porteros (un modelo que dice 'false' aquí "acierta" contra la
#    intuición y FALLA contra la verdad de Isaac)
TRIO = ["control_f23706", "control_f27026", "control_f13488"]


def mosaico(wid, dst):
    if wid not in VERDAD:
        print(f"  ! {wid} no está en la verdad válida — saltado")
        return False
    clase, veredicto = VERDAD[wid]
    frames = sorted((FRAMES / wid).glob("f*.jpg"))[:12]
    if len(frames) < 12:
        print(f"  ! {wid} tiene {len(frames)} frames (<12) — saltado")
        return False
    ims = [Image.open(f).convert("RGB") for f in frames]
    w, h = ims[0].size
    esc = 320 / w
    tw, th = int(w * esc), int(h * esc)
    ims = [im.resize((tw, th)) for im in ims]
    cols, rows, pad, top = 4, 3, 6, 34
    W = cols * tw + (cols + 1) * pad
    H = rows * th + (rows + 1) * pad + top
    canvas = Image.new("RGB", (W, H), (18, 18, 22))
    dr = ImageDraw.Draw(canvas)
    color = (120, 235, 120) if clase == "JUEGO" else (240, 140, 120)
    dr.text((10, 9), f"{wid}  —  verdad: {clase}  ({veredicto[:70]})", fill=color)
    for i, im in enumerate(ims):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = top + pad + r * (th + pad)
        canvas.paste(im, (x, y))
        dr.text((x + 4, y + 2), f"f{i + 1:02d}", fill=(255, 235, 90))
    canvas.save(dst, quality=88)
    print(f"  ok: {dst.name}  [{clase}]  {veredicto[:60]}")
    return True


def main():
    wids = sys.argv[1:] or TRIO
    for wid in wids:
        clase = VERDAD.get(wid, ("?", ""))[0]
        etiqueta = {"JUEGO": "JUEGO", "CHATARRA": "CHATARRA"}.get(clase, "X")
        mosaico(wid, OUT / f"examen_{wid}_{etiqueta}.jpg")


if __name__ == "__main__":
    main()
