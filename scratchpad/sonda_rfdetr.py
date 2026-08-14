# -*- coding: utf-8 -*-
"""sonda_rfdetr.py — RF-DETR small preentrenado (COCO) sobre nuestros
fotogramas nativos (2026-08-13, disparado por el careo Statsyuk).

NO es el careo de detectores (ese exige verdad firmada y va post-Estatal):
es la sonda de viabilidad — ¿el preentrenado ve jugadoras y balón en
nuestro material, en CPU, a qué latencia? Mismos 3 fotogramas que la
sonda A de qwen para comparar a ojo.
"""
import json
import time
from pathlib import Path

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

from PIL import Image, ImageDraw
from rfdetr import RFDETRSmall
from rfdetr.util.coco_classes import COCO_CLASSES

RAIZ = Path(r"C:\Users\isaac\CLARA")
FRAMES = RAIZ / "out/bateria_nueva/frames_v43"
SALIDA = RAIZ / "scratchpad/sonda_loc"
SALIDA.mkdir(exist_ok=True)

CASOS = {
    "lateral-piso-madera": "n_scout_115746_neg11",
    "detras": "n_scout_20260720_kh_seg1_juez36_neg7",
    "lateral-elevada": "n_scout_20260712_p2_neg0",
}
QUIERO = {"person", "sports ball"}
UMBRAL = 0.4


def main():
    t0 = time.time()
    modelo = RFDETRSmall()
    carga_s = round(time.time() - t0, 1)
    print(f"modelo cargado en {carga_s}s", flush=True)

    res = {"modelo": "rfdetr-small-coco", "umbral": UMBRAL,
           "carga_s": carga_s, "casos": {}}
    for vista, wid in CASOS.items():
        src = FRAMES / wid / "f11.jpg"
        im = Image.open(src).convert("RGB")
        t0 = time.time()
        det = modelo.predict(im, threshold=UMBRAL)
        lat = round(time.time() - t0, 1)
        d = ImageDraw.Draw(im)
        conteo = {"person": 0, "sports ball": 0}
        for caja, cid, conf in zip(det.xyxy, det.class_id, det.confidence):
            nombre = COCO_CLASSES[cid]
            if nombre not in QUIERO:
                continue
            conteo[nombre] += 1
            color = (255, 40, 40) if nombre == "person" else (40, 220, 255)
            d.rectangle(tuple(caja), outline=color, width=4)
        out = SALIDA / f"C_{vista}.jpg"
        im.save(out, quality=90)
        res["casos"][vista] = {"caso": wid, "latencia_s": lat,
                               "personas": conteo["person"],
                               "balones": conteo["sports ball"],
                               "render": str(out)}
        print(f"C {vista}: {conteo['person']} personas · "
              f"{conteo['sports ball']} balon · {lat}s", flush=True)

    (RAIZ / "scratchpad/sonda_rfdetr_resultados.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("guardado scratchpad/sonda_rfdetr_resultados.json", flush=True)


if __name__ == "__main__":
    main()
