# -*- coding: utf-8 -*-
"""
sonda_topk_cel.py — F0.1 del plan detector v3: volcado de candidatos
top-5 de VballNet sobre videos celulares (@0.1, sin filtros).

Alimenta DOS verdugos: (a) censo de fantasmas crudos (hotspots
estáticos en peak-1) y (b) oráculo top-K proxy (¿cuando peak-1 está
clavado en un hotspot, algún peak 2-5 se mueve balísticamente?).

Salida: scratchpad/topk_cel/<video>.jsonl con
  {"frame": i, "peaks": [{"x","y","p"} x5]}  (coords del frame original)
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\isaac\CLARA\src")
from ball_vballnet import (MODEL_H, MODEL_W, SEQ_LEN,  # noqa: E402
                           _preprocess_frame)
import device_utils  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
MODELO = RAIZ / "VballNetV1_seq9_grayscale_148_h288_w512_fp16.onnx"
DEST = RAIZ / "scratchpad" / "topk_cel"
DEST.mkdir(exist_ok=True)
TOPK = 5
UMBRAL = 0.1
NMS_R = 4          # celdas de heatmap anuladas alrededor de cada pico
VIDEOS = [
    "nac_1BSjAfPQUq.mp4",     # cercano
    "nac_199kHpcNA9.mp4",     # lejano + ego-motion
    "nac_18x834WaSa.mp4",     # cancha roja + lonas/tienda
]


def topk_peaks(heatmap, k=TOPK, umbral=UMBRAL):
    hm = heatmap.copy()
    hh, hw = hm.shape[:2]
    picos = []
    for _ in range(k):
        p = float(hm.max())
        if p < umbral:
            break
        y, x = np.unravel_index(np.argmax(hm), hm.shape)
        picos.append((float(x), float(y), p))
        y0, y1 = max(0, y - NMS_R), min(hh, y + NMS_R + 1)
        x0, x1 = max(0, x - NMS_R), min(hw, x + NMS_R + 1)
        hm[y0:y1, x0:x1] = 0.0
    return picos


def sondear(video):
    ruta = RAIZ / "data" / "videos" / video
    out = DEST / (Path(video).stem + ".jsonl")
    if out.exists() and out.stat().st_size > 0:
        print(f"{video}: ya sondeado", flush=True)
        return
    session = device_utils.make_ort_session(str(MODELO))
    inp = session.get_inputs()[0].name
    cap = cv2.VideoCapture(str(ruta))
    ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{video}: {ow}x{oh}, {total} frames", flush=True)
    buf, idxs = [], []
    centro = SEQ_LEN // 2
    t0 = time.time()
    n = 0
    with out.open("w", encoding="utf-8") as fh:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            buf.append(_preprocess_frame(fr))
            idxs.append(n)
            n += 1
            if len(buf) > SEQ_LEN:
                buf.pop(0)
                idxs.pop(0)
            if len(buf) == SEQ_LEN:
                t = np.stack(buf, axis=0)[np.newaxis, ...]
                hm = session.run(None, {inp: t})[0][0, centro]
                picos = topk_peaks(hm)
                fh.write(json.dumps({
                    "frame": idxs[centro],
                    "peaks": [{"x": round(x * ow / MODEL_W, 1),
                               "y": round(y * oh / MODEL_H, 1),
                               "p": round(p, 3)} for x, y, p in picos],
                }) + "\n")
            if n % 2000 == 0:
                fps = n / (time.time() - t0)
                print(f"  {n}/{total} ({fps:.0f} fps)", flush=True)
    cap.release()
    print(f"{video}: LISTO ({n} frames en "
          f"{(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    for v in VIDEOS:
        sondear(v)
    print("SONDA TOPK COMPLETA", flush=True)
