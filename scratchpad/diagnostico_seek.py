# -*- coding: utf-8 -*-
"""
diagnostico_seek.py — ¿por qué el baseline de la ablación dio 18%?
Dos sospechosos, dos pruebas sobre los MISMOS 4 vuelos de p1:

A) SEEK: cv2.set(POS_FRAMES) puede aterrizar frames corridos en H.264.
   Prueba: recall con seek vs con lectura secuencial desde el frame 0
   (verdad de alineación). Si difieren → seek culpable.
B) RADIO/SUAVIZADO: el GT (ball_track) trae Kalman. Prueba: recall
   @12px vs @24px vs @40px. Si salta con el radio → offset de suavizado,
   no desalineación.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\isaac\CLARA\src")
from ball_vballnet import MODEL_H, MODEL_W, SEQ_LEN, _preprocess_frame  # noqa: E402
import device_utils  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
MODELO = RAIZ / "VballNetV1_seq9_grayscale_148_h288_w512_fp16.onnx"
VIDEO = RAIZ / "data" / "videos" / "20260712_p1_kioto-izq_ensalada-der_clara.mp4"
OUT = "scout_20260712_p1"
LARGO = 40

sc = json.loads((RAIZ / "out" / OUT / "scouting_data.json")
                .read_text(encoding="utf-8"))
gt = {int(p["frame"]): (float(p["img_x"]), float(p["img_y"]))
      for p in sc.get("ball_track", [])
      if not p.get("is_interpolated") and (p.get("conf") or 0) >= 0.7}
frames = sorted(gt)
segs = []
ini = prev = None
for f in frames:
    if prev is None or f - prev > 3:
        if ini is not None and prev - ini >= LARGO:
            segs.append(ini)
        ini = f
    prev = f
segs = segs[:4]
print(f"vuelos de prueba: {segs}")

session = device_utils.make_ort_session(str(MODELO))
inp = session.get_inputs()[0].name
cap = cv2.VideoCapture(str(VIDEO))
ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def inferir(crudos, a):
    """Devuelve {frame: (x,y)} del peak-1 @0.5 en coords originales."""
    res = {}
    centro = SEQ_LEN // 2
    proc = [_preprocess_frame(f) for f in crudos]
    for i in range(len(proc) - SEQ_LEN + 1):
        t = np.stack(proc[i:i + SEQ_LEN], axis=0)[np.newaxis, ...]
        hm = session.run(None, {inp: t})[0][0, centro]
        if hm.max() >= 0.5:
            y, x = np.unravel_index(np.argmax(hm), hm.shape)
            res[a + i + centro] = (x * ow / MODEL_W, y * oh / MODEL_H)
    return res


def recall(preds, radio):
    tot = ok = 0
    for f, (px, py) in preds.items():
        if f in gt:
            tot += 1
            gx, gy = gt[f]
            if ((px - gx) ** 2 + (py - gy) ** 2) ** 0.5 <= radio:
                ok += 1
    return ok, tot


# --- A: seek vs secuencial ---
for a in segs:
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    crudos_seek = []
    for _ in range(LARGO):
        okr, fr = cap.read()
        if not okr:
            break
        crudos_seek.append(fr)
    p_seek = inferir(crudos_seek, a)

    cap2 = cv2.VideoCapture(str(VIDEO))
    crudos_seq = []
    idx = 0
    while idx < a + LARGO:
        okr, fr = cap2.read()
        if not okr:
            break
        if idx >= a:
            crudos_seq.append(fr)
        idx += 1
    cap2.release()
    p_seq = inferir(crudos_seq, a)

    for radio in (12, 24, 40):
        s_ok, s_t = recall(p_seek, radio)
        q_ok, q_t = recall(p_seq, radio)
        print(f"vuelo f{a}: @{radio}px  seek {s_ok}/{s_t}  "
              f"secuencial {q_ok}/{q_t}")
cap.release()
