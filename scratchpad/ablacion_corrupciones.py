# -*- coding: utf-8 -*-
"""
ablacion_corrupciones.py — verdugo F0.1c: ¿QUÉ le rompe los ojos a
VballNet en régimen celular? Corrupciones POR SEPARADO sobre vuelos
SportCam con pseudo-GT (ball_track conf≥0.7), cero etiquetado nuevo.

Condiciones: original · blur movimiento · ruido gauss · jpeg q30 ·
downscale 0.5 · squash-vertical (simula 9:16 aplastado al input 16:9) ·
jitter de mano (±8px por frame).

Métrica: recall @12px(1080p) del peak-1 vs pseudo-GT, PAREADO por frame
(mismos frames en todas las condiciones).
"""
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\isaac\CLARA\src")
from ball_vballnet import MODEL_H, MODEL_W, SEQ_LEN  # noqa: E402
import device_utils  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
MODELO = RAIZ / "VballNetV1_seq9_grayscale_148_h288_w512_fp16.onnx"
OUTS = [("scout_093011", "20260705_093011_sdr.mp4"),
        ("scout_20260712_p1", "20260712_p1_kioto-izq_ensalada-der_clara.mp4")]
N_VUELOS = 20            # por out
LARGO = 40               # frames por vuelo (~1.3s)
RADIO_OK = 12.0          # px en coords 1080p
rng = random.Random(20260801)


def vuelos_confiables(out, n):
    sc = json.loads((RAIZ / "out" / out / "scouting_data.json")
                    .read_text(encoding="utf-8"))
    bt = [p for p in sc.get("ball_track", [])
          if not p.get("is_interpolated") and (p.get("conf") or 0) >= 0.7]
    por_frame = {int(p["frame"]): (float(p["img_x"]), float(p["img_y"]))
                 for p in bt}
    frames = sorted(por_frame)
    segs = []
    ini = prev = None
    for f in frames:
        if prev is None or f - prev > 3:
            if ini is not None and prev - ini >= LARGO:
                segs.append((ini, ini + LARGO))
            ini = f
        prev = f
    if ini is not None and prev - ini >= LARGO:
        segs.append((ini, ini + LARGO))
    rng.shuffle(segs)
    return segs[:n], por_frame


def corromper(fr, modo, i):
    if modo == "original":
        return fr
    if modo == "blur":
        k = np.zeros((9, 9), np.float32)
        k[4, :] = 1.0 / 9
        return cv2.filter2D(fr, -1, k)
    if modo == "ruido":
        return cv2.add(fr, rng_ruido(fr.shape))
    if modo == "jpeg":
        ok, enc = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 30])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if modo == "downscale":
        h, w = fr.shape[:2]
        chico = cv2.resize(fr, (w // 2, h // 2))
        return cv2.resize(chico, (w, h))
    if modo == "squash":
        # simula video vertical aplastado: encoger X a 40% y re-estirar
        h, w = fr.shape[:2]
        ang = cv2.resize(fr, (int(w * 0.4), h))
        return cv2.resize(ang, (w, h))
    if modo == "jitter":
        h, w = fr.shape[:2]
        dx = rng.randint(-8, 8)
        dy = rng.randint(-8, 8)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(fr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return fr


def rng_ruido(shape):
    return np.clip(np.random.default_rng(7).normal(
        0, 12, shape), 0, 40).astype(np.uint8)


MODOS = ["original", "blur", "ruido", "jpeg", "downscale", "squash",
         "jitter"]


def main():
    session = device_utils.make_ort_session(str(MODELO))
    inp = session.get_inputs()[0].name
    aciertos = {m: 0 for m in MODOS}
    total = {m: 0 for m in MODOS}
    t0 = time.time()
    for out, video in OUTS:
        segs, gt = vuelos_confiables(out, N_VUELOS)
        print(f"{out}: {len(segs)} vuelos", flush=True)
        # LECCIÓN 2026-08-01: cv2.set(POS_FRAMES) desembarca ±1-2 frames
        # en H.264 → a 12px es fatal (diagnostico_seek.py: 0/16 con seek
        # vs 16/16 secuencial). UNA pasada secuencial captura todos los
        # segmentos alineados.
        cap = cv2.VideoCapture(str(RAIZ / "data" / "videos" / video))
        ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        esc_x, esc_y = ow / MODEL_W, oh / MODEL_H
        segs = sorted(segs)
        capturas = {a: [] for a, b in segs}
        idx = 0
        tope = max(b for _, b in segs)
        while idx < tope:
            ok, fr = cap.read()
            if not ok:
                break
            for a, b in segs:
                if a <= idx < b:
                    capturas[a].append(fr)
            idx += 1
        for a, b in segs:
            crudos = capturas[a]
            if len(crudos) < SEQ_LEN + 4:
                continue
            for modo in MODOS:
                proc = []
                for i, fr in enumerate(crudos):
                    c = corromper(fr, modo, i)
                    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
                    proc.append(cv2.resize(
                        g, (MODEL_W, MODEL_H),
                        interpolation=cv2.INTER_AREA).astype(np.float32)
                        / 255.0)
                centro = SEQ_LEN // 2
                for i in range(len(proc) - SEQ_LEN + 1):
                    fidx = a + i + centro
                    if fidx not in gt:
                        continue
                    t = np.stack(proc[i:i + SEQ_LEN],
                                 axis=0)[np.newaxis, ...]
                    hm = session.run(None, {inp: t})[0][0, centro]
                    total[modo] += 1
                    if hm.max() >= 0.5:
                        y, x = np.unravel_index(np.argmax(hm), hm.shape)
                        gx, gy = gt[fidx]
                        d = ((x * esc_x - gx) ** 2
                             + (y * esc_y - gy) ** 2) ** 0.5
                        if d <= RADIO_OK * (ow / 1920.0) * (1920.0 / ow) \
                                and d <= RADIO_OK:
                            aciertos[modo] += 1
        cap.release()
    print(f"\n=== ABLACIÓN ({(time.time() - t0) / 60:.0f} min) ===")
    base = aciertos["original"] / max(total["original"], 1)
    for m in MODOS:
        r = aciertos[m] / max(total[m], 1)
        print(f"  {m:10s} recall {r:.1%}  (Δ {r - base:+.1%})  "
              f"n={total[m]}")
    dst = RAIZ / "scratchpad" / "calibracion_touch" / "ablacion_corrupciones.json"
    dst.write_text(json.dumps({"aciertos": aciertos, "total": total},
                              indent=2), encoding="utf-8")
    print(f"→ {dst}", flush=True)


if __name__ == "__main__":
    main()
