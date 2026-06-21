#!/usr/bin/env python3
"""
visualize_keypoints.py — Ver qué predice un modelo RF-DETR de keypoints
(red o cancha) sobre imágenes / carpeta / video. Dibuja keypoints + esqueleto +
etiquetas y guarda el resultado.

Uso (Colab/GPU, donde está rfdetr instalado):
    # RED (10 kp net/antenas/postes) sobre unos frames:
    python visualize_keypoints.py --checkpoint runs/net/checkpoint_final.pth \
        --coco red_coco.json --input frames/dataset --out viz_net --max 12

    # CANCHA (10 kp) sobre un video o carpeta:
    python visualize_keypoints.py --checkpoint runs/court/checkpoint_final.pth \
        --coco data/court_keypoints/train/_annotations.coco.json \
        --input algun_video.mp4 --out viz_court.mp4

El --coco solo se usa para leer NOMBRES de keypoints y ESQUELETO (para etiquetar
y dibujar líneas); usa el mismo COCO con que entrenaste.
"""
from __future__ import annotations
import os, sys, json, glob, argparse
from pathlib import Path

import numpy as np
import cv2

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
PALETTE = [(60, 220, 60), (0, 215, 255), (255, 120, 0), (255, 0, 255),
           (0, 165, 255), (200, 200, 0), (0, 0, 255), (255, 255, 0),
           (140, 0, 255), (0, 255, 140)]


# ── esquema (nombres + esqueleto) desde el COCO de entrenamiento ─────────────
def load_schema(coco_path):
    names, edges0 = None, []
    if coco_path and Path(coco_path).exists():
        d = json.loads(Path(coco_path).read_text(encoding="utf-8", errors="ignore"))
        cat = next((c for c in d.get("categories", []) if c.get("keypoints")), None)
        if cat:
            names = cat["keypoints"]
            # skeleton COCO viene 1-indexado -> 0-indexado
            edges0 = [(a - 1, b - 1) for a, b in cat.get("skeleton", [])
                      if a >= 1 and b >= 1]
    return names, edges0


# ── normalizar la salida de model.predict a (instancias, K, 3=[x,y,conf]) ────
def to_arrays(pred):
    """Devuelve lista de arrays (K,3) [x,y,conf] por instancia detectada.
    Tolerante al tipo exacto que devuelva rfdetr (sv.KeyPoints, tupla, etc.)."""
    # buscar un objeto con .xy
    obj = pred
    if isinstance(pred, (list, tuple)):
        obj = next((p for p in pred if hasattr(p, "xy")), pred[0] if pred else None)
    if obj is None:
        return []
    if hasattr(obj, "xy"):                       # supervision sv.KeyPoints
        xy = np.asarray(obj.xy)                  # (N, K, 2)
        conf = getattr(obj, "confidence", None)
        if xy.ndim == 2:                         # (K,2) una instancia
            xy = xy[None]
        out = []
        for i in range(xy.shape[0]):
            c = (np.asarray(conf[i]) if conf is not None
                 else np.ones(xy.shape[1]))
            out.append(np.concatenate([xy[i], c.reshape(-1, 1)], axis=1))
        return out
    # dict {keypoints:[...]} o array crudo
    if isinstance(obj, dict) and "keypoints" in obj:
        flat = np.asarray(obj["keypoints"]).reshape(-1, 3)
        return [flat]
    arr = np.asarray(obj)
    if arr.ndim == 3 and arr.shape[-1] >= 2:
        return [a if a.shape[-1] == 3 else np.concatenate([a, np.ones((len(a), 1))], 1)
                for a in arr]
    return []


def draw(frame, instances, names, edges0, kp_thr=0.3):
    out = frame.copy()
    for inst in instances:
        K = len(inst)
        # esqueleto
        for (a, b) in edges0:
            if a < K and b < K and inst[a, 2] >= kp_thr and inst[b, 2] >= kp_thr:
                pa = (int(inst[a, 0]), int(inst[a, 1]))
                pb = (int(inst[b, 0]), int(inst[b, 1]))
                cv2.line(out, pa, pb, (255, 0, 255), 2, cv2.LINE_AA)
        # vértices + etiqueta
        for k in range(K):
            x, y, c = inst[k]
            if c < kp_thr:
                continue
            col = PALETTE[k % len(PALETTE)]
            cv2.circle(out, (int(x), int(y)), 5, col, -1, cv2.LINE_AA)
            cv2.circle(out, (int(x), int(y)), 5, (0, 0, 0), 1, cv2.LINE_AA)
            lab = names[k] if names and k < len(names) else str(k)
            cv2.putText(out, f"{lab}", (int(x) + 6, int(y) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return out


def load_model(ckpt):
    from rfdetr import RFDETRKeypointPreview
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[modelo] cargando {ckpt} (device={device}) ...")
    loaders = (
        lambda: RFDETRKeypointPreview.from_checkpoint(ckpt, device=device),
        lambda: RFDETRKeypointPreview(pretrain_weights=ckpt, device=device),
        lambda: RFDETRKeypointPreview.from_checkpoint(ckpt),
    )
    last = None
    for loader in loaders:
        try:
            return loader()
        except Exception as e:
            last = e
    raise SystemExit(f"No pude cargar el checkpoint: {last}")


def predict_frame(model, bgr, threshold, debug=False):
    """rfdetr suele esperar PIL/RGB o ruta. Probamos RGB ndarray y PIL."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tries = [lambda: model.predict(rgb, threshold=threshold)]
    try:
        from PIL import Image
        tries.append(lambda: model.predict(Image.fromarray(rgb), threshold=threshold))
    except Exception:
        pass
    last = None
    for t in tries:
        try:
            pred = t()
            if debug:
                print("[debug] tipo de predict:", type(pred),
                      "| attrs:", [a for a in dir(pred) if not a.startswith('_')][:12])
            return pred
        except Exception as e:
            last = e
    raise SystemExit(f"predict() falló: {last}")


def main():
    ap = argparse.ArgumentParser(description="Visualizador de keypoints RF-DETR")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", required=True, help="imagen, carpeta o video")
    ap.add_argument("--out", required=True, help="carpeta (imágenes) o archivo .mp4")
    ap.add_argument("--coco", default=None, help="COCO de entreno (nombres+esqueleto)")
    ap.add_argument("--threshold", type=float, default=0.5, help="umbral de instancia")
    ap.add_argument("--kp-threshold", type=float, default=0.3, help="umbral por keypoint")
    ap.add_argument("--top-k", type=int, default=0,
                    help="dibujar solo las K instancias más confiables (0=todas). "
                         "Para 1 red en cuadro, usa 1.")
    ap.add_argument("--max", type=int, default=0, help="máximo de frames (0=todos)")
    ap.add_argument("--stride", type=int, default=1, help="1 de cada N frames (video)")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()

    names, edges0 = load_schema(a.coco)
    print(f"[schema] {len(names) if names else '?'} keypoints"
          + (f": {names}" if names else "") + f" | {len(edges0)} aristas")
    model = load_model(a.checkpoint)

    inp = Path(a.input)
    is_video = inp.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")

    def process(bgr):
        pred = predict_frame(model, bgr, a.threshold, a.debug)
        insts = to_arrays(pred)
        if a.top_k and len(insts) > a.top_k:               # quedarse con las K mejores
            insts = sorted(insts, key=lambda x: -float(np.mean(x[:, 2])))[:a.top_k]
        return draw(bgr, insts, names, edges0, a.kp_threshold), len(insts)

    if is_video:
        cap = cv2.VideoCapture(str(inp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps / max(1, a.stride), (w, h))
        i = kept = 0; total_inst = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % a.stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                vis, n = process(frame)
                vw.write(vis); kept += 1; total_inst += n
                if a.max and kept >= a.max:
                    break
            i += 1
        cap.release(); vw.release()
        print(f"[ok] {kept} frames -> {a.out} | instancias/ frame prom: "
              f"{total_inst/max(1,kept):.2f}")
    else:
        files = ([inp] if inp.is_file() else
                 sorted(p for p in inp.iterdir() if p.suffix.lower() in IMG_EXT))
        if a.max:
            files = files[:a.max]
        outdir = Path(a.out); outdir.mkdir(parents=True, exist_ok=True)
        total = 0
        for p in files:
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            vis, n = process(bgr); total += n
            cv2.imwrite(str(outdir / f"viz_{p.stem}.jpg"), vis,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"[ok] {len(files)} imágenes -> {outdir} | instancias prom: "
              f"{total/max(1,len(files)):.2f}")
    print("Si los puntos salen en (0,0) o mal: corre con --debug y pégame la "
          "línea '[debug] tipo de predict' para ajustar el parser de salida.")


if __name__ == "__main__":
    main()
