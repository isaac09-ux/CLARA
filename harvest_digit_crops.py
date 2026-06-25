#!/usr/bin/env python3
"""
harvest_digit_crops.py — cosecha crops de dorsales para fine-tune de OCR.

Recorre TODOS los videos de una carpeta, detecta jugadoras (pose YOLO),
recorta la región del número (torso vía hombros/caderas), y se queda solo con
crops LEGIBLES: jugadora suficientemente grande + nítida (sin motion blur) +
sin duplicados casi-idénticos. La idea es sobre-cosechar candidatos claros y
que tú descartes el resto al anotar.

Salida: una carpeta de crops .jpg con nombres trazables
  {videostem}__f{frame}__p{idx}.jpg
lista para:
  python digit_annotator.py --images <out> --export-yolo

Uso:
  python harvest_digit_crops.py --videos "C:/Users/isaac/Downloads/tests" \
      --out data/dorsales/crops --target 500
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")

# COCO keypoints
L_SHO, R_SHO, L_HIP, R_HIP = 5, 6, 11, 12
KP_CONF = 0.35


def torso_crop(frame, bbox, kp=None, kc=None, pad=0.30):
    """Recorta la región del número (jersey). Con pose usa hombros+caderas
    (más padding para no clipar el número, que en voley va centrado en la
    espalda, debajo del nombre del equipo); si no, cae a proporciones del bbox
    abarcando torso alto→bajo. Se prefiere recall del número sobre tightness:
    el agente lector recorta mentalmente el dígito."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 4:
        return None, False

    cx1 = cy1 = cx2 = cy2 = None
    used_pose = False
    if kp is not None and kc is not None and len(kp) > R_HIP:
        idx = [L_SHO, R_SHO, L_HIP, R_HIP]
        if all(kc[i] >= KP_CONF for i in idx):
            xs = [kp[i][0] for i in idx]
            ys = [kp[i][1] for i in idx]
            cx1, cx2 = min(xs), max(xs)
            cy1, cy2 = min(ys), max(ys)
            # extiende un poco bajo la cadera: el número de espalda suele ir
            # entre hombros y debajo del nombre del equipo.
            cy2 = cy2 + 0.12 * (cy2 - cy1)
            used_pose = True

    if cx1 is None:  # fallback por proporciones del bbox
        cx1 = x1 + 0.05 * bw
        cx2 = x2 - 0.05 * bw
        cy1 = y1 + 0.10 * bh
        cy2 = y1 + 0.72 * bh

    px, py = pad * (cx2 - cx1), pad * (cy2 - cy1)
    ix1 = max(0, int(cx1 - px)); iy1 = max(0, int(cy1 - py))
    ix2 = min(W, int(cx2 + px)); iy2 = min(H, int(cy2 + py))
    if ix2 - ix1 < 6 or iy2 - iy1 < 6:
        return None, used_pose
    return frame[iy1:iy2, ix1:ix2], used_pose


def ahash(crop, hs=8):
    """Hash perceptual simple (average hash) para deduplicar."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (hs, hs), interpolation=cv2.INTER_AREA)
    return (g > g.mean()).flatten()


def hamming(a, b):
    return int(np.count_nonzero(a != b))


def sharpness(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def scan_videos(folder):
    files = []
    for ext in VIDEO_EXTS:
        files += glob.glob(str(Path(folder) / f"*{ext}"))
        files += glob.glob(str(Path(folder) / f"*{ext.upper()}"))
    return sorted(set(files))


def main():
    ap = argparse.ArgumentParser(description="Cosecha crops de dorsales legibles")
    ap.add_argument("--videos", required=True, help="carpeta con videos")
    ap.add_argument("--out", default="data/dorsales/crops", help="carpeta de salida")
    ap.add_argument("--model", default="yolo11n-pose.pt", help="modelo YOLO pose")
    ap.add_argument("--target", type=int, default=500,
                    help="meta total de crops (sobre-cosecha; tú descartas)")
    ap.add_argument("--fps", type=float, default=4.0,
                    help="frames/seg a muestrear por ffmpeg (más = más candidatos)")
    ap.add_argument("--frames-tmp",
                    default="C:/Users/isaac/AppData/Local/Temp/claude/"
                            "C--Users-isaac-Downloads-clara-CLARA/"
                            "5752a87f-d228-43b1-88da-f34bf6d4e7cc/scratchpad/_frames",
                    help="carpeta temporal para frames extraídos por ffmpeg")
    ap.add_argument("--min-person-side", type=int, default=150,
                    help="lado mínimo del bbox de jugadora en px (cercanía)")
    ap.add_argument("--max-person-h", type=int, default=620,
                    help="alto máximo del bbox; descarta espectadores gigantes en 1er plano")
    ap.add_argument("--min-torso-side", type=int, default=22,
                    help="lado mínimo del recorte de torso en px (legibilidad)")
    ap.add_argument("--min-sharpness", type=float, default=35.0,
                    help="varianza Laplaciana mínima (descarta motion blur)")
    ap.add_argument("--conf", type=float, default=0.35, help="conf YOLO persona")
    ap.add_argument("--dedup-dist", type=int, default=6,
                    help="distancia Hamming mínima entre crops del mismo video")
    ap.add_argument("--max-per-frame", type=int, default=4,
                    help="máx crops aceptados por frame muestreado")
    ap.add_argument("--max-per-video", type=int, default=400,
                    help="tope de crops por video (acota el etiquetado)")
    ap.add_argument("--min-aspect", type=float, default=1.2,
                    help="bh/bw mínimo; descarta nucas/torsos anchos de espectador")
    ap.add_argument("--require-pose", action="store_true",
                    help="exige hombros+caderas confiables (jugadora completa, no nuca de tribuna)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    model = YOLO(args.model)

    videos = scan_videos(args.videos)
    if not videos:
        sys.exit(f"No encontré videos en {args.videos}")
    print(f"{len(videos)} videos. Meta: {args.target} crops -> {out}/\n")

    total = 0
    stats = []  # (nombre, aceptados, vistos, sizes)
    for vpath in videos:
        if total >= args.target:
            print(f"(meta alcanzada, salto {Path(vpath).name})")
            continue
        stem = Path(vpath).stem
        # Extrae frames muestreados con ffmpeg (decodifica multihilo, mucho más
        # rápido que seek/decode-todo en OpenCV sobre long-GOP).
        fdir = Path(args.frames_tmp) / stem
        if fdir.exists():
            shutil.rmtree(fdir, ignore_errors=True)
        fdir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", vpath,
             "-vf", f"fps={args.fps}", "-q:v", "3", str(fdir / "f_%06d.jpg")],
            check=False)
        frames = sorted(fdir.glob("f_*.jpg"))
        if not frames:
            print(f"⚠ {stem}: ffmpeg no extrajo frames; salto.")
            shutil.rmtree(fdir, ignore_errors=True)
            continue

        kept_hashes = []
        accepted = 0
        sizes = []
        cap_hit = False
        print(f"▶ {stem}  ({len(frames)} muestras @ {args.fps}fps)")
        for si, fp in enumerate(frames):
            frame = cv2.imread(str(fp))
            if frame is None:
                continue
            fidx_cur = si
            if si and si % 300 == 0:
                print(f"  ... {si}/{len(frames)} muestras, {accepted} crops")

            res = model.predict(frame, conf=args.conf, classes=[0],
                                verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            boxes = res.boxes.xyxy.cpu().numpy()
            kxy = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None
            kcf = res.keypoints.conf.cpu().numpy() if (res.keypoints is not None
                  and res.keypoints.conf is not None) else None

            # mayores primero (jugadoras cercanas = números más legibles)
            order = np.argsort([-((b[2]-b[0])*(b[3]-b[1])) for b in boxes])
            per_frame = 0
            for oi in order:
                if per_frame >= args.max_per_frame:
                    break
                b = boxes[oi]
                bw, bh = b[2]-b[0], b[3]-b[1]
                if min(bw, bh) < args.min_person_side:
                    continue
                if bh > args.max_person_h:   # blob de tribuna en primer plano
                    continue
                if bw <= 0 or bh / bw < args.min_aspect:  # nuca/torso ancho
                    continue
                kp = kxy[oi] if kxy is not None else None
                kc = kcf[oi] if kcf is not None else None
                crop, used_pose = torso_crop(frame, b, kp, kc)
                if crop is None:
                    continue
                if args.require_pose and not used_pose:  # sin caderas+hombros = recorta cabeza de espectador
                    continue
                ch, cw = crop.shape[:2]
                if min(ch, cw) < args.min_torso_side:
                    continue
                if sharpness(crop) < args.min_sharpness:
                    continue
                h = ahash(crop)
                if any(hamming(h, k) < args.dedup_dist for k in kept_hashes):
                    continue
                kept_hashes.append(h)
                fn = out / f"{stem}__f{fidx_cur:06d}__p{int(oi)}.jpg"
                cv2.imwrite(str(fn), crop)
                accepted += 1
                per_frame += 1
                total += 1
                sizes.append(min(ch, cw))
                if accepted >= args.max_per_video:
                    cap_hit = True
                    break
                if total >= args.target:
                    break
            if cap_hit or total >= args.target:
                break
        shutil.rmtree(fdir, ignore_errors=True)
        med = int(np.median(sizes)) if sizes else 0
        print(f"  ✓ {accepted} crops (torso min-side mediana {med}px)  | total {total}\n")
        stats.append((stem, accepted, med))

    print("=" * 56)
    print(f"TOTAL: {total} crops -> {out}/")
    for stem, acc, med in stats:
        print(f"  {acc:4d}  {stem}  (mediana {med}px)")
    print("\nSiguiente paso — anotar dígitos:")
    print(f"  python digit_annotator.py --images {out} --export-yolo")


if __name__ == "__main__":
    main()
