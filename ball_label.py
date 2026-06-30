#!/usr/bin/env python3
"""
ball_label.py — Ensamblar un ball.csv de ground-truth SIN marcar desde cero.

Formato objetivo: TrackNet `Frame,Visibility,X,Y` (lo que come
`ball_threshold_sweep --ground-truth` y `ball_vballnet.load_balls_from_csv`).

Tres modos, del más rápido al más manual:

  prefill     — bootstrap: arranca del candidato que VballNet YA ve a umbral bajo
                (csv de `ball_vballnet.py --threshold 0.1`). Escribe un ball.csv
                BORRADOR (Visibility=1, X/Y del candidato, + conf para triage). Tú
                solo CORRIGES: pones Visibility=0 donde no hay balón / es ruido, y
                ajustas X,Y donde el candidato esté corrido. Mucho menos trabajo que
                marcar cada frame (idiom de touch_gt: confirmar/corregir, no crear).

  frames      — extrae los frames de un segmento (con stride) a JPGs nombrados
                f<idx>.jpg, para etiquetar en labelme (POINT mode) si quieres
                precisión a mano / asistida por SAM3.

  from-labelme — convierte una carpeta de JSONs de labelme (un point por frame) al
                 ball.csv TrackNet. Frames sin point → Visibility=0.

Flujo recomendado (rápido):
    python ball_label.py prefill --dets out/Test1_ball_0.1.csv \
        --start 1500 --end 1800 --stride 3 --out out/ball_label/Test1_draft.csv
    # corriges el borrador en cualquier editor de CSV / labelme
    python src/ball_threshold_sweep.py out/Test1_clip.mp4 \
        --model <onnx> --ground-truth out/ball_label/Test1_draft.csv --plot

Flujo preciso (labelme):
    python ball_label.py frames --clip out/Test1_clip.mp4 --start 1500 --end 1800 --stride 3 \
        --out out/ball_label/frames
    labelme out/ball_label/frames            # marca el balón con POINT en cada frame
    python ball_label.py from-labelme --frames-dir out/ball_label/frames \
        --out out/ball_label/Test1_ball.csv

NO commitear los CSV/JPG de salida (van a out/, ignorado). El script sí.
"""
import os, sys, csv, json, glob, argparse, re


def _read_dets(path):
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.append({"frame": int(float(r["frame"])), "x": float(r["x"]),
                        "y": float(r["y"]), "conf": float(r.get("confidence") or 0.0)})
    return out


def _write_ball_csv(rows, out_path):
    """rows: list de (frame, visibility, x, y, conf). Escribe TrackNet + conf."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Frame", "Visibility", "X", "Y", "conf"])
        for fr, vis, x, y, conf in sorted(rows):
            w.writerow([fr, vis, round(x, 1) if x is not None else "",
                        round(y, 1) if y is not None else "",
                        round(conf, 3) if conf is not None else ""])
    return out_path


# ─── prefill: borrador desde el candidato @umbral-bajo ──────────────────
def prefill(dets_csv, start, end, stride, min_conf, out_path):
    dets = {d["frame"]: d for d in _read_dets(dets_csv)}
    rows, n_low = [], 0
    for fr in range(start, end + 1, stride):
        d = dets.get(fr)
        if d is None or d["conf"] < min_conf:
            rows.append((fr, 0, None, None, None))   # sin candidato → marca no-visible (revísalo)
            continue
        rows.append((fr, 1, d["x"], d["y"], d["conf"]))
        if d["conf"] < 0.35:
            n_low += 1
    _write_ball_csv(rows, out_path)
    n_vis = sum(1 for r in rows if r[1] == 1)
    print(f"✓ borrador: {out_path}")
    print(f"  {len(rows)} frames ({start}-{end} cada {stride}) | "
          f"candidato Visibility=1: {n_vis} ({n_low} con conf<0.35 = REVISA primero)")
    print("  CORRIGE: Visibility=0 donde no haya balón/sea ruido; ajusta X,Y si está corrido.")


# ─── frames: extraer JPGs para labelme ──────────────────────────────────
def extract_frames(clip, start, end, stride, out_dir):
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(clip)
    n = 0
    for fr in range(start, end + 1, stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, frame = cap.read()
        if not ok:
            continue
        cv2.imwrite(os.path.join(out_dir, f"f{fr:06d}.jpg"), frame)
        n += 1
    cap.release()
    print(f"✓ {n} frames → {out_dir}")
    print(f"  Etiqueta:  labelme {out_dir}    (POINT en el centro del balón; sin balón = sin point)")
    print("  Luego:     python ball_label.py from-labelme --frames-dir "
          f"{out_dir} --out <ball.csv>")


# ─── from-labelme: JSON de labelme → ball.csv ───────────────────────────
def from_labelme(frames_dir, out_path):
    rows = []
    jsons = sorted(glob.glob(os.path.join(frames_dir, "*.json")))
    if not jsons:
        raise FileNotFoundError(
            f"No hay JSONs de labelme en {frames_dir} (¿guardaste las anotaciones?).")
    for jp in jsons:
        d = json.load(open(jp, encoding="utf-8"))
        m = re.search(r"f(\d+)", os.path.basename(d.get("imagePath") or jp))
        if not m:
            continue
        fr = int(m.group(1))
        pt = next((s for s in d.get("shapes", [])
                   if s.get("shape_type") == "point" and s.get("points")), None)
        if pt:
            x, y = pt["points"][0]
            rows.append((fr, 1, float(x), float(y), 1.0))
        else:
            rows.append((fr, 0, None, None, None))
    _write_ball_csv(rows, out_path)
    n_vis = sum(1 for r in rows if r[1] == 1)
    print(f"✓ ball.csv: {out_path}  ({len(rows)} frames, {n_vis} con balón visible)")


def main():
    ap = argparse.ArgumentParser(description="Ensamblar ball.csv de GT (TrackNet)")
    sub = ap.add_subparsers(dest="mode", required=True)

    p = sub.add_parser("prefill", help="borrador desde candidato @umbral-bajo")
    p.add_argument("--dets", required=True, help="csv de ball_vballnet.py @threshold bajo")
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--min-conf", type=float, default=0.1)
    p.add_argument("--out", required=True)

    f = sub.add_parser("frames", help="extrae JPGs de un segmento para labelme")
    f.add_argument("--clip", required=True)
    f.add_argument("--start", type=int, required=True)
    f.add_argument("--end", type=int, required=True)
    f.add_argument("--stride", type=int, default=1)
    f.add_argument("--out", required=True, help="carpeta de salida")

    l = sub.add_parser("from-labelme", help="JSONs de labelme → ball.csv")
    l.add_argument("--frames-dir", required=True)
    l.add_argument("--out", required=True)

    a = ap.parse_args()
    if a.mode == "prefill":
        prefill(a.dets, a.start, a.end, a.stride, a.min_conf, a.out)
    elif a.mode == "frames":
        extract_frames(a.clip, a.start, a.end, a.stride, a.out)
    elif a.mode == "from-labelme":
        from_labelme(a.frames_dir, a.out)


if __name__ == "__main__":
    try:  # banners con ✓ revientan en consolas Windows cp1252 sin esto
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
