#!/usr/bin/env python3
"""
ball_smoke.py — Paso 0 del diagnóstico de recall del balón (UMBRAL vs DETECCIÓN).

Sin etiquetar nada. Toma las detecciones de VballNet a umbral BAJO (csv de
ball_vballnet.py @0.1) y el baseline @0.5 (caché .vballnet_cache.json del clip), y
responde la pregunta de la inversión de hoy:

  ¿Bajar el umbral RECUPERA el balón a través del rally (→ era UMBRAL, se gana
  cambiando un flag) o los huecos siguen vacíos / solo aparece ruido (→ es
  DETECCIÓN, toca fine-tune)?

Tres salidas:
  1. Tabla cobertura-vs-umbral (reusa ball_threshold_sweep.sweep_counts).
  2. Análisis de HUECOS del baseline @0.5: de cada frame-hueco, ¿hay un candidato
     de baja confianza, y cae SOBRE la trayectoria interpolada del balón (señal) o
     lejos (ruido)?  → veredicto cuantitativo umbral/detección.
  3. Render visual: MP4 anotado de la ventana de rally más densa (candidatos
     coloreados por confianza) + montajes por hueco (idiom de touch_gt.py).

Uso:
    python ball_smoke.py            # usa out/Test1_* por defecto
NO commitear: tooling de diagnóstico contenido.
"""
import sys, os, csv, json, argparse
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import ball_threshold_sweep as bts

DEF_CLIP   = os.path.join(ROOT, "out", "Test1_clip.mp4")
DEF_DETS01 = os.path.join(ROOT, "out", "Test1_ball_0.1.csv")
DEF_CACHE  = os.path.join(ROOT, "out", "Test1_clip.vballnet_cache.json")
DEF_OUT    = os.path.join(ROOT, "out", "Test1_ball_smoke")

# Clasificación de huecos
MAX_GAP_FOR_INTERP = 15   # huecos > esto = balón fuera de juego, no se juzgan
ON_TRAJ_TOL_PX     = 45   # candidato a <= esto px de la interp lineal = "sobre trayectoria"
WIN_SECONDS        = 45   # ventana del MP4 anotado (la de rally más denso)


def load_low_csv(p):
    out = []
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            out.append({"frame": int(float(r["frame"])),
                        "x": float(r["x"]), "y": float(r["y"]),
                        "radius": float(r.get("radius") or 6),
                        "confidence": float(r["confidence"])})
    return out


def load_baseline(cache_path, thr=0.5):
    d = json.load(open(cache_path, encoding="utf-8"))
    dets = d.get("detections", [])
    return {x["frame"]: (x["x"], x["y"]) for x in dets
            if x.get("confidence", 1.0) >= thr}


def color_for_conf(c):
    if c >= 0.5:  return (0, 255, 0)      # verde  (lo que ya veías @0.5)
    if c >= 0.3:  return (0, 255, 255)    # amarillo (conf media)
    return (0, 165, 255)                  # naranja (baja conf, lo nuevo @<0.3)


def analyze_gaps(low_by_frame, base_frames, base_pos):
    """Huecos del baseline @0.5 dentro del span de juego. Para cada frame-hueco:
    ¿hay candidato @0.1? ¿cae sobre la interp lineal entre los baseline vecinos?"""
    bf = sorted(base_frames)
    if len(bf) < 2:
        return None
    span_lo, span_hi = bf[0], bf[-1]
    bset = set(bf)
    # runs de huecos cortos
    gaps = []  # (prev_bf, next_bf, [gap_frames])
    i = 0
    while i < len(bf) - 1:
        a, b = bf[i], bf[i + 1]
        if b - a > 1:
            glen = b - a - 1
            if glen <= MAX_GAP_FOR_INTERP:
                gaps.append((a, b, list(range(a + 1, b))))
        i += 1

    n_gap = n_cand = n_on = n_off = 0
    per_gap = []
    for a, b, frames in gaps:
        ax, ay = base_pos[a]; bx, by = base_pos[b]
        L = b - a
        rec = {"a": a, "b": b, "frames": frames, "items": []}
        for f in frames:
            n_gap += 1
            u = (f - a) / L
            ex, ey = ax + u * (bx - ax), ay + u * (by - ay)  # interp lineal
            cand = low_by_frame.get(f)
            if cand is None:
                rec["items"].append((f, None, None)); continue
            cx, cy, cc = cand
            dist = ((cx - ex) ** 2 + (cy - ey) ** 2) ** 0.5
            n_cand += 1
            on = dist <= ON_TRAJ_TOL_PX
            n_on += on; n_off += (not on)
            rec["items"].append((f, cand, dist))
        per_gap.append(rec)

    return {"span": (span_lo, span_hi), "n_short_gap_frames": n_gap,
            "n_with_cand": n_cand, "n_on_traj": n_on, "n_off_traj": n_off,
            "n_gaps": len(gaps), "per_gap": per_gap}


def pick_window(base_frames, fps, total, win_s):
    """Ventana de win_s con más detecciones baseline (rally denso)."""
    W = int(win_s * fps)
    if not base_frames:
        return 0, min(total, W)
    bf = np.array(sorted(base_frames))
    best_start, best_count = 0, -1
    for start in range(0, max(1, total - W), int(fps)):  # paso 1s
        c = int(((bf >= start) & (bf < start + W)).sum())
        if c > best_count:
            best_count, best_start = c, start
    return best_start, min(total, best_start + W)


def draw_ball(frame, xy, color, r=14, thick=3):
    x, y = int(round(xy[0])), int(round(xy[1]))
    cv2.circle(frame, (x, y), r, color, thick)
    cv2.drawMarker(frame, (x, y), color, cv2.MARKER_CROSS, r * 2, 1)


def render_window(clip, low_by_frame, base_pos, w0, w1, fps, out_mp4):
    cap = cv2.VideoCapture(clip)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, w0)
    vw = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for g in range(w0, w1):
        ok, frame = cap.read()
        if not ok:
            break
        if g in base_pos:
            draw_ball(frame, base_pos[g], (0, 255, 0), 16, 3)      # baseline @0.5 verde
        elif g in low_by_frame:                                    # SOLO @0.1 (lo nuevo)
            cx, cy, cc = low_by_frame[g]
            draw_ball(frame, (cx, cy), color_for_conf(cc), 14, 3)
        lbl = f"f{g}  t{g/fps:.1f}s"
        cv2.putText(frame, lbl, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
        cv2.putText(frame, "verde=@0.5  amarillo=0.3-0.5  naranja=<0.3 (recuperado)",
                    (10, H-14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)
        vw.write(frame)
    cap.release(); vw.release()


def render_gap_montages(clip, gap_recs, base_pos, low_by_frame, fps, out_dir, n_max=24):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(clip)
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # prioriza huecos con candidato (los interesantes para el veredicto)
    recs = sorted(gap_recs, key=lambda r: -sum(1 for _,c,_ in r["items"] if c), )[:n_max]
    CW, CH = 360, 300
    for k, rec in enumerate(recs):
        a, b = rec["a"], rec["b"]
        g0, g1 = max(0, a - 1), min(nfr - 1, b + 1)
        # centro: media de posiciones conocidas (baseline a/b + candidatos)
        pts = [base_pos[a], base_pos[b]] + [(c[0], c[1]) for _, c, _ in rec["items"] if c]
        cx = sum(p[0] for p in pts)/len(pts); cy = sum(p[1] for p in pts)/len(pts)
        x0 = int(min(max(cx-CW/2,0), 1280-CW)); y0 = int(min(max(cy-CH/2,0), 720-CH))
        cap.set(cv2.CAP_PROP_POS_FRAMES, g0)
        tiles=[]
        for g in range(g0, g1+1):
            ok, fr = cap.read()
            if not ok: fr = np.zeros((720,1280,3), np.uint8)
            if g in base_pos: draw_ball(fr, base_pos[g], (0,255,0), 14, 2)
            elif g in low_by_frame:
                c = low_by_frame[g]; draw_ball(fr, (c[0],c[1]), color_for_conf(c[2]), 12, 2)
            tile = fr[y0:y0+CH, x0:x0+CW].copy()
            if tile.shape[:2]!=(CH,CW):
                tile = cv2.copyMakeBorder(tile,0,CH-tile.shape[0],0,CW-tile.shape[1],cv2.BORDER_CONSTANT)
            inhole = a < g < b
            cv2.rectangle(tile,(1,1),(CW-2,CH-2),(0,0,255) if inhole else (90,90,90),2)
            cv2.putText(tile,f"f{g}",(5,CH-8),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1,cv2.LINE_AA)
            tiles.append(tile)
        strip = cv2.hconcat(tiles)
        hdr = np.zeros((34, strip.shape[1], 3), np.uint8)
        ncand = sum(1 for _,c,_ in rec["items"] if c)
        cv2.putText(hdr, f"hueco @0.5 f{a+1}-{b-1} ({b-a-1}f) | candidatos @0.1: {ncand}/{b-a-1}",
                    (8,23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out_dir, f"gap_{k:02d}_f{a+1}-{b-1}.jpg"), cv2.vconcat([hdr, strip]))
    cap.release()


def main():
    ap = argparse.ArgumentParser(description="ball_smoke — Paso 0 recall del balón")
    ap.add_argument("--clip", default=DEF_CLIP)
    ap.add_argument("--dets", default=DEF_DETS01, help="csv VballNet @umbral bajo")
    ap.add_argument("--cache", default=DEF_CACHE, help="caché baseline @0.5")
    ap.add_argument("--out", default=DEF_OUT)
    ap.add_argument("--no-render", action="store_true", help="solo stats, sin MP4/montajes")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    low = load_low_csv(a.dets)
    low_by_frame = {d["frame"]: (d["x"], d["y"], d["confidence"]) for d in low}
    base_pos = load_baseline(a.cache, 0.5)
    base_frames = set(base_pos)

    cap = cv2.VideoCapture(a.clip); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    print(f"clip={os.path.basename(a.clip)} fps={fps:.1f} total={total}")
    print(f"@0.1 dets={len(low)} (frames cubiertos {len(low_by_frame)}) | "
          f"@0.5 baseline frames={len(base_frames)}")

    # ── 1. Cobertura vs umbral (reusa sweep_counts) ──
    print("\n=== COBERTURA vs UMBRAL (Paso 0a) ===")
    thr = [0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5]
    bts.print_count_table(bts.sweep_counts(low, thr))

    # ── 2. Análisis de huecos del baseline @0.5 ──
    print("\n=== HUECOS del baseline @0.5 (Paso 0b — el veredicto) ===")
    g = analyze_gaps(low_by_frame, base_frames, base_pos)
    if g is None:
        print("  baseline insuficiente"); return
    ng, nc, non, noff = g["n_short_gap_frames"], g["n_with_cand"], g["n_on_traj"], g["n_off_traj"]
    print(f"  huecos cortos (<= {MAX_GAP_FOR_INTERP}f): {g['n_gaps']} | frames-hueco: {ng}")
    pct = lambda x,d: f"{100*x/d:.0f}%" if d else "—"
    print(f"  con candidato @0.1:        {nc}/{ng} = {pct(nc,ng)}   (cobertura recuperada por bajar el umbral)")
    print(f"    · SOBRE trayectoria:     {non}/{nc} = {pct(non,nc)}   (<= {ON_TRAJ_TOL_PX}px de la interp = balón real)")
    print(f"    · lejos (ruido):         {noff}/{nc} = {pct(noff,nc)}")
    print(f"  huecos SIN candidato a ninguna conf: {ng-nc}/{ng} = {pct(ng-nc,ng)}")
    # veredicto heurístico
    if ng:
        fill = nc/ng; ontraj = (non/nc) if nc else 0
        print("\n  VEREDICTO (heurístico, confírmalo con el MP4):")
        if fill >= 0.5 and ontraj >= 0.6:
            print(f"    → UMBRAL: bajar el corte llena {pct(nc,ng)} de los huecos y "
                  f"{pct(non,nc)} caen sobre el balón. Ganas recall cambiando el flag.")
        elif fill < 0.25:
            print(f"    → DETECCIÓN: {pct(ng-nc,ng)} de los huecos no tienen candidato ni "
                  f"a 0.1 → el modelo no ve el balón. Toca fine-tune.")
        else:
            print(f"    → AMBIGUO: llena {pct(nc,ng)} y {pct(non,nc)} on-traj. "
                  f"Ve al Paso 1 (ball.csv + sweep --ground-truth).")
    json.dump({k:v for k,v in g.items() if k!="per_gap"},
              open(os.path.join(a.out,"gap_stats.json"),"w"), indent=2)

    # ── 3. Render visual ──
    if not a.no_render:
        w0, w1 = pick_window(base_frames, fps, total, WIN_SECONDS)
        mp4 = os.path.join(a.out, f"annotated_{int(w0/fps)}-{int(w1/fps)}s.mp4")
        print(f"\n  render MP4 ventana densa [{w0/fps:.0f}-{w1/fps:.0f}s] → {mp4}")
        render_window(a.clip, low_by_frame, base_pos, w0, w1, fps, mp4)
        gmd = os.path.join(a.out, "gap_montages")
        render_gap_montages(a.clip, g["per_gap"], base_pos, low_by_frame, fps, gmd)
        print(f"  montajes de huecos → {gmd}")
    print("\n✓ listo")


if __name__ == "__main__":
    import importlib
    try:
        import device_utils; device_utils.enable_utf8_stdout()
    except Exception:
        pass
    main()
