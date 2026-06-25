#!/usr/bin/env python3
"""
touch_gt.py — Labeler MÍNIMO de ground-truth de toques + scoring.

Herramienta de validación CONTENIDA para la Fase 3 del hardening del Kalman.
NO está commiteada a propósito: es para decidir, con datos, si los toques que el
Kalman genera sobre frames interpolados (artefactos de re-adquisición) son toques
REALES o no — y de paso medir precisión/recall de la señal filtrada vs cruda.

Dos modos:
  build : genera, para el clip out/Test1_clip.mp4, los CANDIDATOS de toque
          (unión de los streams filtrado y crudo), un MONTAJE por candidato
          (balón marcado, ±3 frames de contexto) y una plantilla labels.csv.
          Ordena los candidatos poniendo PRIMERO los interpolados/re-adquisición
          (los que están en duda), para que puedas etiquetar solo esos si quieres.
  score : lee labels.csv (rellenaste is_touch ∈ {0,1}) y reporta:
            · tasa-real de candidatos interpolados vs reales vs solo-crudo
            · precisión de cada stream (filtrado, crudo, filtrado-sin-artefactos)
            · recall si añades toques perdidos en missed.csv

Uso:
    python touch_gt.py build
    # … abres out/Test1/touch_gt/montages/*.jpg y rellenas labels.csv (is_touch)…
    python touch_gt.py score
"""
import sys, os, json, csv, argparse, subprocess
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import touch_machine as tm

CLIP  = os.path.join(ROOT, "out", "Test1_clip.mp4")
SC    = os.path.join(ROOT, "out", "Test1", "scouting_data.json")
CACHE = os.path.join(ROOT, "out", "Test1_clip.vballnet_cache.json")
OUT   = os.path.join(ROOT, "out", "Test1", "touch_gt")
MONT  = os.path.join(OUT, "montages")
LABELS = os.path.join(OUT, "labels.csv")
CANDJS = os.path.join(OUT, "candidates.json")

REACQ_TOL = 2     # ≤ este nº de frames del borde de re-adquisición = "@reacq"
DEDUP_TOL = 2     # toques de distinto stream a ≤ este nº de frames = mismo candidato
MATCH_TOL = 2     # para scoring: un toque casa con un candidato a ≤ este nº de frames


# ─── Carga + streams (idéntico al análisis de la Fase 3) ───────────────
def _load():
    sc = json.load(open(SC, encoding="utf-8"))
    bt = sc["ball_track"]
    fps = sc.get("fps") or 30.0
    cache = json.load(open(CACHE, encoding="utf-8"))
    cmap = {d["frame"]: (d["x"], d["y"], d["confidence"])
            for d in cache["detections"] if isinstance(d, dict) and "frame" in d}
    return sc, bt, fps, cmap


def _streams(sc, bt, fps, cmap):
    ballf = tm.reconstruct_ball(bt, tm.MAX_GAP_INTERP_FRAMES, tm.SMOOTH_WINDOW)
    tf = tm.detect_touches(ballf, fps)[0]
    raw_stream = [{"frame": b["frame"], "img_x": cmap[b["frame"]][0],
                   "img_y": cmap[b["frame"]][1], "conf": cmap[b["frame"]][2],
                   "is_interpolated": False}
                  for b in bt if not b.get("is_interpolated") and b["frame"] in cmap]
    tr = tm.detect_touches(
        tm.reconstruct_ball(raw_stream, tm.MAX_GAP_INTERP_FRAMES, tm.SMOOTH_WINDOW),
        fps)[0]
    return tf, tr, ballf


def _gap_structure(ballf):
    """Devuelve (trailing_edges set de índices, fn gap_len_at(idx))."""
    present = ballf["present"]; n = len(present)
    trailing = set()
    for i in range(1, n):
        if not present[i-1] and present[i]:
            trailing.add(i-1)
    runs = []
    i = 0
    while i < n:
        if not present[i]:
            j = i
            while j < n and not present[j]:
                j += 1
            runs.append((i, j-1, j-i)); i = j
        else:
            i += 1
    def gap_len_at(idx):
        for a, b, L in runs:
            if a <= idx <= b:
                return L
        return 0
    return trailing, gap_len_at, ballf["f_min"]


# ─── BUILD ─────────────────────────────────────────────────────────────
def build():
    os.makedirs(MONT, exist_ok=True)
    sc, bt, fps, cmap = _load()
    tf, tr, ballf = _streams(sc, bt, fps, cmap)
    trailing, gap_len_at, f_min = _gap_structure(ballf)

    ff = {t["frame"] for t in tf}
    fr = {t["frame"] for t in tr}
    interp_frames = {t["frame"] for t in tf if t.get("is_interpolated")}
    # mapa frame -> touch filtrado (para track_id si lo hubiera) — opcional
    # Posiciones del balón por frame para dibujar
    filt_pos = {b["frame"]: (b["img_x"], b["img_y"], bool(b.get("is_interpolated")))
                for b in bt}

    # Candidatos: unión de frames de toque, agrupando los que están a ≤DEDUP_TOL
    allf = sorted(ff | fr)
    candidates = []
    used = [False] * len(allf)
    for i, f in enumerate(allf):
        if used[i]:
            continue
        group = [f]
        used[i] = True
        for j in range(i+1, len(allf)):
            if allf[j] - group[-1] <= DEDUP_TOL:
                group.append(allf[j]); used[j] = True
            else:
                break
        # representante: prioriza un frame que sea de filtered
        rep = next((g for g in group if g in ff), group[0])
        idx = rep - f_min
        is_interp = rep in interp_frames or any(g in interp_frames for g in group)
        gl = gap_len_at(idx)
        reacq = any(abs((g - f_min) - te) <= REACQ_TOL for g in group for te in trailing)
        candidates.append({
            "frame": int(rep),
            "time_s": round(rep / fps, 2),
            "in_filtered": bool(rep in ff or any(g in ff for g in group)),
            "in_raw": bool(rep in fr or any(g in fr for g in group)),
            "kind": "interp" if is_interp else "real",
            "gap_len": int(gl),
            "at_reacq": bool(reacq),
            "group": [int(g) for g in group],
        })

    # Orden de etiquetado: primero lo que está EN DUDA (interp@reacq de hueco largo),
    # luego interp, luego solo-crudo, luego real. Así puedes parar tras los decisivos.
    def prio(c):
        if c["kind"] == "interp" and c["at_reacq"] and c["gap_len"] > 5:
            return 0
        if c["kind"] == "interp":
            return 1
        if c["in_raw"] and not c["in_filtered"]:
            return 2
        return 3
    candidates.sort(key=lambda c: (prio(c), c["frame"]))

    json.dump({"clip": "Test1_clip.mp4", "fps": fps,
               "n_filtered": len(tf), "n_raw": len(tr),
               "n_candidates": len(candidates), "candidates": candidates},
              open(CANDJS, "w"), indent=2)

    # Montajes
    cap = cv2.VideoCapture(CLIP)
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows = []
    for k, c in enumerate(candidates):
        f = c["frame"]
        name = f"cand_{k:03d}_f{f}_{c['kind']}{'_reacq' if c['at_reacq'] else ''}.jpg"
        _montage(cap, f, filt_pos, cmap, nfr, fps, c, k,
                 os.path.join(MONT, name))
        rows.append({
            "idx": k, "frame": f, "time_s": c["time_s"],
            "streams": ("F" if c["in_filtered"] else "") + ("R" if c["in_raw"] else ""),
            "kind": c["kind"], "gap_len": c["gap_len"],
            "at_reacq": int(c["at_reacq"]), "montage": name,
            "is_touch": "", "player": "", "notes": "",
        })
    cap.release()

    with open(LABELS, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # Sub-clip de recall (opcional): 150–210 s para cazar toques NO detectados
    sub = os.path.join(OUT, "recall_150-210s.mp4")
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "150",
                        "-i", CLIP, "-t", "60", "-c", "copy", sub], check=True)
        sub_ok = True
    except Exception as e:
        sub_ok = False
        print(f"⚠ no pude cortar el sub-clip de recall ({e})")

    _write_readme(len(candidates), interp_frames, candidates, sub_ok, fps)
    n_dudosos = sum(1 for c in candidates if prio(c) == 0)
    n_interp = sum(1 for c in candidates if c["kind"] == "interp")
    print(f"✓ {len(candidates)} candidatos | {n_interp} interpolados "
          f"({n_dudosos} interp@reacq de hueco largo = los más en duda)")
    print(f"✓ montajes:   {MONT}")
    print(f"✓ plantilla:  {LABELS}  (rellena la columna is_touch con 1/0)")
    print(f"✓ instrucciones: {os.path.join(OUT,'README.md')}")
    print("\nSiguiente: abre los montajes, marca is_touch en labels.csv, "
          "y corre  python touch_gt.py score")


def _draw(frame, pos, color, r, thick=3):
    if pos is None:
        return
    x, y = int(round(pos[0])), int(round(pos[1]))
    cv2.circle(frame, (x, y), r, color, thick)
    cv2.drawMarker(frame, (x, y), color, cv2.MARKER_CROSS, r*2, 1)


def _montage(cap, f, filt_pos, cmap, nfr, fps, c, k, path):
    # Footage de scouting = gran angular: el balón y las jugadoras son DIMINUTOS a
    # tamaño completo. Recortamos una ventana ZOOM centrada en el balón (a resolución
    # nativa) para poder juzgar el contacto. Misma caja de recorte en los 7 frames.
    CW, CH = 480, 400          # tamaño del recorte (px nativos)
    half = 3
    g0 = max(0, f - half); g1 = min(nfr - 1, f + half)

    # Centro del recorte: preferimos posiciones de balón REALES (detección verde o
    # cruda amarilla) para mantener en cuadro el balón y las jugadoras; las posiciones
    # interpoladas (naranja, extrapoladas a las gradas) solo se usan si no hay reales.
    pts_real, pts_all = [], []
    for g in range(g0, g1 + 1):
        if g in filt_pos:
            p = (filt_pos[g][0], filt_pos[g][1])
            pts_all.append(p)
            if not filt_pos[g][2]:
                pts_real.append(p)
        if g in cmap:
            p = (cmap[g][0], cmap[g][1])
            pts_all.append(p); pts_real.append(p)
    pts = pts_real or pts_all
    W_full, H_full = 1280, 720
    if pts:
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
    else:
        cx, cy = W_full / 2, H_full / 2
    x0 = int(min(max(cx - CW/2, 0), max(W_full - CW, 0)))
    y0 = int(min(max(cy - CH/2, 0), max(H_full - CH, 0)))

    cap.set(cv2.CAP_PROP_POS_FRAMES, g0)
    tiles = []
    for g in range(g0, g1 + 1):
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((H_full, W_full, 3), np.uint8)
        # balón filtrado (verde=real, naranja=interp Kalman) y crudo (amarillo),
        # dibujados a resolución completa ANTES de recortar.
        if g in filt_pos:
            x, y, it = filt_pos[g]
            _draw(frame, (x, y), (0, 165, 255) if it else (0, 255, 0), 16)
        if g in cmap:
            rx, ry, _ = cmap[g]
            _draw(frame, (rx, ry), (0, 255, 255), 10, 2)
        tile = frame[y0:y0+CH, x0:x0+CW].copy()
        if tile.shape[:2] != (CH, CW):
            tile = cv2.copyMakeBorder(tile, 0, CH-tile.shape[0], 0,
                                      CW-tile.shape[1], cv2.BORDER_CONSTANT)
        if g == f:
            cv2.rectangle(tile, (1, 1), (CW-2, CH-2), (0, 0, 255), 3)
        cv2.putText(tile, f"f{g}", (5, CH-8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    strip = cv2.hconcat(tiles)
    # header
    hdr = np.zeros((44, strip.shape[1], 3), np.uint8)
    txt = (f"#{k}  f{f}  t{f/fps:.1f}s  [{('F' if c['in_filtered'] else '')}"
           f"{('R' if c['in_raw'] else '')}]  {c['kind'].upper()}  "
           f"gap{c['gap_len']}f  {'@REACQ' if c['at_reacq'] else ''}")
    cv2.putText(hdr, txt, (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, cv2.vconcat([hdr, strip]))


def _write_readme(ncand, interp_frames, candidates, sub_ok, fps):
    n_interp = sum(1 for c in candidates if c["kind"] == "interp")
    n_dudosos = sum(1 for c in candidates
                    if c["kind"] == "interp" and c["at_reacq"] and c["gap_len"] > 5)
    txt = f"""# Ground-truth de toques — Test1_clip (validación Fase 3)

Objetivo: decidir CON DATOS si los toques que el Kalman genera sobre frames
interpolados (artefactos de re-adquisición) son toques REALES, antes de borrar
nada o tocar la arquitectura.

## Qué hay aquí
- `montages/cand_###.jpg` — un montaje por candidato de toque ({ncand} en total).
  7 frames (±3 alrededor del candidato, recuadro rojo = el frame del candidato).
  Círculo VERDE = balón detectado real · NARANJA = posición interpolada por el
  Kalman (¡ojo, es inventada!) · AMARILLO = detección cruda de VballNet.
- `labels.csv` — una fila por candidato. **Rellena la columna `is_touch`** con:
    1 = sí, una jugadora tocó/contactó el balón en ese instante
    0 = no (el balón solo pasa/vuela, o no hay contacto)
  (deja vacío lo que no puedas juzgar). `player` y `notes` son opcionales.
- `recall_150-210s.mp4` — {'sub-clip de 60 s para cazar toques que NINGÚN stream detectó' if sub_ok else '(no se generó)'}.

## Orden sugerido (mínimo esfuerzo)
Las filas están ordenadas poniendo PRIMERO lo que está en duda:
  1. {n_dudosos} candidatos INTERP @reacq de hueco largo  ← los decisivos
  2. el resto de los {n_interp} interpolados
  3. los de solo-crudo
  4. los reales (control)
Con etiquetar los ~{n_interp} interpolados (filas de arriba) ya respondemos la
pregunta central. El resto da precisión/recall completos si tienes ganas.

## Recall (opcional)
Mira `recall_150-210s.mp4`. Si ves un toque REAL que no aparezca como candidato,
anótalo en un `missed.csv` con columnas: frame,player,notes
(frame ≈ 150*{fps:.0f} + segundos_en_el_subclip*{fps:.0f}).

## Después
    python touch_gt.py score
Reporta: tasa-real de interpolados vs reales, precisión de filtrado vs crudo vs
filtrado-sin-artefactos, y recall si pusiste missed.csv.
"""
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write(txt)


# ─── SCORE ─────────────────────────────────────────────────────────────
def _nearest_label(frame, labeled):
    """labeled: dict frame->is_touch. Devuelve is_touch del candidato más cercano
    a ≤MATCH_TOL, o None."""
    best, bd = None, None
    for lf, v in labeled.items():
        d = abs(lf - frame)
        if bd is None or d < bd:
            best, bd = v, d
    return best if (bd is not None and bd <= MATCH_TOL) else None


def score():
    if not os.path.exists(LABELS):
        print(f"✗ no existe {LABELS}. Corre antes:  python touch_gt.py build")
        return
    rows = list(csv.DictReader(open(LABELS, encoding="utf-8")))
    def parse(v):
        v = (v or "").strip()
        return int(v) if v in ("0", "1") else None
    labeled = {int(r["frame"]): parse(r["is_touch"]) for r in rows
               if parse(r["is_touch"]) is not None}
    by_kind = {}
    for r in rows:
        v = parse(r["is_touch"])
        if v is None:
            continue
        is_reacq = (r["kind"] == "interp" and r.get("at_reacq") in ("1", 1)
                    and int(r["gap_len"]) > 5)
        key = "interp@reacq(>5f)" if is_reacq else r["kind"]
        by_kind.setdefault(key, []).append(v)
    n_lab = len(labeled)
    print(f"▸ candidatos etiquetados: {n_lab}/{len(rows)}")
    if n_lab == 0:
        print("  (rellena is_touch en labels.csv y vuelve a correr)")
        return

    print("\n=== Tasa-real por tipo de candidato ===")
    for k in ("interp@reacq(>5f)", "interp", "real",):
        if k in by_kind:
            v = by_kind[k]
            print(f"  {k:<18}: {sum(v)}/{len(v)} reales = {100*sum(v)/len(v):.0f}%")
    # solo-crudo
    rawonly = [parse(r["is_touch"]) for r in rows
               if r["streams"] == "R" and parse(r["is_touch"]) is not None]
    if rawonly:
        print(f"  {'solo-crudo':<18}: {sum(rawonly)}/{len(rawonly)} reales = "
              f"{100*sum(rawonly)/len(rawonly):.0f}%")

    # Precisión por stream (sobre los toques de cada stream que estén etiquetados)
    sc, bt, fps, cmap = _load()
    tf, tr, ballf = _streams(sc, bt, fps, cmap)
    trailing, gap_len_at, f_min = _gap_structure(ballf)

    def precision(touches, exclude_reacq=False):
        hits = tot = 0
        for t in touches:
            if exclude_reacq and t.get("is_interpolated"):
                idx = t["frame"] - f_min
                if gap_len_at(idx) > 5 and any(abs(idx-te) <= REACQ_TOL for te in trailing):
                    continue  # lo descartaríamos como artefacto
            lab = _nearest_label(t["frame"], labeled)
            if lab is None:
                continue
            tot += 1; hits += lab
        return hits, tot

    print("\n=== Precisión por stream (sobre toques etiquetados) ===")
    for label, touches, excl in (
            ("filtrado (actual)", tf, False),
            ("filtrado SIN artefactos re-adq", tf, True),
            ("crudo (post-Fase-3)", tr, False)):
        h, tot = precision(touches, excl)
        n = len([t for t in touches]) if not excl else \
            len([t for t in touches if not (t.get("is_interpolated")
                 and gap_len_at(t["frame"]-f_min) > 5
                 and any(abs((t["frame"]-f_min)-te) <= REACQ_TOL for te in trailing))])
        pr = f"{100*h/tot:.0f}%" if tot else "—"
        print(f"  {label:<32}: precisión {h}/{tot} = {pr}  (toques totales={n})")

    # Recall (si hay missed.csv)
    missed_p = os.path.join(OUT, "missed.csv")
    gt_real = {f for f, v in labeled.items() if v == 1}
    if os.path.exists(missed_p):
        for r in csv.DictReader(open(missed_p, encoding="utf-8")):
            try:
                gt_real.add(int(r["frame"]))
            except Exception:
                pass
    if gt_real:
        print(f"\n=== Recall (sobre {len(gt_real)} toques reales conocidos"
              f"{' + missed.csv' if os.path.exists(missed_p) else ''}) ===")
        for label, touches in (("filtrado", tf), ("crudo", tr)):
            tfr = sorted(t["frame"] for t in touches)
            got = sum(1 for g in gt_real
                      if any(abs(g - x) <= MATCH_TOL for x in tfr))
            print(f"  {label:<10}: {got}/{len(gt_real)} = {100*got/len(gt_real):.0f}%")
        if not os.path.exists(missed_p):
            print("  (nota: recall relativo a los candidatos etiquetados; añade "
                  "missed.csv con toques NO detectados para recall absoluto)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="GT mínimo de toques (validación Fase 3)")
    ap.add_argument("mode", choices=["build", "score"])
    a = ap.parse_args()
    (build if a.mode == "build" else score)()
