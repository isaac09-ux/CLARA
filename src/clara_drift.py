#!/usr/bin/env python3
"""
clara_drift.py — Comparar corridas de CLARA para cazar DRIFT y TRAIN-SERVE SKEW.

Práctica de applied-ml/ai-eng aterrizada: el recall del balón es ~34% en un gym y
~68% en otro (docs/integrations.md). Eso es DRIFT por dominio, y hoy nadie lo
vigila. Este tool carga varios `scouting_data.json` y los pone lado a lado:

  - métricas que mandan: ball_detection_rate, ball_frames_oncourt, quality_score,
    filtered_tracks/expected, fps, detector.
  - la run_signature (si existe, v0.8.3+): commit de git, si el árbol estaba sucio,
    umbral, y el HASH de cada modelo — para verificar que el ONNX que sirves es el
    que entrenaste (skew) y que la corrida es reproducible.

Y levanta banderas:
  - spread alto de ball_detection_rate entre clips → drift de dominio (re-calibrar
    umbral / fine-tune para ese gym).
  - git_dirty=True → corrida NO reproducible.
  - mismo detector pero DISTINTO hash de modelo entre corridas → posible skew.

Uso:
    python src/clara_drift.py out/**/scouting_data.json
    python src/clara_drift.py out/clara_v3/scouting_data.json out/Test1/scouting_data.json
"""
import sys
import glob
import json
import os


def _load(path):
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception as e:
        return {"path": path, "error": str(e)[:40]}
    if not isinstance(d, dict):
        return {"path": path, "error": "no es dict"}
    sig = d.get("run_signature") or {}
    models = sig.get("models") or {}
    vb = models.get("vballnet") or {}
    reg = d.get("regime") or {}
    return {
        "path": os.path.relpath(path),
        "video": d.get("video"),
        "detector": d.get("ball_detector"),
        "ball_rate": d.get("ball_detection_rate"),
        "ball_frames": d.get("ball_frames_oncourt"),
        "quality": d.get("quality_score"),
        "tracks": f"{d.get('filtered_tracks','?')}/{d.get('expected_tracks','?')}",
        "fps": d.get("fps"),
        # Bloque regime (R1 2026-07-22): la métrica rectora del tracking es
        # el bbox en px de ENTRADA AL DETECTOR (bracket: <90 muerto, ~101 sano).
        "bbox_in": reg.get("median_bbox_px_detector_input"),
        "regime": reg.get("classification"),
        "commit": sig.get("git_commit"),
        "dirty": sig.get("git_dirty"),
        "thr": (sig.get("params") or {}).get("vballnet_threshold"),
        "vb_hash": vb.get("sha256_16"),
        "has_sig": bool(sig),
    }


def _fnum(v, w=6, p=3):
    return f"{v:>{w}.{p}f}" if isinstance(v, (int, float)) else f"{'—':>{w}}"


def report(paths):
    rows = [_load(p) for p in paths]
    rows = [r for r in rows if "error" not in r]
    if not rows:
        print("no hay scouting_data.json válidos"); return
    print(f"\n{'clip':<34}{'detector':<10}{'ball_rate':>10}{'ball_frm':>9}"
          f"{'qual':>6}{'tracks':>8}{'bbox_in':>8}{'regime':>7}"
          f"{'thr':>5}{'commit':>9}")
    print("─" * 106)
    for r in rows:
        commit = (r["commit"] or "—") + ("*" if r["dirty"] else "")
        print(f"{(r['video'] or r['path'])[:33]:<34}{str(r['detector'])[:9]:<10}"
              f"{_fnum(r['ball_rate'])}{str(r['ball_frames'] or '—'):>9}"
              f"{_fnum(r['quality'],6,1)}{r['tracks']:>8}"
              f"{_fnum(r['bbox_in'],8,1)}{str(r['regime'] or '—'):>7}"
              f"{str(r['thr'] or '—'):>5}{commit:>9}")
    print("─" * 106)

    # ── Banderas ──
    rates = [r["ball_rate"] for r in rows if isinstance(r["ball_rate"], (int, float))]
    print("\nBanderas:")
    if len(rates) >= 2:
        spread = max(rates) - min(rates)
        msg = "DRIFT de dominio" if spread > 0.30 else "ok"
        print(f"  • ball_detection_rate: min={min(rates):.2f} max={max(rates):.2f} "
              f"spread={spread:.2f} → {msg}"
              f"{'  (re-calibra umbral / fine-tune para el gym flojo)' if spread>0.30 else ''}")
    chicos = [r for r in rows if r["regime"] == "small"]
    if chicos:
        print(f"  • {len(chicos)} corrida(s) en RÉGIMEN CHICO (bbox_in <90px "
              f"o <3 dets/muestra) → tracks no confiables ahí: "
              f"{', '.join((r['video'] or r['path'])[:24] for r in chicos)}")
    n_sig = sum(1 for r in rows if r["has_sig"])
    print(f"  • run_signature presente: {n_sig}/{len(rows)} "
          f"{'(corre con CLARA v0.8.3+ para reproducibilidad)' if n_sig < len(rows) else ''}")
    dirty = [r for r in rows if r["dirty"]]
    if dirty:
        print(f"  • {len(dirty)} corrida(s) con git SUCIO → NO reproducibles: "
              f"{', '.join((r['video'] or r['path'])[:20] for r in dirty)}")
    # skew: mismo detector, distinto hash de modelo
    hashes = {}
    for r in rows:
        if r["vb_hash"]:
            hashes.setdefault(r["vb_hash"], []).append(r["video"] or r["path"])
    if len(hashes) > 1:
        print(f"  • ⚠ {len(hashes)} HASHES distintos de VballNet entre corridas "
              f"→ posible train-serve skew (¿sirves el modelo que mediste?)")
    elif len(hashes) == 1:
        print("  • VballNet: mismo hash en todas las corridas con firma (sin skew)")


def main():
    args = sys.argv[1:]
    paths = []
    for a in args:
        paths.extend(sorted(glob.glob(a, recursive=True)) if any(c in a for c in "*?[") else [a])
    if not paths:
        print("uso: python src/clara_drift.py <scouting_data.json ...|glob>")
        sys.exit(1)
    report(paths)


if __name__ == "__main__":
    try:  # box-chars ─/✓ revientan en consolas Windows cp1252 sin esto
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
