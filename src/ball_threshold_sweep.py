#!/usr/bin/env python3
"""ball_threshold_sweep.py v0.1 — Barrido del umbral de VballNet.

El umbral del heatmap (`HEATMAP_THRESHOLD`, default 0.5) es el lever de recall
MÁS BARATO de CLARA: no reentrena nada, solo decide cuán seguro debe estar
VballNet para reportar un balón. Bajarlo sube recall (más balones, más ruido);
subirlo sube precisión. Como el recall del balón gatea TODO lo de aguas abajo
(segment_rallies y touch_machine se alimentan de las detecciones), elegirlo bien
es plata gratis.

Este post-procesador corre VballNet UNA sola vez al umbral más bajo de la
rejilla y luego filtra por confianza para mostrarte, sin re-inferir, cuántas
detecciones y qué cobertura de frames deja cada umbral. Con un ball.csv de
ground-truth (Frame,Visibility,X,Y — el formato TrackNet/VballNet) calcula
recall / precision / F1 REALES por umbral, para que elijas con datos y no a ojo.

Uso:
    # Sin ground-truth: conteo de detecciones y cobertura por umbral
    python ball_threshold_sweep.py video.mp4 --model VballNet.onnx

    # Con ground-truth: recall/precision/F1 reales (marca el mejor F1)
    python ball_threshold_sweep.py video.mp4 --model VballNet.onnx \
        --ground-truth ball.csv --match-radius 12 --plot

Diseñado como los otros post-procesadores (touch_machine, jump_index): la lógica
de barrido/evaluación es PURA y testeable sin el stack pesado; sólo el CLI
importa onnxruntime vía ball_vballnet.
"""

import argparse
import json
from pathlib import Path

VERSION = "0.1"

# Rejilla de umbrales por defecto y radio de match (px en coords ORIGINALES del
# video, que es lo que devuelven ball_vballnet.detect_balls y un ball.csv).
DEFAULT_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DEFAULT_MATCH_RADIUS_PX = 12.0


# ─── Lógica pura (testeable sin cv2/onnxruntime) ────────────────────────

def parse_thresholds(spec):
    """'0.1,0.3,0.5' → [0.1, 0.3, 0.5] (ordenado, sin duplicados)."""
    out = sorted({float(x) for x in str(spec).split(",") if x.strip() != ""})
    if not out:
        raise ValueError("rejilla de umbrales vacía")
    for t in out:
        if not 0.0 <= t <= 1.0:
            raise ValueError(f"umbral fuera de [0,1]: {t}")
    return out


def _detections_by_frame(detections):
    """{frame: detección más confiada}. VballNet da ≤1 por frame (argmax del
    heatmap), pero por si acaso nos quedamos con la de mayor confianza."""
    by_frame = {}
    for d in detections:
        fr = d["frame"]
        if (fr not in by_frame
                or d.get("confidence", 1.0) > by_frame[fr].get("confidence", 1.0)):
            by_frame[fr] = d
    return by_frame


def sweep_counts(detections, thresholds):
    """Por cada umbral: nº de detecciones que lo superan y frames únicos cubiertos.

    detections: lista de dicts con al menos 'frame' y 'confidence'.
    Devuelve lista de dicts {threshold, n_det, n_frames} ordenada por umbral.
    Sin ground-truth no hay recall/precision: esto es solo un proxy de cuánto
    "abre" o "cierra" cada umbral.
    """
    by_frame = _detections_by_frame(detections)
    rows = []
    for t in sorted(set(thresholds)):
        frames = {fr for fr, d in by_frame.items()
                  if d.get("confidence", 1.0) >= t}
        rows.append({
            "threshold": round(t, 4),
            "n_det": len(frames),     # ≤1 det por frame → n_det == n_frames
            "n_frames": len(frames),
        })
    return rows


def evaluate(detections, truth, thresholds, match_radius_px=DEFAULT_MATCH_RADIUS_PX):
    """recall / precision / F1 por umbral contra un ground-truth.

    truth: {frame: (x, y)} de los frames con balón visible.
    Para cada umbral t (VballNet reporta ≤1 detección por frame):
      TP = frame con balón real Y detección (conf≥t) a ≤match_radius del real.
      FP = detección (conf≥t) sin balón real cerca (mal sitio, o frame sin balón).
      FN = frame con balón real sin detección válida.
    recall = TP/|truth|, precision = TP/n_det, f1 = media armónica.
    """
    by_frame = _detections_by_frame(detections)
    n_truth = len(truth)
    r2 = float(match_radius_px) * float(match_radius_px)
    rows = []
    for t in sorted(set(thresholds)):
        tp = fp = n_det = 0
        for fr, d in by_frame.items():
            if d.get("confidence", 1.0) < t:
                continue
            n_det += 1
            gt = truth.get(fr)
            if gt is not None:
                dx, dy = d["x"] - gt[0], d["y"] - gt[1]
                if dx * dx + dy * dy <= r2:
                    tp += 1
                else:
                    fp += 1
            else:
                fp += 1
        fn = n_truth - tp
        recall = tp / n_truth if n_truth else 0.0
        precision = tp / n_det if n_det else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        rows.append({
            "threshold": round(t, 4), "n_det": n_det,
            "tp": tp, "fp": fp, "fn": fn,
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "f1": round(f1, 4),
        })
    return rows


def best_by_f1(eval_rows):
    """La fila de mayor F1 (desempate: mayor recall). None si la lista vacía."""
    if not eval_rows:
        return None
    return max(eval_rows, key=lambda r: (r["f1"], r["recall"]))


def pick_winner(model_bests):
    """De [(model_name, best_row|None), ...] elige el de mayor F1 (desempate recall).

    Es la pieza de "best-checkpoint por la métrica de PRODUCCIÓN de CLARA": al
    fine-tunear VballNet exportas varios .onnx; en vez de elegir por el Acc@5px del
    repo upstream (que no es lo que gatea el pipeline), eliges por el F1@radio que
    SÍ importa. Devuelve (model_name, best_row) o None si ninguno tuvo F1.
    """
    cand = [(m, b) for m, b in model_bests if b]
    if not cand:
        return None
    return max(cand, key=lambda mb: (mb[1]["f1"], mb[1]["recall"]))


# ─── E/S: ground-truth ──────────────────────────────────────────────────

def load_truth_csv(path):
    """Lee un ball.csv de ground-truth: Frame,Visibility,X,Y[,Radius].

    Devuelve {frame: (x, y)} sólo para los frames con Visibility truthy (balón
    visible). Acepta los encabezados en cualquier capitalización (es el formato
    que escupen los repos TrackNet/VballNet).
    """
    import csv
    truth = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fieldmap = {(k or "").lower().strip(): k for k in (reader.fieldnames or [])}
        missing = [c for c in ("frame", "visibility", "x", "y")
                   if c not in fieldmap]
        if missing:
            raise ValueError(
                f"{path}: faltan columnas {missing}. Esperado "
                "Frame,Visibility,X,Y (formato TrackNet/VballNet).")
        for row in reader:
            vis = str(row[fieldmap["visibility"]]).strip().lower()
            if vis in ("0", "0.0", "", "false", "none"):
                continue
            fr = int(float(row[fieldmap["frame"]]))
            truth[fr] = (float(row[fieldmap["x"]]), float(row[fieldmap["y"]]))
    return truth


# ─── Presentación ────────────────────────────────────────────────────────

def print_count_table(rows):
    print("\n┌─ Barrido de umbral (sin ground-truth) ──────────")
    print("│  umbral   detecciones   frames con balón")
    for r in rows:
        print(f"│   {r['threshold']:<6}  {r['n_det']:>10}   {r['n_frames']:>14}")
    print("└──────────────────────────────────────────────────")


def print_eval_table(rows):
    print("\n┌─ Barrido de umbral (vs ground-truth) ───────────────────────")
    print("│  umbral   det    TP    FP    FN   recall  precision    F1")
    for r in rows:
        print(f"│   {r['threshold']:<6} {r['n_det']:>4}  {r['tp']:>4}  "
              f"{r['fp']:>4}  {r['fn']:>4}   {r['recall']:.3f}     "
              f"{r['precision']:.3f}   {r['f1']:.3f}")
    print("└──────────────────────────────────────────────────────────────")


def save_plot(rows, has_truth, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("⚠ matplotlib no instalado, saltando plot")
        return
    thr = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    if has_truth:
        ax.plot(thr, [r["recall"] for r in rows], "-o", label="recall")
        ax.plot(thr, [r["precision"] for r in rows], "-s", label="precision")
        ax.plot(thr, [r["f1"] for r in rows], "-^", label="F1")
        b = best_by_f1(rows)
        if b:
            ax.axvline(b["threshold"], color="#d33", ls="--", lw=0.8,
                       label=f"mejor F1 @ {b['threshold']}")
        ax.set_ylabel("métrica")
        ax.set_ylim(0, 1.02)
    else:
        ax.plot(thr, [r["n_frames"] for r in rows], "-o",
                label="frames con balón")
        ax.set_ylabel("frames con detección")
    ax.set_xlabel("umbral del heatmap de VballNet")
    ax.set_title(f"ball_threshold_sweep v{VERSION}")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"✓ {out_path}")


# ─── Orquestación ────────────────────────────────────────────────────────

def run(video, model, thresholds, stride=1, ground_truth=None,
        match_radius_px=DEFAULT_MATCH_RADIUS_PX, out=None, plot=False):
    import device_utils
    device_utils.enable_utf8_stdout()
    import ball_vballnet

    thr = sorted(set(thresholds))
    min_thr = min(thr)
    print(f"▸ VballNet UNA vez @ threshold={min_thr} (stride={stride}) — "
          "luego se filtra por confianza sin re-inferir")
    dets = ball_vballnet.detect_balls(video, model, threshold=min_thr,
                                      stride=stride, device=None)
    print(f"▸ {len(dets)} detecciones candidatas (conf ≥ {min_thr})")

    result = {
        "tool": "ball_threshold_sweep", "version": VERSION,
        "video": str(video), "model": Path(model).name,
        "stride": stride, "min_threshold": min_thr,
        "n_candidates": len(dets), "thresholds": thr,
    }

    if ground_truth:
        truth = load_truth_csv(ground_truth)
        print(f"▸ ground-truth: {len(truth)} frames con balón visible "
              f"(radio de match {match_radius_px}px)")
        rows = evaluate(dets, truth, thr, match_radius_px)
        print_eval_table(rows)
        best = best_by_f1(rows)
        if best:
            print(f"\n✓ Mejor F1: threshold={best['threshold']} → "
                  f"recall={best['recall']}, precision={best['precision']}, "
                  f"F1={best['f1']}")
            print(f"  Úsalo:  python src/clara.py {Path(video).name} "
                  f"--ball-detector vballnet --vballnet-model {Path(model).name} "
                  f"--vballnet-threshold {best['threshold']} …")
        result.update(mode="evaluation", match_radius_px=match_radius_px,
                      rows=rows, best_f1=best)
    else:
        rows = sweep_counts(dets, thr)
        print_count_table(rows)
        print("\n⚠ Sin --ground-truth NO hay recall/precision reales, solo "
              "conteo y cobertura. Etiqueta un clip corto (ball.csv con "
              "Frame,Visibility,X,Y) para medir de verdad y elegir por F1.")
        result.update(mode="counts", rows=rows)

    if out:
        Path(out).write_text(json.dumps(result, indent=2))
        print(f"✓ {out}")
    if plot:
        plot_path = (Path(out).with_suffix(".png") if out
                     else Path(video).with_name(Path(video).stem + "_sweep.png"))
        save_plot(rows, ground_truth is not None, plot_path)
    return result


def save_select_plot(all_rows, out_path):
    """Una curva F1-vs-umbral por modelo, superpuestas (para --select-best)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("⚠ matplotlib no instalado, saltando plot")
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, rows in all_rows.items():
        ax.plot([r["threshold"] for r in rows], [r["f1"] for r in rows],
                "-o", label=name[:30])
    ax.set_xlabel("umbral del heatmap de VballNet")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.02)
    ax.set_title("select-best: F1 por modelo")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"✓ {out_path}")


def run_select(video, models, thresholds, ground_truth,
               match_radius_px=DEFAULT_MATCH_RADIUS_PX, stride=1, out=None, plot=False):
    """Corre el barrido sobre VARIOS .onnx y elige el mejor (modelo, umbral) por F1.

    Es el harness de selección de un fine-tune de VballNet: en vez de elegir el
    checkpoint por el Acc@5px del repo upstream, lo eliges por el recall/F1@radio
    que gatea el pipeline de CLARA. Una pasada de VballNet por modelo (al umbral
    más bajo) y se filtra por confianza sin re-inferir.
    """
    import device_utils
    device_utils.enable_utf8_stdout()
    import ball_vballnet

    if not ground_truth:
        raise ValueError(
            "--select-best necesita --ground-truth: sin él no hay F1 que comparar "
            "entre modelos. Etiqueta un clip held-out (ball.csv).")
    truth = load_truth_csv(ground_truth)
    thr = sorted(set(thresholds))
    min_thr = min(thr)
    print(f"▸ ground-truth: {len(truth)} frames con balón visible "
          f"(radio {match_radius_px}px) | {len(models)} modelos · barrido {thr}")

    model_bests, all_rows = [], {}
    for m in models:
        name = Path(m).name
        print(f"\n── {name} — VballNet @ {min_thr} (una pasada, luego filtro) ──")
        dets = ball_vballnet.detect_balls(video, m, threshold=min_thr,
                                          stride=stride, device=None)
        rows = evaluate(dets, truth, thr, match_radius_px)
        best = best_by_f1(rows)
        all_rows[name] = rows
        model_bests.append((name, best))
        if best:
            print(f"   mejor F1={best['f1']} @ thr={best['threshold']} "
                  f"(recall={best['recall']}, precision={best['precision']})")
        else:
            print("   sin F1 (¿0 detecciones o GT vacío?)")

    print("\n┌─ Comparación de modelos (su mejor F1) ──────────────────────")
    print("│  modelo                                   thr    F1   recall   prec")
    for name, b in sorted(model_bests,
                          key=lambda mb: -(mb[1]["f1"] if mb[1] else -1.0)):
        if b:
            print(f"│  {name[:40]:<40} {b['threshold']:<5} {b['f1']:.3f}  "
                  f"{b['recall']:.3f}   {b['precision']:.3f}")
        else:
            print(f"│  {name[:40]:<40}   (sin F1)")
    print("└──────────────────────────────────────────────────────────────")

    win = pick_winner(model_bests)
    if win:
        wn, wb = win
        print(f"\n✓ GANADOR: {wn} @ threshold={wb['threshold']} "
              f"(F1={wb['f1']}, recall={wb['recall']}, precision={wb['precision']})")
        print(f"  Úsalo:  python src/clara.py video.mp4 --ball-detector vballnet "
              f"--vballnet-model {wn} --vballnet-threshold {wb['threshold']} …")

    result = {
        "tool": "ball_threshold_sweep", "version": VERSION, "mode": "select-best",
        "video": str(video), "ground_truth": str(ground_truth),
        "match_radius_px": match_radius_px,
        "models": all_rows,
        "winner": ({"model": win[0], **win[1]} if win else None),
    }
    if out:
        Path(out).write_text(json.dumps(result, indent=2))
        print(f"✓ {out}")
    if plot:
        plot_path = (Path(out).with_suffix(".png") if out
                     else Path(video).with_name(Path(video).stem + "_select.png"))
        save_select_plot(all_rows, plot_path)
    return result


def main():
    p = argparse.ArgumentParser(description=f"ball_threshold_sweep v{VERSION}")
    p.add_argument("video", help="video .mp4 a evaluar")
    p.add_argument("--model", help="modelo VballNet (.onnx)")
    p.add_argument("--select-best", nargs="+", default=None, metavar="ONNX",
                   help="varios .onnx (p.ej. models/finetune/*.onnx): corre el barrido "
                        "sobre cada uno y elige el mejor (modelo, umbral) por F1. "
                        "Necesita --ground-truth.")
    p.add_argument("--thresholds", default=",".join(str(t) for t in DEFAULT_THRESHOLDS),
                   help="rejilla de umbrales separada por comas "
                        f"(default: {','.join(str(t) for t in DEFAULT_THRESHOLDS)})")
    p.add_argument("--stride", type=int, default=1,
                   help="submuestreo del buffer de VballNet (1=todos los frames)")
    p.add_argument("--ground-truth", default=None,
                   help="ball.csv (Frame,Visibility,X,Y) para recall/precision/F1 reales")
    p.add_argument("--match-radius", type=float, default=DEFAULT_MATCH_RADIUS_PX,
                   help=f"radio en px para contar un acierto (default {DEFAULT_MATCH_RADIUS_PX})")
    p.add_argument("--out", default=None, help="vuelca el resultado a JSON")
    p.add_argument("--plot", action="store_true", help="PNG recall/precision/F1 vs umbral")
    a = p.parse_args()
    if a.select_best:
        run_select(a.video, a.select_best, parse_thresholds(a.thresholds),
                   ground_truth=a.ground_truth, match_radius_px=a.match_radius,
                   stride=a.stride, out=a.out, plot=a.plot)
    else:
        if not a.model:
            p.error("se requiere --model <onnx> (o --select-best <onnx...> para comparar varios)")
        run(a.video, a.model, parse_thresholds(a.thresholds), stride=a.stride,
            ground_truth=a.ground_truth, match_radius_px=a.match_radius,
            out=a.out, plot=a.plot)


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()
    main()
