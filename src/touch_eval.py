# -*- coding: utf-8 -*-
"""
touch_eval — mapa de huecos y barrido de umbrales del detector de toques
contra las etiquetas del maestro (plan touch_machine v3, 2026-07-29).

Verdad: la ola de etiquetado Gemma (manifiesto + etiquetas del maestro
3.5-flash-lite). y=1 si contact && contact_type=="play"; y=0 si
false/junk. visibility=="poor" se EXCLUYE de métricas (ni FP ni hueco) y
se reporta aparte.

SESGO DECLARADO: las ventanas tier C existen porque el detector ACTUAL
disparó; las NEG porque no disparó en ±2s. Esto sirve para comparación
RELATIVA de umbrales y mapa de huecos, no como recall absoluto.

Solo toques con source in (None, "visual"): jamás se calibra el detector
de picos midiendo toques audio/video-recuperados.

Uso:
  python src/touch_eval.py --map
  python src/touch_eval.py --sweep [--min-labels 30]
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
MANIFIESTO = RAIZ / "scratchpad" / "manifiesto_ventanas.jsonl"
# verdad = consolidado de las aulas (scratchpad/consolidador_etiquetas.py);
# override por env para evaluar un maestro suelto.
ETIQUETAS = Path(os.environ.get(
    "TOUCH_EVAL_ETIQUETAS",
    RAIZ / "dataset_gemma" / "etiquetas_consolidadas.jsonl"))
SALIDA_DIR = RAIZ / "scratchpad" / "calibracion_touch"
TOL_S = 0.3
# Fuga geométrica NEG: muestreados a ≥2s de todo toque con ventana ±0.25s,
# pero la v2 abre ±1.5s => el borde alcanza toques reales vecinos. Un y=1
# con toque CONOCIDO a ≤BORDE_MAX_S no es hueco: es el borde asomándose.
BORDE_MAX_S = 2.5
GRID_PCT = (85, 88, 90, 92, 94)
GRID_PROM = (2.0, 2.5, 3.0, 4.0)


def _touches_visuales(touches):
    """Solo el detector de picos: sin audio/video-recuperados."""
    return [t for t in touches if t.get("source") in (None, "visual")]


def cargar_verdad(manifiesto=MANIFIESTO, etiquetas=ETIQUETAS):
    """Join manifiesto↔etiquetas por id normalizado. Devuelve
    {out: [{frame, fps, tier, vista, y, poor}]} y stats."""
    filas = [json.loads(x) for x in
             Path(manifiesto).read_text(encoding="utf-8").splitlines()
             if x.strip()]
    por_id = {f["id"].replace(":", "_"): f for f in filas}
    labels = {}
    vocab = defaultdict(int)
    for x in Path(etiquetas).read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        e = json.loads(x)
        labels[e["id"]] = e
        vocab[str(e.get("contact_type"))] += 1

    verdad = defaultdict(list)
    n_poor = 0
    poor_ids = []
    n_pos = 0
    for lid, e in labels.items():
        m = por_id.get(lid)
        if not m or e.get("error"):
            continue
        poor = e.get("visibility") == "poor"
        y = 1 if (e.get("contact") is True
                  and e.get("contact_type") == "play") else 0
        if poor:
            n_poor += 1
            poor_ids.append(lid)
            continue
        n_pos += y
        verdad[m["out"]].append({
            "frame": m["frame"], "fps": m.get("fps") or 30.0,
            "tier": m["tier"], "vista": m.get("vista", "?"), "y": y,
        })
    if n_pos == 0:
        raise SystemExit(
            "[touch_eval] CERO positivos en las etiquetas — el esquema no "
            f"es el esperado (contact_type=='play'). Vocabulario real "
            f"encontrado: {dict(vocab)}. Revisa el contrato del maestro.")
    return dict(verdad), {"n_poor": n_poor, "poor_ids": poor_ids,
                          "n_labels": sum(len(v) for v in verdad.values()),
                          "n_pos": n_pos, "vocab": dict(vocab)}


def evaluar_touch_set(frames_pred, fps_pred, filas, tol_s=TOL_S):
    """Matching greedy 1-a-1 EN SEGUNDOS (fps respectivos). Devuelve
    dict con tp/fn/fp/prec/rec/f1 + listas de huecos y falsos."""
    preds_t = sorted(f / fps_pred for f in frames_pred)
    pares = []
    for i, fila in enumerate(filas):
        lt = fila["frame"] / fila["fps"]
        for j, pt in enumerate(preds_t):
            d = abs(lt - pt)
            if d <= tol_s:
                pares.append((d, i, j))
    pares.sort()
    lab_usado, pred_usado = set(), set()
    match_de_label = {}
    for d, i, j in pares:
        if i in lab_usado or j in pred_usado:
            continue
        lab_usado.add(i)
        pred_usado.add(j)
        match_de_label[i] = j
    # por-label: matched=True si algún toque visual quedó asignado.
    # TP = y=1 matcheado; FN/hueco = y=1 sin match; FP = y=0 matcheado
    # (el detector disparó donde el maestro dijo que no hay juego).
    # Universo = solo ventanas etiquetadas (sesgo declarado en el módulo).
    por_label = [{"fila": f, "matched": i in lab_usado}
                 for i, f in enumerate(filas)]
    tp = sum(1 for e in por_label if e["fila"]["y"] == 1 and e["matched"])
    fn_filas = [e["fila"] for e in por_label
                if e["fila"]["y"] == 1 and not e["matched"]]
    fp = sum(1 for e in por_label if e["fila"]["y"] == 0 and e["matched"])
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + len(fn_filas)) if (tp + len(fn_filas)) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {"tp": tp, "fn": len(fn_filas), "fp": fp,
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4), "huecos": fn_filas, "por_label": por_label}


def _cargar_enriched(out_dir):
    p = RAIZ / "out" / out_dir / "scouting_data_enriched.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def filtrar_bordes(verdad, cargar=_cargar_enriched):
    """Excluye y=1 con toque conocido (CUALQUIER source, canónico) a
    distancia (TOL_S, BORDE_MAX_S]: la ventana ±1.5s lo asoma por el borde
    y el maestro reporta play honesto que NO es hueco del detector. Anota
    dt_conocido en las filas que sobreviven (inf => orfandad total)."""
    n_borde = 0
    filtrada = {}
    for out, filas in verdad.items():
        enr = cargar(out)
        if enr is None:
            filtrada[out] = filas
            continue
        fps_e = enr.get("fps") or 30.0
        conocidos = sorted((t["frame"] / fps_e)
                           for t in (enr.get("touches") or []))
        keep = []
        for f in filas:
            lt = f["frame"] / f["fps"]
            dt = min((abs(lt - t) for t in conocidos), default=float("inf"))
            f = dict(f, dt_conocido=None if dt == float("inf")
                     else round(dt, 2))
            if f["y"] == 1 and TOL_S < dt <= BORDE_MAX_S:
                n_borde += 1
                continue
            keep.append(f)
        filtrada[out] = keep
    return filtrada, n_borde


def mapa_de_huecos(verdad, stats):
    reporte = {"por_out": {}, "por_vista": defaultdict(
        lambda: {"tp": 0, "fn": 0, "fp": 0, "n_labels": 0}), "stats": stats}
    for out, filas in sorted(verdad.items()):
        enr = _cargar_enriched(out)
        if enr is None:
            continue
        tv = _touches_visuales(enr.get("touches") or [])
        fps_e = enr.get("fps") or 30.0
        r = evaluar_touch_set([t["frame"] for t in tv], fps_e, filas)
        r["n_labels"] = len(filas)
        # por-vista derivado del MISMO matching (no se re-matchea):
        for e in r.pop("por_label"):
            acc = reporte["por_vista"][e["fila"]["vista"]]
            acc["n_labels"] += 1
            if e["fila"]["y"] == 1 and e["matched"]:
                acc["tp"] += 1
            elif e["fila"]["y"] == 1:
                acc["fn"] += 1
            elif e["matched"]:
                acc["fp"] += 1
        r["huecos"] = [{"frame": f["frame"], "vista": f["vista"],
                        "tier": f.get("tier"),
                        "dt_conocido": f.get("dt_conocido")}
                       for f in r.pop("huecos")]
        reporte["por_out"][out] = r
    # cerrar micro-F1 por vista
    for vista, acc in reporte["por_vista"].items():
        p = acc["tp"] / (acc["tp"] + acc["fp"]) if (acc["tp"] + acc["fp"]) else 0
        r = acc["tp"] / (acc["tp"] + acc["fn"]) if (acc["tp"] + acc["fn"]) else 0
        acc["f1"] = round(2 * p * r / (p + r), 4) if (p + r) else 0.0
    reporte["por_vista"] = dict(reporte["por_vista"])
    return reporte


def barrer(verdad, min_labels=30, detector_fn=None):
    """Evalúa una grilla de parámetros sobre un detector inyectado (`detector_fn`)
    o usando el detector balístico 3D de `rally_engine` por defecto.
    """
    if detector_fn is None:
        from rally_engine import BallisticsConfig, MonocularCameraModel, detect_ballistic_changepoints

        def detector_fn(data, fps, pct, prom):
            # Mapear la grilla legacy a parámetros físicos interpretables (min_bic_gain / min_impulse)
            min_bic = max(8.0, float(pct) * 0.25)
            min_imp = max(0.8, 1.0 + float(prom) * 0.2)
            cfg = BallisticsConfig(min_bic_gain=min_bic, min_impulse_mps=min_imp)
            cam = MonocularCameraModel.from_scouting(data, config=cfg)
            res = detect_ballistic_changepoints(
                data.get("ball_track") or [], float(fps), cam, config=cfg
            )
            return [cp.frame_idx for cp in res.changepoints]
    resultados = defaultdict(lambda: {"tp": 0, "fn": 0, "fp": 0})
    outs_usados = []
    for out, filas in sorted(verdad.items()):
        if len(filas) < min_labels:
            continue
        sc_path = RAIZ / "out" / out / "scouting_data.json"
        if not sc_path.exists():
            continue
        data = json.loads(sc_path.read_text(encoding="utf-8"))
        if "run" not in data:
            continue
        fps = data.get("fps") or 30.0
        outs_usados.append(out)
        for pct in GRID_PCT:
            for prom in GRID_PROM:
                pred_frames = detector_fn(data, fps, pct, prom)
                r = evaluar_touch_set(pred_frames, fps, filas)
                acc = resultados[(pct, prom)]
                acc["tp"] += r["tp"]
                acc["fn"] += r["fn"]
                acc["fp"] += r["fp"]
    tabla = []
    for (pct, prom), acc in sorted(resultados.items()):
        p = acc["tp"] / (acc["tp"] + acc["fp"]) if (acc["tp"] + acc["fp"]) else 0
        rc = acc["tp"] / (acc["tp"] + acc["fn"]) if (acc["tp"] + acc["fn"]) else 0
        f1 = 2 * p * rc / (p + rc) if (p + rc) else 0.0
        tabla.append({"accel_pct": pct, "min_prominence": prom,
                      "precision": round(p, 4), "recall": round(rc, 4),
                      "f1": round(f1, 4), **acc})
    return {"outs": outs_usados, "grid": tabla}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--min-labels", type=int, default=30)
    args = ap.parse_args()
    SALIDA_DIR.mkdir(parents=True, exist_ok=True)
    verdad, stats = cargar_verdad()
    print(f"verdad: {stats['n_labels']} etiquetas usables "
          f"({stats['n_pos']} positivas) · poor excluidas: {stats['n_poor']}")
    verdad, n_borde = filtrar_bordes(verdad)
    stats["n_borde"] = n_borde
    print(f"NEG-borde excluidas: {n_borde} (toque conocido a ≤"
          f"{BORDE_MAX_S}s — fuga geométrica ±1.5s, no son huecos)")
    if args.map:
        rep = mapa_de_huecos(verdad, stats)
        out = SALIDA_DIR / "mapa_huecos.json"
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"{'out':34s} {'n':4s} {'P':6s} {'R':6s} {'F1':6s} huecos")
        for o, r in rep["por_out"].items():
            print(f"{o:34s} {r['n_labels']:<4d} {r['precision']:.3f}  "
                  f"{r['recall']:.3f}  {r['f1']:.3f}  {len(r['huecos'])}")
        print("\npor vista:")
        for v, r in rep["por_vista"].items():
            print(f"  {v:22s} n={r['n_labels']:<5d} f1={r['f1']:.3f}")
        print(f"→ {out}")
    if args.sweep:
        rep = barrer(verdad, args.min_labels)
        out = SALIDA_DIR / "barrido.json"
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        base = next((g for g in rep["grid"]
                     if g["accel_pct"] == 92 and g["min_prominence"] == 3.0),
                    None)
        mejor = max(rep["grid"], key=lambda g: g["f1"]) if rep["grid"] else None
        print(f"outs en el barrido: {len(rep['outs'])}")
        for g in sorted(rep["grid"], key=lambda g: -g["f1"])[:6]:
            marca = " <= BASE" if g is base else ""
            print(f"  p{g['accel_pct']}/prom{g['min_prominence']}: "
                  f"F1={g['f1']:.4f} P={g['precision']:.3f} "
                  f"R={g['recall']:.3f}{marca}")
        if base and mejor:
            sube_f1 = mejor["f1"] > base["f1"]
            sube_rec = mejor["recall"] - base["recall"] >= 0.05
            print(f"\nbase 92/3.0: F1={base['f1']:.4f} R={base['recall']:.3f}")
            if sube_f1 and sube_rec:
                print(f"CANDIDATO: p{mejor['accel_pct']}/"
                      f"prom{mejor['min_prominence']} — verificar regla por "
                      "vista antes de recomendar (mapa con ese combo)")
            else:
                print("VEREDICTO: quedarse en 92/3.0 (la regla de 3 "
                      "condiciones no se cumple) — negativo documentado")
        print(f"→ {out}")


if __name__ == "__main__":
    main()
