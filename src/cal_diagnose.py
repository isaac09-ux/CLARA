#!/usr/bin/env python3
"""
cal_diagnose.py — diagnostica un cal.json de MIRA contra el gate geométrico de
CLARA, con RESIDUAL POR PUNTO (no solo el máximo en las 4 esquinas).

Motivación (flujo de >4 puntos):
  Con exactamente 4 marcas la homografía es EXACTA (las esquinas reproyectan a 0).
  Con 5+ marcas es por MÍNIMOS CUADRADOS (cv2.findHomography / DLT normalizado):
  ya no ajusta exacto en ningún punto, así que el error de reproyección del gate
  —que mide SOLO las 4 esquinas canónicas (court_constants.measure_reprojection_
  error)— sube y, peor, NO te dice CUÁL marca está mal. Un solo click grueso mal
  puesto se esparce por toda la H (el LSQ no rechaza outliers: MIRA usa el método
  sin RANSAC).

Este script proyecta CADA marca (4 esquinas + reference_points) por H⁻¹ desde su
coordenada de espacio-cancha y reporta el residual en píxeles, ordenado de mayor
a menor. El de arriba es el sospechoso de estar mal marcado. Además corre el gate
oficial (validate_geometry) para el veredicto pasa/falla y el umbral del frame.

Uso:
    python src/cal_diagnose.py out/q200712_30s/cal_mira.json
    python src/cal_diagnose.py <cal.json> --frame mira/public/clara/frame.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import court_constants as cc

try:
    import device_utils
    device_utils.enable_utf8_stdout()
except Exception:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Tabla (s,t) de los puntos de referencia — idéntica a mira.py / homography.js.
# s = banda izq(0)→der(1) [ancho 9 m]; t = línea cercana(0)→lejana(1) [fondo].
_ST_FULL = {
    "cercana_izq": (0, 0), "cercana_der": (1, 0),
    "lejana_der": (1, 1), "lejana_izq": (0, 1),
    "ataque_cerca_izq": (0, 1 / 3), "ataque_cerca_der": (1, 1 / 3),
    "ataque_lejos_izq": (0, 2 / 3), "ataque_lejos_der": (1, 2 / 3),
    "central_izq": (0, 1 / 2), "central_der": (1, 1 / 2),
    "fondo_cercano_medio": (1 / 2, 0), "fondo_lejano_medio": (1 / 2, 1),
}
_ST_HALF = {
    "cercana_izq": (0, 0), "cercana_der": (1, 0),
    "lejana_der": (1, 1), "lejana_izq": (0, 1),
    "ataque_izq": (0, 1 / 3), "ataque_der": (1, 1 / 3),
    "red_medio": (1 / 2, 0), "fondo_lejano_medio": (1 / 2, 1),
}
# pixel_corners van en este orden (winding canónico [TL,TR,BR,BL]).
_PIXEL_CORNER_ORDER = ["lejana_izq", "lejana_der", "cercana_der", "cercana_izq"]


def _court_px(s, t, ppm, court_l):
    """Coord topdown px (metros·ppm) de (s,t), convención canónica de CLARA:
    x = s·9·ppm ; y = (1−t)·court_l·ppm (cercana abajo, lejana arriba)."""
    return [s * 9.0 * ppm, (1.0 - t) * court_l * ppm]


def per_point_residuals(cal):
    """Lista de (nombre, residual_px, [px,py]_clicado, [px,py]_predicho) para
    cada marca, ordenada de mayor residual a menor. El residual mide qué tan
    lejos cae la marca de donde la H la predice (H⁻¹ del punto de cancha).

    Prefiere `marked_points[].court_px` (MIRA >= 2026-07-12) porque funciona
    para TODAS las vistas (frontal, esquina, lateral, media-izq/der/far/near)
    sin depender de tablas fijas. Solo cae a las tablas frontales legadas si
    el cal.json es viejo y carece de `marked_points[].court_px`.
    """
    mp_eval = cc.evaluate_marked_points_residuals(cal)
    if mp_eval is not None:
        return mp_eval["per_point"]

    H = np.asarray(cal["homography_matrix"], np.float64)
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    ppm = float(cal["pixels_per_meter"])
    court_l = float(cal["court_size_m"][1])
    half = bool(cal.get("half_court", False))
    st = _ST_HALF if half else _ST_FULL

    marks = []  # (nombre, (s,t), [px,py] clicado)
    pc = cal.get("pixel_corners") or []
    for i, name in enumerate(_PIXEL_CORNER_ORDER):
        if i < len(pc) and name in st:
            marks.append((name, st[name], list(map(float, pc[i]))))
    for rp in cal.get("reference_points", []):
        name = rp.get("name")
        if name in st and rp.get("pixel"):
            marks.append((name, st[name], list(map(float, rp["pixel"]))))

    out = []
    for name, (s, t), clicked in marks:
        topdown = np.array([_court_px(s, t, ppm, court_l)], np.float64)
        pred = cc.project(Hinv, topdown)[0]
        resid = float(np.hypot(pred[0] - clicked[0], pred[1] - clicked[1]))
        out.append((name, resid, clicked,
                    [round(float(pred[0]), 1), round(float(pred[1]), 1)]))
    out.sort(key=lambda r: -r[1])
    return out


def coverage(cal):
    """Cobertura del campo que abarcan las marcas REALES (marked_points). Es la
    señal que detecta el caso 'malla detrás de la cancha': puntos amontonados en
    el centro → perímetro extrapolado. Devuelve dict o None si no hay marcas.

    Si `marked_points[].court_px` está presente, mide directamente el rango
    normalizado sobre el plano de cancha [0..court_w] × [0..court_l], así que
    funciona en vistas frontales, esquina, laterales y media cancha rotada.
    """
    mp = cal.get("marked_points")
    cs = cal.get("court_size_m")
    ppm = cal.get("pixels_per_meter")
    if (mp and isinstance(cs, (list, tuple)) and len(cs) == 2
            and ppm and float(ppm) > 0):
        cpx_pts = [
            m["court_px"] for m in mp
            if isinstance(m, dict)
            and isinstance(m.get("court_px"), (list, tuple))
            and len(m["court_px"]) == 2
        ]
        if cpx_pts:
            cw_px = float(cs[0]) * float(ppm)
            ch_px = float(cs[1]) * float(ppm)
            ss = [float(p[0]) / cw_px for p in cpx_pts]
            # t=0 cercana (y=ch_px) -> t=1 lejana (y=0)
            ts = [1.0 - (float(p[1]) / ch_px) for p in cpx_pts]
            return {
                "t_span": max(ts) - min(ts), "min_t": min(ts), "max_t": max(ts),
                "s_span": max(ss) - min(ss), "n": len(cpx_pts), "has_mp": True,
            }

    half = bool(cal.get("half_court", False))
    st = _ST_HALF if half else _ST_FULL
    if mp:
        names = [m["name"] for m in mp if m.get("name") in st]
    else:
        names = [rp["name"] for rp in cal.get("reference_points", [])
                 if rp.get("name") in st]
    if not names:
        return None
    ts = [st[n][1] for n in names]
    ss = [st[n][0] for n in names]
    return {"t_span": max(ts) - min(ts), "min_t": min(ts), "max_t": max(ts),
            "s_span": max(ss) - min(ss), "n": len(names), "has_mp": bool(mp)}


def main():
    ap = argparse.ArgumentParser(description="Diagnostica un cal.json vs el gate (residual por punto).")
    ap.add_argument("cal", help="ruta del cal.json (de MIRA)")
    ap.add_argument("--frame", default=None,
                    help="frame.png para el chequeo de alineación de líneas "
                         "(gate fuerte). Default: solo shape+reproyección.")
    a = ap.parse_args()

    cal = json.loads(Path(a.cal).read_text(encoding="utf-8"))
    mp = cal.get("marked_points") or []
    n_ref = len(cal.get("reference_points", []))
    n_marks = len(mp) if mp else (4 + n_ref)
    fs = cal.get("frame_shape") or [None, None]
    print(f"cal: {a.cal}")
    print(f"  marcas: {n_marks}  "
          f"·  {'LSQ (findHomography)' if n_marks > 4 else 'exacta (4 pts)'}")
    print(f"  frame_shape: {fs}  ·  ppm={cal.get('pixels_per_meter')}  "
          f"·  half_court={cal.get('half_court', False)}"
          + (f"  ·  net_side={cal['net_side']}" if cal.get("net_side") else ""))

    # Gate oficial.
    frame = None
    if a.frame and Path(a.frame).exists():
        import cv2
        frame = cv2.imread(a.frame)
    max_reproj = None
    if fs and fs[0] and fs[1]:
        max_reproj = cc.reproj_threshold_px(fs)
    ok, reason, metrics = cc.validate_geometry(cal, frame=frame,
                                               max_reproj_px=max_reproj)
    err = metrics.get("reprojection_error_px")
    print(f"\n  GATE: {'PASA' if ok else 'FALLA — ' + reason}")
    print(f"  reproyección (máx 4 esquinas): {err} px  "
          f"·  umbral: {round(max_reproj, 1) if max_reproj else 'n/a'} px")
    if "jacobian_det" in metrics:
        det_j = metrics["jacobian_det"]
        print(f"  orientación (detJ centro): {det_j}  "
              f"({'OK propia' if det_j > 0 else '⚠ ESPEJEADA/REFLEJADA'})")
    if fs and fs[1]:
        vline = cc.vanishing_line_y(cal["homography_matrix"], fs[1])
        if vline is not None:
            print(f"  línea de horizonte (y en x=0..W): {vline[0]:.1f}..{vline[1]:.1f} px")
    if "marked_max_residual_px" in metrics:
        print(f"  marcas reales: máx={metrics['marked_max_residual_px']} px "
              f"({metrics.get('marked_worst_point')}), RMS={metrics.get('marked_rms_px')} px")
    if "interior" in metrics:
        print(f"  alineación líneas: interior={metrics['interior']} "
              f"boundary={metrics.get('boundary')}"
              + ("  ⚠ interior bajo" if metrics.get("interior_warn") else ""))

    # Cobertura: ¿los puntos abarcan la cancha o están amontonados?
    cov = coverage(cal)
    if cov is not None:
        depth_pct = round(cov["t_span"] * 100)
        anchored = (cov["min_t"] <= 0.1 and cov["max_t"] >= 0.9
                    and cov["s_span"] >= 0.9)
        print(f"\n  COBERTURA: {cov['n']} marcas reales abarcan {depth_pct}% del "
              f"largo (t∈[{cov['min_t']:.2f},{cov['max_t']:.2f}]) y "
              f"{round(cov['s_span']*100)}% del ancho"
              + ("" if cov["has_mp"] else "  (cal viejo sin marked_points: "
                                          "solo cuenta puntos internos)"))
        if not anchored:
            ext = []
            if cov["max_t"] < 0.9:
                ext.append("fondo lejano")
            if cov["min_t"] > 0.1:
                ext.append("fondo cercano")
            print(f"  ⚠ ANCLAJE POBRE → el perímetro ({', '.join(ext) or 'bordes'}) "
                  f"se extrapola: la malla puede salir 'detrás' de la cancha. "
                  f"Marca esquinas/fondo visibles para cubrir más profundidad.")
        else:
            print("  ✓ buen anclaje: casi nada se extrapola.")

    # Residual por punto.
    res = per_point_residuals(cal)
    if res is None:
        print("\n  (H no invertible — no se pueden medir residuales)")
        return
    print(f"\n  RESIDUAL POR PUNTO (px, mayor→menor; el de arriba es el sospechoso):")
    for name, resid, clicked, pred in res:
        flag = "  <<< revisar" if resid > 8 else ""
        print(f"    {name:22s} {resid:6.1f} px   "
              f"click={clicked}  pred={pred}{flag}")
    worst = res[0]
    if len(res) > 4 and worst[1] > 8:
        print(f"\n  → '{worst[0]}' destaca ({worst[1]:.1f} px). Si el resto está "
              f"bajo, esa marca está mal puesta: re-márcala o quítala.")
    elif n_marks > 4:
        print(f"\n  → todos los residuales están parejos/bajos: el LSQ está sano, "
              f"las marcas son consistentes.")


if __name__ == "__main__":
    main()
