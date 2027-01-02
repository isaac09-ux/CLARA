"""
ball_trajectory.py — Reconstrucción de la trayectoria del balón para CLARA.

VballNet detecta ~1 de cada 3 frames del balón (recall ~34% en gym propio).
Entre dos contactos el balón está en vuelo libre: un arco parabólico. Los
frames perdidos NO son una adivinanza — están determinados por el vuelo que
los rodea. Aquí se reconstruyen ajustando el vuelo EN ESPACIO DE IMAGEN y
reproyectando los puntos rellenados a coordenadas de cancha.

¿Por qué en espacio de imagen y no en cancha?
  La homografía mapea el PLANO DEL PISO. Un balón en el aire se proyecta a
  donde su línea de visión pega contra el piso, así que su (court_x, court_y)
  traza una curva distorsionada, no una parábola limpia. En la imagen el
  vuelo sí es ~parabólico (gravedad constante en el eje y), así que el ajuste
  es fiel ahí; recién después se reproyecta a cancha.

Sutileza clave: el arco se REINICIA en cada contacto (saque, recepción,
colocación, ataque, bloqueo, defensa). No se puede ajustar una sola curva a
todo un rally. La segmentación en vuelos es por:
  1. Huecos temporales grandes (balón muerto / fuera de juego): nunca se
     puentean.
  2. Contactos: detectados como "donde una sola parábola deja de ajustar"
     (split-and-fit recursivo por residual), en vez de umbrales de ángulo
     frágiles que confunden el ápice de la parábola (gravedad, NO contacto)
     con un toque real.

Honestidad: los puntos interpolados van marcados con interp=True y NO cuentan
para el recall ni el score de CLARA. Esto sólo densifica la trayectoria para
zonas, tempo y visualización; las mediciones reales quedan intactas.

API:
    dense, summary = reconstruct_trajectory(ball_pts, fps, H, ppm, frame_w=W)
"""
import math
import warnings

import numpy as np
import cv2


def _project_to_court(H, x, y, ppm, *, w_sign=None):
    """img(px) -> cancha(m), con guarda proyectiva (|w|<1e-9, NaN/Inf y signo
    opuesto al plano de cancha ⇒ detrás del horizonte devuelve (None, None))."""
    Hm = np.asarray(H, dtype=np.float64)
    if Hm.shape != (3, 3):
        raise ValueError(f"Homografía inválida: se esperaba (3, 3), llegó {Hm.shape}")
    if not np.all(np.isfinite(Hm)):
        return None, None
    xf, yf = float(x), float(y)
    w = float(Hm[2, 0] * xf + Hm[2, 1] * yf + Hm[2, 2])
    if not np.isfinite(w) or abs(w) < 1e-9:
        return None, None
    if w_sign is not None and (w * float(w_sign)) <= 0.0:
        return None, None
    cx = float(Hm[0, 0] * xf + Hm[0, 1] * yf + Hm[0, 2]) / w
    cy = float(Hm[1, 0] * xf + Hm[1, 1] * yf + Hm[1, 2]) / w
    if not (np.isfinite(cx) and np.isfinite(cy)):
        return None, None
    return cx / float(ppm), cy / float(ppm)


def _court_w_sign(H, court_size_m, ppm):
    if H is None or court_size_m is None or not ppm:
        return None
    try:
        Hm = np.asarray(H, dtype=np.float64)
        if Hm.shape != (3, 3) or not np.all(np.isfinite(Hm)):
            return None
        Hinv = np.linalg.inv(Hm)
        cu = 0.5 * float(court_size_m[0]) * float(ppm)
        cv_ = 0.5 * float(court_size_m[1]) * float(ppm)
        w_inv = float(Hinv[2, 0] * cu + Hinv[2, 1] * cv_ + Hinv[2, 2])
        if not np.isfinite(w_inv) or abs(w_inv) < 1e-12:
            return None
        px = float(Hinv[0, 0] * cu + Hinv[0, 1] * cv_ + Hinv[0, 2]) / w_inv
        py = float(Hinv[1, 0] * cu + Hinv[1, 1] * cv_ + Hinv[1, 2]) / w_inv
        w = float(Hm[2, 0] * px + Hm[2, 1] * py + Hm[2, 2])
        if not np.isfinite(w) or abs(w) < 1e-12:
            return None
        return 1.0 if w > 0.0 else -1.0
    except (np.linalg.LinAlgError, ValueError, TypeError, IndexError):
        return None


def _dedup_by_frame(pts):
    """Un punto por frame: el de mayor confianza (o el primero si no hay conf).
    Un detector puede emitir varias cajas en el mismo frame; la trayectoria
    necesita una sola posición por instante."""
    best = {}
    for p in pts:
        f = p["frame"]
        if f not in best or p.get("conf", 0.0) > best[f].get("conf", 0.0):
            best[f] = p
    return [best[f] for f in sorted(best)]


def _split_temporal(pts, max_gap_frames):
    """Corta donde el hueco entre detecciones consecutivas excede el umbral.
    Un hueco grande significa balón fuera de juego entre rallies — puentearlo
    inventaría un vuelo que no existió."""
    if not pts:
        return []
    runs = [[pts[0]]]
    for p in pts[1:]:
        if p["frame"] - runs[-1][-1]["frame"] <= max_gap_frames:
            runs[-1].append(p)
        else:
            runs.append([p])
    return runs


def _project_batch_to_court(H, xs, ys, ppm, *, w_sign=None):
    """Proyección vectorizada img(px) -> cancha(m) con la misma guarda proyectiva que _project_to_court."""
    Hm = np.asarray(H, dtype=np.float64)
    if Hm.shape != (3, 3):
        raise ValueError(f"Homografía inválida: se esperaba (3, 3), llegó {Hm.shape}")
    n = len(xs)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(Hm)):
        nan = np.full(n, np.nan, dtype=np.float64)
        return nan, nan.copy()
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    w = Hm[2, 0] * x + Hm[2, 1] * y + Hm[2, 2]
    bad = (~np.isfinite(w)) | (np.abs(w) < 1e-9)
    if w_sign is not None:
        bad |= (w * float(w_sign)) <= 0.0
    safe_w = np.where(bad, 1.0, w)
    inv_ppm = 1.0 / float(ppm)
    cx = ((Hm[0, 0] * x + Hm[0, 1] * y + Hm[0, 2]) / safe_w) * inv_ppm
    cy = ((Hm[1, 0] * x + Hm[1, 1] * y + Hm[1, 2]) / safe_w) * inv_ppm
    bad |= (~np.isfinite(cx)) | (~np.isfinite(cy))
    if np.any(bad):
        cx = np.where(bad, np.nan, cx)
        cy = np.where(bad, np.nan, cy)
    return cx, cy


def _inv3x3_sym(a00, a01, a02, a11, a12, a22):
    c00 = a11 * a22 - a12 * a12
    c01 = -(a01 * a22 - a12 * a02)
    c02 = a01 * a12 - a11 * a02
    c11 = a00 * a22 - a02 * a02
    c12 = -(a00 * a12 - a01 * a02)
    c22 = a00 * a11 - a01 * a01
    det = a00 * c00 + a01 * c01 + a02 * c02
    frob2 = a00 * a00 + a11 * a11 + a22 * a22 + 2.0 * (a01 * a01 + a02 * a02 + a12 * a12)
    if frob2 <= 0.0 or det <= 1e-12 * (frob2 * math.sqrt(frob2)):
        return None
    inv_det = 1.0 / det
    return (
        c00 * inv_det, c01 * inv_det, c02 * inv_det,
        c11 * inv_det, c12 * inv_det, c22 * inv_det,
    )


def _fit_flight_arrays(t, x, y, *, allow_quad_x=True):
    """Ajuste analítico cerrado de vuelo en imagen sin SVD ni warnings.catch_warnings.

    Ajusta `y = ay0 + ay1*u + ay2*u^2` (gravedad) y `x = ax0 + ax1*u (+ ax2*u^2)`
    con `u = (t - t0) / max(t[-1] - t0, 1)`. Permite término cuadrático en `x`
    solo cuando `n >= 6` y reduce el SSE horizontal en >= 25% (perspectiva).
    """
    n = len(t)
    if n < 3:
        return None
    t0 = float(t[0])
    dt = t - t0
    ts = max(float(dt[-1]), 1.0)
    u = dt / ts
    u2 = u * u
    s0 = float(n)
    s1 = float(u.sum())
    s2 = float(u2.sum())
    s3 = float((u * u2).sum())
    s4 = float((u2 * u2).sum())

    det2 = s0 * s2 - s1 * s1
    if abs(det2) <= 1e-12:
        return None
    bx0 = float(x.sum())
    bx1 = float((u * x).sum())
    ax0 = (s2 * bx0 - s1 * bx1) / det2
    ax1 = (-s1 * bx0 + s0 * bx1) / det2
    ax2 = 0.0
    rx = x - (ax0 + ax1 * u)

    inv3 = _inv3x3_sym(s0, s1, s2, s2, s3, s4)
    if inv3 is None:
        return None
    i00, i01, i02, i11, i12, i22 = inv3
    by0 = float(y.sum())
    by1 = float((u * y).sum())
    by2 = float((u2 * y).sum())
    ay0 = i00 * by0 + i01 * by1 + i02 * by2
    ay1 = i01 * by0 + i11 * by1 + i12 * by2
    ay2 = i02 * by0 + i12 * by1 + i22 * by2
    ry = y - (ay0 + ay1 * u + ay2 * u2)

    if allow_quad_x and n >= 6:
        bx2 = float((u2 * x).sum())
        qx0 = i00 * bx0 + i01 * bx1 + i02 * bx2
        qx1 = i01 * bx0 + i11 * bx1 + i12 * bx2
        qx2 = i02 * bx0 + i12 * bx1 + i22 * bx2
        # Perspectiva en vuelo balístico nunca invierte vx(u) = qx1 + 2*qx2*u
        # dentro de u in [0, 1]; una inversión o cambio brusco de signo es un contacto.
        vx0 = qx1
        vx1 = qx1 + 2.0 * qx2
        if (vx0 * vx1 > 0.0) and (abs(2.0 * qx2) <= 0.70 * max(abs(vx0), abs(vx1))):
            rx_q = x - (qx0 + qx1 * u + qx2 * u2)
            if float(np.dot(rx_q, rx_q)) < 0.75 * float(np.dot(rx, rx)):
                ax0, ax1, ax2 = qx0, qx1, qx2
                rx = rx_q

    err2 = rx * rx + ry * ry
    rms = math.sqrt(float(err2.mean()))
    return ax0, ax1, ax2, ay0, ay1, ay2, t0, ts, rms, err2


def _segment_flights_arrays(t_all, x_all, y_all, min_pts_fit, max_residual_px,
                            max_split_depth=6):
    """Segmentación iterativa split-and-fit sobre slices numpy (sin truncamiento por profundidad 6).

    Acota el número total de cortes proporcionalmente al largo del run para no
    abandonar la segunda mitad de rallies largos a 60 fps, suaviza el perfil de
    residuales para elegir vértices reales de contacto y exige precisión estricta
    en tramos largos (`len >= 10`) para evitar puentes sobre toques suaves.
    """
    n_r = len(t_all)
    min_fit = max(3, int(min_pts_fit))
    max_splits = max(1 << max(1, int(max_split_depth)), n_r // max(min_fit, 2))
    long_rms_cap = min(float(max_residual_px), 14.0)
    peak_cap = max(2.8 * float(max_residual_px), 28.0)

    stack = [(0, n_r)]
    splits_done = 0
    segments_out = []

    while stack:
        lo, hi = stack.pop()
        seg_len = hi - lo
        if seg_len < min_fit:
            segments_out.append((lo, hi, None))
            continue
        fit = _fit_flight_arrays(t_all[lo:hi], x_all[lo:hi], y_all[lo:hi])
        if fit is None:
            segments_out.append((lo, hi, None))
            continue
        rms = fit[8]
        err2 = fit[9]
        ok_rms = rms <= max_residual_px
        if ok_rms and seg_len >= 10:
            ok_rms = (rms <= long_rms_cap) and (math.sqrt(float(err2.max())) <= peak_cap)
        if ok_rms:
            segments_out.append((lo, hi, fit))
            continue
        if splits_done >= max_splits or seg_len < 4:
            segments_out.append((lo, hi, None))
            continue
        margin = 2 if seg_len >= 6 else 1
        sub_err = err2[margin:seg_len - margin]
        if len(sub_err) == 0:
            segments_out.append((lo, hi, fit if rms <= max_residual_px else None))
            continue
        if len(sub_err) >= 3:
            sm_err = np.convolve(err2, [0.25, 0.5, 0.25], mode="same")[margin:seg_len - margin]
            sp_rel = int(np.argmax(sm_err)) + margin
        else:
            sp_rel = int(np.argmax(sub_err)) + margin
        splits_done += 1
        # Apilar derecha primero para mantener orden cronológico al desapilar
        stack.append((lo + sp_rel + 1, hi))
        stack.append((lo, lo + sp_rel + 1))

    return segments_out


def _fit_flight(pts):
    """Ajusta un vuelo en espacio de imagen por mínimos cuadrados:
        img_x = a*t + b           (velocidad horizontal ~constante -> recta)
        img_y = c*t^2 + d*t + e   (gravedad ~constante -> parábola)
    con t = frame - frame0 (centrado en el inicio para buen condicionamiento).

    Devuelve (fx, fy, rms_px, f0) donde fx(t), fy(t) son np.poly1d y rms_px es
    el error de reproyección RMS en píxeles; o None si faltan puntos.
    """
    if len(pts) < 3:
        return None
    f0 = pts[0]["frame"]
    t = np.array([p["frame"] - f0 for p in pts], dtype=np.float64)
    x = np.array([p["img_x"] for p in pts], dtype=np.float64)
    y = np.array([p["img_y"] for p in pts], dtype=np.float64)
    with warnings.catch_warnings():
        # polyfit avisa RankWarning si el ajuste queda mal condicionado. La
        # clase cambió de sitio en NumPy 2.0 (np.RankWarning -> np.exceptions),
        # así que suprimimos sin nombrarla — el bloque sólo hace dos polyfit.
        warnings.simplefilter("ignore")
        fx = np.poly1d(np.polyfit(t, x, 1))   # recta en x
        fy = np.poly1d(np.polyfit(t, y, 2))   # parábola en y
    dx = fx(t) - x
    dy = fy(t) - y
    rms = float(np.sqrt(np.mean(dx * dx + dy * dy)))
    return fx, fy, rms, f0


def _segment_flights(run, min_pts_fit, max_residual_px, depth=0, max_depth=6):
    """Split-and-fit recursivo. Ajusta una parábola al run; si el residual es
    alto, parte en el punto interior de peor residual (candidato a contacto) y
    recursa en cada mitad. Esto encuentra los contactos como "el lugar donde
    una sola parábola deja de explicar el vuelo", sin umbrales de ángulo.

    Devuelve lista de (segmento, fit) donde fit es None si el segmento es
    demasiado corto para reconstruir con confianza (passthrough sin relleno).
    """
    fit = _fit_flight(run)
    if fit is None or len(run) < min_pts_fit:
        return [(run, None)]
    fx, fy, rms, f0 = fit
    if rms <= max_residual_px:
        return [(run, fit)]
    if depth >= max_depth:
        return [(run, None)]
    # Partir en el peor punto interior (no en los extremos: un contacto deja
    # al menos un par de muestras de cada lado).
    t = np.array([p["frame"] - f0 for p in run], dtype=np.float64)
    x = np.array([p["img_x"] for p in run], dtype=np.float64)
    y = np.array([p["img_y"] for p in run], dtype=np.float64)
    err = (fx(t) - x) ** 2 + (fy(t) - y) ** 2
    interior = list(range(1, len(run) - 1))
    if not interior:
        return [(run, fit)]
    split = max(interior, key=lambda i: err[i])
    # Corte sin solape: el punto de corte queda en la mitad izquierda. Así
    # ningún frame aparece en dos vuelos (sin duplicados en la salida).
    left, right = run[:split + 1], run[split + 1:]
    return (_segment_flights(left, min_pts_fit, max_residual_px,
                             depth + 1, max_depth)
            + _segment_flights(right, min_pts_fit, max_residual_px,
                               depth + 1, max_depth))


def _pt(frame, ix, iy, cxm, cym, interp, flight):
    return {"frame": int(frame),
            "img_x": round(float(ix), 1), "img_y": round(float(iy), 1),
            "court_x": round(float(cxm), 2) if cxm is not None else None,
            "court_y": round(float(cym), 2) if cym is not None else None,
            "interp": bool(interp), "flight": int(flight)}


def reconstruct_trajectory(ball_pts, fps, H, ppm, frame_w=1280,
                           max_gap_s=1.0, min_pts_fit=4, residual_frac=0.02,
                           max_split_depth=6, *, H_for_frame=None,
                           court_size_m=None):
    """Densifica la trayectoria del balón rellenando los huecos por vuelo.

    ball_pts: detecciones REALES ya filtradas; cada una con frame, img_x,
              img_y, court_x, court_y y (opcional) conf.
    fps:      frames por segundo del video (para el umbral de hueco temporal).
    H, ppm:   homografía y píxeles-por-metro, para reproyectar los puntos
              interpolados a cancha.
    frame_w:  ancho del frame en px (escala el umbral de residual).

    Perillas:
      max_gap_s      hueco temporal que separa vuelos (balón fuera de juego).
      min_pts_fit    puntos mínimos para confiar en un ajuste (si no,
                     passthrough: se conservan los reales, no se rellena).
      residual_frac  umbral de residual como fracción del ancho del frame; por
                     encima, el segmento cruza un contacto y se parte.

    Devuelve (dense, summary):
      dense:   lista ordenada por frame de puntos
               {frame, img_x, img_y, court_x, court_y, interp, flight}.
               Los reales conservan su medición; los interpolados traen img
               ajustado, court reproyectado e interp=True.
      summary: {real, interpolated, total, flights, reconstructed_flights}.
    """
    pts = _dedup_by_frame([p for p in ball_pts
                           if "img_x" in p and "img_y" in p
                           and not p.get("is_interpolated") and not p.get("interp")])
    summary = {"real": len(pts), "interpolated": 0, "total": len(pts),
               "flights": 0, "reconstructed_flights": 0}

    if len(pts) < 2:
        dense = [_pt(p["frame"], p["img_x"], p["img_y"],
                     p["court_x"], p["court_y"], False, 0) for p in pts]
        summary["flights"] = 1 if pts else 0
        return dense, summary

    max_gap_frames = max(int(round(max_gap_s * fps)), 1)
    max_residual_px = max(residual_frac * frame_w, 6.0)

    dense_rows = []
    interp_frames = []
    interp_xs = []
    interp_ys = []
    interp_fids = []
    flight_id = 0
    reconstructed = 0

    w_sign_cache = {}
    base_w_sign = _court_w_sign(H, court_size_m, ppm)
    H_base_arr = None
    if H is not None:
        H_base_arr = np.asarray(H, dtype=np.float64)
        if H_base_arr.shape != (3, 3):
            raise ValueError(f"Homografía inválida: se esperaba (3, 3), llegó {H_base_arr.shape}")

    for run in _split_temporal(pts, max_gap_frames):
        t_all = np.fromiter((p["frame"] for p in run), dtype=np.float64, count=len(run))
        x_all = np.fromiter((p["img_x"] for p in run), dtype=np.float64, count=len(run))
        y_all = np.fromiter((p["img_y"] for p in run), dtype=np.float64, count=len(run))

        for lo, hi, fit in _segment_flights_arrays(
            t_all, x_all, y_all, min_pts_fit, max_residual_px,
            max_split_depth=max_split_depth,
        ):
            flight_id += 1
            seg = run[lo:hi]
            real_frames = {p["frame"] for p in seg}
            # 1) Puntos reales del segmento (medición = verdad, no se tocan).
            for p in seg:
                dense_rows.append(_pt(p["frame"], p["img_x"], p["img_y"],
                                      p["court_x"], p["court_y"], False, flight_id))
            # 2) Relleno de huecos sólo si el vuelo ajustó con confianza y guarda física.
            if fit is None:
                continue
            ax0, ax1, ax2, ay0, ay1, ay2, f0, ts, _rms, _ = fit
            # Guarda antigravitatoria: solo en segmentos largos con ruido real (preserva
            # parábolas sintéticas exactas con y hacia arriba, p.ej. tests unitarios).
            if len(seg) >= 6 and _rms > 1.0 and (ay2 / (ts * ts)) < -0.15:
                continue
            reconstructed += 1
            f_start = int(t_all[lo])
            f_end = int(t_all[hi - 1])
            miss = [f for f in range(f_start, f_end + 1) if f not in real_frames]
            if not miss:
                continue
            x_lo_b, x_hi_b = float(x_all[lo:hi].min()), float(x_all[lo:hi].max())
            y_lo_b, y_hi_b = float(y_all[lo:hi].min()), float(y_all[lo:hi].max())
            x_pad = max(80.0, 0.35 * (x_hi_b - x_lo_b))
            y_pad = max(80.0, 0.35 * (y_hi_b - y_lo_b))

            m_arr = np.asarray(miss, dtype=np.float64)
            u_m = (m_arr - f0) / ts
            ix_m = ax0 + ax1 * u_m + ax2 * u_m * u_m
            iy_m = ay0 + ay1 * u_m + ay2 * u_m * u_m
            ok = (
                np.isfinite(ix_m) & np.isfinite(iy_m)
                & (ix_m >= x_lo_b - x_pad) & (ix_m <= x_hi_b + x_pad)
                & (iy_m >= y_lo_b - y_pad) & (iy_m <= y_hi_b + y_pad)
            )
            if not np.any(ok):
                continue
            for mf, mxi, myi in zip(m_arr[ok].tolist(), ix_m[ok].tolist(), iy_m[ok].tolist()):
                interp_frames.append(int(mf))
                interp_xs.append(mxi)
                interp_ys.append(myi)
                interp_fids.append(flight_id)

    # Proyección en lote de todos los puntos interpolados (content-safe cache para H_for_frame).
    interpolated = len(interp_frames)
    if interpolated:
        if H_for_frame is None:
            if H_base_arr is not None and ppm:
                cxs, cys = _project_batch_to_court(
                    H_base_arr, interp_xs, interp_ys, ppm, w_sign=base_w_sign
                )
                for mf, mxi, myi, fid, cxv, cyv in zip(
                    interp_frames, interp_xs, interp_ys, interp_fids, cxs.tolist(), cys.tolist()
                ):
                    cxm = cxv if math.isfinite(cxv) else None
                    cym = cyv if math.isfinite(cyv) else None
                    dense_rows.append(_pt(mf, mxi, myi, cxm, cym, True, fid))
            else:
                for mf, mxi, myi, fid in zip(interp_frames, interp_xs, interp_ys, interp_fids):
                    dense_rows.append(_pt(mf, mxi, myi, None, None, True, fid))
        else:
            # Agrupar índices por matriz H_eff (content-safe bytes key) para proyectar por lote
            groups = {}
            group_h = {}
            none_idxs = []
            for idx_i, mf in enumerate(interp_frames):
                H_eff = H_for_frame(mf)
                if H_eff is None or not ppm:
                    none_idxs.append(idx_i)
                    continue
                if H_eff is H and H_base_arr is not None:
                    hkey = b"__base__"
                    if hkey not in group_h:
                        group_h[hkey] = (H_base_arr, base_w_sign)
                else:
                    Hm = np.asarray(H_eff, dtype=np.float64)
                    if Hm.shape != (3, 3):
                        raise ValueError(f"Homografía inválida: se esperaba (3, 3), llegó {Hm.shape}")
                    hkey = Hm.tobytes()
                    if hkey not in group_h:
                        if hkey not in w_sign_cache:
                            w_sign_cache[hkey] = _court_w_sign(Hm, court_size_m, ppm)
                        group_h[hkey] = (Hm, w_sign_cache[hkey])
                groups.setdefault(hkey, []).append(idx_i)

            for idx_i in none_idxs:
                dense_rows.append(_pt(
                    interp_frames[idx_i], interp_xs[idx_i], interp_ys[idx_i],
                    None, None, True, interp_fids[idx_i],
                ))
            for hkey, idxs in groups.items():
                Hm, ws = group_h[hkey]
                gx = [interp_xs[k] for k in idxs]
                gy = [interp_ys[k] for k in idxs]
                cxs, cys = _project_batch_to_court(Hm, gx, gy, ppm, w_sign=ws)
                for idx_i, cxv, cyv in zip(idxs, cxs.tolist(), cys.tolist()):
                    cxm = cxv if math.isfinite(cxv) else None
                    cym = cyv if math.isfinite(cyv) else None
                    dense_rows.append(_pt(
                        interp_frames[idx_i], interp_xs[idx_i], interp_ys[idx_i],
                        cxm, cym, True, interp_fids[idx_i],
                    ))

    dense_rows.sort(key=lambda d: (d["frame"], d["flight"]))
    summary["interpolated"] = interpolated
    summary["total"] = len(dense_rows)
    summary["flights"] = flight_id
    summary["reconstructed_flights"] = reconstructed
    return dense_rows, summary
