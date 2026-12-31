#!/usr/bin/env python3
"""
touch_machine.py v0.1 — Detección de toques sobre la trayectoria del balón.

Lee scouting_data.json producido por CLARA v0.8+ y escupe un JSON enriquecido
con touches[] (frame, jugadora, posición) y rallies[] (agrupados por silencio
del balón). Diseñado como post-procesador independiente: tuneas thresholds y
re-corres sin reprocesar el video.

Pipeline:
  1. Interpola huecos cortos en ball_track (lineal, <=MAX_GAP_INTERP).
  2. Suaviza ruido píxel a píxel con ventana corta.
  3. Calcula magnitud de aceleración en píxeles/frame².
  4. Detecta picos: aceleración alta + separación mínima + prominencia.
  5. Atribuye cada toque al jugador más cercano (interpolando su track).
  5b. Guarda espacial (touch_gate): si hay raw_tracks.json junto al JSON,
      verifica EN PÍXELES que el balón tocó el cuerpo de la jugadora atribuida y
      DESATRIBUYE lo espacialmente imposible (la atribución en metros se engaña
      con la perspectiva). Opt-in por presencia del archivo.
  6. Agrupa toques en rallies por gap temporal.

Prereq: scouting_data.json (CLARA v0.8.1+) ya trae todo lo necesario:
  - ball_track     detecciones reales del balón en píxeles (+ court_x/y).
  - track_samples  serie temporal por jugadora en court coords.
Ambos campos los emite clara.py automáticamente. Si tu JSON viene de una
versión vieja sin `track_samples`, vuelve a correr CLARA. (Por compat se
sigue aceptando un `tracks` que ya contenga las muestras crudas.)

Uso:
    python touch_machine.py scouting_data.json
    python touch_machine.py scouting_data.json --out enriched.json --plot
    # La guarda espacial corre sola si raw_tracks.json está junto al JSON (CLARA
    # con --pose); desactívala con --no-gate. Ver touch_gate.py / docs/touch_gate.md.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.signal import find_peaks


# ─── Perillas a calibrar contra tu video real ──────────────────────────
VERSION = "0.1"

# Reconstrucción de trayectoria
MAX_GAP_INTERP_FRAMES = 5   # rellena huecos <=5 frames interpolando lineal
SMOOTH_WINDOW = 3           # ventana de suavizado (impar; 3 = casi nada)

# Detección de toques (los dos más importantes)
ACCEL_PCT_THRESHOLD = 92    # percentil de magnitud de aceleración para ser pico
MIN_TOUCH_SPACING_S = 0.2   # mínimo entre toques, en SEGUNDOS (se convierte a
                            # frames con el fps real — el viejo valor fijo de
                            # 12 frames asumía 60fps y a 30fps imponía 0.4s)
MIN_PEAK_PROMINENCE = 3.0   # px/frame² — destaque sobre baseline local

# Atribución a jugador
MAX_ATTRIBUTION_DIST_M = 3.0  # >3m del balón = no es tu toque. NO bajar a la
                              # distancia "física" (~1m): en el contacto el
                              # balón está a 2-3m de ALTURA y la homografía
                              # (plano del piso) proyecta ese punto metros más
                              # allá de los pies de la jugadora — medido en
                              # video real lateral (val_test_10s), los toques
                              # buenos proyectan a 2.5-3m de los pies.
PLAYER_INTERP_MAX_GAP_S = 1.0  # segundos máx de interp para posición de jugadora
                               # (se convierte a frames con el fps real del video)
BALL_COURT_MARGIN_M = 2.0     # coords de cancha del balón fuera de
                              # [−m, court+m] = proyección basura (balón
                              # aéreo cerca del horizonte) — se ignoran

# Rallies
RALLY_GAP_SECONDS = 3.5


# ─── 1. Carga ──────────────────────────────────────────────────────────

def load_scouting(path):
    with open(path) as f:
        data = json.load(f)

    ball_track = data.get("ball_track")
    if not ball_track:
        raise ValueError(
            "scouting_data.json no tiene ball_track. ¿Corriste CLARA v0.8+ "
            "con el parche del balón aplicado?"
        )

    tracks = _extract_tracks(data)
    if not tracks:
        raise ValueError(
            "scouting_data.json no incluye muestras por jugadora "
            "(track_samples). Vuelve a correr CLARA v0.8.1+ — clara.py las "
            "emite frame a frame junto al resumen `tracks`."
        )
    return data, ball_track, tracks


def _extract_tracks(data):
    """Saca las muestras por jugadora del JSON de CLARA.

    Prefiere `track_samples` (el campo dedicado de v0.8.1+). Cae a `tracks`
    SÓLO si éste contiene las muestras crudas — el `tracks` resumen de CLARA
    (donde 'samples' es un entero, no una lista) se ignora sin reventar.
    Acepta lista [{'id': N, 'samples': [...]}] o dict {tid: [samples]}.
    """
    raw = data.get("track_samples")
    if raw is None:
        raw = data.get("tracks")
    if raw is None:
        return None
    if isinstance(raw, list):
        # [{'id': N, 'samples': [...]}]
        out = {}
        for t in raw:
            samples = t.get("samples") or t.get("track") or []
            if isinstance(samples, list) and samples:
                out[int(t["id"])] = samples
        return out or None
    if isinstance(raw, dict):
        # {tid: [samples]}
        out = {int(k): v for k, v in raw.items()
               if isinstance(v, list) and v}
        return out or None
    return None


# ─── 2. Reconstrucción de trayectoria ──────────────────────────────────

def reconstruct_ball(ball_track, max_gap_interp, smooth_w):
    """ball_track (lista de dets) → arrays alineados por frame.

    Devuelve dict con arrays numpy:
      frames, x, y, present (True donde había detección real, False interp).
    Frames perdidos en huecos grandes quedan como NaN — la aceleración
    pinta NaN ahí y find_peaks los ignora (los huecos no generan toques fantasma).
    """
    if not ball_track:
        return None

    bt = sorted(ball_track, key=lambda d: d["frame"])
    f_min = bt[0]["frame"]
    f_max = bt[-1]["frame"]
    n = f_max - f_min + 1

    x = np.full(n, np.nan)
    y = np.full(n, np.nan)
    conf = np.zeros(n)
    present = np.zeros(n, dtype=bool)
    explicit_gap = np.zeros(n, dtype=int)

    for d in bt:
        i = d["frame"] - f_min
        # Usar la bandera de Kalman si existe (clara v0.8.2+)
        is_interp = d.get("is_interpolated", False)
        if not present[i] or d.get("conf", 0) > conf[i]:
            x[i] = d["img_x"]
            y[i] = d["img_y"]
            conf[i] = d.get("conf", 1.0)
            # Un frame está "presente" visualmente solo si no fue interpolado por Kalman
            present[i] = not is_interp
            g_val = d.get("gap_frames")
            if is_interp and isinstance(g_val, (int, float)) and g_val > 0:
                explicit_gap[i] = int(g_val)

    # Longitud real del hueco contiguo de ausencia/interpolación por cuadro.
    # Permite a touch_gate aplicar decaimiento exponencial proporcional al hueco.
    gap_len = np.zeros(n, dtype=int)
    idx_g = 0
    while idx_g < n:
        if not present[idx_g]:
            end_g = idx_g
            while end_g < n and not present[end_g]:
                end_g += 1
            run_len = end_g - idx_g
            for k in range(idx_g, end_g):
                gap_len[k] = max(run_len, int(explicit_gap[k]))
            idx_g = end_g
        else:
            idx_g += 1

    # Interpolar huecos pequeños
    _interp_gaps(x, max_gap_interp)
    _interp_gaps(y, max_gap_interp)

    # Suavizado: media móvil ignorando NaN
    if smooth_w >= 3:
        x = _smooth_nan(x, smooth_w)
        y = _smooth_nan(y, smooth_w)

    frames = np.arange(f_min, f_max + 1)
    return {
        "frames": frames,
        "x": x,
        "y": y,
        "present": present,
        "gap_len": gap_len,
        "f_min": f_min,
    }


def _interp_gaps(arr, max_gap):
    """In-place: rellena tramos de NaN cuya longitud <= max_gap."""
    n = len(arr)
    i = 0
    while i < n:
        if np.isnan(arr[i]):
            j = i
            while j < n and np.isnan(arr[j]):
                j += 1
            gap = j - i
            if gap <= max_gap and i > 0 and j < n:
                # interpolar entre arr[i-1] y arr[j]
                a, b = arr[i - 1], arr[j]
                for k in range(gap):
                    arr[i + k] = a + (b - a) * (k + 1) / (gap + 1)
            i = j
        else:
            i += 1


def _smooth_nan(arr, w):
    """Media móvil que ignora NaN. Centro de la ventana."""
    half = w // 2
    out = arr.copy()
    for i in range(len(arr)):
        lo = max(0, i - half)
        hi = min(len(arr), i + half + 1)
        window = arr[lo:hi]
        valid = window[~np.isnan(window)]
        if len(valid) >= 2:
            out[i] = valid.mean()
    return out


# ─── 3. Aceleración + picos = toques candidatos ────────────────────────

def detect_touches(ball, fps, accel_pct=None, min_prominence=None,
                   min_spacing_s=None):
    """Devuelve lista de frames donde la trayectoria se quiebra.

    Los umbrales son calibrables (plan touch_machine v3, 2026-07-29):
    None → constante histórica del módulo, camino numérico EXACTO."""
    accel_pct_eff = ACCEL_PCT_THRESHOLD if accel_pct is None else accel_pct
    min_prominence_eff = (MIN_PEAK_PROMINENCE if min_prominence is None
                          else min_prominence)
    min_spacing_s_eff = (MIN_TOUCH_SPACING_S if min_spacing_s is None
                         else min_spacing_s)
    x, y = ball["x"], ball["y"]

    # Velocidad (px/frame). El sign cambia abrupto en un toque, así que la
    # MAGNITUD de la aceleración (np.diff dos veces, luego norma) marca el quiebre.
    vx = np.diff(x)
    vy = np.diff(y)
    ax = np.diff(vx)
    ay = np.diff(vy)
    accel = np.sqrt(ax ** 2 + ay ** 2)
    # accel[i] corresponde a la transición entre frames i+1 y i+2
    # Alineamos al frame del medio:
    accel_frames = ball["frames"][1:-1]

    valid = ~np.isnan(accel)
    if valid.sum() < 10:
        return [], accel, accel_frames

    thresh = np.percentile(accel[valid], accel_pct_eff)
    peaks, props = find_peaks(
        np.where(valid, accel, 0.0),
        height=thresh,
        distance=max(1, int(round(min_spacing_s_eff * fps))),
        prominence=min_prominence_eff,
    )

    touches = []
    gap_len = ball.get("gap_len")
    for pk in peaks:
        frame = int(accel_frames[pk])
        is_interp = not ball["present"][pk + 1]
        touch = {
            "frame": frame,
            "img_x": float(x[pk + 1]),
            "img_y": float(y[pk + 1]),
            "accel": float(accel[pk]),
            "accel_z": float(accel[pk] / (thresh + 1e-6)),
            "is_interpolated": is_interp
        }
        if is_interp and gap_len is not None and int(gap_len[pk + 1]) > 0:
            touch["gap_frames"] = int(gap_len[pk + 1])
        touches.append(touch)
    return touches, accel, accel_frames


# ─── 4. Atribución al jugador más cercano ──────────────────────────────

def attribute_touches(touches, tracks, ball_track_by_frame,
                      court_size=(9.0, 18.0), fps=30.0):
    """Para cada toque, encuentra la jugadora más cercana en court coords.

    Usa el court_x/court_y del balón en ese frame (es fiable cerca del piso/
    jugadora; en el contacto el balón está pegado a la jugadora). Las coords
    de cancha IMPLAUSIBLES (balón aéreo cerca del horizonte → proyecciones de
    cientos de metros) se descartan al buscar la posición — antes producían
    "distancias" de 700 m que jamás atribuían y ensuciaban el JSON.

    court_size: (court_w, court_h) en metros para el filtro de plausibilidad.
    """
    # Index de samples por jugadora ordenado por frame
    track_idx = {tid: sorted(ss, key=lambda s: s["frame"]) for tid, ss in tracks.items()}
    player_max_gap_frames = max(3, int(round(PLAYER_INTERP_MAX_GAP_S * fps)))

    out = []
    for t in touches:
        frame = t["frame"]
        ball_pos = _ball_court_at_frame(frame, ball_track_by_frame, court_size)
        if ball_pos is None:
            t["track_id"] = None
            t["player_distance_m"] = None
            out.append(t)
            continue
        bx, by = ball_pos
        t["court_x"] = bx
        t["court_y"] = by

        best_tid, best_dist = None, float("inf")
        for tid, samples in track_idx.items():
            pos = _player_pos_at_frame(frame, samples, player_max_gap_frames)
            if pos is None or None in pos:
                continue
            dx = pos[0] - bx
            dy = pos[1] - by
            dist = (dx * dx + dy * dy) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_tid = tid

        if best_tid is not None and best_dist <= MAX_ATTRIBUTION_DIST_M:
            t["track_id"] = int(best_tid)
            t["player_distance_m"] = round(best_dist, 2)
        else:
            t["track_id"] = None
            t["player_distance_m"] = round(best_dist, 2) if best_dist != float("inf") else None
        out.append(t)
    return out


def _best_pixel_candidate(touch, raw_tracks, win, ratio_max, *, exclude_tid=None):
    """Encuentra la jugadora más cercana en píxeles (balón→silueta / estatura)."""
    import touch_gate
    bx, by = touch.get("img_x"), touch.get("img_y")
    f = touch.get("frame")
    if bx is None or by is None or f is None:
        return None, None, None
    best_tid, best_ratio, best_got = None, ratio_max, None
    for tid in raw_tracks:
        if exclude_tid is not None and int(tid) == int(exclude_tid):
            continue
        got = touch_gate.pose_bbox_at(raw_tracks, tid, f, win)
        if got is None:
            continue
        kp, sc, bbox = got
        d = touch_gate.ball_to_body_px((bx, by), kp, bbox, kp_conf=sc)
        s = touch_gate.body_scale_px(kp, bbox, kp_conf=sc)
        r = d / s if s > 0 else float("inf")
        if r < best_ratio:
            best_ratio, best_tid, best_got = r, int(tid), got
    return best_tid, best_ratio, best_got


def attribute_touches_pixel_first(touches, raw_tracks, tracks, ball_track_by_frame,
                                  court_size=(9.0, 18.0), fps=30.0, ratio_max=0.9):
    """Atribución directa en ESPACIO DE PÍXELES (`--attribution pixel-first`).

    Evita el error de paralaje de 2-3 m de la proyección al plano del piso para
    balones aéreos: elige directamente la jugadora cuya silueta (pose+bbox) está
    más cerca del balón en imagen. Conserva `court_x`/`court_y` y
    `player_distance_m` cuando son plausibles para diagnósticos y mapas.
    """
    import touch_gate
    win = touch_gate.match_window_frames(fps)
    track_idx = {tid: sorted(ss, key=lambda s: s["frame"]) for tid, ss in tracks.items()}
    player_max_gap_frames = max(3, int(round(PLAYER_INTERP_MAX_GAP_S * fps)))

    out = []
    for t in touches:
        frame = t["frame"]
        ball_pos = _ball_court_at_frame(frame, ball_track_by_frame, court_size)
        if ball_pos is not None:
            t["court_x"], t["court_y"] = ball_pos
        best_tid, best_ratio, _ = _best_pixel_candidate(t, raw_tracks, win, ratio_max)
        if best_tid is not None:
            t["track_id"] = int(best_tid)
            t["attribution_mode"] = "pixel_first"
            t["attribution_ratio"] = round(best_ratio, 3)
            dist_m = None
            if ball_pos is not None and best_tid in track_idx:
                pos = _player_pos_at_frame(frame, track_idx[best_tid], player_max_gap_frames)
                if pos is not None and None not in pos:
                    dist_m = round(((pos[0] - ball_pos[0]) ** 2 + (pos[1] - ball_pos[1]) ** 2) ** 0.5, 2)
            t["player_distance_m"] = dist_m
        else:
            t["track_id"] = None
            t["player_distance_m"] = None
        out.append(t)
    return out


def rescue_attribution_pixel(touches, raw_tracks, fps, ratio_max=0.9):
    """Rescate de atribución en ESPACIO DE PÍXELES (2026-07-25).

    La atribución en metros pierde 65-69% de toques en régimen chico: el
    balón en contacto vuela a 2-3 m y su proyección de piso cae lejos de
    quien lo tocó (misma física que motivó touch_gate). Este rescate toma
    SOLO los toques que quedaron sin jugadora (track_id None) y busca la
    candidata por distancia balón→silueta EN PÍXELES (keypoints+bbox de
    raw_tracks, normalizada por estatura — las mismas varas del gate).

    ratio_max=0.9 estaturas: más laxo que el accept del gate (0.5) porque
    esto PROPONE y el gate DISPONE — cada rescatado pasa después por
    gate_attributed_touches, que lo clasifica real/suspect o lo tumba.
    NO toca atribuciones existentes (las de metros quedan idénticas).
    Devuelve el nº de rescatados; anota attribution_mode/attribution_ratio.
    """
    import touch_gate
    win = touch_gate.match_window_frames(fps)
    rescued = 0
    for t in touches:
        if t.get("track_id") is not None:
            continue
        best_tid, best_ratio, _ = _best_pixel_candidate(t, raw_tracks, win, ratio_max)
        if best_tid is not None:
            t["track_id"] = int(best_tid)
            t["attribution_mode"] = "pixel_rescue"
            t["attribution_ratio"] = round(best_ratio, 3)
            rescued += 1
    return rescued


def rescue_post_gate_pixel(touches, raw_tracks, fps, gate_summary, ratio_max=0.9):
    """Rescata en píxeles toques cuya atribución errónea en piso fue rechazada por touch_gate.

    Cuando la proyección de piso del balón aéreo elige a la jugadora equivocada
    y `touch_gate` la rechaza (`gate_verdict == "reject"`), busca otra jugadora
    en espacio de píxeles (excluyendo la rechazada) y la re-evalúa con el mismo
    gate espacial. Solo acepta si el nuevo veredicto es `real` o `suspect`.
    """
    import touch_gate
    win = touch_gate.match_window_frames(fps)
    accept = gate_summary.get("accept_ratio", touch_gate.ACCEPT_RATIO)
    reject = gate_summary.get("reject_ratio", touch_gate.REJECT_RATIO)
    eff_max = min(ratio_max, reject)
    rescued = 0
    counts = gate_summary["counts"]

    for t in touches:
        if t.get("track_id") is not None or t.get("gate_verdict") != "reject":
            continue
        old_rejected = t.get("gate_rejected_track_id")
        if old_rejected is None:
            continue
        best_tid, best_ratio, best_got = _best_pixel_candidate(
            t, raw_tracks, win, eff_max, exclude_tid=old_rejected
        )
        if best_tid is None or best_got is None:
            continue
        kp, sc, bbox = best_got
        ratio, verdict, cc = touch_gate.gate_touch(
            (t["img_x"], t["img_y"]), kp, bbox, kp_conf=sc,
            accept=accept, reject=reject,
        )
        if verdict not in ("real", "suspect"):
            continue
        cc = touch_gate.apply_interpolation_penalty(cc, t)
        t["track_id"] = int(best_tid)
        t["attribution_mode"] = "pixel_rescue_post_gate"
        t["attribution_ratio"] = round(best_ratio, 3)
        t["court_rejected_track_id"] = old_rejected
        t.pop("gate_rejected_track_id", None)
        t["gate_ratio"] = round(ratio, 3) if ratio != float("inf") else None
        t["gate_verdict"] = verdict
        t["contact_confidence"] = round(cc, 3)
        counts["reject"] = max(0, counts.get("reject", 0) - 1)
        counts[verdict] = counts.get(verdict, 0) + 1
        gate_summary["rejected_attributions"] = max(
            0, gate_summary.get("rejected_attributions", 0) - 1
        )
        rescued += 1

    if rescued > 0:
        attributed_total = (
            counts.get("real", 0) + counts.get("suspect", 0)
            + counts.get("reject", 0) + counts.get("unknown", 0)
        )
        rr = (gate_summary["rejected_attributions"] / attributed_total) if attributed_total > 0 else 0.0
        warn_thr = gate_summary.get(
            "rejection_rate_warn_threshold", touch_gate.REJECTION_RATE_WARN_THRESHOLD
        )
        gate_summary["rejection_rate"] = round(rr, 4)
        gate_summary["rejection_warning"] = rr > warn_thr
        gate_summary["post_gate_pixel_rescued"] = rescued
    return rescued


def _ball_court_at_frame(frame, ball_by_frame, court_size=(9.0, 18.0)):
    """(court_x, court_y) PLAUSIBLE del balón en el frame (o vecino), o None.

    Plausible = dentro de la cancha ± BALL_COURT_MARGIN_M. Un balón aéreo
    cerca del horizonte proyecta a coords absurdas (cientos de metros);
    usarlas daba distancias basura y toques jamás atribuidos.
    """
    cw, ch = court_size

    def plausible(d):
        if not d or d.get("court_x") is None or d.get("court_y") is None:
            return False
        try:
            x, y = float(d["court_x"]), float(d["court_y"])
        except (TypeError, ValueError):
            return False
        if not (np.isfinite(x) and np.isfinite(y)):
            return False
        m = BALL_COURT_MARGIN_M
        return -m <= x <= cw + m and -m <= y <= ch + m

    d = ball_by_frame.get(frame)
    if plausible(d):
        return float(d["court_x"]), float(d["court_y"])
    # buscar el plausible más cercano dentro de ±3 frames
    for delta in range(1, 4):
        for f in (frame - delta, frame + delta):
            d = ball_by_frame.get(f)
            if plausible(d):
                return float(d["court_x"]), float(d["court_y"])
    return None


def _player_pos_at_frame(frame, samples, max_gap):
    """Interpola la posición de la jugadora en el frame entre samples vecinos."""
    if not samples:
        return None
    # binary-search-ish lineal (samples son pocos)
    before, after = None, None
    for s in samples:
        if s["frame"] <= frame:
            before = s
        elif after is None and s["frame"] > frame:
            after = s
            break
    if before is None and after is None:
        return None
    # New exports identify fragments. Never extrapolate past a protected cut.
    if ((before is None and "fragment" in after)
            or (after is None and "fragment" in before and before["frame"] != frame)):
        return None
    if before is None:
        return (after["court_x"], after["court_y"]) if after["frame"] - frame <= max_gap else None
    if after is None:
        return (before["court_x"], before["court_y"]) if frame - before["frame"] <= max_gap else None
    gap = after["frame"] - before["frame"]
    if None in (before["court_x"], before["court_y"], after["court_x"], after["court_y"]):
        return None
    if frame == before["frame"]:
        return before["court_x"], before["court_y"]
    if gap > max_gap or before.get("fragment") != after.get("fragment"):
        return None
    u = (frame - before["frame"]) / gap
    return (
        before["court_x"] + u * (after["court_x"] - before["court_x"]),
        before["court_y"] + u * (after["court_y"] - before["court_y"]),
    )


# ─── 5. Rallies ─────────────────────────────────────────────────────────

def _check_contact_evidence(touches, data):
    """Never award an interpolated or disputed touch as an individual stat."""
    if "player_registry" in data:
        from player_registry import bind_touch_players
        bind_touch_players(data, touches)
        return
    if "tracking_continuity" not in data:
        return
    rows = {int(row["id"]): row for row in data.get("tracks", [])}
    for t in touches:
        tid = t.get("track_id")
        if tid is None:
            continue
        row = rows.get(int(tid), {})
        identity = row.get("identity") or {}
        reason = None
        if t.get("is_interpolated"):
            reason = "estimated_ball"
        elif data.get("human_review") and (identity.get("number") is None
                                           or identity.get("needs_review")):
            reason = "unverified_identity"
        elif identity.get("continuity_pending"):
            reason = "unverified_identity"
        elif identity.get("mixed_identities"):
            reason = "mixed_identity"
        elif not any(lo <= t["frame"] <= hi for _, lo, hi in row.get("raw_spans", ())):
            reason = "missing_player_segment"
        if reason:
            t.update(candidate_track_id=tid, track_id=None, attribution_withheld=reason)


def group_into_rallies(touches, fps, gap_seconds=RALLY_GAP_SECONDS, *, pauses=()):
    if not touches:
        return []
    gap_frames = int(gap_seconds * fps)
    rallies = []
    current = [touches[0]]
    for t in touches[1:]:
        if (t["frame"] - current[-1]["frame"] > gap_frames
                or any(current[-1]["frame"] < lo <= t["frame"] for lo, _ in pauses)):
            rallies.append(_finalize_rally(current, len(rallies), fps))
            current = [t]
        else:
            current.append(t)
    rallies.append(_finalize_rally(current, len(rallies), fps))

    # Anotar los touches con rally_id y seq_in_rally
    for r in rallies:
        for i, t in enumerate(r["touches"]):
            t["rally_id"] = r["id"]
            t["seq_in_rally"] = i
    return rallies


# ─── Fase C1 (Minerva, 2026-07-08): labels FIVB geométricos, solo los seguros ──
# Heurística por POSICIÓN, no clasificador ML: el primer toque del rally
# ejecutado desde la zona de saque (a menos de SERVE_ZONE_M de una línea de
# fondo) es un saque; el toque SIGUIENTE por OTRA jugadora es la recepción.
# Todo lo demás queda SIN label (la cascada de LUCIA sigue con su heurística
# de secuencia) — mejor pocos labels ciertos que muchos inventados. Cada label
# lleva label_source='heuristic_pos' para que aguas abajo se sepa su origen.
# VALIDAR contra touch_gt antes de creerse (los encuadres amateur a veces
# dejan la línea de fondo fuera de cámara: entonces esto NO etiqueta nada).
SERVE_ZONE_M = 2.5


def label_touches_geometricos(touches, court_size, net_y=None, *, tracks=None, fps=None):
    court_w, court_l = court_size
    # ¿Qué extremos son LÍNEA DE FONDO? En cancha completa (court_l > 9.5),
    # ambos. En MEDIA cancha uno de los extremos es la RED (net_y de la
    # calibración: 0 en los mapeos laterales, court_l en el 'near' histórico)
    # — etiquetar saques pegados a la red sería veneno. Sin net_y en media
    # cancha: no se etiqueta nada (honestidad > cobertura).
    if court_l > 9.5:
        fondos = [0.0, court_l]
    elif net_y is not None:
        fondos = [court_l if float(net_y) <= court_l / 2 else 0.0]
    else:
        return 0
    track_idx = (
        {int(tid): sorted(ss, key=lambda s: s["frame"]) for tid, ss in tracks.items()}
        if tracks else None
    )
    max_gap = max(3, int(round(PLAYER_INTERP_MAX_GAP_S * (fps or 30.0))))
    n = 0
    por_rally = defaultdict(list)
    for t in touches:
        if t.get("rally_id") is not None:
            por_rally[t["rally_id"]].append(t)
    for rally in por_rally.values():
        rally.sort(key=lambda t: t.get("seq_in_rally", 0))
        primero = rally[0]
        # Preferir los pies de la jugadora sacadora (z=0) sobre el balón aéreo
        # cuando la jugadora está atribuida, evitando error de paralaje en saques altos.
        cy = None
        if track_idx is not None and primero.get("track_id") is not None:
            samples = track_idx.get(int(primero["track_id"]))
            if samples:
                pos = _player_pos_at_frame(primero["frame"], samples, max_gap)
                if pos is not None and pos[1] is not None and np.isfinite(pos[1]):
                    cy = float(pos[1])
        if cy is None:
            cy = primero.get("court_y")
        if cy is None or not np.isfinite(cy):
            continue
        cerca_fondo = any(abs(cy - f) <= SERVE_ZONE_M for f in fondos)
        if not cerca_fondo:
            continue
        primero["label"] = "serve"
        primero["label_source"] = "heuristic_pos"
        n += 1
        if len(rally) > 1:
            segundo = rally[1]
            key = "player_id" if "player_id" in segundo or "player_id" in primero else "track_id"
            if (segundo.get(key) is not None and segundo.get(key) != primero.get(key)
                    and (key == "track_id" or primero.get(key) is not None)):
                segundo["label"] = "reception"
                segundo["label_source"] = "heuristic_pos"
                n += 1
    return n


def _finalize_rally(touches_in_rally, rid, fps):
    if any("player_id" in t for t in touches_in_rally):
        from player_registry import touch_counts
        counts = touch_counts(touches_in_rally)
    else:
        by_player = defaultdict(int)
        for t in touches_in_rally:
            if t["track_id"] is not None:
                by_player[t["track_id"]] += 1
        counts = {"touches_by_player": dict(by_player)}
    return {
        "id": rid,
        "start_frame": touches_in_rally[0]["frame"],
        "end_frame": touches_in_rally[-1]["frame"],
        "duration_s": round((touches_in_rally[-1]["frame"] - touches_in_rally[0]["frame"]) / fps, 2),
        "n_touches": len(touches_in_rally),
        **counts,
        "touches": touches_in_rally,
    }


# ─── 6. Diagnóstico visual (opcional) ───────────────────────────────────

def save_diagnostic_plot(ball, accel, accel_frames, touches, fps, out_path,
                         accel_pct=None):
    accel_pct_eff = ACCEL_PCT_THRESHOLD if accel_pct is None else accel_pct
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("⚠ matplotlib no instalado, saltando plot")
        return

    touch_frames = np.array([t["frame"] for t in touches])
    f0 = ball["f_min"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    ax1.plot(ball["frames"], ball["y"], color="#666", linewidth=0.8)
    ax1.scatter(ball["frames"][ball["present"]], ball["y"][ball["present"]],
                s=2, color="#0aa", alpha=0.4, label="detección real")
    for tf in touch_frames:
        ax1.axvline(tf, color="#d33", linewidth=0.7, alpha=0.7)
    ax1.invert_yaxis()  # imagen: y aumenta hacia abajo
    ax1.set_ylabel("ball y (px, invertido)")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.2)

    ax2.plot(accel_frames, accel, color="#444", linewidth=0.6)
    if len(accel) and not np.isnan(accel).all():
        thr = np.percentile(accel[~np.isnan(accel)], accel_pct_eff)
        ax2.axhline(thr, color="#888", linestyle="--", linewidth=0.7,
                    label=f"thresh p{accel_pct_eff:g}={thr:.1f}")
    for tf in touch_frames:
        ax2.axvline(tf, color="#d33", linewidth=0.7, alpha=0.7)
    ax2.set_ylabel("|accel| (px/frame²)")
    ax2.set_xlabel("frame")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.2)

    fig.suptitle(f"Touch machine v{VERSION} — {len(touches)} toques detectados",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ─── 7. Orquestación ────────────────────────────────────────────────────

def _replace_con_retry(tmp_path, out_path, intentos=6):
    """os.replace con reintentos: en Windows falla con PermissionError si otro
    proceso tiene el destino abierto en ese instante (el watcher de LUCIA
    hasheando el enriched, antivirus). El backoff total (~3 s) cubre de sobra
    la ventana de ms del lector; si aun así no se puede, el .tmp se conserva
    y se dice dónde quedó (re-correr es barato; perder la corrida no)."""
    import time
    for i in range(intentos):
        try:
            os.replace(tmp_path, out_path)
            return
        except PermissionError:
            if i == intentos - 1:
                print(f"⚠⚠  no pude reemplazar {out_path} (¿abierto por el "
                      f"watcher/antivirus?); el resultado quedó en {tmp_path}"
                      " — re-corre o reemplaza a mano")
                raise
            time.sleep(0.1 * (2 ** i))


def _flags_de_enriched(previo):
    """Set de flags CLI con los que (se infiere) se produjo un enriched.

    Fuente de verdad: touch_machine_flags si existe (corridas nuevas lo
    persisten cuando algún opt-in está activo). Fallback best-effort por
    presencia de claves — declarado: --audio-recover con 0 recuperados y
    --audio-discard con 0 descartados son INDETECTABLES en enriched viejos."""
    mf = previo.get("touch_machine_flags")
    if mf:
        mapa = {"inpaint": "--inpaint", "audio_fusion": "--audio-fusion",
                "audio_recover": "--audio-recover",
                "audio_discard": "--audio-discard"}
        flags = {flag for k, flag in mapa.items() if mf.get(k)}
        # flags con VALOR (plan v3 + A-h1): atribución, max-add y los
        # overrides de calibración — sin esto un re-run de fusión perdería
        # rescates o umbrales en silencio
        if mf.get("attribution"):
            flags.add(f"--attribution {mf['attribution']}")
        if "video_max_add" in mf:
            flags.add(f"--max-add {mf['video_max_add']}")
        if "accel_pct" in mf:
            flags.add(f"--accel-pct {mf['accel_pct']:g}")
        if "min_prominence" in mf:
            flags.add(f"--min-prominence {mf['min_prominence']:g}")
        if "min_spacing_s" in mf:
            flags.add(f"--min-spacing-s {mf['min_spacing_s']:g}")
        return flags
    flags = set()
    if previo.get("touch_audio_fusion_version"):
        flags.add("--audio-fusion")
        dv = previo.get("touch_audio_fusion") or {}
        if dv.get("n_recuperados", 0) > 0 or any(
                t.get("source") == "audio_recovered"
                for t in previo.get("touches") or []):
            flags.add("--audio-recover")
        if dv.get("n_descartados", 0) > 0:
            flags.add("--audio-discard")
    return flags


def _avisar_flags_previos(enriched_ref, scouting_path, video_fusion,
                          flags_actuales):
    """La corrida de fusión de video RE-ESCRIBE el enriched desde el scouting:
    si el enriched previo se produjo con flags que esta invocación no trae
    (p.ej. --audio-recover), sus toques/claves se PERDERÍAN en silencio y el
    watcher de LUCIA re-ingestaría un partido con menos toques. Se reconstruye
    el set de flags del previo y se imprime SIEMPRE el comando reproducible
    (mitigación fijada en docs/touch_video_fusion.md, Paso 3)."""
    try:
        p = Path(enriched_ref)
        if not p.exists():
            return
        with open(p, encoding="utf-8") as f:
            previo = json.load(f)
        flags_previos = _flags_de_enriched(previo)
        comando = (f"python src/touch_machine.py {scouting_path} "
                   + " ".join(sorted(flags_previos | set(flags_actuales)))
                   + f" --video-fusion {video_fusion}")
        faltantes = flags_previos - set(flags_actuales)
        if faltantes:
            print(f"⚠⚠  el enriched previo se produjo con {sorted(faltantes)} "
                  "y esta corrida NO los trae: esos toques/claves se "
                  "perderían y el watcher de LUCIA re-ingestaría un partido "
                  "más pobre. Comando completo sugerido:")
        else:
            print("▸ comando reproducible de esta fusión:")
        print(f"    {comando}")
    except Exception:
        pass


def _find_raw_tracks(scouting_path, explicit):
    """Ubica raw_tracks.json para la guarda espacial: el argumento explícito o el
    hermano del scouting JSON. Devuelve None si no existe (la guarda se omite y el
    comportamiento queda idéntico al de antes)."""
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    sib = Path(scouting_path).with_name("raw_tracks.json")
    return sib if sib.exists() else None


def run(scouting_path, out_path=None, plot=False, raw_tracks=None, gate=True,
        inpaint=False, audio_fusion=False, audio_recover=False,
        audio_discard=False, video_fusion=None, video_max_add=10,
        attribution="court", accel_pct=None, min_prominence=None,
        min_spacing_s=None, debug_detect=False):
    # También como LIBRERÍA (tests, otros scripts): los ▸/⚠/✓ de los prints
    # revientan en consolas/pipes cp1252 si nadie reconfiguró stdout.
    import device_utils
    device_utils.enable_utf8_stdout()
    scouting_path = Path(scouting_path)
    # REGLA DURA (Isaac, 2026-07-12): un enriched sin bloque `run` (régimen de
    # percepción completo: fuente hasheada, commit, modelos, imgsz, cal) no
    # debe existir. Se verifica ANTES que cualquier otra validación de
    # formato. Cero backfill: los scouting viejos se RE-DERIVAN con la CLARA
    # actual, no se rellenan aquí.
    with open(scouting_path) as _f:
        if "run" not in json.load(_f):
            raise SystemExit(
                "[touch_machine] scouting_data.json SIN bloque 'run' — me "
                "niego a escribir un enriched sin régimen de percepción. "
                "Re-corre CLARA (>= commit del bloque run, 2026-07-12); los "
                "viejos se re-derivan, no se backfillean.")
    data, ball_track, tracks = load_scouting(scouting_path)

    # fps: preferir el que emite clara.py (v0.8.2+). El fallback viejo lo
    # INFERÍA de (último frame con balón / duración) — subestimado cuando el
    # balón no se detecta cerca del final del clip.
    fps = data.get("fps")
    fps_origen = "del JSON"
    if not fps:
        duration_s = data.get("duration_s", 0)
        n_frames = max((b["frame"] for b in ball_track), default=0) + 1
        fps = n_frames / duration_s if duration_s > 0 else 60.0
        fps_origen = "inferido"
        print("⚠ scouting_data.json sin 'fps' (CLARA vieja) — inferido "
              f"≈{fps:.1f} del último balón visto; re-corre CLARA para "
              "el valor exacto.")

    print(f"▸ ball_track:  {len(ball_track)} detecciones")
    print(f"▸ tracks:      {len(tracks)} jugadoras")
    print(f"▸ fps ({fps_origen}): {fps:.1f}")

    # Reparación de trayectoria por física (ball_inpaint, opt-in): rellena huecos
    # de oclusión con una parábola balística en vez de la cuerda lineal del Kalman,
    # ANTES de reconstruct_ball. Sube el recall efectivo de detect_touches durante
    # oclusiones. Opt-in (--inpaint) porque el balón es el cuello multiplicador y
    # esto debe A/B-earse con GT antes de quedar default-on. Degrada con gracia.
    if inpaint:
        try:
            import ball_inpaint
            if not data.get("fps"):
                data["fps"] = fps
            data, _diag = ball_inpaint.apply_to_scouting(data)
            ball_track = data.get("ball_track", ball_track)
            ball_inpaint.print_diag(_diag)
        except Exception as e:
            print(f"⚠ ball_inpaint no aplicado ({e}); sigo con la trayectoria original")

    ball = reconstruct_ball(ball_track, MAX_GAP_INTERP_FRAMES, SMOOTH_WINDOW)
    if ball is None:
        print("⚠ no hay datos de balón suficientes")
        return None

    # Do not let interpolation, smoothing or audio re-create dead-ball contacts.
    pauses = data.get("ball_pause_intervals") or []
    for start, end in pauses:
        lo = max(0, int(start) - ball["f_min"])
        hi = max(0, int(end) + 1 - ball["f_min"])
        ball["x"][lo:hi] = np.nan
        ball["y"][lo:hi] = np.nan
        ball["present"][lo:hi] = False
    touches, accel, accel_frames = detect_touches(
        ball, fps, accel_pct=accel_pct, min_prominence=min_prominence,
        min_spacing_s=min_spacing_s)
    print(f"▸ toques candidatos:  {len(touches)}")
    if debug_detect:
        _pct_eff = ACCEL_PCT_THRESHOLD if accel_pct is None else accel_pct
        _prom_eff = (MIN_PEAK_PROMINENCE if min_prominence is None
                     else min_prominence)
        _spc_eff = (MIN_TOUCH_SPACING_S if min_spacing_s is None
                    else min_spacing_s)
        _valid = accel[~np.isnan(accel)]
        _pcts = {p: float(np.percentile(_valid, p))
                 for p in (85, 90, 92, 95)} if len(_valid) else {}
        print(f"▸ [debug-detect] accel_pct={_pct_eff:g} "
              f"min_prominence={_prom_eff:g} min_spacing_s={_spc_eff:g} "
              f"(={max(1, int(round(_spc_eff * fps)))} frames @ {fps:.2f} fps)")
        print(f"▸ [debug-detect] frames válidos de accel: {len(_valid)} · "
              + " ".join(f"p{p}={v:.2f}" for p, v in _pcts.items())
              + (f" · threshold={_pcts.get(_pct_eff, 0):.2f}"
                 if _pct_eff in _pcts else ""))

    ball_by_frame = {d["frame"]: d for d in ball_track}
    # Cobertura extra para atribuir: la trayectoria reconstruida (real +
    # interpolada por vuelo, de ball_trajectory.py) rellena los frames sin
    # detección real — un toque que caía en un hueco >±3 frames perdía su
    # court_x/court_y y quedaba sin jugadora.
    for d in data.get("ball_track_reconstructed") or []:
        if d.get("frame") not in ball_by_frame and "court_x" in d:
            ball_by_frame[d["frame"]] = d
    court_size = tuple(data.get("court_size_m") or (9.0, 18.0))
    pixel_rescued = 0
    rt_compartido = None
    if attribution == "pixel-first":
        rt_path = _find_raw_tracks(scouting_path, raw_tracks)
        if rt_path is not None:
            import touch_gate
            rt_compartido = touch_gate.canonical_poses(touch_gate.load_raw_tracks(rt_path), data)
            touches = attribute_touches_pixel_first(
                touches, rt_compartido, tracks, ball_by_frame,
                court_size=court_size, fps=fps,
            )
            attributed = sum(1 for t in touches if t["track_id"] is not None)
            print(f"▸ atribución pixel-first:  {attributed} / {len(touches)}")
        else:
            print("⚠ --attribution pixel-first sin raw_tracks.json — "
                  "cayendo a atribución court")
            touches = attribute_touches(touches, tracks, ball_by_frame,
                                        court_size=court_size, fps=fps)
            attributed = sum(1 for t in touches if t["track_id"] is not None)
            print(f"▸ toques con trayectoria candidata:  {attributed} / {len(touches)}")
    else:
        touches = attribute_touches(touches, tracks, ball_by_frame,
                                    court_size=court_size, fps=fps)
        attributed = sum(1 for t in touches if t["track_id"] is not None)
        print(f"▸ toques con trayectoria candidata:  {attributed} / {len(touches)}")

    # ─── Rescate en PÍXELES (--attribution pixel-rescue, opt-in) ───
    # Solo toques huérfanos; propone por balón→silueta en píxeles y el gate
    # de abajo dispone. Con default "court" este bloque no corre: salida
    # byte-idéntica al comportamiento histórico.
    if attribution == "pixel-rescue":
        rt_path = _find_raw_tracks(scouting_path, raw_tracks)
        if rt_path is not None:
            import touch_gate
            rt_compartido = touch_gate.canonical_poses(touch_gate.load_raw_tracks(rt_path), data)
            pixel_rescued = rescue_attribution_pixel(
                touches, rt_compartido, fps)
            print(f"▸ rescate en píxeles: +{pixel_rescued} toques atribuidos "
                  f"({attributed + pixel_rescued} / {len(touches)})")
        else:
            print("⚠ --attribution pixel-rescue sin raw_tracks.json — "
                  "rescate omitido (comportamiento = court)")

    # ─── Guarda espacial (touch_gate) ───
    # La atribución de arriba mide en METROS al centroide; con perspectiva el
    # balón en contacto (2-3 m de altura) proyecta lejos de los pies, así que
    # MAX_ATTRIBUTION_DIST_M es laxo y cuela toques fantasma en scrambles.
    # touch_gate verifica EN PÍXELES que el balón tocó el cuerpo de la jugadora
    # atribuida (keypoints+bbox de raw_tracks.json) y DESATRIBUYE lo imposible.
    # Con registro, un contacto sin validación espacial no recibe crédito individual.
    gate_summary = None
    if gate:
        rt_path = _find_raw_tracks(scouting_path, raw_tracks)
        if rt_path is not None:
            try:
                import touch_gate
                rt = (rt_compartido if rt_compartido is not None
                      else touch_gate.canonical_poses(touch_gate.load_raw_tracks(rt_path), data))
                gate_summary = touch_gate.gate_attributed_touches(
                    touches, rt, fps)
                if attribution == "pixel-rescue" and gate_summary.get("rejected_attributions", 0) > 0:
                    post_rescued = rescue_post_gate_pixel(
                        touches, rt, fps, gate_summary
                    )
                    if post_rescued:
                        pixel_rescued += post_rescued
                        print(f"▸ rescate en píxeles post-gate: +{post_rescued} toques re-atribuidos")
                c = gate_summary["counts"]
                rr = gate_summary.get("rejection_rate", 0)
                print(f"▸ guarda espacial ({rt_path.name}): real {c['real']} · "
                      f"suspect {c['suspect']} · reject {c['reject']} · "
                      f"unknown {c['unknown']} → "
                      f"{gate_summary['rejected_attributions']} atribuciones caídas "
                      f"(tasa: {rr:.1%})")
                if gate_summary.get("rejection_warning"):
                    print(
                        f"⚠⚠  ALERTA DE CALIBRACIÓN: {rr:.0%} de atribuciones "
                        f"rechazadas espacialmente "
                        f"(>{gate_summary.get('rejection_rate_warn_threshold', 0.5):.0%}).\n"
                        f"    Posible homografía desplazada, pixel_corners erróneos "
                        f"o cámara en movimiento sin --track-court.\n"
                        f"    Revisa cal.json y re-corre."
                    )
            except Exception as e:
                print(f"⚠ touch_gate no pudo correr ({e}); sigo sin guarda espacial")
        else:
            print("▸ guarda espacial omitida (sin raw_tracks.json junto al JSON; "
                  "corre CLARA con --pose para exportarlo)")

    # ─── Fusión audio ⟷ toques (touch_audio_fusion, opt-in --audio-fusion) ───
    # Corrobora cada toque visual con el onset del golpe al balón (audio_events),
    # señal INDEPENDIENTE e inmune a 38px. Gateado por la validez del offset
    # audio-video: si no se puede alinear con confianza, sólo añade contact_confidence
    # + diag (≈comportamiento de hoy). Aditivo, nunca rompe touches[]. Va ANTES de
    # group_into_rallies para que los recuperados reciban rally_id/seq. Degrada con
    # gracia. Lee los onsets del scouting (clara.py --audio los adjunta).
    fuse_diag = None
    if audio_fusion:
        try:
            import touch_audio_fusion
            av = data.get("audio_events") or {}
            touches, fuse_diag = touch_audio_fusion.fuse_audio_touches(
                touches, av.get("hits"), fps,
                accel=accel, accel_frames=accel_frames, tracks=tracks,
                ball_by_frame=ball_by_frame, whistles=av.get("whistles"),
                court_size=court_size, enable=True,
                recover=audio_recover, discard_unconfirmed=audio_discard)
            print(f"▸ fusión audio: reliable={fuse_diag.get('reliable')} "
                  f"offset={fuse_diag.get('offset_s')}s · "
                  f"{fuse_diag.get('n_confirmados', 0)} confirmados · "
                  f"{fuse_diag.get('n_recuperados', 0)} recuperados · "
                  f"{fuse_diag.get('n_descartados', 0)} descartados "
                  f"({fuse_diag.get('reason')})")
        except Exception as e:
            print(f"⚠ touch_audio_fusion no aplicado ({e}); sigo sin fusión de audio")

    if pauses:
        touches = [t for t in touches
                   if not any(lo <= t["frame"] <= hi for lo, hi in pauses)]
    _check_contact_evidence(touches, data)
    rallies = group_into_rallies(touches, fps, pauses=pauses)
    print(f"▸ rallies:  {len(rallies)}")

    # net_y: top-level (runs nuevos) o dentro de calibration (compat)
    net_y = data.get("net_y")
    if net_y is None:
        net_y = (data.get("calibration") or {}).get("net_y")
    n_labels = label_touches_geometricos(
        touches, court_size, net_y=net_y, tracks=tracks, fps=fps
    )
    if n_labels:
        print(f"▸ labels geométricos (C1): {n_labels} serve/reception "
              f"(label_source=heuristic_pos)")

    # ─── Fusión juez de video ⟷ toques (touch_video_fusion, opt-in) ───
    # Inserta los hallazgos del juez (video_judge.py) como toques
    # source='video_recovered' con track_id=None. Va DESPUÉS de rallies y
    # labels (divergencia declarada vs audio: darles seq re-numeraría los seq
    # existentes y cambiaría los heuristic_seq de LUCIA entre partidos ya
    # ingestados). Triple candado fail-closed dentro del módulo: run_mismatch,
    # sensitivity_low y verificación humana de muestra. Los toques
    # preexistentes quedan byte-idénticos. Ver docs/touch_video_fusion.md.
    video_diag = None
    if video_fusion:
        try:
            import touch_video_fusion
            vf_bytes = Path(video_fusion).read_bytes()
            findings = json.loads(vf_bytes)
            # El sha del enriched AUDITADO tal como está hoy en disco: el
            # candado enriched_mismatch detecta re-corridas con otros flags
            # (el run_id no cambia con --audio-recover/--inpaint; el sha sí).
            enriched_ref = scouting_path.with_name(
                scouting_path.stem + "_enriched.json")
            sha_previo = (hashlib.sha256(enriched_ref.read_bytes()).hexdigest()
                          if enriched_ref.exists() else None)
            if sha_previo is None:
                print("⚠ no existe el enriched auditado junto al scouting — "
                      "no puedo verificar audited_enriched_sha256 (el "
                      "anti-doble-conteo por ventana de selección sigue "
                      "activo)")
            touches, video_diag = touch_video_fusion.fuse_video_touches(
                touches, findings, fps,
                run_id=(data.get("run") or {}).get("run_id"),
                rallies=rallies, enable=True, max_add=video_max_add,
                findings_sha256=hashlib.sha256(vf_bytes).hexdigest(),
                enriched_sha256=sha_previo)
            print(f"▸ fusión video: reliable={video_diag.get('reliable')} · "
                  f"sensibilidad={video_diag.get('sensibilidad_controles')} · "
                  f"{video_diag.get('n_recuperados', 0)} recuperados · "
                  f"{video_diag.get('n_confirmados', 0)} controles confirmados "
                  f"({video_diag.get('reason')})")
            if video_diag.get("reason") == "run_mismatch":
                print("⚠⚠  el findings audita OTRO régimen "
                      f"(findings={video_diag.get('audited_run_id')} vs "
                      f"run={(data.get('run') or {}).get('run_id')}) — "
                      "0 filas; re-corre video_judge.py sobre ESTE enriched.")
            elif video_diag.get("reason") == "enriched_mismatch":
                print("⚠⚠  el findings auditó OTRO enriched (¿re-corrida con "
                      "flags/código distintos?) — 0 filas; re-corre "
                      "video_judge.py sobre el enriched actual.")
            flags_actuales = [f for f, on in (
                ("--inpaint", inpaint), ("--audio-fusion", audio_fusion),
                ("--audio-recover", audio_recover),
                ("--audio-discard", audio_discard)) if on]
            # overrides de calibración y atribución/max-add: sin esto el
            # aviso sugeriría comandos incompletos (revisión Isaac, plan v3)
            if attribution != "court":
                flags_actuales.append(f"--attribution {attribution}")
            if video_max_add != 10:
                flags_actuales.append(f"--max-add {video_max_add}")
            if accel_pct is not None:
                flags_actuales.append(f"--accel-pct {accel_pct:g}")
            if min_prominence is not None:
                flags_actuales.append(f"--min-prominence {min_prominence:g}")
            if min_spacing_s is not None:
                flags_actuales.append(f"--min-spacing-s {min_spacing_s:g}")
            _avisar_flags_previos(enriched_ref, scouting_path, video_fusion,
                                  flags_actuales)
        except Exception as e:
            print(f"⚠ touch_video_fusion no aplicado ({e}); sigo sin fusión de video")

    if video_fusion and pauses:
        touches = [t for t in touches
                   if not any(lo <= t["frame"] <= hi for lo, hi in pauses)]
    data["touch_machine_version"] = VERSION
    data["touches"] = touches
    if "player_registry" in data:
        from player_registry import touch_counts
        data.update(touch_counts(touches))
        credited = sum(data["touches_by_player"].values())
        print(f"▸ toques con jugadora confirmada: {credited} / {len(touches)}")
    if fuse_diag is not None:
        data["touch_audio_fusion_version"] = touch_audio_fusion.VERSION
        data["touch_audio_fusion"] = fuse_diag
    # touch_rallies, NO rallies: el JSON de CLARA ya trae `rallies` (de
    # segment_rallies, con serve_side/serve_pos_m) y antes lo PISÁBAMOS con
    # este esquema distinto. Ahora conviven los dos.
    data["touch_rallies"] = [{k: v for k, v in r.items() if k != "touches"}
                             for r in rallies]
    if gate_summary is not None:
        data["touch_gate_version"] = gate_summary["version"]
        data["touch_gate_summary"] = gate_summary
    if video_diag is not None:
        import touch_video_fusion
        data["touch_video_fusion_version"] = touch_video_fusion.VERSION
        data["touch_video_fusion"] = video_diag
    # Los flags de ESTA corrida, persistidos SOLO cuando algún opt-in está
    # activo (el camino default queda byte-idéntico): fuente de verdad para
    # que la corrida de fusión reproduzca los flags del run original sin
    # inferencias (_flags_de_enriched).
    if (inpaint or audio_fusion or audio_recover or audio_discard
            or video_fusion or attribution != "court"
            or accel_pct is not None or min_prominence is not None
            or min_spacing_s is not None):
        data["touch_machine_flags"] = {
            "inpaint": bool(inpaint), "audio_fusion": bool(audio_fusion),
            "audio_recover": bool(audio_recover),
            "audio_discard": bool(audio_discard),
            "video_fusion": bool(video_fusion)}
        if attribution != "court":
            # solo con el flag activo: el default sigue byte-idéntico
            data["touch_machine_flags"]["attribution"] = attribution
            data["touch_machine_flags"]["pixel_rescued"] = pixel_rescued
        if video_fusion:
            # reproducibilidad completa del comando de fusión (A-h1)
            data["touch_machine_flags"]["video_max_add"] = int(video_max_add)
        # overrides de calibración con VALOR (plan v3): la receta queda
        # auto-documentada y _flags_de_enriched puede reconstruirla
        if accel_pct is not None:
            data["touch_machine_flags"]["accel_pct"] = accel_pct
        if min_prominence is not None:
            data["touch_machine_flags"]["min_prominence"] = min_prominence
        if min_spacing_s is not None:
            data["touch_machine_flags"]["min_spacing_s"] = min_spacing_s
        if (accel_pct is not None or min_prominence is not None
                or min_spacing_s is not None):
            # A-h2: parámetros EFECTIVOS del detector (solo con overrides —
            # el default puro no escribe nada de esto)
            _spc = (MIN_TOUCH_SPACING_S if min_spacing_s is None
                    else min_spacing_s)
            data["touch_machine_detector"] = {
                "accel_pct": (ACCEL_PCT_THRESHOLD if accel_pct is None
                              else accel_pct),
                "min_prominence": (MIN_PEAK_PROMINENCE
                                   if min_prominence is None
                                   else min_prominence),
                "min_spacing_s": _spc,
                "min_spacing_frames": max(1, int(round(_spc * fps))),
                "fps": fps,
                "fps_origin": fps_origen,
            }

    if out_path is None:
        out_path = scouting_path.with_name(scouting_path.stem + "_enriched.json")
    # Escritura atómica: el watcher de LUCIA re-ingesta por sha cada 10 min —
    # no debe poder leer un enriched a medias.
    out_path = Path(out_path)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
    _replace_con_retry(tmp_path, out_path)
    print(f"✓ {out_path}")

    if plot:
        plot_path = Path(out_path).with_suffix(".png")
        save_diagnostic_plot(ball, accel, accel_frames, touches, fps,
                             plot_path, accel_pct=accel_pct)
        print(f"✓ {plot_path}")

    # Resumen por jugadora
    by_player = defaultdict(int)
    key = "player_id" if "player_registry" in data else "track_id"
    for t in touches:
        if t.get(key) is not None:
            by_player[t[key]] += 1
    if by_player:
        print("\n┌─ Toques por jugadora ────────")
        for tid, n in sorted(by_player.items(), key=lambda kv: -kv[1]):
            print(f"│  {key} {tid}:  {n} toques")
        print("└──────────────────────────────")

    return data


def main():
    p = argparse.ArgumentParser(description=f"touch_machine v{VERSION}")
    p.add_argument("scouting_json", help="ruta al scouting_data.json de CLARA")
    p.add_argument("--out", help="ruta del JSON enriquecido (default: ..._enriched.json)")
    p.add_argument("--plot", action="store_true", help="diagnóstico visual (PNG)")
    p.add_argument("--raw-tracks", default=None,
                   help="raw_tracks.json para la guarda espacial "
                        "(default: el hermano del scouting JSON)")
    p.add_argument("--no-gate", action="store_true",
                   help="desactiva la guarda espacial (touch_gate)")
    p.add_argument("--inpaint", action="store_true",
                   help="repara huecos de oclusión de la trayectoria con una "
                        "parábola balística (ball_inpaint) antes de detectar "
                        "toques — sube recall efectivo; A/B-éalo con GT")
    p.add_argument("--audio-fusion", action="store_true",
                   help="corrobora cada toque con el onset de audio del golpe "
                        "(touch_audio_fusion) — sube precisión; gateado por la "
                        "validez del offset audio-video. Requiere audio_events "
                        "en el JSON (clara.py --audio)")
    p.add_argument("--audio-recover", action="store_true",
                   help="con --audio-fusion: recupera toques que el balón perdió "
                        "por oclusión desde onsets fuertes sin toque visual")
    p.add_argument("--audio-discard", action="store_true",
                   help="con --audio-fusion: descarta toques visuales débiles NO "
                        "corroborados por audio (triple-gateado)")
    p.add_argument("--video-fusion", default=None, metavar="FINDINGS_JSON",
                   help="inserta los hallazgos del juez de video "
                        "(video_judge_findings.json de video_judge.py) como "
                        "toques source='video_recovered' — triple candado "
                        "fail-closed; ver docs/touch_video_fusion.md")
    p.add_argument("--max-add", type=int, default=10,
                   help="con --video-fusion: techo de toques recuperados por "
                        "partido (freno de contaminación)")
    p.add_argument("--attribution", choices=("court", "pixel-rescue", "pixel-first"),
                   default="court",
                   help="court (default, histórico), pixel-rescue (rescata "
                        "huérfanos y rechazos del gate midiendo balón→silueta "
                        "en píxeles) o pixel-first (atribución directa en "
                        "píxeles inmune al paralaje aéreo de homografía)")
    p.add_argument("--accel-pct", type=float, default=None,
                   help="percentil de aceleración para pico (calibración; "
                        "default = histórico 92; ver docs/OPTIMIZACIONES.md)")
    p.add_argument("--min-prominence", type=float, default=None,
                   help="prominencia mínima del pico en px/frame² "
                        "(calibración; default = histórico 3.0)")
    p.add_argument("--min-spacing-s", type=float, default=None,
                   help="separación mínima entre toques en segundos "
                        "(calibración; default = histórico 0.2)")
    p.add_argument("--debug-detect", action="store_true",
                   help="imprime umbrales efectivos, percentiles de accel y "
                        "n de candidatos (solo consola, no toca el JSON)")
    args = p.parse_args()
    run(args.scouting_json, args.out, args.plot,
        raw_tracks=args.raw_tracks, gate=not args.no_gate, inpaint=args.inpaint,
        audio_fusion=args.audio_fusion, audio_recover=args.audio_recover,
        audio_discard=args.audio_discard, video_fusion=args.video_fusion,
        video_max_add=args.max_add, attribution=args.attribution,
        accel_pct=args.accel_pct, min_prominence=args.min_prominence,
        min_spacing_s=args.min_spacing_s, debug_detect=args.debug_detect)


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    main()
