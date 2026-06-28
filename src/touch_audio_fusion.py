#!/usr/bin/env python3
"""touch_audio_fusion.py — Fusión audio-onset ⟷ detect_touches (precisión de toques).

Por qué: detect_touches (picos de |aceleración| del balón, touch_machine) mide
~24% de precisión — 3 de cada 4 "toques" no son contactos reales. El onset del
golpe al balón (audio_events.detect_ball_hits, vía librosa) es una señal de
contacto INDEPENDIENTE de la trayectoria visual y, sobre todo, INMUNE a la
resolución (jugadoras a 38px). Un toque visual corroborado por un golpe de audio
es mucho más probable de ser real; un onset fuerte sin toque visual puede ser un
contacto que el balón-tracker perdió por oclusión.

DISEÑO (panel multi-lente, jun 2026) — la llave maestra es el OFFSET:
ninguna confirmación ni recuperación tiene sentido si los relojes de audio y video
no están alineados (hay desfase de muxeo + jitter de varios frames del backtrack de
librosa). Por eso se estima y VALIDA un offset global; sólo si pasa el gate de
robustez se aplican las capas de precisión / recall. Si no pasa, el módulo se
comporta casi como hoy y sólo añade diagnóstico. TODO es aditivo (claves nuevas +
filas `source='audio_recovered'` flaggeadas): nunca borra claves ni reordena fuera
del invariante sort-by-frame que group_into_rallies/event_labels asumen.

Capas (encadenadas, gateadas):
  0. guarda opt-in / degradación con gracia (sin audio → passthrough idéntico).
  1. contact_confidence base = min(1, accel_z/accel_z_sat) en CADA toque (aditivo).
  2. normaliza onsets con el fps del VIDEO; filtra silbato (±whistle_guard) y ruido.
  3. estima+valida el offset global (xcorr densa de |a| ⟷ tren de onsets + control
     por mediana-de-deltas).
  4. si el offset NO es fiable → sólo anota base + diag (≈comportamiento de hoy).
  5. (fiable) corroboración 1-a-1 onset↔toque en ventana asimétrica (tol_pre>tol_post:
     el backtrack ADELANTA el onset respecto al pico de |a|).
  6. re-scoring de contact_confidence (boost si confirmado, atenuación suave si no).
  7. recall opt-in: onsets fuertes sin toque visual → toques 'audio_recovered'.
  8. descarte opt-in y triple-gateado (reliable + no-confirmado + accel_z bajo).
  9. re-sort por frame + diag.

Honestidad: esto NO arregla el recall del balón (~34%). Si el tracker no vio el
balón, |a| tiene huecos y hay menos eventos para correlacionar → más clips caen en
reliable=False. La fusión APROVECHA el recall existente, no lo crea.

Smoke:  python src/touch_audio_fusion.py scouting_enriched.json
"""
import sys
import json
import copy

import numpy as np

VERSION = "0.1"


# ─── Utilidades de señal ────────────────────────────────────────────────
def _zscore(a):
    a = np.nan_to_num(np.asarray(a, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    s = a.std()
    return (a - a.mean()) / s if s > 1e-9 else a * 0.0


def _gauss_smooth(a, sigma):
    """Suavizado gaussiano 1D (same-length). sigma en frames."""
    if sigma <= 0 or len(a) == 0:
        return a
    r = int(max(1, round(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(a, k, mode="same")


def _xcorr(v, a, L, min_overlap_frac=0.5):
    """Correlación cruzada normalizada de v y a en lags [-L, L] (sin wrap: solo la
    parte solapada). Los lags cuyo solape < min_overlap_frac*n se marcan NaN (con
    pocas muestras el producto-medio es ruidoso y produce argmax espurios en el borde
    de la ventana — el verificador lo señaló). Devuelve (corr, lags)."""
    n = len(v)
    lags = np.arange(-L, L + 1)
    min_ov = max(1, int(min_overlap_frac * n))
    out = np.full(len(lags), np.nan)
    for k, lag in enumerate(lags):
        if lag >= 0:
            vv, aa = v[lag:], a[:n - lag]
        else:
            vv, aa = v[:n + lag], a[-lag:]
        if len(vv) >= min_ov:
            out[k] = float(np.dot(vv, aa) / len(vv))
    return out, lags


# ─── Normalización de onsets ────────────────────────────────────────────
def _onset_frames(audio_hits, fps, whistles, whistle_guard_s):
    """[(frame_onset, strength)] desde audio_hits, recomputando el frame con el fps
    del VIDEO (no se confía en hit['frame'], pudo computarse con otro fps) y excluyendo
    los que caen en un intervalo de silbato ±guard.

    NO se re-filtra por percentil de fuerza: los hits que llegan YA pasaron el
    pct_threshold de audio_events.detect_ball_hits (top ~12% de onsets del audio).
    Re-aplicar otro percentil 88 sobre ellos los diezmaría y romp­ería la correlación
    (medido: con pocos onsets dejaba <min_offset_matches). El filtro de fuerza fuerte
    se reserva para la capa de RECALL (elegir los más fuertes de los ya-fuertes)."""
    if not audio_hits:
        return []
    guard = float(whistle_guard_s)
    wins = [(w.get("t_start", 0.0) - guard, w.get("t_end", 0.0) + guard)
            for w in (whistles or []) if isinstance(w, dict)]
    out = []
    for h in audio_hits:
        t = h.get("t")
        if t is None:
            continue
        if any(a <= t <= b for a, b in wins):       # dentro de un silbato → fuera
            continue
        out.append((round(float(t) * fps), float(h.get("strength", 0.0))))
    return out


# ─── Estimación + validación del offset (la llave maestra) ──────────────
def _estimate_offset(touches, onsets, accel, accel_frames, fps, *,
                     max_offset_s, jitter_frames, min_offset_matches,
                     corr_peak_z, prominence_ratio, mad_max_s):
    """Devuelve (offset_frames:int, reliable:bool, diag:dict).

    offset_frames = mediana(frame_onset - frame_toque): NEGATIVO cuando el onset
    PRECEDE al toque (el caso típico por el backtrack de librosa). f_audio_corregido
    = frame_onset - offset_frames centra los onsets sobre los toques. Doble evidencia:
    (A) correlación cruzada densa de la envolvente |a| con el tren de onsets, para la
    confianza (peak_z, prominencia) Y el lag; (B) mediana de deltas onset↔toque, para
    fijar el valor y su dispersión (MAD). reliable sólo si ambas concuerdan EN POSICIÓN
    (|lag_xcorr - delta_med| <= jitter) y son inequívocas.
    """
    diag = {"n_onsets": len(onsets), "n_touches": len(touches),
            "peak_z": None, "prominence": None, "mad_s": None, "method": None}
    L = int(round(max_offset_s * fps))
    if len(onsets) < min_offset_matches or len(touches) < min_offset_matches or L < 1:
        diag["reason"] = "pocos_eventos"
        return 0, False, diag

    # (B) Control: mediana de (frame_onset - frame_toque) del par más cercano (±L).
    tfr = np.array([t["frame"] for t in touches])
    deltas = []
    for f_on, _s in onsets:
        d = f_on - tfr
        j = np.argmin(np.abs(d))
        if abs(d[j]) <= L:
            deltas.append(int(d[j]))
    if len(deltas) < min_offset_matches:
        diag["reason"] = "pocos_pares"
        return 0, False, diag
    deltas = np.array(deltas)
    delta_med = float(np.median(deltas))
    mad = float(np.median(np.abs(deltas - delta_med)))
    diag["mad_s"] = round(mad / fps, 4)

    # (A) Correlación cruzada densa sobre el grid de accel_frames. lag_delta es el
    # offset (convención onset-toque) que IMPLICA el pico de la xcorr — se cruza con
    # delta_med para validar concordancia de POSICIÓN, no sólo de confianza.
    peak_z = prominence = lag_delta = None
    if accel is not None and accel_frames is not None and len(accel_frames) > 2:
        # truncar al mínimo común: accel y accel_frames deben alinearse índice a índice
        # (en el pipeline son len(frames)-2; ante input desalineado no reventamos).
        m = min(len(accel), len(accel_frames))
        af_full = np.asarray(accel_frames[:m], dtype=int)
        accel_arr = np.nan_to_num(np.asarray(accel[:m], dtype=float))
        f0 = int(af_full[0])
        n = int(af_full[-1]) - f0 + 1
        if n > 2 * L + 1:
            venv = np.zeros(n)
            af = af_full - f0
            ok = (af >= 0) & (af < n)
            venv[af[ok]] = accel_arr[ok]
            aenv = np.zeros(n)
            for f_on, s in onsets:
                i = f_on - f0
                if 0 <= i < n:
                    aenv[i] += s
            v = _gauss_smooth(_zscore(venv), jitter_frames)
            a = _gauss_smooth(_zscore(aenv), jitter_frames)
            corr, lags = _xcorr(v, a, L)
            valid = ~np.isnan(corr)
            if valid.sum() >= 3 and np.nanstd(corr) > 1e-9:
                cmean, cstd = float(np.nanmean(corr)), float(np.nanstd(corr))
                pk = int(np.nanargmax(corr))
                peak_z = float((corr[pk] - cmean) / cstd)
                cv = np.sort(corr[valid])
                second = float(cv[-2]) if len(cv) >= 2 else 0.0
                prominence = float(corr[pk] / second) if second > 1e-9 else np.inf
                lag_delta = -int(lags[pk])     # convención onset - toque
    diag["peak_z"] = None if peak_z is None else round(peak_z, 2)
    diag["prominence"] = None if prominence is None else (
        round(prominence, 2) if np.isfinite(prominence) else 999.0)
    diag["lag_delta"] = lag_delta

    # (C) Gate: la xcorr CONFIRMA (pico nítido Y en la MISMA posición que el control);
    # el control FIJA el valor. corr_ok exige concordancia de posición lag↔mediana.
    corr_ok = (peak_z is not None and peak_z >= corr_peak_z
               and prominence is not None and prominence >= prominence_ratio
               and lag_delta is not None and abs(lag_delta - delta_med) <= jitter_frames)
    control_ok = (len(deltas) >= min_offset_matches and mad <= mad_max_s * fps)
    if control_ok and (corr_ok or mad <= 0.5 * mad_max_s * fps):
        diag["method"] = "xcorr+mediana" if corr_ok else "mediana(fallback)"
        diag["reason"] = "ok"
        return int(round(delta_med)), True, diag
    diag["reason"] = "offset_no_inequivoco"
    return 0, False, diag


# ─── Atribución de un toque recuperado (reusa touch_machine) ────────────
def _attribute_recovered(frame, tracks, ball_by_frame, court_size, fps,
                         max_attr_dist_m):
    """(track_id, court_x, court_y, basis) para un onset recuperado, reusando la
    lógica de touch_machine. basis='ball' si hubo court del balón, 'no_ball' si se
    cae al último punto conocido. Devuelve (None, None, None, basis) si no atribuye."""
    try:
        import touch_machine as tm
    except Exception:
        return None, None, None, "no_tm"
    ball_pos = tm._ball_court_at_frame(frame, ball_by_frame or {}, court_size)
    basis = "ball" if ball_pos is not None else "no_ball"
    if ball_pos is None:
        return None, None, None, basis
    bx, by = ball_pos
    gap = max(3, int(round(tm.PLAYER_INTERP_MAX_GAP_S * fps)))
    best_tid, best = None, float("inf")
    for tid, samples in (tracks or {}).items():
        pos = tm._player_pos_at_frame(frame, sorted(samples, key=lambda s: s["frame"]), gap)
        if pos is None:
            continue
        d = ((pos[0] - bx) ** 2 + (pos[1] - by) ** 2) ** 0.5
        if d < best:
            best, best_tid = d, tid
    if best_tid is not None and best <= max_attr_dist_m:
        return int(best_tid), bx, by, basis
    return None, bx, by, basis


# ─── Función principal ──────────────────────────────────────────────────
def fuse_audio_touches(touches, audio_hits, fps, *, accel=None, accel_frames=None,
                       tracks=None, ball_by_frame=None, whistles=None,
                       court_size=(9.0, 18.0), enable=False, offset_s=None,
                       max_offset_s=0.5, jitter_frames=3, min_offset_matches=5,
                       corr_peak_z=3.0, prominence_ratio=1.3, mad_max_s=0.10,
                       tol_pre_s=0.15, tol_post_s=0.08, strength_pct=88.0,
                       accel_z_sat=3.0, boost=0.25, penalty=0.20, recover=False,
                       base_conf=0.40, max_attr_dist_m=3.0, min_spacing_s=0.20,
                       whistle_guard_s=0.30, discard_unconfirmed=False,
                       keep_accel_z=1.6):
    """Fusiona los onsets de audio con los toques visuales. Devuelve (touches, diag).

    Aditivo y opt-in: enable=False o sin audio → COPIA idéntica de touches + diag.
    Ver el docstring del módulo para las 9 capas. tracks: {track_id: [samples]}."""
    diag = {"enabled": bool(enable), "applied": False, "reliable": False,
            "offset_frames": 0, "n_onsets": 0, "n_confirmados": 0,
            "n_recuperados": 0, "n_descartados": 0, "reason": None}

    # 0. GUARDA: passthrough garantizado (copia idéntica en claves y orden).
    if not enable or not audio_hits:
        diag["reason"] = "disabled" if not enable else "no_audio"
        return copy.deepcopy(touches), diag
    if not fps or fps <= 0:                       # fps inválido → no dividir por 0
        diag["reason"] = "fps_invalido"
        return copy.deepcopy(touches), diag

    out = copy.deepcopy(touches)

    # 1. contact_confidence base (aditivo) — desacoplado de la fiabilidad del offset.
    for t in out:
        base = min(1.0, float(t.get("accel_z", 0.0)) / max(1e-6, accel_z_sat))
        t["contact_confidence"] = round(base, 3)
        t.setdefault("source", "visual")

    # 2. normalizar/filtrar onsets (silbato fuera; sin re-filtro de percentil).
    onsets = _onset_frames(audio_hits, fps, whistles, whistle_guard_s)
    diag["n_onsets"] = len(onsets)
    if not onsets:
        diag["reason"] = "sin_onsets_utiles"
        return out, diag

    # 3. estimar+validar offset.
    if offset_s is not None:
        offset_frames, reliable = int(round(offset_s * fps)), True
        diag["offset_method"] = "dado"
    else:
        offset_frames, reliable, odiag = _estimate_offset(
            out, onsets, accel, accel_frames, fps, max_offset_s=max_offset_s,
            jitter_frames=jitter_frames, min_offset_matches=min_offset_matches,
            corr_peak_z=corr_peak_z, prominence_ratio=prominence_ratio,
            mad_max_s=mad_max_s)
        diag.update({k: odiag[k] for k in ("peak_z", "prominence", "mad_s")})
        diag["offset_method"] = odiag.get("method")
    diag["offset_frames"] = int(offset_frames)
    diag["offset_s"] = round(offset_frames / fps, 4)
    diag["reliable"] = bool(reliable)

    tol_pre = int(round(tol_pre_s * fps))
    tol_post = int(round(tol_post_s * fps))
    diag["tol_pre_frames"], diag["tol_post_frames"] = tol_pre, tol_post

    # onsets alineados al reloj de video.
    aligned = [(f - offset_frames, s) for f, s in onsets]
    smax = max((s for _, s in aligned), default=1.0) or 1.0

    # 4. GATE de robustez: sin offset fiable, sólo base + diag (≈hoy).
    if not reliable:
        for t in out:
            t["audio_fusion"] = True
            t["audio_offset_confident"] = False
            t["audio_confirmed"] = False
        diag["reason"] = "offset_unreliable"
        return out, diag

    # 5. PRECISIÓN: matching greedy 1-a-1 en ventana asimétrica [f-tol_pre, f+tol_post].
    pairs = []   # (|delta|, toque_idx, onset_idx, delta, strength)
    for ti, t in enumerate(out):
        f = t["frame"]
        for oi, (fa, s) in enumerate(aligned):
            d = fa - f
            if -tol_pre <= d <= tol_post:
                pairs.append((abs(d), ti, oi, d, s))
    pairs.sort()
    used_t, used_o = set(), set()
    conf_of = {}
    for _ad, ti, oi, d, s in pairs:
        if ti in used_t or oi in used_o:
            continue
        used_t.add(ti); used_o.add(oi)
        conf_of[ti] = (d, s)

    for ti, t in enumerate(out):
        t["audio_fusion"] = True
        t["audio_offset_confident"] = True
        t["audio_offset_frames"] = int(offset_frames)
        base = t["contact_confidence"]
        if ti in conf_of:
            d, s = conf_of[ti]
            t["audio_confirmed"] = True
            t["audio_dt_frames"] = int(d)
            t["audio_onset_strength"] = round(float(s), 3)
            # 6. re-scoring: boost ponderado por la fuerza normalizada del onset.
            conf = base + boost * (1.0 - base) * (s / smax)
        else:
            t["audio_confirmed"] = False
            t["audio_dt_frames"] = None
            t["audio_onset_strength"] = None
            conf = base * (1.0 - penalty)             # atenuación suave, no borrado
        t["contact_confidence"] = round(min(1.0, max(0.0, conf)), 3)
    diag["n_confirmados"] = len(conf_of)
    diag["tasa_confirmacion"] = round(len(conf_of) / max(1, len(out)), 3)

    # 7. RECALL (opt-in): onsets FUERTES no usados → toques recuperados. Aquí SÍ se
    # exige el percentil de fuerza (recuperar a ciegas sólo con los más fuertes de
    # los ya-fuertes, para no inyectar falsos positivos del murmullo de tribuna).
    if recover:
        spacing = max(1, int(round(min_spacing_s * fps)))
        accepted = sorted(t["frame"] for t in out)
        leftover = [o for oi, o in enumerate(aligned) if oi not in used_o]
        if leftover:
            strg = np.array([s for _, s in leftover])
            sthr = np.percentile(strg, strength_pct) if len(strg) > 3 else -np.inf
            leftover = [(f, s) for (f, s) in leftover if s >= sthr]
        # de mayor a menor fuerza, anti-doble-conteo contra toques ya aceptados.
        cand = sorted(leftover, key=lambda x: -x[1])
        recovered = []
        for fa, s in cand:
            if any(abs(fa - af) < spacing for af in accepted):
                continue
            tid, cx, cy, basis = _attribute_recovered(
                fa, tracks, ball_by_frame, court_size, fps, max_attr_dist_m)
            conf = base_conf * (s / smax)
            if basis == "no_ball":
                conf *= 0.6                            # penalización extra sin balón
            rec = {"frame": int(fa), "track_id": tid, "court_x": cx, "court_y": cy,
                   "is_interpolated": True, "source": "audio_recovered",
                   "audio_recovered": True, "attribution_basis": basis,
                   "audio_onset_strength": round(float(s), 3),
                   "audio_offset_frames": int(offset_frames),
                   "audio_fusion": True, "audio_offset_confident": True,
                   "audio_confirmed": True,
                   "contact_confidence": round(min(1.0, max(0.0, conf)), 3)}
            recovered.append(rec)
            accepted.append(fa); accepted.sort()
        out.extend(recovered)
        diag["n_recuperados"] = len(recovered)

    # 8. DESCARTE (opt-in, triple gate): no-confirmado Y visualmente débil.
    if discard_unconfirmed:
        before = len(out)
        out = [t for t in out
               if t.get("source") == "audio_recovered"
               or t.get("audio_confirmed")
               or float(t.get("accel_z", 0.0)) >= keep_accel_z]
        diag["n_descartados"] = before - len(out)

    # 9. re-sort por frame (invariante de group_into_rallies/event_labels).
    out.sort(key=lambda t: t["frame"])
    diag["applied"] = True
    diag["reason"] = "ok"
    return out, diag


# ─── Smoke test standalone ──────────────────────────────────────────────
def _smoke(path):
    data = json.load(open(path, encoding="utf-8"))
    touches = data.get("touches") or []
    av = data.get("audio_events") or {}
    hits = av.get("hits")
    fps = data.get("fps") or 30.0
    if not touches:
        print("⚠ el JSON no tiene touches[] (corre touch_machine primero)"); return
    print(f"toques: {len(touches)} · onsets de audio: {len(hits or [])} · fps {fps}")
    # tracks {tid:[samples]} desde track_samples
    tracks = {}
    for tr in (data.get("track_samples") or data.get("tracks") or []):
        tid = tr.get("id")
        if tid is not None and tr.get("samples"):
            tracks[tid] = tr["samples"]
    ball_by_frame = {d["frame"]: d for d in (data.get("ball_track") or [])}
    fused, diag = fuse_audio_touches(
        touches, hits, fps, tracks=tracks, ball_by_frame=ball_by_frame,
        whistles=av.get("whistles"),
        court_size=tuple(data.get("court_size_m") or (9.0, 18.0)),
        enable=True, recover=True)
    print(f"diag: {json.dumps(diag, ensure_ascii=False)}")
    conf = sum(1 for t in fused if t.get("audio_confirmed"))
    rec = sum(1 for t in fused if t.get("source") == "audio_recovered")
    print(f"→ {len(fused)} toques ({conf} audio-confirmados, {rec} recuperados)")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    _smoke(sys.argv[1] if len(sys.argv) > 1 else "out/clara_v3/scouting_data.json")
