#!/usr/bin/env python3
"""play_gate.py v0.1 — Gate PLAY / NO-PLAY independiente del recall del balón.

CLARA segmenta el juego con `segment_rallies` (clara.py), que define el rally
como "huecos en las detecciones del BALÓN". Con VballNet a 34-68% de recall, eso
hereda el agujero: si el balón no se detecta, el rally se parte o desaparece.

Este post-procesador construye una línea de tiempo PLAY/NO-PLAY a partir de las
JUGADORAS, no del balón — usa `track_samples` (posiciones de cancha por track,
que `clara.py` ya emite). La idea, robada del gating de masouduut94/
volleyball_analytics pero en versión training-free: durante un punto las
jugadoras están EN cancha y se MUEVEN; en tiempo muerto se juntan, caminan fuera
o se quedan quietas. Gatea por energía de movimiento + ocupación, señales que NO
dependen de ver la pelota.

Es heurístico (como `segment_rallies`); el upgrade aprendido (un clasificador de
estado de juego sobre el frame, estilo volleyball_analytics) se documenta en
docs/play_gate.md y enchufa en el MISMO contrato de salida (`play_segments[]`).

Como los otros post-procesadores no re-lee el video: tuneas y re-corres en
segundos. Lógica pura, testeable sin el stack pesado.

Uso:
    python play_gate.py results/scouting_data.json
    # componible con touch_machine (añade campos, no pisa):
    python touch_machine.py results/scouting_data.json           # -> *_enriched.json
    python play_gate.py     results/scouting_data_enriched.json  # añade play_segments[]
"""

import argparse
import json
from pathlib import Path

import numpy as np

VERSION = "0.1"

# ─── Perillas (calibrar contra tu video real) ──────────────────────────
WINDOW_S = 0.5          # tamaño de ventana para medir movimiento/ocupación
MOTION_PCT = 35         # percentil de movimiento (m/s) bajo el cual una ventana
                        # es candidata a NO-PLAY — ADAPTATIVO al clip, no un
                        # número mágico atado a fps/cancha
MIN_PLAYERS_FRAC = 3    # divisor de las jugadoras esperadas (12 full / 6 half)
                        # para el mínimo de jugadoras activas por ventana
BRIDGE_S = 2.0          # huecos NO-PLAY <= esto se rellenan (un rally no muere
                        # porque dos jugadoras se frenen medio segundo)
MIN_SEGMENT_S = 1.5     # segmentos PLAY más cortos que esto se descartan (ruido)
COURT_MARGIN_M = 1.0    # margen de cancha para contar a una jugadora "en cancha"


# ─── 1. Carga ──────────────────────────────────────────────────────────

def load(path):
    with open(path) as f:
        data = json.load(f)
    series = extract_player_series(data)
    if not series:
        raise ValueError(
            "El JSON no trae muestras por jugadora (track_samples). Vuelve a "
            "correr CLARA v0.8.1+ — clara.py las emite frame a frame.")
    return data, series


def extract_player_series(data):
    """{track_id: [(frame, court_x, court_y), …]} ordenado por frame.

    Prefiere `track_samples` (campo dedicado); cae a `tracks` SÓLO si trae las
    muestras crudas (el `tracks` resumen, con 'samples' entero, se ignora).
    Acepta lista [{'id', 'samples':[…]}] o dict {tid: [samples]}.
    """
    raw = data.get("track_samples")
    if raw is None:
        raw = data.get("tracks")
    if raw is None:
        return {}

    def to_triples(samples):
        out = []
        for s in samples:
            if not isinstance(s, dict) or "frame" not in s:
                continue
            if s.get("court_x") is None or s.get("court_y") is None:
                continue
            try:
                cx, cy = float(s["court_x"]), float(s["court_y"])
            except (TypeError, ValueError):
                continue
            if not (np.isfinite(cx) and np.isfinite(cy)):
                continue
            out.append((int(s["frame"]), cx, cy))
        out.sort(key=lambda t: t[0])
        return out

    series = {}
    if isinstance(raw, list):
        for t in raw:
            samples = t.get("samples") or t.get("track") or []
            if isinstance(samples, list) and samples:
                triples = to_triples(samples)
                if triples:
                    series[int(t["id"])] = triples
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, list) and v:
                triples = to_triples(v)
                if triples:
                    series[int(k)] = triples
    return series


# ─── 2. Features por ventana ───────────────────────────────────────────

def _in_court(x, y, cw, ch, margin):
    return -margin <= x <= cw + margin and -margin <= y <= ch + margin


def _player_motion_in_window(triples, lo, hi, fps):
    """Velocidad media (m/s) de una jugadora dentro de [lo, hi].

    Necesita >=2 muestras en la ventana. Devuelve (speed, in_court_any) o None
    si no hay muestras dentro.
    """
    pts = [t for t in triples if lo <= t[0] <= hi]
    if not pts:
        return None
    if len(pts) < 2:
        # ocupa la ventana pero no podemos medir movimiento de forma fiable
        return (None, pts[0][1], pts[0][2])
    path = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        path += ((b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2) ** 0.5
    span_frames = pts[-1][0] - pts[0][0]
    if span_frames <= 0:
        return (0.0, pts[0][1], pts[0][2])
    speed = path / (span_frames / fps)  # metros / segundo
    # posición representativa: la del medio
    mid = pts[len(pts) // 2]
    return (speed, mid[1], mid[2])


def window_features(series, fps, court_size, window_s=WINDOW_S,
                    margin=COURT_MARGIN_M):
    """Trocea el clip en ventanas y mide ocupación + movimiento por ventana.

    Devuelve lista de dicts {start, end, n_active, motion} ordenada por frame.
    `n_active` = jugadoras EN cancha con muestra en la ventana; `motion` =
    velocidad media (m/s) de las que se pudieron medir (>=2 muestras).
    """
    cw, ch = court_size
    all_frames = [t[0] for tr in series.values() for t in tr]
    if not all_frames:
        return []
    f_lo, f_hi = min(all_frames), max(all_frames)
    win = max(1, int(round(window_s * fps)))

    rows = []
    for start in range(f_lo, f_hi + 1, win):
        end = start + win - 1
        n_active = 0
        speeds = []
        for triples in series.values():
            res = _player_motion_in_window(triples, start, end, fps)
            if res is None:
                continue
            speed, px, py = res
            if not _in_court(px, py, cw, ch, margin):
                continue
            n_active += 1
            if speed is not None:
                speeds.append(speed)
        motion = float(np.mean(speeds)) if speeds else 0.0
        rows.append({"start": start, "end": end,
                     "n_active": n_active, "motion": round(motion, 4)})
    return rows


# ─── 3. Gate → segmentos PLAY ──────────────────────────────────────────

def gate_windows(windows, fps, min_players, motion_pct=MOTION_PCT,
                 bridge_s=BRIDGE_S, min_segment_s=MIN_SEGMENT_S):
    """Marca cada ventana PLAY/NO-PLAY y la une en segmentos PLAY.

    PLAY = n_active >= min_players AND motion >= umbral. El umbral de movimiento
    es ADAPTATIVO: el percentil `motion_pct` de los movimientos de ventana con
    actividad — así no depende de fps/cancha ni de un valor mágico.
    """
    if not windows:
        return [], 0.0
    motions = [w["motion"] for w in windows if w["motion"] > 0]
    motion_floor = float(np.percentile(motions, motion_pct)) if motions else 0.0

    for w in windows:
        w["play"] = bool(w["n_active"] >= min_players and w["motion"] >= motion_floor)

    # Unir ventanas PLAY contiguas; puentear huecos NO-PLAY cortos.
    bridge_frames = bridge_s * fps
    segments = []
    cur = None
    for w in windows:
        if w["play"]:
            if cur is None:
                cur = {"start_frame": w["start"], "end_frame": w["end"],
                       "_n": [w["n_active"]], "_m": [w["motion"]]}
            else:
                cur["end_frame"] = w["end"]
                cur["_n"].append(w["n_active"])
                cur["_m"].append(w["motion"])
        else:
            if cur is not None:
                # ¿puenteamos este hueco? miramos cuánto NO-PLAY viene seguido
                cur["_gap"] = cur.get("_gap", 0) + (w["end"] - w["start"] + 1)
                if cur["_gap"] > bridge_frames:
                    segments.append(cur)
                    cur = None
    if cur is not None:
        segments.append(cur)

    # Finalizar: descartar segmentos demasiado cortos, calcular stats.
    min_seg_frames = min_segment_s * fps
    out = []
    for s in segments:
        dur_frames = s["end_frame"] - s["start_frame"]
        if dur_frames < min_seg_frames:
            continue
        out.append({
            "start_frame": s["start_frame"],
            "end_frame": s["end_frame"],
            "duration_s": round(dur_frames / fps, 2),
            "n_active_avg": round(float(np.mean(s["_n"])), 1),
            "motion_avg_mps": round(float(np.mean(s["_m"])), 3),
        })
    for i, s in enumerate(out):
        s["id"] = i
    return out, motion_floor


# ─── 4. Cruce con los rallies basados en el balón ──────────────────────

def _frames_covered(segments, key_start="start_frame", key_end="end_frame"):
    """Set de frames cubiertos por una lista de segmentos/rallies."""
    covered = set()
    for s in segments:
        covered.update(range(int(s[key_start]), int(s[key_end]) + 1))
    return covered


def compare_to_rallies(play_segments, rallies, fps):
    """Compara el gate (jugadoras) con los rallies (balón) ya en el JSON.

    Reporta tiempo de juego de cada uno, solape, y cuántos rallies del balón
    caen dentro del gate (y cuánto PLAY del gate NO tiene rally de balón — ahí
    es donde el recall del balón se cayó y el gate lo rescató).
    """
    gate_frames = _frames_covered(play_segments)
    ball_frames = _frames_covered(rallies or [])
    inter = gate_frames & ball_frames
    union = gate_frames | ball_frames

    rallies_inside = 0
    for r in (rallies or []):
        rf = set(range(int(r["start_frame"]), int(r["end_frame"]) + 1))
        if rf and len(rf & gate_frames) / len(rf) >= 0.5:
            rallies_inside += 1

    gate_only_frames = len(gate_frames - ball_frames)
    return {
        "gate_play_s": round(len(gate_frames) / fps, 1),
        "ball_play_s": round(len(ball_frames) / fps, 1),
        "overlap_s": round(len(inter) / fps, 1),
        "iou": round(len(inter) / len(union), 3) if union else 0.0,
        "n_rallies_ball": len(rallies or []),
        "n_rallies_ball_in_gate": rallies_inside,
        "gate_only_play_s": round(gate_only_frames / fps, 1),
    }


# ─── 5. Orquestación ────────────────────────────────────────────────────

def run(scouting_path, out_path=None, min_players=None):
    import device_utils
    device_utils.enable_utf8_stdout()
    scouting_path = Path(scouting_path)
    data, series = load(scouting_path)

    fps = data.get("fps")
    if not fps:
        fps = 60.0
        print("⚠ JSON sin 'fps' (CLARA vieja) — asumo 60; re-corre CLARA para "
              "el valor exacto.")
    court_size = tuple(data.get("court_size_m") or (9.0, 18.0))
    half_court = bool(data.get("half_court"))
    expected = 6 if half_court else 12
    if min_players is None:
        min_players = max(2, expected // MIN_PLAYERS_FRAC)

    print(f"▸ tracks:        {len(series)} jugadoras")
    print(f"▸ fps:           {fps:.1f}  | cancha {court_size} | "
          f"{'media' if half_court else 'completa'}")
    print(f"▸ min jugadoras activas/ventana: {min_players}")

    windows = window_features(series, fps, court_size)
    play_segments, motion_floor = gate_windows(windows, fps, min_players)
    print(f"▸ umbral de movimiento (p{MOTION_PCT}): {motion_floor:.3f} m/s")
    print(f"▸ segmentos PLAY: {len(play_segments)}")

    summary = {
        "n_segments": len(play_segments),
        "total_play_s": round(sum(s["duration_s"] for s in play_segments), 1),
        "min_players": min_players,
        "motion_floor_mps": round(motion_floor, 3),
        "window_s": WINDOW_S, "motion_pct": MOTION_PCT,
    }

    rallies = data.get("rallies")
    if rallies:
        cmp = compare_to_rallies(play_segments, rallies, fps)
        summary["vs_ball_rallies"] = cmp
        print(f"▸ vs rallies del balón: gate {cmp['gate_play_s']}s / balón "
              f"{cmp['ball_play_s']}s (IoU {cmp['iou']}); "
              f"{cmp['n_rallies_ball_in_gate']}/{cmp['n_rallies_ball']} rallies "
              f"del balón dentro del gate; {cmp['gate_only_play_s']}s de PLAY "
              f"que el balón se perdió.")
    else:
        print("▸ (el JSON no trae `rallies` del balón — gate independiente)")

    data["play_gate_version"] = VERSION
    data["play_segments"] = play_segments
    data["play_gate_summary"] = summary

    if out_path is None:
        # componible: si ya es *_enriched, escribe encima (añade campos);
        # si no, crea el *_enriched hermano (como touch_machine).
        if scouting_path.stem.endswith("_enriched"):
            out_path = scouting_path
        else:
            out_path = scouting_path.with_name(scouting_path.stem + "_enriched.json")
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"✓ {out_path}")
    return data


def main():
    p = argparse.ArgumentParser(description=f"play_gate v{VERSION}")
    p.add_argument("scouting_json", help="scouting_data.json (o *_enriched.json) de CLARA")
    p.add_argument("--out", help="JSON de salida (default: ..._enriched.json)")
    p.add_argument("--min-players", type=int, default=None,
                   help="mínimo de jugadoras activas/ventana para PLAY "
                        "(default: esperadas//3 = 4 full / 2 media)")
    args = p.parse_args()
    run(args.scouting_json, args.out, args.min_players)


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()
    main()
