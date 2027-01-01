"""Contrato agnóstico al detector para eventos de contacto y rallies de CLARA.

Reemplaza las utilidades compartidas que antes vivían acopladas al viejo
`touch_machine.py` (detector heurístico de picos por aceleración, retirado).
Cualquier motor de contactos de nueva generación (quiebre balístico + cinemática
de pose, TCN/MS-TCN++ o spotting multimodal) se conecta aquí para:
  - exigir bloque de proveniencia `run` antes de escribir salidas enriquecidas,
  - validar evidencia de contacto e identidad vía `player_registry`,
  - agrupar contactos en rallies respetando pausas de balón muerto,
  - etiquetar saque/recepción anclando al piso de la sacadora (z=0).
"""
from collections import defaultdict
import json
import math
from pathlib import Path

BALL_COURT_MARGIN_M = 2.0
PLAYER_INTERP_MAX_GAP_S = 1.0
RALLY_GAP_SECONDS = 3.5
SERVE_ZONE_M = 2.5


def require_run_provenance(scouting_or_path) -> dict:
    """Regla dura: ningún artefacto enriquecido puede escribirse sin bloque `run`."""
    if isinstance(scouting_or_path, (str, Path)):
        data = json.loads(Path(scouting_or_path).read_text(encoding="utf-8"))
    elif isinstance(scouting_or_path, dict):
        data = scouting_or_path
    else:
        raise TypeError("Se requiere ruta a JSON o dict de scouting_data")
    if "run" not in data:
        raise SystemExit(
            "[contact_events] scouting_data.json SIN bloque 'run' — se rechaza "
            "escribir un artefacto enriquecido sin régimen de percepción."
        )
    return data


def extract_tracks(data: dict):
    """Extrae series frame a frame por jugadora desde `track_samples` (o fallback legacy)."""
    raw = data.get("track_samples")
    if raw is None:
        raw = data.get("tracks")
    if raw is None:
        return None
    if isinstance(raw, list):
        out = {}
        for t in raw:
            samples = t.get("samples") or t.get("track") or []
            if isinstance(samples, list) and samples:
                out[int(t["id"])] = samples
        return out or None
    if isinstance(raw, dict):
        out = {int(k): v for k, v in raw.items() if isinstance(v, list) and v}
        return out or None
    return None


def ball_court_at_frame(frame: int, ball_by_frame: dict, court_size=(9.0, 18.0)):
    """Devuelve `(court_x, court_y)` plausible y finito del balón en `frame` (±3), o `None`."""
    cw, ch = court_size

    def _plausible(d):
        if not d or d.get("court_x") is None or d.get("court_y") is None:
            return False
        try:
            x, y = float(d["court_x"]), float(d["court_y"])
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        m = BALL_COURT_MARGIN_M
        return -m <= x <= cw + m and -m <= y <= ch + m

    d = ball_by_frame.get(frame)
    if _plausible(d):
        return float(d["court_x"]), float(d["court_y"])
    for delta in range(1, 4):
        for f in (frame - delta, frame + delta):
            d = ball_by_frame.get(f)
            if _plausible(d):
                return float(d["court_x"]), float(d["court_y"])
    return None


def player_pos_at_frame(frame: int, samples: list[dict], max_gap: int):
    """Interpola posición de jugadora en `frame` sin cruzar cortes protegidos de fragmento."""
    if not samples:
        return None
    before, after = None, None
    for s in samples:
        if s["frame"] <= frame:
            before = s
        elif after is None and s["frame"] > frame:
            after = s
            break
    if before is None and after is None:
        return None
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


def check_contact_evidence(touches: list[dict], data: dict) -> None:
    """Nunca acredita un contacto interpolado, dudoso o con identidad disputada."""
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


def _finalize_rally(touches_in_rally: list[dict], rid: int, fps: float) -> dict:
    if any("player_id" in t for t in touches_in_rally):
        from player_registry import touch_counts
        counts = touch_counts(touches_in_rally)
    else:
        by_player = defaultdict(int)
        for t in touches_in_rally:
            if t.get("track_id") is not None:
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


def group_into_rallies(touches: list[dict], fps: float,
                       gap_seconds: float = RALLY_GAP_SECONDS, *, pauses=()) -> list[dict]:
    """Agrupa contactos en rallies separando por silencios largos o pausas de balón muerto."""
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
    for r in rallies:
        for i, t in enumerate(r["touches"]):
            t["rally_id"] = r["id"]
            t["seq_in_rally"] = i
    return rallies


def label_serve_and_reception(touches: list[dict], court_size, net_y=None, *,
                              tracks=None, fps=None) -> int:
    """Etiqueta únicamente saque (desde línea de fondo) y recepción siguiente.

    Prioriza la posición en piso (z=0) de los pies de la sacadora sobre la
    proyección aérea del balón para evitar paralaje en saques altos.
    """
    _court_w, court_l = court_size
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
        cy = None
        if track_idx is not None and primero.get("track_id") is not None:
            samples = track_idx.get(int(primero["track_id"]))
            if samples:
                pos = player_pos_at_frame(primero["frame"], samples, max_gap)
                if pos is not None and pos[1] is not None and math.isfinite(pos[1]):
                    cy = float(pos[1])
        if cy is None:
            cy = primero.get("court_y")
        if cy is None or not math.isfinite(cy):
            continue
        if not any(abs(cy - f) <= SERVE_ZONE_M for f in fondos):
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
