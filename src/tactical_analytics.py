"""tactical_analytics.py — Primitivas tácticas de voleibol (DOCTRINA_COACH.md) sobre salidas CLARA/RallyEngine.

Calcula de forma determinista y sin alucinaciones:
  1. Detección de rol de colocadora (Setter ID) por equipo/lado.
  2. Calificación geométrica Data Volley de recepción (`#/+/!/-///=` y escala `0–3`)
     a partir de la geometría en cancha del pase `RECEPTION -> SET/destino`.
  3. Inferencia de rotaciones FIVB (`P1–P6`) y separación delantera/zaguera al saque.
  4. Matriz origen→destino de ataques y resultado del rally (kill, bloqueo punto, error, in/out).
  5. Consolidación limpia por `player_id` confirmado con cubeta separada para tracks
     provisionales/rivales (nunca mezcla identidades no confirmadas ni borra el scouting rival).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any

from contact_events import extract_tracks, player_pos_at_frame

# Escala numérica Data Volley estándar (0–3)
RECEPTION_SCORE_MAP: dict[str, float] = {
    "#": 3.0,   # Perfecta (bolsa de acomodadora, todas las opciones)
    "+": 2.0,   # Positiva (zona de ataque, 2 opciones)
    "!": 1.5,   # Neutra / jugable en centro-fondo
    "-": 1.0,   # Negativa / fuera de sistema
    "/": 0.0,   # Overpass / balón regalado al rival
    "=": 0.0,   # Error directo / ace recibido
}


def _court_dims(data: dict[str, Any]) -> tuple[float, float, float]:
    cs = data.get("court_size_m") or [9.0, 18.0]
    cw = float(cs[0]) if len(cs) >= 1 and cs[0] else 9.0
    cl = float(cs[1]) if len(cs) >= 2 and cs[1] else 18.0
    raw_net = data.get("net_y")
    ny = float(raw_net) if raw_net is not None and 0.0 < float(raw_net) < cl else cl / 2.0
    return cw, cl, ny


def _touch_actor_key(t: dict[str, Any]) -> tuple[str | None, bool]:
    """Devuelve `(actor_key, is_confirmed_player)` sin mezclar IDs confirmados y provisionales."""
    pid = t.get("player_id")
    if pid is not None:
        return str(pid), True
    tid = t.get("track_id")
    if tid is not None:
        return f"T{tid}", False
    cand = t.get("candidate_track_id")
    if cand is not None and t.get("attribution_withheld") == "unverified_identity":
        return f"T{cand}", False
    return None, False


def _touch_team(t: dict[str, Any], track_by_id: dict[int, dict], net_y: float) -> str | None:
    if t.get("team") in ("A", "B"):
        return str(t["team"])
    tid = t.get("track_id") if t.get("track_id") is not None else t.get("candidate_track_id")
    if tid is not None and int(tid) in track_by_id:
        row = track_by_id[int(tid)]
        if row.get("side") in ("A", "B"):
            return str(row["side"])
        if row.get("team") in ("A", "B"):
            return str(row["team"])
    cy = t.get("court_y")
    if cy is not None and math.isfinite(float(cy)):
        return "A" if float(cy) < net_y else "B"
    return None


def _zone_fivb(x: float, y: float, cw: float, cl: float, net_y: float) -> str | None:
    """Mapea `(x, y)` en metros a zona FIVB `A1..A6` o `B1..B6`."""
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if not (-1.0 <= x <= cw + 1.0 and -1.0 <= y <= cl + 1.0):
        return None
    side = "A" if y < net_y else "B"
    d_net = abs(y - net_y)
    front = d_net <= 3.0
    col = 0 if x < cw / 3.0 else (1 if x < 2.0 * cw / 3.0 else 2)
    if side == "A":
        # Mirando hacia la red (+Y): izquierda del jugador es X alta (2), derecha es X baja (0)
        z = [2, 3, 4][col] if front else [1, 6, 5][col]
    else:
        # Mirando hacia la red (-Y): izquierda del jugador es X baja (0), derecha es X alta (2)
        z = [4, 3, 2][col] if front else [5, 6, 1][col]
    return f"{side}{z}"


def detect_setters(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Identifica a la colocadora principal por equipo/lado a partir de toques `SET`."""
    touches = data.get("touches") or []
    if not touches:
        return {}
    _, _, net_y = _court_dims(data)
    track_by_id = {int(r["id"]): r for r in (data.get("tracks") or []) if r.get("id") is not None}

    set_counts: dict[str, Counter] = defaultdict(Counter)
    total_sets: Counter = Counter()
    actor_meta: dict[str, dict[str, Any]] = {}

    for t in touches:
        lbl = str(t.get("label") or "").lower()
        is_set = (lbl == "set") or (t.get("fivb_touch_count") == 2 and lbl in ("", "unclassified"))
        if not is_set:
            continue
        team = _touch_team(t, track_by_id, net_y)
        actor, confirmed = _touch_actor_key(t)
        if team not in ("A", "B") or actor is None:
            continue
        set_counts[team][actor] += 1
        total_sets[team] += 1
        actor_meta[actor] = {
            "actor_id": actor,
            "player_id": t.get("player_id"),
            "track_id": t.get("track_id") if t.get("track_id") is not None else t.get("candidate_track_id"),
            "confirmed": confirmed,
        }

    out: dict[str, dict[str, Any]] = {}
    for team in sorted(set_counts):
        actor, cnt = set_counts[team].most_common(1)[0]
        tot = max(1, int(total_sets[team]))
        out[team] = {
            **actor_meta[actor],
            "set_count": int(cnt),
            "team_total_sets": tot,
            "set_share": round(cnt / tot, 3),
        }
    return out


def grade_receptions(data: dict[str, Any]) -> dict[str, Any]:
    """Califica geométricamente cada recepción en escala Data Volley (`#/+/!/-///=` y `0–3`)."""
    touches = data.get("touches") or []
    if not touches:
        return {"receptions": [], "by_team": {}, "by_actor": {}}
    cw, cl, net_y = _court_dims(data)
    track_by_id = {int(r["id"]): r for r in (data.get("tracks") or []) if r.get("id") is not None}

    by_rally: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for t in touches:
        by_rally[int(t.get("rally_id", 0))].append(t)
    rally_meta = {int(r["id"]): r for r in (data.get("touch_rallies") or []) if r.get("id") is not None}

    graded: list[dict[str, Any]] = []
    for rid in sorted(by_rally):
        seq = sorted(by_rally[rid], key=lambda x: (x.get("seq_in_rally", 0), x.get("frame", 0)))
        rmeta = rally_meta.get(rid) or {}
        env_events = rmeta.get("environment_events") or []

        for idx, t in enumerate(seq):
            lbl = str(t.get("label") or "").lower()
            is_rec = (lbl == "reception") or (
                idx == 1 and str(seq[0].get("label") or "").lower() == "serve"
            )
            if not is_rec:
                continue
            team = _touch_team(t, track_by_id, net_y)
            if team not in ("A", "B"):
                continue
            actor, confirmed = _touch_actor_key(t)
            nxt = seq[idx + 1] if idx + 1 < len(seq) else None

            grade = "-"
            reason = "out_of_system"
            target_xy = None

            if nxt is None:
                # Si no hubo siguiente toque y el balón botó en el piso o hubo falta -> error '='
                floor_after = [
                    e for e in env_events
                    if e.get("entity_id") == "NONE_FLOOR" and int(e.get("frame", -1)) >= int(t.get("frame", 0))
                ]
                if floor_after or rmeta.get("has_fault"):
                    grade = "="
                    reason = "reception_error_or_ace"
                else:
                    grade = "!"
                    reason = "rally_clipped_without_next_touch"
            else:
                nxt_team = _touch_team(nxt, track_by_id, net_y)
                nxt_lbl = str(nxt.get("label") or "").lower()
                nx, ny = nxt.get("court_x"), nxt.get("court_y")
                if nx is not None and ny is not None and math.isfinite(float(nx)) and math.isfinite(float(ny)):
                    target_xy = [round(float(nx), 2), round(float(ny), 2)]

                if nxt_team in ("A", "B") and nxt_team != team:
                    # El balón cruzó directo al campo contrario sin colocación -> Overpass '/'
                    grade = "/"
                    reason = "overpass_to_opponent"
                elif target_xy is not None:
                    tx, ty = target_xy
                    d_net = abs(ty - net_y)
                    # Bolsa ideal de colocadora: 0.4..2.8 m de la red, carril centro-derecha
                    in_setter_pocket = (0.4 <= d_net <= 2.8) and (2.2 <= tx <= cw - 1.0)
                    if in_setter_pocket and nxt_lbl in ("set", "attack", ""):
                        grade = "#"
                        reason = "ideal_setter_pocket"
                    elif d_net <= 4.2 and nxt_lbl != "freeball":
                        grade = "+"
                        reason = "playable_attack_zone"
                    elif d_net <= 6.2 and nxt_lbl != "freeball":
                        grade = "!"
                        reason = "mid_court_playable"
                    else:
                        grade = "-"
                        reason = "deep_or_out_of_system"
                elif nxt_lbl == "set":
                    grade = "+"
                    reason = "set_followed_without_coords"

            graded.append({
                "rally_id": rid,
                "frame": int(t["frame"]),
                "team": team,
                "actor_id": actor,
                "player_id": t.get("player_id"),
                "confirmed": confirmed,
                "grade": grade,
                "score_0_3": RECEPTION_SCORE_MAP[grade],
                "reason": reason,
                "target_court_xy": target_xy,
            })

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        counts = Counter(r["grade"] for r in rows)
        avg = round(sum(r["score_0_3"] for r in rows) / n, 3) if n else 0.0
        perf = round(counts["#"] / n, 3) if n else 0.0
        pos = round((counts["#"] + counts["+"]) / n, 3) if n else 0.0
        return {
            "n_receptions": n,
            "avg_rating_0_3": avg,
            "perfect_pct": perf,
            "positive_pct": pos,
            "grade_counts": dict(counts),
        }

    by_team_rows: dict[str, list] = defaultdict(list)
    by_actor_rows: dict[str, list] = defaultdict(list)
    for r in graded:
        by_team_rows[r["team"]].append(r)
        if r["actor_id"] is not None:
            by_actor_rows[r["actor_id"]].append(r)

    return {
        "receptions": graded,
        "by_team": {k: _agg(v) for k, v in sorted(by_team_rows.items())},
        "by_actor": {k: _agg(v) for k, v in sorted(by_actor_rows.items())},
    }


def infer_rotations_at_serve(
    data: dict[str, Any],
    setters: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Infiere posiciones delanteras/zagueras y rotación FIVB (`P1–P6`) al momento del saque."""
    rallies = data.get("touch_rallies") or data.get("rallies") or []
    tracks = extract_tracks(data) or {}
    if not rallies or not tracks:
        return []
    fps = float(data.get("fps") or 60.0)
    cw, cl, net_y = _court_dims(data)
    max_gap = max(5, int(round(1.0 * fps)))
    track_by_id = {int(r["id"]): r for r in (data.get("tracks") or []) if r.get("id") is not None}
    setter_map = setters if setters is not None else detect_setters(data)

    results: list[dict[str, Any]] = []
    for idx_r, r in enumerate(rallies):
        rid = int(r.get("id", idx_r))
        r_touches = r.get("touches") or []
        serve_frame = int(r_touches[0]["frame"]) if r_touches else int(r.get("start_frame", 0))

        side_players: dict[str, list[tuple[float, float, int, str | None]]] = {"A": [], "B": []}
        for tid, samples in tracks.items():
            pos = player_pos_at_frame(serve_frame, samples, max_gap)
            if pos is None or pos[0] is None or pos[1] is None:
                continue
            x, y = float(pos[0]), float(pos[1])
            if not (-1.5 <= x <= cw + 1.5 and -1.5 <= y <= cl + 1.5):
                continue
            row = track_by_id.get(tid) or {}
            side = row.get("side") if row.get("side") in ("A", "B") else ("A" if y < net_y else "B")
            side_players[side].append((x, y, tid, row.get("player_id")))

        side_rotations: dict[str, dict[str, Any]] = {}
        for side in ("A", "B"):
            plist = side_players[side]
            if len(plist) < 2:
                continue
            # Ordenar por cercanía a la red: los primeros 3 (o mitad) son delanteras
            by_net = sorted(plist, key=lambda item: abs(item[1] - net_y))
            n_front = min(3, len(by_net) // 2 if len(by_net) >= 4 else len(by_net))
            front_raw = by_net[:n_front]
            back_raw = by_net[n_front:n_front + 3]

            # Ordenar izquierda→derecha desde la perspectiva del equipo mirando la red
            if side == "A":
                # Equipo A mira hacia +Y: izquierda = X mayor, derecha = X menor -> [4, 3, 2] y [5, 6, 1]
                front_sorted = sorted(front_raw, key=lambda item: -item[0])
                back_sorted = sorted(back_raw, key=lambda item: -item[0])
            else:
                # Equipo B mira hacia -Y: izquierda = X menor, derecha = X mayor -> [4, 3, 2] y [5, 6, 1]
                front_sorted = sorted(front_raw, key=lambda item: item[0])
                back_sorted = sorted(back_raw, key=lambda item: item[0])

            front_zones = (4, 3, 2)
            back_zones = (5, 6, 1)
            positions: dict[str, dict[str, Any]] = {}
            for z_num, item in zip(front_zones, front_sorted):
                positions[f"P{z_num}"] = {
                    "row": "front",
                    "track_id": item[2],
                    "player_id": item[3],
                    "court_xy": [round(item[0], 2), round(item[1], 2)],
                }
            for z_num, item in zip(back_zones, back_sorted):
                positions[f"P{z_num}"] = {
                    "row": "back",
                    "track_id": item[2],
                    "player_id": item[3],
                    "court_xy": [round(item[0], 2), round(item[1], 2)],
                }

            # Determinar rotación del equipo según la posición de la colocadora
            setter_rot = None
            setter_info = setter_map.get(side)
            if setter_info:
                s_pid = setter_info.get("player_id")
                s_tid = setter_info.get("track_id")
                for p_lbl, p_info in positions.items():
                    if (s_pid is not None and p_info["player_id"] == s_pid) or (
                        s_tid is not None and p_info["track_id"] == s_tid
                    ):
                        setter_rot = p_lbl
                        break

            side_rotations[side] = {
                "n_players_observed": len(plist),
                "setter_rotation": setter_rot,
                "front_row_ids": [p["player_id"] or f"T{p['track_id']}" for p in positions.values() if p["row"] == "front"],
                "back_row_ids": [p["player_id"] or f"T{p['track_id']}" for p in positions.values() if p["row"] == "back"],
                "positions": positions,
            }

        results.append({
            "rally_id": rid,
            "serve_frame": serve_frame,
            "sides": side_rotations,
        })
    return results


def compute_attack_matrix_and_outcomes(data: dict[str, Any]) -> dict[str, Any]:
    """Calcula origen→destino de ataques y resultado de rallies (kill, bloqueo, error, in/out)."""
    rallies = data.get("touch_rallies") or []
    if not rallies:
        return {"attacks": [], "origin_dest_counts": {}, "rally_outcomes": []}
    cw, cl, net_y = _court_dims(data)
    track_by_id = {int(r["id"]): r for r in (data.get("tracks") or []) if r.get("id") is not None}

    attacks: list[dict[str, Any]] = []
    origin_dest: Counter = Counter()
    rally_outcomes: list[dict[str, Any]] = []

    for r in rallies:
        rid = int(r.get("id", 0))
        seq = sorted(r.get("touches") or [], key=lambda x: (x.get("seq_in_rally", 0), x.get("frame", 0)))
        env = r.get("environment_events") or []
        floor_bounces = [e for e in env if e.get("entity_id") == "NONE_FLOOR"]

        # Resultado global del rally
        outcome = "unknown"
        winner_team = None
        if r.get("has_fault") and seq:
            fault_team = _touch_team(seq[-1], track_by_id, net_y)
            outcome = f"fault:{r.get('fault_reason')}"
            if fault_team in ("A", "B"):
                winner_team = "B" if fault_team == "A" else "A"
        elif floor_bounces and seq:
            last_t = seq[-1]
            last_team = _touch_team(last_t, track_by_id, net_y)
            last_lbl = str(last_t.get("label") or "").lower()
            fb = floor_bounces[-1]
            pos = fb.get("pos_3d") or [None, None, 0.0]
            bx, by = pos[0], pos[1]
            in_bounds = (
                bx is not None and by is not None
                and 0.0 <= float(bx) <= cw and 0.0 <= float(by) <= cl
            )
            if in_bounds:
                landed_side = "A" if float(by) < net_y else "B"
                winner_team = "B" if landed_side == "A" else "A"
                if last_lbl == "block" and winner_team == last_team:
                    outcome = "block_point"
                elif last_lbl == "attack" and winner_team == last_team:
                    outcome = "kill"
                elif last_lbl == "serve" and winner_team == last_team:
                    outcome = "ace"
                else:
                    outcome = "point_in_bounds"
            elif last_team in ("A", "B"):
                outcome = "error_out"
                winner_team = "B" if last_team == "A" else "A"

        rally_outcomes.append({
            "rally_id": rid,
            "outcome": outcome,
            "winner_team": winner_team,
            "n_touches": len(seq),
        })

        for idx, t in enumerate(seq):
            if str(t.get("label") or "").lower() != "attack":
                continue
            ox, oy = t.get("court_x"), t.get("court_y")
            orig_zone = (
                _zone_fivb(float(ox), float(oy), cw, cl, net_y)
                if ox is not None and oy is not None else None
            )
            dest_zone = None
            att_outcome = "in_play"
            nxt = seq[idx + 1] if idx + 1 < len(seq) else None
            if nxt is not None:
                nx, ny = nxt.get("court_x"), nxt.get("court_y")
                if nx is not None and ny is not None:
                    dest_zone = _zone_fivb(float(nx), float(ny), cw, cl, net_y)
                nxt_lbl = str(nxt.get("label") or "").lower()
                if nxt_lbl == "block":
                    att_outcome = "blocked"
                elif nxt_lbl in ("dig", "reception"):
                    att_outcome = "dug"
            elif floor_bounces:
                fb = floor_bounces[-1]
                pos = fb.get("pos_3d") or [None, None, 0.0]
                if pos[0] is not None and pos[1] is not None:
                    dest_zone = _zone_fivb(float(pos[0]), float(pos[1]), cw, cl, net_y)
                att_outcome = outcome

            if orig_zone and dest_zone:
                origin_dest[f"{orig_zone}->{dest_zone}"] += 1
            actor, _ = _touch_actor_key(t)
            attacks.append({
                "rally_id": rid,
                "frame": int(t["frame"]),
                "team": _touch_team(t, track_by_id, net_y),
                "actor_id": actor,
                "origin_zone": orig_zone,
                "dest_zone": dest_zone,
                "z_meters": t.get("z_meters"),
                "outcome": att_outcome,
            })

    return {
        "attacks": attacks,
        "origin_dest_counts": dict(origin_dest),
        "rally_outcomes": rally_outcomes,
    }


def consolidate_player_stats(data: dict[str, Any]) -> dict[str, Any]:
    """Consolida métricas por `player_id` confirmado y mantiene cubeta separada para provisionales/rivales."""
    tracks = data.get("tracks") or []
    touches = data.get("touches") or []

    confirmed_players: dict[str, dict[str, Any]] = {}
    provisional_tracks: dict[str, dict[str, Any]] = {}

    for r in tracks:
        tid = r.get("id")
        if tid is None:
            continue
        pid = r.get("player_id")
        status = r.get("player_status")
        ident = r.get("identity") or {}
        if pid is not None and status == "confirmed":
            bucket = confirmed_players.setdefault(str(pid), {
                "player_id": str(pid),
                "number": ident.get("number"),
                "name": ident.get("name"),
                "side": r.get("side"),
                "team": r.get("team"),
                "is_libero": bool(r.get("is_libero", False)),
                "track_ids": [],
                "seconds_tracked": 0.0,
                "distance_m": 0.0,
                "touches_total": 0,
                "actions": Counter(),
            })
            bucket["track_ids"].append(int(tid))
            bucket["seconds_tracked"] = round(bucket["seconds_tracked"] + float(r.get("seconds_tracked") or 0.0), 2)
            bucket["distance_m"] = round(bucket["distance_m"] + float(r.get("distance_m") or 0.0), 2)
            if r.get("is_libero"):
                bucket["is_libero"] = True
        else:
            key = f"T{tid}"
            provisional_tracks[key] = {
                "track_id": int(tid),
                "player_status": status or "unregistered",
                "side": r.get("side"),
                "team": r.get("team"),
                "is_libero": bool(r.get("is_libero", False)),
                "seconds_tracked": float(r.get("seconds_tracked") or 0.0),
                "distance_m": float(r.get("distance_m") or 0.0),
                "touches_total": 0,
                "actions": Counter(),
            }

    for t in touches:
        lbl = str(t.get("label") or "unclassified").lower()
        pid = t.get("player_id")
        if pid is not None and str(pid) in confirmed_players:
            confirmed_players[str(pid)]["touches_total"] += 1
            confirmed_players[str(pid)]["actions"][lbl] += 1
        else:
            tid = t.get("track_id") if t.get("track_id") is not None else t.get("candidate_track_id")
            if tid is not None and f"T{tid}" in provisional_tracks:
                provisional_tracks[f"T{tid}"]["touches_total"] += 1
                provisional_tracks[f"T{tid}"]["actions"][lbl] += 1

    # Serializar Counters a dicts planos
    for d in list(confirmed_players.values()) + list(provisional_tracks.values()):
        d["actions"] = dict(d["actions"])

    return {
        "confirmed_players": confirmed_players,
        "provisional_tracks": provisional_tracks,
    }


def compute_tactical_summary(data: dict[str, Any]) -> dict[str, Any]:
    """Resumen táctico completo listo para `scouting_rival.json` y `match_report.py`."""
    setters = detect_setters(data)
    receptions = grade_receptions(data)
    rotations = infer_rotations_at_serve(data, setters=setters)
    attacks = compute_attack_matrix_and_outcomes(data)
    players = consolidate_player_stats(data)
    return {
        "setters": setters,
        "reception_quality": receptions,
        "rotations": rotations,
        "attack_analysis": attacks,
        "players_consolidated": players,
    }
