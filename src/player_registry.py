"""Match-local player identities, rebuilt from observed tracks after OCR or review.

Only labels change. Do not interpolate, relabel a jersey or merge trajectories.
This module also runs in the offline review CLI without OpenCV or a cloud client.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
from math import dist, fsum, hypot, isfinite


def _scope(row, ident):
    value = ident.get("identity_scope")
    if (ident.get("scope_stable") is not True or not isinstance(value, str)
            or any(d.get(k) for d in (row, ident)
                   for k in ("camera_cut", "side_change_detected", "set_boundary"))):
        return None
    fields = value.split(":")
    if (len(fields) < 2 or fields[0] not in ("team", "side")
            or fields[1].strip().lower() in ("", "unknown", "none")):
        return None
    if fields[0] == "side" and (fields[1] not in ("A", "B")
                                or row.get("side") not in (None, fields[1])):
        return None
    if fields[0] == "team" and row.get("team") not in (None, fields[1]):
        return None
    epoch = next((d[k] for d in (row, ident) for k in ("orientation_epoch", "set_index", "court_epoch")
                  if d.get(k) is not None), None)
    if epoch is not None:
        if ":epoch:" in value and not value.endswith(f":epoch:{epoch}"):
            return None
        if ":epoch:" not in value:
            value += f":epoch:{epoch}"
    return value


def _is_partial_digit(reading, number):
    return (
        type(reading) is int
        and type(number) is int
        and 1 <= reading <= 9
        and 10 <= number <= 99
        and str(reading) in str(number)
    )


def _dissenting_partial_digits(row, number):
    ident = row.get("identity") or {}
    votes = [v for v in ident.get("per_image") or () if v.get("legible") is True]
    return {
        v.get("reading")
        for v in votes
        if v.get("reading") != number and _is_partial_digit(v.get("reading"), number)
    }


def _evidence(row, samples):
    """Require the original OCR gate plus two exact, retained frames, or human review."""
    ident = row.get("identity") or {}
    scope = _scope(row, ident)
    number = ident.get("number")
    valid = type(number) is int and 1 <= number <= 99
    if not samples or ident.get("mixed_identities"):
        return scope, None, "unresolved"
    if ident.get("source") == "human":
        if ident.get("review_status") == "verified" and valid and scope and not ident.get("needs_review"):
            return scope, number, "human"
        return scope, None, "review"
    if ident.get("source") == "human_verified" and valid and scope and not ident.get("continuity_pending"):
        return scope, number, "human"
    if not scope or any(ident.get(k) for k in (
            "needs_review", "continuity_pending", "ambiguity_note", "conflict_note", "conflict_fallback")):
        return scope, None, "review"
    votes = [v for v in ident.get("per_image") or () if v.get("legible") is True]
    if (number is None and not votes and not ident.get("proposed_number")
            and ident.get("source") != "human_verified" and not ident.get("distinct_numbers")):
        return scope, None, "provisional"
    confidence = ident.get("min_member_confidence", ident.get("confidence")) or 0
    if (not valid or ident.get("auto_merge_eligible") is False
            or not isfinite(confidence) or not .85 <= confidence <= 1):
        return scope, None, "review"
    frames = {s["frame"] for s in samples}
    exact = {v["frame"] for v in votes if v.get("frame") in frames and v.get("reading") == number}
    if len(exact) < 2:
        return scope, None, "review"
    dissent = [v for v in votes if v.get("reading") != number]
    if dissent:
        # Solo se admite disenso de dígito parcial (ej. 6 en un track 16) cuando
        # OCR marcó explícitamente partial_digit_exception y ningún recorte wide
        # contradijo el dorsal completo. En rebuild() además se revoca si el
        # dorsal parcial (#6) está activo en el mismo alcance.
        if not (
            ident.get("partial_digit_exception") is True
            and all(
                _is_partial_digit(v.get("reading"), number)
                and v.get("variant") != "wide"
                for v in dissent
            )
        ):
            return scope, None, "review"
    return scope, number, "ocr"


def _unit(values):
    if not values:
        return ()
    norm = hypot(*values)
    return tuple(v/norm for v in values) if norm > 0 and isfinite(norm) else ()


def _motion_rejection(left, right, stride, fps):
    """Check both velocity projections in calibrated court metres across a short gap."""
    a, b = left[-5:], right[:5]
    if len(a) < 5 or len(b) < 5:
        return "muestras_insuficientes"
    for part in (a, b):
        if any(t["frame"]-s["frame"] != stride or s.get("fragment") != t.get("fragment")
               for s, t in zip(part, part[1:])):
            return "extremos_discontinuos"
        if any(s.get(k) is None or not isfinite(s[k]) for s in part for k in ("court_x", "court_y")):
            return "sin_coordenadas"

    def point(s):
        return s["court_x"], s["court_y"]

    def residual(start, end, target):
        dt = (target["frame"]-end["frame"])/(end["frame"]-start["frame"])
        predicted = [x + (x-y)*dt for x, y in zip(point(end), point(start))]
        return dist(predicted, point(target))

    seconds = (b[0]["frame"]-a[-1]["frame"])/fps
    if not dist(point(a[-1]), point(b[0])) <= .15 + seconds*6:
        return "desplazamiento"
    if not max(residual(a[0], a[-1], b[0]), residual(b[-1], b[0], a[-1])) <= .35:
        return "proyeccion"
    return None


def _visual_pairs(rows, samples, evidence, fps, stride, trace=None):
    """Consider both temporal directions. A rival without a vector also vetoes."""
    if not isfinite(fps) or fps <= 0 or stride <= 0:
        return
    provisional = {t for t, (_, _, kind) in evidence.items() if kind == "provisional"}
    if trace is None and not any(rows[t].get("appearance_embedding") for t in provisional):
        return
    starts = sorted((ss[0]["frame"], t) for t, ss in samples.items() if ss)
    frames = [f for f, _ in starts]
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for t, ss in samples.items():
        if not ss:
            continue
        end = ss[-1]["frame"]
        for _, u in starts[bisect_right(frames, end):bisect_right(frames, end+.25*fps)]:
            if t not in provisional and u not in provisional:
                continue
            reason = _motion_rejection(ss, samples[u], stride, fps)
            if reason is None:
                outgoing[t].append(u)
                incoming[u].append(t)
            elif trace is not None:
                trace[t, u] = reason
    for t, options in sorted(outgoing.items()):
        for u in options:
            if len(options) != 1 or incoming[u] != [t]:
                reason = "rival"
            elif evidence[t][0] != evidence[u][0]:
                reason = "ambito"
            elif any(rows[t].get(k) != rows[u].get(k) for k in ("side", "team")):
                reason = "lado_o_equipo"
            elif incoming[t] or outgoing[u]:
                # No transitive appearance chains, even for plausible local pairs.
                reason = "cadena"
            else:
                left, right = (_unit(rows[i].get("appearance_embedding")) for i in (t, u))
                if not left or len(left) != len(right):
                    reason = "vector_invalido"
                else:
                    cosine = fsum(a*b for a, b in zip(left, right))
                    if cosine >= .95:
                        yield t, u, cosine
                        continue
                    reason = "similitud"
            if trace is not None:
                trace[t, u] = reason


def _coexist(members, samples):
    # A merged track may temporarily disappear. Its envelope does not reserve
    # those frames. This does not relax the physical stitcher's interval check.
    seen = set()
    for t in members:
        for s in samples[t]:
            if s["frame"] in seen:
                return True
            seen.add(s["frame"])
    return False


def rebuild(data, *, visual_trace=None):
    """Replace the derived registry from scratch, including after splits and exclusions."""
    rows = {r["id"]: r for r in data["tracks"]}
    groups = {g["id"]: g for g in data["track_samples"]}
    if (rows.keys() != groups.keys() or len(rows) != len(data["tracks"])
            or len(groups) != len(data["track_samples"])):
        raise ValueError("Trayectorias y muestras no corresponden uno a uno")
    samples = {t: g["samples"] for t, g in groups.items()}
    evidence = {t: _evidence(row, samples[t]) for t, row in rows.items()}
    buckets = defaultdict(list)
    assigned, players, unresolved = {}, [], []

    def assign(members, status, number=None):
        first = members[0]
        pid = f"P{first:04d}"
        players.append(dict(player_id=pid, status=status, scope=evidence[first][0],
                            number=number, track_ids=members,
                            source_track_ids=sorted({i for t in members
                                                     for i in rows[t].get("source_track_ids") or [t]})))
        for t in members:
            assigned[t] = pid, status

    for t, (scope, number, kind) in evidence.items():
        if kind == "unresolved":
            assigned[t] = None, kind
            unresolved.append(t)
        elif number is not None:
            buckets[scope, number].append(t)
    # Si un dorsal parcial (ej. #6) está confirmado/activo en el mismo alcance,
    # nunca confirmar automáticamente un dorsal de 2 dígitos (#16) que tenga
    # disensos parciales de ese mismo dígito (#6) en per_image.
    active_by_scope = defaultdict(set)
    for (scope, number), members in buckets.items():
        if len(members) == 1 or not _coexist(members, samples):
            active_by_scope[scope].add(number)
    for key in list(buckets):
        scope, number = key
        kept_members = []
        for t in buckets[key]:
            ident = rows[t].get("identity") or {}
            if (evidence[t][2] == "ocr"
                    and ident.get("partial_digit_exception") is True
                    and (_dissenting_partial_digits(rows[t], number) & active_by_scope[scope])):
                evidence[t] = (scope, None, "review")
            else:
                kept_members.append(t)
        if kept_members:
            buckets[key] = kept_members
        else:
            del buckets[key]
    for (_, number), members in sorted(buckets.items()):
        members.sort(key=lambda t: (samples[t][0]["frame"], t))
        # Quarantine the entire key, including any later would-be bridge.
        if len(members) > 1 and _coexist(members, samples):
            for t in members:
                assign([t], "conflict")
        else:
            assign(members, "confirmed", number)
    # Only two anonymous tracks may share an anonymous ID. An OCR or human
    # confirmation never propagates across a purely visual link, even indirectly.
    suggestions = []
    targets = {p["player_id"]: p for p in players if p["status"] == "confirmed"}
    for t, u, similarity in _visual_pairs(rows, samples, evidence, data.get("fps", 0),
                                          data.get("stride", 1), visual_trace):
        if evidence[t][2] == evidence[u][2] == "provisional":
            # Do not undo a physical split of the same original track.
            if ({span[0] for span in rows[t].get("raw_spans") or []}
                    & {span[0] for span in rows[u].get("raw_spans") or []}):
                continue
            assign([t, u], "appearance")
            continue
        unknown, known = (t, u) if evidence[t][2] == "provisional" else (u, t)
        pid, status = assigned.get(known, (None, None))
        if status != "confirmed" or not rows[unknown].get("side"):
            if visual_trace is not None:
                visual_trace[t, u] = "sin_confirmacion_o_lado"
            continue
        # Check the entire confirmed identity, not just the adjacent track.
        members = targets[pid]["track_ids"]
        if (_coexist([unknown, *members], samples)
                or any(rows[m].get(k) != rows[unknown].get(k)
                       for m in members for k in ("side", "team"))):
            if visual_trace is not None:
                visual_trace[t, u] = "otro_tramo_incompatible"
            continue
        suggestions.append(dict(provisional_track_id=unknown, confirmed_track_id=known,
                                candidate_player_id=pid, cosine=round(similarity, 6),
                                end_frame=samples[t][-1]["frame"], start_frame=samples[u][0]["frame"]))
    # Competing proposals to different segments of one player cancel each other.
    counts = Counter(s["candidate_player_id"] for s in suggestions)
    if visual_trace is not None:
        for link in suggestions:
            t, u = link["provisional_track_id"], link["confirmed_track_id"]
            if samples[t][0]["frame"] > samples[u][0]["frame"]:
                t, u = u, t
            visual_trace[t, u] = "propuesta" if counts[link["candidate_player_id"]] == 1 else "competencia"
    for t in sorted(rows):
        if t not in assigned:
            assign([t], evidence[t][2])
        pid, status = assigned[t]
        rows[t].update(player_id=pid, player_status=status)
        groups[t].update(player_id=pid)
    data["player_registry"] = dict(version=1, scope="current_video",
                                   players=sorted(players, key=lambda p: p["player_id"]),
                                   appearance_suggestions=[s for s in suggestions
                                                           if counts[s["candidate_player_id"]] == 1],
                                   unresolved_track_ids=sorted(unresolved))
    if "touches" in data or "touch_rallies" in data:
        # ID membership may have changed during an offline review.
        touches = data.get("touches") or []
        bind_touch_players(data, touches)
        by_rally = defaultdict(list)
        for touch in touches:
            by_rally[touch.get("rally_id")].append(touch)
        for rally in data.get("touch_rallies") or []:
            rally.update(touch_counts(by_rally[rally["id"]]))
        data.update(touch_counts(touches))
    return data["player_registry"]


def touch_counts(touches):
    """Keep identities and physical tracks in separate namespaces."""
    return {f"touches_by_{key}": dict(Counter(t[key + "_id"] for t in touches
                                             if t.get(key + "_id") is not None))
            for key in ("track", "player")}


def bind_touch_players(data, touches):
    """Resolve only confirmed identities with observed ball, body and track evidence."""
    rows = {r["id"]: r for r in data["tracks"]}
    registry = data.get("player_registry") or {}
    players = registry.get("players") or []
    membership = Counter(t for p in players for t in p["track_ids"])
    pid_counts = Counter(p["player_id"] for p in players)
    confirmed = {}
    for player in players:
        pid = player["player_id"]
        members = player["track_ids"]
        teams = {rows[t].get("team") for t in members if t in rows} - {None, ""}
        if (player["status"] != "confirmed" or not pid or pid_counts[pid] != 1
                or len(teams) > 1 or any(membership[t] != 1 for t in members)):
            continue
        for tid in members:
            row = rows.get(tid, {})
            ident = row.get("identity") or {}
            if (row.get("player_status") == "confirmed" and row.get("player_id") == pid
                    and player["scope"] and player["scope"] == _scope(row, ident)
                    and type(ident.get("number")) is int and ident["number"] == player["number"]
                    and not any(ident.get(k) for k in ("mixed_identities", "continuity_pending", "needs_review"))):
                confirmed[tid] = pid

    def candidate(t):
        # Reconsider only an identity hold. A rejected contact stays rejected.
        if (t.get("track_id") is None and t.get("attribution_withheld") == "unverified_identity"
                and t.get("gate_rejected_track_id") is None):
            return t.get("candidate_track_id")
        return t.get("track_id")

    # Index just the requested frames, not every observation of a long match.
    wanted = {(candidate(t), t["frame"]) for t in touches if candidate(t) is not None}
    observed = set()
    for group in data.get("track_samples") or []:
        tid = group["id"]
        if not confirmed.get(tid) or confirmed[tid] != group.get("player_id"):
            continue
        for sample in group["samples"]:
            key = tid, sample["frame"]
            if key in wanted and not sample.get("is_interpolated") and not sample.get("ambiguous"):
                observed.add(key)
    for t in touches:
        t["player_id"] = None
        tid = candidate(t)
        if tid is None:
            continue
        frame = t["frame"]
        if t.get("is_interpolated"):
            reason = "estimated_ball"
        elif t.get("gate_verdict") != "real":
            reason = "unverified_contact"
        elif tid not in confirmed:
            reason = "unverified_identity"
        elif ((tid, frame) not in observed
              or not any(lo <= frame <= hi for _, lo, hi in rows[tid].get("raw_spans", ()))):
            reason = "missing_player_segment"
        else:
            t.update(track_id=tid, player_id=confirmed[tid])
            if t.get("attribution_withheld") == "unverified_identity":
                t.pop("attribution_withheld")
                t.pop("candidate_track_id", None)
            continue
        t.update(candidate_track_id=tid, track_id=None, attribution_withheld=reason)
