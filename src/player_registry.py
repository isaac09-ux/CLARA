"""Match-local player identities, rebuilt from observed tracks after OCR or review.

Only labels change. Do not interpolate, relabel a jersey or merge trajectories.
This module also runs in the offline review CLI without OpenCV or a cloud client.
"""
from bisect import bisect_right
from collections import defaultdict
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
    if len(exact) < 2 or any(v.get("reading") != number for v in votes):
        return scope, None, "review"
    return scope, number, "ocr"


def _unit(values):
    if not values:
        return ()
    norm = hypot(*values)
    return tuple(v/norm for v in values) if norm > 0 and isfinite(norm) else ()


def _motion(left, right, stride, fps):
    """Check both velocity projections in calibrated court metres across a short gap."""
    a, b = left[-5:], right[:5]
    if len(a) < 5 or len(b) < 5:
        return False
    for part in (a, b):
        if any(t["frame"]-s["frame"] != stride or s.get("fragment") != t.get("fragment")
               for s, t in zip(part, part[1:])):
            return False
        if any(s.get(k) is None or not isfinite(s[k]) for s in part for k in ("court_x", "court_y")):
            return False

    def point(s):
        return s["court_x"], s["court_y"]

    def residual(start, end, target):
        dt = (target["frame"]-end["frame"])/(end["frame"]-start["frame"])
        predicted = [x + (x-y)*dt for x, y in zip(point(end), point(start))]
        return dist(predicted, point(target))

    seconds = (b[0]["frame"]-a[-1]["frame"])/fps
    return (dist(point(a[-1]), point(b[0])) <= .15 + seconds*6
            and max(residual(a[0], a[-1], b[0]), residual(b[-1], b[0], a[-1])) <= .35)


def _anonymous_pairs(rows, samples, evidence, fps, stride):
    """Only mutually unique matches. Even a rival with no embedding can veto one."""
    if fps <= 0 or stride <= 0:
        return
    vectors = {t: _unit(r.get("appearance_embedding")) for t, r in rows.items()
               if evidence[t][2] == "provisional"}
    if not any(vectors.values()):
        return
    starts = sorted((ss[0]["frame"], t) for t, ss in samples.items() if ss)
    frames = [f for f, _ in starts]
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for t, ss in samples.items():
        if not ss:
            continue
        end = ss[-1]["frame"]
        for _, u in starts[bisect_right(frames, end):bisect_right(frames, end+.25*fps)]:
            if t not in vectors and u not in vectors:
                continue
            if _motion(ss, samples[u], stride, fps):
                outgoing[t].append(u)
                incoming[u].append(t)
    for t, options in sorted(outgoing.items()):
        if len(options) != 1 or not vectors.get(t):
            continue
        u = options[0]
        if (incoming[u] != [t] or len(vectors.get(u, ())) != len(vectors[t])
                or evidence[t][0] != evidence[u][0]):
            continue
        # No transitive appearance chains, even if each local pair looks plausible.
        if incoming[t] or outgoing[u]:
            continue
        cosine = fsum(a*b for a, b in zip(vectors[t], vectors[u]))
        if cosine >= .95:
            yield t, u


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


def rebuild(data):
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
    for (_, number), members in sorted(buckets.items()):
        members.sort(key=lambda t: (samples[t][0]["frame"], t))
        # Quarantine the entire key, including any later would-be bridge.
        if len(members) > 1 and _coexist(members, samples):
            for t in members:
                assign([t], "conflict")
        else:
            assign(members, "confirmed", number)
    for t, u in _anonymous_pairs(rows, samples, evidence, data.get("fps", 0), data.get("stride", 1)):
        assign([t, u], "appearance")
    for t in sorted(rows):
        if t not in assigned:
            assign([t], evidence[t][2])
        pid, status = assigned[t]
        rows[t].update(player_id=pid, player_status=status)
        groups[t].update(player_id=pid)
    data["player_registry"] = dict(version=1, scope="current_video",
                                   players=sorted(players, key=lambda p: p["player_id"]),
                                   unresolved_track_ids=sorted(unresolved))
    return data["player_registry"]
