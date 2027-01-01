"""Match-local player identities, rebuilt from observed tracks after OCR or review.

Only labels change. Do not interpolate, relabel a jersey or merge trajectories.
This module also runs in the offline review CLI without OpenCV or a cloud client.
"""
from bisect import bisect_left, bisect_right
from statistics import median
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


MAX_GAP_S = .25
MAX_ERROR_M = .35
WINDOW = 9

# Memoria de jugadoras tras ausencias prolongadas (> MAX_GAP_S: sustituciones,
# tiempos fuera, pausas largas sin dorsal visible). C-RADIOv4 comparte ~96% de
# energía entre compañeras por uniforme/luz; centrar contra la media del equipo
# (mismo alcance/lado/época) aísla rasgos individuales. Estricto solo-revisión:
# nunca confirma dorsales ni transfiere toques sin OCR o confirmación humana.
LONG_ABSENCE_MIN_GALLERY = 3
LONG_ABSENCE_MIN_RAW_COS = .92
LONG_ABSENCE_MIN_CENTERED_COS = .55
LONG_ABSENCE_MIN_MARGIN = .15


def _edge(samples, stride, reverse):
    """Keep the contiguous part nearest the gap, within a single measured fragment."""
    edge = []
    for s in (reversed(samples) if reverse else samples):
        if edge and ((s["frame"] - edge[-1]["frame"]) != (-stride if reverse else stride)
                     or s.get("fragment") != edge[-1].get("fragment")):
            break
        if (s.get("ambiguous") or s.get("is_interpolated")
                or any(s.get(k) is None or not isfinite(s[k]) for k in ("court_x", "court_y"))):
            if len(edge) < 5:
                return None, "sin_coordenadas"
            break
        edge.append(s)
    if len(edge) < 5:
        return None, "muestras_insuficientes" if len(samples) < 5 else "extremos_discontinuos"
    return edge, None


def _projection(edge, target):
    """Median velocity from the actual boundary to each neighbour, in m/frame."""
    times = [s["frame"] - edge[0]["frame"] for s in edge]
    dt = target["frame"] - edge[0]["frame"]
    axes = []
    for key in ("court_x", "court_y"):
        values = [s[key] for s in edge]
        # Keep the observed endpoint. Adjusting both position and speed
        # biases projections through a turn, especially over a short gap.
        velocity = median((v-values[0])/t for v, t in zip(values[1:], times[1:]))
        axes.append((values[0], velocity))
    predicted = tuple(x + v*dt for x, v in axes)
    fit = max(dist(_point(s), (x + v*t for x, v in axes)) for s, t in zip(edge, times))
    return dist(predicted, _point(target)), fit


def _point(s):
    return s["court_x"], s["court_y"]


def _motion_rejection(left, right, stride, fps, report=None):
    """A fit cannot override an impossible observed jump or extrapolate a long gap."""
    dt = right[0]["frame"] - left[-1]["frame"]
    if report is not None:
        report["cuadros"] = [left[-1]["frame"], right[0]["frame"]]
    if dt <= 0:
        return "intervalos_solapados"
    if dt > MAX_GAP_S*fps:
        return "hueco_largo"
    # Match the fit horizon to the gap without reaching past a local turn.
    width = max(5, min(WINDOW, 1 + int(dt//stride)))
    a, error = _edge(left[-width:], stride, True)
    if error:
        return error
    b, error = _edge(right[:width], stride, False)
    if error:
        return error
    distance = dist(_point(a[0]), _point(b[0]))
    if report is not None:
        report["metros"] = round(distance, 4)
    if distance > .15 + dt/fps*6:
        return "desplazamiento"
    forward, fit_a = _projection(a, b[0])
    backward, fit_b = _projection(b, a[0])
    errors = (forward, backward, fit_a, fit_b)
    if report is not None:
        report.update(error_ida_m=round(forward, 4), error_vuelta_m=round(backward, 4),
                      error_ajuste_m=round(max(fit_a, fit_b), 4), muestras=[len(a), len(b)])
    if not all(isfinite(v) and v <= MAX_ERROR_M for v in errors):
        return "proyeccion"
    return None


def _gap_pairs(samples, confirmed, provisional, starts, frames, fps, stride, trace):
    """Require one unique occupant of both ends of a single confirmed-track gap.

    Index both starts and ends. A competing trajectory at either boundary vetoes
    the proposal even if it has no descriptor. Never fill or interpolate samples.
    """
    ends = sorted((ss[-1]["frame"], t) for t, ss in samples.items() if ss)
    times = [f for f, _ in ends]
    limit = MAX_GAP_S*fps
    for host in sorted(confirmed):
        ss = samples[host]
        for i in range(1, len(ss)):
            last, first = ss[i-1]["frame"], ss[i]["frame"]
            if first-last < 6*stride:
                continue
            # Only the two short boundary windows have to be inspected.
            before = ss[max(0, i-WINDOW):i]
            after = ss[i:i+WINDOW]
            near_left = starts[bisect_right(frames, last):bisect_right(frames, last+limit)]
            near_right = ends[bisect_left(times, first-limit):bisect_left(times, first)]
            possible = {t for f, t in near_left if t in provisional and samples[t][-1]["frame"] < first}
            possible &= {t for f, t in near_right}
            if not possible:
                continue
            entry = {t: _motion_rejection(before, samples[t], stride, fps)
                     for f, t in near_left if f < first and t != host}
            exit_ = {t: _motion_rejection(samples[t], after, stride, fps)
                     for f, t in near_right if f > last and t != host}
            unique = (list(entry.values()).count(None) == list(exit_.values()).count(None) == 1)
            for t in sorted(possible):
                reason = entry[t] or exit_[t] or (None if unique else "rival")
                if reason is not None:
                    if trace is not None:
                        trace[host, t] = reason
                    continue
                yield host, t, (last, first)


def _visual_pairs(rows, samples, evidence, confirmed, fps, stride, trace=None):
    """Consider both temporal directions. A rival without a vector also vetoes."""
    if not isfinite(fps) or fps <= 0 or stride <= 0:
        return
    provisional = {t for t, (_, _, kind) in evidence.items() if kind == "provisional"}
    if not provisional or (trace is None and not any(rows[t].get("appearance_embedding") for t in provisional)):
        return
    starts = sorted((ss[0]["frame"], t) for t, ss in samples.items() if ss)
    frames = [f for f, _ in starts]
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for t, ss in samples.items():
        if not ss:
            continue
        end = ss[-1]["frame"]
        for _, u in starts[bisect_right(frames, end):bisect_right(frames, end+MAX_GAP_S*fps)]:
            if t not in provisional and u not in provisional:
                continue
            reason = _motion_rejection(ss, samples[u], stride, fps)
            if reason is None:
                outgoing[t].append(u)
                incoming[u].append(t)
            elif trace is not None:
                trace[t, u] = reason

    # A nested candidate consumes both temporal ends. It cannot also extend
    # another track, join two anonymous tracks, or compete with a second host.
    gaps = list(_gap_pairs(samples, confirmed, provisional, starts, frames, fps, stride, trace))
    busy = Counter(i for t, u, _ in gaps for i in (t, u))
    pairs = [(t, u, None) for t, options in outgoing.items() for u in options]
    for t, u, gap in sorted(pairs + gaps):
        if gap is not None:
            contested = (busy[t] != 1 or busy[u] != 1 or incoming[t] or incoming[u]
                         or outgoing[t] or outgoing[u])
        else:
            contested = len(outgoing[t]) != 1 or incoming[u] != [t] or busy[t] or busy[u]
        if contested:
            reason = "rival"
        elif evidence[t][0] != evidence[u][0]:
            reason = "ambito"
        elif any(rows[t].get(k) != rows[u].get(k) for k in ("side", "team")):
            reason = "lado_o_equipo"
        elif incoming[t] or outgoing[u]:
            reason = "cadena"
        else:
            left, right = (_unit(rows[i].get("appearance_embedding")) for i in (t, u))
            if not left or len(left) != len(right):
                reason = "vector_invalido"
            else:
                cosine = fsum(a*b for a, b in zip(left, right))
                if cosine >= .95:
                    yield t, u, cosine, gap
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


def _min_frame_separation(u_samples, p_frames_sorted):
    """Smallest |f_u - f_p| across all frames of `u` and sorted confirmed frames."""
    if not u_samples or not p_frames_sorted:
        return None
    best = None
    n = len(p_frames_sorted)
    for s in u_samples:
        f = s["frame"]
        pos = bisect_left(p_frames_sorted, f)
        if pos < n:
            d = abs(p_frames_sorted[pos] - f)
            if best is None or d < best:
                best = d
        if pos > 0:
            d = abs(f - p_frames_sorted[pos - 1])
            if best is None or d < best:
                best = d
        if best == 0:
            return 0
    return best


def _long_absence_suggestions(rows, samples, evidence, targets, assigned,
                              short_suggested_tracks, fps):
    """Team-mean-centered C-RADIOv4 memory proposals for absences > MAX_GAP_S.

    Produces strictly review-only candidates (never changes player_status,
    never assigns jersey numbers, never transfers touches).
    """
    if not isfinite(fps) or fps <= 0:
        return []
    min_gap_frames_exclusive = MAX_GAP_S * fps

    # 1. Build deterministic per-(scope, side, team) confirmed galleries.
    by_group = defaultdict(list)
    for pid in sorted(targets):
        player = targets[pid]
        scope = player.get("scope")
        members = player.get("track_ids") or []
        if not scope or not members:
            continue
        sides = {rows[m].get("side") for m in members}
        teams = {rows[m].get("team") for m in members}
        if len(sides) != 1 or len(teams) != 1:
            continue
        side = next(iter(sides))
        team = next(iter(teams))
        if not side:
            continue
        vecs = [_unit(rows[m].get("appearance_embedding")) for m in members]
        vecs = [v for v in vecs if v]
        if not vecs:
            continue
        dim = len(vecs[0])
        if any(len(v) != dim for v in vecs):
            continue
        proto = _unit([fsum(v[j] for v in vecs) / len(vecs) for j in range(dim)])
        if not proto:
            continue
        p_frames = sorted(s["frame"] for m in members for s in samples[m])
        raw_origins = {span[0] for m in members for span in rows[m].get("raw_spans") or []}
        by_group[(scope, side, team, dim)].append((pid, members, proto, p_frames, raw_origins))

    # 2. Compute team/scope mean and centered residual unit vectors.
    galleries = {}
    for gkey, entries in by_group.items():
        if len(entries) < LONG_ABSENCE_MIN_GALLERY:
            continue
        dim = gkey[3]
        entries.sort(key=lambda item: item[0])
        mu = tuple(fsum(item[2][j] for item in entries) / len(entries) for j in range(dim))
        centered = []
        for pid, members, proto, p_frames, raw_origins in entries:
            res = _unit([proto[j] - mu[j] for j in range(dim)])
            if res:
                centered.append((pid, members, proto, res, p_frames, raw_origins))
        if len(centered) >= LONG_ABSENCE_MIN_GALLERY:
            galleries[gkey] = (mu, centered)

    if not galleries:
        return []

    # 3. Evaluate remaining provisional tracks against their exact (scope, side, team) gallery.
    raw_proposals = []
    for u in sorted(rows):
        scope, _, kind = evidence[u]
        if kind != "provisional" or u in assigned or u in short_suggested_tracks:
            continue
        side = rows[u].get("side")
        team = rows[u].get("team")
        if not scope or not side:
            continue
        emb = _unit(rows[u].get("appearance_embedding"))
        if not emb:
            continue
        gkey = (scope, side, team, len(emb))
        gal = galleries.get(gkey)
        if gal is None:
            continue
        mu, centered = gal
        res_u = _unit([emb[j] - mu[j] for j in range(len(emb))])
        if not res_u:
            continue

        scored = []
        for pid, members, proto, res_p, p_frames, raw_origins in centered:
            c_cos = fsum(a * b for a, b in zip(res_u, res_p))
            r_cos = fsum(a * b for a, b in zip(emb, proto))
            scored.append((c_cos, r_cos, pid, members, p_frames, raw_origins))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        if len(scored) < 2:
            continue

        top_c, top_r, top_pid, top_members, top_frames, top_raw = scored[0]
        second_c = scored[1][0]
        margin = top_c - second_c
        if (top_r < LONG_ABSENCE_MIN_RAW_COS
                or top_c < LONG_ABSENCE_MIN_CENTERED_COS
                or margin < LONG_ABSENCE_MIN_MARGIN):
            continue

        # Never bypass coexistence, shared physical-split origin, or short-gap motion physics.
        if _coexist([u, *top_members], samples):
            continue
        u_raw = {span[0] for span in rows[u].get("raw_spans") or []}
        if top_raw and u_raw and (top_raw & u_raw):
            continue
        gap_frames = _min_frame_separation(samples[u], top_frames)
        if gap_frames is None or gap_frames <= min_gap_frames_exclusive:
            continue

        raw_proposals.append(dict(
            provisional_track_id=u,
            candidate_player_id=top_pid,
            confirmed_track_ids=list(top_members),
            raw_cosine=round(top_r, 6),
            centered_cosine=round(top_c, 6),
            second_centered_cosine=round(second_c, 6),
            margin=round(margin, 6),
            gallery_size=len(centered),
            gap_frames=int(gap_frames),
            gap_seconds=round(gap_frames / fps, 3),
            method="team_centered_radio_v1",
            review_required=True,
        ))

    # 4. Cancel simultaneous (coexisting) provisional tracks competing for the same player.
    by_pid = defaultdict(list)
    for prop in raw_proposals:
        by_pid[prop["candidate_player_id"]].append(prop["provisional_track_id"])
    conflicting = set()
    for pid, tids in by_pid.items():
        if len(tids) > 1:
            for i in range(len(tids)):
                for j in range(i + 1, len(tids)):
                    if _coexist([tids[i], tids[j]], samples):
                        conflicting.add((pid, tids[i]))
                        conflicting.add((pid, tids[j]))
    return [
        prop for prop in raw_proposals
        if (prop["candidate_player_id"], prop["provisional_track_id"]) not in conflicting
    ]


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
    # disensos parciales de ese mismo dígito (#6) en per_image, SALVO cuando
    # el track de #16 tiene >=2 lecturas limpias de 16 y COEXISTE físicamente
    # en los mismos cuadros con #6 (prueba física de que son dos jugadoras distintas).
    active_by_scope = defaultdict(set)
    for (scope, number), members in buckets.items():
        if len(members) == 1 or not _coexist(members, samples):
            active_by_scope[scope].add(number)
    for key in list(buckets):
        scope, number = key
        kept_members = []
        for t in buckets[key]:
            ident = rows[t].get("identity") or {}
            colliding = (
                (_dissenting_partial_digits(rows[t], number) & active_by_scope[scope])
                if (evidence[t][2] == "ocr" and ident.get("partial_digit_exception") is True)
                else set()
            )
            if colliding:
                clean_votes = sum(
                    1 for e in (ident.get("per_image") or ())
                    if isinstance(e, dict) and e.get("legible") is True
                    and type(e.get("reading")) is int and e.get("reading") == number
                )
                wide_clean_votes = sum(
                    1 for e in (ident.get("per_image") or ())
                    if isinstance(e, dict) and e.get("legible") is True
                    and e.get("variant") == "wide"
                    and type(e.get("reading")) is int and e.get("reading") == number
                )
                dissent_frames = [
                    int(e["frame"]) for e in (ident.get("per_image") or ())
                    if isinstance(e, dict) and e.get("legible") is True
                    and e.get("frame") is not None
                    and e.get("reading") in colliding
                ]
                unresolved_col = []
                for col_num in colliding:
                    col_members = buckets.get((scope, col_num), ())
                    col_frames = {s["frame"] for m in col_members for s in samples[m]}
                    coexists_at_dissent = (
                        bool(dissent_frames)
                        and all(df in col_frames for df in dissent_frames)
                    )
                    if not (
                        clean_votes >= 6
                        and wide_clean_votes >= 2
                        and _coexist([t, *col_members], samples)
                        and coexists_at_dissent
                    ):
                        unresolved_col.append(col_num)
                if unresolved_col:
                    evidence[t] = (scope, None, "review")
                    continue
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
    confirmed = {t for p in targets.values() for t in p["track_ids"]}
    for t, u, similarity, gap in _visual_pairs(rows, samples, evidence, confirmed, data.get("fps", 0),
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
        if gap is not None:
            # Never reverse a physical split of one raw track through a visual link.
            raw = {span[0] for m in members for span in rows[m].get("raw_spans") or []}
            if raw.intersection(span[0] for span in rows[unknown].get("raw_spans") or []):
                if visual_trace is not None:
                    visual_trace[t, u] = "origen_compartido"
                continue
        link = dict(provisional_track_id=unknown, confirmed_track_id=known,
                    candidate_player_id=pid, cosine=round(similarity, 6),
                    end_frame=gap[0] if gap else samples[t][-1]["frame"],
                    start_frame=samples[u][0]["frame"])
        if gap is not None:
            link.update(return_end_frame=samples[u][-1]["frame"], return_start_frame=gap[1])
        suggestions.append(link)
    # Competing proposals to different segments of one player cancel each other.
    counts = Counter(s["candidate_player_id"] for s in suggestions)
    if visual_trace is not None:
        for link in suggestions:
            t, u = link["provisional_track_id"], link["confirmed_track_id"]
            if samples[t][0]["frame"] > samples[u][0]["frame"]:
                t, u = u, t
            visual_trace[t, u] = "propuesta" if counts[link["candidate_player_id"]] == 1 else "competencia"
    accepted_short = [s for s in suggestions if counts[s["candidate_player_id"]] == 1]
    short_suggested_tracks = {s["provisional_track_id"] for s in accepted_short}
    long_suggestions = _long_absence_suggestions(
        rows, samples, evidence, targets, assigned,
        short_suggested_tracks, data.get("fps", 0),
    )
    for t in sorted(rows):
        if t not in assigned:
            assign([t], evidence[t][2])
        pid, status = assigned[t]
        rows[t].update(player_id=pid, player_status=status)
        groups[t].update(player_id=pid)
    data["player_registry"] = dict(version=1, scope="current_video",
                                   players=sorted(players, key=lambda p: p["player_id"]),
                                   appearance_suggestions=accepted_short,
                                   long_absence_suggestions=long_suggestions,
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
