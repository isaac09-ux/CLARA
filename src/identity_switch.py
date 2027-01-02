"""Localize possible identity changes after inference.

Only a physical boundary can split a track. OCR frames bracket the search and
never define the cut by themselves. The same functions work on archived data.
"""
from itertools import groupby
from math import dist, isfinite
from operator import itemgetter
from statistics import median

from fragment_review import readings

SHIRT_DELTA = 65.


def _partial(a, b):
    small, big = sorted((a, b))
    return small < 10 <= big and str(small) in str(big)


def _candidate_transitions(samples, identity):
    """Return 1 or more bracketed identity transitions (supports 2 or 3+ players)."""
    votes = readings(identity.get("per_image") or ())
    if len(votes) < 3 or len({f for f, _ in votes}) != len(votes):
        return []
    frames = {s["frame"] for s in samples}
    if not all(f in frames for f, _ in votes):
        return []
    mixed = identity.get("mixed_identities")
    # A join between two different fragments can be undone even if the
    # incoming player has only one vote. Never award a number from it.
    seams = []
    if mixed:
        for prev, curr in zip(samples, samples[1:]):
            if prev["_fragment"] == curr["_fragment"]:
                continue
            cut = curr["frame"]
            left = [(f, n) for f, n in votes if f < cut]
            right = [(f, n) for f, n in votes if f >= cut]
            a, b = {n for _, n in left}, {n for _, n in right}
            if a and b and a.isdisjoint(b) and any(not _partial(i, j) for i in a for j in b):
                seams.append(dict(start=left[-1][0], end=right[0][0], cut=cut, reason="fragment"))
        if len(seams) == 1:
            return seams
    groups = [(n, list(g)) for n, g in groupby(votes, key=lambda v: v[1])]
    if len(groups) < 2:
        return []
    if len(groups) == 2:
        if min(len(g) for _, g in groups) < 2:
            return []
        (a, left), (b, right) = groups
        if _partial(a, b) and not mixed:
            return []
        lo, hi = left[-1][0], right[0][0]
        return [dict(start=lo, end=hi, cut=None, reason="unresolved")]

    # Multi-switch (3+ player runs such as A -> B -> C or A -> B -> A):
    # retain every run with >= 2 readings AND any non-partial distinct middle
    # run with >= 1 reading when `mixed` is flagged and flanked by supported runs
    # (prevents A(2) -> B(1) -> A(2) from collapsing to a == b and losing both cuts).
    transitions = []
    supported = []
    for idx_g, (n, g) in enumerate(groups):
        if len(g) >= 2:
            supported.append((n, g))
        elif mixed and 0 < idx_g < len(groups) - 1:
            prev_n, prev_g = groups[idx_g - 1]
            next_n, next_g = groups[idx_g + 1]
            if (len(prev_g) >= 2 and len(next_g) >= 2
                    and n != prev_n and n != next_n
                    and not _partial(n, prev_n) and not _partial(n, next_n)):
                supported.append((n, g))
    for (a, left), (b, right) in zip(supported, supported[1:]):
        if a == b or (_partial(a, b) and not mixed):
            continue
        lo, hi = left[-1][0], right[0][0]
        local_seams = [
            curr["frame"]
            for prev, curr in zip(samples, samples[1:])
            if lo <= prev["frame"] < curr["frame"] <= hi
            and prev["_fragment"] != curr["_fragment"]
        ]
        if mixed and len(local_seams) == 1:
            transitions.append(dict(start=lo, end=hi, cut=local_seams[0], reason="fragment"))
        else:
            transitions.append(dict(start=lo, end=hi, cut=None, reason="unresolved"))
    return transitions


def _candidate(samples, identity):
    transitions = _candidate_transitions(samples, identity)
    return transitions[0] if len(transitions) == 1 else None


def torso_center(sample):
    """Center of reliable shoulders and hips, never inferred from the box."""
    if "_torso_xy" in sample:  # Offline numeric replay.
        return sample["_torso_xy"]
    pose = sample.get("pose") or {}
    pts = pose.get("kp")
    conf = pose.get("sc")
    x1, y1, x2, y2 = sample["bbox"]
    if pts is not None and conf is not None and len(pts) >= 13 and len(conf) >= 13:
        ids = (5, 6, 11, 12)
        if all(conf[i] >= .5 and x1 <= pts[i][0] <= x2 and y1 <= pts[i][1] <= y2 for i in ids):
            return tuple(sum(pts[i][d] for i in ids)/4 for d in (0, 1))
    return None


def _torso(frame, sample):
    """Central shirt patch. Prefer shoulders/hips over the whole box."""
    x1, y1, x2, y2 = sample["bbox"]
    w, h = x2 - x1, y2 - y1
    cx, cy = torso_center(sample) or ((x1+x2)/2, y1+.36*h)
    roi = frame[max(0, int(cy-.09*h)):int(cy+.09*h),
                max(0, int(cx-.15*w)):int(cx+.15*w)]
    if min(roi.shape[:2]) < 5:
        return None
    import cv2
    return cv2.mean(roi)[:3]


def _foot_profile(frame, sample):
    """Hue fractions at the bottom of a box and in the adjacent background."""
    import numpy as np
    x, y, r, b = map(int, sample["bbox"])
    pad, h = (r-x)//2, round(.10*(b-y))
    if pad < 8 or h < 6 or x < pad or r+pad > frame.shape[1] or b > frame.shape[0] or b < h:
        return None
    band = frame[b-h:b]

    def hues(patch):
        blue, green, red = patch.reshape(-1, 3).astype(float).T
        chroma = np.maximum.reduce([blue, green, red]) - np.minimum.reduce([blue, green, red])
        angles = np.arctan2(blue-green, red-green)
        counts = np.histogram(angles[chroma >= 30], bins=24, range=(-np.pi, np.pi))[0]
        return (counts + np.roll(counts, -1)) / len(blue)

    inside = hues(band[:, x:r])
    surround = hues(np.concatenate((band[:, x-pad:x], band[:, r:r+pad]), axis=1))
    return [inside.tolist(), surround.tolist()]


def _colors(video, windows):
    """One decoder, only for bounded conflicts. Reject misaligned seeks."""
    import cv2
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            return
        # A concurrent pair needs two measurements of the same frames.
        # Seek and decode only once for both boxes.
        by_interval = itemgetter(0, 1)
        for (lo, hi), group in groupby(sorted(windows, key=by_interval), key=by_interval):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, lo):
                continue
            if abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - lo) > .1:
                continue
            work = {}
            tasks = list(group)
            for _, _, samples, colors, measure in tasks:
                for s in samples:
                    if lo <= s["frame"] <= hi and s.get("bbox"):
                        work.setdefault(s["frame"], []).append((s, colors, measure))
            for f in range(lo, hi+1):
                if not capture.grab():
                    for _, _, _, colors, _ in tasks:
                        colors.clear()
                    break
                if f in work:
                    ok, frame = capture.retrieve()
                    if ok:
                        for sample, colors, measure in work[f]:
                            colors[f] = measure(frame, sample)
    finally:
        capture.release()


def _center(points):
    return tuple(map(median, zip(*points)))


def _jump(points, n):
    """Require an abrupt step that persists on the far side of the boundary."""
    if not all(points):
        return 0.
    jump = dist(points[n-1], points[n])
    steps = [dist(a, b) for a, b in zip(points, points[1:])]
    if jump <= 4*max(1., median(steps)):
        return 0.
    left, right = _center(points[:n]), _center(points[n:])
    if dist(left, right) < .6*jump or dist(points[0], points[-1]) < .6*jump:
        return 0.
    # A transient excursion can coincide with a gradual drift. Check that
    # both samples at the boundary belong to their respective groups.
    if dist(left, points[n-1]) > .5*jump or dist(right, points[n]) > .5*jump:
        return 0.
    return jump


def _motion(window, n):
    boxes = [s.get("bbox") for s in window]
    if not all(boxes):
        return 0., ""
    height = max(1., median(b[3]-b[1] for b in boxes))
    feet = [((x1+x2)/2, y2) for x1, y1, x2, y2 in boxes]
    jump = _jump(feet, n)
    if jump >= .28*height:
        return jump/(.28*height), "motion"
    # Smaller jumps require independent support from the pose, moving
    # in the same direction at the very same frame.
    if jump >= .12*height:
        torso = [torso_center(s) for s in window]
        shift = _jump(torso, n)
        if shift >= .12*height:
            dot = sum((feet[n][d]-feet[n-1][d])*(torso[n][d]-torso[n-1][d]) for d in (0, 1))
            if dot >= .8*jump*shift:
                return min(jump, shift)/(.12*height), "pose_motion"
    return 0., ""


def _shirt(window, n, colors):
    rgb = [colors.get(s["frame"]) for s in window]
    # Both observations bracketing the proposed cut must be usable.
    # Allow at most one bad peripheral crop in a ten-sample window.
    if not rgb[n-1] or not rgb[n]:
        return 0.
    left, right = [v for v in rgb[:n] if v], [v for v in rgb[n:] if v]
    required = 2*n - int(n >= 5)
    if len(left)+len(right) < required:
        return 0.
    a, b = _center(left), _center(right)
    delta = dist(a, b)
    if (delta > SHIRT_DELTA and dist(rgb[n-1], rgb[n]) > .5*delta
            and dist(rgb[n-1], a) < .48*delta and dist(rgb[n], b) < .48*delta
            and sum(dist(v, a) < .48*delta for v in left)
            + sum(dist(v, b) < .48*delta for v in right) >= required):
        return delta/SHIRT_DELTA
    return 0.


def _review_gap(samples, event, fps, stride, colors):
    """Select observed frames for inspection, never a split or a new OCR bound."""
    if not colors:
        return None
    evidence = None
    for i in range(3, len(samples)-2):
        a, b = samples[i-1]["frame"], samples[i]["frame"]
        if (not event["start"] <= a < b <= event["end"]
                or b-a < 2*stride or b-a-stride < max(1, round(.08*fps))):
            continue
        window = samples[i-3:i+3]
        if any(s["_fragment"] != window[0]["_fragment"] for s in window):
            continue
        before, after = [s["frame"] for s in window[:3]], [s["frame"] for s in window[3:]]
        if max(a-before[0], after[-1]-b) > max(2*stride, round(.1*fps)):
            continue
        left, right = [colors.get(f) for f in before], [colors.get(f) for f in after]
        if not all(left+right):
            continue
        # Require two compact, separated groups. A single anomalous crop or
        # a gradual drift across a missing block is not a precise timestamp.
        x, y = _center(left), _center(right)
        delta = dist(x, y)
        spread = max([dist(x, v) for v in left] + [dist(y, v) for v in right])
        if delta <= 3*max(1., spread):
            continue
        if evidence is not None:
            return None  # No unique gap to prioritize.
        evidence = dict(before=before, after=after, missing=[a+1, b-1],
                        median_bgr_distance=round(delta, 2))
    return evidence


def _locate(samples, event, fps, stride, colors):
    # Compare observed shirts across a short occlusion. Never treat the
    # movement accumulated while invisible as a one-frame displacement.
    n = max(3, round(.08 * fps / stride))
    lo, hi = event["start"], event["end"]
    peaks = []
    for i in range(n, len(samples)-n+1):
        prev, curr = samples[i-1], samples[i]
        f = curr["frame"]
        if prev["frame"] < lo or f > hi:
            continue
        if prev["_fragment"] != curr["_fragment"]:
            continue
        window = samples[i-n:i+n]
        if any(s["_fragment"] != curr["_fragment"] for s in window):
            continue
        holes = [b["frame"]-a["frame"]-stride for a, b in zip(window, window[1:])]
        # Bound the missing time and require at least one adjacent pair at
        # the boundary. Sparse observations away from it may support color.
        if min(holes) < 0 or sum(holes) > fps or all(holes[n-2:n+1]):
            continue
        score, reason = _motion(window, n) if not any(holes) else (0., "")
        shirt = _shirt(window, n, colors)
        if shirt >= 1.:
            score, reason = max(score, shirt), "shirt"
        if score >= 1.:
            peaks.append((score, f, reason))
    # Missing frames alone are not evidence for a particular cut.
    peaks.sort(reverse=True)
    if peaks and (len(peaks) == 1 or peaks[0][0] > 1.5*peaks[1][0]):
        event.update(cut=peaks[0][1], reason=peaks[0][2])
    elif not peaks:
        evidence = _review_gap(samples, event, fps, stride, colors)
        if evidence is not None:
            event["review_gap"] = evidence


def _continuation_metrics(left, right, stride):
    """Check spatial overlap and two independent short motion predictions."""
    for part in (left, right):
        if (len(part) < 5 or not all(s.get("bbox") for s in part)
                or any(b["frame"]-a["frame"] != stride or b["_fragment"] != a["_fragment"]
                       for a, b in zip(part, part[1:]))):
            return None
    a, b = left[-1]["bbox"], right[0]["bbox"]
    overlap = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = sum((x2-x1)*(y2-y1) for x1, y1, x2, y2 in (a, b))-overlap
    if union <= 0 or overlap/union < .7:
        return None
    points = [[torso_center(s) for s in part] for part in (left, right)]
    if not all(points[0]+points[1]):
        return None
    dt = (right[0]["frame"]-left[-1]["frame"])/stride
    displacement = [v-u for u, v in zip(points[0][-1], points[1][0])]
    errors = []
    for part in points:
        step = _center([(v[0]-u[0], v[1]-u[1]) for u, v in zip(part, part[1:])])
        errors.append(dist(displacement, [dt*d for d in step]))
    if max(errors) > .05*min(a[3]-a[1], b[3]-b[1]):
        return None
    return dict(iou=round(overlap/union, 3), forward_px=round(errors[0], 2), backward_px=round(errors[1], 2))


def _possible_source(tid, hint, tracks, identities, fps, stride, *, upper_frame=None):
    """Collect corroboration without assigning a number or joining two tracks."""
    last, first = hint["before"][-1], hint["after"][0]
    incoming = [
        (f, n) for f, n in readings(identities[tid].get("per_image") or ())
        if f >= first and (upper_frame is None or f <= upper_frame)
    ]
    if len(incoming) < 2 or len({n for _, n in incoming}) != 1:
        return None
    right = [s for s in tracks[tid] if first <= s["frame"] <= first+4*stride]
    match = None
    for other, samples in tracks.items():
        if other == tid or not samples:
            continue
        end = samples[-1]["frame"]
        if not last < end < first or first-end > max(stride, round(.1*fps)):
            continue
        if not any(s["frame"] == last for s in samples):
            continue  # Require evidence that both tracks existed before the gap.
        metrics = _continuation_metrics(samples[-5:], right, stride)
        if not metrics:
            continue
        if match is not None:
            return None  # Even an unnumbered geometric rival makes the link ambiguous.
        match = dict(track=other, end=end, resume=first, **metrics)
    if match:
        source = identities.get(match["track"]) or {}
        votes = readings(source.get("per_image") or ())
        frames = {s["frame"] for s in tracks[match["track"]]}
        if (not source.get("mixed_identities") and len(votes) >= 2
                and all(f in frames and n == incoming[0][1] for f, n in votes)):
            return dict(match, reading=incoming[0][1], votes=len(votes))
    return None


def _bracketed_gap(samples, event, fps, stride):
    """Two nearby, repeated OCR groups enclosing one observed discontinuity.

    _candidate already required two consistent readings per number. Use this
    only after _review_gap isolated a stable color step. Require continuous
    observations up to both OCR anchors and separate calibrated positions.
    A cut only creates two review items. It never confirms either number.
    """
    hint = event["review_gap"]
    before, after = hint["before"], hint["after"]
    last, first = before[-1], after[0]
    lo, hi = event["start"], event["end"]
    if (not 0 <= last-lo <= .25*fps or not 0 <= hi-first <= .25*fps
            or first-last-stride <= (last-lo)+(hi-first)):
        return False
    window = [s for s in samples if lo <= s["frame"] <= hi]
    if (not window or window[0]["frame"] != lo or window[-1]["frame"] != hi
            or len({s["_fragment"] for s in window}) != 1
            or any(b["frame"]-a["frame"] != stride and (a["frame"], b["frame"]) != (last, first)
                   for a, b in zip(window, window[1:]))):
        return False
    xy = {s["frame"]: (s.get("court_x"), s.get("court_y")) for s in window}
    if any(f not in xy or any(v is None or not isfinite(v) for v in xy[f]) for f in before+after):
        return False
    # Separation must persist for all three frames on both sides. A single
    # displaced foot point or an uncalibrated pixel jump is insufficient.
    return all(dist(xy[a], xy[b]) > .35 for a in before for b in after)


def _corroborate_return(tid, event, tracks, identities, fps, stride, *, upper_frame=None):
    """Split at the first observed return only with independent support.

    A color gap alone remains a hint. Require a direct reading, a second
    corroborating track, or a unique break bracketed in time and space.
    """
    hint = event["review_gap"]
    source = _possible_source(
        tid, hint, tracks, identities, fps, stride, upper_frame=upper_frame
    )
    if source:
        hint["possible_source"] = source
    last, first = hint["before"][-1], hint["after"][0]
    if (not identities[tid].get("mixed_identities") or first-last-stride > fps
            or hint["median_bgr_distance"] < SHIRT_DELTA/2):
        return
    votes = dict(readings(identities[tid].get("per_image") or ()))
    if _partial(votes[event["start"]], votes[event["end"]]):
        return
    if first == event["end"]:
        reason = "return_reading"
    elif source:
        other = source["track"]
        # The incoming player must already be tracked alongside the old
        # reading and have a matching number observed during the absence.
        if not any(s["frame"] == event["start"] for s in tracks[other]):
            return
        if not any(last < f < first for f, _ in readings(identities[other]["per_image"])):
            return
        reason = "return_track"
    elif _bracketed_gap(tracks[tid], event, fps, stride):
        reason = "return_bracketed"
    else:
        return
    event.update(cut=first, reason=reason, reappearance=event.pop("review_gap"))


def _partial_return(tid, tracks, identities, fps, stride):
    """Look for a single possible predecessor of a partial reading after a long gap."""
    votes = readings(identities[tid].get("per_image") or ())
    if len(votes) != 1 or votes[0][1] >= 10:
        return None
    first, digit = votes[0]
    samples = tracks[tid]
    i = next((j for j, s in enumerate(samples) if s["frame"] == first), -1)
    if i < 5 or i+5 > len(samples):
        return None
    before, after = samples[i-5:i], samples[i:i+5]
    last = before[-1]["frame"]
    if not .5*fps <= first-last-stride <= fps or before[-1]["_fragment"] != after[0]["_fragment"]:
        return None

    def continuous(part):
        return (len(part) == 5 and all(s.get("bbox") and torso_center(s) for s in part)
                and all(b["frame"]-a["frame"] == stride and a["_fragment"] == b["_fragment"]
                        for a, b in zip(part, part[1:])))

    if not continuous(before) or not continuous(after):
        return None
    lookup = {s["frame"]: s for s in samples[:i]}
    possible = None
    for other, ss in tracks.items():
        if not ss or other == tid or not first-2*fps <= ss[-1]["frame"] < before[0]["frame"]:
            continue
        source = ss[-5:]
        if not continuous(source) or not all(s["frame"] in lookup for s in source):
            continue
        concurrent = [lookup[s["frame"]] for s in source]
        if not continuous(concurrent) or concurrent[-1]["_fragment"] != before[0]["_fragment"]:
            continue
        # The two tracks must be distinct at the same time, before either disappears.
        if any(max(s["bbox"][0], t["bbox"][0]) < min(s["bbox"][2], t["bbox"][2])
               for s, t in zip(source, concurrent)):
            continue
        a, b = source[-1], after[0]
        heights = [s["bbox"][3]-s["bbox"][1] for s in (a, b)]
        if (min(heights) < .8*max(heights)
                or dist(torso_center(a), torso_center(b)) > .5*min(heights)):
            continue
        if possible is not None:
            return None
        possible = other, source, concurrent, before, after
    if possible:
        other = possible[0]
        ident = identities.get(other) or {}
        support = readings(ident.get("per_image") or ())
        times = {s["frame"] for s in tracks[other]}
        if (not ident.get("mixed_identities") and len(support) >= 2
                and len({v for _, v in support}) == 1
                and all(f in times and _partial(digit, n) for f, n in support)):
            return possible
    return None


def _foot_event(tid, candidate, profiles):
    """Require the same distinctive color in both positive groups and neither control."""
    other, source, concurrent, before, after = candidate
    groups = [[profiles.get(k, {}).get(s["frame"]) for s in part]
              for k, part in ((other, source), (tid, after), (tid, concurrent), (tid, before))]
    if not all(v and len(v) == 2 and all(len(band) == 24 for band in v) for group in groups for v in group):
        return None
    positive, negative = groups[0]+groups[1], groups[2]+groups[3]
    # Background can disqualify a match. Only pixels inside the earlier
    # player's box can show that she was already wearing the same color.
    if not any(all(.12 <= box[j] <= 1. and 0 <= bg[j] <= .05 for box, bg in positive)
               and all(0 <= box[j] <= .03 for box, _ in negative)
               for j in range(24)):
        return None
    last, first = before[-1]["frame"], after[0]["frame"]
    return dict(start=last, end=first, cut=first, reason="return_appearance",
                supporting_track=other, missing=[last+1, first-1])


def detect(tracks, identities, fps, stride, video=None, *, shirt_colors=None, foot_colors=None):
    """Map pre-merge IDs to a cut or review interval, preserving source tracks.

    Supports both 2-player switches (exact legacy event shape) and 3+ player
    multi-switches (adds sorted `cuts` and per-transition details).
    With video, optionally record measured features in shirt_colors and
    foot_colors. Without video, use those mappings to replay the evidence.
    """
    events, multi_transitions, colors, windows, partial = {}, {}, {}, [], {}
    profiles = {} if video or foot_colors is None else foot_colors
    for tid, ident in identities.items():
        if not ident or tid not in tracks:
            continue
        samples = tracks[tid]
        transitions = _candidate_transitions(samples, ident)
        if not transitions:
            candidate = _partial_return(tid, tracks, identities, fps, stride)
            if candidate:
                partial[tid] = candidate
                if video:
                    other, source, concurrent, before, after = candidate
                    for k, part in ((other, source), (tid, concurrent), (tid, before), (tid, after)):
                        windows.append((part[0]["frame"], part[-1]["frame"], part,
                                        profiles.setdefault(k, {}), _foot_profile))
            continue
        if len(transitions) == 1:
            event = transitions[0]
            events[tid] = event
            if event["cut"] is not None:
                continue
            colors[tid] = {} if video or shirt_colors is None else shirt_colors.get(tid, {})
            if video and event["end"] - event["start"] <= 4*fps:
                pad = max(3*stride, round(.1*fps))
                windows.append((max(0, event["start"]-pad), min(samples[-1]["frame"], event["end"]+pad),
                                samples, colors[tid], _torso))
        else:
            multi_transitions[tid] = transitions
            needs_color = any(tr["cut"] is None for tr in transitions)
            if needs_color:
                colors[tid] = {} if video or shirt_colors is None else shirt_colors.get(tid, {})
                if video:
                    pad = max(3*stride, round(.1*fps))
                    for tr in transitions:
                        if tr["cut"] is None and tr["end"] - tr["start"] <= 4*fps:
                            windows.append((max(0, tr["start"]-pad), min(samples[-1]["frame"], tr["end"]+pad),
                                            samples, colors[tid], _torso))
    if windows:
        import cv2
        try:
            _colors(video, windows)
        except (OSError, cv2.error) as exc:
            print(f"[ID] Sin lectura de color. Se usará solo la geometría ({exc}).")
            for values in colors.values():
                values.clear()
            profiles.clear()
    if video and shirt_colors is not None:
        shirt_colors.update(colors)
    if video and foot_colors is not None:
        foot_colors.update(profiles)
    for tid, candidate in partial.items():
        event = _foot_event(tid, candidate, profiles)
        if event:
            events[tid] = event
    for tid in colors:
        if tid in events:
            _locate(tracks[tid], events[tid], fps, stride, colors[tid])
            if "review_gap" in events[tid]:
                _corroborate_return(tid, events[tid], tracks, identities, fps, stride)
    for tid, transitions in multi_transitions.items():
        col_map = colors.get(tid, {})
        for idx_tr, tr in enumerate(transitions):
            if tr["cut"] is None:
                _locate(tracks[tid], tr, fps, stride, col_map)
                if "review_gap" in tr:
                    next_bound = (
                        transitions[idx_tr + 1]["start"]
                        if idx_tr + 1 < len(transitions) else None
                    )
                    _corroborate_return(
                        tid, tr, tracks, identities, fps, stride, upper_frame=next_bound
                    )
        cuts = sorted({int(tr["cut"]) for tr in transitions if tr.get("cut") is not None})
        reasons = [tr["reason"] for tr in transitions if tr.get("cut") is not None]
        events[tid] = dict(
            start=transitions[0]["start"],
            end=transitions[-1]["end"],
            cut=(cuts[0] if cuts else None),
            cuts=cuts,
            reason=("multi:" + "+".join(reasons) if reasons else "unresolved"),
            transitions=transitions,
        )
    return events
