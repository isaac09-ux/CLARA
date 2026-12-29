"""Localize changes between contradictory jersey readings, after inference.

Only a physical boundary can split a track. OCR frames bracket the search and
never define the cut by themselves. The same functions work on archived data.
"""
from itertools import groupby
from math import dist, hypot
from statistics import median

from fragment_review import readings


def _partial(a, b):
    small, big = sorted((a, b))
    return small < 10 <= big and str(small) in str(big)


def _candidate(samples, identity):
    votes = readings(identity.get("per_image") or ())
    if len(votes) < 3 or len({f for f, _ in votes}) != len(votes):
        return None
    frames = {s["frame"] for s in samples}
    if not all(f in frames for f, _ in votes):
        return None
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
            if a.isdisjoint(b) and any(not _partial(i, j) for i in a for j in b):
                seams.append(dict(start=left[-1][0], end=right[0][0], cut=cut, reason="fragment"))
        if len(seams) == 1:
            return seams[0]
    groups = [(n, list(g)) for n, g in groupby(votes, key=lambda v: v[1])]
    if len(groups) != 2 or min(len(g) for _, g in groups) < 2:
        return None
    (a, left), (b, right) = groups
    if _partial(a, b) and not mixed:
        return None
    lo, hi = left[-1][0], right[0][0]
    return dict(start=lo, end=hi, cut=None, reason="unresolved")


def _torso(frame, sample):
    """Central shirt patch. Prefer shoulders/hips over the whole box."""
    pose = sample.get("pose") or {}
    pts, conf = pose.get("kp") or [], pose.get("sc") or []
    x1, y1, x2, y2 = sample["bbox"]
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1+x2)/2, y1+.36*h
    if len(pts) >= 13 and len(conf) >= 13:
        ids = (5, 6, 11, 12)
        if all(conf[i] >= .5 and x1 <= pts[i][0] <= x2 and y1 <= pts[i][1] <= y2 for i in ids):
            cx, cy = (sum(pts[i][d] for i in ids)/4 for d in (0, 1))
    roi = frame[max(0, int(cy-.09*h)):int(cy+.09*h),
                max(0, int(cx-.15*w)):int(cx+.15*w)]
    if min(roi.shape[:2]) < 5:
        return None
    import cv2
    return cv2.mean(roi)[:3]


def _colors(video, windows):
    """One decoder, only for bounded conflicts. Reject misaligned seeks."""
    import cv2
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            return
        for lo, hi, samples, colors in sorted(windows, key=lambda w: w[0]):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, lo):
                continue
            if abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - lo) > .1:
                continue
            boxes = {s["frame"]: s for s in samples if lo <= s["frame"] <= hi and s.get("bbox")}
            for f in range(lo, hi+1):
                if not capture.grab():
                    colors.clear()
                    break
                if f in boxes:
                    ok, frame = capture.retrieve()
                    if ok:
                        colors[f] = _torso(frame, boxes[f])
    finally:
        capture.release()


def _locate(samples, event, fps, stride, colors):
    # Require multiple observations on both sides. A one-frame occluder
    # or two similarly plausible transitions must not force a decision.
    n = max(3, round(.08 * fps / stride))
    lo, hi = event["start"], event["end"]
    peaks = []
    for i in range(n, len(samples)-n+1):
        prev, curr = samples[i-1], samples[i]
        f = curr["frame"]
        if prev["frame"] < lo or f > hi:
            continue
        if prev["_fragment"] != curr["_fragment"]:
            return
        left, right = samples[i-n:i], samples[i:i+n]
        if (prev["frame"]-left[0]["frame"] != (n-1)*stride or
                right[-1]["frame"]-f != (n-1)*stride):
            continue
        gap = f - prev["frame"] - stride
        score, reason = 0., ""
        if gap >= max(1, round(.08*fps)):
            score, reason = 1.2, "gap"
        elif gap == 0:
            boxes = [s.get("bbox") for s in left+right]
            if all(boxes):
                pts = [((x1+x2)/2, y2) for x1, y1, x2, y2 in boxes]
                height = max(1., median(b[3]-b[1] for b in boxes))
                jumps = [hypot(a[0]-b[0], a[1]-b[1]) for a, b in zip(pts, pts[1:])]
                jump = jumps[n-1]
                # Large displacement relative to body size AND local movement.
                if jump > 4*max(1., median(jumps)) and dist(pts[0], pts[-1]) > .6*jump:
                    score, reason = jump/(.28*height), "motion"
            rgb = [colors.get(s["frame"]) for s in left+right]
            if all(rgb):
                a, b = [tuple(map(median, zip(*part))) for part in (rgb[:n], rgb[n:])]
                delta = dist(a, b)
                if (delta > 65 and dist(rgb[n-1], rgb[n]) > .5*delta
                        and all(dist(v, a) < .48*delta for v in rgb[:n])
                        and all(dist(v, b) < .48*delta for v in rgb[n:])):
                    score, reason = max(score, delta/65), "shirt"
        if score >= 1.:
            peaks.append((score, f, reason))
    peaks.sort(reverse=True)
    if peaks and (len(peaks) == 1 or peaks[0][0] > 1.5*peaks[1][0]):
        event.update(cut=peaks[0][1], reason=peaks[0][2])


def detect(tracks, identities, fps, stride, video=None):
    """Map pre-merge IDs to a cut or a review interval. Do not mutate input."""
    events, colors, windows = {}, {}, []
    for tid, ident in identities.items():
        if not ident or tid not in tracks:
            continue
        samples = tracks[tid]
        event = _candidate(samples, ident)
        if not event:
            continue
        events[tid] = event
        if event["cut"] is not None:
            continue
        colors[tid] = {}
        if video and event["end"] - event["start"] <= 4*fps:
            pad = max(3*stride, round(.1*fps))
            windows.append((max(0, event["start"]-pad), min(samples[-1]["frame"], event["end"]+pad),
                            samples, colors[tid]))
    if windows:
        import cv2
        try:
            _colors(video, windows)
        except (OSError, cv2.error) as exc:
            print(f"[ID] Sin lectura de color. Se usará solo la geometría ({exc}).")
            for values in colors.values():
                values.clear()
    for tid in colors:
        _locate(tracks[tid], events[tid], fps, stride, colors[tid])
    return events
