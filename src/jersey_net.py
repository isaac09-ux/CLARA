"""Conservative veto for a dark net cord crossing dark print on a light jersey."""
from math import dist, isfinite

import cv2
import numpy as np


def net_over_print(bgr: np.ndarray) -> bool:
    """Check native wide crops only. A nearby line without intersecting print is fine.

    Look for a thin dark row extending well beyond the number. On both sides
    we require a narrow dark stroke against light fabric at the same x. A
    stripe alone, plain dark shirt or an isolated digit is insufficient.
    """
    h, w = bgr.shape[:2]
    if min(h, w) < 24:
        return False
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    rows = np.flatnonzero((gray < 100).mean(axis=1) >= .9)
    if not len(rows):
        return False
    # Horizontal closing fills narrow strokes but not sleeves or the cord.
    radius = max(3, round(.09 * h))
    kernel = np.ones((1, 2 * radius + 1), np.uint8)
    fabric = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    print_mask = (fabric >= 150) & (cv2.subtract(fabric, gray) >= 60)
    reach = max(3, round(.05 * h))
    pad = max(1, round(.012 * h))
    for band in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        lo, hi = int(band[0]), int(band[-1]) + 1
        if hi - lo > .065 * h or lo < 2 * reach or hi > .8 * h:
            continue
        above = print_mask[lo-reach:lo-pad].any(axis=0)
        below = print_mask[hi+pad:hi+reach].any(axis=0)
        both = np.flatnonzero(above & below)
        if len(both) < 2:
            continue
        # Measure the whole stroke before cropping it. A turned torso can
        # shift thin print outside the middle half of a narrow pose crop.
        # Only extend the search where a full fabric window still fits.
        for run in np.split(both, np.flatnonzero(np.diff(both) > 1) + 1):
            margin = w // 4
            if w < h and len(run) <= radius:
                margin = min(margin, radius)
            # x is the right pixel of two adjacent columns inside the margin.
            for x in run[1:]:
                if x <= margin or x >= w - margin:
                    continue
                span = slice(max(0, x-radius), x+radius+1)
                top = gray[lo-2*reach:lo-reach, span]
                bottom = gray[hi+reach:hi+2*reach, span]
                if min(top.mean(), bottom.mean()) >= 150:
                    return True
    return False


def continuous_net_start(samples, blocked, votes, fps):
    """Check motion only. Never infer a jersey number from a box or a pose.

    Accept only short, frame-by-frame tracks starting behind the cord. The
    caller must also verify OCR confidence, scope and independent support.
    Never extrapolate from an early read into an obscured ending.
    """
    if not samples or not blocked or len(votes) < 2 or not fps or not isfinite(fps) or fps < 1:
        return False
    first = samples[0].get("frame")
    fragment = samples[0].get("_fragment")
    if (not isinstance(first, (int, np.integer)) or fragment is None or min(blocked) != first
            or len(samples) > 2 * fps or max(blocked) - first > .5 * fps
            or min(votes) <= max(blocked) or max(votes) - min(votes) < .1 * fps
            or max(votes) >= first + len(samples)):
        return False

    # Same scale-relative step used to flag pose/foot jumps in identity_switch.
    # Here a single large step or missing measurement is enough to abstain.
    from identity_switch import torso_center
    prev = None
    for f, sample in enumerate(samples, first):
        if (sample.get("frame") != f or sample.get("_fragment") != fragment
                or "_dive_anchor" in sample or sample.get("is_interpolated")
                or not sample.get("pose")):
            return False
        try:
            box = sample.get("bbox")
            if box is None or len(box) != 4 or not all(map(isfinite, box)):
                return False
            torso = torso_center(sample)
        except (IndexError, KeyError, TypeError, ValueError):
            # Incomplete detector records cannot invalidate other OCR results.
            return False
        x1, y1, x2, y2 = box
        h = y2 - y1
        if (x2 <= x1 or h <= 0 or torso is None or not all(map(isfinite, torso))):
            return False
        feet = ((x1+x2)/2, y2)
        if prev is not None:
            height, center, base = prev
            limit = .12 * min(height, h)
            if max(abs(h-height), dist(center, torso), dist(base, feet)) >= limit:
                return False
        prev = h, torso, feet
    return True
