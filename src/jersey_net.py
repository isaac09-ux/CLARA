"""Conservative veto for a dark net cord crossing dark print on a light jersey."""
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
    center = slice(w // 4, w - w // 4)
    for band in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        lo, hi = int(band[0]), int(band[-1]) + 1
        if hi - lo > .065 * h or lo < 2 * reach or hi > .8 * h:
            continue
        above = print_mask[lo-reach:lo-pad, center].any(axis=0)
        below = print_mask[hi+pad:hi+reach, center].any(axis=0)
        # Require light fabric beyond the stroke. A dark sleeve can also
        # intersect the cord, but continues away from it on one side.
        both = np.flatnonzero(above & below) + center.start
        if len(both) < 2:
            continue
        for x in both[np.diff(both, prepend=-2) == 1]:
            span = slice(max(0, x-radius), x+radius+1)
            top = gray[lo-2*reach:lo-reach, span]
            bottom = gray[hi+reach:hi+2*reach, span]
            if min(top.mean(), bottom.mean()) >= 150:
                return True
    return False
