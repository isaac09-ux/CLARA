"""Conservative identity boundaries in image space. No new detector calls."""
from collections import defaultdict
from dataclasses import dataclass
from math import hypot


@dataclass
class _Overlap:
    start: int
    end: int
    first_dx: float
    last_dx: float
    closest: float
    peak: float = 0.
    lost: bool = False


def _overlap(a, b):
    """Intersection / smaller area for two boxes with similar scale and depth."""
    aw, ah = a[2] - a[0], a[3] - a[1]
    bw, bh = b[2] - b[0], b[3] - b[1]
    if (min(aw, ah, bw, bh) <= 0 or min(ah, bh) < .55 * max(ah, bh)
            or abs(a[3] - b[3]) > .32 * max(ah, bh)):
        return 0.
    w = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / min(aw * ah, bw * bh)


class CrossingGuard:
    """Flag actual occlusions, not every pair that happens to be close.

    A pair must lose a box near a collision, or approach, overlap deeply
    and rebound in the same left/right order (possible tracker handoff).
    Never guess the outgoing assignment. Only independent OCR can join it.
    """
    def __init__(self, fps, stride):
        self.hold = max(2 * stride, round(.18 * fps))
        self.stride = stride
        self.prev = {}
        self.pending = {}
        self.windows = defaultdict(list)

    def _close(self, pair):
        s = self.pending.pop(pair)
        rebound = (s.peak >= .70 and s.end - s.start >= 2 * self.stride
                   and min(abs(s.first_dx), abs(s.last_dx)) - s.closest > .22
                   and s.first_dx * s.last_dx > 0)
        if s.lost or rebound:
            for tid in pair:
                self.windows[tid].append((s.start, s.end))

    def observe(self, frame, people):
        now = {int(t): bb for t, _, bb in people}
        # Keep a disappearing box for one sample to catch full occlusion.
        boxes = dict(self.prev)
        boxes.update(now)
        ordered = sorted(boxes, key=lambda t: boxes[t][0])
        for i, t in enumerate(ordered):
            for j in range(i + 1, len(ordered)):
                u = ordered[j]
                if boxes[u][0] >= boxes[t][2]:
                    break
                if t not in now and u not in now:
                    continue
                pair = (min(t, u), max(t, u))
                a, b = (boxes[k] for k in pair)
                overlap = _overlap(a, b)
                if overlap < .28:
                    continue
                missing = t not in now or u not in now
                # A newly born ID replacing an old ID is fragmentation, not
                # evidence that two different people were present.
                if missing and (t not in self.prev or u not in self.prev) and pair not in self.pending:
                    continue
                dx = (a[0] + a[2] - b[0] - b[2]) / (a[2] - a[0] + b[2] - b[0])
                if pair not in self.pending:
                    self.pending[pair] = _Overlap(frame, frame, dx, dx, abs(dx))
                s = self.pending[pair]
                s.end, s.last_dx = frame, dx
                s.peak = max(s.peak, overlap)
                s.closest = min(s.closest, abs(dx))
                if missing and s.peak >= .40:
                    s.lost = True
        for pair, state in list(self.pending.items()):
            if frame - state.end > self.hold:
                self._close(pair)
            elif (frame - state.end <= self.stride
                  and any(t not in now for t in pair) and state.peak >= .45):
                state.lost = True
                # Quarantine through the occlusion, with a bounded timeout.
                if frame <= state.start + self.hold:
                    state.end = frame
        self.prev = now

    def partition(self, tracks):
        """Return fragments, protected endpoints and raw-to-fragment frame ranges.

        Input is the sorted pre-stitch detector output. Preserve the raw export.
        Disputed observations remain there, never in OCR or attributed samples.
        """
        for pair in list(self.pending):
            self._close(pair)
        chunks, starts, ends, ranges = {}, set(), set(), {}
        new_id = int(max(tracks, default=0)) + 1
        for tid, samples in sorted(tracks.items()):
            if not samples:
                continue
            windows = []
            for lo, hi in sorted(self.windows.get(tid, ())):
                if windows and lo <= windows[-1][1] + self.hold:
                    windows[-1] = (windows[-1][0], max(windows[-1][1], hi))
                else:
                    windows.append((lo, hi))
            if not windows:
                chunks[tid] = samples
                continue
            ranges[tid] = []
            i = 0
            for lo, hi in windows + [(samples[-1]["frame"] + 1, None)]:
                first = i
                while i < len(samples) and samples[i]["frame"] < lo:
                    i += 1
                if i > first:
                    dest = tid
                    if first:
                        dest, new_id = new_id, new_id + 1
                        starts.add(dest)
                    if hi is not None:
                        ends.add(dest)
                    chunks[dest] = samples[first:i]
                    ranges[tid].append((samples[first]["frame"], samples[i-1]["frame"], dest))
                while hi is not None and i < len(samples) and samples[i]["frame"] <= hi:
                    i += 1
        return chunks, starts, ends, ranges


def raw_spans(samples, origins, stride):
    """Map final samples to original IDs without duplicating the pose arrays."""
    spans = []
    for s in samples:
        raw, f = int(origins[s["_fragment"]]), int(s["frame"])
        if spans and spans[-1][0] == raw and f == spans[-1][2] + stride:
            spans[-1][2] = f
        else:
            spans.append([raw, f, f])
    return spans


def dive_continuation(last, box, frame, fps, stride):
    """Temporarily retain lower-score measured boxes during a tracked dive."""
    if not last:
        return False
    prev = last[-1]
    bb = prev["bbox"]
    if not 0 < frame - prev["frame"] <= max(stride, round(.08 * fps)):
        return False
    if frame - prev.get("_dive_anchor", prev["frame"]) > round(.6 * fps):
        return False
    w, h = box[2] - box[0], box[3] - box[1]
    if min(w, h) <= 0 or w < .9 * h:
        return False
    dx = (bb[0] + bb[2] - box[0] - box[2]) / 2
    return hypot(dx, bb[3] - box[3]) < .45 * max(bb[2] - bb[0], bb[3] - bb[1])


def visual_gaps(samples, fps):
    """Visual estimates only, between nearby observations of one raw fragment."""
    for a, b in zip(samples, samples[1:]):
        gap = b["frame"] - a["frame"]
        if gap <= 1:
            continue
        if a.get("_fragment") != b.get("_fragment"):
            continue
        p, q = a.get("bbox"), b.get("bbox")
        if not p or not q:
            continue
        floor = all(bb[2] - bb[0] >= 1.15 * (bb[3] - bb[1]) > 0 for bb in (p, q))
        if gap > round((.4 if floor else .2) * fps):
            continue
        scale = max(p[2]-p[0], p[3]-p[1])
        if max(abs(x-y) for x, y in zip(p, q)) > .65 * scale:
            continue
        for i in range(1, gap):
            yield a["frame"] + i, [x + (y-x) * i / gap for x, y in zip(p, q)]


def supported_floor_pose(xy, scores, index, box):
    """Extra support for a faint, measured horizontal torso on an existing ID."""
    if (xy is None or scores is None or index < 0
            or index >= min(len(xy), len(scores))):
        return False
    points, conf = xy[index], scores[index]
    if min(len(points), len(conf)) < 13:
        return False
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if width < 1.15 * height or min(width, height) <= 0:
        return False
    for shoulder, hip in ((5, 11), (6, 12)):
        if not all(conf[j] >= .5 and x1 <= points[j][0] <= x2 and y1 <= points[j][1] <= y2
                   for j in (shoulder, hip)):
            continue
        dx = abs(points[shoulder][0] - points[hip][0])
        dy = abs(points[shoulder][1] - points[hip][1])
        if dx >= .18 * width and dx > dy:
            return True
    return False
