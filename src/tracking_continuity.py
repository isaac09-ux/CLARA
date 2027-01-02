"""Conservative identity boundaries in image space. No new detector calls."""
from collections import defaultdict
from dataclasses import dataclass
from math import hypot, isfinite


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


def visual_gaps(samples, fps, camera_cuts=()):
    """Rellena huecos breves del mismo fragmento solo al dibujar, sin extrapolar."""
    if not isfinite(fps) or fps <= 0:
        return
    for a, b in zip(samples, samples[1:]):
        gap = b["frame"] - a["frame"]
        if gap <= 1 or gap - 1 > round(.40 * fps):
            continue
        fragment = a.get("_fragment", a.get("fragment"))
        if fragment != b.get("_fragment", b.get("fragment")):
            continue
        if any(a["frame"] < cut <= b["frame"] for cut in camera_cuts):
            continue
        p, q = a.get("bbox"), b.get("bbox")
        if any(box is None or len(box) != 4 or not all(map(isfinite, box)) for box in (p, q)):
            continue
        w1, h1 = p[2] - p[0], p[3] - p[1]
        w2, h2 = q[2] - q[0], q[3] - q[1]
        if min(w1, w2, h1, h2) <= 0:
            continue
        floor = w1 >= 1.15 * h1 and w2 >= 1.15 * h2
        if gap - 1 > round((.40 if floor else .35) * fps):
            continue
        # Con una oclusión más larga exigimos tamaños compatibles y menor desplazamiento.
        extended = gap - 1 > round(.20 * fps)
        if extended and (min(h1, h2) < .70 * max(h1, h2) or min(w1, w2) < .50 * max(w1, w2)):
            continue
        scale = min(max(w1, h1), max(w2, h2)) if extended else max(w1, h1)
        if max(abs(x-y) for x, y in zip(p, q)) > (.50 if extended else .65) * scale:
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


def filter_sideline_staff_outliers(
    filtered,
    track_emb,
    court_w,
    court_h,
    *,
    max_cosine=0.82,
    outside_frac_thresh=0.70,
):
    """Identify sideline non-players/staff using BOTH geometry AND appearance.

    A real player diving outside the sideline wears a team uniform (C-RADIO
    cosine >= 0.94 against in-court teammates). A coach/staff member in street
    clothes standing outside the sideline (`x < 0` or `x > court_w`) exhibits
    both outside-sideline location and a strong appearance gap (`< 0.82`).
    Never removes any track when fewer than 2 strictly in-court tracks have
    embeddings.
    """
    if not filtered or not track_emb or not court_w or not court_h:
        return {}
    cw, ch = float(court_w), float(court_h)
    in_court_vecs = []
    outside_candidates = []
    for tid, samples in filtered.items():
        vec = track_emb.get(tid)
        if vec is None or not samples:
            continue
        xs = [s["court_x"] for s in samples if s.get("court_x") is not None]
        ys = [s["court_y"] for s in samples if s.get("court_y") is not None]
        if not xs or not ys:
            continue
        xs_s = sorted(xs)
        ys_s = sorted(ys)
        med_x = xs_s[len(xs_s) // 2]
        med_y = ys_s[len(ys_s) // 2]
        out_side = sum(1 for x in xs if x < 0.0 or x > cw) / len(xs)
        if 0.0 <= med_x <= cw and 0.0 <= med_y <= ch and out_side < 0.30:
            norm = hypot(*vec) if len(vec) <= 4 else float(sum(float(v) * float(v) for v in vec) ** 0.5)
            if norm > 1e-6:
                in_court_vecs.append([float(v) / norm for v in vec])
        elif med_x < 0.0 or med_x > cw or out_side >= outside_frac_thresh:
            outside_candidates.append((tid, vec, med_x, med_y, out_side))

    if len(in_court_vecs) < 2 or not outside_candidates:
        return {}

    excluded = {}
    for tid, vec, med_x, med_y, out_side in outside_candidates:
        norm = float(sum(float(v) * float(v) for v in vec) ** 0.5)
        if norm <= 1e-6:
            continue
        unit = [float(v) / norm for v in vec]
        best_sim = max(sum(a * b for a, b in zip(unit, ref)) for ref in in_court_vecs)
        if best_sim < float(max_cosine):
            excluded[tid] = {
                "max_cosine": round(best_sim, 4),
                "med_x": round(float(med_x), 2),
                "med_y": round(float(med_y), 2),
                "outside_frac": round(float(out_side), 3),
            }
    return excluded


def detect_camera_cuts(
    tracks,
    fps,
    *,
    min_simultaneous_ends: int = 3,
    min_simultaneous_starts: int = 3,
    window_frames: int = 2,
    min_cut_spacing_s: float = 2.0,
) -> list[int]:
    """Detect abrupt video/camera edit cuts where multiple tracks terminate and restart at once.

    In edited match recordings (timeouts or dead-ball sections spliced out),
    ByteTrack loses most players on frame `f` and spawns new IDs on `f+1..f+2`.
    Surfacing these frames as `camera_cut` boundaries lets `player_registry`
    prevent false merges across spliced segments.
    """
    if not tracks or not fps or fps <= 0:
        return []
    end_frames = defaultdict(list)
    start_frames = defaultdict(list)
    steps = []
    for tid, samples in tracks.items():
        if not samples:
            continue
        f_first = int(samples[0]["frame"])
        f_last = int(samples[-1]["frame"])
        start_frames[f_first].append(tid)
        end_frames[f_last].append(tid)
        if len(samples) >= 2:
            df = int(samples[1]["frame"]) - f_first
            if df > 0:
                steps.append(df)

    eff_step = int(sorted(steps)[len(steps) // 2]) if steps else 1
    w = max(int(window_frames), eff_step)
    min_gap = max(1, int(round(float(min_cut_spacing_s) * float(fps))))
    candidates = []
    for f_end in sorted(end_frames):
        ends_here = sum(len(end_frames.get(f, ())) for f in range(f_end - w, f_end + 1))
        next_starts = [
            f for f in range(f_end + 1, f_end + w + 2)
            if f in start_frames
        ]
        starts_next = sum(len(start_frames[f]) for f in next_starts)
        if ends_here >= min_simultaneous_ends and starts_next >= min_simultaneous_starts:
            cut_frame = min(next_starts)
            candidates.append((ends_here + starts_next, cut_frame))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    cuts: list[int] = []
    for _, cut_f in candidates:
        if any(abs(cut_f - prev) < min_gap for prev in cuts):
            continue
        cuts.append(int(cut_f))
    cuts.sort()
    return cuts


def detect_side_change_epochs(
    filtered,
    teams,
    team_sep,
    net_y,
    fps,
    *,
    half_court=False,
    set_boundaries=None,
    window_s=10.0,
    min_team_sep=0.15,
    min_consecutive_windows=3,
):
    """Detect court side-change epochs (set boundaries / side switches).

    Combines explicit manual `set_boundaries` (frame indices) with automatic
    sustained side-swap detection when appearance teams are separated
    (`team_sep >= min_team_sep`). When no side swap occurs (single set or short
    clip), returns empty boundaries and `orientation_epoch=None` per track so
    scopes remain `side:A` / `side:B` without unnecessary epoch suffixes.
    """
    boundaries = sorted({int(b) for b in (set_boundaries or ()) if int(b) > 0})

    if (
        not half_court
        and net_y is not None
        and teams
        and float(team_sep or 0.0) >= float(min_team_sep)
        and fps
        and fps > 0
        and filtered
    ):
        win_frames = max(1, int(round(float(window_s) * float(fps))))
        # Vote per time window: +1 if team 'A' is on side A (or team 'B' on side B),
        # -1 if swapped (team 'A' on side B or team 'B' on side A).
        win_votes = defaultdict(lambda: [0, 0])  # win_idx -> [normal_tracks, swapped_tracks]
        for tid, samples in filtered.items():
            tlbl = teams.get(tid)
            if tlbl not in ("A", "B") or not samples:
                continue
            by_win = defaultdict(list)
            for s in samples:
                cy = s.get("court_y")
                if cy is not None:
                    by_win[int(s["frame"]) // win_frames].append(float(cy))
            for w_idx, ys in by_win.items():
                if len(ys) < 3:
                    continue
                ys.sort()
                side = "A" if ys[len(ys) // 2] <= float(net_y) else "B"
                if side == tlbl:
                    win_votes[w_idx][0] += 1
                else:
                    win_votes[w_idx][1] += 1

        orientations = []
        for w_idx in sorted(win_votes):
            n_norm, n_swap = win_votes[w_idx]
            tot = n_norm + n_swap
            if tot < 3:
                continue
            if n_norm / tot >= 0.75:
                orientations.append((w_idx, 0))
            elif n_swap / tot >= 0.75:
                orientations.append((w_idx, 1))

        # Require >= min_consecutive_windows (default 3 × 10s = 30s) in opposite
        # orientation to declare a set side-swap and ignore brief 20s timeout crossings.
        req_runs = max(2, int(min_consecutive_windows))
        cur_orient = orientations[0][1] if orientations else None
        run_orient = None
        run_start_win = None
        run_len = 0
        for w_idx, orient in orientations[1:]:
            if orient == cur_orient:
                run_orient = None
                run_start_win = None
                run_len = 0
            else:
                if orient == run_orient:
                    run_len += 1
                else:
                    run_orient = orient
                    run_start_win = w_idx
                    run_len = 1
                if run_len >= req_runs:
                    b_frame = int(run_start_win * win_frames)
                    if not any(abs(b_frame - prev_b) < win_frames for prev_b in boundaries):
                        boundaries.append(b_frame)
                    cur_orient = orient
                    run_orient = None
                    run_start_win = None
                    run_len = 0
        boundaries.sort()

    if not boundaries:
        return [], {tid: {"orientation_epoch": None, "side_change_detected": False} for tid in filtered}

    def _epoch_of(frame):
        ep = 0
        for b in boundaries:
            if frame >= b:
                ep += 1
            else:
                break
        return ep

    per_track = {}
    for tid, samples in filtered.items():
        if not samples:
            per_track[tid] = {"orientation_epoch": None, "side_change_detected": False}
            continue
        ep_counts = defaultdict(int)
        for s in samples:
            ep_counts[_epoch_of(int(s["frame"]))] += 1
        if len(ep_counts) == 1:
            ep_only = next(iter(ep_counts))
            per_track[tid] = {"orientation_epoch": ep_only, "side_change_detected": False}
        else:
            # Solo degradar por cruce de frontera si hay soporte material en >=2 épocas
            # (>=5% y >=3 muestras), evitando falsos positivos por 1-2 cuadros de borde.
            total_s = len(samples)
            material = [ep for ep, c in ep_counts.items() if c >= 3 and (c / total_s) >= 0.05]
            if len(material) >= 2:
                per_track[tid] = {"orientation_epoch": None, "side_change_detected": True}
            else:
                dom_ep = max(ep_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
                per_track[tid] = {"orientation_epoch": dom_ep, "side_change_detected": False}
    return boundaries, per_track
