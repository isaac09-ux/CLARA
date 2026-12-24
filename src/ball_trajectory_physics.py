"""
ball_trajectory_physics.py

Physics-informed ball trajectory model for CLARA (volleyball CV pipeline).

Two roles:
  1. Single-camera (current CLARA): image-space filtering using source
     frames for box detectors and the legacy detection index for VBallNet.
     Polynomial gap-filling. NO 3D aerodynamic/metric claims.
  2. Metric 3D (multi-cam / calibrated, future): full inverse fit of a
     drag+Magnus flight model to recover launch velocity, spin, and
     scouting metrics (serve speed, apex, landing, time-of-flight, range).

Flight model adapted from the drag+Magnus formulation in
Cook, B.G. & Goff, J.E. (2006), "Parameter space for successful soccer
kicks", Eur. J. Phys. 27(4), 865 — re-parameterized with volleyball
constants. Equations reimplemented from the published reference (not the
original MATLAB code).

LIMITATION: constant-coefficient model. Float-serve aerodynamics
(drag crisis / knuckle effect at ~10-14 m/s) are NOT modeled. Valid for
TOPSPIN serves & attacks; the prior will be unreliable for float serves.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


@dataclass
class VolleyballPhysics:
    # All constants are TUNABLE. Defaults: FIVB ball, Chihuahua altitude (~1430 m).
    mass: float = 0.270      # kg    (FIVB ball 260-280 g)
    radius: float = 0.105    # m     (circumference 65-67 cm)
    rho: float = 1.06        # kg/m^3  air density, altitude-adjusted (~1430 m)
    g: float = 9.81          # m/s^2
    Cd: float = 0.22         # drag coeff (topspin regime; velocity-dependent IRL)
    Cm: float = 0.20         # Magnus coeff
    area: float = field(init=False)
    C1: float = field(init=False)   # lumped drag   = 1/2 Cd rho A
    C2: float = field(init=False)   # lumped Magnus = 1/2 Cm rho A r

    def __post_init__(self):
        self.area = np.pi * self.radius ** 2
        self.C1 = 0.5 * self.Cd * self.rho * self.area
        self.C2 = 0.5 * self.Cm * self.rho * self.area * self.radius


def ball_acceleration(vel, spin, phys):
    """3D acceleration: gravity + drag + Magnus. spin = [wx, wy, wz] rad/s."""
    vx, vy, vz = vel
    wx, wy, wz = spin
    v = np.sqrt(vx * vx + vy * vy + vz * vz) + 1e-12
    C1, C2, m, g = phys.C1, phys.C2, phys.mass, phys.g
    ax = (-C1 * v * vx + C2 * (wy * vz - wz * vy)) / m
    ay = (-C1 * v * vy + C2 * (wz * vx - wx * vz)) / m
    az = (-C1 * v * vz + C2 * (wx * vy - wy * vx) - m * g) / m
    return np.array([ax, ay, az])


def simulate_trajectory(p0, v0, spin=(0, 0, 0), phys=None, fps=120.0,
                        max_t=4.0, stop_at_floor=True, net_x=None):
    """Forward-integrate flight. Returns (t, pos[N,3], vel[N,3]). z up, floor z=0."""
    phys = phys or VolleyballPhysics()
    spin = np.asarray(spin, float)
    y0 = np.concatenate([np.asarray(p0, float), np.asarray(v0, float)])

    def rhs(t, y):
        a = ball_acceleration(y[3:], spin, phys)
        return [y[3], y[4], y[5], a[0], a[1], a[2]]

    events = []
    if stop_at_floor:
        def hit_floor(t, y):
            return y[2]
        hit_floor.terminal = True
        hit_floor.direction = -1
        events.append(hit_floor)
    if net_x is not None:
        def cross_net(t, y):
            return y[0] - net_x
        cross_net.terminal = False
        cross_net.direction = 0
        events.append(cross_net)

    t_eval = np.arange(0, max_t, 1.0 / fps)
    sol = solve_ivp(rhs, (0, max_t), y0, t_eval=t_eval,
                    events=events or None, rtol=1e-7, atol=1e-9,
                    max_step=1.0 / fps)
    return sol.t, sol.y[:3].T, sol.y[3:].T


def trajectory_metrics(t, pos, vel):
    """Scouting metrics from a (fitted or simulated) metric-3D trajectory."""
    speed0 = float(np.linalg.norm(vel[0]))
    apex = float(np.max(pos[:, 2]))
    apex_t = float(t[int(np.argmax(pos[:, 2]))])
    tof = float(t[-1] - t[0])
    horiz_range = float(np.linalg.norm(pos[-1, :2] - pos[0, :2]))
    return {
        "launch_speed_ms": round(speed0, 2),
        "launch_speed_kmh": round(speed0 * 3.6, 1),
        "apex_height_m": round(apex, 2),
        "apex_time_s": round(apex_t, 3),
        "landing_xyz_m": [round(c, 2) for c in pos[-1].tolist()],
        "time_of_flight_s": round(tof, 3),
        "horizontal_range_m": round(horiz_range, 2),
    }


def fit_trajectory_3d(times, points_xyz, phys=None, fit_spin=False,
                      v0_guess=None, spin_guess=(0, 0, 0)):
    """
    Recover launch velocity (and optionally spin) by fitting the flight model
    to METRIC 3D detections. Requires calibrated/multi-cam points in meters.
    Returns dict: launch state, fit RMSE, and predicted scouting metrics.
    Do NOT feed raw pixel coordinates here.
    """
    phys = phys or VolleyballPhysics()
    times = np.asarray(times, float)
    pts = np.asarray(points_xyz, float)
    times = times - times[0]
    p0 = pts[0].copy()

    if v0_guess is None:
        dt = max(times[1] - times[0], 1e-3)
        v0_guess = (pts[1] - pts[0]) / dt

    def residual(theta):
        v0 = theta[:3]
        spin = theta[3:6] if fit_spin else np.asarray(spin_guess, float)
        y0 = np.concatenate([p0, v0])

        def rhs(t, y):
            a = ball_acceleration(y[3:], spin, phys)
            return [y[3], y[4], y[5], a[0], a[1], a[2]]

        sol = solve_ivp(rhs, (0, times[-1] + 1e-3), y0, t_eval=times,
                        rtol=1e-7, atol=1e-9, max_step=1.0 / 240)
        if sol.y.shape[1] != len(times):
            return np.full(pts.size, 1e3)
        return (sol.y[:3].T - pts).ravel()

    theta0 = np.asarray(v0_guess, float)
    if fit_spin:
        theta0 = np.concatenate([theta0, np.asarray(spin_guess, float)])
    res = least_squares(residual, theta0, method="lm", max_nfev=200)

    v0 = res.x[:3]
    spin = res.x[3:6] if fit_spin else np.asarray(spin_guess, float)
    rmse = float(np.sqrt(np.mean(res.fun ** 2)))

    out = {
        "launch_position_m": [round(c, 3) for c in p0],
        "launch_velocity_ms": [round(c, 3) for c in v0],
        "spin_rad_s": [round(c, 2) for c in spin],
        "fit_rmse_m": round(rmse, 4),
    }
    # Predicted landing/apex/ToF from a full flight using the recovered state.
    t_l, pos_l, vel_l = simulate_trajectory(p0, v0, spin, phys, fps=240.0,
                                            max_t=6.0, stop_at_floor=True)
    out.update(trajectory_metrics(t_l, pos_l, vel_l))
    return out


# --------------------------------------------------------------------------
# IMAGE-SPACE local polynomial residual filter (single-camera, 2D pixels).
# `gate_outliers` fits a local degree-2 polynomial per axis indexed by
# DETECTION ARRAY POSITION (not source frame timestamps and NOT the 3D
# drag+Magnus flight equations). Perspective and unknown depth make the
# 3D aerodynamic model inapplicable directly in 2D image pixels.
# --------------------------------------------------------------------------

def gate_outliers(points_px, window=9, max_resid_px=None, poly_deg=2):
    """
    Production local degree-2 polynomial residual filter in 2D IMAGE SPACE
    indexed by detection array position (legacy path; does NOT use source
    frame timestamps or 3D drag+Magnus physics).

    Returns boolean mask `keep` (True = plausible). Rows with NaN are missing
    -> keep=False. Threshold: robust 4*MAD on local fit residuals if
    `max_resid_px` is None.
    """
    pts = np.asarray(points_px, float)
    n = len(pts)
    keep = np.ones(n, bool)
    valid = np.isfinite(pts).all(axis=1)
    keep[~valid] = False
    half = window // 2
    resid = np.full(n, np.nan)
    for i in range(n):
        if not valid[i]:
            continue
        lo, hi = max(0, i - half), min(n, i + half + 1)
        sel = np.arange(lo, hi)[valid[lo:hi]]
        if len(sel) < poly_deg + 2:
            continue
        tt = sel.astype(float) - i  # center for conditioning; eval at 0
        rx = np.polyval(np.polyfit(tt, pts[sel, 0], poly_deg), 0.0)
        ry = np.polyval(np.polyfit(tt, pts[sel, 1], poly_deg), 0.0)
        resid[i] = np.hypot(pts[i, 0] - rx, pts[i, 1] - ry)
    if max_resid_px is None:
        r = resid[np.isfinite(resid)]
        if len(r):
            med = np.median(r)
            mad = np.median(np.abs(r - med)) + 1e-6
            max_resid_px = med + 4.0 * 1.4826 * mad
        else:
            max_resid_px = np.inf
    keep[np.isfinite(resid) & (resid > max_resid_px)] = False
    return keep


def interpolate_gaps(points_px, max_gap=12, poly_deg=2, window=15):
    """
    Fill short occlusion gaps in VballNet pixel detections via a local deg-2
    fit on surrounding valid points. Gaps longer than `max_gap` frames stay
    NaN. Returns (filled[N,2], was_filled[N] bool).
    """
    pts = np.asarray(points_px, float).copy()
    n = len(pts)
    valid = np.isfinite(pts).all(axis=1)
    filled = np.zeros(n, bool)
    i = 0
    while i < n:
        if valid[i]:
            i += 1
            continue
        j = i
        while j < n and not valid[j]:
            j += 1
        gap_len = j - i
        if 0 < gap_len <= max_gap and i > 0 and j < n:
            lo, hi = max(0, i - window), min(n, j + window)
            sel = np.arange(lo, hi)[valid[lo:hi]]
            if len(sel) >= poly_deg + 2:
                origin = sel[0]
                cx = np.polyfit(sel.astype(float) - origin, pts[sel, 0], poly_deg)
                cy = np.polyfit(sel.astype(float) - origin, pts[sel, 1], poly_deg)
                for k in range(i, j):
                    pts[k, 0] = np.polyval(cx, k - origin)
                    pts[k, 1] = np.polyval(cy, k - origin)
                    filled[k] = True
        i = j
    return pts, filled


# --------------------------------------------------------------------------
# Multi-candidate box detectors. Work on raw image centers BEFORE Kalman.
# --------------------------------------------------------------------------

def select_one_candidate_per_frame(detections):
    """Deterministic one-candidate-per-frame selection (highest `conf`, then
    lowest `(img_x, img_y)`). Preserves the input raw candidates untouched."""
    best = {}
    for idx, d in enumerate(detections):
        fr = int(d["frame"])
        conf = float(d.get("conf", d.get("confidence", 0.0)))
        ix = float(d.get("img_x", d.get("x", 0.0)))
        iy = float(d.get("img_y", d.get("y", 0.0)))
        rank = (-conf, ix, iy, idx)
        prev = best.get(fr)
        if prev is None or rank < prev[0]:
            best[fr] = (rank, dict(d))
    return [best[fr][1] for fr in sorted(best)]


def _persistent_background(xy, frames, *, frame_width, sample_fps, evaluated_frames):
    """Find small image-space clusters present throughout a fixed-camera run.

    Count distinct sampled frames, including misses in the denominator. Demand
    six seconds of support, at least half the run, and simultaneous distant
    candidates for half a second. A held ball alone is insufficient evidence.
    """
    blocked = np.zeros(len(frames), dtype=bool)
    required = max(12, int(np.ceil(6 * sample_fps)), (evaluated_frames + 1) // 2)
    if len(frames) < required:
        return blocked

    # A disk can straddle four grid cells. Use cells only to find seeds,
    # then verify actual distances around the local median, never mask a tile.
    radius = max(3.0, 0.0075 * frame_width)
    cells = np.floor(xy / (2 * radius))
    seeds, counts = np.unique(cells, axis=0, return_counts=True)
    for seed in seeds[counts * 4 >= required]:
        center = (seed + 0.5) * (2 * radius)
        near = np.all(np.abs(xy - center) <= 2 * radius, axis=1)
        center = np.median(xy[near], axis=0)
        dist2 = np.sum((xy - center) ** 2, axis=1)
        hits = dist2 <= radius ** 2
        support = np.unique(frames[hits])
        if len(support) < required:
            continue
        simultaneous = np.intersect1d(support, frames[dist2 > (4 * radius) ** 2])
        if len(simultaneous) >= max(3, int(np.ceil(0.5 * sample_fps))):
            blocked |= hits
    return blocked


def gate_box_candidates(detections, *, fps, stride, frame_width, evaluated_frames,
                        fixed_camera=True):
    """Return one measured box per surviving frame and disjoint discard counts.

    Remove persistent distractors before confidence ranking so a second,
    lower-confidence ball can still win. Never invent a missing observation.
    """
    valid = [d for d in detections if np.isfinite(
        (d["img_x"], d["img_y"], d.get("conf", 0.0))
    ).all()]
    step = max(1, int(stride))
    candidates = valid
    if fixed_camera and valid:
        blocked = _persistent_background(
            np.asarray([(d["img_x"], d["img_y"]) for d in valid], dtype=float),
            np.asarray([d["frame"] for d in valid], dtype=int),
            frame_width=frame_width, sample_fps=fps / step,
            evaluated_frames=evaluated_frames,
        )
        candidates = [d for d, drop in zip(valid, blocked) if not drop]

    selected = select_one_candidate_per_frame(candidates)
    keep = gate_outliers_time_aware(
        [(d["img_x"], d["img_y"]) for d in selected],
        [d["frame"] for d in selected],
        window_frames=8 * step + 1, max_gap_frames=6 * step,
        min_resid_px=0.01 * frame_width,
    )
    result = [d for d, ok in zip(selected, keep) if ok]
    return result, {
        "ball_invalid": len(detections) - len(valid),
        "ball_static_background": len(valid) - len(candidates),
        "ball_same_frame": len(candidates) - len(selected),
        "ball_physics_outlier": len(selected) - len(result),
    }


def _robust_local_poly_predict_zero(tt, xs, ys, poly_deg=2):
    """Predict (x, y) at dt=0 via a robust local polynomial fit resistant to
    single/edge outliers in the neighbor window.

    Uses exact Sherman-Morrison leave-one-out initialization (which neutralizes
    high-leverage edge outliers that mask themselves in plain OLS) followed by
    Tukey biweight IRLS so all clean inliers contribute with full efficiency.
    """
    m = len(tt)
    if m < poly_deg + 1 or len(np.unique(tt)) < poly_deg + 1:
        return None
    t_scale = max(float(np.max(np.abs(tt))), 1.0)
    u = tt / t_scale
    X = np.vander(u, N=poly_deg + 1, increasing=True)
    XtX = X.T @ X
    if np.linalg.cond(XtX) > 1e12:
        return None
    pinv = np.linalg.pinv(XtX)
    bx_ols = pinv @ (X.T @ xs)
    by_ols = pinv @ (X.T @ ys)
    ex_ols = xs - X @ bx_ols
    ey_ols = ys - X @ by_ols
    best_bx, best_by = bx_ols, by_ols
    best_r = np.hypot(ex_ols, ey_ols)

    if m >= poly_deg + 2:
        PXt = pinv @ X.T
        H_diag = np.einsum("ij,ji->i", X, PXt)
        best_med = float(np.median(best_r))
        for k in range(m):
            denom = 1.0 - H_diag[k]
            if denom <= 1e-6:
                continue
            step = PXt[:, k] / denom
            bx_k = bx_ols - step * ex_ols[k]
            by_k = by_ols - step * ey_ols[k]
            rk = np.hypot(xs - X @ bx_k, ys - X @ by_k)
            med_k = float(np.median(rk))
            if med_k < best_med:
                best_med = med_k
                best_bx, best_by, best_r = bx_k, by_k, rk

    bx, by, r = best_bx, best_by, best_r
    for _ in range(5):
        med = float(np.median(r))
        scale = max(1.4826 * med, 1e-3)
        z = r / (4.685 * scale)
        w = np.where(z < 1.0, (1.0 - z * z) ** 2, 0.0)
        if np.count_nonzero(w > 1e-6) < poly_deg + 1:
            break
        XtWX = X.T @ (w[:, None] * X)
        if np.linalg.cond(XtWX) > 1e12:
            break
        bx = np.linalg.solve(XtWX, X.T @ (w * xs))
        by = np.linalg.solve(XtWX, X.T @ (w * ys))
        r = np.hypot(xs - X @ bx, ys - X @ by)

    return float(bx[0]), float(by[0])


def gate_outliers_time_aware(points_px, frames, *, window_frames=9,
                             max_gap_frames=6, max_resid_px=None, poly_deg=2,
                             min_resid_px=0.0):
    """Time-aware local degree-2 polynomial residual filter in 2D
    image space using ACTUAL source frame indices `frames`.

    Segments detections whenever consecutive frames differ by more than
    `max_gap_frames` so long occlusions do not distort polynomial fits across
    unrelated flights. Evaluates each point against a robust leave-self-out
    polynomial fit over neighbors within `|frame[j] - frame[i]| <= window_frames // 2`
    in the same temporal segment. A pixel floor on the adaptive threshold
    avoids treating normal localization noise as an outlier on smooth clips.
    """
    pts = np.asarray(points_px, float)
    frs = np.asarray(frames, float)
    n = len(pts)
    if len(frs) != n:
        raise ValueError(f"frames length ({len(frs)}) != points_px length ({n})")
    keep = np.ones(n, bool)
    if n == 0:
        return keep
    valid = np.isfinite(pts).all(axis=1) & np.isfinite(frs)
    keep[~valid] = False

    # Partition into contiguous temporal segments separated by gaps > max_gap_frames
    segments = []
    cur = []
    last_f = None
    for idx in range(n):
        if not valid[idx]:
            if cur:
                segments.append(cur)
                cur = []
                last_f = None
            continue
        fi = frs[idx]
        if last_f is not None and (fi - last_f > max_gap_frames or fi < last_f):
            segments.append(cur)
            cur = [idx]
        else:
            cur.append(idx)
        last_f = fi
    if cur:
        segments.append(cur)

    half_win = float(window_frames) / 2.0
    resid = np.full(n, np.nan)
    for seg in segments:
        seg_arr = np.asarray(seg, dtype=int)
        seg_f = frs[seg_arr]
        # Each segment is sorted. Avoid a full-segment scan per frame on long matches.
        starts = np.searchsorted(seg_f, seg_f - half_win, side="left")
        stops = np.searchsorted(seg_f, seg_f + half_win, side="right")
        for idx, start, stop in zip(seg_arr, starts, stops):
            fi = frs[idx]
            neighbors = seg_arr[start:stop]
            in_win = neighbors[neighbors != idx]
            if len(in_win) < poly_deg + 1:
                continue
            tt = frs[in_win] - fi
            pred = _robust_local_poly_predict_zero(
                tt, pts[in_win, 0], pts[in_win, 1], poly_deg=poly_deg
            )
            if pred is None:
                continue
            rx, ry = pred
            resid[idx] = np.hypot(pts[idx, 0] - rx, pts[idx, 1] - ry)

    if max_resid_px is None:
        r = resid[np.isfinite(resid)]
        if len(r):
            med = np.median(r)
            mad = np.median(np.abs(r - med)) + 1e-6
            max_resid_px = max(min_resid_px, med + 4.0 * 1.4826 * mad)
        else:
            max_resid_px = np.inf
    keep[np.isfinite(resid) & (resid > max_resid_px)] = False
    return keep


def _detours(pts, fr, keep, fps, width):
    """One or two measurements that jump away and return to a supported flight."""
    idx = np.flatnonzero(keep)
    if len(idx) < 5 or fps <= 0 or width <= 0:
        return []
    p, t = pts[idx], fr[idx]
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    dt = np.diff(t)
    result = []
    for i in np.flatnonzero(steps > .15 * width) + 1:
        if i < 2:
            continue
        for n in (1, 2):
            j = i + n
            if j + 1 >= len(t):
                break
            if (steps[j - 1] <= .15 * width or (n == 2 and steps[i] > .04 * width)
                    or not np.all(dt[i-2:j+1] > 0)
                    or max(dt[i-1], dt[j-1]) > .12 * fps
                    or max(dt[i-2], dt[j]) > .05 * fps
                    or t[j] - t[i-1] > .25 * fps
                    or max(steps[i-2], steps[j]) > .045 * width
                    or np.linalg.norm(p[j] - p[i-1]) > .10 * width):
                continue
            # Fast travel is plausible at a contact. Reject only when BOTH
            # outer legs contradict the excursion, even with localization noise.
            left = p[i-1] + (p[i-1] - p[i-2]) * dt[i-1] / dt[i-2]
            right = p[j] + (p[j] - p[j+1]) * dt[j-1] / dt[j]
            if min(np.linalg.norm(left - p[i]), np.linalg.norm(right - p[j-1])) > .12 * width:
                result.extend(idx[i:j])
                break
    return sorted(set(result))


def gate_v4c_points(points_px, frames, *, fps, stride, frame_width, detours=None):
    """Preserve sharp contacts when BOTH flight legs predict the same vertex."""
    pts = np.asarray(points_px, dtype=float)
    fr = np.asarray(frames, dtype=float)
    keep = gate_outliers_time_aware(
        pts, fr, window_frames=8 * stride + 1,
        max_gap_frames=6 * stride, min_resid_px=.01 * frame_width)
    # Freeze the mask: a restored point must not justify its neighbor.
    original = keep.copy()
    for i in np.flatnonzero(~original):
        if i < 2 or i + 2 >= len(fr):
            continue
        if not (original[i-2:i].all() and original[i+1:i+3].all()):
            continue
        dt = np.diff(fr[i-2:i+3])
        if not np.all((dt > 0) & (dt <= 2 * stride)):
            continue
        incoming = (pts[i-1] - pts[i-2]) / dt[0]
        outgoing = (pts[i+2] - pts[i+1]) / dt[3]
        if max(np.linalg.norm(incoming), np.linalg.norm(outgoing)) * fps > 3.5 * frame_width:
            continue
        predicted_left = pts[i-1] + incoming * dt[1]
        predicted_right = pts[i+1] - outgoing * dt[2]
        tolerance = max(3., .006 * frame_width)
        if (np.linalg.norm(predicted_left - pts[i]) <= tolerance
                and np.linalg.norm(predicted_right - pts[i]) <= tolerance):
            keep[i] = True
    dropped = _detours(pts, fr, keep, fps, frame_width)
    if dropped:
        keep[dropped] = False
        if detours is not None:
            detours.extend(int(fr[j]) for j in dropped)
    return keep


if __name__ == "__main__":
    phys = VolleyballPhysics()
    # Topspin jump serve sanity check
    p0 = np.array([0.0, 0.0, 2.6])
    v0 = np.array([16.0, 0.5, 4.0])
    spin = np.array([0.0, -60.0, 0.0])  # topspin about lateral axis
    t, pos, vel = simulate_trajectory(p0, v0, spin, phys, fps=120, net_x=9.0)
    print(f"[sim]  frames={len(t)} landing={pos[-1].round(2)} tof={t[-1]:.3f}s")

    rng = np.random.default_rng(0)
    s = slice(0, len(t), 4)
    noisy = pos[s] + rng.normal(0, 0.02, pos[s].shape)
    fit = fit_trajectory_3d(t[s], noisy, phys, fit_spin=False)
    print(f"[fit]  launch={fit['launch_speed_kmh']} km/h  rmse={fit['fit_rmse_m']} m "
          f"apex={fit['apex_height_m']} m  landing={fit['landing_xyz_m']}")
    assert abs(fit["launch_speed_ms"] - np.linalg.norm(v0)) < 0.5, "fit off"

    # Image-space gate + gap-fill demo (fake pixels)
    px = np.stack([pos[:, 0] * 40 + 320, 720 - pos[:, 2] * 40], axis=1)
    px[30] += [60, -40]      # outlier
    px[50:58] = np.nan       # occlusion
    keep = gate_outliers(px, window=9)
    filled, was = interpolate_gaps(px, max_gap=12)
    print(f"[gate] flagged={int((~keep).sum())}  [fill] filled={int(was.sum())} frames")
    assert not keep[30] and was[50], "gate/fill failed"
    print("OK")
