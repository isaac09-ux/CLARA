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
import math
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


def _inv3x3_sym(a00, a01, a02, a11, a12, a22):
    """Exact analytic inverse of a 3x3 symmetric matrix; None if singular/ill-conditioned."""
    c00 = a11 * a22 - a12 * a12
    c01 = -(a01 * a22 - a12 * a02)
    c02 = a01 * a12 - a11 * a02
    c11 = a00 * a22 - a02 * a02
    c12 = -(a00 * a12 - a01 * a02)
    c22 = a00 * a11 - a01 * a01
    det = a00 * c00 + a01 * c01 + a02 * c02
    frob2 = a00 * a00 + a11 * a11 + a22 * a22 + 2.0 * (a01 * a01 + a02 * a02 + a12 * a12)
    if frob2 <= 0.0 or det <= 1e-12 * (frob2 * math.sqrt(frob2)):
        return None
    inv_det = 1.0 / det
    return (
        c00 * inv_det, c01 * inv_det, c02 * inv_det,
        c11 * inv_det, c12 * inv_det, c22 * inv_det,
    )


def _fast_median_small(vals):
    """Exact median on small Python sequences without NumPy dispatch overhead."""
    s = sorted(vals)
    n = len(s)
    mid = n >> 1
    if n & 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _fit_line_predict_zero(tt_list, xs_list, ys_list):
    """Linear OLS predictor at dt=0 (1+ DOF even for m=3, safe at one-sided edges)."""
    m = len(tt_list)
    if m < 2:
        return None
    s0 = float(m)
    s1 = sum(tt_list)
    s2 = sum(t * t for t in tt_list)
    det = s0 * s2 - s1 * s1
    if abs(det) <= 1e-12:
        return None
    bx0 = sum(xs_list)
    bx1 = sum(t * x for t, x in zip(tt_list, xs_list))
    by0 = sum(ys_list)
    by1 = sum(t * y for t, y in zip(tt_list, ys_list))
    return (s2 * bx0 - s1 * bx1) / det, (s2 * by0 - s1 * by1) / det


def _linear_subset_sse(tt_list, xs_list, ys_list, drop_k):
    """Degree-1 SSE over m-1 points excluding `drop_k` (disambiguates m=4 LOO where deg-2 has 0 DOF)."""
    s0 = s1 = s2 = bx0 = bx1 = by0 = by1 = 0.0
    for j in range(len(tt_list)):
        if j == drop_k:
            continue
        t = tt_list[j]
        s0 += 1.0
        s1 += t
        s2 += t * t
        bx0 += xs_list[j]
        bx1 += t * xs_list[j]
        by0 += ys_list[j]
        by1 += t * ys_list[j]
    det = s0 * s2 - s1 * s1
    if abs(det) <= 1e-12:
        return float("inf")
    ax0 = (s2 * bx0 - s1 * bx1) / det
    ax1 = (-s1 * bx0 + s0 * bx1) / det
    ay0 = (s2 * by0 - s1 * by1) / det
    ay1 = (-s1 * by0 + s0 * by1) / det
    sse = 0.0
    for j in range(len(tt_list)):
        if j == drop_k:
            continue
        t = tt_list[j]
        dx = xs_list[j] - (ax0 + ax1 * t)
        dy = ys_list[j] - (ay0 + ay1 * t)
        sse += dx * dx + dy * dy
    return sse


def _robust_poly2_predict_zero_fast(tt_list, xs_list, ys_list, clean_thresh_px=4.0):
    """Closed-form 3x3 symmetric robust degree-2 predictor at dt=0 (zero SVD/LAPACK).

    - Uses OLS early-exit when all neighbor residuals are already tiny (`<= clean_thresh_px`).
    - For `m == 3` (0 DOF in deg-2), uses linear fit (1 DOF) so a single outlier cannot hide.
    - For `m == 4` (where every 3-pt LOO subset has med==0 in deg-2), identifies the outlier
      using 3-pt linear SSE (1 DOF) before fitting the 3 clean inliers.
    - For `m >= 5`, uses exact Sherman-Morrison LOO + 5 Tukey biweight IRLS iterations.
    """
    m = len(tt_list)
    if m < 3:
        return None
    if m == 3:
        if len(set(tt_list)) < 3:
            return None
        return _fit_line_predict_zero(tt_list, xs_list, ys_list)

    t_scale = max(max(abs(t) for t in tt_list), 1.0)
    inv_s = 1.0 / t_scale
    u = [t * inv_s for t in tt_list]
    u2 = [ui * ui for ui in u]

    s0 = float(m)
    s1 = sum(u)
    s2 = sum(u2)
    s3 = sum(ui * u2i for ui, u2i in zip(u, u2))
    s4 = sum(u2i * u2i for u2i in u2)

    inv = _inv3x3_sym(s0, s1, s2, s2, s3, s4)
    if inv is None:
        return None
    i00, i01, i02, i11, i12, i22 = inv

    bx0 = sum(xs_list)
    bx1 = sum(ui * xi for ui, xi in zip(u, xs_list))
    bx2 = sum(u2i * xi for u2i, xi in zip(u2, xs_list))
    by0 = sum(ys_list)
    by1 = sum(ui * yi for ui, yi in zip(u, ys_list))
    by2 = sum(u2i * yi for u2i, yi in zip(u2, ys_list))

    cx0 = i00 * bx0 + i01 * bx1 + i02 * bx2
    cx1 = i01 * bx0 + i11 * bx1 + i12 * bx2
    cx2 = i02 * bx0 + i12 * bx1 + i22 * bx2

    cy0 = i00 * by0 + i01 * by1 + i02 * by2
    cy1 = i01 * by0 + i11 * by1 + i12 * by2
    cy2 = i02 * by0 + i12 * by1 + i22 * by2

    ex = [xi - (cx0 + cx1 * ui + cx2 * u2i) for xi, ui, u2i in zip(xs_list, u, u2)]
    ey = [yi - (cy0 + cy1 * ui + cy2 * u2i) for yi, ui, u2i in zip(ys_list, u, u2)]
    r = [math.hypot(exi, eyi) for exi, eyi in zip(ex, ey)]

    if max(r) <= clean_thresh_px:
        return cx0, cy0

    if m == 4:
        # Every 3-pt LOO deg-2 fit has 0 residual; disambiguate the outlier via 3-pt linear SSE.
        best_k = min(range(4), key=lambda k: _linear_subset_sse(tt_list, xs_list, ys_list, k))
        sub_t = [tt_list[j] for j in range(4) if j != best_k]
        sub_x = [xs_list[j] for j in range(4) if j != best_k]
        sub_y = [ys_list[j] for j in range(4) if j != best_k]
        if min(sub_t) < 0.0 < max(sub_t):
            # Exact deg-2 on the 3 clean bilateral inliers
            ts3 = max(max(abs(t) for t in sub_t), 1.0)
            u3 = [t / ts3 for t in sub_t]
            q3 = [ui * ui for ui in u3]
            inv3 = _inv3x3_sym(
                3.0, sum(u3), sum(q3), sum(q3),
                sum(a * b for a, b in zip(u3, q3)), sum(b * b for b in q3),
            )
            if inv3 is not None:
                j00, j01, j02, _, _, _ = inv3
                px = j00 * sum(sub_x) + j01 * sum(a * b for a, b in zip(u3, sub_x)) + j02 * sum(a * b for a, b in zip(q3, sub_x))
                py = j00 * sum(sub_y) + j01 * sum(a * b for a, b in zip(u3, sub_y)) + j02 * sum(a * b for a, b in zip(q3, sub_y))
                return px, py
        return _fit_line_predict_zero(sub_t, sub_x, sub_y)

    best_cx = (cx0, cx1, cx2)
    best_cy = (cy0, cy1, cy2)
    best_r = r
    best_med = _fast_median_small(r)
    for k in range(m):
        uk = u[k]
        u2k = u2[k]
        p0 = i00 + i01 * uk + i02 * u2k
        p1 = i01 + i11 * uk + i12 * u2k
        p2 = i02 + i12 * uk + i22 * u2k
        h_kk = p0 + uk * p1 + u2k * p2
        denom = 1.0 - h_kk
        if denom <= 1e-6:
            continue
        inv_d = 1.0 / denom
        exk = ex[k] * inv_d
        eyk = ey[k] * inv_d
        kx0, kx1, kx2 = cx0 - p0 * exk, cx1 - p1 * exk, cx2 - p2 * exk
        ky0, ky1, ky2 = cy0 - p0 * eyk, cy1 - p1 * eyk, cy2 - p2 * eyk
        rk = [
            math.hypot(xi - (kx0 + kx1 * ui + kx2 * u2i), yi - (ky0 + ky1 * ui + ky2 * u2i))
            for xi, yi, ui, u2i in zip(xs_list, ys_list, u, u2)
        ]
        med_k = _fast_median_small(rk)
        if med_k < best_med:
            best_med = med_k
            best_cx = (kx0, kx1, kx2)
            best_cy = (ky0, ky1, ky2)
            best_r = rk

    cx0, cx1, cx2 = best_cx
    cy0, cy1, cy2 = best_cy
    r = best_r
    for _ in range(5):
        med = _fast_median_small(r)
        scale = max(1.4826 * med, 1e-3)
        inv_c = 1.0 / (4.685 * scale)
        w0 = w1 = w2 = w3 = w4 = 0.0
        wx0 = wx1 = wx2 = 0.0
        wy0 = wy1 = wy2 = 0.0
        active = 0
        for ri, ui, u2i, xi, yi in zip(r, u, u2, xs_list, ys_list):
            z = ri * inv_c
            if z < 1.0:
                t = 1.0 - z * z
                wi = t * t
                if wi > 1e-6:
                    active += 1
                w0 += wi
                wu = wi * ui
                wu2 = wi * u2i
                w1 += wu
                w2 += wu2
                w3 += wu * u2i
                w4 += wu2 * u2i
                wx0 += wi * xi
                wx1 += wu * xi
                wx2 += wu2 * xi
                wy0 += wi * yi
                wy1 += wu * yi
                wy2 += wu2 * yi
        if active < 3:
            break
        winv = _inv3x3_sym(w0, w1, w2, w2, w3, w4)
        if winv is None:
            break
        j00, j01, j02, j11, j12, j22 = winv
        cx0 = j00 * wx0 + j01 * wx1 + j02 * wx2
        cx1 = j01 * wx0 + j11 * wx1 + j12 * wx2
        cx2 = j02 * wx0 + j12 * wx1 + j22 * wx2
        cy0 = j00 * wy0 + j01 * wy1 + j02 * wy2
        cy1 = j01 * wy0 + j11 * wy1 + j12 * wy2
        cy2 = j02 * wy0 + j12 * wy1 + j22 * wy2
        r = [
            math.hypot(xi - (cx0 + cx1 * ui + cx2 * u2i), yi - (cy0 + cy1 * ui + cy2 * u2i))
            for xi, yi, ui, u2i in zip(xs_list, ys_list, u, u2)
        ]

    return float(cx0), float(cy0)


def _robust_local_poly_predict_zero(tt, xs, ys, poly_deg=2):
    """Predict (x, y) at dt=0 via a robust local polynomial fit resistant to
    single/edge outliers in the neighbor window.

    Uses closed-form 3x3 symmetric normal equations + OLS early-exit for the
    production `poly_deg == 2` path (~30x faster than SVD-based cond/pinv),
    falling back to generic Vandermonde linear algebra for other degrees.
    """
    if poly_deg == 2:
        tt_list = tt.tolist() if isinstance(tt, np.ndarray) else list(tt)
        xs_list = xs.tolist() if isinstance(xs, np.ndarray) else list(xs)
        ys_list = ys.tolist() if isinstance(ys, np.ndarray) else list(ys)
        return _robust_poly2_predict_zero_fast(tt_list, xs_list, ys_list)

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
                             min_resid_px=0.0, _valid_mask=None):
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
    if _valid_mask is not None:
        valid = valid & np.asarray(_valid_mask, dtype=bool)
    keep[~valid] = False

    # Partition into contiguous temporal segments separated by gaps > max_gap_frames
    segments = []
    cur = []
    last_f = None
    fs_all = frs.tolist()
    for idx in np.flatnonzero(valid).tolist():
        fi = fs_all[idx]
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
    xs_all = pts[:, 0].tolist()
    ys_all = pts[:, 1].tolist()
    use_fast_poly2 = (poly_deg == 2)

    for seg in segments:
        seg_arr = np.asarray(seg, dtype=int)
        seg_f = frs[seg_arr]
        starts = np.searchsorted(seg_f, seg_f - half_win, side="left").tolist()
        stops = np.searchsorted(seg_f, seg_f + half_win, side="right").tolist()
        for idx, start, stop in zip(seg, starts, stops):
            fi = fs_all[idx]
            if use_fast_poly2:
                tt_b = []
                xb = []
                yb = []
                has_l = False
                has_r = False
                for p_i in range(start, stop):
                    j = seg[p_i]
                    if j == idx:
                        continue
                    dt = fs_all[j] - fi
                    if dt < 0.0:
                        has_l = True
                    else:
                        has_r = True
                    tt_b.append(dt)
                    xb.append(xs_all[j])
                    yb.append(ys_all[j])
                if len(tt_b) < 3:
                    continue
                xi, yi = xs_all[idx], ys_all[idx]
                if not has_l or not has_r:
                    # One-sided segment edge: take min(linear, poly2) to prevent quadratic edge blowup.
                    edge_t = tt_b[:3] if not has_l else tt_b[-3:]
                    edge_x = xb[:3] if not has_l else xb[-3:]
                    edge_y = yb[:3] if not has_l else yb[-3:]
                    pl = _fit_line_predict_zero(edge_t, edge_x, edge_y)
                    pp = _robust_poly2_predict_zero_fast(tt_b, xb, yb)
                    err_l = math.hypot(xi - pl[0], yi - pl[1]) if pl is not None else float("inf")
                    err_p = math.hypot(xi - pp[0], yi - pp[1]) if pp is not None else float("inf")
                    best_e = min(err_l, err_p)
                    if math.isfinite(best_e):
                        resid[idx] = best_e
                else:
                    pred = _robust_poly2_predict_zero_fast(tt_b, xb, yb)
                    if pred is not None:
                        resid[idx] = math.hypot(xi - pred[0], yi - pred[1])
            else:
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
                resid[idx] = math.hypot(xs_all[idx] - rx, ys_all[idx] - ry)

    if max_resid_px is None:
        r = resid[np.isfinite(resid)]
        if len(r):
            med = float(np.median(r))
            mad = float(np.median(np.abs(r - med))) + 1e-6
            max_resid_px = max(min_resid_px, med + 4.0 * 1.4826 * mad)
        else:
            max_resid_px = np.inf
    keep[np.isfinite(resid) & (resid > max_resid_px)] = False
    return keep


def _gross_outlier_mask(pts, frs, valid_mask, *, fps, stride, frame_width):
    """O(N) kinematic consensus pre-screen before poly2 fitting.

    Rejects unmistakable gross jumps that exceed physical volleyball speed
    from both the local temporal window median and every nearby frame so that
    1-2 gross outliers never poison neighboring true ball measurements.
    """
    keep = np.asarray(valid_mask, dtype=bool).copy()
    idx_valid = np.flatnonzero(keep)
    m = len(idx_valid)
    if m < 3 or fps <= 0 or frame_width <= 0:
        return keep

    half_win = max(4.0 * float(stride), 0.08 * float(fps))
    max_speed_px_f = (3.5 * float(frame_width)) / float(fps)
    reach_med = max_speed_px_f * half_win + 0.04 * float(frame_width)
    margin_pair = 0.025 * float(frame_width)

    vf = frs[idx_valid].tolist()
    vx = pts[idx_valid, 0].tolist()
    vy = pts[idx_valid, 1].tolist()
    idx_list = idx_valid.tolist()

    lo = 0
    hi = 0
    for i in range(m):
        fi = vf[i]
        while lo < m and vf[lo] < fi - half_win:
            lo += 1
        while hi < m and vf[hi] <= fi + half_win:
            hi += 1
        cnt = hi - lo
        if cnt < 3:
            continue
        xi, yi = vx[i], vy[i]
        if cnt >= 4:
            mx = _fast_median_small(vx[lo:hi])
            my = _fast_median_small(vy[lo:hi])
            if math.hypot(xi - mx, yi - my) > reach_med:
                keep[idx_list[i]] = False
                continue
        supported = False
        for j in range(lo, hi):
            if j == i:
                continue
            dt = abs(vf[j] - fi)
            if dt <= 0.0:
                continue
            if math.hypot(xi - vx[j], yi - vy[j]) <= max_speed_px_f * dt + margin_pair:
                supported = True
                break
        if not supported:
            keep[idx_list[i]] = False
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
    """Preserve sharp contacts when flight legs support the vertex while filtering outliers fast."""
    pts = np.asarray(points_px, dtype=float)
    fr = np.asarray(frames, dtype=float)
    n = len(pts)
    if n == 0:
        return np.ones(0, dtype=bool)
    valid = np.isfinite(pts).all(axis=1) & np.isfinite(fr)

    # Pass 0a: detect 1-2 frame detours first so they are reported in `detours`
    # AND removed before poly2 fitting so they never poison adjacent flight points.
    early_detours = _detours(pts, fr, valid, fps, frame_width)
    pre_valid = valid.copy()
    if early_detours:
        pre_valid[early_detours] = False

    # Pass 0b: remove unmistakable gross kinematic jumps before poly2 fitting.
    pass0_valid = _gross_outlier_mask(
        pts, fr, pre_valid, fps=fps, stride=stride, frame_width=frame_width
    )

    # Pass 1: fast time-aware robust local poly2 MAD gate over gross-clean points.
    keep = gate_outliers_time_aware(
        pts, fr, window_frames=8 * stride + 1,
        max_gap_frames=6 * stride, min_resid_px=.01 * frame_width,
        _valid_mask=pass0_valid,
    )

    # Pass 2: freeze mask and restore sharp contacts & immediate c+-1 leg points
    # supported by incoming/outgoing flight legs (never restore Pass-0 gross jumps).
    original = keep.copy()
    kept_idx = np.flatnonzero(original)
    if len(kept_idx) >= 4:
        xs_all = pts[:, 0].tolist()
        ys_all = pts[:, 1].tolist()
        fs_all = fr.tolist()
        max_speed = 3.5 * float(frame_width)
        tol_vertex = max(4.0, 0.008 * float(frame_width))
        tol_leg = max(3.5, 0.005 * float(frame_width))
        max_dt_leg = 3.0 * float(stride)

        for i in np.flatnonzero((~original) & pass0_valid).tolist():
            pos = int(np.searchsorted(kept_idx, i))
            if pos < 2 or pos + 2 > len(kept_idx):
                continue
            l1, l2 = int(kept_idx[pos - 2]), int(kept_idx[pos - 1])
            r1, r2 = int(kept_idx[pos]), int(kept_idx[pos + 1])
            dt_l0 = fs_all[l2] - fs_all[l1]
            dt_l1 = fs_all[i] - fs_all[l2]
            dt_r1 = fs_all[r1] - fs_all[i]
            dt_r0 = fs_all[r2] - fs_all[r1]
            if not (0.0 < dt_l0 <= max_dt_leg and 0.0 < dt_l1 <= max_dt_leg
                    and 0.0 < dt_r1 <= max_dt_leg and 0.0 < dt_r0 <= max_dt_leg):
                continue
            v_in_x = (xs_all[l2] - xs_all[l1]) / dt_l0
            v_in_y = (ys_all[l2] - ys_all[l1]) / dt_l0
            v_out_x = (xs_all[r2] - xs_all[r1]) / dt_r0
            v_out_y = (ys_all[r2] - ys_all[r1]) / dt_r0
            if max(math.hypot(v_in_x, v_in_y), math.hypot(v_out_x, v_out_y)) * float(fps) > max_speed:
                continue
            xi, yi = xs_all[i], ys_all[i]
            err_l = math.hypot(xs_all[l2] + v_in_x * dt_l1 - xi, ys_all[l2] + v_in_y * dt_l1 - yi)
            err_r = math.hypot(xs_all[r1] - v_out_x * dt_r1 - xi, ys_all[r1] - v_out_y * dt_r1 - yi)
            if err_l <= tol_vertex and err_r <= tol_vertex:
                keep[i] = True
            elif min(err_l, err_r) <= tol_leg:
                if err_l <= err_r and pos >= 3:
                    l0 = int(kept_idx[pos - 3])
                    if 0.0 < fs_all[l1] - fs_all[l0] <= max_dt_leg:
                        pq = _robust_poly2_predict_zero_fast(
                            [fs_all[l0] - fs_all[i], fs_all[l1] - fs_all[i], fs_all[l2] - fs_all[i]],
                            [xs_all[l0], xs_all[l1], xs_all[l2]],
                            [ys_all[l0], ys_all[l1], ys_all[l2]],
                            clean_thresh_px=1e9,
                        )
                        if pq is not None and math.hypot(xi - pq[0], yi - pq[1]) <= tol_vertex:
                            keep[i] = True
                elif err_r < err_l and pos + 3 <= len(kept_idx):
                    r3 = int(kept_idx[pos + 2])
                    if 0.0 < fs_all[r3] - fs_all[r2] <= max_dt_leg:
                        pq = _robust_poly2_predict_zero_fast(
                            [fs_all[r1] - fs_all[i], fs_all[r2] - fs_all[i], fs_all[r3] - fs_all[i]],
                            [xs_all[r1], xs_all[r2], xs_all[r3]],
                            [ys_all[r1], ys_all[r2], ys_all[r3]],
                            clean_thresh_px=1e9,
                        )
                        if pq is not None and math.hypot(xi - pq[0], yi - pq[1]) <= tol_vertex:
                            keep[i] = True

    late_detours = _detours(pts, fr, keep, fps, frame_width)
    if late_detours:
        keep[late_detours] = False
    all_detours = sorted(set(early_detours) | set(late_detours))
    if all_detours and detours is not None:
        detours.extend(int(fr[j]) for j in all_detours)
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
