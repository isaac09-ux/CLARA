"""
ball_3d_monocular.py

Closes the monocular 3D ball reconstruction TODO. Bridges:
  - court_geometric_calibration: camera pose (K, rvec, tvec) + ray back-projection
  - ball_trajectory_physics: drag+Magnus flight dynamics

Given ball PIXEL detections over time + a single calibrated camera, recover the
metric 3D launch state by fitting the physics so the simulated trajectory's
REPROJECTION matches the detected pixels. Gravity (a known absolute
acceleration) fixes the metric scale that pure monocular SfM would lack.

Observability caveat: depth is poorly constrained when the ball moves mostly
toward/away from the camera (near edge-on). The fit reports rmse_px and an
`observable` flag (Jacobian conditioning); do NOT trust metrics when False.
"""
from __future__ import annotations
import numpy as np
import cv2
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

# CLARA flat layout: ambos módulos viven en src/ junto a éste.
from ball_trajectory_physics import (
    VolleyballPhysics, ball_acceleration, simulate_trajectory, trajectory_metrics)
from court_geometric_calibration import backproject_pixel_to_ray


def _simulate_at_times(p0, v0, spin, phys, times):
    def rhs(t, y):
        a = ball_acceleration(y[3:], spin, phys)
        return [y[3], y[4], y[5], a[0], a[1], a[2]]
    y0 = np.concatenate([p0, v0])
    sol = solve_ivp(rhs, (float(times[0]), float(times[-1]) + 1e-3), y0,
                    t_eval=times, rtol=1e-7, atol=1e-9, max_step=1.0 / 240)
    return sol.y[:3].T if sol.y.shape[1] == len(times) else None


def _project(points3d, K, rvec, tvec):
    pts = np.asarray(points3d, float).reshape(-1, 1, 3)
    img, _ = cv2.projectPoints(pts, np.asarray(rvec, float), np.asarray(tvec, float),
                               np.asarray(K, float), None)
    return img.reshape(-1, 2)


def _ray_plane_init(times, pixels, K, rvec, tvec, h0):
    """Rough init: back-project first two detections onto horizontal plane z=h0."""
    p3 = []
    for i in (0, 1):
        c, d = backproject_pixel_to_ray(pixels[i], K, rvec, tvec)
        if abs(d[2]) < 1e-6:
            return None, None
        lam = (h0 - c[2]) / d[2]
        if lam <= 0:
            return None, None
        p3.append(c + lam * d)
    return p3[0], (p3[1] - p3[0]) / max(times[1] - times[0], 1e-3)


def fit_ball_monocular(times, pixels, K, rvec, tvec, phys=None, fit_spin=False,
                       init_heights=(1.0, 2.0, 3.0), rmse_gate_px=6.0,
                       cond_gate=1e8):
    """
    Recover metric 3D launch state from monocular pixel detections + camera pose.
    times[N], pixels[N,2] (NaN rows dropped). Returns dict (launch state, rmse_px,
    observability, scouting metrics) or None if all inits fail.
    """
    phys = phys or VolleyballPhysics()
    times = np.asarray(times, float)
    pixels = np.asarray(pixels, float)
    valid = np.isfinite(pixels).all(axis=1)
    times, pixels = times[valid], pixels[valid]
    if len(times) < 4:
        return None
    t0 = float(times[0]); times = times - t0
    K = np.asarray(K, float)

    def residual(theta):
        p0, v0 = theta[:3], theta[3:6]
        spin = theta[6:9] if fit_spin else np.zeros(3)
        pos = _simulate_at_times(p0, v0, spin, phys, times)
        if pos is None:
            return np.full(pixels.size, 1e4)
        return (_project(pos, K, rvec, tvec) - pixels).ravel()

    best = None
    for h0 in init_heights:
        p0i, v0i = _ray_plane_init(times, pixels, K, rvec, tvec, h0)
        if p0i is None:
            continue
        theta0 = (np.concatenate([p0i, v0i, np.zeros(3)]) if fit_spin
                  else np.concatenate([p0i, v0i]))
        try:
            res = least_squares(residual, theta0, method="lm", max_nfev=300)
        except Exception:
            continue
        rmse = float(np.sqrt(np.mean(res.fun ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, res)
    if best is None:
        return None

    rmse, res = best
    p0, v0 = res.x[:3], res.x[3:6]
    spin = res.x[6:9] if fit_spin else np.zeros(3)
    try:
        cond = float(np.linalg.cond(res.jac.T @ res.jac))
    except Exception:
        cond = float("inf")
    observable = bool(cond < cond_gate and rmse < rmse_gate_px)

    t_l, pos_l, vel_l = simulate_trajectory(p0, v0, spin, phys, fps=240.0,
                                            max_t=6.0, stop_at_floor=True)
    out = {
        "launch_position_m": [round(c, 3) for c in p0],
        "launch_velocity_ms": [round(c, 3) for c in v0],
        "spin_rad_s": [round(c, 2) for c in spin],
        "rmse_px": round(rmse, 3),
        "condition_number": cond,
        "observable": observable,
        "t0_s": t0,
    }
    out.update(trajectory_metrics(t_l, pos_l, vel_l))
    return out


if __name__ == "__main__":
    from court_geometric_calibration import approx_intrinsics_from_fov
    phys = VolleyballPhysics()
    W, Himg = 1280, 720
    K = approx_intrinsics_from_fov((W, Himg), 67.0)
    rvec = np.array([1.2, 0.05, 0.02]); tvec = np.array([-4.5, -2.0, 16.0])
    # Truth: arc with strong vertical + lateral motion (good observability)
    p0_true = np.array([2.0, 2.0, 2.6]); v0_true = np.array([3.0, 6.0, 5.0])
    t, pos, vel = simulate_trajectory(p0_true, v0_true, np.zeros(3), phys,
                                      fps=120, stop_at_floor=True)
    px = _project(pos, K, rvec, tvec)
    rng = np.random.default_rng(0)
    px_noisy = px + rng.normal(0, 1.0, px.shape)  # 1 px detection noise
    fit = fit_ball_monocular(t, px_noisy, K, rvec, tvec, phys)
    assert fit is not None, "fit returned None"
    print(f"[mono] launch={fit['launch_speed_kmh']} km/h rmse={fit['rmse_px']}px "
          f"obs={fit['observable']} landing={fit['landing_xyz_m']}")
    err = abs(fit["launch_speed_ms"] - float(np.linalg.norm(v0_true)))
    print(f"[mono] speed err={err:.2f} m/s")
    assert err < 1.0 and fit["observable"], "monocular fit failed"
    print("OK")
