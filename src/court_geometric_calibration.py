"""
court_geometric_calibration.py

Geometric court calibration for CLARA, built for MULTIUSE gyms where
segmentation-based calibration fails on overlapping court lines.

Strategy (in order of reliability):
  TIER 1 - Assisted correspondences (RELIABLE, recommended):
      One-time human-clicked known court points per FIXED camera ->
      robust homography (image<->metric court) and, with intrinsics,
      full camera pose via PnP. Cache per camera; automatic thereafter.
  TIER 2 - Line-guided refinement (multiuse-robust):
      Use the Tier-1 homography as a PRIOR: reproject expected volleyball
      court lines, match only nearby detected lines (rejects basketball /
      other lines geometrically), refine corners to line intersections.
  TIER 3 - Vanishing-point auto-init (OPPORTUNISTIC, caveated):
      Automatic orientation estimate. In multiuse it CANNOT disambiguate
      which lines are the volleyball court on its own — only reliable in
      single-court gyms or as a sanity check on top of the prior.

Honest note on the BALL bridge: PnP gives camera pose, which lets you
PROJECT known 3D -> image. Recovering the ball's 3D from a single pixel is
under-determined (a pixel is a ray). It becomes solvable monocularly by
fitting the drag+Magnus physics so the trajectory's reprojection matches
the detected pixels across frames (trajectory triangulation). This module
provides the pose + ray back-projection; the physics fit lives in
ball_trajectory_physics.py and must minimize REPROJECTION error of rays.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
import numpy as np
import cv2

_ROBUST = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)  # MAGSAC++ if available

# --- FIVB court geometry (metric, court plane z=0). x: width 9 m, y: length 18 m
COURT_W = 9.0
COURT_L = 18.0
LANDMARKS = {  # name -> (x, y) on z=0 plane
    "corner_near_left":  (0.0, 0.0),
    "corner_near_right": (9.0, 0.0),
    "corner_far_right":  (9.0, 18.0),
    "corner_far_left":   (0.0, 18.0),
    "net_left":          (0.0, 9.0),
    "net_right":         (9.0, 9.0),
    "attack_near_left":  (0.0, 6.0),
    "attack_near_right": (9.0, 6.0),
    "attack_far_left":   (0.0, 12.0),
    "attack_far_right":  (9.0, 12.0),
}
# Expected court lines as metric endpoint pairs (used by Tier-2 refinement)
COURT_LINES = {
    "sideline_left":  ((0.0, 0.0), (0.0, 18.0)),
    "sideline_right": ((9.0, 0.0), (9.0, 18.0)),
    "endline_near":   ((0.0, 0.0), (9.0, 0.0)),
    "endline_far":    ((0.0, 18.0), (9.0, 18.0)),
    "net_line":       ((0.0, 9.0), (9.0, 9.0)),
    "attack_near":    ((0.0, 6.0), (9.0, 6.0)),
    "attack_far":     ((0.0, 12.0), (9.0, 12.0)),
}


@dataclass
class CalibrationResult:
    H_img_to_court: list           # 3x3, maps image px -> court meters
    confidence: float              # [0,1], from reprojection error (+ coverage)
    rmse_px: float
    method: str
    image_size: tuple              # (W, H)
    n_points: int
    intrinsics: list | None = None  # 3x3 K, if available
    rvec: list | None = None       # camera rotation (PnP), if K provided
    tvec: list | None = None       # camera translation (PnP), if K provided
    camera_id: str | None = None
    geometry_version: str = "FIVB-9x18-v1"

    def H(self):
        return np.asarray(self.H_img_to_court, float)

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


# ---------------------------------------------------------------- intrinsics
def approx_intrinsics_from_fov(image_size, hfov_deg=67.0):
    """Approximate K from horizontal FOV (phone main cam ~65-70 deg).
    Good enough for trajectory reprojection; not a substitute for a real
    cv2.calibrateCamera checkerboard pass if you need tight 3D accuracy."""
    w, h = image_size
    fx = (w / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
    return np.array([[fx, 0, w / 2.0], [0, fx, h / 2.0], [0, 0, 1.0]], float)


# ---------------------------------------------------------------- core (Tier 1)
def _to_pts(named_or_array, image=True):
    """Accept dict{name: (px,py)} (image) matched to LANDMARKS, or an Nx2 array
    paired externally. Returns (img_pts[N,2], court_pts[N,2]) float32."""
    if isinstance(named_or_array, dict):
        names = [n for n in named_or_array if n in LANDMARKS]
        img = np.array([named_or_array[n] for n in names], np.float32)
        court = np.array([LANDMARKS[n] for n in names], np.float32)
        return img, court
    raise ValueError("Pass a dict {landmark_name: (px,py)} or use homography_from_correspondences")


def _apply_h(H, pts):
    p = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def reprojection_error_px(H, img_pts, court_pts):
    """Project metric court pts to image via H^-1, compare to clicked image pts."""
    H_inv = np.linalg.inv(H)
    proj = _apply_h(H_inv, court_pts)
    d = np.linalg.norm(proj - np.asarray(img_pts, float), axis=1)
    return float(np.sqrt(np.mean(d ** 2)))


def _confidence(rmse_px, coverage=1.0, scale_px=8.0):
    return float(np.clip(np.exp(-rmse_px / scale_px) * coverage, 0.0, 1.0))


def homography_from_correspondences(img_pts, court_pts, image_size,
                                    ransac_thresh=4.0):
    """Robust homography from explicit image<->metric correspondences (>=4)."""
    img_pts = np.asarray(img_pts, np.float32)
    court_pts = np.asarray(court_pts, np.float32)
    if len(img_pts) < 4:
        raise ValueError("Need >=4 correspondences")
    H, _ = cv2.findHomography(img_pts, court_pts, _ROBUST, ransac_thresh)
    if H is None:
        # MAGSAC/RANSAC necesitan más de 4 puntos para estimar robusto; con el
        # conjunto mínimo (las 4 esquinas auto-detectadas, el caso común) cae a
        # mínimos cuadrados directos.
        H, _ = cv2.findHomography(img_pts, court_pts, 0)
    if H is None:
        raise RuntimeError("Homography estimation failed")
    rmse = reprojection_error_px(H, img_pts, court_pts)
    return CalibrationResult(
        H_img_to_court=H.tolist(), confidence=_confidence(rmse), rmse_px=rmse,
        method="assisted_homography", image_size=tuple(image_size),
        n_points=len(img_pts))


def calibrate_from_clicks(clicked, image_size, intrinsics=None, hfov_deg=67.0,
                          camera_id=None):
    """TIER 1 entry point. `clicked` = {landmark_name: (px,py)} for >=4 landmarks.
    If intrinsics (or hfov for approx) available, also solves full camera pose."""
    img_pts, court_pts = _to_pts(clicked)
    res = homography_from_correspondences(img_pts, court_pts, image_size)
    res.camera_id = camera_id

    K = np.asarray(intrinsics, float) if intrinsics is not None else \
        approx_intrinsics_from_fov(image_size, hfov_deg)
    obj = np.hstack([court_pts, np.zeros((len(court_pts), 1), np.float32)]).astype(np.float32)
    ok, rvec, tvec = cv2.solvePnP(obj, img_pts.astype(np.float32), K, None,
                                  flags=cv2.SOLVEPNP_IPPE)
    if ok:
        res.intrinsics = K.tolist()
        res.rvec = rvec.flatten().tolist()
        res.tvec = tvec.flatten().tolist()
        res.method = "assisted_pnp"
    return res


# ---------------------------------------------- pose helpers (ball bridge)
def project_court_point(xyz_m, K, rvec, tvec):
    """Project a known 3D point (meters, z=height) to image px."""
    p = np.asarray(xyz_m, float).reshape(1, 3)
    img, _ = cv2.projectPoints(p, np.asarray(rvec, float), np.asarray(tvec, float),
                               np.asarray(K, float), None)
    return img.reshape(2)


def backproject_pixel_to_ray(px, K, rvec, tvec):
    """Return (cam_center_world[3], dir_world[3]) for the ray through pixel px.
    The 3D point lies on this ray; the physics fit picks where along it."""
    K = np.asarray(K, float)
    R, _ = cv2.Rodrigues(np.asarray(rvec, float))
    t = np.asarray(tvec, float).reshape(3)
    cam_center = -R.T @ t
    p = np.array([px[0], px[1], 1.0])
    d_cam = np.linalg.inv(K) @ p
    d_world = R.T @ d_cam
    d_world /= (np.linalg.norm(d_world) + 1e-12)
    return cam_center, d_world


# ------------------------------------------------------- line detection (T2)
def detect_line_segments(gray, canny_lo=50, canny_hi=150, hough_thresh=80,
                         min_len=60, max_gap=20):
    """Always-available line segments via Canny + probabilistic Hough.
    (LSD/FastLineDetector availability is version-dependent; Hough is stable.)"""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, canny_lo, canny_hi)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, hough_thresh,
                            minLineLength=min_len, maxLineGap=max_gap)
    return np.zeros((0, 4)) if lines is None else lines.reshape(-1, 4).astype(float)


def _seg_angle(seg):
    return np.arctan2(seg[3] - seg[1], seg[2] - seg[0]) % np.pi


def _point_line_dist(pt, seg):
    a = np.array(seg[:2]); b = np.array(seg[2:])
    ab = b - a; t = np.clip(np.dot(pt - a, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)
    return np.linalg.norm(pt - (a + t * ab))


def _line_intersection(l1, l2):
    """Intersection of two lines given by segments (homogeneous)."""
    h1 = np.cross([l1[0], l1[1], 1], [l1[2], l1[3], 1])
    h2 = np.cross([l2[0], l2[1], 1], [l2[2], l2[3], 1])
    p = np.cross(h1, h2)
    if abs(p[2]) < 1e-9:
        return None
    return np.array([p[0] / p[2], p[1] / p[2]])


def refine_homography_with_lines(res: CalibrationResult, gray,
                                 angle_tol_deg=8.0, dist_tol_px=25.0):
    """TIER 2. Use the prior homography to match detected lines to the EXPECTED
    volleyball court lines (rejecting basketball/other lines), refine corners to
    line intersections, recompute H + a coverage-aware confidence."""
    H = res.H()
    H_inv = np.linalg.inv(H)
    segs = detect_line_segments(gray)
    if len(segs) == 0:
        return res

    # Project each expected court line to image; collect matching detected segs.
    matched = {}
    for name, (p0, p1) in COURT_LINES.items():
        e0 = _apply_h(H_inv, [p0])[0]
        e1 = _apply_h(H_inv, [p1])[0]
        exp_seg = np.array([e0[0], e0[1], e1[0], e1[1]])
        exp_ang = _seg_angle(exp_seg)
        mid = (e0 + e1) / 2.0
        inliers = []
        for s in segs:
            da = abs(_seg_angle(s) - exp_ang)
            da = min(da, np.pi - da)
            if np.rad2deg(da) > angle_tol_deg:
                continue
            if _point_line_dist(mid, s) > dist_tol_px:
                continue
            inliers.append(s)
        if inliers:
            inl = np.array(inliers)
            # representative line = endpoints spanning the inlier extent
            pts = np.vstack([inl[:, :2], inl[:, 2:]])
            d = pts - pts.mean(0)
            _, _, vt = np.linalg.svd(d)
            axis = vt[0]
            proj = d @ axis
            rep = np.array([*(pts.mean(0) + proj.min() * axis),
                            *(pts.mean(0) + proj.max() * axis)])
            matched[name] = rep

    coverage = len(matched) / len(COURT_LINES)
    # Refine the 4 boundary corners as intersections of matched boundary lines.
    pairs = {
        "corner_near_left":  ("sideline_left", "endline_near"),
        "corner_near_right": ("sideline_right", "endline_near"),
        "corner_far_right":  ("sideline_right", "endline_far"),
        "corner_far_left":   ("sideline_left", "endline_far"),
    }
    ref_img, ref_court = [], []
    for cname, (la, lb) in pairs.items():
        if la in matched and lb in matched:
            ip = _line_intersection(matched[la], matched[lb])
            if ip is not None:
                ref_img.append(ip)
                ref_court.append(LANDMARKS[cname])

    if len(ref_img) >= 4:
        H2, _ = cv2.findHomography(np.array(ref_img, np.float32),
                                   np.array(ref_court, np.float32),
                                   _ROBUST, 3.0)
        if H2 is not None:
            rmse = reprojection_error_px(H2, ref_img, ref_court)
            # Keep refinement only if it does not worsen the fit.
            if rmse <= res.rmse_px + 1.0:
                res.H_img_to_court = H2.tolist()
                res.rmse_px = rmse
                res.method = res.method + "+line_refined"
    res.confidence = _confidence(res.rmse_px, coverage)
    return res


def to_clara_calibration(res: CalibrationResult, ppm: int = 40,
                         half_court: bool = False,
                         video_reference: str = "video.mp4") -> dict:
    """Convierte un CalibrationResult (convención métrica interna sin ppm) al
    formato canónico `cal.json` de CLARA (`y=0` arriba/lejana → `y=court_l*ppm`
    abajo/cercana, esquinas [TL,TR,BR,BL], `det(J) > 0`) validado por
    `court_constants.validate_geometry`.

    Detecta automáticamente si la cámara de `res` usa mundo mano-derecha `z=arriba`
    (donde `H_metric` invierte Y respecto a la imagen, `det(J) < 0` → aplica flip
    `y_clara = (court_l - y) * ppm`) o convención OpenCV con `y` creciente hacia
    abajo (`det(J) > 0` → escala directa `y_clara = y * ppm`).

    IMPORTANTE: NO pasar `res.H_img_to_court` directo a `clara.py` — carece de
    escala `ppm` y puede tener el eje Y invertido respecto a `court_constants.py`.
    """
    import court_constants as cc

    H_metric = np.asarray(res.H(), dtype=np.float64)
    if H_metric.shape != (3, 3) or not np.all(np.isfinite(H_metric)):
        raise ValueError("CalibrationResult no tiene una homografía 3x3 finita.")
    court_l = float(cc.HALF_COURT_L if half_court else cc.FULL_COURT_L)
    ppm_f = float(ppm)
    Hinv_m = np.linalg.inv(H_metric)
    ctr_img = _apply_h(Hinv_m, [[0.5 * COURT_W, 0.5 * court_l]])[0]
    det_j_m = cc.local_jacobian_det(H_metric, float(ctr_img[0]), float(ctr_img[1]))
    if det_j_m is None:
        raise ValueError("Homografía degenerada en el centro de cancha.")
    if det_j_m < 0.0:
        # Mundo mano-derecha z=arriba: y_metric=court_l está arriba en imagen → flip Y.
        T = np.array([
            [ppm_f, 0.0, 0.0],
            [0.0, -ppm_f, court_l * ppm_f],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
    else:
        # Eje Y métrico ya crece hacia abajo en imagen: escala directa.
        T = np.array([
            [ppm_f, 0.0, 0.0],
            [0.0, ppm_f, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
    H_clara = T @ H_metric
    if abs(H_clara[2, 2]) > 1e-12:
        H_clara = H_clara / H_clara[2, 2]
    Hinv_clara = np.linalg.inv(H_clara)
    canon_px = cc.canonical_corners(court_l) * ppm_f
    pixel_corners = np.round(cc.project(Hinv_clara, canon_px)).astype(int).tolist()
    img_w, img_h = int(res.image_size[0]), int(res.image_size[1])
    cal = {
        "_comment": "Convertido desde court_geometric_calibration.CalibrationResult",
        "video_reference": str(video_reference),
        "frame_shape": [img_h, img_w],
        "court_size_m": [float(cc.COURT_W), court_l],
        "pixels_per_meter": int(ppm),
        "pixel_corners": pixel_corners,
        "homography_matrix": H_clara.tolist(),
        "half_court": bool(half_court),
        "net_y": (0.0 if half_court else court_l / 2.0),
        "court_horizon_y": None,
        "max_person_height_ratio": 0.55,
        "max_person_width_ratio": 0.40,
    }
    ok, reason, _ = cc.validate_geometry(cal)
    if not ok:
        raise ValueError(f"La conversión a cal.json de CLARA falló el gate: {reason}")
    return cal


def validate_aspect_ratio(res: CalibrationResult, tol=0.25):
    """Valida geométricamente la homografía recuperada verificando invertibilidad,
    finitud y (en cámaras oblicuas) que el aspecto métrico de las 4 esquinas
    proyectadas por H⁻¹ concuerde con el rectángulo FIVB 2:1."""
    import court_constants as cc

    H = np.asarray(res.H(), dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return False
    c = np.array([
        LANDMARKS["corner_far_left"],
        LANDMARKS["corner_far_right"],
        LANDMARKS["corner_near_right"],
        LANDMARKS["corner_near_left"],
    ], dtype=np.float64)
    img_corners = _apply_h(H_inv, c)
    if not np.all(np.isfinite(img_corners)):
        return False
    w, h = res.image_size
    aspect, reliable = cc.rectangle_aspect(img_corners, (h, w))
    if aspect is None:
        return False
    if not reliable:
        # Cámara fronto-paralela: la métrica desde 2 puntos de fuga no aplica,
        # pero la homografía es invertible y finita.
        return True
    return abs(float(aspect) - (COURT_L / COURT_W)) <= float(tol)


# ----------------------------------------- vanishing points (Tier 3, optional)
def estimate_vanishing_points(segments):
    """OPPORTUNISTIC auto-init. Cluster segments into 2 orientation groups and
    find each group's vanishing point (SVD intersection in homogeneous coords).
    CAVEAT: in multiuse gyms this mixes basketball+volleyball lines and the VPs
    are NOT trustworthy without the court prior. Use only in single-court gyms
    or as a coarse sanity check."""
    if len(segments) < 4:
        return None
    angles = np.array([_seg_angle(s) for s in segments])
    # 2-way split around the circular-ish angle median
    order = np.argsort(angles)
    split = len(order) // 2
    groups = [segments[order[:split]], segments[order[split:]]]
    vps = []
    for g in groups:
        L = np.array([np.cross([s[0], s[1], 1], [s[2], s[3], 1]) for s in g])
        _, _, vt = np.linalg.svd(L)
        v = vt[-1]
        if abs(v[2]) < 1e-9:
            return None
        vps.append(np.array([v[0] / v[2], v[1] / v[2]]))
    return vps[0], vps[1]


def orientation_from_vps(vp1, vp2, K):
    """Camera rotation from two orthogonal vanishing points + intrinsics.
    Assumes vp1, vp2 correspond to the court's orthogonal axes (true ONLY if the
    matched lines are the volleyball court's — hence the multiuse caveat)."""
    Ki = np.linalg.inv(np.asarray(K, float))
    d1 = Ki @ np.array([vp1[0], vp1[1], 1.0]); d1 /= np.linalg.norm(d1)
    d2 = Ki @ np.array([vp2[0], vp2[1], 1.0]); d2 /= np.linalg.norm(d2)
    d3 = np.cross(d1, d2); d3 /= (np.linalg.norm(d3) + 1e-12)
    return np.column_stack([d1, d2, d3])


# ----------------------------------------------------- drift detection (opt.)
def estimate_frame_shift(ref_gray, cur_gray, max_features=500):
    """Median pixel displacement between a reference frame and current frame via
    ORB matches. Large value -> camera moved -> recalibrate. Cheap drift guard."""
    if ref_gray.ndim == 3:
        ref_gray = cv2.cvtColor(ref_gray, cv2.COLOR_BGR2GRAY)
    if cur_gray.ndim == 3:
        cur_gray = cv2.cvtColor(cur_gray, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(max_features)
    k1, d1 = orb.detectAndCompute(ref_gray, None)
    k2, d2 = orb.detectAndCompute(cur_gray, None)
    if d1 is None or d2 is None:
        return float("inf")
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    m = bf.match(d1, d2)
    if len(m) < 8:
        return float("inf")
    disp = [np.linalg.norm(np.array(k1[x.queryIdx].pt) - np.array(k2[x.trainIdx].pt))
            for x in m]
    return float(np.median(disp))


if __name__ == "__main__":
    # Synthetic virtual camera: project the FIVB court, then recover calibration.
    W, H_img = 1280, 720
    K = approx_intrinsics_from_fov((W, H_img), 67.0)
    rvec_true = np.array([[1.2], [0.05], [0.02]])      # tilted-down camera
    tvec_true = np.array([[-4.5], [-2.0], [16.0]])
    obj = {n: (*p, 0.0) for n, p in LANDMARKS.items()}
    clicked = {}
    for n, p in obj.items():
        img, _ = cv2.projectPoints(np.array([p], float), rvec_true, tvec_true, K, None)
        clicked[n] = tuple(img.reshape(2))

    res = calibrate_from_clicks(clicked, (W, H_img), intrinsics=K, camera_id="gym_A_cam1")
    print(f"[calib] method={res.method} rmse={res.rmse_px:.3f}px conf={res.confidence:.3f}")
    assert res.rmse_px < 1.0, "homography reprojection too high"

    # Round-trip a known 3D ball point through the recovered pose.
    ball_world = np.array([4.5, 9.0, 2.4])  # over the net, 2.4 m up
    px = project_court_point(ball_world, res.intrinsics, res.rvec, res.tvec)
    c, d = backproject_pixel_to_ray(px, res.intrinsics, res.rvec, res.tvec)
    # The true point must lie on the back-projected ray.
    err = np.linalg.norm(np.cross(d, ball_world - c))
    print(f"[ball ] reprojected px={px.round(1)} ray-point dist={err:.4f}m")
    assert err < 1e-2, "ray back-projection inconsistent"

    # Save/load round-trip (ruta portable — /tmp no existe en Windows)
    import tempfile, os as _os
    _p = _os.path.join(tempfile.gettempdir(), "_calib_gymA.json")
    res.save(_p)
    res2 = CalibrationResult.load(_p)
    assert np.allclose(res.H(), res2.H())
    print("OK")
