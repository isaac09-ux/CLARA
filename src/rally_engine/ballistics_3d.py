"""ballistics_3d.py — Reconstrucción balística 3D monocular y detección de rupturas
por ajuste parabólico por tramos (Piecewise Parabolic Fitting) restringido a g=9.81 m/s².

Fundamento físico y matemático:
  Bajo vuelo libre con gravedad conocida g = (0, 0, -9.81) m/s² (eje Z hacia arriba),
  la posición 3D del balón es estrictamente lineal en el estado de lanzamiento
  θ = (p0, v0) ∈ ℝ⁶:
      P(t) = p0 + v0·t + ½·g·t²

  Al proyectar con una cámara pinhole calibrada M = K [R | t] ∈ ℝ^{3×4}, las dos
  ecuaciones de colinealidad por cuadro (u_i, v_i):
      (u_i·r3ᵀ - r1ᵀ)(p0 + t_i·v0) = -(u_i·r3ᵀ - r1ᵀ)(½·g·t_i²) - (u_i·t3 - t1)
      (v_i·r3ᵀ - r2ᵀ)(p0 + t_i·v0) = -(v_i·r3ᵀ - r2ᵀ)(½·g·t_i²) - (v_i·t3 - t2)
  forman un sistema lineal exacto cuya escala métrica absoluta queda fijada por la
  gravedad g (sin ambigüedad de escala monocular y sin mínimos locales).

  Para detectar rupturas balísticas (incluidos toques suaves, fintas y roces de red
  que NO producen picos bruscos de aceleración 2D), comparamos en cada candidato `k`:
    - H0 (1 arco continuo, 6 DOF): una única parábola balística en [k-W .. k+W].
    - H1 (2 arcos acoplados en P_c, 9 DOF): dos parábolas balísticas que comparten
      el punto 3D de ruptura P_c = (X_c, Y_c, Z_c) con velocidades distintas v_in, v_out.
  El impulso 3D Δv = v_out - v_in y la mejora BIC sobre el error de reproyección
  separan contactos físicos reales (incluso suaves) del vuelo libre bajo gravedad.

Supuestos cuando solo existe homografía plana H (sin intrínsecos K, rvec, tvec):
  - Se descompone la homografía suelo→imagen (H_m = H⁻¹ · diag(ppm, ppm, 1)) mediante
    descomposición de Zhang con centro óptico en (W/2, H/2) y distancia focal `f`
    estimada por la ortogonalidad (K⁻¹ h1)ᵀ(K⁻¹ h2) = 0; cuando la vista es casi
    afín o mal condicionada, `f` se ancla a la escala vertical medida desde la altura
    reglamentaria de la red (`net_height_m`) y la mediana de estatura de los esqueletos
    detectados (`default_player_height_m = 1.78 m`), garantizando cámara sobre el suelo
    (C_z > 0) y eje Z hacia arriba.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .config import BallisticsConfig, GRAVITY_MPS2


@dataclass(frozen=True)
class Changepoint3D:
    """Ruptura del arco balístico 3D detectada por Piecewise Parabolic Fitting."""
    frame_idx: int
    time_s: float
    img_x: float
    img_y: float
    pos_3d: tuple[float, float, float]
    vel_in_3d: tuple[float, float, float]
    vel_out_3d: tuple[float, float, float]
    impulse_vec_3d: tuple[float, float, float]
    ballistic_residual: float
    changepoint_confidence: float
    changepoint_type: str
    bic_gain: float
    is_interpolated: bool = False
    gap_frames: int = 0


@dataclass(frozen=True)
class BallisticsResult:
    """Salida completa del módulo balístico 3D para un partido/clip."""
    changepoints: list[Changepoint3D]
    trajectory_3d: dict[int, tuple[float, float, float]]
    velocity_3d: dict[int, tuple[float, float, float]]
    camera_mode: str
    camera_assumptions: dict[str, Any]


class MonocularCameraModel:
    """Modelo unificado de proyección/retroproyección 3D (Z hacia arriba, metros).

    Admite tanto calibración completa `(K, rvec, tvec)` como homografía plana
    de piso `H` (MIRA `cal.json`) anclada con estatura de esqueletos y altura de red.
    """

    def __init__(
        self,
        K: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        *,
        mode: str = "full_pinhole",
        assumptions: dict[str, Any] | None = None,
        H_img_to_court_m: np.ndarray | None = None,
    ):
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(t, dtype=np.float64).reshape(3)
        self.K_inv = np.linalg.inv(self.K)
        self.P = self.K @ np.hstack([self.R, self.t.reshape(3, 1)])  # 3x4
        self.C = -self.R.T @ self.t                                   # centro cámara (m)
        self.mode = mode
        self.assumptions = dict(assumptions or {})
        self.H_img_to_court_m = (
            np.asarray(H_img_to_court_m, dtype=np.float64).reshape(3, 3)
            if H_img_to_court_m is not None else None
        )

    @classmethod
    def from_pinhole(
        cls,
        K: np.ndarray,
        rvec: np.ndarray,
        tvec: np.ndarray,
        *,
        assumptions: dict[str, Any] | None = None,
    ) -> "MonocularCameraModel":
        """Construye modelo desde intrínsecos `K` y extrínsecos `(rvec, tvec)`."""
        R = _rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))
        t = np.asarray(tvec, dtype=np.float64).reshape(3)
        return cls(K, R, t, mode="full_pinhole", assumptions=assumptions)

    @classmethod
    def from_scouting(
        cls,
        data: dict[str, Any],
        raw_tracks: dict[str, list[dict]] | None = None,
        config: BallisticsConfig | None = None,
    ) -> "MonocularCameraModel":
        """Construye la cámara 3D desde `scouting_data.json` (K/rvec/tvec o H plana)."""
        cfg = config or BallisticsConfig()
        cal = data.get("calibration") or {}
        # 1) Calibración completa 3D si existe en el JSON
        K_raw = cal.get("K") or data.get("camera_K")
        rvec_raw = cal.get("rvec") or data.get("camera_rvec")
        tvec_raw = cal.get("tvec") or data.get("camera_tvec")
        if K_raw is not None and rvec_raw is not None and tvec_raw is not None:
            K = np.asarray(K_raw, dtype=np.float64).reshape(3, 3)
            rvec = np.asarray(rvec_raw, dtype=np.float64).reshape(3)
            tvec = np.asarray(tvec_raw, dtype=np.float64).reshape(3)
            return cls.from_pinhole(
                K, rvec, tvec,
                assumptions={"source": "explicit_K_rvec_tvec"},
            )

        # 2) Descomposición de Zhang desde homografía plana H (píxel -> court_px)
        H_raw = data.get("homography_matrix") or cal.get("homography_matrix")
        frame_wh = data.get("frame_size_px") or cal.get("frame_size_px") or [1920, 1080]
        W, Hf = float(frame_wh[0]), float(frame_wh[1])
        ppm = float(data.get("pixels_per_meter") or cal.get("pixels_per_meter") or 40.0)
        court_size = data.get("court_size_m") or cal.get("court_size_m") or [9.0, 18.0]
        cw, cl = float(court_size[0]), float(court_size[1])

        if H_raw is None:
            # Respaldo sintético si el JSON carece de homografía (cámara lateral nominal)
            K_nom = _intrinsics_from_hfov(W, Hf, cfg.default_hfov_deg)
            return _nominal_side_camera(K_nom, cw, cl, assumptions={
                "source": "nominal_uncalibrated_fallback",
                "warning": "Sin homografía en scouting_data; escala 3D aproximada",
            })

        H_px_to_cpx = np.asarray(H_raw, dtype=np.float64).reshape(3, 3)
        S_cpx_to_m = np.diag([1.0 / ppm, 1.0 / ppm, 1.0])
        H_img_to_m = S_cpx_to_m @ H_px_to_cpx
        H_m_to_img = np.linalg.inv(H_img_to_m)

        return cls.from_planar_homography(
            H_m_to_img,
            frame_wh=(W, Hf),
            court_size_m=(cw, cl),
            raw_tracks=raw_tracks,
            config=cfg,
            H_img_to_court_m=H_img_to_m,
        )

    @classmethod
    def from_planar_homography(
        cls,
        H_m_to_img: np.ndarray,
        *,
        frame_wh: tuple[float, float],
        court_size_m: tuple[float, float] = (9.0, 18.0),
        raw_tracks: dict[str, list[dict]] | None = None,
        config: BallisticsConfig | None = None,
        H_img_to_court_m: np.ndarray | None = None,
    ) -> "MonocularCameraModel":
        """Recupera `(K, R, t)` desde homografía suelo→imagen (metros → píxeles).

        Combina ortogonalidad de Zhang con anclaje de escala vertical mediante
        la estatura media de los esqueletos detectados y altura reglamentaria de red.
        """
        cfg = config or BallisticsConfig()
        W, Hf = float(frame_wh[0]), float(frame_wh[1])
        cx, cy = W / 2.0, Hf / 2.0
        Hm = np.asarray(H_m_to_img, dtype=np.float64).reshape(3, 3)
        if abs(Hm[2, 2]) > 1e-12:
            Hm = Hm / Hm[2, 2]
        if H_img_to_court_m is None:
            H_img_to_court_m = np.linalg.inv(Hm)

        # Estimación analítica de distancia focal f desde ortogonalidad h1^T K^-T K^-1 h2 = 0
        h1, h2 = Hm[:, 0], Hm[:, 1]
        num = -((h1[0] - cx * h1[2]) * (h2[0] - cx * h2[2])
                + (h1[1] - cy * h1[2]) * (h2[1] - cy * h2[2]))
        den = h1[2] * h2[2]
        f_default = (W / 2.0) / math.tan(math.radians(cfg.default_hfov_deg / 2.0))
        f_est = f_default
        f_source = "default_hfov"
        if abs(den) > 1e-10 and (num / den) > 0:
            cand = math.sqrt(num / den)
            if 0.35 * W <= cand <= 3.5 * W:
                f_est = cand
                f_source = "zhang_orthogonality"

        # Anclaje con esqueletos observados: ajusta `f` si hay esqueletos parados en cancha
        skel_obs = _collect_skeleton_height_anchors(
            raw_tracks, H_img_to_court_m, court_size_m, cfg.default_player_height_m
        )
        if skel_obs:
            # Barrido de focal sobre [0.55*W, 2.5*W] para empatar la altura proyectada
            best_f, best_err = f_est, float("inf")
            grid = np.geomspace(0.55 * W, 2.5 * W, 61)
            for f_cand in np.concatenate([[f_est], grid]):
                K_c = np.array([[f_cand, 0.0, cx], [0.0, f_cand, cy], [0.0, 0.0, 1.0]])
                R_c, t_c = _decompose_homography(K_c, Hm, court_size_m)
                err = _skeleton_reproj_error(K_c, R_c, t_c, skel_obs)
                if err < best_err:
                    best_err = err
                    best_f = float(f_cand)
            if best_err < float("inf"):
                f_est = best_f
                f_source = "zhang_plus_skeleton_scale"

        K = np.array([[f_est, 0.0, cx], [0.0, f_est, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        R, t = _decompose_homography(K, Hm, court_size_m)

        return cls(
            K, R, t,
            mode="planar_homography_lifted",
            assumptions={
                "source": f_source,
                "focal_px": round(f_est, 2),
                "principal_point_px": [round(cx, 1), round(cy, 1)],
                "net_height_m": cfg.net_height_m,
                "player_height_anchor_m": cfg.default_player_height_m,
                "skeleton_anchors_used": len(skel_obs),
                "zero_lens_distortion": True,
            },
            H_img_to_court_m=H_img_to_court_m,
        )

    def project(self, pts_3d: np.ndarray) -> np.ndarray:
        """Proyecta puntos 3D `(..., 3)` en metros (Z arriba) → píxeles `(..., 2)`."""
        pts = np.asarray(pts_3d, dtype=np.float64)
        single = pts.ndim == 1
        pts2 = pts.reshape(-1, 3)
        hom = np.hstack([pts2, np.ones((len(pts2), 1), dtype=np.float64)])
        proj = hom @ self.P.T
        w = proj[:, 2:3]
        safe_w = np.where(np.abs(w) < 1e-9, 1.0, w)
        uv = proj[:, :2] / safe_w
        uv[np.abs(proj[:, 2]) < 1e-9] = np.nan
        return uv[0] if single else uv

    def backproject_ray(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve `(origen_C, dir_unitaria_d)` en metros de cancha para el píxel `(u, v)`."""
        ray_cam = self.K_inv @ np.array([float(u), float(v), 1.0], dtype=np.float64)
        d = self.R.T @ ray_cam
        norm = float(np.linalg.norm(d))
        if norm > 1e-12:
            d = d / norm
        return self.C.copy(), d

    def lift_pixel_at_ground_xy(
        self,
        u: float,
        v: float,
        ground_x: float,
        ground_y: float,
    ) -> tuple[float, float, float]:
        """Eleva un píxel (ej. muñeca o cabeza de una jugadora) sobre su vertical `(ground_x, ground_y)`.

        Intersecta el rayo de cámara con el punto más cercano a la recta vertical
        `L(z) = (ground_x, ground_y, z)`, resolviendo la altura Z real sin paralaje.
        """
        C, d = self.backproject_ray(u, v)
        denom = float(d[0] * d[0] + d[1] * d[1])
        if denom < 1e-9:
            return (float(ground_x), float(ground_y), 0.0)
        lam = ((float(ground_x) - float(C[0])) * float(d[0])
               + (float(ground_y) - float(C[1])) * float(d[1])) / denom
        if lam <= 0.0:
            return (float(ground_x), float(ground_y), 0.0)
        z = max(0.0, float(C[2] + lam * d[2]))
        return (float(ground_x), float(ground_y), z)

    def ground_point(self, u: float, v: float) -> tuple[float, float] | None:
        """Intersecta el rayo del píxel `(u, v)` con el plano del suelo `Z = 0`."""
        if self.H_img_to_court_m is not None:
            q = self.H_img_to_court_m @ np.array([float(u), float(v), 1.0], dtype=np.float64)
            if abs(q[2]) > 1e-9 and np.isfinite(q).all():
                return (float(q[0] / q[2]), float(q[1] / q[2]))
        C, d = self.backproject_ray(u, v)
        if abs(d[2]) < 1e-9:
            return None
        lam = -float(C[2]) / float(d[2])
        if lam <= 0.0:
            return None
        pt = C + lam * d
        return (float(pt[0]), float(pt[1]))


def _rodrigues(rvec: np.ndarray) -> np.ndarray:
    """Matriz de rotación 3×3 (fórmula de Rodrigues pura en NumPy, sin cv2 obligatorio)."""
    theta = float(np.linalg.norm(rvec))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = rvec / theta
    K_mat = np.array([
        [0.0, -k[2], k[1]],
        [k[2], 0.0, -k[0]],
        [-k[1], k[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3) + math.sin(theta) * K_mat + (1.0 - math.cos(theta)) * (K_mat @ K_mat)


def _intrinsics_from_hfov(W: float, Hf: float, hfov_deg: float) -> np.ndarray:
    f = (W / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
    return np.array([[f, 0.0, W / 2.0], [0.0, f, Hf / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _nominal_side_camera(
    K: np.ndarray, cw: float, cl: float, *, assumptions: dict[str, Any]
) -> MonocularCameraModel:
    """Cámara lateral de respaldo mirando al centro de la cancha (solo sin homografía)."""
    cam_pos = np.array([-8.0, cl / 2.0, 5.5], dtype=np.float64)
    target = np.array([cw / 2.0, cl / 2.0, 1.0], dtype=np.float64)
    z_cam = target - cam_pos
    z_cam /= np.linalg.norm(z_cam)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam = np.cross(z_cam, world_up)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)  # apunta hacia abajo en imagen
    R = np.vstack([x_cam, y_cam, z_cam])
    t = -R @ cam_pos
    return MonocularCameraModel(K, R, t, mode="nominal_fallback", assumptions=assumptions)


def _decompose_homography(
    K: np.ndarray,
    H_m_to_img: np.ndarray,
    court_size_m: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Descompone H_m_to_img ≈ K [r1 r2 t] asegurando cámara frente a la cancha y C_z > 0."""
    K_inv = np.linalg.inv(K)
    M = K_inv @ H_m_to_img
    n1 = float(np.linalg.norm(M[:, 0]))
    n2 = float(np.linalg.norm(M[:, 1]))
    lam = 1.0 / max(0.5 * (n1 + n2), 1e-12)
    # Elegir signo para que el centro de la cancha quede delante de la cámara (z_cam > 0)
    center = np.array([court_size_m[0] / 2.0, court_size_m[1] / 2.0, 1.0], dtype=np.float64)
    if float((M @ center)[2]) < 0.0:
        lam = -lam
    r1 = lam * M[:, 0]
    r2 = lam * M[:, 1]
    t = lam * M[:, 2]
    r3 = np.cross(r1, r2)
    R_raw = np.column_stack([r1, r2, r3])
    U, _, Vt = np.linalg.svd(R_raw)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, 2] *= -1.0
        R = U @ Vt
    # Asegurar C_z > 0 (la cámara está arriba del suelo, Z apunta hacia arriba).
    # En una homografía plana, el signo de r3 (eje Z) es ambivalente respecto a H:
    # si R produce C_z < 0, reflejar Z del mundo en R garantiza Z hacia arriba si
    # además verificamos que elevar Z mueve el píxel hacia arriba (v menor).
    C = -R.T @ t
    if C[2] < 0.0:
        # Probar espejo de eje Z solo si no invierte la dirección vertical en imagen
        R_alt = R.copy()
        R_alt[:, 2] *= -1.0
        # Mantener proyección del suelo idéntica: r1 y r2 no cambian, solo cambia la
        # orientación de Z (+Z arriba). Se permite det(R_alt)=-1 si la convención
        # de cancha en cal.json tiene eje Y invertido (lejana=0, cercana=18).
        p0 = K @ (R_alt @ np.array([court_size_m[0] / 2.0, court_size_m[1] / 2.0, 0.0]) + t)
        p1 = K @ (R_alt @ np.array([court_size_m[0] / 2.0, court_size_m[1] / 2.0, 2.0]) + t)
        if (p1[1] / p1[2]) < (p0[1] / p0[2]):
            R = R_alt
    else:
        # Verificar igualmente que +Z sube en la imagen (v disminuye al aumentar Z)
        p0 = K @ (R @ np.array([court_size_m[0] / 2.0, court_size_m[1] / 2.0, 0.0]) + t)
        p1 = K @ (R @ np.array([court_size_m[0] / 2.0, court_size_m[1] / 2.0, 2.0]) + t)
        if abs(p0[2]) > 1e-9 and abs(p1[2]) > 1e-9 and (p1[1] / p1[2]) > (p0[1] / p0[2]):
            R[:, 2] *= -1.0
    return R, t


def _collect_skeleton_height_anchors(
    raw_tracks: dict[str, list[dict]] | None,
    H_img_to_m: np.ndarray,
    court_size_m: tuple[float, float],
    player_height_m: float,
    max_anchors: int = 40,
) -> list[tuple[float, float, float, float]]:
    """Extrae pares `(X_m, Y_m, height_m, obs_px_dy)` de esqueletos parados en cancha."""
    if not raw_tracks:
        return []
    cw, cl = court_size_m
    anchors: list[tuple[float, float, float, float]] = []
    for samples in raw_tracks.values():
        if not samples:
            continue
        step = max(1, len(samples) // 4)
        for s in samples[::step]:
            pose = s.get("pose") or {}
            kp = pose.get("kp")
            sc = pose.get("sc")
            if not kp or not sc or len(kp) < 17 or len(sc) < 17:
                continue
            if min(sc[0], sc[15], sc[16]) < 0.45:
                continue
            ax = 0.5 * (kp[15][0] + kp[16][0])
            ay = 0.5 * (kp[15][1] + kp[16][1])
            ny = float(kp[0][1])
            dy = ay - ny
            if dy < 35.0:
                continue
            q = H_img_to_m @ np.array([ax, ay, 1.0], dtype=np.float64)
            if abs(q[2]) < 1e-9:
                continue
            xm, ym = float(q[0] / q[2]), float(q[1] / q[2])
            if not (-1.0 <= xm <= cw + 1.0 and -1.0 <= ym <= cl + 1.0):
                continue
            # Nariz a tobillos ≈ 0.90 × estatura total de pie
            anchors.append((xm, ym, 0.90 * player_height_m, float(dy)))
            if len(anchors) >= max_anchors:
                return anchors
    return anchors


def _skeleton_reproj_error(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    anchors: list[tuple[float, float, float, float]],
) -> float:
    P = K @ np.hstack([R, t.reshape(3, 1)])
    errs = []
    for xm, ym, hm, obs_dy in anchors:
        p0 = P @ np.array([xm, ym, 0.0, 1.0])
        p1 = P @ np.array([xm, ym, hm, 1.0])
        if p0[2] <= 1e-6 or p1[2] <= 1e-6:
            return float("inf")
        pred_dy = (p0[1] / p0[2]) - (p1[1] / p1[2])
        if pred_dy <= 1.0:
            return float("inf")
        errs.append(((pred_dy - obs_dy) / max(obs_dy, 1.0)) ** 2)
    return float(np.mean(errs)) if errs else float("inf")


# ─── Solucionadores lineales exactos 3D con gravedad g = 9.81 m/s² ──────────

def fit_single_arc_3d(
    times: np.ndarray,
    pixels: np.ndarray,
    camera: MonocularCameraModel,
    *,
    t_ref: float | None = None,
    gravity: float = GRAVITY_MPS2,
    irls_iters: int = 2,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Ajusta un único arco balístico 3D `P(t) = p0 + v0·(t-t_ref) + ½·g·(t-t_ref)²`.

    Devuelve `(p0[3], v0[3], sse_px)` o `None` si el sistema es singular.
    """
    n = len(times)
    if n < 4:
        return None
    t0 = float(times[0]) if t_ref is None else float(t_ref)
    dt = times - t0
    if float(np.ptp(dt)) < 1e-3:
        return None

    r1, r2, r3 = camera.P[0, :3], camera.P[1, :3], camera.P[2, :3]
    t1, t2, t3 = float(camera.P[0, 3]), float(camera.P[1, 3]), float(camera.P[2, 3])
    u = pixels[:, 0]
    v = pixels[:, 1]
    qz = -0.5 * gravity * (dt ** 2)  # Z componente de ½ g dt²

    # Filas del sistema A [p0; v0] = b
    c_u = u[:, None] * r3[None, :] - r1[None, :]   # (n, 3)
    c_v = v[:, None] * r3[None, :] - r2[None, :]   # (n, 3)

    A = np.empty((2 * n, 6), dtype=np.float64)
    A[0::2, :3] = c_u
    A[0::2, 3:] = c_u * dt[:, None]
    A[1::2, :3] = c_v
    A[1::2, 3:] = c_v * dt[:, None]

    b = np.empty(2 * n, dtype=np.float64)
    b[0::2] = -(c_u[:, 2] * qz + (u * t3 - t1))
    b[1::2] = -(c_v[:, 2] * qz + (v * t3 - t2))

    # Escala equilibrada de columnas para estabilidad numérica
    weights = np.ones(2 * n, dtype=np.float64)
    theta = None
    for _ in range(max(1, int(irls_iters))):
        Aw = A * weights[:, None]
        bw = b * weights
        col_scale = np.maximum(np.linalg.norm(Aw, axis=0), 1e-9)
        sol, _, rank, _ = np.linalg.lstsq(Aw / col_scale[None, :], bw, rcond=None)
        if rank < 6 or not np.isfinite(sol).all():
            return None
        theta = sol / col_scale
        p0, v0 = theta[:3], theta[3:6]
        pts = p0[None, :] + dt[:, None] * v0[None, :]
        pts[:, 2] += qz
        depth = pts @ r3 + t3
        if np.any(depth <= 0.5):
            return None
        inv_d = 1.0 / np.maximum(depth, 0.5)
        weights[0::2] = inv_d
        weights[1::2] = inv_d

    assert theta is not None
    p0, v0 = theta[:3], theta[3:6]
    pts = p0[None, :] + dt[:, None] * v0[None, :]
    pts[:, 2] += qz
    if np.any((pts @ r3 + t3) <= 0.5):
        return None
    pred = camera.project(pts)
    if not np.isfinite(pred).all():
        return None
    sse = float(np.sum((pred - pixels) ** 2))
    return p0, v0, sse


def fit_coupled_two_arcs_3d(
    times: np.ndarray,
    pixels: np.ndarray,
    split_idx: int,
    camera: MonocularCameraModel,
    *,
    gravity: float = GRAVITY_MPS2,
    irls_iters: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Ajusta DOS arcos balísticos 3D acoplados en el punto de ruptura `P_c` (9 DOF).

    Para `i <= split_idx`: `P(t_i) = P_c + (t_i - t_c)·v_in  + ½·g·(t_i - t_c)²`
    Para `i >= split_idx`: `P(t_i) = P_c + (t_i - t_c)·v_out + ½·g·(t_i - t_c)²`
    Devuelve `(P_c[3], v_in[3], v_out[3], sse_px)` o `None` si mal condicionado.
    """
    n = len(times)
    if split_idx < 3 or (n - 1 - split_idx) < 3:
        return None
    tc = float(times[split_idx])
    dt = times - tc
    r1, r2, r3 = camera.P[0, :3], camera.P[1, :3], camera.P[2, :3]
    t1, t2, t3 = float(camera.P[0, 3]), float(camera.P[1, 3]), float(camera.P[2, 3])
    u = pixels[:, 0]
    v = pixels[:, 1]
    qz = -0.5 * gravity * (dt ** 2)

    c_u = u[:, None] * r3[None, :] - r1[None, :]
    c_v = v[:, None] * r3[None, :] - r2[None, :]

    left_mask = np.arange(n) <= split_idx
    right_mask = np.arange(n) >= split_idx
    dt_l = np.where(left_mask, dt, 0.0)
    dt_r = np.where(right_mask, dt, 0.0)

    # Incógnitas: [P_c (0:3), v_in (3:6), v_out (6:9)]
    A = np.zeros((2 * n, 9), dtype=np.float64)
    A[0::2, 0:3] = c_u
    A[0::2, 3:6] = c_u * dt_l[:, None]
    A[0::2, 6:9] = c_u * dt_r[:, None]
    A[1::2, 0:3] = c_v
    A[1::2, 3:6] = c_v * dt_l[:, None]
    A[1::2, 6:9] = c_v * dt_r[:, None]

    b = np.empty(2 * n, dtype=np.float64)
    b[0::2] = -(c_u[:, 2] * qz + (u * t3 - t1))
    b[1::2] = -(c_v[:, 2] * qz + (v * t3 - t2))

    weights = np.ones(2 * n, dtype=np.float64)
    theta = None
    for _ in range(max(1, int(irls_iters))):
        Aw = A * weights[:, None]
        bw = b * weights
        col_scale = np.maximum(np.linalg.norm(Aw, axis=0), 1e-9)
        sol, _, rank, _ = np.linalg.lstsq(Aw / col_scale[None, :], bw, rcond=None)
        if rank < 9 or not np.isfinite(sol).all():
            return None
        theta = sol / col_scale
        pc, v_in, v_out = theta[0:3], theta[3:6], theta[6:9]
        pts = pc[None, :] + dt_l[:, None] * v_in[None, :] + dt_r[:, None] * v_out[None, :]
        pts[:, 2] += qz
        depth = pts @ r3 + t3
        if np.any(depth <= 0.5):
            return None
        inv_d = 1.0 / np.maximum(depth, 0.5)
        weights[0::2] = inv_d
        weights[1::2] = inv_d

    assert theta is not None
    pc, v_in, v_out = theta[0:3], theta[3:6], theta[6:9]
    pts = pc[None, :] + dt_l[:, None] * v_in[None, :] + dt_r[:, None] * v_out[None, :]
    pts[:, 2] += qz
    if np.any((pts @ r3 + t3) <= 0.5):
        return None
    pred = camera.project(pts)
    if not np.isfinite(pred).all():
        return None
    sse = float(np.sum((pred - pixels) ** 2))
    return pc, v_in, v_out, sse


# ─── Detector de rupturas balísticas 3D por Piecewise Parabolic Fitting ─────

def _fit_2d_quadratic_sse(times: np.ndarray, pixels: np.ndarray) -> float:
    """SSE de un polinomio cuadrático 2D `(u(t), v(t))` (6 DOF, proyección suave de 1 arco).

    Sirve como techo estable y libre de singularidades proyectivas para `sse0`
    cuando el ajuste 3D nulo `H0` no tiene solución física frente a la cámara.
    """
    dt = times - float(times[len(times) // 2])
    X = np.column_stack([np.ones_like(dt), dt, dt * dt])
    coef, _, _, _ = np.linalg.lstsq(X, pixels, rcond=None)
    pred = X @ coef
    return float(np.sum((pred - pixels) ** 2))


def _classify_changepoint_type(
    pos_3d: np.ndarray,
    vel_in_3d: np.ndarray,
    vel_out_3d: np.ndarray,
    impulse_3d: np.ndarray,
    net_y: float | None,
    config: BallisticsConfig,
) -> str:
    z = float(pos_3d[2])
    imp_mag = float(np.linalg.norm(impulse_3d))
    if z <= config.floor_bounce_max_z_m and float(vel_in_3d[2]) < -0.5 and float(vel_out_3d[2]) > 0.2:
        return "floor_bounce"
    if (net_y is not None and abs(float(pos_3d[1]) - float(net_y)) <= config.net_band_m
            and z <= config.net_height_m + 0.20):
        # Amortiguación brusca contra la red o rebote invertido en Y
        vy_in, vy_out = float(vel_in_3d[1]), float(vel_out_3d[1])
        speed_in = float(np.linalg.norm(vel_in_3d))
        speed_out = float(np.linalg.norm(vel_out_3d))
        if (vy_in * vy_out < 0 and speed_out < 0.75 * max(speed_in, 1e-6)):
            return "net_contact"
    if imp_mag < config.soft_contact_max_impulse_mps:
        return "soft_contact"
    return "player_contact"


def _split_into_continuous_runs(
    ball_track: list[dict],
    fps: float,
    max_gap_s: float,
    pauses: list[list[int]] | tuple = (),
) -> list[list[dict]]:
    """Separa `ball_track` en tramos continuos (excluyendo pausas de balón muerto)."""
    if not ball_track:
        return []
    # Deduplicar por frame prefiriendo detecciones reales sobre interpoladas y mayor conf
    by_frame: dict[int, dict] = {}
    for d in ball_track:
        fr = d.get("frame")
        if fr is None or d.get("img_x") is None or d.get("img_y") is None:
            continue
        f_int = int(fr)
        if any(int(lo) <= f_int <= int(hi) for lo, hi in pauses):
            continue
        prev = by_frame.get(f_int)
        if prev is None:
            by_frame[f_int] = d
        else:
            prev_real = not bool(prev.get("is_interpolated", False))
            curr_real = not bool(d.get("is_interpolated", False))
            if (curr_real and not prev_real) or (
                curr_real == prev_real and float(d.get("conf", 0.0)) > float(prev.get("conf", 0.0))
            ):
                by_frame[f_int] = d

    ordered = [by_frame[f] for f in sorted(by_frame)]
    if not ordered:
        return []
    max_gap_frames = max(3, int(round(max_gap_s * fps)))
    runs: list[list[dict]] = [[ordered[0]]]
    for d in ordered[1:]:
        if int(d["frame"]) - int(runs[-1][-1]["frame"]) > max_gap_frames:
            runs.append([d])
        else:
            runs[-1].append(d)
    return runs


def _detect_run_changepoints(
    run: list[dict],
    fps: float,
    camera: MonocularCameraModel,
    config: BallisticsConfig,
    net_y: float | None,
) -> tuple[list[Changepoint3D], dict[int, tuple[float, float, float]], dict[int, tuple[float, float, float]]]:
    """Ejecuta Piecewise Parabolic Fitting sobre un tramo continuo del balón."""
    frames = np.array([int(d["frame"]) for d in run], dtype=np.int64)
    times = frames.astype(np.float64) / float(fps)
    pixels = np.array([[float(d["img_x"]), float(d["img_y"])] for d in run], dtype=np.float64)
    is_interp = np.array([bool(d.get("is_interpolated", False)) for d in run], dtype=bool)
    n = len(run)
    traj_3d: dict[int, tuple[float, float, float]] = {}
    vel_3d: dict[int, tuple[float, float, float]] = {}

    if n < 4:
        return [], traj_3d, vel_3d

    half_w_s = config.half_window_s
    min_side = max(4, int(config.min_half_window_obs))
    sigma2 = max(config.sensor_noise_px ** 2, 0.25)

    # 1. Barrido por ventana deslizante del contraste 2-arcos acoplados (9 DOF) vs 1-arco (6 DOF)
    scores = np.zeros(n, dtype=np.float64)
    cand_fits: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]] = {}

    for k in range(min_side, n - min_side):
        tk = times[k]
        lo = int(np.searchsorted(times, tk - half_w_s, side="left"))
        hi = int(np.searchsorted(times, tk + half_w_s, side="right"))
        # Garantizar al menos `min_side` muestras a cada lado si el tramo es disperso
        lo = min(lo, k - min_side)
        hi = max(hi, k + min_side + 1)
        lo = max(0, lo)
        hi = min(n, hi)
        if (k - lo) < min_side or (hi - 1 - k) < min_side:
            continue

        t_win = times[lo:hi]
        px_win = pixels[lo:hi]
        s_local = k - lo
        fit1 = fit_coupled_two_arcs_3d(
            t_win, px_win, s_local, camera,
            gravity=config.gravity_mps2, irls_iters=config.irls_iters,
        )
        if fit1 is None:
            continue
        pc, v_in, v_out, sse1 = fit1
        if not (-0.35 <= pc[2] <= config.max_ball_z_m):
            continue
        if float(np.linalg.norm(v_in)) > 45.0 or float(np.linalg.norm(v_out)) > 45.0:
            continue
        pc_clamped = pc.copy()
        pc_clamped[2] = max(0.0, float(pc_clamped[2]))
        impulse = v_out - v_in
        imp_mag = float(np.linalg.norm(impulse))
        if imp_mag < config.min_impulse_mps:
            continue

        fit0 = fit_single_arc_3d(
            t_win, px_win, camera, t_ref=tk,
            gravity=config.gravity_mps2, irls_iters=config.irls_iters,
        )
        sse0_2d = _fit_2d_quadratic_sse(t_win, px_win)
        sse0 = min(fit0[2], sse0_2d * 1.5) if fit0 is not None else sse0_2d

        n_obs = 2 * len(t_win)
        # Contraste de hipótesis con piso de ruido sigma2 (inmune a falsos positivos en vuelo libre)
        eff_var = max(sse1 / max(n_obs - 9, 1), sigma2)
        bic_gain = (sse0 - sse1) / eff_var - 3.0 * math.log(max(n_obs, 2))
        f_ratio = (sse0 + 1e-6) / max(sse1, 0.15 * n_obs * sigma2)
        if bic_gain >= config.min_bic_gain and f_ratio >= config.min_f_ratio:
            # Localización exacta del pico de ruptura mediante razón de verosimilitud gaussiana:
            # maximiza n_obs * ln(sse0 / sse1), que alcanza su máximo agudo exactamente en el cuadro
            # del contacto donde sse1 cae al piso de ruido del sensor.
            sse1_floor = max(sse1, 0.05 * n_obs)
            loc_score = n_obs * math.log(max(sse0, sse1_floor) / sse1_floor)
            scores[k] = loc_score
            rmse_single = math.sqrt(max(sse0, 0.0) / max(len(t_win), 1))
            cand_fits[k] = (pc_clamped, v_in, v_out, rmse_single, bic_gain, f_ratio)

    # 2. Supresión de no-máximos en tiempo físico (`min_contact_spacing_s`)
    min_space_frames = max(2, int(round(config.min_contact_spacing_s * fps)))
    selected: list[int] = []
    for k in np.argsort(-scores):
        k_int = int(k)
        if scores[k_int] <= 0.0:
            break
        if any(abs(int(frames[k_int]) - int(frames[s])) < min_space_frames for s in selected):
            continue
        selected.append(k_int)
    selected.sort()

    # 3. Validación global sin fuga entre vecinos (poda de ecos de hombro) y refinamiento
    #    Cada changepoint candidato `k` se re-evalúa en su intervalo limpio `[prev_b .. next_b]`
    #    para eliminar ecos producidos por la fuga de un contacto vecino en la ventana deslizante.
    validated_entries: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    surviving = list(selected)
    for _pass in range(2):
        next_surviving: list[int] = []
        next_entries: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        for idx_sel, k in enumerate(surviving):
            pc, v_in, v_out, rmse_single, bic_gain, _ = cand_fits[k]
            prev_b = surviving[idx_sel - 1] if idx_sel > 0 else 0
            next_b = surviving[idx_sel + 1] if idx_sel + 1 < len(surviving) else n - 1
            if (k - prev_b) >= 4 and (next_b - k) >= 4:
                lo_r = max(prev_b, int(np.searchsorted(times, times[k] - 0.9, side="left")))
                hi_r = min(next_b, int(np.searchsorted(times, times[k] + 0.9, side="right")) - 1)
                if (k - lo_r) >= 4 and (hi_r - k) >= 4:
                    t_r = times[lo_r:hi_r + 1]
                    px_r = pixels[lo_r:hi_r + 1]
                    refined = fit_coupled_two_arcs_3d(
                        t_r, px_r, k - lo_r, camera,
                        gravity=config.gravity_mps2, irls_iters=config.irls_iters,
                    )
                    if refined is None or not (-0.35 <= refined[0][2] <= config.max_ball_z_m):
                        continue
                    pc_r, vin_r, vout_r, sse1_r = refined
                    if float(np.linalg.norm(vout_r - vin_r)) < config.min_impulse_mps:
                        continue
                    fit0_r = fit_single_arc_3d(
                        t_r, px_r, camera, t_ref=float(times[k]),
                        gravity=config.gravity_mps2, irls_iters=config.irls_iters,
                    )
                    sse0_2d_r = _fit_2d_quadratic_sse(t_r, px_r)
                    sse0_r = min(fit0_r[2], sse0_2d_r * 1.5) if fit0_r is not None else sse0_2d_r
                    n_obs_r = 2 * len(t_r)
                    eff_var_r = max(sse1_r / max(n_obs_r - 9, 1), sigma2)
                    bic_r = (sse0_r - sse1_r) / eff_var_r - 3.0 * math.log(max(n_obs_r, 2))
                    f_r = (sse0_r + 1e-6) / max(sse1_r, 0.15 * n_obs_r * sigma2)
                    if bic_r < config.min_bic_gain or f_r < config.min_f_ratio:
                        continue
                    pc = pc_r.copy()
                    pc[2] = max(0.0, float(pc[2]))
                    v_in, v_out = vin_r, vout_r
                    bic_gain = bic_r
                    rmse_single = math.sqrt(max(sse0_r, 0.0) / max(len(t_r), 1))
            if float(np.linalg.norm(v_out - v_in)) < config.min_impulse_mps:
                continue
            next_surviving.append(k)
            next_entries.append((k, pc, v_in, v_out, rmse_single, bic_gain))
        validated_entries = next_entries
        if len(next_surviving) == len(surviving):
            break
        surviving = next_surviving

    selected = [e[0] for e in validated_entries]

    # 4. Re-ajuste global por tramos entre los changepoints validados para reconstruir
    #    la trayectoria 3D continua (X(t), Y(t), Z(t)) y velocidades en cada cuadro.
    boundaries = [0, *selected, n - 1]
    for seg_i in range(len(boundaries) - 1):
        a, b = boundaries[seg_i], boundaries[seg_i + 1]
        if b - a + 1 < 4:
            continue
        res = fit_single_arc_3d(
            times[a:b + 1], pixels[a:b + 1], camera,
            t_ref=float(times[a]), gravity=config.gravity_mps2,
            irls_iters=config.irls_iters,
        )
        if res is None:
            continue
        p0, v0, _ = res
        t_seg = times[a:b + 1] - float(times[a])
        for idx_local, idx_global in enumerate(range(a, b + 1)):
            dt_i = float(t_seg[idx_local])
            p = p0 + v0 * dt_i + np.array([0.0, 0.0, -0.5 * config.gravity_mps2 * dt_i * dt_i])
            p[2] = max(0.0, float(p[2]))
            v = v0 + np.array([0.0, 0.0, -config.gravity_mps2 * dt_i])
            f_id = int(frames[idx_global])
            traj_3d[f_id] = (float(p[0]), float(p[1]), float(p[2]))
            vel_3d[f_id] = (float(v[0]), float(v[1]), float(v[2]))

    # 5. Emitir Changepoint3D validados
    changepoints: list[Changepoint3D] = []
    for k, pc, v_in, v_out, rmse_single, bic_gain in validated_entries:
        impulse = v_out - v_in
        cp_type = _classify_changepoint_type(pc, v_in, v_out, impulse, net_y, config)
        # Confianza calibrada sigmoide sobre mejora BIC respecto al umbral
        z_score = (bic_gain - config.min_bic_gain) / max(config.min_bic_gain, 1.0)
        conf = float(1.0 / (1.0 + math.exp(-min(20.0, 0.5 + 1.5 * z_score))))

        # Medir longitud contigua de interpolación alrededor de k si cae en hueco
        gap_len = 0
        if bool(is_interp[k]):
            l_g, r_g = k, k
            while l_g > 0 and bool(is_interp[l_g - 1]):
                l_g -= 1
            while r_g + 1 < n and bool(is_interp[r_g + 1]):
                r_g += 1
            gap_len = r_g - l_g + 1

        f_k = int(frames[k])
        traj_3d[f_k] = (float(pc[0]), float(pc[1]), float(pc[2]))
        changepoints.append(Changepoint3D(
            frame_idx=f_k,
            time_s=float(times[k]),
            img_x=float(pixels[k, 0]),
            img_y=float(pixels[k, 1]),
            pos_3d=(round(float(pc[0]), 4), round(float(pc[1]), 4), round(float(pc[2]), 4)),
            vel_in_3d=(round(float(v_in[0]), 4), round(float(v_in[1]), 4), round(float(v_in[2]), 4)),
            vel_out_3d=(round(float(v_out[0]), 4), round(float(v_out[1]), 4), round(float(v_out[2]), 4)),
            impulse_vec_3d=(round(float(impulse[0]), 4), round(float(impulse[1]), 4), round(float(impulse[2]), 4)),
            ballistic_residual=round(float(rmse_single), 4),
            changepoint_confidence=round(conf, 4),
            changepoint_type=cp_type,
            bic_gain=round(float(bic_gain), 2),
            is_interpolated=bool(is_interp[k]),
            gap_frames=int(gap_len),
        ))

    return changepoints, traj_3d, vel_3d


def detect_ballistic_changepoints(
    ball_track: list[dict],
    fps: float,
    camera: MonocularCameraModel,
    *,
    config: BallisticsConfig | None = None,
    net_y: float | None = None,
    pauses: list[list[int]] | tuple = (),
) -> BallisticsResult:
    """Detecta rupturas balísticas 3D sobre la trayectoria completa del balón."""
    cfg = config or BallisticsConfig()
    runs = _split_into_continuous_runs(ball_track, fps, cfg.max_segment_gap_s, pauses=pauses)
    all_cps: list[Changepoint3D] = []
    all_traj: dict[int, tuple[float, float, float]] = {}
    all_vel: dict[int, tuple[float, float, float]] = {}
    for run in runs:
        cps, traj, vel = _detect_run_changepoints(run, fps, camera, cfg, net_y)
        all_cps.extend(cps)
        all_traj.update(traj)
        all_vel.update(vel)
    all_cps.sort(key=lambda c: c.frame_idx)
    return BallisticsResult(
        changepoints=all_cps,
        trajectory_3d=all_traj,
        velocity_3d=all_vel,
        camera_mode=camera.mode,
        camera_assumptions=camera.assumptions,
    )
