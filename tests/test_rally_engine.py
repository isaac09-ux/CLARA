"""Suite de aceptación para el Motor Balístico-Probabilístico de Rally (`src/rally_engine/`).

Cubre todos los criterios obligatorios de aceptación:
  1. Balística 3D y toques suaves (g = 9.81 m/s², error acotado en Z, cero falsos positivos
     en parábola pura, y modo de homografía plana H anclada con esqueletos/red).
  2. Resolución de paralaje 3D: jugadora en salto a Z = 2.7 m vs jugadora parada debajo
     de la proyección 2D en el piso y directamente debajo en (X, Y).
  3. Decodificador global Viterbi / Top-K Beam Search con reglas FIVB:
       - Bloqueo + 3 toques legales del mismo equipo (incluyendo la misma bloqueadora) sin falta;
       - Recuperación retroactiva de toque ocluido (`OCCLUDED_TOUCH`);
       - Detección de falta de 4 toques (`four_hits`);
       - Restricciones del líbero (ataque sobre la red y colocada en zona delantera).
  4. Compuerta VLM por entropía: rally nítido (`escalate_to_vlm=False`) vs roce ambiguo
     en la red (`escalate_to_vlm=True`, ventana acotada y re-anclaje global con veredicto).
  5. Formas estáticas XLA/L4: tensores idénticos para 2, 6, 12 y 14 jugadoras en ambos
     backends (`biomechanical_prior` y `cross_attention`).
  6. Integración end-to-end `RallyEngine`, preservación de contrato aguas abajo
     (`player_registry`, `clara_reason`) y eliminación física de `touch_machine`/`touch_gate`.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import clara_reason  # noqa: E402
from player_registry import rebuild  # noqa: E402
from rally_engine import (  # noqa: E402
    ACTION_FLOOR_BOUNCE,
    ACTION_NET_TOUCH,
    BallisticsConfig,
    Changepoint3D,
    ChangepointScores,
    ENTITY_NONE_FLOOR,
    ENTITY_NONE_NET,
    GRAVITY_MPS2,
    InteractionCandidate,
    InteractionScorer,
    InteractionScorerConfig,
    MonocularCameraModel,
    RallyDecoder,
    RallyDecoderConfig,
    RallyEngine,
    RallyEngineConfig,
    VlmEntropyGate,
    VlmGateConfig,
    build_interaction_window,
    detect_ballistic_changepoints,
)


# ─── Helpers de cámara pinhole y esqueletos 3D sintéticos ──────────────────

def _make_broadcast_camera(
    cam_pos=(4.5, 22.0, 6.2),
    target=(4.5, 9.0, 1.4),
    W=1920.0,
    H=1080.0,
    focal=1450.0,
) -> tuple[MonocularCameraModel, np.ndarray, np.ndarray, np.ndarray]:
    """Construye cámara pinhole calibrada estándar (Z arriba) y devuelve (cam, K, rvec, tvec)."""
    cam_pos_a = np.asarray(cam_pos, dtype=np.float64)
    target_a = np.asarray(target, dtype=np.float64)
    z_cam = target_a - cam_pos_a
    z_cam /= np.linalg.norm(z_cam)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam = np.cross(z_cam, world_up)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)  # apunta hacia abajo en imagen
    R = np.vstack([x_cam, y_cam, z_cam])
    t = -R @ cam_pos_a
    K = np.array([[focal, 0.0, W / 2.0], [0.0, focal, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = MonocularCameraModel(K, R, t, mode="full_pinhole")

    # Vector de Rodrigues inverso de R (maneja también θ = π cuando trace(R) = -1)
    trace_val = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = math.acos(float(trace_val))
    if theta < 1e-9:
        rvec = np.zeros(3, dtype=np.float64)
    elif abs(math.pi - theta) < 1e-5:
        # Eje de rotación = columna no nula de (R + I) normalizada
        B = 0.5 * (R + np.eye(3, dtype=np.float64))
        col_norms = np.linalg.norm(B, axis=0)
        axis = B[:, int(np.argmax(col_norms))]
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        rvec = theta * axis
    else:
        rvec = (theta / (2.0 * math.sin(theta))) * np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
            dtype=np.float64,
        )
    return cam, K, rvec, t


def _make_skeleton_3d(
    gx: float,
    gy: float,
    *,
    jump_z: float = 0.0,
    wrist_reach_z: float = 1.40,
    arm_target: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Genera 17 keypoints COCO-17 realistas en metros sobre `(gx, gy)`."""
    kp = np.zeros((17, 3), dtype=np.float64)
    kp[0] = (gx, gy, jump_z + 1.68)              # nariz
    kp[1] = (gx - 0.03, gy, jump_z + 1.71)       # ojo izq
    kp[2] = (gx + 0.03, gy, jump_z + 1.71)       # ojo der
    kp[3] = (gx - 0.08, gy, jump_z + 1.68)       # oreja izq
    kp[4] = (gx + 0.08, gy, jump_z + 1.68)       # oreja der
    kp[5] = (gx - 0.18, gy, jump_z + 1.44)       # hombro izq
    kp[6] = (gx + 0.18, gy, jump_z + 1.44)       # hombro der
    kp[11] = (gx - 0.14, gy, jump_z + 0.94)      # cadera izq
    kp[12] = (gx + 0.14, gy, jump_z + 0.94)      # cadera der
    kp[13] = (gx - 0.14, gy, jump_z + 0.48)      # rodilla izq
    kp[14] = (gx + 0.14, gy, jump_z + 0.48)      # rodilla der
    kp[15] = (gx - 0.12, gy, jump_z + 0.04)      # tobillo izq
    kp[16] = (gx + 0.12, gy, jump_z + 0.04)      # tobillo der

    if arm_target is not None:
        wt = np.asarray(arm_target, dtype=np.float64)
        kp[9] = wt + np.array([-0.08, 0.0, -0.02])
        kp[10] = wt + np.array([0.08, 0.0, 0.0])
        kp[7] = 0.5 * (kp[5] + kp[9])
        kp[8] = 0.5 * (kp[6] + kp[10])
    else:
        kp[9] = (gx - 0.18, gy, wrist_reach_z)
        kp[10] = (gx + 0.18, gy, wrist_reach_z)
        kp[7] = 0.5 * (kp[5] + kp[9])
        kp[8] = 0.5 * (kp[6] + kp[10])
    return kp


def _project_skeleton_sample(
    frame: int,
    gx: float,
    gy: float,
    kp_3d: np.ndarray,
    cam: MonocularCameraModel,
) -> dict:
    """Proyecta un esqueleto 3D a píxeles 2D exactamente como YOLO26x-pose."""
    uv = cam.project(kp_3d)
    return {
        "frame": int(frame),
        "court_x": float(gx),
        "court_y": float(gy),
        "pose": {
            "kp": [[float(u), float(v)] for u, v in uv],
            "sc": [0.95] * 17,
        },
    }


def _simulate_piecewise_ball(
    segments: list[tuple[int, int, np.ndarray, np.ndarray]],
    fps: float,
    cam: MonocularCameraModel,
    *,
    noise_px: float = 0.0,
    seed: int = 42,
) -> tuple[list[dict], dict[int, tuple[float, float, float]]]:
    """Simula tramos parabólicos 3D exactos bajo gravedad g = 9.81 m/s² y proyecta a píxeles."""
    rng = np.random.default_rng(seed)
    ball_track: list[dict] = []
    gt_3d: dict[int, tuple[float, float, float]] = {}
    seen_frames: set[int] = set()
    for f_start, f_end, p0, v0 in segments:
        t0 = f_start / float(fps)
        for f in range(f_start, f_end + 1):
            if f in seen_frames:
                continue
            seen_frames.add(f)
            dt = (f / float(fps)) - t0
            p = p0 + v0 * dt + np.array([0.0, 0.0, -0.5 * GRAVITY_MPS2 * dt * dt])
            uv = cam.project(p)
            if noise_px > 0.0:
                uv = uv + rng.normal(0.0, noise_px, size=2)
            gxy = cam.ground_point(float(uv[0]), float(uv[1])) or (float(p[0]), float(p[1]))
            ball_track.append({
                "frame": int(f),
                "img_x": float(uv[0]),
                "img_y": float(uv[1]),
                "court_x": float(gxy[0]),
                "court_y": float(gxy[1]),
                "conf": 0.92,
                "is_interpolated": False,
            })
            gt_3d[int(f)] = (float(p[0]), float(p[1]), float(p[2]))
    return ball_track, gt_3d


def _make_synthetic_scores(
    frame_idx: int,
    pos_3d: tuple[float, float, float],
    dist_map: list[tuple[str, int | None, str | None, str | None, bool, str, float]],
    *,
    fps: float = 60.0,
    cp_type: str = "player_contact",
    impulse: tuple[float, float, float] = (0.5, 4.0, 2.5),
) -> ChangepointScores:
    """Construye `ChangepointScores` calibrado para probar `RallyDecoder` y `VlmEntropyGate`."""
    total = sum(p for *_, p in dist_map)
    cands: list[InteractionCandidate] = []
    none_net_p = 1e-4
    none_floor_p = 1e-4
    top_player_p = 0.0
    total_player_p = 0.0
    for ent, tid, pid, side, is_lib, act, raw_p in dist_map:
        pr = max(raw_p / max(total, 1e-9), 1e-9)
        cands.append(InteractionCandidate(
            entity_id=ent,
            track_id=tid,
            player_id=pid,
            side=side,
            is_libero=is_lib,
            action=act,
            prob=pr,
            log_prob=math.log(pr),
            dist_3d_m=0.25 if tid is not None else None,
        ))
        if ent == ENTITY_NONE_NET:
            none_net_p = pr
        elif ent == ENTITY_NONE_FLOOR:
            none_floor_p = pr
        else:
            top_player_p = max(top_player_p, pr)
            total_player_p += pr
    cands.sort(key=lambda c: -c.prob)
    probs_arr = np.array([c.prob for c in cands if c.prob > 1e-12], dtype=np.float64)
    ent_val = float(-np.sum(probs_arr * np.log(probs_arr))) if probs_arr.size else 0.0
    cp = Changepoint3D(
        frame_idx=frame_idx,
        time_s=frame_idx / float(fps),
        img_x=960.0,
        img_y=400.0,
        pos_3d=pos_3d,
        vel_in_3d=(0.0, -4.0, -2.0),
        vel_out_3d=(impulse[0], impulse[1] - 4.0, impulse[2] - 2.0),
        impulse_vec_3d=impulse,
        ballistic_residual=8.0,
        changepoint_confidence=0.95,
        changepoint_type=cp_type,
        bic_gain=120.0,
    )
    return ChangepointScores(
        changepoint=cp,
        backend="synthetic",
        window_shapes={"ball_features": (31, 10)},
        candidates=cands,
        player_action_probs=np.zeros((12, 7), dtype=np.float32),
        none_net_prob=none_net_p,
        none_floor_prob=none_floor_p,
        entropy=round(ent_val, 4),
        top_player_prob=round(top_player_p, 4),
        total_player_prob=round(total_player_p, 4),
        audio_onset_score=0.0,
    )


# ─── Criterio 1: Balística 3D y toques suaves ──────────────────────────────

class TestBallistics3D(unittest.TestCase):
    """Criterio 1: Piecewise Parabolic Fitting con g=9.81 m/s² y toques suaves / fintas."""

    def test_soft_contact_tip_detected_with_bounded_z_error(self):
        fps = 60.0
        cam, _, _, _ = _make_broadcast_camera()
        f_contact = 36
        # Finta / toque suave cerca de la red a Z = 2.55 m (impulso suave ~2.45 m/s)
        p_c = np.array([4.5, 8.6, 2.55], dtype=np.float64)
        v_in = np.array([0.4, -4.2, -1.1], dtype=np.float64)
        v_out = np.array([0.8, -2.8, 0.9], dtype=np.float64)  # |Δv| ≈ 2.47 m/s (toque suave)

        dt_pre = -f_contact / fps
        p_start = p_c + v_in * dt_pre + np.array([0.0, 0.0, -0.5 * GRAVITY_MPS2 * dt_pre * dt_pre])
        v_start = v_in + np.array([0.0, 0.0, -GRAVITY_MPS2 * dt_pre])

        ball_track, _ = _simulate_piecewise_ball(
            [(0, f_contact, p_start, v_start), (f_contact, 72, p_c, v_out)],
            fps, cam, noise_px=0.5, seed=7,
        )
        res = detect_ballistic_changepoints(ball_track, fps, cam, net_y=9.0)
        self.assertEqual(len(res.changepoints), 1)
        cp = res.changepoints[0]
        self.assertLessEqual(abs(cp.frame_idx - f_contact), 2)
        self.assertEqual(cp.changepoint_type, "soft_contact")
        # Error acotado en altura Z (metros reales)
        self.assertLess(abs(cp.pos_3d[2] - 2.55), 0.25)
        self.assertGreater(cp.changepoint_confidence, 0.70)

    def test_pure_free_flight_parabola_has_zero_false_positives(self):
        fps = 60.0
        cam, _, _, _ = _make_broadcast_camera()
        p0 = np.array([2.5, 16.0, 2.2], dtype=np.float64)
        v0 = np.array([1.8, -10.5, 4.8], dtype=np.float64)
        ball_track, _ = _simulate_piecewise_ball([(0, 66, p0, v0)], fps, cam, noise_px=1.0, seed=11)
        res = detect_ballistic_changepoints(ball_track, fps, cam, net_y=9.0)
        self.assertEqual(res.changepoints, [])

    def test_planar_homography_fallback_anchors_vertical_scale_with_skeletons(self):
        fps = 60.0
        cam_gt, K_gt, _, _ = _make_broadcast_camera()
        # Extraer únicamente la homografía plana del suelo Z=0 (sin entregar K, rvec, tvec)
        H_m_to_img = K_gt @ np.column_stack([cam_gt.R[:, 0], cam_gt.R[:, 1], cam_gt.t])
        ppm = 40.0
        H_img_to_cpx = np.diag([ppm, ppm, 1.0]) @ np.linalg.inv(H_m_to_img)

        # Generar esqueletos parados en cancha de estatura estándar 1.78 m
        raw_tracks = {}
        for tid, (gx, gy) in enumerate([(2.5, 6.0), (6.5, 7.0), (3.0, 12.5), (6.0, 14.0)], start=1):
            kp3 = _make_skeleton_3d(gx, gy, jump_z=0.0, wrist_reach_z=1.35)
            # Ajustar nariz a 0.90 * 1.78 m para coincidir con el ancla biomecánica
            kp3[0, 2] = 0.90 * 1.78
            raw_tracks[str(tid)] = [_project_skeleton_sample(f, gx, gy, kp3, cam_gt) for f in (0, 20, 40)]

        scouting = {
            "homography_matrix": H_img_to_cpx.tolist(),
            "pixels_per_meter": ppm,
            "frame_size_px": [1920, 1080],
            "court_size_m": [9.0, 18.0],
        }
        cam_lifted = MonocularCameraModel.from_scouting(scouting, raw_tracks=raw_tracks)
        self.assertEqual(cam_lifted.mode, "planar_homography_lifted")
        self.assertGreater(cam_lifted.assumptions["skeleton_anchors_used"], 0)
        self.assertEqual(cam_lifted.assumptions["net_height_m"], 2.24)

        f_contact = 36
        p_c = np.array([4.5, 9.2, 2.60], dtype=np.float64)
        v_in = np.array([-0.5, -5.0, -0.8], dtype=np.float64)
        v_out = np.array([0.6, -2.5, 1.4], dtype=np.float64)
        dt_pre = -f_contact / fps
        p_start = p_c + v_in * dt_pre + np.array([0.0, 0.0, -0.5 * GRAVITY_MPS2 * dt_pre * dt_pre])
        v_start = v_in + np.array([0.0, 0.0, -GRAVITY_MPS2 * dt_pre])
        ball_track, _ = _simulate_piecewise_ball(
            [(0, f_contact, p_start, v_start), (f_contact, 72, p_c, v_out)],
            fps, cam_gt, noise_px=0.3, seed=19,
        )
        res = detect_ballistic_changepoints(ball_track, fps, cam_lifted, net_y=9.0)
        self.assertEqual(len(res.changepoints), 1)
        self.assertLess(abs(res.changepoints[0].pos_3d[2] - 2.60), 0.45)


# ─── Criterio 2: Resolución de paralaje 3D ─────────────────────────────────

class TestParallaxResolution(unittest.TestCase):
    """Criterio 2: Jugadora A en salto (Z=2.7 m) vence a jugadora B en proyección 2D y debajo."""

    def test_jumping_player_beats_floor_projection_and_underneath_standing_player(self):
        fps = 60.0
        cam, _, _, _ = _make_broadcast_camera(cam_pos=(4.5, 16.5, 7.0), target=(4.5, 9.0, 1.2))
        f_c = 50
        p_ball = np.array([4.5, 8.5, 2.70], dtype=np.float64)
        uv_ball = cam.project(p_ball)
        # Punto exacto del piso donde cae la proyección 2D del balón aéreo (trampa de paralaje)
        floor_proj = cam.ground_point(float(uv_ball[0]), float(uv_ball[1]))
        self.assertIsNotNone(floor_proj)
        assert floor_proj is not None

        # Jugadora A (id=10): saltando en (4.5, 8.5) con muñecas tocando el balón a Z = 2.70 m
        kp_a = _make_skeleton_3d(4.5, 8.5, jump_z=0.72, arm_target=(4.5, 8.5, 2.68))
        # Jugadora B (id=20): parada EXACTAMENTE en la proyección 2D del balón en el piso
        kp_b = _make_skeleton_3d(floor_proj[0], floor_proj[1], jump_z=0.0, wrist_reach_z=1.40)
        # Jugadora C (id=30): parada directamente debajo de la atacante en (4.5, 8.5)
        kp_c = _make_skeleton_3d(4.5, 8.5, jump_z=0.0, wrist_reach_z=1.40)

        track_samples = {
            10: [_project_skeleton_sample(f, 4.5, 8.5, kp_a, cam) for f in range(f_c - 15, f_c + 16)],
            20: [_project_skeleton_sample(f, floor_proj[0], floor_proj[1], kp_b, cam) for f in range(f_c - 15, f_c + 16)],
            30: [_project_skeleton_sample(f, 4.5, 8.5, kp_c, cam) for f in range(f_c - 15, f_c + 16)],
        }
        cp = Changepoint3D(
            frame_idx=f_c,
            time_s=f_c / fps,
            img_x=float(uv_ball[0]),
            img_y=float(uv_ball[1]),
            pos_3d=(4.5, 8.5, 2.70),
            vel_in_3d=(0.0, 2.0, -1.0),
            vel_out_3d=(0.2, 11.0, -2.5),
            impulse_vec_3d=(0.2, 9.0, -1.5),
            ballistic_residual=18.0,
            changepoint_confidence=0.96,
            changepoint_type="player_contact",
            bic_gain=450.0,
        )
        traj = {f: (4.5, 8.5, 2.70) for f in range(f_c - 15, f_c + 16)}
        vel = {f: (0.2, 9.0, -1.5) for f in range(f_c - 15, f_c + 16)}
        win = build_interaction_window(
            cp, fps=fps, camera=cam, trajectory_3d=traj, velocity_3d=vel,
            track_samples=track_samples,
            track_meta={
                10: {"side": "A", "player_id": "P_JUMP"},
                20: {"side": "A", "player_id": "P_FLOOR_PROJ"},
                30: {"side": "A", "player_id": "P_UNDER"},
            },
            net_y=9.0,
        )
        scorer = InteractionScorer(InteractionScorerConfig(backend="biomechanical_prior"))
        scores = scorer.score(win, cp, net_y=9.0)

        marginals = scores.player_marginal_probs()
        # Distribución de probabilidad calibrada que suma 1.0 (sin booleanos rígidos)
        self.assertAlmostEqual(sum(c.prob for c in scores.candidates), 1.0, places=5)
        self.assertGreater(marginals[10], 0.80)
        self.assertGreater(marginals[10], marginals[20] * 10.0)
        self.assertGreater(marginals[10], marginals[30] * 5.0)


# ─── Criterio 3: Decodificador Viterbi / Beam Search con reglas FIVB ───────

class TestFivbRallyDecoder(unittest.TestCase):
    """Criterio 3: Reglas FIVB (bloqueo + 3 toques, oclusión retroactiva, 4 toques, líbero)."""

    def test_block_plus_three_legal_touches_including_same_blocker_no_fault(self):
        decoder = RallyDecoder(RallyDecoderConfig())
        # Ataque A1 -> Bloqueo B1 -> Defensa B1 (toque 1 legal!) -> Colocada B2 (2) -> Remate B3 (3)
        rally_scores = [
            _make_synthetic_scores(10, (4.5, 8.2, 2.65), [
                ("T1", 1, "PA1", "A", False, "ATTACK", 0.90),
                ("T1", 1, "PA1", "A", False, "FREEBALL", 0.08),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.01),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.01),
            ]),
            _make_synthetic_scores(18, (4.5, 9.1, 2.55), [
                ("T11", 11, "PB1", "B", False, "BLOCK", 0.86),
                ("T11", 11, "PB1", "B", False, "DIG", 0.08),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.05),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.01),
            ]),
            _make_synthetic_scores(42, (4.3, 10.4, 1.30), [
                ("T11", 11, "PB1", "B", False, "DIG", 0.88),
                ("T11", 11, "PB1", "B", False, "RECEPTION", 0.09),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.01),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.02),
            ]),
            _make_synthetic_scores(80, (5.5, 10.8, 2.35), [
                ("T12", 12, "PB2", "B", False, "SET", 0.90),
                ("T12", 12, "PB2", "B", False, "FREEBALL", 0.08),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.01),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.01),
            ]),
            _make_synthetic_scores(120, (7.0, 9.6, 2.75), [
                ("T13", 13, "PB3", "B", False, "ATTACK", 0.92),
                ("T13", 13, "PB3", "B", False, "FREEBALL", 0.06),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.01),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.01),
            ]),
        ]
        decoded = decoder.decode_rally(rally_scores, rally_id=0, fps=60.0, net_y=9.0)
        self.assertGreaterEqual(len(decoded.beams), 2)
        best = decoded.best_beam
        assert best is not None
        self.assertFalse(best.has_fault)
        self.assertIsNone(best.fault_reason)
        self.assertEqual([s.action for s in best.steps], ["ATTACK", "BLOCK", "DIG", "SET", "ATTACK"])
        self.assertEqual([s.state_after.touch_count for s in best.steps], [1, 0, 1, 2, 3])
        self.assertEqual(best.steps[1].player_id, "PB1")
        self.assertEqual(best.steps[2].player_id, "PB1")

    def test_retroactive_occlusion_recovery_avoids_false_double_contact_fault(self):
        decoder = RallyDecoder(RallyDecoderConfig())
        # cp0: A1 recibe; cp1: acomodadora oculta (solo A1 se ve con baja prob 0.22); cp2: A1 remata
        rally_scores = [
            _make_synthetic_scores(10, (4.5, 4.0, 1.25), [
                ("T1", 1, "PA1", "A", False, "RECEPTION", 0.90),
                ("T1", 1, "PA1", "A", False, "DIG", 0.08),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.01),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.01),
            ]),
            _make_synthetic_scores(55, (5.5, 6.2, 2.35), [
                # Solo A1 visible lejos -> elegir A1 forzaría doble contacto ilegal (-5.5)
                ("T1", 1, "PA1", "A", False, "SET", 0.22),
                ("T1", 1, "PA1", "A", False, "FREEBALL", 0.12),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.05),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.03),
            ], cp_type="soft_contact"),
            _make_synthetic_scores(100, (2.2, 8.2, 2.70), [
                ("T1", 1, "PA1", "A", False, "ATTACK", 0.92),
                ("T1", 1, "PA1", "A", False, "FREEBALL", 0.06),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.01),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.01),
            ]),
        ]
        decoded = decoder.decode_rally(rally_scores, rally_id=1, fps=60.0, net_y=9.0)
        best = decoded.best_beam
        assert best is not None
        self.assertFalse(best.has_fault)
        self.assertTrue(best.steps[1].is_occluded)
        self.assertEqual(best.steps[1].action, "SET")
        self.assertEqual([s.state_after.touch_count for s in best.steps], [1, 2, 3])
        self.assertEqual(best.steps[2].action, "ATTACK")

    def test_four_hits_fault_detected_on_fourth_same_team_touch(self):
        decoder = RallyDecoder(RallyDecoderConfig())
        rally_scores = [
            _make_synthetic_scores(10, (4.0, 3.5, 1.2), [
                ("T1", 1, "PA1", "A", False, "RECEPTION", 0.995),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.002),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.003),
            ]),
            _make_synthetic_scores(45, (4.8, 6.2, 2.3), [
                ("T2", 2, "PA2", "A", False, "SET", 0.995),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.002),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.003),
            ]),
            _make_synthetic_scores(80, (2.5, 7.0, 2.1), [
                ("T3", 3, "PA3", "A", False, "FREEBALL", 0.995),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.002),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.003),
            ]),
            _make_synthetic_scores(115, (6.5, 7.4, 2.6), [
                ("T4", 4, "PA4", "A", False, "ATTACK", 0.9999),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.00005),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.00005),
            ]),
        ]
        decoded = decoder.decode_rally(rally_scores, rally_id=2, fps=60.0, net_y=9.0)
        best = decoded.best_beam
        assert best is not None
        self.assertTrue(best.has_fault)
        self.assertEqual(best.fault_reason, "four_hits")
        self.assertEqual(best.steps[-1].state_after.touch_count, 4)

    def test_libero_attack_above_net_and_front_zone_set_restrictions(self):
        decoder = RallyDecoder(RallyDecoderConfig())
        # 1) Líbero rematando a Z = 2.60 m (> 2.24 m) -> falta `libero_attack_above_net`
        s_attack = [
            _make_synthetic_scores(20, (4.0, 7.5, 2.60), [
                ("T9", 9, "PLIB", "A", True, "ATTACK", 0.9999),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.00005),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.00005),
            ]),
        ]
        dec_att = decoder.decode_rally(s_attack, rally_id=3, fps=60.0, net_y=9.0)
        assert dec_att.best_beam is not None
        self.assertTrue(dec_att.best_beam.has_fault)
        self.assertEqual(dec_att.best_beam.fault_reason, "libero_attack_above_net")

        # 2) Líbero coloca en zona delantera (y=7.2 m, a 1.8 m de la red) -> compañera remata >2.24 m
        s_front_set = [
            _make_synthetic_scores(10, (4.0, 3.0, 1.20), [
                ("T1", 1, "PA1", "A", False, "RECEPTION", 0.999),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.0005),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.0005),
            ]),
            _make_synthetic_scores(50, (4.5, 7.2, 2.15), [
                ("T9", 9, "PLIB", "A", True, "SET", 0.999),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.0005),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.0005),
            ]),
            _make_synthetic_scores(90, (2.5, 8.2, 2.65), [
                ("T2", 2, "PA2", "A", False, "ATTACK", 0.9999),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.00005),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.00005),
            ]),
        ]
        dec_fset = decoder.decode_rally(s_front_set, rally_id=4, fps=60.0, net_y=9.0)
        assert dec_fset.best_beam is not None
        self.assertTrue(dec_fset.best_beam.has_fault)
        self.assertEqual(dec_fset.best_beam.fault_reason, "libero_front_zone_set")


# ─── Criterio 4: Compuerta VLM por entropía ────────────────────────────────

class TestVlmEntropyGate(unittest.TestCase):
    """Criterio 4: Escalamiento selectivo por `beam_margin` y re-anclaje con veredicto VLM."""

    def test_crisp_rally_skips_vlm_escalation(self):
        decoder = RallyDecoder(RallyDecoderConfig())
        gate = VlmEntropyGate(VlmGateConfig(beam_margin_threshold=1.5))
        rally_scores = [
            _make_synthetic_scores(10, (4.5, 0.6, 2.4), [
                ("T1", 1, "PA1", "A", False, "SERVE", 0.96),
                ("T1", 1, "PA1", "A", False, "FREEBALL", 0.03),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.005),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.005),
            ]),
            _make_synthetic_scores(70, (4.5, 14.2, 1.2), [
                ("T11", 11, "PB1", "B", False, "RECEPTION", 0.95),
                ("T11", 11, "PB1", "B", False, "DIG", 0.04),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.005),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.005),
            ]),
        ]
        decoded = decoder.decode_rally(rally_scores, rally_id=0, fps=60.0, net_y=9.0)
        called = []
        decision = gate.evaluate(
            decoded, rally_scores, fps=60.0, net_y=9.0, decoder=decoder,
            judge_fn=lambda w: called.append(w) or {},
        )
        self.assertGreaterEqual(decision.beam_margin, 1.5)
        self.assertFalse(decision.escalate_to_vlm)
        self.assertIsNone(decision.discrepancy_window)
        self.assertEqual(called, [])

    def test_ambiguous_net_graze_escalates_and_reanchors_decoder(self):
        decoder = RallyDecoder(RallyDecoderConfig())
        gate = VlmEntropyGate(VlmGateConfig(beam_margin_threshold=1.5, clip_pad_s=1.0))
        # Ataque nítido A1 seguido de roce ambiguo en la red (empate B1 BLOCK vs NONE_NET)
        rally_scores = [
            _make_synthetic_scores(100, (4.5, 8.2, 2.65), [
                ("T1", 1, "PA1", "A", False, "ATTACK", 0.95),
                ("T1", 1, "PA1", "A", False, "FREEBALL", 0.03),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.01),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.01),
            ]),
            _make_synthetic_scores(112, (4.5, 9.0, 2.26), [
                # Empate calibrado tras sumar el bono de transición de bloqueo vs red
                ("T11", 11, "PB1", "B", False, "BLOCK", 0.16),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.80),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.04),
            ], cp_type="net_contact"),
            _make_synthetic_scores(148, (3.2, 13.5, 1.15), [
                ("T12", 12, "PB2", "B", False, "DIG", 0.94),
                ("T12", 12, "PB2", "B", False, "RECEPTION", 0.04),
                (ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.01),
                (ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.01),
            ]),
        ]
        decoded = decoder.decode_rally(rally_scores, rally_id=5, fps=60.0, net_y=9.0)
        self.assertLess(decoded.beam_margin, 1.5)

        # 1) Sin despacho remoto: reporta escalamiento y ventana mínima acotada alrededor de f=112
        dec_no_vlm = gate.evaluate(decoded, rally_scores, fps=60.0, net_y=9.0, decoder=decoder)
        self.assertTrue(dec_no_vlm.escalate_to_vlm)
        self.assertIsNotNone(dec_no_vlm.discrepancy_window)
        win = dec_no_vlm.discrepancy_window
        assert win is not None
        self.assertEqual(win.primary_cp_index, 1)
        self.assertEqual(win.center_frame, 112)
        self.assertEqual(win.start_frame, 52)
        self.assertEqual(win.end_frame, 172)
        self.assertEqual(win.video_judge_payload["tipo"], "sonda")
        self.assertIn("beam_1_hypotheses", win.video_judge_payload)

        # 2) Con veredicto VLM válido (contrato `video_judge.validar_dictamen`): re-ancla globalmente
        def fake_judge(_window):
            return {
                "contact": True,
                "segundo_del_toque": 1.0,
                "rally_vivo": True,
                "contact_type": "soft",
                "action": "block",
                "visibility": "clear",
                "description": "Roce claro de los dedos de la bloqueadora sobre el borde de la red.",
            }

        dec_reanchored = gate.evaluate(
            decoded, rally_scores, fps=60.0, net_y=9.0, decoder=decoder, judge_fn=fake_judge
        )
        self.assertTrue(dec_reanchored.escalate_to_vlm)
        self.assertTrue(dec_reanchored.reanchored)
        self.assertIsNone(dec_reanchored.vlm_validation_error)
        assert dec_reanchored.decoded_rally.best_beam is not None
        self.assertEqual(dec_reanchored.decoded_rally.best_beam.steps[1].action, "BLOCK")
        self.assertGreater(dec_reanchored.beam_margin, decoded.beam_margin)


# ─── Criterio 5: Formas estáticas XLA / L4 ─────────────────────────────────

class TestStaticXlaShapes(unittest.TestCase):
    """Criterio 5: Tensores estrictamente estáticos para N = 2, 6, 12 y 14 jugadoras."""

    def test_identical_static_shapes_across_player_counts_and_both_backends(self):
        fps = 60.0
        cam, _, _, _ = _make_broadcast_camera()
        f_c = 40
        cp = Changepoint3D(
            frame_idx=f_c, time_s=f_c / fps, img_x=960.0, img_y=450.0,
            pos_3d=(4.5, 8.5, 2.2), vel_in_3d=(0.0, -3.0, -1.0),
            vel_out_3d=(0.5, 4.0, 2.5), impulse_vec_3d=(0.5, 7.0, 3.5),
            ballistic_residual=10.0, changepoint_confidence=0.92,
            changepoint_type="player_contact", bic_gain=180.0,
        )
        traj = {f: (4.5, 8.5, 2.2) for f in range(f_c - 15, f_c + 16)}
        vel = {f: (0.5, 7.0, 3.5) for f in range(f_c - 15, f_c + 16)}

        expected_shapes = {
            "ball_features": (31, 10),
            "ball_valid_mask": (31,),
            "player_kp_features": (31, 12, 17, 4),
            "player_kinematics": (31, 12, 9),
            "player_mask": (12,),
            "frame_player_mask": (31, 12),
            "slot_track_ids": (12,),
            "slot_sides": (12,),
            "slot_is_libero": (12,),
        }

        bio_scorer = InteractionScorer(InteractionScorerConfig(backend="biomechanical_prior"))
        attn_scorer = InteractionScorer(InteractionScorerConfig(backend="cross_attention"))

        for n_players in (2, 6, 12, 14):
            tracks = {}
            meta = {}
            for i in range(n_players):
                gx = 1.0 + (i % 6) * 1.4
                gy = 4.0 + (i // 6) * 6.0
                kp3 = _make_skeleton_3d(gx, gy, jump_z=0.0, wrist_reach_z=1.5)
                tracks[i + 1] = [
                    _project_skeleton_sample(f, gx, gy, kp3, cam)
                    for f in range(f_c - 15, f_c + 16)
                ]
                meta[i + 1] = {"side": "A" if gy < 9.0 else "B", "player_id": f"P{i + 1:04d}"}

            win = build_interaction_window(
                cp, fps=fps, camera=cam, trajectory_3d=traj, velocity_3d=vel,
                track_samples=tracks, track_meta=meta, net_y=9.0,
            )
            self.assertEqual(win.tensor_shapes(), expected_shapes)
            self.assertEqual(int(win.player_mask.sum()), min(n_players, 12))

            for scorer in (bio_scorer, attn_scorer):
                scores = scorer.score(win, cp, net_y=9.0)
                self.assertEqual(scores.window_shapes, expected_shapes)
                self.assertEqual(scores.player_action_probs.shape, (12, 7))
                # Slots de padding estrictamente en 0.0
                if n_players < 12:
                    self.assertEqual(float(scores.player_action_probs[n_players:, :].sum()), 0.0)
                self.assertAlmostEqual(sum(c.prob for c in scores.candidates), 1.0, places=5)


# ─── Criterio 6: Integración End-to-End y contrato aguas abajo ─────────────

class TestRallyEngineEndToEnd(unittest.TestCase):
    """Criterio 6: Pipeline completo `RallyEngine`, contrato preservado y eliminación de legados."""

    def test_legacy_modules_deleted_and_end_to_end_contract_compatible(self):
        self.assertFalse((ROOT / "src" / "touch_machine.py").exists())
        self.assertFalse((ROOT / "src" / "touch_gate.py").exists())

        fps = 60.0
        cam, K, rvec, tvec = _make_broadcast_camera()

        # Simular un rally completo de 2 contactos claros: Saque A1 (f=36) -> Recepción B1 (f=90)
        f1, f2 = 36, 90
        p1 = np.array([4.5, 0.8, 2.35], dtype=np.float64)
        p2 = np.array([4.8, 14.5, 1.20], dtype=np.float64)
        dt12 = (f2 - f1) / fps
        # Velocidad exacta para volar de p1 a p2 en dt12 bajo gravedad g
        v12 = (p2 - p1) / dt12 + np.array([0.0, 0.0, 0.5 * GRAVITY_MPS2 * dt12])
        # Arco previo al saque (lanzamiento vertical suave de la sacadora)
        v_toss = np.array([0.0, 0.2, -1.0], dtype=np.float64)
        dt_pre = -f1 / fps
        p0 = p1 + v_toss * dt_pre + np.array([0.0, 0.0, -0.5 * GRAVITY_MPS2 * dt_pre * dt_pre])
        v0 = v_toss + np.array([0.0, 0.0, -GRAVITY_MPS2 * dt_pre])
        # Arco tras recepción de B1 hacia la acomodadora
        v23 = np.array([0.5, -5.5, 5.2], dtype=np.float64)

        ball_track, _ = _simulate_piecewise_ball(
            [(0, f1, p0, v0), (f1, f2, p1, v12), (f2, 130, p2, v23)],
            fps, cam, noise_px=0.35, seed=29,
        )

        kp_a1 = _make_skeleton_3d(4.5, 0.8, jump_z=0.15, arm_target=tuple(p1))
        kp_b1 = _make_skeleton_3d(4.8, 14.5, jump_z=0.0, arm_target=tuple(p2))
        kp_b2 = _make_skeleton_3d(2.0, 12.0, jump_z=0.0, wrist_reach_z=1.35)

        scouting = {
            "video": "synthetic_rally.mp4",
            "fps": fps,
            "stride": 1,
            "court_size_m": [9.0, 18.0],
            "net_y": 9.0,
            "frame_size_px": [1920, 1080],
            "calibration": {"K": K.tolist(), "rvec": rvec.tolist(), "tvec": tvec.tolist()},
            "run": {"run_id": "test_rally_engine_001", "git_sha": "test"},
            "ball_track": ball_track,
            "tracks": [
                {
                    "id": 1, "side": "A", "team": "A", "samples": 131,
                    "raw_spans": [[1, 0, 130]],
                    "identity": {
                        "number": 7, "confidence": 0.98, "scope_stable": True,
                        "identity_scope": "side:A", "auto_merge_eligible": True,
                        "per_image": [{"legible": True, "frame": 10, "reading": 7},
                                      {"legible": True, "frame": 40, "reading": 7}],
                    },
                },
                {
                    "id": 2, "side": "B", "team": "B", "samples": 131,
                    "raw_spans": [[2, 0, 130]],
                    "identity": {
                        "number": 12, "confidence": 0.98, "scope_stable": True,
                        "identity_scope": "side:B", "auto_merge_eligible": True,
                        "per_image": [{"legible": True, "frame": 70, "reading": 12},
                                      {"legible": True, "frame": 100, "reading": 12}],
                    },
                },
                {
                    "id": 3, "side": "B", "team": "B", "samples": 131,
                    "raw_spans": [[3, 0, 130]],
                    "identity": {
                        "number": 4, "confidence": 0.98, "scope_stable": True,
                        "identity_scope": "side:B", "auto_merge_eligible": True,
                        "per_image": [{"legible": True, "frame": 70, "reading": 4},
                                      {"legible": True, "frame": 100, "reading": 4}],
                    },
                },
            ],
            "track_samples": [
                {"id": 1, "samples": [_project_skeleton_sample(f, 4.5, 0.8, kp_a1, cam) for f in range(131)]},
                {"id": 2, "samples": [_project_skeleton_sample(f, 4.8, 14.5, kp_b1, cam) for f in range(131)]},
                {"id": 3, "samples": [_project_skeleton_sample(f, 2.0, 12.0, kp_b2, cam) for f in range(131)]},
            ],
            "audio_events": {"hits": [{"time_s": f1 / fps}, {"time_s": f2 / fps}]},
        }
        rebuild(scouting)

        engine = RallyEngine(RallyEngineConfig())
        enriched = engine.process(scouting)

        self.assertGreaterEqual(len(enriched["touches"]), 2)
        self.assertEqual(len(enriched["touch_rallies"]), 1)
        t0, t1 = enriched["touches"][0], enriched["touches"][1]
        self.assertEqual(t0["track_id"], 1)
        self.assertEqual(t1["track_id"], 2)
        self.assertIsNotNone(t0["player_id"])
        self.assertIsNotNone(t1["player_id"])
        self.assertEqual(t0["label"], "serve")
        self.assertEqual(t1["label"], "reception")
        self.assertEqual(t0["gate_verdict"], "real")
        self.assertEqual(t1["gate_verdict"], "real")

        # Verificar todos los campos aditivos obligatorios de telemetría
        for t in (t0, t1):
            for key in ("z_meters", "contact_prob", "beam_margin", "escalate_to_vlm",
                        "changepoint_type", "pos_3d", "impulse_vec_3d", "ballistic_residual"):
                self.assertIn(key, t)

        self.assertLess(abs(t0["z_meters"] - 2.35), 0.25)
        self.assertLess(abs(t1["z_meters"] - 1.20), 0.25)

        # Consumidores aguas abajo (`clara_reason` y `player_registry`) siguen 100% compatibles
        resumen = clara_reason.resumir_toques(enriched)
        self.assertIsNotNone(resumen)
        assert resumen is not None
        self.assertEqual(sum(resumen["toques_por_jugadora"].values()), 2)
        rebuild(enriched)
        self.assertEqual(sum(enriched["touches_by_player"].values()), 2)


if __name__ == "__main__":
    unittest.main()
