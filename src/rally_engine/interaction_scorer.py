"""interaction_scorer.py — Atribución espacio-temporal Balón-Esqueleto con formas estáticas.

Construye ventanas temporales fijas (`T=31` cuadros centrados en el changepoint ±15,
`N_max=12` jugadoras con padding y máscara booleana `player_mask`, 17 keypoints COCO-17
elevados a 3D real mediante `MonocularCameraModel.lift_pixel_at_ground_xy`) compatibles
con compilación XLA en Cloud TPU y ejecución en NVIDIA L4.

Expone la misma interfaz probabilística con dos backends intercambiables vía config:
  1. `biomechanical_prior` (default cold-start calibrado): energía física continua en 3D
     (distancia 3D balón→muñecas/antebrazos, barrera vertical de alcance/salto que resuelve
     el paralaje, alineación entre vector de impulso y orientación de brazos/salto, y
     congruencia con envolvente de audio onset) convertida vía `softmax` calibrado a una
     distribución conjunta sobre `(player_id | NONE_NET | NONE_FLOOR, action_type)`.
     Nunca devuelve umbrales booleanos rígidos.
  2. `cross_attention` (modelo neuronal ligero de formas estáticas): bloque de
     Cross-Attention balón-hacia-esqueletos (`nn.Module`) con shapes fijos `[B, 31, ...]`,
     listo para entrenar, exportar pesos o correr sin recompilaciones XLA.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from .ballistics_3d import Changepoint3D, MonocularCameraModel
from .config import InteractionScorerConfig, MAX_PLAYERS, NUM_KEYPOINTS, WINDOW_FRAMES

PLAYER_ACTIONS: tuple[str, ...] = (
    "SERVE",
    "RECEPTION",
    "SET",
    "ATTACK",
    "BLOCK",
    "DIG",
    "FREEBALL",
)
NUM_PLAYER_ACTIONS: int = len(PLAYER_ACTIONS)
ENTITY_NONE_NET: str = "NONE_NET"
ENTITY_NONE_FLOOR: str = "NONE_FLOOR"
ACTION_NET_TOUCH: str = "NET_TOUCH"
ACTION_FLOOR_BOUNCE: str = "FLOOR_BOUNCE"

# Índices COCO-17 (yolo26x-pose)
KP_NOSE = 0
KP_L_SHOULDER, KP_R_SHOULDER = 5, 6
KP_L_ELBOW, KP_R_ELBOW = 7, 8
KP_L_WRIST, KP_R_WRIST = 9, 10
KP_L_HIP, KP_R_HIP = 11, 12
KP_L_ANKLE, KP_R_ANKLE = 15, 16


@dataclass(frozen=True)
class InteractionWindow:
    """Tensor empaquetado de formas estrictamente estáticas para XLA/L4."""
    changepoint_frame: int
    ball_features: np.ndarray        # (31, 10) float32: pos3d(3), vel3d(3), imp3d(3), audio(1)
    ball_valid_mask: np.ndarray      # (31,) bool
    player_kp_features: np.ndarray   # (31, 12, 17, 4) float32: [dx, dy, dz, conf] vs balón 3D
    player_kinematics: np.ndarray    # (31, 12, 9) float32: vx,vy,z_ank,z_hip,z_wri,arm3d,h_body
    player_mask: np.ndarray          # (12,) bool
    frame_player_mask: np.ndarray    # (31, 12) bool
    slot_track_ids: np.ndarray       # (12,) int64 (-1 = padding)
    slot_sides: np.ndarray           # (12,) int8 (0=A, 1=B, -1=padding)
    slot_is_libero: np.ndarray       # (12,) bool
    slot_player_ids: tuple[str | None, ...]  # longitud fija 12
    audio_onset_score: float

    def tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        """Devuelve el diccionario exacto de formas estáticas para verificación XLA."""
        return {
            "ball_features": tuple(self.ball_features.shape),
            "ball_valid_mask": tuple(self.ball_valid_mask.shape),
            "player_kp_features": tuple(self.player_kp_features.shape),
            "player_kinematics": tuple(self.player_kinematics.shape),
            "player_mask": tuple(self.player_mask.shape),
            "frame_player_mask": tuple(self.frame_player_mask.shape),
            "slot_track_ids": tuple(self.slot_track_ids.shape),
            "slot_sides": tuple(self.slot_sides.shape),
            "slot_is_libero": tuple(self.slot_is_libero.shape),
        }


@dataclass(frozen=True)
class InteractionCandidate:
    """Una hipótesis `(entidad, acción)` dentro de la distribución conjunta calibrada."""
    entity_id: str                   # "T<track_id>", "NONE_NET" o "NONE_FLOOR"
    track_id: int | None
    player_id: str | None
    side: str | None                 # "A", "B" o None
    is_libero: bool
    action: str
    prob: float
    log_prob: float
    dist_3d_m: float | None = None
    alignment_score: float = 0.0


@dataclass(frozen=True)
class ChangepointScores:
    """Distribución de probabilidad conjunta calibrada en un changepoint."""
    changepoint: Changepoint3D
    backend: str
    window_shapes: dict[str, tuple[int, ...]]
    candidates: list[InteractionCandidate]
    player_action_probs: np.ndarray  # (12, 7) float32
    none_net_prob: float
    none_floor_prob: float
    entropy: float                   # Entropía de Shannon H = -Σ p log p (nats)
    top_player_prob: float
    total_player_prob: float
    audio_onset_score: float

    def prob_for(self, entity_id: str, action: str) -> float:
        for c in self.candidates:
            if c.entity_id == entity_id and c.action == action:
                return c.prob
        return 0.0

    def player_marginal_probs(self) -> dict[int, float]:
        """Probabilidad marginal total por `track_id` sumando todas las acciones."""
        out: dict[int, float] = {}
        for c in self.candidates:
            if c.track_id is not None:
                out[c.track_id] = out.get(c.track_id, 0.0) + c.prob
        return out


# ─── Utilidades de audio, poses y construcción de ventanas estáticas ────────

def _extract_audio_onset_times(audio_events: dict[str, Any] | None) -> np.ndarray:
    """Extrae tiempos (s) de onsets de impacto desde `audio_events` (si existe)."""
    if not isinstance(audio_events, dict):
        return np.empty(0, dtype=np.float64)
    hits = audio_events.get("hits") or audio_events.get("onsets") or []
    times: list[float] = []
    for h in hits:
        if isinstance(h, (int, float)) and math.isfinite(float(h)):
            times.append(float(h))
        elif isinstance(h, dict):
            t_val = h.get("time_s")
            if t_val is None:
                t_val = h.get("t_s")
            if t_val is None:
                t_val = h.get("t")
            if t_val is not None and math.isfinite(float(t_val)):
                times.append(float(t_val))
    if not times:
        return np.empty(0, dtype=np.float64)
    return np.sort(np.asarray(times, dtype=np.float64))


def _audio_envelope_at(time_s: float, onset_times: np.ndarray, tol_s: float) -> float:
    """Envolvente suave gaussiana `[0, 1]` de impacto de audio en `time_s`."""
    if onset_times.size == 0 or tol_s <= 0.0:
        return 0.0
    idx = int(np.searchsorted(onset_times, time_s))
    best_dt = float("inf")
    if idx < onset_times.size:
        best_dt = min(best_dt, abs(float(onset_times[idx]) - time_s))
    if idx > 0:
        best_dt = min(best_dt, abs(time_s - float(onset_times[idx - 1])))
    sigma = max(tol_s * 0.5, 0.015)
    return float(math.exp(-0.5 * (best_dt / sigma) ** 2))


def _find_sample_near(
    samples: list[dict],
    frames_sorted: list[int],
    target_frame: int,
    max_delta: int = 1,
) -> dict | None:
    if not frames_sorted:
        return None
    pos = bisect_left(frames_sorted, target_frame)
    best: dict | None = None
    best_d = max_delta + 1
    for idx in (pos - 1, pos, pos + 1):
        if 0 <= idx < len(frames_sorted):
            d = abs(frames_sorted[idx] - target_frame)
            if d < best_d:
                best_d = d
                best = samples[idx]
    return best


def _extract_skeleton_3d(
    sample: dict,
    camera: MonocularCameraModel,
    fallback_xy: tuple[float, float] | None,
    kp_conf_min: float,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float] | None]:
    """Devuelve `(kp_3d[17, 3], kp_conf[17], ground_xy)` en metros (Z arriba).

    Soporta:
      1) `sample["kp_3d"]`: 17 puntos 3D directos en metros (pruebas sintéticas / estéreo).
      2) `sample["pose"] = {"kp": ..., "sc": ...}` + `(court_x, court_y)` o retroproyección
         al suelo elevada con `camera.lift_pixel_at_ground_xy` para resolver paralaje real.
      3) Solo `(court_x, court_y)` sin keypoints: crea ancla de torso nominal con baja conf.
    """
    kp_3d = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
    kp_conf = np.zeros((NUM_KEYPOINTS,), dtype=np.float32)

    # Caso 1: keypoints 3D explícitos
    raw_3d = sample.get("kp_3d")
    if raw_3d is not None and len(raw_3d) >= NUM_KEYPOINTS:
        arr = np.asarray(raw_3d[:NUM_KEYPOINTS], dtype=np.float32)
        kp_3d[:, :] = arr[:, :3]
        raw_sc = sample.get("kp_sc") or (sample.get("pose") or {}).get("sc")
        if raw_sc is not None and len(raw_sc) >= NUM_KEYPOINTS:
            kp_conf[:] = np.asarray(raw_sc[:NUM_KEYPOINTS], dtype=np.float32)
        else:
            kp_conf[:] = 0.95
        gxy = (
            float(sample["court_x"]) if sample.get("court_x") is not None else float(np.mean(kp_3d[[KP_L_HIP, KP_R_HIP], 0])),
            float(sample["court_y"]) if sample.get("court_y") is not None else float(np.mean(kp_3d[[KP_L_HIP, KP_R_HIP], 1])),
        )
        return kp_3d, kp_conf, gxy

    # Determinar suelo (ground_x, ground_y) de la jugadora
    gx = sample.get("court_x")
    gy = sample.get("court_y")
    ground_xy: tuple[float, float] | None = None
    if gx is not None and gy is not None and math.isfinite(float(gx)) and math.isfinite(float(gy)):
        ground_xy = (float(gx), float(gy))
    elif fallback_xy is not None:
        ground_xy = fallback_xy

    pose = sample.get("pose") or {}
    kp2d = pose.get("kp") or sample.get("kp")
    sc2d = pose.get("sc") or sample.get("sc")

    if kp2d is not None and len(kp2d) >= NUM_KEYPOINTS:
        if sc2d is not None and len(sc2d) >= NUM_KEYPOINTS:
            kp_conf[:] = np.asarray(sc2d[:NUM_KEYPOINTS], dtype=np.float32)
        else:
            kp_conf[:] = 0.85

        # Si no venía court_xy, estimar suelo desde tobillos (o caderas)
        if ground_xy is None:
            ank_pts = [kp2d[i] for i in (KP_L_ANKLE, KP_R_ANKLE) if kp_conf[i] >= kp_conf_min]
            if ank_pts:
                au = float(np.mean([p[0] for p in ank_pts]))
                av = float(np.mean([p[1] for p in ank_pts]))
                ground_xy = camera.ground_point(au, av)

        if ground_xy is not None:
            gx_f, gy_f = ground_xy
            for k in range(NUM_KEYPOINTS):
                if kp_conf[k] < 1e-3:
                    continue
                u, v = float(kp2d[k][0]), float(kp2d[k][1])
                if not (math.isfinite(u) and math.isfinite(v)):
                    kp_conf[k] = 0.0
                    continue
                pt3 = camera.lift_pixel_at_ground_xy(u, v, gx_f, gy_f)
                kp_3d[k, 0] = pt3[0]
                kp_3d[k, 1] = pt3[1]
                kp_3d[k, 2] = pt3[2]
            return kp_3d, kp_conf, ground_xy

    # Caso 3: solo (court_x, court_y) sin pose — ancla de torso conservadora
    if ground_xy is not None:
        gx_f, gy_f = ground_xy
        # Caderas a 0.95 m, hombros a 1.45 m, muñecas a 1.35 m con confianza moderada
        for k, z_nom in (
            (KP_NOSE, 1.65),
            (KP_L_SHOULDER, 1.45), (KP_R_SHOULDER, 1.45),
            (KP_L_ELBOW, 1.25), (KP_R_ELBOW, 1.25),
            (KP_L_WRIST, 1.35), (KP_R_WRIST, 1.35),
            (KP_L_HIP, 0.95), (KP_R_HIP, 0.95),
            (KP_L_ANKLE, 0.08), (KP_R_ANKLE, 0.08),
        ):
            kp_3d[k] = (gx_f, gy_f, z_nom)
            kp_conf[k] = 0.30
    return kp_3d, kp_conf, ground_xy


def _side_to_int(side: str | None) -> int:
    if side == "A":
        return 0
    if side == "B":
        return 1
    return -1


def _int_to_side(code: int) -> str | None:
    if code == 0:
        return "A"
    if code == 1:
        return "B"
    return None


def build_interaction_window(
    changepoint: Changepoint3D,
    *,
    fps: float,
    camera: MonocularCameraModel,
    trajectory_3d: dict[int, tuple[float, float, float]],
    velocity_3d: dict[int, tuple[float, float, float]],
    track_samples: dict[int, list[dict]],
    raw_poses: dict[str, list[dict]] | None = None,
    track_meta: dict[int, dict[str, Any]] | None = None,
    audio_events: dict[str, Any] | None = None,
    net_y: float = 9.0,
    config: InteractionScorerConfig | None = None,
) -> InteractionWindow:
    """Construye la ventana fija `(T=31, N_max=12, K=17)` centrada en `changepoint`."""
    cfg = config or InteractionScorerConfig()
    T = int(cfg.window_frames)
    N_max = int(cfg.max_players)
    K = int(cfg.num_keypoints)
    half_T = T // 2
    f_c = int(changepoint.frame_idx)
    pc = np.asarray(changepoint.pos_3d, dtype=np.float32)
    imp = np.asarray(changepoint.impulse_vec_3d, dtype=np.float32)

    onset_times = _extract_audio_onset_times(audio_events)
    ball_features = np.zeros((T, 10), dtype=np.float32)
    ball_valid_mask = np.zeros((T,), dtype=bool)
    for t_idx in range(T):
        fr = f_c + (t_idx - half_T)
        t_s = fr / float(fps)
        aud = _audio_envelope_at(t_s, onset_times, cfg.audio_onset_tol_s)
        ball_features[t_idx, 6:9] = imp
        ball_features[t_idx, 9] = aud
        if fr in trajectory_3d:
            ball_features[t_idx, 0:3] = trajectory_3d[fr]
            ball_valid_mask[t_idx] = True
            if fr in velocity_3d:
                ball_features[t_idx, 3:6] = velocity_3d[fr]
        elif t_idx == half_T:
            ball_features[t_idx, 0:3] = pc
            ball_features[t_idx, 3:6] = changepoint.vel_in_3d
            ball_valid_mask[t_idx] = True

    audio_center = float(ball_features[half_T, 9])

    # Unificar tracks presentes en [f_c - half_T, f_c + half_T]
    all_tids: set[int] = set(int(tid) for tid in track_samples.keys())
    if raw_poses:
        for k in raw_poses.keys():
            try:
                all_tids.add(int(k))
            except (TypeError, ValueError):
                continue

    f_lo, f_hi = f_c - half_T - 2, f_c + half_T + 2
    active_candidates: list[tuple[float, int, list[dict], list[int], list[dict], list[int]]] = []
    for tid in sorted(all_tids):
        ts_list = track_samples.get(tid, [])
        ps_list = (raw_poses or {}).get(str(tid), [])
        ts_win = [s for s in ts_list if f_lo <= int(s.get("frame", -10**9)) <= f_hi]
        ps_win = [s for s in ps_list if f_lo <= int(s.get("frame", -10**9)) <= f_hi]
        if not ts_win and not ps_win:
            continue
        ts_win.sort(key=lambda s: int(s["frame"]))
        ps_win.sort(key=lambda s: int(s["frame"]))
        ts_frames = [int(s["frame"]) for s in ts_win]
        ps_frames = [int(s["frame"]) for s in ps_win]
        # Distancia aproximada al balón para priorizar los N_max=12 más cercanos si hay >12
        anchor = _find_sample_near(ts_win, ts_frames, f_c, max_delta=half_T) or _find_sample_near(ps_win, ps_frames, f_c, max_delta=half_T)
        dist_rank = 999.0
        if anchor is not None:
            kp3, kpc, gxy = _extract_skeleton_3d(anchor, camera, None, cfg.kp_conf_min)
            valid_k = kpc >= cfg.kp_conf_min
            if np.any(valid_k):
                dist_rank = float(np.min(np.linalg.norm(kp3[valid_k] - pc[None, :], axis=1)))
            elif gxy is not None:
                dist_rank = float(math.hypot(gxy[0] - float(pc[0]), gxy[1] - float(pc[1])))
        active_candidates.append((dist_rank, tid, ts_win, ts_frames, ps_win, ps_frames))

    active_candidates.sort(key=lambda item: (item[0], item[1]))
    chosen = active_candidates[:N_max]

    player_kp_features = np.zeros((T, N_max, K, 4), dtype=np.float32)
    player_kinematics = np.zeros((T, N_max, 9), dtype=np.float32)
    player_mask = np.zeros((N_max,), dtype=bool)
    frame_player_mask = np.zeros((T, N_max), dtype=bool)
    slot_track_ids = np.full((N_max,), -1, dtype=np.int64)
    slot_sides = np.full((N_max,), -1, dtype=np.int8)
    slot_is_libero = np.zeros((N_max,), dtype=bool)
    slot_player_ids_list: list[str | None] = [None] * N_max

    meta_map = track_meta or {}
    for slot_idx, (_, tid, ts_win, ts_frames, ps_win, ps_frames) in enumerate(chosen):
        player_mask[slot_idx] = True
        slot_track_ids[slot_idx] = int(tid)
        meta = meta_map.get(tid) or {}
        slot_player_ids_list[slot_idx] = meta.get("player_id")
        slot_is_libero[slot_idx] = bool(meta.get("is_libero", False))
        side_str = meta.get("side")

        # Extraer serie 3D por cuadro en la ventana
        slot_gxy: list[tuple[float, float] | None] = [None] * T
        last_gxy: tuple[float, float] | None = None
        for t_idx in range(T):
            fr = f_c + (t_idx - half_T)
            s_track = _find_sample_near(ts_win, ts_frames, fr, max_delta=1)
            s_pose = _find_sample_near(ps_win, ps_frames, fr, max_delta=1)
            if s_track is None and s_pose is None:
                continue
            merged: dict[str, Any] = {}
            if s_track is not None:
                merged.update(s_track)
            if s_pose is not None:
                if "pose" in s_pose and "pose" not in merged:
                    merged["pose"] = s_pose["pose"]
                if "kp_3d" in s_pose and "kp_3d" not in merged:
                    merged["kp_3d"] = s_pose["kp_3d"]
                if "kp_sc" in s_pose and "kp_sc" not in merged:
                    merged["kp_sc"] = s_pose["kp_sc"]
                if merged.get("court_x") is None and s_pose.get("court_x") is not None:
                    merged["court_x"] = s_pose["court_x"]
                    merged["court_y"] = s_pose["court_y"]

            kp3, kpc, gxy = _extract_skeleton_3d(merged, camera, last_gxy, cfg.kp_conf_min)
            if gxy is not None:
                last_gxy = gxy
                slot_gxy[t_idx] = gxy
            if not np.any(kpc >= cfg.kp_conf_min) and gxy is None:
                continue

            frame_player_mask[t_idx, slot_idx] = True
            ball_ref = ball_features[t_idx, 0:3] if ball_valid_mask[t_idx] else pc
            # Coordenadas relativas de los 17 keypoints respecto al balón 3D
            player_kp_features[t_idx, slot_idx, :, 0:3] = kp3 - ball_ref[None, :]
            player_kp_features[t_idx, slot_idx, :, 3] = kpc

            # Cinemática vertical (fase de salto) y geometría de extremidades superiores
            ank_z = [float(kp3[i, 2]) for i in (KP_L_ANKLE, KP_R_ANKLE) if kpc[i] >= cfg.kp_conf_min]
            hip_z = [float(kp3[i, 2]) for i in (KP_L_HIP, KP_R_HIP) if kpc[i] >= cfg.kp_conf_min]
            wri_z = [float(kp3[i, 2]) for i in (KP_L_WRIST, KP_R_WRIST) if kpc[i] >= cfg.kp_conf_min]
            sh_pts = [kp3[i] for i in (KP_L_SHOULDER, KP_R_SHOULDER) if kpc[i] >= cfg.kp_conf_min]
            wr_pts = [kp3[i] for i in (KP_L_WRIST, KP_R_WRIST) if kpc[i] >= cfg.kp_conf_min]

            z_ankle = float(min(ank_z)) if ank_z else 0.0
            z_hip = float(np.mean(hip_z)) if hip_z else (z_ankle + 0.95)
            z_wrist_max = float(max(wri_z)) if wri_z else (z_hip + 0.45)

            arm_vec = np.zeros(3, dtype=np.float32)
            if sh_pts and wr_pts:
                sh_mean = np.mean(sh_pts, axis=0)
                wr_top = max(wr_pts, key=lambda p: float(p[2]))
                v_arm = wr_top - sh_mean
                n_arm = float(np.linalg.norm(v_arm))
                if n_arm > 1e-4:
                    arm_vec = (v_arm / n_arm).astype(np.float32)

            head_z = float(kp3[KP_NOSE, 2]) if kpc[KP_NOSE] >= cfg.kp_conf_min else (z_hip + 0.70)
            body_h = max(0.8, head_z - z_ankle)
            player_kinematics[t_idx, slot_idx, 2] = z_ankle
            player_kinematics[t_idx, slot_idx, 3] = z_hip
            player_kinematics[t_idx, slot_idx, 4] = z_wrist_max
            player_kinematics[t_idx, slot_idx, 5:8] = arm_vec
            player_kinematics[t_idx, slot_idx, 8] = body_h

        # Velocidad horizontal del track (Deep OC-SORT / ByteTrack) por diferencias centradas
        valid_ts = [i for i, xy in enumerate(slot_gxy) if xy is not None]
        if len(valid_ts) >= 2:
            for idx_pos, t_i in enumerate(valid_ts):
                t_prev = valid_ts[max(0, idx_pos - 1)]
                t_next = valid_ts[min(len(valid_ts) - 1, idx_pos + 1)]
                dt_v = (t_next - t_prev) / float(fps)
                if dt_v > 1e-4:
                    xy_a = slot_gxy[t_prev]
                    xy_b = slot_gxy[t_next]
                    assert xy_a is not None and xy_b is not None
                    player_kinematics[t_i, slot_idx, 0] = float((xy_b[0] - xy_a[0]) / dt_v)
                    player_kinematics[t_i, slot_idx, 1] = float((xy_b[1] - xy_a[1]) / dt_v)

        if side_str not in ("A", "B"):
            ys_obs = [xy[1] for xy in slot_gxy if xy is not None]
            if ys_obs:
                side_str = "A" if float(np.median(ys_obs)) < net_y else "B"
        slot_sides[slot_idx] = _side_to_int(side_str)

    return InteractionWindow(
        changepoint_frame=f_c,
        ball_features=ball_features,
        ball_valid_mask=ball_valid_mask,
        player_kp_features=player_kp_features,
        player_kinematics=player_kinematics,
        player_mask=player_mask,
        frame_player_mask=frame_player_mask,
        slot_track_ids=slot_track_ids,
        slot_sides=slot_sides,
        slot_is_libero=slot_is_libero,
        slot_player_ids=tuple(slot_player_ids_list),
        audio_onset_score=audio_center,
    )


# ─── Backend 1: Modelo continuo calibrado `biomechanical_prior` ─────────────

def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = float(np.max(logits))
    shifted = logits - m
    lse = float(np.log(np.sum(np.exp(np.clip(shifted, -80.0, 0.0)))))
    return shifted - lse


def _score_biomechanical_prior(
    window: InteractionWindow,
    changepoint: Changepoint3D,
    cfg: InteractionScorerConfig,
    *,
    court_size_m: tuple[float, float] = (9.0, 18.0),
    net_y: float = 9.0,
) -> tuple[np.ndarray, float, float, dict[int, tuple[float, float]]]:
    """Calcula logits físicos continuos `(12, 7)` + `(logit_net, logit_floor)`."""
    N_max = int(cfg.max_players)
    half_T = int(cfg.window_frames) // 2
    sub_w = int(cfg.contact_subwindow_frames)
    t_lo = max(0, half_T - sub_w)
    t_hi = min(int(cfg.window_frames), half_T + sub_w + 1)

    pc = np.asarray(changepoint.pos_3d, dtype=np.float64)
    v_in = np.asarray(changepoint.vel_in_3d, dtype=np.float64)
    v_out = np.asarray(changepoint.vel_out_3d, dtype=np.float64)
    imp = np.asarray(changepoint.impulse_vec_3d, dtype=np.float64)
    imp_mag = float(np.linalg.norm(imp))
    imp_dir = imp / max(imp_mag, 1e-6)
    speed_in = float(np.linalg.norm(v_in))
    ball_z = float(pc[2])
    ball_y = float(pc[1])
    dist_to_net = abs(ball_y - float(net_y))
    court_len = float(court_size_m[1])
    dist_to_baseline = min(abs(ball_y - 0.0), abs(ball_y - court_len))
    vy_reverses = float(v_in[1]) * float(v_out[1]) < 0.0
    vz_out = float(v_out[2])
    vz_in = float(v_in[2])

    player_logits = np.full((N_max, NUM_PLAYER_ACTIONS), -1e9, dtype=np.float64)
    slot_metrics: dict[int, tuple[float, float]] = {}

    for slot in range(N_max):
        if not bool(window.player_mask[slot]):
            continue
        sub_valid = [t for t in range(t_lo, t_hi) if bool(window.frame_player_mask[t, slot])]
        if not sub_valid:
            # Buscar la observación más cercana en la ventana completa con penalización temporal
            all_valid = [t for t in range(int(cfg.window_frames)) if bool(window.frame_player_mask[t, slot])]
            if not all_valid:
                continue
            nearest_t = min(all_valid, key=lambda t: abs(t - half_T))
            sub_valid = [nearest_t]
            temporal_pen = -0.35 * abs(nearest_t - half_T)
        else:
            temporal_pen = 0.0

        best_hand_d = float("inf")
        best_body_d = float("inf")
        best_z_wrist = 0.0
        best_z_ankle = 0.0
        best_z_hip = 0.95
        best_align = 0.0
        has_upper_limb = False

        for t_i in sub_valid:
            rel_kp = window.player_kp_features[t_i, slot, :, 0:3].astype(np.float64)
            conf_kp = window.player_kp_features[t_i, slot, :, 3].astype(np.float64)
            kin = window.player_kinematics[t_i, slot].astype(np.float64)

            best_z_ankle = max(best_z_ankle, float(kin[2]))
            best_z_hip = max(best_z_hip, float(kin[3]))
            best_z_wrist = max(best_z_wrist, float(kin[4]))

            # Puntos de contacto de extremidades superiores: muñecas, manos extrapoladas, antebrazos, codos
            for w_idx, e_idx in ((KP_L_WRIST, KP_L_ELBOW), (KP_R_WRIST, KP_R_ELBOW)):
                if conf_kp[w_idx] >= cfg.kp_conf_min:
                    has_upper_limb = True
                    pw = rel_kp[w_idx]
                    best_hand_d = min(best_hand_d, float(np.linalg.norm(pw)))
                    if conf_kp[e_idx] >= cfg.kp_conf_min:
                        pe = rel_kp[e_idx]
                        hand_tip = pw + 0.35 * (pw - pe)
                        forearm_mid = 0.5 * (pw + pe)
                        best_hand_d = min(
                            best_hand_d,
                            float(np.linalg.norm(hand_tip)),
                            float(np.linalg.norm(forearm_mid)),
                        )
                elif conf_kp[e_idx] >= cfg.kp_conf_min:
                    has_upper_limb = True
                    best_hand_d = min(best_hand_d, float(np.linalg.norm(rel_kp[e_idx])))

            # Puntos de respaldo: hombros, cabeza y caderas
            for b_idx in (KP_L_SHOULDER, KP_R_SHOULDER, KP_NOSE, KP_L_HIP, KP_R_HIP):
                if conf_kp[b_idx] >= cfg.kp_conf_min:
                    best_body_d = min(best_body_d, float(np.linalg.norm(rel_kp[b_idx])))

            arm_vec = kin[5:8]
            if float(np.linalg.norm(arm_vec)) > 0.1 and imp_mag > 0.5:
                align = float(np.dot(imp_dir, arm_vec))
                if abs(align) > abs(best_align):
                    best_align = align

        if has_upper_limb and math.isfinite(best_hand_d):
            d_eff = best_hand_d
            sigma = max(cfg.sigma_hand_3d_m, 0.15)
        elif math.isfinite(best_body_d):
            d_eff = best_body_d
            sigma = max(cfg.sigma_body_3d_m, 0.25)
        else:
            continue

        # 1. Energía espacial 3D (resuelve paralaje porque usa Z real del balón y del esqueleto)
        e_dist = -0.5 * (d_eff / sigma) ** 2

        # 2. Barrera vertical de alcance (penaliza a quien está de pie debajo de un salto alto)
        z_reach = max(best_z_wrist, best_z_hip + 0.55)
        vert_excess = max(0.0, ball_z - (z_reach + 0.25))
        e_vert = -0.5 * (vert_excess / max(cfg.max_vertical_reach_margin_m * 0.65, 0.20)) ** 2

        # 3. Alineación biomecánica impulso ↔ dirección de brazos/salto
        e_align = 0.55 * max(-0.5, best_align)
        if best_z_ankle >= 0.18 and ball_z >= cfg.net_height_m - 0.35:
            # Congruencia con salto vertical activo cerca de altura de red
            e_align += 0.45 * min(1.0, best_z_ankle / 0.45)

        # 4. Congruencia temporal con impacto de audio
        e_audio = cfg.audio_boost_logp * window.audio_onset_score

        base_energy = e_dist + e_vert + e_align + e_audio + temporal_pen
        slot_metrics[slot] = (round(d_eff, 4), round(best_align, 4))

        # 5. Priors continuos por tipo de acción (7 clases VolleyVision, sin cortes booleanos)
        is_jumping = min(1.0, max(0.0, (best_z_ankle - 0.08) / 0.30))
        hands_overhead = min(1.0, max(0.0, (best_z_wrist - (best_z_hip + 0.35)) / 0.45))
        near_net_w = math.exp(-0.5 * (dist_to_net / max(cfg.net_band_m, 0.4)) ** 2)
        near_base_w = math.exp(-0.5 * (dist_to_baseline / max(cfg.serve_baseline_m * 0.7, 0.5)) ** 2)
        above_net_w = 1.0 / (1.0 + math.exp(-(ball_z - (cfg.net_height_m - 0.15)) / 0.22))
        low_ball_w = 1.0 / (1.0 + math.exp((ball_z - 1.75) / 0.30))
        high_imp_w = 1.0 / (1.0 + math.exp(-(imp_mag - 5.5) / 2.0))
        soft_imp_w = 1.0 - high_imp_w
        fast_in_w = 1.0 / (1.0 + math.exp(-(speed_in - 9.0) / 2.5))
        loft_up_w = 1.0 / (1.0 + math.exp(-(vz_out - 1.2) / 1.2))
        down_in_w = 1.0 / (1.0 + math.exp((vz_in + 0.5) / 1.2))

        action_priors = np.array([
            # SERVE: fondo de cancha, impulso dirigido hacia la red, sin venir de ataque rápido
            -0.6 + 1.6 * near_base_w + 0.4 * high_imp_w - 0.8 * near_net_w,
            # RECEPTION: balón bajo/medio cayendo, jugadora en el piso, salida hacia arriba
            -0.2 + 0.9 * low_ball_w + 0.6 * loft_up_w + 0.4 * down_in_w - 0.9 * is_jumping - 0.5 * near_net_w,
            # SET: manos arriba, contacto suave/controlado, trayectoria ascendente
            -0.1 + 1.1 * hands_overhead + 0.8 * soft_imp_w + 0.7 * loft_up_w - 0.5 * high_imp_w,
            # ATTACK: altura de red o salto, impulso fuerte o finta cerca de la red
            -0.25 + 1.1 * above_net_w + 0.85 * is_jumping + 0.6 * high_imp_w + 0.4 * near_net_w,
            # BLOCK: pegado a la red, balón arriba, salto activo, desvío/reversión de vy
            -0.5 + 1.5 * near_net_w + 1.0 * above_net_w + 0.7 * is_jumping + (0.65 if vy_reverses else -0.25),
            # DIG: defensa baja ante ataque rápido
            -0.25 + 1.0 * low_ball_w + 0.85 * fast_in_w + 0.5 * loft_up_w - 0.85 * is_jumping,
            # FREEBALL: respaldo neutral suave
            -0.65 + 0.4 * soft_imp_w + 0.3 * loft_up_w,
        ], dtype=np.float64)

        player_logits[slot, :] = base_energy + action_priors

    # Entidades sin jugadora: NONE_NET y NONE_FLOOR (energía física continua)
    e_net_spatial = -0.5 * (dist_to_net / 0.65) ** 2
    e_net_z = -0.5 * (max(0.0, ball_z - (cfg.net_height_m + 0.12)) / 0.30) ** 2
    net_type_bonus = 1.8 if changepoint.changepoint_type == "net_contact" else 0.0
    net_rev_bonus = 0.6 if (vy_reverses and dist_to_net <= cfg.net_band_m) else -0.4
    logit_net = (
        cfg.none_net_prior_logp
        + e_net_spatial
        + e_net_z
        + net_type_bonus
        + net_rev_bonus
        - 0.35 * window.audio_onset_score
    )

    e_floor_z = -0.5 * (max(0.0, ball_z - 0.25) / 0.35) ** 2
    floor_bounce_bonus = 2.6 if changepoint.changepoint_type == "floor_bounce" else (
        1.1 if (ball_z <= 0.45 and vz_in < -0.5 and vz_out > 0.2) else -1.2
    )
    logit_floor = cfg.none_floor_prior_logp + e_floor_z + floor_bounce_bonus

    return player_logits, float(logit_net), float(logit_floor), slot_metrics


# ─── Backend 2: Modelo neuronal ligero `cross_attention` (shapes fijos XLA) ──

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None     # type: ignore[assignment]
    _TORCH_AVAILABLE = False


if _TORCH_AVAILABLE:
    class BallToSkeletonCrossAttention(nn.Module):
        """Cross-Attention balón→esqueletos con formas estrictamente estáticas `[B, 31, 12, ...]`.

        Compatible con exportación Torch/XLA (TPU) y TensorRT/CUDA (L4) sin recompilación
        por tamaño de equipo porque todas las dimensiones `(T=31, N=12, K=17)` son constantes.
        """

        def __init__(
            self,
            d_model: int = 64,
            num_heads: int = 4,
            window_frames: int = WINDOW_FRAMES,
            max_players: int = MAX_PLAYERS,
            num_keypoints: int = NUM_KEYPOINTS,
            num_actions: int = NUM_PLAYER_ACTIONS,
        ):
            super().__init__()
            self.window_frames = window_frames
            self.max_players = max_players
            self.num_keypoints = num_keypoints
            self.num_actions = num_actions
            self.d_model = d_model

            self.ball_proj = nn.Sequential(
                nn.Linear(10, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            player_in_dim = num_keypoints * 4 + 9
            self.player_proj = nn.Sequential(
                nn.Linear(player_in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            # Dos tokens aprendibles para entidades no-jugadora (NONE_NET, NONE_FLOOR)
            self.non_player_tokens = nn.Parameter(torch.zeros(1, 2, d_model))
            nn.init.normal_(self.non_player_tokens, mean=0.0, std=0.02)

            self.cross_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=num_heads,
                dropout=0.0,
                batch_first=True,
            )
            self.norm = nn.LayerNorm(d_model)
            self.player_head = nn.Linear(d_model * 2, num_actions)
            self.non_player_head = nn.Linear(d_model * 2, 1)

        def forward(
            self,
            ball_features: "torch.Tensor",       # [B, T, 10]
            player_kp_features: "torch.Tensor",  # [B, T, N, K, 4]
            player_kinematics: "torch.Tensor",   # [B, T, N, 9]
            player_mask: "torch.Tensor",         # [B, N] bool
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            B, T, N, K, _ = player_kp_features.shape
            center_t = T // 2

            # Query global del balón (centro + contexto temporal medio)
            ball_seq = self.ball_proj(ball_features)                 # [B, T, D]
            ball_query = (0.6 * ball_seq[:, center_t:center_t + 1, :]
                          + 0.4 * ball_seq.mean(dim=1, keepdim=True))  # [B, 1, D]

            # Tokens espacio-temporales por jugadora (shape estático [B, N, D])
            kp_flat = player_kp_features.reshape(B, T, N, K * 4)
            p_in = torch.cat([kp_flat, player_kinematics], dim=-1)   # [B, T, N, 77]
            p_seq = self.player_proj(p_in)                           # [B, T, N, D]
            p_tokens = (0.6 * p_seq[:, center_t, :, :]
                        + 0.4 * p_seq.mean(dim=1))                   # [B, N, D]

            # Anexar tokens NONE_NET y NONE_FLOOR -> [B, N+2, D]
            np_tokens = self.non_player_tokens.expand(B, -1, -1)
            kv = torch.cat([p_tokens, np_tokens], dim=1)             # [B, N+2, D]

            # Máscara estática de padding (True = ignorar en MultiheadAttention)
            non_pad = torch.zeros((B, 2), dtype=torch.bool, device=player_mask.device)
            key_padding_mask = torch.cat([~player_mask, non_pad], dim=1)  # [B, N+2]

            attn_ctx, _ = self.cross_attn(
                query=ball_query,
                key=kv,
                value=kv,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )                                                        # [B, 1, D]
            ctx = self.norm(ball_query + attn_ctx)                   # [B, 1, D]

            # Logits por jugadora [B, N, A] y por entidades no-jugadora [B, 2]
            ctx_p = ctx.expand(B, N, self.d_model)
            player_logits = self.player_head(torch.cat([p_tokens, ctx_p], dim=-1))
            player_logits = player_logits.masked_fill(~player_mask.unsqueeze(-1), -1e9)

            ctx_np = ctx.expand(B, 2, self.d_model)
            non_player_logits = self.non_player_head(
                torch.cat([np_tokens, ctx_np], dim=-1)
            ).squeeze(-1)                                            # [B, 2]
            return player_logits, non_player_logits


class InteractionScorer:
    """Puntuador unificado Balón-Esqueleto con backends `biomechanical_prior` y `cross_attention`."""

    def __init__(self, config: InteractionScorerConfig | None = None, *, device: str = "cpu"):
        self.config = config or InteractionScorerConfig()
        self.device = device
        self._model: Any = None
        if self.config.backend == "cross_attention":
            if not _TORCH_AVAILABLE:
                raise RuntimeError(
                    "El backend 'cross_attention' requiere PyTorch instalado."
                )
            self._model = BallToSkeletonCrossAttention(
                d_model=self.config.cross_attention_dim,
                num_heads=self.config.cross_attention_heads,
                window_frames=self.config.window_frames,
                max_players=self.config.max_players,
                num_keypoints=self.config.num_keypoints,
                num_actions=NUM_PLAYER_ACTIONS,
            ).to(self.device)
            if self.config.cross_attention_checkpoint:
                ckpt_path = Path(self.config.cross_attention_checkpoint)
                state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
                self._model.load_state_dict(state)
            self._model.eval()

    def score(
        self,
        window: InteractionWindow,
        changepoint: Changepoint3D,
        *,
        court_size_m: tuple[float, float] = (9.0, 18.0),
        net_y: float = 9.0,
    ) -> ChangepointScores:
        """Emite la distribución conjunta calibrada `(entidad, acción, prob)`."""
        cfg = self.config
        N_max = int(cfg.max_players)
        slot_metrics: dict[int, tuple[float, float]] = {}

        if cfg.backend == "biomechanical_prior":
            p_logits, logit_net, logit_floor, slot_metrics = _score_biomechanical_prior(
                window, changepoint, cfg, court_size_m=court_size_m, net_y=net_y
            )
        elif cfg.backend == "cross_attention":
            assert self._model is not None and _TORCH_AVAILABLE
            # También calculamos el prior biomecánico solo como residuo calibrado en cold-start
            # cuando no existe checkpoint entrenado, manteniendo el forward neuronal activo.
            with torch.no_grad():
                bf = torch.from_numpy(window.ball_features).unsqueeze(0).to(self.device)
                pkp = torch.from_numpy(window.player_kp_features).unsqueeze(0).to(self.device)
                pkin = torch.from_numpy(window.player_kinematics).unsqueeze(0).to(self.device)
                pmask = torch.from_numpy(window.player_mask).unsqueeze(0).to(self.device)
                p_out, np_out = self._model(bf, pkp, pkin, pmask)
                p_logits = p_out.squeeze(0).detach().cpu().numpy().astype(np.float64)
                logit_net = float(np_out[0, 0].item())
                logit_floor = float(np_out[0, 1].item())
            if not cfg.cross_attention_checkpoint:
                # Calibración residual con prior físico 3D mientras no exista checkpoint entrenado
                prior_p, prior_net, prior_floor, slot_metrics = _score_biomechanical_prior(
                    window, changepoint, cfg, court_size_m=court_size_m, net_y=net_y
                )
                p_logits = np.where(window.player_mask[:, None], prior_p + 0.1 * p_logits, -1e9)
                logit_net = prior_net + 0.1 * logit_net
                logit_floor = prior_floor + 0.1 * logit_floor
        else:
            raise ValueError(f"Backend de InteractionScorer desconocido: {cfg.backend!r}")

        # Concatenar en vector plano estático [N_max * NUM_PLAYER_ACTIONS + 2] y aplicar log-softmax
        flat_logits = np.empty(N_max * NUM_PLAYER_ACTIONS + 2, dtype=np.float64)
        flat_logits[: N_max * NUM_PLAYER_ACTIONS] = p_logits.reshape(-1)
        flat_logits[-2] = logit_net
        flat_logits[-1] = logit_floor

        temp = max(float(cfg.softmax_temperature), 1e-3)
        scaled = np.where(flat_logits <= -1e8, -1e9, flat_logits / temp)
        log_probs = _log_softmax(scaled)
        probs = np.exp(log_probs)
        # Cero exacto en slots con padding
        p_probs_mat = probs[: N_max * NUM_PLAYER_ACTIONS].reshape(N_max, NUM_PLAYER_ACTIONS)
        p_logp_mat = log_probs[: N_max * NUM_PLAYER_ACTIONS].reshape(N_max, NUM_PLAYER_ACTIONS)
        p_probs_mat[~window.player_mask, :] = 0.0
        none_net_prob = float(probs[-2])
        none_floor_prob = float(probs[-1])
        none_net_logp = float(log_probs[-2])
        none_floor_logp = float(log_probs[-1])

        # Re-normalizar para asegurar suma exacta == 1.0 sin fugas numéricas de padding
        total_p = float(p_probs_mat.sum()) + none_net_prob + none_floor_prob
        if total_p > 0.0:
            p_probs_mat /= total_p
            none_net_prob /= total_p
            none_floor_prob /= total_p

        candidates: list[InteractionCandidate] = []
        for slot in range(N_max):
            if not bool(window.player_mask[slot]):
                continue
            tid = int(window.slot_track_ids[slot])
            pid = window.slot_player_ids[slot]
            side = _int_to_side(int(window.slot_sides[slot]))
            is_lib = bool(window.slot_is_libero[slot])
            d_m, align = slot_metrics.get(slot, (None, 0.0))
            for a_idx, action in enumerate(PLAYER_ACTIONS):
                pr = float(p_probs_mat[slot, a_idx])
                lp = float(p_logp_mat[slot, a_idx])
                candidates.append(InteractionCandidate(
                    entity_id=f"T{tid}",
                    track_id=tid,
                    player_id=pid,
                    side=side,
                    is_libero=is_lib,
                    action=action,
                    prob=pr,
                    log_prob=lp,
                    dist_3d_m=d_m,
                    alignment_score=align,
                ))

        candidates.append(InteractionCandidate(
            entity_id=ENTITY_NONE_NET,
            track_id=None,
            player_id=None,
            side=None,
            is_libero=False,
            action=ACTION_NET_TOUCH,
            prob=none_net_prob,
            log_prob=none_net_logp,
            dist_3d_m=None,
            alignment_score=0.0,
        ))
        candidates.append(InteractionCandidate(
            entity_id=ENTITY_NONE_FLOOR,
            track_id=None,
            player_id=None,
            side=None,
            is_libero=False,
            action=ACTION_FLOOR_BOUNCE,
            prob=none_floor_prob,
            log_prob=none_floor_logp,
            dist_3d_m=None,
            alignment_score=0.0,
        ))
        candidates.sort(key=lambda c: -c.prob)

        # Entropía de Shannon H = -Σ p log p (nats)
        active_probs = np.array([c.prob for c in candidates if c.prob > 1e-12], dtype=np.float64)
        entropy = float(-np.sum(active_probs * np.log(active_probs))) if active_probs.size else 0.0
        total_player_prob = float(p_probs_mat.sum())
        top_player_prob = float(p_probs_mat.max()) if p_probs_mat.size else 0.0

        return ChangepointScores(
            changepoint=changepoint,
            backend=cfg.backend,
            window_shapes=window.tensor_shapes(),
            candidates=candidates,
            player_action_probs=p_probs_mat.astype(np.float32),
            none_net_prob=none_net_prob,
            none_floor_prob=none_floor_prob,
            entropy=round(entropy, 4),
            top_player_prob=round(top_player_prob, 4),
            total_player_prob=round(total_player_prob, 4),
            audio_onset_score=window.audio_onset_score,
        )
