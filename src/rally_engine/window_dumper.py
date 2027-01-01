"""window_dumper.py — Exportador compacto de ventanas estáticas (`--dump-windows`).

Por cada changepoint evaluado en un partido (más negativos duros de vuelo libre
muestreados automáticamente), exporta:
  - `<match_id>_windows.npz` (tensores normalizados en `float16`/`bool` con las
    5 claves exactas del contrato neural: `ball_seq`, `player_seq`, `player_mask`,
    `audio_seq`, `event_vec`).
  - `<match_id>_meta.jsonl` (trazabilidad completa, `top4_slots`, `slot_to_track_id`,
    `beam_margin`, `vlm_escalated`, `viterbi_who`, `viterbi_action`, `tier`,
    `sample_weight`, `is_parallax` y anclas 2D para Set-of-Mark).

Clasificación automática de tiers:
  - `tier1_auto_silver`   : margen alto de Viterbi + secuencia FIVB limpia (`sample_weight = 0.55`).
  - `tier2_vlm_gold`      : eventos que dispararon `vlm_gate` o con baja confianza (`0.85..1.0`).
  - `tier3_hard_negative` : ventanas de vuelo libre limpio (preferentemente cruces 2D
                            balón-sobre-jugadora por paralaje), etiquetadas con
                            `WHO_FALSE_CP (14)` y `ACTION_NONE (7)`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from .ballistics_3d import BallisticsResult, Changepoint3D, MonocularCameraModel
from .config import InteractionScorerConfig, MAX_PLAYERS, WINDOW_FRAMES
from .interaction_scorer import (
    ACTION_NONE,
    ACTION_NONE_NAME,
    ACTION_TO_IDX,
    ChangepointScores,
    ENTITY_NONE_FLOOR,
    ENTITY_NONE_NET,
    InteractionWindow,
    KP_L_HIP,
    KP_NOSE,
    KP_R_HIP,
    WHO_FALSE_CP,
    WHO_NONE_FLOOR,
    WHO_NONE_NET,
    _score_biomechanical_prior,
    build_interaction_window,
    window_to_neural_tensors,
)
from .rally_decoder import RallyBeam, RallyStep
from .vlm_gate import VlmGateDecision

TIER_AUTO_SILVER = "tier1_auto_silver"
TIER_VLM_GOLD = "tier2_vlm_gold"
TIER_HARD_NEGATIVE = "tier3_hard_negative"

DEFAULT_SILVER_WEIGHT = 0.55
DEFAULT_HARD_NEG_WEIGHT = 0.75


def sanitize_match_id(raw: str | None) -> str:
    stem = Path(str(raw or "match")).stem
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_")
    return cleaned or "match"


def _top4_slots_from_bio(
    window: InteractionWindow,
    changepoint: Changepoint3D,
    cfg: InteractionScorerConfig,
    *,
    court_size_m: tuple[float, float],
    net_y: float,
) -> list[int]:
    """Devuelve hasta 4 índices de slot ordenados por probabilidad marginal biomecánica."""
    p_logits, _, _, _ = _score_biomechanical_prior(
        window, changepoint, cfg, court_size_m=court_size_m, net_y=net_y
    )
    scores: list[tuple[float, int]] = []
    for slot in range(int(window.player_mask.shape[0])):
        if not bool(window.player_mask[slot]):
            continue
        row = p_logits[slot]
        valid_vals = row[row > -1e8]
        if valid_vals.size == 0:
            continue
        m = float(np.max(valid_vals))
        lse = m + float(np.log(np.sum(np.exp(np.clip(valid_vals - m, -60.0, 0.0)))))
        scores.append((lse, slot))
    scores.sort(key=lambda pair: (-pair[0], pair[1]))
    return [slot for _, slot in scores[:4]]


def _project_slot_anchors_uv(
    window: InteractionWindow,
    changepoint: Changepoint3D,
    camera: MonocularCameraModel,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """Proyecta anclas 2D `(u, v)` de cada slot activo en `t=15` y del balón en `t=-2..+2`."""
    half_T = int(window.ball_features.shape[0]) // 2
    ball_c = window.ball_features[half_T, 0:3].astype(np.float64)
    if not bool(window.ball_valid_mask[half_T]):
        ball_c = np.asarray(changepoint.pos_3d, dtype=np.float64)

    slot_uv: dict[str, list[float]] = {}
    for slot in range(int(window.player_mask.shape[0])):
        if not bool(window.player_mask[slot]):
            continue
        # Elegir cuadro más cercano a t=15 donde el slot está presente
        t_pick = half_T
        if not bool(window.frame_player_mask[t_pick, slot]):
            valid_ts = [
                t for t in range(window.frame_player_mask.shape[0])
                if bool(window.frame_player_mask[t, slot])
            ]
            if not valid_ts:
                continue
            t_pick = min(valid_ts, key=lambda t: abs(t - half_T))

        b_ref = window.ball_features[t_pick, 0:3].astype(np.float64)
        if not bool(window.ball_valid_mask[t_pick]):
            b_ref = ball_c
        rel_kp = window.player_kp_features[t_pick, slot, :, 0:3].astype(np.float64)
        conf_kp = window.player_kp_features[t_pick, slot, :, 3].astype(np.float64)
        abs_kp = rel_kp + b_ref[None, :]
        # Anclar badge sobre la cabeza (nariz + offset arriba) o sobre centro de caderas
        if conf_kp[KP_NOSE] >= 0.2:
            pt = abs_kp[KP_NOSE] + np.array([0.0, 0.0, 0.22])
        elif conf_kp[KP_L_HIP] >= 0.2 or conf_kp[KP_R_HIP] >= 0.2:
            hips = [abs_kp[i] for i in (KP_L_HIP, KP_R_HIP) if conf_kp[i] >= 0.2]
            pt = np.mean(hips, axis=0) + np.array([0.0, 0.0, 0.85])
        else:
            valid_idx = np.where(conf_kp >= 0.1)[0]
            pt = np.mean(abs_kp[valid_idx], axis=0) if valid_idx.size else b_ref
        uv = camera.project(pt)
        if np.all(np.isfinite(uv)):
            slot_uv[str(slot)] = [round(float(uv[0]), 1), round(float(uv[1]), 1)]

    ball_uv_win: dict[str, list[float]] = {}
    for dt in range(-2, 3):
        t_i = half_T + dt
        if 0 <= t_i < window.ball_features.shape[0] and bool(window.ball_valid_mask[t_i]):
            uv = camera.project(window.ball_features[t_i, 0:3].astype(np.float64))
            if np.all(np.isfinite(uv)):
                ball_uv_win[str(dt)] = [round(float(uv[0]), 1), round(float(uv[1]), 1)]
    if "0" not in ball_uv_win and math.isfinite(changepoint.img_x) and math.isfinite(changepoint.img_y):
        ball_uv_win["0"] = [round(float(changepoint.img_x), 1), round(float(changepoint.img_y), 1)]

    return slot_uv, ball_uv_win


def _detect_parallax_case(
    window: InteractionWindow,
    changepoint: Changepoint3D,
    winner_slot: int | None,
    camera: MonocularCameraModel,
) -> bool:
    """Detecta si el balón aéreo (z >= 1.9 m) proyecta en 2D más cerca de otra jugadora en piso."""
    ball_z = float(changepoint.pos_3d[2])
    if ball_z < 1.9:
        return False
    floor_proj = camera.ground_point(float(changepoint.img_x), float(changepoint.img_y))
    if floor_proj is None:
        return False
    fx, fy = float(floor_proj[0]), float(floor_proj[1])
    half_T = int(window.ball_features.shape[0]) // 2
    b_ref = np.asarray(changepoint.pos_3d, dtype=np.float64)

    win_d2 = float("inf")
    other_min_d2 = float("inf")
    for slot in range(int(window.player_mask.shape[0])):
        if not bool(window.player_mask[slot]) or not bool(window.frame_player_mask[half_T, slot]):
            continue
        hips = [
            window.player_kp_features[half_T, slot, i, 0:3].astype(np.float64) + b_ref
            for i in (KP_L_HIP, KP_R_HIP)
            if window.player_kp_features[half_T, slot, i, 3] >= 0.2
        ]
        if not hips:
            continue
        gxy = np.mean(hips, axis=0)
        d2 = math.hypot(float(gxy[0]) - fx, float(gxy[1]) - fy)
        if winner_slot is not None and slot == winner_slot:
            win_d2 = d2
        else:
            other_min_d2 = min(other_min_d2, d2)

    if winner_slot is None:
        return other_min_d2 <= 1.6
    return other_min_d2 <= 1.8 and other_min_d2 + 0.35 < win_d2


def _viterbi_step_to_targets(
    step: RallyStep,
    window: InteractionWindow,
) -> tuple[int, int]:
    """Mapea un `RallyStep` decodificado a `(target_who[0..14], target_action[0..7])`."""
    if step.entity_id == ENTITY_NONE_NET:
        return WHO_NONE_NET, ACTION_NONE
    if step.entity_id == ENTITY_NONE_FLOOR:
        return WHO_NONE_FLOOR, ACTION_NONE
    act_idx = ACTION_TO_IDX.get(str(step.action).upper(), ACTION_NONE)
    if step.track_id is not None:
        matches = np.where(window.slot_track_ids == int(step.track_id))[0]
        if matches.size > 0:
            return int(matches[0]), act_idx
    return WHO_FALSE_CP, ACTION_NONE


def _classify_tier(
    *,
    decision: VlmGateDecision,
    best_beam: RallyBeam,
    step: RallyStep,
    contact_prob: float,
    beam_margin_threshold: float,
) -> tuple[str, float, bool]:
    """Clasifica una ventana en `tier1_auto_silver` o `tier2_vlm_gold` con su `sample_weight`."""
    fivb_clean = (not best_beam.has_fault) and (not step.is_occluded)
    low_margin = (
        math.isfinite(decision.beam_margin)
        and decision.beam_margin < beam_margin_threshold
    )
    if decision.escalate_to_vlm or low_margin or step.is_occluded or contact_prob < 0.70:
        if decision.escalate_to_vlm and decision.reanchored:
            weight = 1.0
        elif decision.escalate_to_vlm:
            weight = 0.90
        else:
            weight = 0.85
        return TIER_VLM_GOLD, weight, fivb_clean
    if fivb_clean:
        return TIER_AUTO_SILVER, DEFAULT_SILVER_WEIGHT, True
    return TIER_VLM_GOLD, 0.85, False


def _sample_hard_negative_frames(
    ballistics: BallisticsResult,
    *,
    fps: float,
    camera: MonocularCameraModel,
    track_samples: dict[int, list[dict]],
    pauses: list[list[int]] | tuple = (),
    max_negatives: int = 24,
) -> list[tuple[int, bool]]:
    """Muestrea cuadros de vuelo libre limpio para `tier3_hard_negative`.

    Prioriza cuadros donde el balón aéreo cruza sobre una jugadora en 2D (paralaje)
    y respeta separación estricta respecto a todos los changepoints detectados.
    """
    traj = ballistics.trajectory_3d
    if not traj:
        return []
    cp_frames = sorted(cp.frame_idx for cp in ballistics.changepoints)
    min_cp_sep = max(12, int(round(0.45 * fps)))
    min_neg_sep = max(15, int(round(0.55 * fps)))
    half_win = WINDOW_FRAMES // 2

    all_frames = sorted(traj.keys())
    if len(all_frames) < WINDOW_FRAMES:
        return []
    f_min = all_frames[0] + half_win
    f_max = all_frames[-1] - half_win
    if f_min > f_max:
        f_min, f_max = all_frames[0], all_frames[-1]

    # Índice rápido frame -> posiciones suelo de jugadoras
    players_by_frame: dict[int, list[tuple[float, float]]] = {}
    for samples in track_samples.values():
        for s in samples:
            cx, cy = s.get("court_x"), s.get("court_y")
            if cx is not None and cy is not None:
                players_by_frame.setdefault(int(s["frame"]), []).append((float(cx), float(cy)))

    scored_candidates: list[tuple[float, bool, int]] = []
    for f in all_frames:
        if f < f_min or f > f_max:
            continue
        if any(int(lo) <= f <= int(hi) for lo, hi in pauses):
            continue
        if any(abs(f - cf) < min_cp_sep for cf in cp_frames):
            continue
        p3 = traj[f]
        if float(p3[2]) < 0.6:
            continue  # evitar botes o balón muerto en el suelo

        uv = camera.project(np.asarray(p3, dtype=np.float64))
        floor_pt = (
            camera.ground_point(float(uv[0]), float(uv[1]))
            if np.all(np.isfinite(uv)) else None
        )
        min_d2 = float("inf")
        if floor_pt is not None:
            for px, py in players_by_frame.get(f, ()):
                d = math.hypot(px - floor_pt[0], py - floor_pt[1])
                if d < min_d2:
                    min_d2 = d
        is_parallax_cross = (float(p3[2]) >= 1.8 and min_d2 <= 1.8)
        # Prioridad: cruces 2D por paralaje (menor distancia 2D primero), luego altura limpia
        priority = (0.0 if is_parallax_cross else 10.0) + min(min_d2, 9.0)
        scored_candidates.append((priority, is_parallax_cross, f))

    scored_candidates.sort(key=lambda item: (item[0], item[2]))
    chosen: list[tuple[int, bool]] = []
    for _, is_par, f in scored_candidates:
        if len(chosen) >= max_negatives:
            break
        if any(abs(f - cf) < min_neg_sep for cf, _ in chosen):
            continue
        chosen.append((f, is_par))
    chosen.sort(key=lambda item: item[0])
    return chosen


class MatchWindowDumper:
    """Acumula ventanas de un partido y escribe `<match_id>_windows.npz` + `<match_id>_meta.jsonl`."""

    def __init__(
        self,
        output_dir: str | Path,
        match_id: str,
        *,
        fps: float,
        court_size_m: tuple[float, float],
        net_y: float,
        camera: MonocularCameraModel,
        scorer_config: InteractionScorerConfig,
        beam_margin_threshold: float = 1.5,
    ):
        self.output_dir = Path(output_dir)
        self.match_id = sanitize_match_id(match_id)
        self.fps = float(fps)
        self.court_size_m = court_size_m
        self.net_y = float(net_y)
        self.camera = camera
        self.scorer_config = scorer_config
        self.beam_margin_threshold = float(beam_margin_threshold)

        self._ball_seqs: list[np.ndarray] = []
        self._player_seqs: list[np.ndarray] = []
        self._player_masks: list[np.ndarray] = []
        self._audio_seqs: list[np.ndarray] = []
        self._event_vecs: list[np.ndarray] = []
        self._meta_rows: list[dict[str, Any]] = []

    def add_changepoint(
        self,
        *,
        rally_id: int,
        window: InteractionWindow,
        scores: ChangepointScores,
        step: RallyStep,
        decision: VlmGateDecision,
        best_beam: RallyBeam,
        contact_prob: float,
    ) -> None:
        cp = scores.changepoint
        tensors = window_to_neural_tensors(
            window,
            cp,
            court_size_m=self.court_size_m,
            net_y=self.net_y,
            dtype=np.float16,
        )
        top4 = _top4_slots_from_bio(
            window, cp, self.scorer_config, court_size_m=self.court_size_m, net_y=self.net_y
        )
        slot_uv, ball_uv = _project_slot_anchors_uv(window, cp, self.camera)
        viterbi_who, viterbi_action = _viterbi_step_to_targets(step, window)
        tier, weight, fivb_clean = _classify_tier(
            decision=decision,
            best_beam=best_beam,
            step=step,
            contact_prob=contact_prob,
            beam_margin_threshold=self.beam_margin_threshold,
        )
        winner_slot = viterbi_who if 0 <= viterbi_who < MAX_PLAYERS else None
        is_parallax = _detect_parallax_case(window, cp, winner_slot, self.camera)
        margin_val = (
            round(float(decision.beam_margin), 4)
            if math.isfinite(decision.beam_margin) else None
        )

        self._append_record(
            tensors=tensors,
            meta={
                "window_idx": len(self._meta_rows),
                "match_id": self.match_id,
                "rally_id": int(rally_id),
                "frame_idx": int(cp.frame_idx),
                "time_s": round(float(cp.time_s), 4),
                "fps": round(self.fps, 3),
                "slot_to_track_id": [int(x) for x in window.slot_track_ids.tolist()],
                "slot_to_player_id": list(window.slot_player_ids),
                "slot_sides": [
                    "A" if int(s) == 0 else ("B" if int(s) == 1 else None)
                    for s in window.slot_sides.tolist()
                ],
                "top4_slots": top4,
                "slot_anchors_uv": slot_uv,
                "ball_uv_window": ball_uv,
                "beam_margin": margin_val,
                "vlm_escalated": bool(decision.escalate_to_vlm),
                "viterbi_who": int(viterbi_who),
                "viterbi_action": int(viterbi_action),
                "viterbi_action_name": (
                    str(step.action).upper() if viterbi_action != ACTION_NONE else ACTION_NONE_NAME
                ),
                "viterbi_track_id": step.track_id,
                "viterbi_player_id": step.player_id,
                "tier": tier,
                "sample_weight": round(float(weight), 4),
                "is_parallax": bool(is_parallax),
                "fivb_clean": bool(fivb_clean),
                "contact_prob": round(float(contact_prob), 4),
                "entropy": round(float(scores.entropy), 4),
                "changepoint_type": cp.changepoint_type,
            },
        )

    def add_hard_negatives(
        self,
        *,
        ballistics: BallisticsResult,
        track_samples: dict[int, list[dict]],
        raw_poses: dict[str, list[dict]] | None,
        track_meta: dict[int, dict[str, Any]],
        audio_events: dict[str, Any] | None,
        pauses: list[list[int]] | tuple = (),
        max_negatives: int | None = None,
    ) -> int:
        cap = (
            max_negatives
            if max_negatives is not None
            else max(2, min(max(len(ballistics.changepoints), 4), 32))
        )
        neg_frames = _sample_hard_negative_frames(
            ballistics,
            fps=self.fps,
            camera=self.camera,
            track_samples=track_samples,
            pauses=pauses,
            max_negatives=cap,
        )
        added = 0
        for f, is_parallax_cross in neg_frames:
            p3 = ballistics.trajectory_3d[f]
            v3 = ballistics.velocity_3d.get(f, (0.0, 0.0, 0.0))
            uv = self.camera.project(np.asarray(p3, dtype=np.float64))
            img_x = float(uv[0]) if np.all(np.isfinite(uv)) else 0.0
            img_y = float(uv[1]) if np.all(np.isfinite(uv)) else 0.0
            fake_cp = Changepoint3D(
                frame_idx=int(f),
                time_s=float(f) / self.fps,
                img_x=img_x,
                img_y=img_y,
                pos_3d=p3,
                vel_in_3d=v3,
                vel_out_3d=v3,
                impulse_vec_3d=(0.0, 0.0, 0.0),
                ballistic_residual=0.0,
                changepoint_confidence=0.0,
                changepoint_type="free_flight_negative",
                bic_gain=0.0,
            )
            win = build_interaction_window(
                fake_cp,
                fps=self.fps,
                camera=self.camera,
                trajectory_3d=ballistics.trajectory_3d,
                velocity_3d=ballistics.velocity_3d,
                track_samples=track_samples,
                raw_poses=raw_poses,
                track_meta=track_meta,
                audio_events=audio_events,
                net_y=self.net_y,
                config=self.scorer_config,
            )
            tensors = window_to_neural_tensors(
                win,
                fake_cp,
                court_size_m=self.court_size_m,
                net_y=self.net_y,
                dtype=np.float16,
            )
            top4 = _top4_slots_from_bio(
                win, fake_cp, self.scorer_config, court_size_m=self.court_size_m, net_y=self.net_y
            )
            slot_uv, ball_uv = _project_slot_anchors_uv(win, fake_cp, self.camera)
            is_par = bool(is_parallax_cross or _detect_parallax_case(win, fake_cp, None, self.camera))
            self._append_record(
                tensors=tensors,
                meta={
                    "window_idx": len(self._meta_rows),
                    "match_id": self.match_id,
                    "rally_id": -1,
                    "frame_idx": int(f),
                    "time_s": round(float(f) / self.fps, 4),
                    "fps": round(self.fps, 3),
                    "slot_to_track_id": [int(x) for x in win.slot_track_ids.tolist()],
                    "slot_to_player_id": list(win.slot_player_ids),
                    "slot_sides": [
                        "A" if int(s) == 0 else ("B" if int(s) == 1 else None)
                        for s in win.slot_sides.tolist()
                    ],
                    "top4_slots": top4,
                    "slot_anchors_uv": slot_uv,
                    "ball_uv_window": ball_uv,
                    "beam_margin": None,
                    "vlm_escalated": False,
                    "viterbi_who": WHO_FALSE_CP,
                    "viterbi_action": ACTION_NONE,
                    "viterbi_action_name": ACTION_NONE_NAME,
                    "viterbi_track_id": None,
                    "viterbi_player_id": None,
                    "tier": TIER_HARD_NEGATIVE,
                    "sample_weight": DEFAULT_HARD_NEG_WEIGHT,
                    "is_parallax": is_par,
                    "fivb_clean": True,
                    "contact_prob": 0.0,
                    "entropy": 0.0,
                    "changepoint_type": "free_flight_negative",
                },
            )
            added += 1
        return added

    def _append_record(self, *, tensors: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
        self._ball_seqs.append(tensors["ball_seq"].astype(np.float16))
        self._player_seqs.append(tensors["player_seq"].astype(np.float16))
        self._player_masks.append(tensors["player_mask"].astype(bool))
        self._audio_seqs.append(tensors["audio_seq"].astype(np.float16))
        self._event_vecs.append(tensors["event_vec"].astype(np.float16))
        self._meta_rows.append(meta)

    def flush(self) -> dict[str, Any]:
        """Escribe `<match_id>_windows.npz` y `<match_id>_meta.jsonl` en disco."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.output_dir / f"{self.match_id}_windows.npz"
        meta_path = self.output_dir / f"{self.match_id}_meta.jsonl"

        if self._meta_rows:
            ball_arr = np.stack(self._ball_seqs, axis=0)
            player_arr = np.stack(self._player_seqs, axis=0)
            mask_arr = np.stack(self._player_masks, axis=0)
            audio_arr = np.stack(self._audio_seqs, axis=0)
            event_arr = np.stack(self._event_vecs, axis=0)
        else:
            ball_arr = np.zeros((0, WINDOW_FRAMES, 10), dtype=np.float16)
            player_arr = np.zeros((0, WINDOW_FRAMES, MAX_PLAYERS, 78), dtype=np.float16)
            mask_arr = np.zeros((0, WINDOW_FRAMES, MAX_PLAYERS), dtype=bool)
            audio_arr = np.zeros((0, WINDOW_FRAMES, 4), dtype=np.float16)
            event_arr = np.zeros((0, 10), dtype=np.float16)

        np.savez_compressed(
            npz_path,
            ball_seq=ball_arr,
            player_seq=player_arr,
            player_mask=mask_arr,
            audio_seq=audio_arr,
            event_vec=event_arr,
        )
        with meta_path.open("w", encoding="utf-8") as fh:
            for row in self._meta_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        tier_counts: dict[str, int] = {}
        for r in self._meta_rows:
            t = str(r.get("tier") or "unknown")
            tier_counts[t] = tier_counts.get(t, 0) + 1

        return {
            "match_id": self.match_id,
            "windows_npz": str(npz_path),
            "meta_jsonl": str(meta_path),
            "n_windows": len(self._meta_rows),
            "tiers": tier_counts,
        }
