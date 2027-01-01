"""engine.py — Orquestador de alto nivel del Motor Balístico-Probabilístico de Rally.

Conecta los cuatro módulos desacoplados:
  1. `ballistics_3d`       — Ajuste parabólico por tramos 3D con gravedad g = 9.81 m/s².
  2. `interaction_scorer`  — Ventanas estáticas XLA/L4 (`T=31, N_max=12`) y scoring 3D.
  3. `rally_decoder`       — Decodificador global Viterbi / Top-K Beam Search con reglas FIVB.
  4. `vlm_gate`            — Compuerta de escalamiento al juez VLM por margen y entropía.

Preserva íntegramente el contrato de salida esperado por los consumidores aguas abajo
(`player_registry`, `clara_reason`, `match_report`, `event_labels`, `touch_video_fusion`,
`video_judge`) y añade los nuevos campos de telemetría 3D y probabilística de forma aditiva.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

# Garantizar importaciones de módulos hermanos en `src/` si se ejecuta como CLI
_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from contact_events import check_contact_evidence, extract_tracks, require_run_provenance

from .ballistics_3d import (
    BallisticsResult,
    Changepoint3D,
    MonocularCameraModel,
    detect_ballistic_changepoints,
)
from .config import BallisticsConfig, InteractionScorerConfig, RallyDecoderConfig, RallyEngineConfig, VlmGateConfig
from .interaction_scorer import (
    ChangepointScores,
    ENTITY_NONE_FLOOR,
    ENTITY_NONE_NET,
    InteractionScorer,
    build_interaction_window,
)
from .poses import canonical_poses, load_raw_tracks_for_frames
from .rally_decoder import DecodedRally, RallyDecoder
from .vlm_gate import DiscrepancyWindow, VlmEntropyGate, VlmGateDecision
from .window_dumper import MatchWindowDumper, sanitize_match_id

VERSION = "1.0.0"


def _resolve_net_y(data: dict[str, Any]) -> tuple[tuple[float, float], float]:
    cs = data.get("court_size_m") or (data.get("calibration") or {}).get("court_size_m") or [9.0, 18.0]
    cw, cl = float(cs[0]), float(cs[1])
    raw_net = data.get("net_y")
    if raw_net is None:
        raw_net = (data.get("calibration") or {}).get("net_y")
    if raw_net is not None:
        try:
            ny = float(raw_net)
            if 0.0 < ny < cl:
                return (cw, cl), ny
        except (TypeError, ValueError):
            pass
    return (cw, cl), cl / 2.0


def _build_track_meta(data: dict[str, Any]) -> dict[int, dict[str, Any]]:
    meta: dict[int, dict[str, Any]] = {}
    for row in data.get("tracks") or []:
        tid = row.get("id")
        if tid is None:
            continue
        ident = row.get("identity") or {}
        is_libero = bool(
            row.get("is_libero")
            or ident.get("is_libero")
            or str(row.get("role") or ident.get("role") or "").lower() == "libero"
        )
        meta[int(tid)] = {
            "side": row.get("side"),
            "player_id": row.get("player_id"),
            "is_libero": is_libero,
        }
    return meta


def _group_changepoints_into_rallies(
    changepoints: list[Changepoint3D],
    fps: float,
    rally_gap_s: float,
    pauses: list[list[int]] | tuple = (),
) -> list[list[Changepoint3D]]:
    if not changepoints:
        return []
    gap_frames = max(1, int(round(rally_gap_s * fps)))
    groups: list[list[Changepoint3D]] = [[changepoints[0]]]
    for cp in changepoints[1:]:
        prev = groups[-1][-1]
        in_pause_between = any(prev.frame_idx < int(lo) <= cp.frame_idx for lo, _ in pauses)
        if (cp.frame_idx - prev.frame_idx > gap_frames) or in_pause_between:
            groups.append([cp])
        else:
            groups[-1].append(cp)
    return groups


def _serialize_beam_margin(margin: float) -> float | None:
    if margin is None or not math.isfinite(margin):
        return None
    return round(float(margin), 4)


class RallyEngine:
    """Motor Balístico-Probabilístico de Rally (reemplazo integral de `touch_machine`/`touch_gate`)."""

    def __init__(
        self,
        config: RallyEngineConfig | None = None,
        *,
        device: str = "cpu",
    ):
        self.config = config or RallyEngineConfig()
        self.scorer = InteractionScorer(self.config.scorer, device=device)
        self.decoder = RallyDecoder(self.config.decoder)
        self.vlm_gate = VlmEntropyGate(self.config.vlm_gate)

    def process(
        self,
        scouting_data: dict[str, Any],
        *,
        raw_tracks_path: str | Path | None = None,
        raw_poses: dict[str, list[dict]] | None = None,
        audio_events: dict[str, Any] | None = None,
        camera: MonocularCameraModel | None = None,
        judge_fn: Callable[[DiscrepancyWindow], dict[str, Any]] | None = None,
        dump_windows_dir: str | Path | None = None,
        match_id: str | None = None,
    ) -> dict[str, Any]:
        """Ejecuta el motor completo sobre un `scouting_data` y devuelve el dict enriquecido."""
        self.scorer.reset_shadow_telemetry()
        data = copy.deepcopy(require_run_provenance(scouting_data))
        fps = float(data.get("fps") or 60.0)
        court_size, net_y = _resolve_net_y(data)
        pauses = data.get("ball_pause_intervals") or []
        ball_track = data.get("ball_track") or []
        tracks = extract_tracks(data) or {}
        track_meta = _build_track_meta(data)
        audio = audio_events if audio_events is not None else data.get("audio_events")

        # 1. Cámara 3D inicial y detección de rupturas balísticas 3D
        cam = camera or MonocularCameraModel.from_scouting(
            data, raw_tracks=raw_poses, config=self.config.ballistics
        )
        ballistics: BallisticsResult = detect_ballistic_changepoints(
            ball_track,
            fps,
            cam,
            config=self.config.ballistics,
            net_y=net_y,
            pauses=pauses,
        )

        # 2. Carga streaming acotada en RAM de `raw_tracks.json` solo alrededor de changepoints
        poses_canon: dict[str, list[dict]] | None = None
        if raw_poses is not None:
            poses_canon = canonical_poses(raw_poses, data)
        elif raw_tracks_path is not None and Path(raw_tracks_path).exists() and ballistics.changepoints:
            half_win = (self.config.scorer.window_frames // 2) + 4
            target_frames = [cp.frame_idx for cp in ballistics.changepoints]
            streamed = load_raw_tracks_for_frames(raw_tracks_path, target_frames, max_gap=half_win)
            poses_canon = canonical_poses(streamed, data)
            # Refinar escala vertical de la homografía plana con los esqueletos cargados si no hubo anclas
            if (camera is None and cam.mode == "planar_homography_lifted"
                    and cam.assumptions.get("skeleton_anchors_used", 0) == 0 and poses_canon):
                cam = MonocularCameraModel.from_scouting(
                    data, raw_tracks=poses_canon, config=self.config.ballistics
                )
                ballistics = detect_ballistic_changepoints(
                    ball_track,
                    fps,
                    cam,
                    config=self.config.ballistics,
                    net_y=net_y,
                    pauses=pauses,
                )

        # 3. Agrupar changepoints en rallies y ejecutar scoring → Viterbi/Beam → VLM Gate
        cp_rallies = _group_changepoints_into_rallies(
            ballistics.changepoints, fps, self.config.decoder.rally_gap_s, pauses=pauses
        )

        all_touches: list[dict[str, Any]] = []
        rally_records: list[dict[str, Any]] = []
        vlm_windows: list[dict[str, Any]] = []
        n_escalated = 0
        n_reanchored = 0
        n_occluded = 0
        n_env_events = 0

        dumper: MatchWindowDumper | None = None
        if dump_windows_dir is not None:
            resolved_mid = sanitize_match_id(
                match_id
                or data.get("match_id")
                or (data.get("run") or {}).get("match_id")
                or data.get("video")
                or (data.get("run") or {}).get("run_id")
            )
            dumper = MatchWindowDumper(
                dump_windows_dir,
                resolved_mid,
                fps=fps,
                court_size_m=court_size,
                net_y=net_y,
                camera=cam,
                scorer_config=self.config.scorer,
                beam_margin_threshold=self.config.vlm_gate.beam_margin_threshold,
            )

        for rid, cp_group in enumerate(cp_rallies):
            rally_scores: list[ChangepointScores] = []
            rally_windows = []
            for cp in cp_group:
                win = build_interaction_window(
                    cp,
                    fps=fps,
                    camera=cam,
                    trajectory_3d=ballistics.trajectory_3d,
                    velocity_3d=ballistics.velocity_3d,
                    track_samples=tracks,
                    raw_poses=poses_canon,
                    track_meta=track_meta,
                    audio_events=audio,
                    net_y=net_y,
                    config=self.config.scorer,
                )
                sc = self.scorer.score(win, cp, court_size_m=court_size, net_y=net_y)
                rally_scores.append(sc)
                rally_windows.append(win)

            decoded: DecodedRally = self.decoder.decode_rally(
                rally_scores, rally_id=rid, fps=fps, net_y=net_y
            )
            decision: VlmGateDecision = self.vlm_gate.evaluate(
                decoded,
                rally_scores,
                fps=fps,
                net_y=net_y,
                decoder=self.decoder,
                judge_fn=judge_fn,
            )
            if decision.escalate_to_vlm:
                n_escalated += 1
                if decision.discrepancy_window is not None:
                    vlm_windows.append(decision.discrepancy_window.video_judge_payload)
            if decision.reanchored:
                n_reanchored += 1

            best = decision.decoded_rally.best_beam
            if best is None:
                continue

            rally_touches: list[dict[str, Any]] = []
            env_events: list[dict[str, Any]] = []
            margin_ser = _serialize_beam_margin(decision.beam_margin)
            label_src = "rally_engine_vlm_reanchored" if decision.reanchored else "rally_engine_viterbi"

            for step, sc, win in zip(best.steps, rally_scores, rally_windows):
                cp = sc.changepoint
                if step.entity_id in (ENTITY_NONE_NET, ENTITY_NONE_FLOOR):
                    n_env_events += 1
                    env_events.append({
                        "frame": int(cp.frame_idx),
                        "time_s": round(float(cp.time_s), 4),
                        "entity_id": step.entity_id,
                        "action": step.action.lower(),
                        "z_meters": round(float(cp.pos_3d[2]), 4),
                        "pos_3d": list(cp.pos_3d),
                        "contact_prob": round(float(step.contact_prob), 4),
                        "changepoint_type": cp.changepoint_type,
                    })
                    if dumper is not None:
                        dumper.add_changepoint(
                            rally_id=rid,
                            window=win,
                            scores=sc,
                            step=step,
                            decision=decision,
                            best_beam=best,
                            contact_prob=float(step.contact_prob),
                        )
                    continue

                if step.is_occluded:
                    n_occluded += 1

                # Probabilidad calibrada de contacto físico real en este changepoint
                if step.track_id is not None:
                    marginal = sc.player_marginal_probs().get(step.track_id, step.contact_prob)
                    contact_prob = min(1.0, max(step.contact_prob, marginal) * cp.changepoint_confidence)
                else:
                    contact_prob = min(1.0, max(step.contact_prob, sc.total_player_prob) * cp.changepoint_confidence)

                if dumper is not None:
                    dumper.add_changepoint(
                        rally_id=rid,
                        window=win,
                        scores=sc,
                        step=step,
                        decision=decision,
                        best_beam=best,
                        contact_prob=float(contact_prob),
                    )

                is_real = (
                    not cp.is_interpolated
                    and not step.is_occluded
                    and contact_prob >= self.config.real_contact_prob_threshold
                )
                gate_verdict = "real" if is_real else "suspect"
                seq_idx = len(rally_touches)

                touch: dict[str, Any] = {
                    # Campos del contrato existente preservados
                    "frame": int(cp.frame_idx),
                    "time_s": round(float(cp.time_s), 4),
                    "img_x": round(float(cp.img_x), 2),
                    "img_y": round(float(cp.img_y), 2),
                    "court_x": round(float(cp.pos_3d[0]), 4),
                    "court_y": round(float(cp.pos_3d[1]), 4),
                    "track_id": step.track_id,
                    "player_id": step.player_id,
                    "team": step.team,
                    "rally_id": int(rid),
                    "seq_in_rally": int(seq_idx),
                    "label": step.action.lower(),
                    "label_source": label_src,
                    "source": "rally_engine",
                    "contact_confidence": round(float(contact_prob), 4),
                    "gate_verdict": gate_verdict,
                    "is_interpolated": bool(cp.is_interpolated),
                    # Telemetría aditiva nueva (3D + probabilística + compuerta VLM)
                    "z_meters": round(float(cp.pos_3d[2]), 4),
                    "pos_3d": list(cp.pos_3d),
                    "vel_in_3d": list(cp.vel_in_3d),
                    "vel_out_3d": list(cp.vel_out_3d),
                    "impulse_vec_3d": list(cp.impulse_vec_3d),
                    "ballistic_residual": float(cp.ballistic_residual),
                    "contact_prob": round(float(contact_prob), 4),
                    "action_prob": round(float(step.contact_prob), 4),
                    "beam_margin": margin_ser,
                    "escalate_to_vlm": bool(decision.escalate_to_vlm),
                    "changepoint_type": cp.changepoint_type,
                    "is_occluded_touch": bool(step.is_occluded),
                    "fivb_touch_count": int(step.state_after.touch_count),
                    "fivb_fault": step.state_after.fault_reason,
                }
                if step.dist_3d_m is not None:
                    touch["dist_3d_m"] = step.dist_3d_m
                rally_touches.append(touch)
                all_touches.append(touch)

            if rally_touches:
                rally_records.append({
                    "id": int(rid),
                    "start_frame": rally_touches[0]["frame"],
                    "end_frame": rally_touches[-1]["frame"],
                    "duration_s": round((rally_touches[-1]["frame"] - rally_touches[0]["frame"]) / fps, 2),
                    "n_touches": len(rally_touches),
                    "beam_margin": margin_ser,
                    "escalate_to_vlm": bool(decision.escalate_to_vlm),
                    "reanchored": bool(decision.reanchored),
                    "has_fault": bool(best.has_fault),
                    "fault_reason": best.fault_reason,
                    "n_beams_evaluated": len(decision.decoded_rally.beams),
                    "environment_events": env_events,
                    "touches": rally_touches,
                })

        # 4. Validar evidencia de identidad y segmentos vía contrato `player_registry`/`contact_events`
        check_contact_evidence(all_touches, data)

        # Recalcular conteos por jugadora y por track tras `check_contact_evidence`
        if any("player_id" in t for t in all_touches) and "player_registry" in data:
            from player_registry import touch_counts
            global_counts = touch_counts(all_touches)
            for r in rally_records:
                r.update(touch_counts(r["touches"]))
        else:
            by_track: dict[int, int] = defaultdict(int)
            for t in all_touches:
                if t.get("track_id") is not None:
                    by_track[int(t["track_id"])] += 1
            global_counts = {
                "touches_by_player": dict(by_track),
                "touches_by_track": dict(by_track),
            }
            for r in rally_records:
                r_by: dict[int, int] = defaultdict(int)
                for t in r["touches"]:
                    if t.get("track_id") is not None:
                        r_by[int(t["track_id"])] += 1
                r["touches_by_player"] = dict(r_by)
                r["touches_by_track"] = dict(r_by)

        window_dump_summary: dict[str, Any] | None = None
        if dumper is not None:
            dumper.add_hard_negatives(
                ballistics=ballistics,
                track_samples=tracks,
                raw_poses=poses_canon,
                track_meta=track_meta,
                audio_events=audio,
                pauses=pauses,
            )
            window_dump_summary = dumper.flush()

        data["touches"] = all_touches
        data["touch_rallies"] = rally_records
        data.update(global_counts)
        data["vlm_discrepancy_windows"] = vlm_windows
        data["rally_engine_version"] = VERSION
        data["rally_engine_config"] = self.config.to_dict()
        summary_dict: dict[str, Any] = {
            "version": VERSION,
            "camera_mode": ballistics.camera_mode,
            "camera_assumptions": ballistics.camera_assumptions,
            "scorer_backend": self.config.scorer.backend,
            "n_changepoints": len(ballistics.changepoints),
            "n_touches": len(all_touches),
            "n_rallies": len(rally_records),
            "n_occluded_touches": n_occluded,
            "n_environment_events": n_env_events,
            "n_rallies_escalated_vlm": n_escalated,
            "n_rallies_reanchored": n_reanchored,
        }
        shadow_stats = self.scorer.shadow_summary()
        if shadow_stats is not None:
            summary_dict["shadow_telemetry"] = shadow_stats
        if window_dump_summary is not None:
            summary_dict["window_dump"] = window_dump_summary
        data["rally_engine_summary"] = summary_dict
        return data


def run_rally_engine(
    scouting_path: str | Path,
    *,
    out_path: str | Path | None = None,
    raw_tracks_path: str | Path | None = None,
    audio_events_path: str | Path | None = None,
    config: RallyEngineConfig | None = None,
    judge_fn: Callable[[DiscrepancyWindow], dict[str, Any]] | None = None,
    dump_windows_dir: str | Path | None = None,
    match_id: str | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Punto de entrada sobre disco: lee `scouting_data.json` y escribe `scouting_data_enriched.json`."""
    src_path = Path(scouting_path)
    data = require_run_provenance(src_path)
    if raw_tracks_path is None:
        candidate_raw = src_path.parent / "raw_tracks.json"
        if candidate_raw.exists():
            raw_tracks_path = candidate_raw
    audio_events = None
    if audio_events_path is not None and Path(audio_events_path).exists():
        audio_events = json.loads(Path(audio_events_path).read_text(encoding="utf-8"))

    engine = RallyEngine(config=config, device=device)
    enriched = engine.process(
        data,
        raw_tracks_path=raw_tracks_path,
        audio_events=audio_events,
        judge_fn=judge_fn,
        dump_windows_dir=dump_windows_dir,
        match_id=match_id,
    )
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(enriched, ensure_ascii=False), encoding="utf-8")
    return enriched


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="CLARA RallyEngine — Motor Balístico-Probabilístico 3D + Viterbi FIVB"
    )
    ap.add_argument("scouting_json", help="Ruta a scouting_data.json")
    ap.add_argument("-o", "--out", help="Ruta de salida (default: scouting_data_enriched.json)")
    ap.add_argument("--raw-tracks", help="Ruta opcional a raw_tracks.json")
    ap.add_argument("--audio", help="Ruta opcional a audio_events.json")
    ap.add_argument(
        "--scorer-backend",
        "--backend",
        dest="scorer_backend",
        choices=("biomechanical", "shadow", "neural", "biomechanical_prior", "cross_attention"),
        default="biomechanical",
        help="Backend del puntuador Balón-Esqueleto (default: biomechanical)",
    )
    ap.add_argument(
        "--scorer-weights",
        default=None,
        help="Ruta al checkpoint .safetensors para --scorer-backend neural o shadow",
    )
    ap.add_argument(
        "--dump-windows",
        default=None,
        help="Directorio para exportar ventanas normalizadas (<match_id>_windows.npz + _meta.jsonl)",
    )
    ap.add_argument("--match-id", default=None, help="Identificador de partido para --dump-windows")
    ap.add_argument("--device", default="cpu", help="Dispositivo PyTorch para scorer neural (cpu/cuda)")
    ap.add_argument("--beam-margin-threshold", type=float, default=1.5)
    ap.add_argument("--net-height-m", type=float, default=2.24)
    args = ap.parse_args(argv)

    src = Path(args.scouting_json)
    out = Path(args.out) if args.out else src.with_name("scouting_data_enriched.json")
    cfg = RallyEngineConfig(
        ballistics=BallisticsConfig(net_height_m=args.net_height_m),
        scorer=InteractionScorerConfig(
            backend=args.scorer_backend,
            scorer_weights=args.scorer_weights,
            net_height_m=args.net_height_m,
        ),
        decoder=RallyDecoderConfig(net_height_m=args.net_height_m),
        vlm_gate=VlmGateConfig(beam_margin_threshold=args.beam_margin_threshold),
    )
    enriched = run_rally_engine(
        src,
        out_path=out,
        raw_tracks_path=args.raw_tracks,
        audio_events_path=args.audio,
        config=cfg,
        dump_windows_dir=args.dump_windows,
        match_id=args.match_id,
        device=args.device,
    )
    s = enriched["rally_engine_summary"]
    print(
        f"[rally_engine] {s['n_touches']} toques en {s['n_rallies']} rallies "
        f"(backend={s['scorer_backend']}, cam={s['camera_mode']}, "
        f"ocluidos={s['n_occluded_touches']}, escalados_vlm={s['n_rallies_escalated_vlm']}) -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
