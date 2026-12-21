#!/usr/bin/env python3
"""Side-by-side comparison CLI for CLARA ball detector runs (VBallNet & YOLO-ball).

Usage:
    # VBallNet matched A/B (existing default behavior when both runs use vballnet):
    python scripts/compare_ball_detectors.py BASE/scouting_data.json CANDIDATE/scouting_data.json

    # Strict YOLO-ball comparison mode (requires verified completion & all controls):
    python scripts/compare_ball_detectors.py --mode yolo-ball --expect model-only \
        BASE/scouting_data.json CANDIDATE/scouting_data.json

    # Dedicated cross-commit parity check with explicit allowlist of expected changes:
    python scripts/compare_ball_detectors.py --mode parity --allow-change commit \
        OLD_RUN/scouting_data.json NEW_RUN/scouting_data.json

Reads each `scouting_data.json` plus final sibling `progress.json` and
`raw_tracks.json` when available. Marks unavailable historical fields as `N/A`,
reports missing controls as unverified, reports whole-video coverage and
eligible-frame coverage separately, reports incomplete or incomparable runs
explicitly, and exits nonzero (`2`) for invalid matched comparisons.

IMPORTANT: This tool never declares a quality winner from coverage, fewer
rejected detections, rally count, or FPS. True quality requires common human
labels covering contacts, fast attacks, occlusions, and absent-ball frames.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import sys


_SEQ_LEN = 9
_HALF_SEQ = _SEQ_LEN // 2  # 4
_COURT_MARGIN_M = 0.5

_UNVERIFIED_COMMITS = frozenset({"", "unknown", "none", "n/a"})
_SUPPORTED_MODES = ("auto", "vballnet", "yolo-ball", "parity")
_SUPPORTED_EXPECT = ("any", "model-only", "repeat")

_NO_WINNER_DISCLAIMER = (
    "NOTE: Do not declare a quality winner from coverage, fewer rejected "
    "detections, rally count, or FPS. Actual quality requires common human "
    "labels including contacts, fast attacks, occlusions, and absent-ball frames."
)
_SIDE_SPLIT_NOTE = (
    "NOTE: Projected A/B half shares describe where unique real final "
    "detections project on the court plane (not recall). Near/far is never "
    "assigned without confirmed camera orientation."
)


def _first_not_none(*vals):
    for v in vals:
        if v is not None:
            return v
    return None


def _is_num(val) -> bool:
    return (not isinstance(val, bool)
            and isinstance(val, Real)
            and math.isfinite(float(val)))


def _as_int(val):
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, Real) and math.isfinite(float(val)) and float(val).is_integer():
        return int(val)
    return None


def _as_float(val):
    if not _is_num(val):
        return None
    return float(val)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_scouting_path(raw_path: str | Path) -> Path:
    p = Path(raw_path)
    if p.is_dir():
        p = p / "scouting_data.json"
    return p


def _read_json_optional(path: Path) -> tuple[dict | None, str | None]:
    if not path.is_file():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"{path.name}: {exc}"
    if not isinstance(data, dict):
        return None, f"{path.name}: root JSON is not an object"
    return data, None


def _effective_net_y(court_h: float, net_y) -> float:
    ny = _as_float(net_y)
    if ny is not None and 0.0 < ny < court_h:
        return ny
    return court_h / 2.0


def _eligible_frame_set(
    total_frames: int | None,
    step_stride: int | None,
    *,
    detector: str = "vballnet",
) -> set[int] | None:
    """Eligible frame set for a detector.

    - `vballnet`: trims 4 frames at each end of the admitted sequence (`[4:-4]`).
    - `yolo` (single-image): NO 4-frame edge trim; every sampled frame is eligible.
    """
    if total_frames is None or total_frames < 0:
        return None
    if step_stride is None or step_stride < 1:
        return None
    admitted = list(range(0, total_frames, step_stride))
    if detector == "yolo":
        return set(admitted)
    if len(admitted) < _SEQ_LEN:
        return set()
    return set(admitted[_HALF_SEQ:-_HALF_SEQ])


def _extract_unique_real_ball_points(scouting: dict) -> dict[int, dict]:
    """Unique real final detections from `ball_track` only (excludes interpolation/reconstruction)."""
    ball_track = scouting.get("ball_track")
    if not isinstance(ball_track, list):
        return {}
    by_frame: dict[int, dict] = {}
    for entry in ball_track:
        if not isinstance(entry, dict):
            continue
        if entry.get("is_interpolated") is True:
            continue
        if entry.get("interp") is True:
            continue
        fr = _as_int(entry.get("frame"))
        if fr is None or fr < 0:
            continue
        prev = by_frame.get(fr)
        if prev is None:
            by_frame[fr] = entry
        else:
            prev_c = _as_float(prev.get("conf")) or -1.0
            cur_c = _as_float(entry.get("conf")) or -1.0
            if cur_c > prev_c:
                by_frame[fr] = entry
    return by_frame


def _is_reliably_calibrated_full_court(scouting: dict, run_block: dict) -> tuple[bool, str | None]:
    calibrated = scouting.get("calibrated")
    half_court = scouting.get("half_court")
    if calibrated is not True:
        return False, "uncalibrated"
    if half_court is not False:
        return False, "half_court"

    cal_block = run_block.get("calibracion") if isinstance(run_block, dict) else None
    if isinstance(cal_block, dict):
        if cal_block.get("habilitado") is False:
            return False, "calibration_disabled"
        if cal_block.get("visual_qc") is False:
            return False, "visual_qc_failed"
        gate = cal_block.get("gate_score")
        if isinstance(gate, dict) and gate.get("ok") is False:
            return False, "calibration_gate_failed"

    cs = scouting.get("court_size_m")
    if (not isinstance(cs, (list, tuple)) or len(cs) != 2
            or not _is_num(cs[0]) or not _is_num(cs[1])
            or float(cs[0]) <= 0.0 or float(cs[1]) <= 0.0):
        return False, "invalid_court_size"

    return True, None


def _compute_side_split(real_points: dict[int, dict],
                        scouting: dict,
                        run_block: dict,
                        frame_filter: set[int] | None = None) -> dict:
    ok, reason = _is_reliably_calibrated_full_court(scouting, run_block)
    if not ok:
        return {
            "applicable": False,
            "reason": reason,
            "side_a_count": None,
            "side_a_pct": None,
            "side_b_count": None,
            "side_b_pct": None,
            "unknown_oob_count": None,
            "unknown_oob_pct": None,
            "total_real_evaluated": None,
            "net_y_used": None,
        }

    cs = scouting["court_size_m"]
    court_w, court_h = float(cs[0]), float(cs[1])
    eff_net_y = _effective_net_y(court_h, scouting.get("net_y"))

    side_a = 0
    side_b = 0
    unknown_oob = 0
    for fr, pt in real_points.items():
        if frame_filter is not None and fr not in frame_filter:
            continue
        cx = _as_float(pt.get("court_x"))
        cy = _as_float(pt.get("court_y"))
        if cx is None or cy is None:
            unknown_oob += 1
            continue
        if not (-_COURT_MARGIN_M <= cx <= court_w + _COURT_MARGIN_M
                and -_COURT_MARGIN_M <= cy <= court_h + _COURT_MARGIN_M):
            unknown_oob += 1
            continue
        if cy <= eff_net_y:
            side_a += 1
        else:
            side_b += 1

    total = side_a + side_b + unknown_oob
    return {
        "applicable": True,
        "reason": None,
        "side_a_count": side_a,
        "side_a_pct": (round(100.0 * side_a / total, 2) if total > 0 else None),
        "side_b_count": side_b,
        "side_b_pct": (round(100.0 * side_b / total, 2) if total > 0 else None),
        "unknown_oob_count": unknown_oob,
        "unknown_oob_pct": (round(100.0 * unknown_oob / total, 2) if total > 0 else None),
        "total_real_evaluated": total,
        "net_y_used": round(eff_net_y, 3),
    }


def _extract_run_summary(scouting_path: Path) -> dict:
    scouting, scouting_err = _read_json_optional(scouting_path)
    if scouting is None:
        raise FileNotFoundError(
            scouting_err or f"No se encontró {scouting_path}"
        )

    run_dir = scouting_path.parent
    progress, progress_err = _read_json_optional(run_dir / "progress.json")
    raw_tracks_path = run_dir / "raw_tracks.json"
    raw_tracks_sha = _sha256_file(raw_tracks_path)

    run_block = scouting.get("run") if isinstance(scouting.get("run"), dict) else {}
    modelos = run_block.get("modelos") if isinstance(run_block.get("modelos"), dict) else {}
    sig = scouting.get("run_signature") if isinstance(scouting.get("run_signature"), dict) else {}
    sig_params = sig.get("params") if isinstance(sig.get("params"), dict) else {}
    sig_models = sig.get("models") if isinstance(sig.get("models"), dict) else {}
    timing = scouting.get("timing") if isinstance(scouting.get("timing"), dict) else {}
    timing_mpf = timing.get("ms_per_frame") if isinstance(timing.get("ms_per_frame"), dict) else {}
    timing_vb = timing.get("vballnet_counters") if isinstance(timing.get("vballnet_counters"), dict) else {}
    timing_by = timing.get("ball_yolo") if isinstance(timing.get("ball_yolo"), dict) else {}
    vb_meta = scouting.get("vballnet") if isinstance(scouting.get("vballnet"), dict) else {}
    by_meta = scouting.get("ball_yolo") if isinstance(scouting.get("ball_yolo"), dict) else {}
    ball_metrics = scouting.get("ball_metrics") if isinstance(scouting.get("ball_metrics"), dict) else {}
    play_summary = scouting.get("play_summary") if isinstance(scouting.get("play_summary"), dict) else {}
    ball_model_stage = modelos.get("ball") if isinstance(modelos.get("ball"), dict) else {}
    det_stage = modelos.get("deteccion") if isinstance(modelos.get("deteccion"), dict) else {}
    trk_stage = modelos.get("tracking") if isinstance(modelos.get("tracking"), dict) else {}
    pose_stage = modelos.get("pose") if isinstance(modelos.get("pose"), dict) else {}
    ocr_stage = modelos.get("ocr") if isinstance(modelos.get("ocr"), dict) else {}
    cal_stage = run_block.get("calibracion") if isinstance(run_block.get("calibracion"), dict) else {}

    # Completeness checks
    incomplete_reasons: list[str] = []
    if progress_err:
        incomplete_reasons.append(f"progress.json unreadable ({progress_err})")
    if progress is not None:
        phase = progress.get("phase")
        if phase != "done":
            incomplete_reasons.append(f"progress.phase={phase!r} (expected 'done')")
        p_frame = _as_int(progress.get("frame"))
        p_total = _as_int(progress.get("total"))
        if p_total is None or p_total <= 0:
            incomplete_reasons.append(f"progress.total={progress.get('total')!r}")
        elif p_frame != p_total:
            incomplete_reasons.append(f"progress.frame={p_frame} != progress.total={p_total}")

    total_frames = _first_not_none(
        _as_int(scouting.get("total_frames")),
        (_as_int(progress.get("total")) if progress is not None else None),
        _as_int(timing.get("frames")),
    )
    timing_frames = _as_int(timing.get("frames"))
    if total_frames is None or total_frames <= 0:
        incomplete_reasons.append("missing_or_zero_total_frames")
    if (progress is not None and _as_int(progress.get("total")) is not None
            and timing_frames is not None and _as_int(progress.get("total")) != timing_frames):
        incomplete_reasons.append(
            f"timing.frames={timing_frames} != progress.total={progress.get('total')}"
        )

    # Commit verification
    commit = run_block.get("clara_commit") or sig.get("git_commit")
    commit_str = str(commit).strip() if commit is not None else ""
    commit_unverified = commit_str.lower() in _UNVERIFIED_COMMITS
    commit_dirty = bool(sig.get("git_dirty")) or commit_str.endswith("-dirty")

    # VBallNet model identity & config
    ball_detector = scouting.get("ball_detector")
    sig_vb_model = sig_models.get("vballnet") if isinstance(sig_models.get("vballnet"), dict) else {}
    vball_model_name = (
        vb_meta.get("model_name")
        or (ball_model_stage.get("checkpoint") if ball_detector == "vballnet" else None)
        or sig_vb_model.get("path")
    )
    vball_model_sha = (
        vb_meta.get("model_sha256")
        or (ball_model_stage.get("checkpoint_sha256") if ball_detector == "vballnet" else None)
        or sig_vb_model.get("sha256_16")
    )
    vball_contract = vb_meta.get("contract")
    vball_pred_step = _first_not_none(
        _as_int(vb_meta.get("pred_step")),
        _as_int(ball_model_stage.get("pred_step")) if ball_detector == "vballnet" else None,
        (_as_int(progress.get("vballnet_pred_step")) if progress is not None else None),
        _as_int(sig_params.get("vballnet_pred_step")),
        (1 if ball_detector == "vballnet" else None),
    )
    vball_stride = _first_not_none(
        _as_int(vb_meta.get("input_stride")),
        _as_int(sig_params.get("vballnet_stride")),
        _as_int(scouting.get("vballnet_stride")),
    )
    vball_threshold = (
        _as_float(vb_meta.get("threshold"))
        if vb_meta.get("threshold") is not None
        else _as_float(sig_params.get("vballnet_threshold"))
    )

    # YOLO-ball model identity & config
    sig_by_model = sig_models.get("ball_yolo") if isinstance(sig_models.get("ball_yolo"), dict) else {}
    ball_yolo_mode = by_meta.get("mode")
    ball_yolo_model_name = (
        by_meta.get("model_name")
        or (ball_model_stage.get("checkpoint") if ball_detector == "yolo" else None)
        or sig_by_model.get("path")
    )
    ball_yolo_model_sha = (
        by_meta.get("model_sha256")
        or (ball_model_stage.get("checkpoint_sha256") if ball_detector == "yolo" else None)
        or sig_by_model.get("sha256_16")
    )
    ball_yolo_task = (
        by_meta.get("task")
        or (ball_model_stage.get("task") if ball_detector == "yolo" else None)
    )
    ball_yolo_class_ids = (
        by_meta.get("class_ids")
        if by_meta.get("class_ids") is not None
        else (ball_model_stage.get("classes") if ball_detector == "yolo" else None)
    )
    ball_yolo_mapping_source = by_meta.get("class_mapping_source")
    ball_yolo_imgsz = _first_not_none(
        _as_int(by_meta.get("imgsz")),
        _as_int(ball_model_stage.get("imgsz")) if ball_detector == "yolo" else None,
        _as_int(sig_params.get("ball_imgsz")),
    )
    ball_yolo_device = by_meta.get("device")
    ball_yolo_precision = (
        by_meta.get("precision")
        or (ball_model_stage.get("precision") if ball_detector == "yolo" else None)
    )
    ball_yolo_backend = by_meta.get("backend")
    ball_yolo_conf = _first_not_none(
        _as_float(by_meta.get("conf_threshold")),
        _as_float(sig_params.get("ball_conf")),
    )
    ball_yolo_calls = _first_not_none(
        _as_int(by_meta.get("calls")),
        _as_int(timing_by.get("calls")),
        (_as_int(progress.get("ball_yolo_calls")) if progress is not None else None),
    )
    ball_yolo_ms_per_frame = _first_not_none(
        _as_float(timing_by.get("ms_per_frame")),
        (_as_float(progress.get("ball_yolo_ms_per_frame")) if progress is not None else None),
    )
    ball_yolo_candidates = _as_int(by_meta.get("candidate_count"))
    ball_yolo_accepted_real = _as_int(by_meta.get("accepted_real_frame_count"))
    ball_yolo_misses = _as_int(by_meta.get("miss_frames"))

    cache_hit = None
    if "cache_hit" in vb_meta and isinstance(vb_meta["cache_hit"], bool):
        cache_hit = vb_meta["cache_hit"]
    elif "vballnet_cache_hit" in ball_metrics and isinstance(ball_metrics["vballnet_cache_hit"], bool):
        cache_hit = ball_metrics["vballnet_cache_hit"]
    elif progress is not None and isinstance(progress.get("vballnet_cache_hit"), bool):
        cache_hit = progress["vballnet_cache_hit"]

    vb_providers = None
    if isinstance(vb_meta.get("providers"), list):
        vb_providers = list(vb_meta["providers"])
    elif progress is not None and isinstance(progress.get("vballnet_providers"), list):
        vb_providers = list(progress["vballnet_providers"])

    vb_dtype = (
        vb_meta.get("input_dtype")
        or (progress.get("vballnet_dtype") if progress is not None else None)
    )
    vb_raw_sha = (
        vb_meta.get("raw_sha256")
        or (progress.get("vballnet_raw_sha256") if progress is not None else None)
    )

    # Measurements: strictly never reconstruct raw from final coverage
    raw_dets = _as_int(ball_metrics.get("raw_detections"))
    gate_enabled = (
        ball_metrics.get("physics_gate_enabled")
        if isinstance(ball_metrics.get("physics_gate_enabled"), bool)
        else None
    )
    after_gate = _as_int(ball_metrics.get("after_physics_gate"))
    gate_discarded = _as_int(ball_metrics.get("physics_gate_discarded"))
    if gate_enabled is False:
        discarded_pct = None
    elif (raw_dets is not None and raw_dets > 0
          and gate_discarded is not None and gate_enabled is True):
        discarded_pct = round(100.0 * gate_discarded / raw_dets, 2)
    else:
        discarded_pct = None

    post_kalman_real = _as_int(ball_metrics.get("post_kalman_real_frames"))
    post_kalman_interp = _as_int(ball_metrics.get("post_kalman_interpolated_frames"))

    real_points = _extract_unique_real_ball_points(scouting)
    final_real_unique = (
        len(real_points)
        if isinstance(scouting.get("ball_track"), list)
        else _as_int(ball_metrics.get("final_real_unique_frames"))
    )

    # Executed forwards (0 on cache hit, N/A on historical JSONs lacking counter)
    actual_forwards = None
    if ball_detector == "vballnet":
        if cache_hit is True:
            actual_forwards = 0
        elif _as_int(ball_metrics.get("vballnet_executed_forwards")) is not None:
            actual_forwards = _as_int(ball_metrics.get("vballnet_executed_forwards"))
        elif _as_int(timing_vb.get("executed_forwards")) is not None:
            actual_forwards = _as_int(timing_vb.get("executed_forwards"))
        elif progress is not None and _as_int(progress.get("vballnet_executed_forwards")) is not None:
            actual_forwards = _as_int(progress.get("vballnet_executed_forwards"))

    eligible_frames_recorded = _first_not_none(
        _as_int(ball_metrics.get("eligible_frames")),
        _as_int(ball_metrics.get("vballnet_eligible_frames")),
        _as_int(timing_vb.get("eligible_frames")),
    )

    # Loop FPS and final FPS
    loop_fps = None
    if progress is not None and _as_float(progress.get("fps_bucle")) is not None:
        loop_fps = _as_float(progress.get("fps_bucle"))
    elif _as_float(timing.get("loop_fps")) is not None:
        loop_fps = _as_float(timing.get("loop_fps"))

    final_fps = None
    if progress is not None and progress.get("phase") == "done":
        p_tot = _as_int(progress.get("total"))
        p_elapsed_ms = _as_float(progress.get("elapsed_ms"))
        if p_tot is not None and p_tot > 0 and p_elapsed_ms is not None and p_elapsed_ms > 0.0:
            final_fps = round(p_tot * 1000.0 / p_elapsed_ms, 2)
        elif _as_float(progress.get("fps_efectivo")) is not None:
            final_fps = _as_float(progress.get("fps_efectivo"))

    # Annotation policy
    annotate_val = scouting.get("annotate") if isinstance(scouting.get("annotate"), bool) else None
    if annotate_val is None and progress is not None:
        ann_s = _as_float(progress.get("annotation_s"))
        if ann_s is not None and ann_s > 0.0:
            annotate_val = True

    # Group size
    group_size = _first_not_none(
        (_as_int(progress.get("yolo_group_size")) if progress is not None else None),
        _as_int(sig_params.get("yolo_group_size")),
        _as_int(det_stage.get("group_size")),
        1,
    )

    # Fallbacks / environment anomalies (code, message)
    fallbacks: list[tuple[str, str]] = []
    if ball_detector == "vballnet":
        if cache_hit is True:
            fallbacks.append(("vballnet_cache_hit", "vballnet_cache_hit"))
        if vb_providers is not None and cache_hit is not True:
            if not vb_providers or vb_providers[0] == "CPUExecutionProvider":
                fallbacks.append(
                    ("vballnet_provider_fallback", f"vballnet_cpu_only_or_missing_gpu_ep({vb_providers})")
                )
        if vb_dtype is not None and vb_dtype != "tensor(float)":
            fallbacks.append(("vballnet_dtype", f"vballnet_non_fp32_dtype({vb_dtype})"))
    if ball_detector == "yolo":
        if ball_yolo_device is not None and str(ball_yolo_device).strip().lower() == "cpu":
            fallbacks.append(("ball_yolo_device_cpu", "ball_yolo_device_cpu"))
    if progress is not None:
        ydev = progress.get("yolo_device")
        if ydev is not None and str(ydev).strip().lower() == "cpu":
            fallbacks.append(("yolo_device_cpu", "yolo_device_cpu"))
        if scouting.get("yolo_trt") is True and progress.get("yolo_trt") is False:
            fallbacks.append(("yolo_trt_mismatch", "yolo_trt_mismatch"))
    if scouting.get("ball_filter") == "court_projection_fallback":
        fallbacks.append(("ball_filter_fallback", "ball_filter_court_projection_fallback"))

    # Tracker / pose / OCR / player engine normalized signatures
    cal_sha = (
        cal_stage.get("artefacto_sha256")
        if isinstance(cal_stage, dict) else None
    )
    if cal_sha is None and isinstance(sig_models.get("calibration"), dict):
        cal_sha = sig_models["calibration"].get("sha256_16")

    pose_stride = _first_not_none(
        _as_int(scouting.get("pose_stride")),
        _as_int(pose_stage.get("stride")),
        _as_int(sig_params.get("pose_stride")),
        1,
    )
    frame_range = _first_not_none(
        scouting.get("frame_range"),
        run_block.get("frame_range"),
    )
    yolo_engine = _first_not_none(
        scouting.get("yolo_engine"),
        det_stage.get("engine"),
        pose_stage.get("engine"),
    )

    return {
        "path": str(scouting_path),
        "has_progress": progress is not None,
        "has_raw_tracks": raw_tracks_sha is not None,
        "raw_tracks_sha256": raw_tracks_sha,
        "complete": len(incomplete_reasons) == 0,
        "incomplete_reasons": incomplete_reasons,
        "fallbacks": [msg for _, msg in fallbacks],
        "_fallback_pairs": fallbacks,
        "commit": commit_str or None,
        "commit_unverified": commit_unverified,
        "commit_dirty": commit_dirty,
        "control": {
            "source_video_sha256": run_block.get("source_video_sha256"),
            "original_video_sha256": run_block.get("original_video_sha256"),
            "frame_range": frame_range,
            "total_frames": total_frames,
            "duration_s": _as_float(scouting.get("duration_s")),
            "fps": _as_float(scouting.get("fps")),
            "frame_size_px": scouting.get("frame_size_px"),
            "inference_resolution": _as_int(run_block.get("inference_resolution")),
            "calibrated": scouting.get("calibrated"),
            "half_court": scouting.get("half_court"),
            "court_size_m": scouting.get("court_size_m"),
            "net_y": _as_float(scouting.get("net_y")),
            "calibration_sha256": cal_sha,
            "track_court": (
                scouting.get("track_court")
                if isinstance(scouting.get("track_court"), bool)
                else ball_metrics.get("moving_camera_homography_corrected")
            ),
            "pose_mode": scouting.get("pose_mode"),
            "pose_model": scouting.get("pose_model") or pose_stage.get("nombre"),
            "pose_quality": scouting.get("pose_quality"),
            "pose_stride": pose_stride,
            "person_checkpoint_sha256": det_stage.get("checkpoint_sha256"),
            "person_model_name": det_stage.get("nombre"),
            "yolo_engine": yolo_engine,
            "tracker_version": trk_stage.get("version"),
            "tracker_config_sha256": trk_stage.get("config_sha256"),
            "yolo_half": scouting.get("yolo_half"),
            "yolo_trt": scouting.get("yolo_trt"),
            "yolo_device": (
                str(progress.get("yolo_device"))
                if progress and progress.get("yolo_device") is not None else None
            ),
            "yolo_group_size": group_size,
            "stride": _first_not_none(
                _as_int(scouting.get("stride")),
                _as_int(sig_params.get("stride")),
            ),
            "vballnet_stride": vball_stride,
            "vballnet_threshold": vball_threshold,
            "person_conf": _as_float(sig_params.get("person_conf")),
            "ball_conf": _as_float(sig_params.get("ball_conf")),
            "min_track_samples": _as_int(scouting.get("min_track_samples")),
            "identify": scouting.get("identify"),
            "id_model": scouting.get("id_model"),
            "id_max_workers": _as_int(scouting.get("id_max_workers")),
            "ocr_stage": ocr_stage if ocr_stage else None,
            "annotate": annotate_val,
            "physics_gate_enabled": gate_enabled,
        },
        "vballnet": {
            "ball_detector": ball_detector,
            "model_name": vball_model_name,
            "model_sha256": vball_model_sha,
            "contract": vball_contract,
            "pred_step": vball_pred_step,
            "input_stride": vball_stride,
            "threshold": vball_threshold,
            "cache_hit": cache_hit,
            "providers": vb_providers,
            "dtype": vb_dtype,
            "raw_sha256": vb_raw_sha,
            "eligible_frames_recorded": eligible_frames_recorded,
        },
        "ball_yolo": {
            "ball_detector": ball_detector,
            "mode": ball_yolo_mode,
            "model_name": ball_yolo_model_name,
            "model_sha256": ball_yolo_model_sha,
            "task": ball_yolo_task,
            "class_ids": ball_yolo_class_ids,
            "class_mapping_source": ball_yolo_mapping_source,
            "imgsz": ball_yolo_imgsz,
            "device": ball_yolo_device,
            "precision": ball_yolo_precision,
            "backend": ball_yolo_backend,
            "conf_threshold": ball_yolo_conf,
            "calls": ball_yolo_calls,
            "ms_per_frame": ball_yolo_ms_per_frame,
            "candidate_count": ball_yolo_candidates,
            "accepted_real_frame_count": ball_yolo_accepted_real,
            "miss_frames": ball_yolo_misses,
        },
        "metrics": {
            "raw_detections": raw_dets,
            "physics_gate_enabled": gate_enabled,
            "after_physics_gate": after_gate,
            "physics_gate_discarded": gate_discarded,
            "discarded_pct": discarded_pct,
            "post_kalman_real_frames": post_kalman_real,
            "post_kalman_interpolated_frames": post_kalman_interp,
            "final_real_unique_frames": final_real_unique,
            "vballnet_ms_per_frame": _as_float(timing_mpf.get("vballnet")),
            "ball_yolo_ms_per_frame": ball_yolo_ms_per_frame,
            "yolo_ms_per_frame": _as_float(timing_mpf.get("yolo_track")),
            "actual_forwards": actual_forwards,
            "ball_yolo_calls": ball_yolo_calls,
            "ball_yolo_candidates": ball_yolo_candidates,
            "ball_yolo_accepted_real_frames": ball_yolo_accepted_real,
            "ball_yolo_misses": ball_yolo_misses,
            "loop_fps": loop_fps,
            "final_fps": final_fps,
            "n_rallies": _as_int(play_summary.get("n_rallies")),
            "avg_rally_s": _as_float(play_summary.get("avg_rally_s")),
            "longest_rally_s": _as_float(play_summary.get("longest_rally_s")),
            "total_play_s": _as_float(play_summary.get("total_play_s")),
        },
        "_scouting": scouting,
        "_run_block": run_block,
        "_real_points": real_points,
    }


def _classify_vballnet_experiment(base_vb: dict, cand_vb: dict) -> str:
    if (base_vb.get("ball_detector") != "vballnet"
            or cand_vb.get("ball_detector") != "vballnet"):
        return "non_vballnet_or_detector_mismatch"

    b_sha, c_sha = base_vb.get("model_sha256"), cand_vb.get("model_sha256")
    b_name, c_name = base_vb.get("model_name"), cand_vb.get("model_name")
    if b_sha is not None and c_sha is not None:
        model_changed = (b_sha != c_sha)
    else:
        model_changed = (b_name != c_name)

    b_step, c_step = base_vb.get("pred_step"), cand_vb.get("pred_step")
    pred_step_changed = (b_step != c_step)

    if not model_changed and not pred_step_changed:
        return "same_model_same_step"
    if model_changed and not pred_step_changed:
        return "model_only"
    if not model_changed and pred_step_changed:
        return "pred_step_only"
    return "confounded_model_and_pred_step"


def _classify_yolo_ball_experiment(base_by: dict, cand_by: dict) -> str:
    if (base_by.get("ball_detector") != "yolo"
            or cand_by.get("ball_detector") != "yolo"):
        return "non_yolo_or_detector_mismatch"
    b_sha, c_sha = base_by.get("model_sha256"), cand_by.get("model_sha256")
    if not b_sha or not c_sha:
        return "yolo_ball_unverified_model"
    if b_sha != c_sha:
        return "yolo_ball_model_only"
    return "yolo_ball_same_model_repeat"


def _parse_allow_changes(allow_changes) -> set[str]:
    if not allow_changes:
        return set()
    if isinstance(allow_changes, str):
        tokens = [t.strip() for t in allow_changes.split(",") if t.strip()]
    else:
        tokens = []
        for item in allow_changes:
            tokens.extend(t.strip() for t in str(item).split(",") if t.strip())
    return set(tokens)


def compare_runs(
    base_path: str | Path,
    candidate_path: str | Path,
    *,
    mode: str = "auto",
    expect: str = "any",
    allow_changes=None,
) -> dict:
    """Compare two CLARA runs and return a structured report dict."""
    if mode not in _SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode: {mode!r} (expected one of {_SUPPORTED_MODES})")
    if expect not in _SUPPORTED_EXPECT:
        raise ValueError(f"Unsupported expect: {expect!r} (expected one of {_SUPPORTED_EXPECT})")
    allow_set = _parse_allow_changes(allow_changes)
    if allow_set and mode != "parity":
        raise ValueError(
            "--allow-change is only permitted in dedicated --mode parity checks "
            "(never weakens normal vballnet or yolo-ball benchmark comparisons)."
        )

    base_file = _resolve_scouting_path(base_path)
    cand_file = _resolve_scouting_path(candidate_path)
    base = _extract_run_summary(base_file)
    cand = _extract_run_summary(cand_file)

    b_det = base["vballnet"]["ball_detector"]
    c_det = cand["vballnet"]["ball_detector"]
    if mode == "auto":
        effective_mode = "yolo-ball" if (b_det == "yolo" and c_det == "yolo") else "vballnet"
    elif mode == "parity":
        effective_mode = "yolo-ball" if (b_det == "yolo" and c_det == "yolo") else "vballnet"
    else:
        effective_mode = mode
    is_parity = (mode == "parity")
    is_yolo_ball = (effective_mode == "yolo-ball")

    # Collect tagged issues: (tag, message). In parity mode, tags explicitly listed
    # in `allow_set` are moved to `allowed_differences` instead of failing.
    tagged_issues: list[tuple[str, str]] = []
    warnings: list[str] = []
    unverified_controls: list[str] = []

    def _add_issue(tag: str, msg: str) -> None:
        tagged_issues.append((tag, msg))

    # 1. Verified completion
    if not base["complete"]:
        _add_issue("incomplete", f"base incomplete: {', '.join(base['incomplete_reasons'])}")
    if not cand["complete"]:
        _add_issue("incomplete", f"candidate incomplete: {', '.join(cand['incomplete_reasons'])}")
    if is_yolo_ball:
        if not base["has_progress"]:
            _add_issue("missing_progress", "base missing sibling progress.json (completion unverified)")
        if not cand["has_progress"]:
            _add_issue("missing_progress", "candidate missing sibling progress.json (completion unverified)")

    # 2. Commit verification
    if base["commit_unverified"]:
        _add_issue("commit_unverified", f"base commit unverified ({base['commit']!r})")
    if cand["commit_unverified"]:
        _add_issue("commit_unverified", f"candidate commit unverified ({cand['commit']!r})")
    if base["commit"] != cand["commit"]:
        _add_issue("commit", f"commit mismatch: base={base['commit']!r} vs candidate={cand['commit']!r}")
    if base["commit_dirty"]:
        warnings.append(f"base working tree dirty ({base['commit']})")
    if cand["commit_dirty"]:
        warnings.append(f"candidate working tree dirty ({cand['commit']})")

    # 3. Detector mode checks & experiment classification
    bc, cc = base["control"], cand["control"]
    if is_yolo_ball:
        if b_det != "yolo":
            _add_issue("ball_detector", f"base ball_detector={b_det!r} (expected 'yolo')")
        if c_det != "yolo":
            _add_issue("ball_detector", f"candidate ball_detector={c_det!r} (expected 'yolo')")
        experiment_type = _classify_yolo_ball_experiment(base["ball_yolo"], cand["ball_yolo"])
    else:
        if b_det != "vballnet":
            _add_issue("ball_detector", f"base ball_detector={b_det!r} (expected 'vballnet')")
        if c_det != "vballnet":
            _add_issue("ball_detector", f"candidate ball_detector={c_det!r} (expected 'vballnet')")
        experiment_type = _classify_vballnet_experiment(base["vballnet"], cand["vballnet"])
        if experiment_type == "confounded_model_and_pred_step":
            _add_issue(
                "confounded",
                "confounded experiment: both VBallNet model AND pred_step changed "
                "(compare model-only and pred-step-only separately)",
            )

    # 4. Required source video SHA
    if not bc.get("source_video_sha256") or not cc.get("source_video_sha256"):
        unverified_controls.append("source_video_sha256")
        _add_issue(
            "source_video_sha256",
            f"missing source_video_sha256 (base={bc.get('source_video_sha256')!r}, "
            f"candidate={cc.get('source_video_sha256')!r})",
        )
    elif bc["source_video_sha256"] != cc["source_video_sha256"]:
        _add_issue(
            "source_video_sha256",
            f"source_video_sha256 mismatch: {bc['source_video_sha256'][:12]} vs "
            f"{cc['source_video_sha256'][:12]}",
        )

    # 5. Controlled settings comparison
    common_controlled_keys = (
        "original_video_sha256",
        "frame_range",
        "total_frames",
        "duration_s",
        "fps",
        "frame_size_px",
        "inference_resolution",
        "calibrated",
        "half_court",
        "court_size_m",
        "net_y",
        "calibration_sha256",
        "track_court",
        "pose_mode",
        "pose_model",
        "pose_quality",
        "pose_stride",
        "person_checkpoint_sha256",
        "person_model_name",
        "yolo_engine",
        "tracker_version",
        "tracker_config_sha256",
        "yolo_half",
        "yolo_trt",
        "yolo_device",
        "yolo_group_size",
        "stride",
        "person_conf",
        "ball_conf",
        "min_track_samples",
        "identify",
        "id_model",
        "id_max_workers",
        "ocr_stage",
        "annotate",
        "physics_gate_enabled",
    )
    vball_only_controlled = ("vballnet_stride", "vballnet_threshold")
    keys_to_check = (
        common_controlled_keys
        if is_yolo_ball
        else common_controlled_keys + vball_only_controlled
    )

    for k in keys_to_check:
        bv, cv = bc.get(k), cc.get(k)
        if bv != cv:
            _add_issue(k, f"uncontrolled difference in {k}: base={bv!r} vs candidate={cv!r}")

    # Track unverified (missing) controls explicitly
    strict_required_controls = [
        "total_frames", "fps", "frame_size_px", "inference_resolution",
        "calibrated", "half_court", "track_court",
        "pose_mode", "person_model_name", "person_checkpoint_sha256",
        "tracker_version", "tracker_config_sha256",
        "yolo_half", "yolo_trt", "yolo_device", "yolo_group_size",
        "stride", "person_conf", "ball_conf", "min_track_samples",
        "identify", "annotate", "physics_gate_enabled",
    ]
    if bc.get("pose_mode") != "off" or cc.get("pose_mode") != "off":
        strict_required_controls.append("pose_model")
    if bc.get("calibrated") is True or cc.get("calibrated") is True:
        strict_required_controls.append("calibration_sha256")
    if bc.get("yolo_trt") is True or cc.get("yolo_trt") is True:
        strict_required_controls.append("yolo_engine")
    if bc.get("identify") is True or cc.get("identify") is True:
        strict_required_controls.extend(["id_model", "id_max_workers"])

    for k in strict_required_controls:
        if bc.get(k) is None or cc.get(k) is None:
            unverified_controls.append(k)
            if is_yolo_ball:
                _add_issue(
                    f"unverified_{k}",
                    f"unverified control {k}: base={bc.get(k)!r} vs candidate={cc.get(k)!r}",
                )

    # 6. Strict YOLO-ball specific identity, task, class, imgsz, precision & device checks
    if is_yolo_ball:
        bby, cby = base["ball_yolo"], cand["ball_yolo"]
        for side_label, by in (("base", bby), ("candidate", cby)):
            if not by.get("model_sha256") or not by.get("model_name"):
                unverified_controls.append(f"{side_label}.ball_model_identity")
                _add_issue(
                    "ball_model_identity",
                    f"{side_label} ball YOLO model identity unverified "
                    f"(name={by.get('model_name')!r}, sha={by.get('model_sha256')!r})",
                )
            if by.get("task") != "detect":
                _add_issue(
                    "ball_task",
                    f"{side_label} ball YOLO task={by.get('task')!r} (expected 'detect')",
                )
            if not by.get("class_ids") or by.get("class_mapping_source") == "unverified_stub_no_names":
                unverified_controls.append(f"{side_label}.ball_class_ids")
                _add_issue(
                    "ball_class_ids",
                    f"{side_label} ball YOLO class mapping unverified "
                    f"(class_ids={by.get('class_ids')!r}, source={by.get('class_mapping_source')!r})",
                )
            for req_by in ("imgsz", "device", "precision", "backend", "conf_threshold"):
                if by.get(req_by) is None:
                    unverified_controls.append(f"{side_label}.ball_{req_by}")
                    _add_issue(
                        f"unverified_ball_{req_by}",
                        f"{side_label} ball YOLO {req_by} unverified (None)",
                    )
        # Keep ball input size, device, precision, backend, threshold, and mode fixed across comparison
        for match_k in ("mode", "imgsz", "device", "precision", "backend", "conf_threshold"):
            if bby.get(match_k) != cby.get(match_k):
                _add_issue(
                    f"ball_{match_k}",
                    f"uncontrolled difference in ball_{match_k}: "
                    f"base={bby.get(match_k)!r} vs candidate={cby.get(match_k)!r}",
                )

        # Model-only vs repeat expectations
        same_ball_hash = (
            bool(bby.get("model_sha256"))
            and bool(cby.get("model_sha256"))
            and bby.get("model_sha256") == cby.get("model_sha256")
        )
        if expect == "model-only" and same_ball_hash:
            _add_issue(
                "ball_model_same_hash",
                "model-only comparison requires different ball model SHA-256 hashes "
                f"(both are {bby['model_sha256'][:12]})",
            )
        elif expect == "repeat" and not same_ball_hash:
            _add_issue(
                "ball_model_sha256",
                "repeat comparison requires identical ball model SHA-256 hashes "
                f"(base={str(bby.get('model_sha256'))[:12]} vs candidate={str(cby.get('model_sha256'))[:12]})",
            )
    else:
        # VBallNet expect checks if explicitly provided
        bvb, cvb = base["vballnet"], cand["vballnet"]
        if expect == "model-only" and experiment_type != "model_only":
            _add_issue(
                "expect_model_only",
                f"expected model-only comparison, got {experiment_type!r}",
            )
        elif expect == "repeat" and experiment_type != "same_model_same_step":
            _add_issue(
                "expect_repeat",
                f"expected same-model repeat comparison, got {experiment_type!r}",
            )
        # Provider difference between runs (e.g. one CUDA, one CPU)
        bp, cp = bvb.get("providers"), cvb.get("providers")
        if bp is not None and cp is not None and bp != cp:
            _add_issue("vballnet_providers", f"vballnet provider mismatch: base={bp} vs candidate={cp}")

    # 7. Compare raw_tracks.json when available
    raw_tracks_match = None
    if base["has_raw_tracks"] and cand["has_raw_tracks"]:
        raw_tracks_match = (base["raw_tracks_sha256"] == cand["raw_tracks_sha256"])
        if not raw_tracks_match:
            _add_issue(
                "raw_tracks",
                f"raw_tracks.json mismatch: base={base['raw_tracks_sha256'][:12]} "
                f"vs candidate={cand['raw_tracks_sha256'][:12]}",
            )
    elif base["has_raw_tracks"] != cand["has_raw_tracks"]:
        warnings.append("raw_tracks.json present on only one run")

    # 8. Provider/device fallback & cache hits
    for side_label, info in (("base", base), ("candidate", cand)):
        for fb_tag, fb_msg in info["_fallback_pairs"]:
            _add_issue(fb_tag, f"{side_label} fallback/cache flag: {fb_msg}")

    # 9. Parity mode: also verify ball raw parity (unless explicitly allowlisted)
    if is_parity:
        if not allow_set:
            warnings.append("parity mode invoked without --allow-change (strict exact parity)")
        if not is_yolo_ball:
            b_rsha = base["vballnet"].get("raw_sha256")
            c_rsha = cand["vballnet"].get("raw_sha256")
            if b_rsha is not None and c_rsha is not None and b_rsha != c_rsha:
                _add_issue(
                    "vballnet_raw_sha256",
                    f"vballnet_raw_sha256 mismatch: base={b_rsha[:12]} vs candidate={c_rsha[:12]}",
                )
        if base["_real_points"] != cand["_real_points"]:
            _add_issue(
                "ball_track_real",
                "real final ball_track detections differ between parity runs",
            )

    # Apply explicit allowlist ONLY in dedicated parity mode
    issues: list[str] = []
    allowed_differences: list[str] = []
    for tag, msg in tagged_issues:
        if is_parity and tag in allow_set:
            allowed_differences.append(f"[{tag}] {msg}")
        else:
            issues.append(msg)

    # 10. Separate whole-video coverage AND common eligible-frame coverage (real final dets only!)
    det_kind = "yolo" if is_yolo_ball else "vballnet"
    b_step_stride = bc.get("stride") if is_yolo_ball else bc.get("vballnet_stride")
    c_step_stride = cc.get("stride") if is_yolo_ball else cc.get("vballnet_stride")
    b_elig = _eligible_frame_set(bc.get("total_frames"), b_step_stride, detector=det_kind)
    c_elig = _eligible_frame_set(cc.get("total_frames"), c_step_stride, detector=det_kind)
    common_elig = (b_elig & c_elig) if (b_elig is not None and c_elig is not None) else None

    b_real_frames = set(base["_real_points"].keys())
    c_real_frames = set(cand["_real_points"].keys())

    b_tot_f = bc.get("total_frames")
    c_tot_f = cc.get("total_frames")
    b_whole_pct = (
        round(100.0 * len(b_real_frames) / b_tot_f, 2)
        if (b_tot_f is not None and b_tot_f > 0) else None
    )
    c_whole_pct = (
        round(100.0 * len(c_real_frames) / c_tot_f, 2)
        if (c_tot_f is not None and c_tot_f > 0) else None
    )

    if common_elig is not None:
        b_in_common = b_real_frames & common_elig
        c_in_common = c_real_frames & common_elig
        n_common_elig = len(common_elig)
        b_cov_pct = (round(100.0 * len(b_in_common) / n_common_elig, 2)
                     if n_common_elig > 0 else None)
        c_cov_pct = (round(100.0 * len(c_in_common) / n_common_elig, 2)
                     if n_common_elig > 0 else None)
        coverage = {
            "whole_video_frames_base": b_tot_f,
            "whole_video_frames_candidate": c_tot_f,
            "base_whole_video_real_covered": len(b_real_frames),
            "candidate_whole_video_real_covered": len(c_real_frames),
            "base_whole_video_coverage_pct": b_whole_pct,
            "candidate_whole_video_coverage_pct": c_whole_pct,
            "common_eligible_frames": n_common_elig,
            "eligible_edge_trim_applied": (not is_yolo_ball),
            "base_real_covered": len(b_in_common),
            "candidate_real_covered": len(c_in_common),
            "base_coverage_pct": b_cov_pct,
            "candidate_coverage_pct": c_cov_pct,
            "both_detected": len(b_in_common & c_in_common),
            "only_base": len(b_in_common - c_in_common),
            "only_candidate": len(c_in_common - b_in_common),
        }
    else:
        coverage = {
            "whole_video_frames_base": b_tot_f,
            "whole_video_frames_candidate": c_tot_f,
            "base_whole_video_real_covered": len(b_real_frames),
            "candidate_whole_video_real_covered": len(c_real_frames),
            "base_whole_video_coverage_pct": b_whole_pct,
            "candidate_whole_video_coverage_pct": c_whole_pct,
            "common_eligible_frames": None,
            "eligible_edge_trim_applied": (not is_yolo_ball),
            "base_real_covered": None,
            "candidate_real_covered": None,
            "base_coverage_pct": None,
            "candidate_coverage_pct": None,
            "both_detected": None,
            "only_base": None,
            "only_candidate": None,
        }

    # 11. Projected A/B half split (reliably calibrated full court only; unique real final dets)
    base_sides = _compute_side_split(
        base["_real_points"], base["_scouting"], base["_run_block"], frame_filter=common_elig
    )
    cand_sides = _compute_side_split(
        cand["_real_points"], cand["_scouting"], cand["_run_block"], frame_filter=common_elig
    )

    # 12. Deltas (candidate - base)
    def _delta(b_val, c_val):
        if _is_num(b_val) and _is_num(c_val):
            if (isinstance(b_val, int) and not isinstance(b_val, bool)
                    and isinstance(c_val, int) and not isinstance(c_val, bool)):
                return int(c_val) - int(b_val)
            return round(float(c_val) - float(b_val), 3)
        return None

    bm, cm = base["metrics"], cand["metrics"]
    deltas = {
        k: _delta(bm.get(k), cm.get(k))
        for k in (
            "raw_detections", "after_physics_gate", "physics_gate_discarded",
            "discarded_pct", "post_kalman_real_frames", "post_kalman_interpolated_frames",
            "final_real_unique_frames", "vballnet_ms_per_frame", "ball_yolo_ms_per_frame",
            "yolo_ms_per_frame", "actual_forwards", "ball_yolo_calls",
            "ball_yolo_candidates", "ball_yolo_accepted_real_frames", "ball_yolo_misses",
            "loop_fps", "final_fps",
            "n_rallies", "avg_rally_s", "longest_rally_s", "total_play_s",
        )
    }
    deltas["whole_video_coverage_pct"] = _delta(
        coverage.get("base_whole_video_coverage_pct"),
        coverage.get("candidate_whole_video_coverage_pct"),
    )
    deltas["common_coverage_pct"] = _delta(
        coverage.get("base_coverage_pct"), coverage.get("candidate_coverage_pct")
    )

    valid_matched_ab = len(issues) == 0

    def _public(info: dict) -> dict:
        return {k: v for k, v in info.items() if not k.startswith("_")}

    return {
        "valid_matched_ab": valid_matched_ab,
        "comparison_mode": mode,
        "effective_mode": effective_mode,
        "expect": expect,
        "experiment_type": experiment_type,
        "issues": issues,
        "allowed_differences": allowed_differences,
        "unverified_controls": sorted(set(unverified_controls)),
        "warnings": warnings,
        "raw_tracks_match": raw_tracks_match,
        "base": _public(base),
        "candidate": _public(cand),
        "coverage": coverage,
        "projected_sides": {
            "base": base_sides,
            "candidate": cand_sides,
        },
        "deltas": deltas,
        "notes": [_SIDE_SPLIT_NOTE, _NO_WINNER_DISCLAIMER],
    }


def _fmt(val, suffix: str = "", signed: bool = False) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, int):
        return f"{val:+d}{suffix}" if signed else f"{val}{suffix}"
    if isinstance(val, float):
        return f"{val:+.2f}{suffix}" if signed else f"{val:.2f}{suffix}"
    return f"{val}{suffix}"


def _fmt_count_share(count, pct) -> str:
    if count is None:
        return "N/A"
    if pct is None:
        return f"{count} (N/A)"
    return f"{count} ({pct:.2f}%)"


def format_report(report: dict) -> str:
    base = report["base"]
    cand = report["candidate"]
    bm, cm = base["metrics"], cand["metrics"]
    bv, cv = base["vballnet"], cand["vballnet"]
    bby, cby = base["ball_yolo"], cand["ball_yolo"]
    bc, cc = base["control"], cand["control"]
    cov = report["coverage"]
    bs = report["projected_sides"]["base"]
    cs = report["projected_sides"]["candidate"]
    deltas = report["deltas"]
    is_yolo_ball = (report.get("effective_mode") == "yolo-ball")

    lines: list[str] = []
    status = "VALID MATCHED A/B" if report["valid_matched_ab"] else "INVALID / INCOMPARABLE A/B"
    lines.append("=" * 84)
    lines.append(
        f"CLARA Ball Detector Comparison  [{status}]  "
        f"(mode={report['comparison_mode']}/{report['effective_mode']})"
    )
    lines.append(f"Experiment type : {report['experiment_type']}")
    lines.append(f"Base            : {base['path']}")
    lines.append(f"Candidate       : {cand['path']}")
    lines.append("=" * 84)

    def _row(label: str, b_s: str, c_s: str, d_s: str = "") -> None:
        lines.append(f"{label:<34} | {b_s:>18} | {c_s:>18} | {d_s:>12}")

    _row("Metric", "BASE", "CANDIDATE", "DELTA")
    lines.append("-" * 84)
    if is_yolo_ball:
        _row("Ball YOLO model", str(bby.get("model_name") or "N/A")[:18],
             str(cby.get("model_name") or "N/A")[:18], "")
        _row("Ball model SHA256", str(bby.get("model_sha256") or "N/A")[:12],
             str(cby.get("model_sha256") or "N/A")[:12], "")
        _row("Ball task / classes", f"{bby.get('task') or 'N/A'}/{bby.get('class_ids')}",
             f"{cby.get('task') or 'N/A'}/{cby.get('class_ids')}", "")
        _row("Ball imgsz / prec", f"{bby.get('imgsz') or 'N/A'}/{bby.get('precision') or 'N/A'}",
             f"{cby.get('imgsz') or 'N/A'}/{cby.get('precision') or 'N/A'}", "")
        _row("Ball device / conf", f"{bby.get('device') or 'N/A'}/{_fmt(bby.get('conf_threshold'))}",
             f"{cby.get('device') or 'N/A'}/{_fmt(cby.get('conf_threshold'))}", "")
    else:
        _row("Model", str(bv.get("model_name") or "N/A")[:18],
             str(cv.get("model_name") or "N/A")[:18], "")
        _row("Contract", str(bv.get("contract") or "N/A"), str(cv.get("contract") or "N/A"), "")
        _row("Pred step", _fmt(bv.get("pred_step")), _fmt(cv.get("pred_step")), "")
        _row("Input stride", _fmt(bv.get("input_stride")), _fmt(cv.get("input_stride")), "")
        _row("Threshold", _fmt(bv.get("threshold")), _fmt(cv.get("threshold")), "")
        _row("Cache hit", _fmt(bv.get("cache_hit")), _fmt(cv.get("cache_hit")), "")
    _row("Commit", str(base.get("commit") or "N/A (unverified)")[:18],
         str(cand.get("commit") or "N/A (unverified)")[:18], "")
    _row("Physics gate enabled", _fmt(bm.get("physics_gate_enabled")),
         _fmt(cm.get("physics_gate_enabled")), "")
    _row("Raw tracks SHA match", _fmt(report.get("raw_tracks_match")), "", "")
    lines.append("-" * 84)

    # Core counts & ratios
    _row("Raw detections (pre-gate)", _fmt(bm.get("raw_detections")),
         _fmt(cm.get("raw_detections")), _fmt(deltas.get("raw_detections"), signed=True))
    _row("After physics gate", _fmt(bm.get("after_physics_gate")),
         _fmt(cm.get("after_physics_gate")), _fmt(deltas.get("after_physics_gate"), signed=True))
    _row("Gate discarded (%)", _fmt(bm.get("discarded_pct"), "%"),
         _fmt(cm.get("discarded_pct"), "%"), _fmt(deltas.get("discarded_pct"), "%", signed=True))
    _row("Post-Kalman real frames", _fmt(bm.get("post_kalman_real_frames")),
         _fmt(cm.get("post_kalman_real_frames")), _fmt(deltas.get("post_kalman_real_frames"), signed=True))
    _row("Post-Kalman interp frames", _fmt(bm.get("post_kalman_interpolated_frames")),
         _fmt(cm.get("post_kalman_interpolated_frames")),
         _fmt(deltas.get("post_kalman_interpolated_frames"), signed=True))
    _row("Final real unique frames", _fmt(bm.get("final_real_unique_frames")),
         _fmt(cm.get("final_real_unique_frames")),
         _fmt(deltas.get("final_real_unique_frames"), signed=True))
    _row("Whole-video real coverage",
         _fmt_count_share(cov.get("base_whole_video_real_covered"),
                          cov.get("base_whole_video_coverage_pct")),
         _fmt_count_share(cov.get("candidate_whole_video_real_covered"),
                          cov.get("candidate_whole_video_coverage_pct")),
         _fmt(deltas.get("whole_video_coverage_pct"), "%", signed=True))
    _row("Common eligible frames", _fmt(cov.get("common_eligible_frames")),
         _fmt(cov.get("common_eligible_frames")), "")
    _row("Common eligible coverage",
         _fmt_count_share(cov.get("base_real_covered"), cov.get("base_coverage_pct")),
         _fmt_count_share(cov.get("candidate_real_covered"), cov.get("candidate_coverage_pct")),
         _fmt(deltas.get("common_coverage_pct"), "%", signed=True))
    if cov.get("both_detected") is not None:
        _row("Agreement (both / B-only / C-only)",
             f"{cov['both_detected']} / {cov['only_base']} / {cov['only_candidate']}", "", "")
    lines.append("-" * 84)

    # Projected half split (calibrated full court only)
    b_side_a = "N/A" if not bs["applicable"] else _fmt_count_share(bs["side_a_count"], bs["side_a_pct"])
    c_side_a = "N/A" if not cs["applicable"] else _fmt_count_share(cs["side_a_count"], cs["side_a_pct"])
    b_side_b = "N/A" if not bs["applicable"] else _fmt_count_share(bs["side_b_count"], bs["side_b_pct"])
    c_side_b = "N/A" if not cs["applicable"] else _fmt_count_share(cs["side_b_count"], cs["side_b_pct"])
    b_oob = "N/A" if not bs["applicable"] else _fmt_count_share(bs["unknown_oob_count"], bs["unknown_oob_pct"])
    c_oob = "N/A" if not cs["applicable"] else _fmt_count_share(cs["unknown_oob_count"], cs["unknown_oob_pct"])
    _row("Projected half A (real)", b_side_a, c_side_a, "")
    _row("Projected half B (real)", b_side_b, c_side_b, "")
    _row("Unknown / out-of-bounds (real)", b_oob, c_oob, "")
    lines.append("-" * 84)

    # Speed & compute
    if is_yolo_ball:
        _row("Ball YOLO ms/frame", _fmt(bm.get("ball_yolo_ms_per_frame")),
             _fmt(cm.get("ball_yolo_ms_per_frame")),
             _fmt(deltas.get("ball_yolo_ms_per_frame"), signed=True))
        _row("Ball YOLO calls", _fmt(bm.get("ball_yolo_calls")),
             _fmt(cm.get("ball_yolo_calls")), _fmt(deltas.get("ball_yolo_calls"), signed=True))
        _row("Ball YOLO candidates", _fmt(bm.get("ball_yolo_candidates")),
             _fmt(cm.get("ball_yolo_candidates")), _fmt(deltas.get("ball_yolo_candidates"), signed=True))
        _row("Ball YOLO accepted real frames", _fmt(bm.get("ball_yolo_accepted_real_frames")),
             _fmt(cm.get("ball_yolo_accepted_real_frames")),
             _fmt(deltas.get("ball_yolo_accepted_real_frames"), signed=True))
        _row("Ball YOLO misses", _fmt(bm.get("ball_yolo_misses")),
             _fmt(cm.get("ball_yolo_misses")), _fmt(deltas.get("ball_yolo_misses"), signed=True))
    else:
        _row("VBallNet ms/frame", _fmt(bm.get("vballnet_ms_per_frame")),
             _fmt(cm.get("vballnet_ms_per_frame")),
             _fmt(deltas.get("vballnet_ms_per_frame"), signed=True))
        _row("Actual VBallNet forwards", _fmt(bm.get("actual_forwards")),
             _fmt(cm.get("actual_forwards")), _fmt(deltas.get("actual_forwards"), signed=True))
    _row("Player YOLO ms/frame", _fmt(bm.get("yolo_ms_per_frame")),
         _fmt(cm.get("yolo_ms_per_frame")), _fmt(deltas.get("yolo_ms_per_frame"), signed=True))
    _row("Loop FPS (measured wall)", _fmt(bm.get("loop_fps")),
         _fmt(cm.get("loop_fps")), _fmt(deltas.get("loop_fps"), signed=True))
    _row("Final FPS (end-to-end)", _fmt(bm.get("final_fps")),
         _fmt(cm.get("final_fps")), _fmt(deltas.get("final_fps"), signed=True))
    lines.append("-" * 84)

    # Play summary
    _row("play_summary.n_rallies", _fmt(bm.get("n_rallies")),
         _fmt(cm.get("n_rallies")), _fmt(deltas.get("n_rallies"), signed=True))
    _row("play_summary.avg_rally_s", _fmt(bm.get("avg_rally_s"), "s"),
         _fmt(cm.get("avg_rally_s"), "s"), _fmt(deltas.get("avg_rally_s"), "s", signed=True))
    _row("play_summary.longest_rally_s", _fmt(bm.get("longest_rally_s"), "s"),
         _fmt(cm.get("longest_rally_s"), "s"), _fmt(deltas.get("longest_rally_s"), "s", signed=True))
    _row("play_summary.total_play_s", _fmt(bm.get("total_play_s"), "s"),
         _fmt(cm.get("total_play_s"), "s"), _fmt(deltas.get("total_play_s"), "s", signed=True))
    lines.append("=" * 84)

    if bc.get("track_court") or cc.get("track_court"):
        lines.append(
            "INFO: Moving-camera per-frame homography correction (--track-court) "
            "was active; projected court coordinates differ from static-H runs "
            "separately from raw pixel parity."
        )

    if report.get("unverified_controls"):
        lines.append("UNVERIFIED CONTROLS (missing metadata):")
        for uc in report["unverified_controls"]:
            lines.append(f"  - {uc}")
    if report.get("allowed_differences"):
        lines.append("ALLOWLISTED PARITY DIFFERENCES:")
        for ad in report["allowed_differences"]:
            lines.append(f"  - {ad}")
    if report["issues"]:
        lines.append("COMPARABILITY ISSUES (nonzero exit):")
        for issue in report["issues"]:
            lines.append(f"  - {issue}")
    if report["warnings"]:
        lines.append("WARNINGS:")
        for w in report["warnings"]:
            lines.append(f"  - {w}")

    lines.append("")
    lines.append(_SIDE_SPLIT_NOTE)
    lines.append(_NO_WINNER_DISCLAIMER)
    return "\n".join(lines)


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Side-by-side matched A/B comparison for CLARA ball detector runs."
    )
    p.add_argument(
        "base",
        help="Path to BASE/scouting_data.json (or directory containing it).",
    )
    p.add_argument(
        "candidate",
        help="Path to CANDIDATE/scouting_data.json (or directory containing it).",
    )
    p.add_argument(
        "--mode",
        choices=list(_SUPPORTED_MODES),
        default="auto",
        help="Comparison mode: auto (detect vballnet vs yolo-ball), vballnet, "
             "yolo-ball (strict YOLO-ball checks), or parity (cross-commit parity "
             "with explicit --allow-change allowlist).",
    )
    p.add_argument(
        "--expect",
        choices=list(_SUPPORTED_EXPECT),
        default="any",
        help="Expected relationship: any, model-only (require different ball model "
             "hashes & same commit), or repeat (require same ball model hash).",
    )
    p.add_argument(
        "--allow-change",
        action="append",
        default=None,
        help="Comma-separated tag(s) of expected differences (ONLY valid with --mode parity; "
             "e.g. --allow-change commit).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON report instead of the text table.",
    )
    p.add_argument(
        "--json-out",
        default=None,
        help="Optional path to also save the structured JSON report.",
    )
    return p


def main(argv=None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        report = compare_runs(
            args.base,
            args.candidate,
            mode=args.mode,
            expect=args.expect,
            allow_changes=args.allow_change,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_report(report))

    return 0 if report["valid_matched_ab"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
