#!/usr/bin/env python3
"""Side-by-side comparison CLI for CLARA VBallNet detector runs.

Usage:
    python scripts/compare_ball_detectors.py BASE/scouting_data.json CANDIDATE/scouting_data.json
    python scripts/compare_ball_detectors.py BASE_DIR CANDIDATE_DIR [--json] [--json-out report.json]

Reads each `scouting_data.json` plus final sibling `progress.json` and
`raw_tracks.json` when available. Marks unavailable historical fields as `N/A`,
reports incomplete or incomparable runs explicitly, and exits nonzero for
invalid matched A/B comparisons.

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


def _eligible_frame_set(total_frames: int | None, vballnet_stride: int | None) -> set[int] | None:
    if total_frames is None or total_frames < 0:
        return None
    if vballnet_stride is None or vballnet_stride < 1:
        return None
    admitted = list(range(0, total_frames, vballnet_stride))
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
    vb_meta = scouting.get("vballnet") if isinstance(scouting.get("vballnet"), dict) else {}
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
        or ball_model_stage.get("checkpoint")
        or sig_vb_model.get("path")
    )
    vball_model_sha = (
        vb_meta.get("model_sha256")
        or ball_model_stage.get("checkpoint_sha256")
        or sig_vb_model.get("sha256_16")
    )
    vball_contract = vb_meta.get("contract")
    vball_pred_step = _first_not_none(
        _as_int(vb_meta.get("pred_step")),
        _as_int(ball_model_stage.get("pred_step")),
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
    if cache_hit is True:
        actual_forwards = 0
    elif _as_int(ball_metrics.get("vballnet_executed_forwards")) is not None:
        actual_forwards = _as_int(ball_metrics.get("vballnet_executed_forwards"))
    elif _as_int(timing_vb.get("executed_forwards")) is not None:
        actual_forwards = _as_int(timing_vb.get("executed_forwards"))
    elif progress is not None and _as_int(progress.get("vballnet_executed_forwards")) is not None:
        actual_forwards = _as_int(progress.get("vballnet_executed_forwards"))

    eligible_frames_recorded = (
        _as_int(ball_metrics.get("vballnet_eligible_frames"))
        if ball_metrics.get("vballnet_eligible_frames") is not None
        else _as_int(timing_vb.get("eligible_frames"))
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

    # Fallbacks / environment anomalies
    fallbacks: list[str] = []
    if cache_hit is True:
        fallbacks.append("vballnet_cache_hit")
    if ball_detector == "vballnet":
        if vb_providers is not None and cache_hit is not True:
            if not vb_providers or vb_providers[0] == "CPUExecutionProvider":
                fallbacks.append(f"vballnet_cpu_only_or_missing_gpu_ep({vb_providers})")
        if vb_dtype is not None and vb_dtype != "tensor(float)":
            fallbacks.append(f"vballnet_non_fp32_dtype({vb_dtype})")
    if progress is not None:
        ydev = progress.get("yolo_device")
        if ydev is not None and str(ydev).strip().lower() == "cpu":
            fallbacks.append("yolo_device_cpu")
        if scouting.get("yolo_trt") is True and progress.get("yolo_trt") is False:
            fallbacks.append("yolo_trt_mismatch")
    if scouting.get("ball_filter") == "court_projection_fallback":
        fallbacks.append("ball_filter_court_projection_fallback")

    # Tracker / pose / OCR normalized signatures for controlled comparison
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

    return {
        "path": str(scouting_path),
        "has_progress": progress is not None,
        "has_raw_tracks": raw_tracks_sha is not None,
        "raw_tracks_sha256": raw_tracks_sha,
        "complete": len(incomplete_reasons) == 0,
        "incomplete_reasons": incomplete_reasons,
        "fallbacks": fallbacks,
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
            "tracker_version": trk_stage.get("version"),
            "tracker_config_sha256": trk_stage.get("config_sha256"),
            "yolo_half": scouting.get("yolo_half"),
            "yolo_trt": scouting.get("yolo_trt"),
            "yolo_device": (str(progress.get("yolo_device")) if progress and progress.get("yolo_device") is not None else None),
            "yolo_group_size": group_size,
            "stride": _as_int(scouting.get("stride")) or _as_int(sig_params.get("stride")),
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
            "yolo_ms_per_frame": _as_float(timing_mpf.get("yolo_track")),
            "actual_forwards": actual_forwards,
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


def _classify_experiment(base_vb: dict, cand_vb: dict) -> str:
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


def compare_runs(base_path: str | Path, candidate_path: str | Path) -> dict:
    """Compare two CLARA runs and return a structured report dict."""
    base_file = _resolve_scouting_path(base_path)
    cand_file = _resolve_scouting_path(candidate_path)
    base = _extract_run_summary(base_file)
    cand = _extract_run_summary(cand_file)

    issues: list[str] = []
    warnings: list[str] = []

    if not base["complete"]:
        issues.append(f"base incomplete: {', '.join(base['incomplete_reasons'])}")
    if not cand["complete"]:
        issues.append(f"candidate incomplete: {', '.join(cand['incomplete_reasons'])}")

    if base["commit_unverified"]:
        issues.append(f"base commit unverified ({base['commit']!r})")
    if cand["commit_unverified"]:
        issues.append(f"candidate commit unverified ({cand['commit']!r})")
    if base["commit"] != cand["commit"]:
        issues.append(f"commit mismatch: base={base['commit']!r} vs candidate={cand['commit']!r}")
    if base["commit_dirty"]:
        warnings.append(f"base working tree dirty ({base['commit']})")
    if cand["commit_dirty"]:
        warnings.append(f"candidate working tree dirty ({cand['commit']})")

    if base["vballnet"]["ball_detector"] != "vballnet":
        issues.append(f"base ball_detector={base['vballnet']['ball_detector']!r} (expected 'vballnet')")
    if cand["vballnet"]["ball_detector"] != "vballnet":
        issues.append(f"candidate ball_detector={cand['vballnet']['ball_detector']!r} (expected 'vballnet')")

    experiment_type = _classify_experiment(base["vballnet"], cand["vballnet"])
    if experiment_type == "confounded_model_and_pred_step":
        issues.append(
            "confounded experiment: both VBallNet model AND pred_step changed "
            "(compare model-only and pred-step-only separately)"
        )

    # Required controlled fields (must be present & equal for a valid matched A/B)
    bc, cc = base["control"], cand["control"]
    if not bc.get("source_video_sha256") or not cc.get("source_video_sha256"):
        issues.append(
            f"missing source_video_sha256 (base={bc.get('source_video_sha256')!r}, "
            f"candidate={cc.get('source_video_sha256')!r})"
        )
    elif bc["source_video_sha256"] != cc["source_video_sha256"]:
        issues.append(
            f"source_video_sha256 mismatch: {bc['source_video_sha256'][:12]} vs "
            f"{cc['source_video_sha256'][:12]}"
        )

    controlled_keys = (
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
        "tracker_version",
        "tracker_config_sha256",
        "yolo_half",
        "yolo_trt",
        "yolo_device",
        "yolo_group_size",
        "stride",
        "vballnet_stride",
        "vballnet_threshold",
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
    for k in controlled_keys:
        bv, cv = bc.get(k), cc.get(k)
        if bv != cv:
            issues.append(f"uncontrolled difference in {k}: base={bv!r} vs candidate={cv!r}")

    # Compare raw_tracks.json when available
    raw_tracks_match = None
    if base["has_raw_tracks"] and cand["has_raw_tracks"]:
        raw_tracks_match = (base["raw_tracks_sha256"] == cand["raw_tracks_sha256"])
        if not raw_tracks_match:
            issues.append(
                f"raw_tracks.json mismatch: base={base['raw_tracks_sha256'][:12]} "
                f"vs candidate={cand['raw_tracks_sha256'][:12]}"
            )
    elif base["has_raw_tracks"] != cand["has_raw_tracks"]:
        warnings.append("raw_tracks.json present on only one run")

    # Provider/device fallback & cache hits
    for side_label, info in (("base", base), ("candidate", cand)):
        for fb in info["fallbacks"]:
            issues.append(f"{side_label} fallback/cache flag: {fb}")

    # Provider difference between runs (e.g. one CUDA, one CPU)
    bp, cp = base["vballnet"].get("providers"), cand["vballnet"].get("providers")
    if bp is not None and cp is not None and bp != cp:
        issues.append(f"vballnet provider mismatch: base={bp} vs candidate={cp}")

    # Common eligible frame coverage (unique real final detections only!)
    b_elig = _eligible_frame_set(bc.get("total_frames"), bc.get("vballnet_stride"))
    c_elig = _eligible_frame_set(cc.get("total_frames"), cc.get("vballnet_stride"))
    common_elig = (b_elig & c_elig) if (b_elig is not None and c_elig is not None) else None

    b_real_frames = set(base["_real_points"].keys())
    c_real_frames = set(cand["_real_points"].keys())
    if common_elig is not None:
        b_in_common = b_real_frames & common_elig
        c_in_common = c_real_frames & common_elig
        n_common_elig = len(common_elig)
        b_cov_pct = (round(100.0 * len(b_in_common) / n_common_elig, 2)
                     if n_common_elig > 0 else None)
        c_cov_pct = (round(100.0 * len(c_in_common) / n_common_elig, 2)
                     if n_common_elig > 0 else None)
        coverage = {
            "common_eligible_frames": n_common_elig,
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
            "common_eligible_frames": None,
            "base_real_covered": None,
            "candidate_real_covered": None,
            "base_coverage_pct": None,
            "candidate_coverage_pct": None,
            "both_detected": None,
            "only_base": None,
            "only_candidate": None,
        }

    # Projected A/B half split (reliably calibrated full court only; unique real final dets)
    base_sides = _compute_side_split(
        base["_real_points"], base["_scouting"], base["_run_block"], frame_filter=common_elig
    )
    cand_sides = _compute_side_split(
        cand["_real_points"], cand["_scouting"], cand["_run_block"], frame_filter=common_elig
    )

    # Deltas (candidate - base)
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
            "final_real_unique_frames", "vballnet_ms_per_frame", "yolo_ms_per_frame",
            "actual_forwards", "loop_fps", "final_fps",
            "n_rallies", "avg_rally_s", "longest_rally_s", "total_play_s",
        )
    }
    deltas["common_coverage_pct"] = _delta(
        coverage.get("base_coverage_pct"), coverage.get("candidate_coverage_pct")
    )

    valid_matched_ab = len(issues) == 0

    # Strip private raw payloads from returned report
    def _public(info: dict) -> dict:
        return {k: v for k, v in info.items() if not k.startswith("_")}

    return {
        "valid_matched_ab": valid_matched_ab,
        "experiment_type": experiment_type,
        "issues": issues,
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
    bc, cc = base["control"], cand["control"]
    cov = report["coverage"]
    bs = report["projected_sides"]["base"]
    cs = report["projected_sides"]["candidate"]
    deltas = report["deltas"]

    lines: list[str] = []
    status = "VALID MATCHED A/B" if report["valid_matched_ab"] else "INVALID / INCOMPARABLE A/B"
    lines.append("=" * 82)
    lines.append(f"CLARA Ball Detector Comparison  [{status}]")
    lines.append(f"Experiment type : {report['experiment_type']}")
    lines.append(f"Base            : {base['path']}")
    lines.append(f"Candidate       : {cand['path']}")
    lines.append("=" * 82)

    # Context & identity rows
    def _row(label: str, b_s: str, c_s: str, d_s: str = "") -> None:
        lines.append(f"{label:<32} | {b_s:>18} | {c_s:>18} | {d_s:>12}")

    _row("Metric", "BASE", "CANDIDATE", "DELTA")
    lines.append("-" * 82)
    _row("Model", str(bv.get("model_name") or "N/A")[:18], str(cv.get("model_name") or "N/A")[:18], "")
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
    lines.append("-" * 82)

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
    _row("Common eligible frames", _fmt(cov.get("common_eligible_frames")),
         _fmt(cov.get("common_eligible_frames")), "")
    _row("Common eligible coverage",
         _fmt_count_share(cov.get("base_real_covered"), cov.get("base_coverage_pct")),
         _fmt_count_share(cov.get("candidate_real_covered"), cov.get("candidate_coverage_pct")),
         _fmt(deltas.get("common_coverage_pct"), "%", signed=True))
    if cov.get("both_detected") is not None:
        _row("Agreement (both / B-only / C-only)",
             f"{cov['both_detected']} / {cov['only_base']} / {cov['only_candidate']}", "", "")
    lines.append("-" * 82)

    # Projected half split (calibrated full court only)
    if bs["applicable"] and cs["applicable"]:
        _row("Projected half A (real)",
             _fmt_count_share(bs["side_a_count"], bs["side_a_pct"]),
             _fmt_count_share(cs["side_a_count"], cs["side_a_pct"]), "")
        _row("Projected half B (real)",
             _fmt_count_share(bs["side_b_count"], bs["side_b_pct"]),
             _fmt_count_share(cs["side_b_count"], cs["side_b_pct"]), "")
        _row("Unknown / out-of-bounds (real)",
             _fmt_count_share(bs["unknown_oob_count"], bs["unknown_oob_pct"]),
             _fmt_count_share(cs["unknown_oob_count"], cs["unknown_oob_pct"]), "")
    else:
        b_side_str = "N/A" if not bs["applicable"] else _fmt_count_share(bs["side_a_count"], bs["side_a_pct"])
        c_side_str = "N/A" if not cs["applicable"] else _fmt_count_share(cs["side_a_count"], cs["side_a_pct"])
        _row("Projected half A (real)", b_side_str, c_side_str, "")
        b_side_b = "N/A" if not bs["applicable"] else _fmt_count_share(bs["side_b_count"], bs["side_b_pct"])
        c_side_b = "N/A" if not cs["applicable"] else _fmt_count_share(cs["side_b_count"], cs["side_b_pct"])
        _row("Projected half B (real)", b_side_b, c_side_b, "")
        b_oob = "N/A" if not bs["applicable"] else _fmt_count_share(bs["unknown_oob_count"], bs["unknown_oob_pct"])
        c_oob = "N/A" if not cs["applicable"] else _fmt_count_share(cs["unknown_oob_count"], cs["unknown_oob_pct"])
        _row("Unknown / out-of-bounds (real)", b_oob, c_oob, "")
    lines.append("-" * 82)

    # Speed & compute
    _row("VBallNet ms/frame", _fmt(bm.get("vballnet_ms_per_frame")),
         _fmt(cm.get("vballnet_ms_per_frame")), _fmt(deltas.get("vballnet_ms_per_frame"), signed=True))
    _row("YOLO ms/frame", _fmt(bm.get("yolo_ms_per_frame")),
         _fmt(cm.get("yolo_ms_per_frame")), _fmt(deltas.get("yolo_ms_per_frame"), signed=True))
    _row("Actual VBallNet forwards", _fmt(bm.get("actual_forwards")),
         _fmt(cm.get("actual_forwards")), _fmt(deltas.get("actual_forwards"), signed=True))
    _row("Loop FPS (measured wall)", _fmt(bm.get("loop_fps")),
         _fmt(cm.get("loop_fps")), _fmt(deltas.get("loop_fps"), signed=True))
    _row("Final FPS (end-to-end)", _fmt(bm.get("final_fps")),
         _fmt(cm.get("final_fps")), _fmt(deltas.get("final_fps"), signed=True))
    lines.append("-" * 82)

    # Play summary
    _row("play_summary.n_rallies", _fmt(bm.get("n_rallies")),
         _fmt(cm.get("n_rallies")), _fmt(deltas.get("n_rallies"), signed=True))
    _row("play_summary.avg_rally_s", _fmt(bm.get("avg_rally_s"), "s"),
         _fmt(cm.get("avg_rally_s"), "s"), _fmt(deltas.get("avg_rally_s"), "s", signed=True))
    _row("play_summary.longest_rally_s", _fmt(bm.get("longest_rally_s"), "s"),
         _fmt(cm.get("longest_rally_s"), "s"), _fmt(deltas.get("longest_rally_s"), "s", signed=True))
    _row("play_summary.total_play_s", _fmt(bm.get("total_play_s"), "s"),
         _fmt(cm.get("total_play_s"), "s"), _fmt(deltas.get("total_play_s"), "s", signed=True))
    lines.append("=" * 82)

    # Moving-camera note if applicable
    if bc.get("track_court") or cc.get("track_court"):
        lines.append(
            "INFO: Moving-camera per-frame homography correction (--track-court) "
            "was active; projected court coordinates differ from static-H runs "
            "separately from raw pixel parity."
        )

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
        description="Side-by-side matched A/B comparison for CLARA VBallNet runs."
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
        report = compare_runs(args.base, args.candidate)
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
