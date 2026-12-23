"""Unit tests for scripts/compare_ball_detectors.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import compare_ball_detectors as cbd


def _write_run(
    run_dir: Path,
    *,
    model_name="VballNetV1_seq9_grayscale_148_h288_w512.onnx",
    model_sha="81ee27fe" * 8,
    contract="v1_seq9_prob9",
    pred_step=1,
    vball_stride=1,
    threshold=0.5,
    total_frames=20,
    fps=60.0,
    commit="cdb635c",
    source_sha="aa" * 32,
    calibrated=True,
    half_court=False,
    net_y=9.0,
    visual_qc=None,
    track_court=False,
    annotate=False,
    gate_enabled=True,
    raw_detections=10,
    after_gate=9,
    gate_discarded=1,
    executed_forwards=12,
    cache_hit=False,
    providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
    vball_dtype="tensor(float)",
    yolo_device="cuda:0",
    yolo_trt=True,
    yolo_half=True,
    yolo_group_size=1,
    identify=False,
    ball_track=None,
    ball_track_reconstructed=None,
    include_progress=True,
    progress_phase="done",
    progress_frame=None,
    progress_elapsed_ms=500.0,
    include_raw_tracks=True,
    raw_tracks_payload='{"1": []}',
    historical_minimal=False,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    if ball_track is None:
        # Eligible frames for total_frames=20, stride=1 are 4..15 (12 frames)
        ball_track = [
            {"frame": 4, "img_x": 100.0, "img_y": 100.0, "court_x": 4.0, "court_y": 3.0, "conf": 0.9, "is_interpolated": False},
            {"frame": 5, "img_x": 110.0, "img_y": 100.0, "court_x": 4.5, "court_y": 6.0, "conf": 0.9, "is_interpolated": False},
            {"frame": 6, "img_x": 120.0, "img_y": 100.0, "court_x": 4.5, "court_y": 8.0, "conf": 0.5, "is_interpolated": True},
            {"frame": 7, "img_x": 130.0, "img_y": 100.0, "court_x": 4.5, "court_y": 12.0, "conf": 0.9, "is_interpolated": False},
            {"frame": 8, "img_x": 140.0, "img_y": 100.0, "court_x": 4.5, "court_y": 15.0, "conf": 0.9, "is_interpolated": False},
            {"frame": 9, "img_x": 150.0, "img_y": 100.0, "court_x": 25.0, "court_y": 40.0, "conf": 0.85, "is_interpolated": False},
            {"frame": 10, "img_x": 160.0, "img_y": 100.0, "court_x": None, "court_y": None, "conf": 0.85, "is_interpolated": False},
        ]
    if ball_track_reconstructed is None:
        # Dense reconstruction should NEVER inflate coverage or side shares
        ball_track_reconstructed = [
            {"frame": f, "img_x": 100.0, "img_y": 100.0, "court_x": 4.0, "court_y": 2.0, "interp": True, "flight": 1}
            for f in range(4, 16)
        ]

    sig_params = {
        "ball_detector": "vballnet",
        "vballnet_threshold": threshold,
        "stride": 1,
        "vballnet_stride": vball_stride,
        "ball_conf": 0.1,
        "person_conf": 0.4,
        "yolo_half": yolo_half,
        "yolo_trt": yolo_trt,
        "pose_mode": "yolo",
    }
    if yolo_group_size != 1:
        sig_params["yolo_group_size"] = yolo_group_size
    if pred_step != 1:
        sig_params["vballnet_pred_step"] = pred_step

    scouting = {
        "video": "clip.mp4",
        "duration_s": round(total_frames / fps, 1),
        "fps": fps,
        "frame_size_px": [1920, 1080],
        "calibrated": calibrated,
        "half_court": half_court,
        "court_size_m": ([9.0, 9.0 if half_court else 18.0] if calibrated else None),
        "net_y": net_y if calibrated else None,
        "stride": 1,
        "samples_processed": total_frames,
        "min_track_samples": 15,
        "ball_detector": "vballnet",
        "yolo_half": yolo_half,
        "yolo_trt": yolo_trt,
        "pose_mode": "yolo",
        "pose_model": "yolo26x-pose",
        "pose_quality": None,
        "identify": identify,
        "id_model": ("gemini-helium" if identify else None),
        "id_max_workers": (12 if identify else None),
        "ball_filter": ("pixel_polygon" if calibrated else "uncalibrated_image_only"),
        "play_summary": {
            "n_rallies": 2,
            "avg_rally_s": 4.5,
            "longest_rally_s": 6.0,
            "total_play_s": 9.0,
        },
        "ball_track": ball_track,
        "ball_track_reconstructed": ball_track_reconstructed,
        "run": {
            "source_video_sha256": source_sha,
            "clara_commit": commit,
            "inference_resolution": 1280,
            "calibracion": (
                {"habilitado": True, "artefacto_sha256": "cc" * 32, "visual_qc": visual_qc, "gate_score": {"reprojection_error_px": 1.2}}
                if calibrated else {"habilitado": False, "visual_qc": None}
            ),
            "modelos": {
                "deteccion": {"habilitado": True, "nombre": "yolo26x-pose", "checkpoint_sha256": "dd" * 32},
                "tracking": {"habilitado": True, "nombre": "ByteTrack", "version": "8.4.0", "config_sha256": "ee" * 32},
                "ball": {"habilitado": True, "nombre": "VballNet", "checkpoint": model_name, "checkpoint_sha256": model_sha, "pred_step": pred_step},
                "pose": {"habilitado": True, "nombre": "YOLO-pose (yolo26x-pose)"},
                "ocr": {"habilitado": identify},
            },
        },
        "run_signature": {
            "git_commit": commit,
            "git_dirty": False,
            "params": sig_params,
            "models": {"vballnet": {"path": model_name, "sha256_16": model_sha[:16]}},
        },
        "timing": {
            "frames": total_frames,
            "ms_per_frame": {"decode": 0.5, "yolo_track": 12.0, "vballnet": 4.0, "rtmpose": 0.0, "id_harvest": 0.0, "post_loop": 1.0},
            "total_ms": {"decode": 10.0, "yolo_track": 240.0, "vballnet": 80.0, "rtmpose": 0.0, "id_harvest": 0.0, "post_loop": 20.0},
            "calls": {"yolo_track": total_frames, "vballnet": total_frames, "rtmpose": 0},
        },
    }

    if not historical_minimal:
        scouting["total_frames"] = total_frames
        scouting["track_court"] = track_court
        scouting["annotate"] = annotate
        scouting["vballnet"] = {
            "model_name": model_name,
            "model_sha256": model_sha,
            "contract": contract,
            "pred_step": pred_step,
            "input_stride": vball_stride,
            "threshold": threshold,
            "cache_hit": cache_hit,
            "providers": list(providers),
            "input_dtype": vball_dtype,
        }
        scouting["ball_metrics"] = {
            "raw_detections": raw_detections,
            "physics_gate_enabled": gate_enabled,
            "after_physics_gate": after_gate,
            "physics_gate_discarded": gate_discarded,
            "post_kalman_real_frames": 6,
            "post_kalman_interpolated_frames": 1,
            "final_real_unique_frames": sum(1 for b in ball_track if not b.get("is_interpolated")),
            "vballnet_executed_forwards": 0 if cache_hit else executed_forwards,
            "vballnet_eligible_frames": max(0, total_frames - 8),
            "vballnet_cache_hit": cache_hit,
        }
        scouting["timing"]["loop_wall_s"] = 0.4
        scouting["timing"]["loop_fps"] = 50.0

    scouting_path = run_dir / "scouting_data.json"
    scouting_path.write_text(json.dumps(scouting), encoding="utf-8")

    if include_progress:
        p_fr = total_frames if progress_frame is None else progress_frame
        (run_dir / "progress.json").write_text(json.dumps({
            "frame": p_fr,
            "total": total_frames,
            "phase": progress_phase,
            "fps_bucle": 50.0,
            "fps_efectivo": 40.0,
            "elapsed_ms": progress_elapsed_ms,
            "annotation_s": 0.0,
            "yolo_group_size": yolo_group_size,
            "yolo_device": yolo_device,
            "yolo_trt": yolo_trt,
            "vballnet_providers": list(providers),
            "vballnet_dtype": vball_dtype,
            "vballnet_pred_step": pred_step,
            "vballnet_cache_hit": cache_hit,
            "vballnet_executed_forwards": 0 if cache_hit else executed_forwards,
        }), encoding="utf-8")

    if include_raw_tracks:
        (run_dir / "raw_tracks.json").write_text(raw_tracks_payload, encoding="utf-8")

    return scouting_path


def test_valid_model_only_and_pred_step_only_comparisons(tmp_path, capsys):
    base = _write_run(tmp_path / "v1_s1", raw_detections=10, after_gate=9, gate_discarded=1, executed_forwards=12)
    cand_v4c = _write_run(
        tmp_path / "v4c_s1",
        model_name="VballNetV4c_seq9_grayscale_20260908_213829.onnx",
        model_sha="8eea11cc" * 8,
        contract="v4c_seq9_prob9_radius9",
        raw_detections=12, after_gate=12, gate_discarded=0, executed_forwards=12,
    )
    rc = cbd.main([str(base), str(cand_v4c)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "VALID MATCHED A/B" in out
    assert "model_only" in out
    assert "Do not declare a quality winner" in out
    assert "Projected half A" in out and "Projected half B" in out
    assert "Unknown / out-of-bounds" in out
    # Never assigns near/far without camera orientation
    assert "near half" not in out.lower() and "far half" not in out.lower()

    rep = cbd.compare_runs(base, cand_v4c)
    assert rep["valid_matched_ab"] is True
    assert rep["experiment_type"] == "model_only"
    # 6 unique real detections (frame 6 is interpolated and EXCLUDED; dense recon EXCLUDED)
    assert rep["coverage"]["common_eligible_frames"] == 12
    assert rep["coverage"]["base_real_covered"] == 6
    assert rep["coverage"]["base_coverage_pct"] == pytest.approx(50.0)
    # Side split on 6 real detections: frames 4,5 -> A (2), frames 7,8 -> B (2), frames 9 (oob) & 10 (None) -> unknown_oob (2)
    bs = rep["projected_sides"]["base"]
    assert bs["applicable"] is True
    assert bs["side_a_count"] == 2
    assert bs["side_b_count"] == 2
    assert bs["unknown_oob_count"] == 2
    assert bs["side_a_pct"] == pytest.approx(33.33, abs=0.01)

    # Prediction-step-only comparison (V1/1 vs V1/3)
    cand_step3 = _write_run(tmp_path / "v1_s3", pred_step=3, executed_forwards=5)
    rep_step = cbd.compare_runs(base, cand_step3)
    assert rep_step["valid_matched_ab"] is True
    assert rep_step["experiment_type"] == "pred_step_only"
    assert rep_step["deltas"]["actual_forwards"] == -7


def test_confounded_model_and_pred_step_exits_nonzero(tmp_path):
    base = _write_run(tmp_path / "v1_s1", pred_step=1)
    cand = _write_run(
        tmp_path / "v4c_s3",
        model_name="VballNetV4c.onnx",
        model_sha="8eea11cc" * 8,
        contract="v4c_seq9_prob9_radius9",
        pred_step=3,
        executed_forwards=5,
    )
    rep = cbd.compare_runs(base, cand)
    assert rep["experiment_type"] == "confounded_model_and_pred_step"
    assert rep["valid_matched_ab"] is False
    assert cbd.main([str(base), str(cand)]) == 2


def test_historical_missing_fields_disabled_gate_zero_denominators_and_uncalibrated(tmp_path):
    # 1. Historical JSON lacking ball_metrics / vballnet / progress -> N/A, never fabricates raw count
    b_hist = _write_run(tmp_path / "hist_b", historical_minimal=True, include_progress=False)
    c_hist = _write_run(tmp_path / "hist_c", historical_minimal=True, include_progress=False)
    rep_h = cbd.compare_runs(b_hist, c_hist)
    assert rep_h["base"]["metrics"]["raw_detections"] is None
    assert rep_h["base"]["metrics"]["after_physics_gate"] is None
    assert rep_h["base"]["metrics"]["discarded_pct"] is None
    assert rep_h["base"]["metrics"]["actual_forwards"] is None
    assert rep_h["base"]["metrics"]["final_fps"] is None
    txt_h = cbd.format_report(rep_h)
    assert "N/A" in txt_h

    # 2. Disabled gate -> discarded_pct must be N/A
    b_nogate = _write_run(tmp_path / "ng_b", gate_enabled=False, raw_detections=10, after_gate=10, gate_discarded=0)
    c_nogate = _write_run(tmp_path / "ng_c", gate_enabled=False, raw_detections=10, after_gate=10, gate_discarded=0)
    rep_ng = cbd.compare_runs(b_nogate, c_nogate)
    assert rep_ng["valid_matched_ab"] is True
    assert rep_ng["base"]["metrics"]["discarded_pct"] is None

    # 3. Zero denominators (total_frames=5 -> 0 eligible frames, 0 raw detections, empty ball_track)
    b_zero = _write_run(tmp_path / "z_b", total_frames=5, raw_detections=0, after_gate=0, gate_discarded=0, ball_track=[])
    c_zero = _write_run(tmp_path / "z_c", total_frames=5, raw_detections=0, after_gate=0, gate_discarded=0, ball_track=[])
    rep_z = cbd.compare_runs(b_zero, c_zero)
    assert rep_z["base"]["metrics"]["discarded_pct"] is None
    assert rep_z["coverage"]["common_eligible_frames"] == 0
    assert rep_z["coverage"]["base_coverage_pct"] is None
    assert rep_z["projected_sides"]["base"]["side_a_pct"] is None

    # 4. Uncalibrated and half-court runs -> N/A for two-side split
    b_uncal = _write_run(tmp_path / "uc_b", calibrated=False)
    c_uncal = _write_run(tmp_path / "uc_c", calibrated=False)
    rep_uc = cbd.compare_runs(b_uncal, c_uncal)
    assert rep_uc["projected_sides"]["base"]["applicable"] is False
    assert rep_uc["projected_sides"]["base"]["side_a_count"] is None
    assert "N/A" in cbd.format_report(rep_uc)

    b_half = _write_run(tmp_path / "hc_b", calibrated=True, half_court=True)
    c_half = _write_run(tmp_path / "hc_c", calibrated=True, half_court=True)
    rep_hc = cbd.compare_runs(b_half, c_half)
    assert rep_hc["projected_sides"]["base"]["applicable"] is False
    assert rep_hc["projected_sides"]["base"]["side_b_count"] is None


@pytest.mark.parametrize(
    "cand_overrides,expected_issue",
    [
        (dict(source_sha="bb" * 32), "source_video_sha256"),
        (dict(commit="unknown"), "unverified"),
        (dict(commit="deadbeef"), "commit mismatch"),
        (dict(cache_hit=True), "vballnet_cache_hit"),
        (dict(providers=("CPUExecutionProvider",)), "cpu_only"),
        (dict(progress_phase="inference", progress_frame=10), "incomplete"),
        (dict(raw_tracks_payload='{"1": [{"frame": 0}]}'), "raw_tracks.json mismatch"),
        (dict(yolo_group_size=4), "yolo_group_size"),
        (dict(annotate=True), "annotate"),
        (dict(gate_enabled=False), "physics_gate_enabled"),
        (dict(identify=True), "identify"),
        (dict(threshold=0.35), "vballnet_threshold"),
        (dict(fps=30.0), "fps"),
    ],
)
def test_uncontrolled_differences_fallbacks_and_incomplete_runs_exit_nonzero(
    tmp_path, cand_overrides, expected_issue
):
    base = _write_run(tmp_path / "base")
    cand = _write_run(tmp_path / "cand", **cand_overrides)
    rep = cbd.compare_runs(base, cand)
    assert rep["valid_matched_ab"] is False
    assert any(expected_issue in msg for msg in rep["issues"]), rep["issues"]
    assert cbd.main([str(base), str(cand)]) == 2


def _write_yolo_ball_run(
    run_dir: Path,
    *,
    ball_model_name="volleyball_v1.pt",
    ball_model_sha="11" * 32,
    ball_task="detect",
    ball_class_ids=(0,),
    ball_mapping_source="single_class_verified",
    ball_imgsz=640,
    ball_device="cuda:0",
    ball_precision="fp16",
    ball_backend="pytorch",
    ball_conf=0.10,
    yolo_engine="yolo26x-pose_nvidia-l4_imgsz1280_fp16_trt10.16.engine",
    total_frames=20,
    stride=1,
    commit="c4bd6db",
    include_progress=True,
    ball_track=None,
    omit_ball_imgsz=False,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    if ball_track is None:
        # Includes edge frames 0 and 19 to prove YOLO vs YOLO does NOT apply VBallNet's 4-frame trim!
        ball_track = [
            {"frame": 0, "img_x": 100.0, "img_y": 100.0, "court_x": 4.0, "court_y": 3.0, "conf": 0.85, "is_interpolated": False},
            {"frame": 5, "img_x": 110.0, "img_y": 100.0, "court_x": 4.5, "court_y": 6.0, "conf": 0.85, "is_interpolated": False},
            {"frame": 10, "img_x": 120.0, "img_y": 100.0, "court_x": 4.5, "court_y": 12.0, "conf": 0.85, "is_interpolated": False},
            {"frame": 19, "img_x": 130.0, "img_y": 100.0, "court_x": 4.5, "court_y": 15.0, "conf": 0.85, "is_interpolated": False},
        ]

    scouting = {
        "video": "clip.mp4",
        "total_frames": total_frames,
        "duration_s": round(total_frames / 60.0, 1),
        "fps": 60.0,
        "frame_size_px": [1920, 1080],
        "calibrated": True,
        "half_court": False,
        "court_size_m": [9.0, 18.0],
        "net_y": 9.0,
        "track_court": False,
        "annotate": False,
        "stride": stride,
        "samples_processed": len(range(0, total_frames, stride)),
        "min_track_samples": 15,
        "ball_detector": "yolo",
        "vballnet": None,
        "ball_yolo": {
            "mode": "dedicated_model",
            "model_name": ball_model_name,
            "model_sha256": ball_model_sha,
            "model_bytes": 12345,
            "task": ball_task,
            "class_ids": list(ball_class_ids) if ball_class_ids is not None else None,
            "class_names": {"0": "volleyball"},
            "class_mapping_source": ball_mapping_source,
            "imgsz": (None if omit_ball_imgsz else ball_imgsz),
            "device": ball_device,
            "precision": ball_precision,
            "backend": ball_backend,
            "conf_threshold": ball_conf,
            "stride": stride,
            "calls": len(range(0, total_frames, stride)),
            "candidate_count": len(ball_track) + 1,
            "accepted_candidates": len(ball_track),
            "accepted_real_frame_count": len(ball_track),
            "miss_frames": len(range(0, total_frames, stride)) - len(ball_track),
        },
        "ball_metrics": {
            "raw_detections": len(ball_track),
            "physics_gate_enabled": True,
            "after_physics_gate": len(ball_track),
            "physics_gate_discarded": 0,
            "post_kalman_real_frames": len(ball_track),
            "post_kalman_interpolated_frames": 0,
            "final_real_unique_frames": len(ball_track),
            "whole_video_frames": total_frames,
            "whole_video_real_coverage": round(len(ball_track) / total_frames, 4),
            "eligible_frames": len(range(0, total_frames, stride)),
            "eligible_real_unique_frames": len(ball_track),
            "eligible_real_coverage": round(len(ball_track) / len(range(0, total_frames, stride)), 4),
        },
        "yolo_half": True,
        "yolo_trt": True,
        "yolo_engine": yolo_engine,
        "pose_mode": "yolo",
        "pose_model": "yolo26x-pose",
        "pose_quality": None,
        "identify": False,
        "id_model": None,
        "id_max_workers": None,
        "ball_filter": "pixel_polygon",
        "play_summary": {"n_rallies": 1, "avg_rally_s": 3.0, "longest_rally_s": 3.0, "total_play_s": 3.0},
        "ball_track": ball_track,
        "ball_track_reconstructed": [],
        "run": {
            "source_video_sha256": "aa" * 32,
            "clara_commit": commit,
            "inference_resolution": 1280,
            "calibracion": {"habilitado": True, "artefacto_sha256": "cc" * 32, "visual_qc": None, "gate_score": {"reprojection_error_px": 1.0}},
            "modelos": {
                "deteccion": {"habilitado": True, "nombre": "yolo26x-pose", "checkpoint_sha256": "dd" * 32, "engine": yolo_engine},
                "tracking": {"habilitado": True, "nombre": "ByteTrack", "version": "8.4.0", "config_sha256": "ee" * 32},
                "ball": {"habilitado": True, "nombre": "YOLO (ball)", "checkpoint": ball_model_name, "checkpoint_sha256": ball_model_sha, "task": ball_task, "classes": list(ball_class_ids) if ball_class_ids is not None else None, "imgsz": (None if omit_ball_imgsz else ball_imgsz), "precision": ball_precision},
                "pose": {"habilitado": True, "nombre": "YOLO-pose (yolo26x-pose)", "engine": yolo_engine},
                "ocr": {"habilitado": False},
            },
        },
        "run_signature": {
            "git_commit": commit,
            "git_dirty": False,
            "params": {"ball_detector": "yolo", "vballnet_threshold": 0.5, "stride": stride, "vballnet_stride": 1, "ball_conf": ball_conf, "person_conf": 0.4, "yolo_half": True, "yolo_trt": True, "pose_mode": "yolo"},
            "models": {"ball_yolo": {"path": ball_model_name, "sha256_16": ball_model_sha[:16]}},
        },
        "timing": {
            "frames": total_frames,
            "ms_per_frame": {"decode": 0.5, "yolo_track": 12.0, "vballnet": 0.0, "rtmpose": 0.0, "id_harvest": 0.0, "post_loop": 1.0},
            "total_ms": {"decode": 10.0, "yolo_track": 240.0, "vballnet": 0.0, "rtmpose": 0.0, "id_harvest": 0.0, "post_loop": 20.0},
            "calls": {"yolo_track": total_frames, "vballnet": 0, "rtmpose": 0},
            "ball_yolo": {"calls": total_frames, "total_ms": 40.0, "ms_per_frame": 2.0, "ms_per_call": 2.0},
            "loop_wall_s": 0.4,
            "loop_fps": 50.0,
        },
    }
    p = run_dir / "scouting_data.json"
    p.write_text(json.dumps(scouting), encoding="utf-8")
    if include_progress:
        (run_dir / "progress.json").write_text(json.dumps({
            "frame": total_frames, "total": total_frames, "phase": "done",
            "fps_bucle": 50.0, "fps_efectivo": 40.0, "elapsed_ms": 500.0,
            "annotation_s": 0.0, "yolo_group_size": 1, "yolo_device": "cuda:0",
            "yolo_trt": True, "ball_yolo_calls": total_frames, "ball_yolo_ms_per_frame": 2.0,
        }), encoding="utf-8")
    (run_dir / "raw_tracks.json").write_text('{"1": []}', encoding="utf-8")
    return p


def test_strict_yolo_ball_mode_model_only_repeat_no_edge_trim_and_unverified_controls(tmp_path, capsys):
    base = _write_yolo_ball_run(tmp_path / "y_base", ball_model_name="ball_a.pt", ball_model_sha="11" * 32)
    cand_b = _write_yolo_ball_run(tmp_path / "y_cand", ball_model_name="ball_b.pt", ball_model_sha="22" * 32)
    cand_same = _write_yolo_ball_run(tmp_path / "y_repeat", ball_model_name="ball_a.pt", ball_model_sha="11" * 32)

    # 1. Valid model-only YOLO-ball comparison (different hashes, same commit, NO 4-frame edge trim)
    rc = cbd.main(["--mode", "yolo-ball", "--expect", "model-only", str(base), str(cand_b)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "yolo_ball_model_only" in out
    assert "Whole-video real coverage" in out
    assert "Common eligible coverage" in out

    rep = cbd.compare_runs(base, cand_b, mode="yolo-ball", expect="model-only")
    assert rep["valid_matched_ab"] is True
    assert rep["coverage"]["eligible_edge_trim_applied"] is False
    # All 20 frames eligible (including frame 0 and frame 19!), NOT 12!
    assert rep["coverage"]["common_eligible_frames"] == 20
    assert rep["coverage"]["base_real_covered"] == 4
    assert rep["coverage"]["base_whole_video_coverage_pct"] == pytest.approx(20.0)
    assert rep["coverage"]["base_coverage_pct"] == pytest.approx(20.0)

    # 2. Same-model repeat vs --expect model-only
    rep_rep = cbd.compare_runs(base, cand_same, mode="yolo-ball", expect="repeat")
    assert rep_rep["valid_matched_ab"] is True
    assert rep_rep["experiment_type"] == "yolo_ball_same_model_repeat"

    rep_bad_mo = cbd.compare_runs(base, cand_same, mode="yolo-ball", expect="model-only")
    assert rep_bad_mo["valid_matched_ab"] is False
    assert any("different ball model SHA-256" in m for m in rep_bad_mo["issues"])

    # 3. Missing controls & missing progress.json fail as unverified in strict yolo-ball mode
    cand_noprog = _write_yolo_ball_run(tmp_path / "y_noprog", ball_model_sha="33" * 32, include_progress=False)
    rep_np = cbd.compare_runs(base, cand_noprog, mode="yolo-ball")
    assert rep_np["valid_matched_ab"] is False
    assert any("progress.json" in m for m in rep_np["issues"])

    cand_noimgsz = _write_yolo_ball_run(tmp_path / "y_noimg", ball_model_sha="44" * 32, omit_ball_imgsz=True)
    rep_ni = cbd.compare_runs(base, cand_noimgsz, mode="yolo-ball")
    assert rep_ni["valid_matched_ab"] is False
    assert "candidate.ball_imgsz" in rep_ni["unverified_controls"]

    cand_eng = _write_yolo_ball_run(tmp_path / "y_eng", ball_model_sha="55" * 32, yolo_engine="other.engine")
    rep_eng = cbd.compare_runs(base, cand_eng, mode="yolo-ball")
    assert rep_eng["valid_matched_ab"] is False
    assert any("yolo_engine" in m for m in rep_eng["issues"])


def test_dedicated_parity_mode_explicit_allowlist_and_normal_modes_never_weakened(tmp_path):
    base = _write_run(tmp_path / "p_base", commit="aaaa111")
    cand_diff_commit = _write_run(tmp_path / "p_cand", commit="bbbb222")

    # Normal vballnet mode rejects commit mismatch AND forbids --allow-change
    assert cbd.main([str(base), str(cand_diff_commit)]) == 2
    assert cbd.main(["--mode", "vballnet", "--allow-change", "commit", str(base), str(cand_diff_commit)]) == 1

    # Dedicated parity mode with explicit --allow-change commit passes when outputs match
    rep_ok = cbd.compare_runs(base, cand_diff_commit, mode="parity", allow_changes=["commit"])
    assert rep_ok["valid_matched_ab"] is True
    assert any("[commit]" in x for x in rep_ok["allowed_differences"])
    assert cbd.main(["--mode", "parity", "--allow-change", "commit", str(base), str(cand_diff_commit)]) == 0

    # Parity mode still FAILS on any un-allowlisted change (e.g. different real ball detections)
    cand_drift = _write_run(
        tmp_path / "p_drift",
        commit="bbbb222",
        ball_track=[
            {"frame": 4, "img_x": 999.0, "img_y": 100.0, "court_x": 4.0, "court_y": 3.0, "conf": 0.9, "is_interpolated": False},
        ],
    )
    rep_drift = cbd.compare_runs(base, cand_drift, mode="parity", allow_changes=["commit"])
    assert rep_drift["valid_matched_ab"] is False
    assert any("ball_track" in m for m in rep_drift["issues"])


def test_whole_video_vs_eligible_coverage_reported_separately_for_vballnet(tmp_path):
    # 20 frames -> VBallNet eligible = 12 frames (4..15); 6 real detections -> 30% whole-video, 50% eligible
    base = _write_run(tmp_path / "vb_cov_a", total_frames=20)
    cand = _write_run(tmp_path / "vb_cov_b", total_frames=20)
    rep = cbd.compare_runs(base, cand, mode="vballnet")
    assert rep["coverage"]["whole_video_frames_base"] == 20
    assert rep["coverage"]["base_whole_video_coverage_pct"] == pytest.approx(30.0)
    assert rep["coverage"]["common_eligible_frames"] == 12
    assert rep["coverage"]["base_coverage_pct"] == pytest.approx(50.0)

