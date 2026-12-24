"""Reliability & controlled experiment regression tests for CLARA ball detection:
  1. Dedicated single-class & multi-class YOLO ball validation, class guardrails,
     decoupling from pose r.boxes, telemetry, and whole-video vs eligible coverage.
  2. Offline VBallNet cache completeness (truncated decoder, uncertain count,
     corrupt/impossible counts, duplicate timestamps, out-of-window/stride points,
     all-miss preservation, and cache replay).
  3. Separate experiment: multiple same-frame ball candidates + long occlusion
     (legacy index-based polynomial filter vs deterministic dedup + time-aware filter).
  4. Separate experiment: moving-camera pan with ball crossing original pixel boundary
     (per-frame projection + per-frame pixel-region decision, preserving static path).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import types

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import ball_trajectory_physics as btp
import ball_vballnet as vb
import clara


def _write_video(path: Path, n_frames: int, *, w=640, h=360, fps=30.0):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened()
    for i in range(n_frames):
        vw.write(np.full((h, w, 3), (i * 11) % 256, dtype=np.uint8))
    vw.release()


def _make_stub_ort_session(run_fn, *, h=4, w=6):
    return types.SimpleNamespace(
        run=run_fn,
        get_providers=lambda: ["CPUExecutionProvider"],
        get_inputs=lambda: [types.SimpleNamespace(name="input", shape=[1, 9, h, w], type="tensor(float)")],
        get_outputs=lambda: [types.SimpleNamespace(name="activation_6", shape=[1, 9, h, w], type="tensor(float)")],
    )


# ============================================================
#  1. DEDICATED YOLO BALL VALIDATION, DECOUPLING & TELEMETRY
# ============================================================

def test_ball_yolo_validation_enforces_detect_task_and_never_uses_person_class():
    # Reject pose / segment tasks
    pose_m = types.SimpleNamespace(task="pose", names={0: "person"})
    with pytest.raises(ValueError, match="task='detect'"):
        clara._validate_and_resolve_ball_yolo_model(pose_m, "yolo26x-pose.pt")

    seg_m = types.SimpleNamespace(task="segment", names={0: "volleyball"})
    with pytest.raises(ValueError, match="task='detect'"):
        clara._validate_and_resolve_ball_yolo_model(seg_m, "ball_seg.pt")

    # Never treat single-class person model class 0 as ball
    person_only = types.SimpleNamespace(task="detect", names={0: "person"})
    with pytest.raises(ValueError, match="persona"):
        clara._validate_and_resolve_ball_yolo_model(person_only, "person_det.pt")

    # Even with explicit --ball-class 0, person class must be rejected
    coco = types.SimpleNamespace(task="detect", names={0: "person", 32: "sports ball"})
    with pytest.raises(ValueError, match="persona"):
        clara._validate_and_resolve_ball_yolo_model(coco, "yolo26m.pt", ball_classes="0")
    with pytest.raises(ValueError, match="persona"):
        clara._validate_and_resolve_ball_yolo_model(coco, "yolo26m.pt", ball_classes="person")

    # Multi-class COCO auto-resolves class 32 (sports ball), never class 0
    coco_info = clara._validate_and_resolve_ball_yolo_model(coco, "yolo26m.pt")
    assert coco_info["class_ids"] == [32]
    assert coco_info["mapping_source"] == "multiclass_name_match"

    # Dedicated single-class volleyball detector verifies class 0
    vb_single = types.SimpleNamespace(task="detect", names={0: "volleyball"})
    vb_info = clara._validate_and_resolve_ball_yolo_model(vb_single, "volleyball_yolo.pt")
    assert vb_info["class_ids"] == [0]
    assert vb_info["mapping_source"] == "single_class_verified"

    # Unrecognized single-class label requires explicit --ball-class
    weird_single = types.SimpleNamespace(task="detect", names={0: "target_obj"})
    with pytest.raises(ValueError, match="--ball-class"):
        clara._validate_and_resolve_ball_yolo_model(weird_single, "custom.pt")
    explicit_info = clara._validate_and_resolve_ball_yolo_model(
        weird_single, "custom.pt", ball_classes="0"
    )
    assert explicit_info["class_ids"] == [0]
    assert explicit_info["mapping_source"] == "explicit"

    # Multi-class custom model with explicit class name mapping
    multi_custom = types.SimpleNamespace(task="detect", names={0: "person", 1: "net", 2: "vball_custom"})
    with pytest.raises(ValueError, match="--ball-class"):
        clara._validate_and_resolve_ball_yolo_model(multi_custom, "multi.pt")
    mc_info = clara._validate_and_resolve_ball_yolo_model(
        multi_custom, "multi.pt", ball_classes="vball_custom"
    )
    assert mc_info["class_ids"] == [2]


def test_dedicated_ball_yolo_runs_when_pose_has_no_boxes_and_records_telemetry(
    tmp_path, monkeypatch
):
    import torch

    n_frames = 6
    video = tmp_path / "ball_decoupled.mp4"
    _write_video(video, n_frames, w=640, h=360, fps=30.0)
    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"pose-weights")
    ball_pt = tmp_path / "volleyball_single.pt"
    ball_pt.write_bytes(b"volleyball-ball-weights-v1")

    ball_call_frames = []
    ball_call_kwargs = []

    class _FakeYOLO:
        def __init__(self, weights):
            self.ckpt_path = str(weights)
            self.is_pose = "pose" in Path(str(weights)).name
            self.task = "pose" if self.is_pose else "detect"
            self.names = {0: "person"} if self.is_pose else {0: "volleyball"}
            self.overrides = {"imgsz": 960} if not self.is_pose else {}
            self.pose_i = 0
            self.ball_i = 0

        def to(self, dev):
            return self

        def track(self, frame, **kw):
            idx = self.pose_i
            self.pose_i += 1
            # Return r.boxes = None on even frames (0, 2, 4) to prove ball detector is decoupled!
            if idx % 2 == 0:
                return [types.SimpleNamespace(orig_img=frame, boxes=None, keypoints=None)]
            boxes = types.SimpleNamespace(
                cls=torch.tensor([0]),
                conf=torch.tensor([0.92]),
                xyxy=torch.tensor([[200.0, 100.0, 260.0, 260.0]]),
                id=torch.tensor([7]),
            )
            kp = types.SimpleNamespace(
                xy=np.full((1, 17, 2), 220.0, dtype=np.float32),
                conf=np.full((1, 17), 0.9, dtype=np.float32),
            )
            return [types.SimpleNamespace(orig_img=frame, boxes=boxes, keypoints=kp)]

        def __call__(self, frame, **kw):
            idx = self.ball_i
            self.ball_i += 1
            ball_call_frames.append(idx)
            ball_call_kwargs.append(dict(kw))
            # Emit ball on frames 0, 1, 2, 4 (including frames 0, 2, 4 where pose had boxes=None!),
            # miss on frames 3 and 5; also include a bogus class 9 box on frame 1 to confirm filtering.
            if idx in (0, 2, 4):
                b = types.SimpleNamespace(
                    cls=torch.tensor([0]),
                    conf=torch.tensor([0.85]),
                    xyxy=torch.tensor([[150.0 + idx * 10.0, 120.0, 170.0 + idx * 10.0, 140.0]]),
                )
                return [types.SimpleNamespace(boxes=b)]
            if idx == 1:
                b = types.SimpleNamespace(
                    cls=torch.tensor([0, 9, 0]),
                    conf=torch.tensor([0.88, 0.99, 0.4]),
                    xyxy=torch.tensor([
                        [160.0, 120.0, 180.0, 140.0],
                        [300.0, 120.0, 320.0, 140.0],
                        [420.0, 120.0, 440.0, 140.0],
                    ]),
                )
                return [types.SimpleNamespace(boxes=b)]
            return [types.SimpleNamespace(boxes=None)]

    monkeypatch.setattr(clara, "YOLO", _FakeYOLO)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CUDA test")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(clara, "_apply_cuda_thread_caps", lambda _: None)
    monkeypatch.setenv("CLARA_GIT_SHA", "c4bd6db")

    out_dir = tmp_path / "out_yolo_ball"
    metrics = clara.run(
        str(video), None, output_dir=str(out_dir),
        stride=1, ball_conf=0.15, min_track_samples=2,
        person_model_path=str(pose_pt), person_imgsz=1280,
        pose_mode="yolo", yolo_half=True,
        ball_detector="yolo", ball_model_path=str(ball_pt),
        allow_uncalibrated=True, annotate=False, save_diagnostic=False,
    )

    # Ball model MUST run on ALL 6 frames regardless of pose r.boxes is None on frames 0, 2, 4
    assert ball_call_frames == [0, 1, 2, 3, 4, 5]
    assert all(kw["imgsz"] == 960 and kw["classes"] == [0] and kw["conf"] == 0.15 for kw in ball_call_kwargs)

    # Telemetry block
    by = metrics["ball_yolo"]
    assert by["mode"] == "dedicated_model"
    assert by["model_name"] == "volleyball_single.pt"
    assert by["model_sha256"] == hashlib.sha256(ball_pt.read_bytes()).hexdigest()
    assert by["task"] == "detect"
    assert by["class_ids"] == [0]
    assert by["imgsz"] == 960
    assert by["device"] == "cuda"
    assert by["precision"] == "fp16"
    assert by["conf_threshold"] == pytest.approx(0.15)
    assert by["calls"] == 6
    # Class 9 is filtered upstream. Both class 0 boxes on frame 1 count as raw.
    assert by["candidate_count"] == 5
    assert by["accepted_real_frame_count"] == 4
    assert by["miss_frames"] == 2

    # Player timing counters preserved exactly; ball_yolo latency stored separately
    assert metrics["timing"]["calls"] == {"yolo_track": 6, "vballnet": 0}
    assert "rtmpose" not in metrics["timing"]["calls"]
    assert "rtmpose" not in metrics["timing"]["ms_per_frame"]
    assert metrics["timing"]["ball_yolo"]["calls"] == 6
    assert metrics["timing"]["ball_yolo"]["total_ms"] >= 0.0

    # Separate whole-video and eligible coverage (no 4-frame trim for YOLO)
    bm = metrics["ball_metrics"]
    assert bm["physics_gate_method"] == "box_per_frame_poly2_image_time_mad"
    assert bm["raw_detections"] == 5
    assert bm["raw_unique_frames"] == bm["after_physics_gate"] == 4
    assert bm["physics_gate_discarded"] == bm["physics_gate_rejections"]["ball_same_frame"] == 1
    assert bm["whole_video_frames"] == 6
    assert bm["eligible_frames"] == 6
    assert bm["final_real_unique_frames"] == 4
    assert bm["whole_video_real_coverage"] == pytest.approx(4 / 6, abs=1e-4)
    assert bm["eligible_real_coverage"] == pytest.approx(4 / 6, abs=1e-4)


# ============================================================
#  2. OFFLINE CACHE COMPLETENESS, TRUNCATED DECODER, CORRUPT CACHE & REPLAY
# ============================================================

def test_offline_cache_refuses_truncated_and_uncertain_decoders_and_preserves_all_miss(
    tmp_path, monkeypatch
):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"synthetic-video-payload-bytes")
    model = tmp_path / "VballNetV1.onnx"
    model.write_bytes(b"synthetic-v1-onnx-bytes")
    cache_p = tmp_path / "clip.vballnet_cache.json"

    monkeypatch.setattr(vb, "MODEL_H", 4)
    monkeypatch.setattr(vb, "MODEL_W", 6)

    def _make_fake_cap(reported_total, actual_frames):
        class _Cap:
            def __init__(self, _):
                self._i = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return {
                    cv2.CAP_PROP_FRAME_WIDTH: 64,
                    cv2.CAP_PROP_FRAME_HEIGHT: 36,
                    cv2.CAP_PROP_FRAME_COUNT: reported_total,
                }.get(prop, 0)

            def read(self):
                if self._i >= actual_frames:
                    return False, None
                self._i += 1
                return True, np.full((36, 64, 3), self._i, dtype=np.uint8)

            def release(self):
                pass
        return _Cap

    sessions_opened = {"n": 0}
    emit_hit = {"on": True}

    def run_fn(_, feed):
        out = np.zeros((1, 9, 4, 6), dtype=np.float32)
        if emit_hit["on"]:
            out[0, 4, 2, 3] = 0.85
        return [out]

    def fake_make_ort(*a, **kw):
        sessions_opened["n"] += 1
        return _make_stub_ort_session(run_fn, h=4, w=6)

    monkeypatch.setattr(vb.device_utils, "make_ort_session", fake_make_ort)

    # 1. Truncated decoder (container says 20 frames, decoder stops after 12) -> MUST NOT publish cache!
    cap_trunc = _make_fake_cap(reported_total=20, actual_frames=12)
    monkeypatch.setattr(vb.cv2, "VideoCapture", cap_trunc)
    monkeypatch.setattr(clara.cv2, "VideoCapture", cap_trunc)
    dets_trunc = clara._vballnet_detect_cached(
        video, model, 0.5, 1, verbose=False, use_cache=True, cache_path=cache_p
    )
    assert len(dets_trunc) == 4  # frames 4, 5, 6, 7 from 12 decoded frames
    assert not cache_p.exists()

    # 2. Uncertain completeness (container reports 0 frames) -> process without publishing cache!
    cap_uncertain = _make_fake_cap(reported_total=0, actual_frames=12)
    monkeypatch.setattr(vb.cv2, "VideoCapture", cap_uncertain)
    monkeypatch.setattr(clara.cv2, "VideoCapture", cap_uncertain)
    dets_unc = clara._vballnet_detect_cached(
        video, model, 0.5, 1, verbose=False, use_cache=True, cache_path=cache_p
    )
    assert len(dets_unc) == 4
    assert not cache_p.exists()

    # 3. Complete valid ALL-MISS run (14 decoded == 14 expected, 0 detections) -> cached & replayed!
    emit_hit["on"] = False
    cap_ok = _make_fake_cap(reported_total=14, actual_frames=14)
    monkeypatch.setattr(vb.cv2, "VideoCapture", cap_ok)
    monkeypatch.setattr(clara.cv2, "VideoCapture", cap_ok)
    sessions_before = sessions_opened["n"]
    dets_miss_1 = clara._vballnet_detect_cached(
        video, model, 0.5, 1, verbose=False, use_cache=True, cache_path=cache_p
    )
    assert dets_miss_1 == []
    assert cache_p.exists()
    assert sessions_opened["n"] == sessions_before + 1

    # Replay all-miss from cache -> ZERO new ORT sessions opened!
    dets_miss_2 = clara._vballnet_detect_cached(
        video, model, 0.5, 1, verbose=False, use_cache=True, cache_path=cache_p
    )
    assert dets_miss_2 == []
    assert sessions_opened["n"] == sessions_before + 1

    # 4. Complete hit run + replay equivalence
    cache_p.unlink()
    emit_hit["on"] = True
    dets_hit_1 = clara._vballnet_detect_cached(
        video, model, 0.5, 1, verbose=False, use_cache=True, cache_path=cache_p
    )
    assert [d["frame"] for d in dets_hit_1] == [4, 5, 6, 7, 8, 9]
    s_after_hit = sessions_opened["n"]
    dets_hit_2 = clara._vballnet_detect_cached(
        video, model, 0.5, 1, verbose=False, use_cache=True, cache_path=cache_p
    )
    assert dets_hit_2 == dets_hit_1
    assert sessions_opened["n"] == s_after_hit


@pytest.mark.parametrize(
    "tamper",
    [
        "impossible_admitted",
        "impossible_eligible",
        "duplicate_timestamp",
        "out_of_stride",
        "before_eligible_window",
        "after_eligible_window",
        "partial_decoded_vs_expected",
    ],
)
def test_corrupt_or_impossible_cache_entries_are_rejected(tmp_path, tamper):
    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"video-data")
    mod = tmp_path / "m.onnx"
    mod.write_bytes(b"model-data")
    cache_p = tmp_path / "c.json"

    # Base valid cache for 20 frames, stride=2 -> admitted=10, eligible=2 (frames 8, 10)
    base_dets = [
        {"frame": 8, "x": 10.0, "y": 20.0, "confidence": 0.9},
        {"frame": 10, "x": 12.0, "y": 22.0, "confidence": 0.9},
    ]
    assert clara._save_vballnet_cache(
        vid, mod, 0.5, 2, base_dets, cache_path=cache_p, pred_step=1,
        decoded_frames=20, expected_frames=20, admitted_frames=10, eligible_frames=2,
    )
    assert clara._load_vballnet_cache(vid, mod, 0.5, 2, cache_path=cache_p, expected_frames=20) == base_dets

    payload = json.loads(cache_p.read_text(encoding="utf-8"))
    if tamper == "impossible_admitted":
        payload["admitted_frames"] = 15  # 20 frames @ stride 2 can only admit 10
    elif tamper == "impossible_eligible":
        payload["eligible_frames"] = 5   # 10 admitted can only have 2 eligible
    elif tamper == "duplicate_timestamp":
        payload["detections"] = [base_dets[0], dict(base_dets[0])]
    elif tamper == "out_of_stride":
        payload["detections"] = [{"frame": 9, "x": 10.0, "y": 20.0, "confidence": 0.9}]
    elif tamper == "before_eligible_window":
        payload["detections"] = [{"frame": 6, "x": 10.0, "y": 20.0, "confidence": 0.9}]  # adm=3 < 4
    elif tamper == "after_eligible_window":
        payload["detections"] = [{"frame": 12, "x": 10.0, "y": 20.0, "confidence": 0.9}]  # adm=6 > 5
    elif tamper == "partial_decoded_vs_expected":
        payload["decoded_frames"] = 16
        payload["expected_frames"] = 20

    cache_p.write_text(json.dumps(payload), encoding="utf-8")
    assert clara._load_vballnet_cache(vid, mod, 0.5, 2, cache_path=cache_p, expected_frames=20) is None


# ============================================================
#  3. SEPARATE EXPERIMENT: SAME-FRAME MULTI-CANDIDATES + LONG OCCLUSION
# ============================================================

def test_multi_candidate_same_frame_and_long_occlusion_experiment():
    """Preserves raw candidates and compares legacy index-based polynomial filter
    against deterministic one-candidate-per-frame + time-aware frame-indexed filter."""
    raw_candidates = []
    # Flight 1 (frames 10..29, 20 frames): clean parabolic arc
    for f in range(10, 30):
        t = f - 10
        x = 100.0 + 12.0 * t
        y = 300.0 - 18.0 * t + 1.2 * (t ** 2)
        raw_candidates.append({"frame": f, "img_x": x, "img_y": y, "conf": 0.88, "tag": "true_f1"})
        # Inject same-frame lower-conf false positive on even frames 12, 14, 16, 18
        if f in (12, 14, 16, 18):
            raw_candidates.append({"frame": f, "img_x": 550.0, "img_y": 50.0, "conf": 0.35, "tag": "fp_dup"})

    # Long occlusion gap: frames 30..89 (60 frames absent)
    # Flight 2 (frames 90..102, 13 frames): clean parabolic arc on the opposite side of the image
    for f in range(90, 103):
        t = f - 90
        x = 580.0 - 14.0 * t
        y = 260.0 - 15.0 * t + 1.1 * (t ** 2)
        raw_candidates.append({"frame": f, "img_x": x, "img_y": y, "conf": 0.90, "tag": "true_f2"})
    # Inject one clear single-frame outlier inside Flight 2 (frame 96)
    for d in raw_candidates:
        if d["frame"] == 96 and d["tag"] == "true_f2":
            d["img_x"] = 40.0
            d["img_y"] = 20.0
            d["tag"] = "outlier_f2"

    raw_snapshot = [dict(d) for d in raw_candidates]

    # Path A — Legacy filter on raw multi-candidate list (array-indexed)
    pts_legacy = np.array([[d["img_x"], d["img_y"]] for d in raw_candidates], dtype=float)
    keep_legacy = btp.gate_outliers(pts_legacy)
    legacy_kept = [d for d, k in zip(raw_candidates, keep_legacy) if k]

    # Path B — Deterministic one-candidate-per-frame + legacy array-indexed filter
    dedup = btp.select_one_candidate_per_frame(raw_candidates)
    dedup_rev = btp.select_one_candidate_per_frame(list(reversed(raw_candidates)))
    assert dedup == dedup_rev  # deterministic & order-independent
    # Raw candidates MUST be preserved untouched!
    assert raw_candidates == raw_snapshot
    assert len(dedup) == 33  # 20 frames in Flight 1 + 13 frames in Flight 2
    assert all(d["tag"] != "fp_dup" for d in dedup)

    pts_dedup = np.array([[d["img_x"], d["img_y"]] for d in dedup], dtype=float)
    frs_dedup = np.array([d["frame"] for d in dedup], dtype=float)
    keep_dedup_legacy = btp.gate_outliers(pts_dedup)
    dedup_legacy_kept = [d for d, k in zip(dedup, keep_dedup_legacy) if k]

    # Path C — Deterministic one-candidate-per-frame + time-aware frame-indexed filter
    keep_time_aware = btp.gate_outliers_time_aware(
        pts_dedup, frs_dedup, window_frames=9, max_gap_frames=6
    )
    time_aware_kept = [d for d, k in zip(dedup, keep_time_aware) if k]

    # Verify time-aware filter cleanly retains all 32 true parabolic points across the
    # 60-frame occlusion AND rejects the single-frame outlier at frame 96!
    ta_tags = [d["tag"] for d in time_aware_kept]
    assert ta_tags.count("true_f1") == 20
    assert ta_tags.count("true_f2") == 12
    assert "outlier_f2" not in ta_tags

    # Contrast with legacy paths:
    # 1) Legacy without dedup suffers duplicate/cross-occlusion distortion (drops true points or keeps fp_dup)
    legacy_true_kept = sum(1 for d in legacy_kept if d["tag"] in ("true_f1", "true_f2"))
    assert legacy_true_kept < 32 or any(d["tag"] == "fp_dup" for d in legacy_kept)
    # 2) Legacy index-based filter even after dedup bridges the 60-frame gap and penalizes boundary frames
    dedup_legacy_true_kept = sum(1 for d in dedup_legacy_kept if d["tag"] in ("true_f1", "true_f2"))
    assert dedup_legacy_true_kept < 32


# ============================================================
#  4. SEPARATE EXPERIMENT: MOVING-CAMERA PAN CROSSING PIXEL BOUNDARY
# ============================================================

def test_moving_camera_pan_crossing_original_pixel_boundary_and_static_path(
    tmp_path, monkeypatch
):
    import torch

    n_frames = 15
    video = tmp_path / "pan.mp4"
    _write_video(video, n_frames, w=640, h=360, fps=30.0)
    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"pose")
    ball_pt = tmp_path / "volleyball.pt"
    ball_pt.write_bytes(b"ball-pan-weights")

    # Frame 0 court corners in pixels: x in [100..280], y in [100..280].
    # With ppm=20 and court_size_m=[9, 18]:
    #   H_base maps img (100..280, 100..280) -> court_px (0..180, 0..360) -> court_m (0..9, 0..18).
    # Static ball_valid_region right edge = 280 + 0.03*640 = 299.2 px.
    H_base = np.array([
        [1.0, 0.0, -100.0],
        [0.0, 2.0, -200.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    cal = {
        "homography_matrix": H_base.tolist(),
        "court_size_m": [9.0, 18.0],
        "pixels_per_meter": 20.0,
        "half_court": False,
        "net_y": 9.0,
        "pixel_corners": [[100.0, 100.0], [280.0, 100.0], [280.0, 280.0], [100.0, 280.0]],
    }
    cal_p = tmp_path / "cal_pan.json"
    cal_p.write_text(json.dumps(cal), encoding="utf-8")

    # Direct unit check of per-frame pixel-region warping vs static region
    H_pan_end = np.array([
        [1.0, 0.0, -300.0],
        [0.0, 2.0, -200.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    static_reg = clara.ball_valid_region_for_homography(cal, 360, 640, H_base, H_base)
    panned_reg = clara.ball_valid_region_for_homography(cal, 360, 640, H_base, H_pan_end)
    assert static_reg == clara.ball_valid_region(cal, 360, 640)
    assert clara.point_in_polygon(390.0, 190.0, static_reg) is False   # past static 299.2px
    assert clara.point_in_polygon(390.0, 190.0, panned_reg) is True    # center of panned [300..480]
    assert clara.point_in_polygon(615.0, 190.0, panned_reg) is False   # outside panned 499.2px too

    # Smooth pan updated on every even frame (fidx = 0, 2, 4, 6, 8, 10, 12, 14):
    #   x_origin(f) = 100 + 20 * min(f, 10) -> court shifts from [100..280] to [300..480].
    class _FakePanCourtTracker:
        def __init__(self, base_frame, H_img2court, court_w, court_h, ppm):
            self.calls = 0

        def update(self, frame):
            fidx = self.calls * 2
            self.calls += 1
            x_origin = 100.0 + 20.0 * min(fidx, 10)
            return np.array([
                [1.0, 0.0, -x_origin],
                [0.0, 2.0, -200.0],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)

    fake_ct = types.ModuleType("court_tracker")
    fake_ct.CourtTracker = _FakePanCourtTracker
    monkeypatch.setitem(sys.modules, "court_tracker", fake_ct)

    class _FakeYOLO:
        def __init__(self, w):
            self.ckpt_path = str(w)
            self.is_pose = "pose" in Path(str(w)).name
            self.task = "pose" if self.is_pose else "detect"
            self.names = {0: "person"} if self.is_pose else {0: "volleyball"}
            self.i = 0

        def to(self, d):
            return self

        def track(self, frame, **kw):
            return [types.SimpleNamespace(orig_img=frame, boxes=None, keypoints=None)]

        def __call__(self, frame, **kw):
            idx = self.i
            self.i += 1
            # Frames 0..10: constant-velocity ball bx = 190 + 20*idx (190..390 px).
            #   Frames 6..10 (img_x = 310..390) cross the original frame-0 boundary (299.2px)
            #   while staying at true court_x ~4.5m (even) / ~5.5m (odd) inside the panned court.
            # Frame 11: empty.
            # Frames 12..14: consecutive out-of-panned-court distraction at img_x=615 (> 499.2px)
            #   so rejection is exercised by the per-frame pixel-region decision, not Kalman dedup.
            if idx <= 10:
                bx = 190.0 + 20.0 * idx
                b = types.SimpleNamespace(
                    cls=torch.tensor([0]),
                    conf=torch.tensor([0.90]),
                    xyxy=torch.tensor([[bx - 5, 185.0, bx + 5, 195.0]]),
                )
                return [types.SimpleNamespace(boxes=b)]
            if idx >= 12:
                b = types.SimpleNamespace(
                    cls=torch.tensor([0]),
                    conf=torch.tensor([0.85]),
                    xyxy=torch.tensor([[610.0, 185.0, 620.0, 195.0]]),
                )
                return [types.SimpleNamespace(boxes=b)]
            return [types.SimpleNamespace(boxes=None)]

    monkeypatch.setattr(clara, "YOLO", _FakeYOLO)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CUDA test")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(clara, "_apply_cuda_thread_caps", lambda _: None)
    monkeypatch.setattr(clara, "validate_calibration", lambda *a, **kw: {"reprojection_error_px": 0.1})
    monkeypatch.setenv("CLARA_GIT_SHA", "c4bd6db")

    # 1. Moving-camera run (--track-court): per-frame H projection AND per-frame pixel region
    #    KEEP the panned ball past 299.2px AND REJECT the out-of-panned-court frames 12..14!
    m_pan = clara.run(
        str(video), str(cal_p), output_dir=str(tmp_path / "out_pan"),
        stride=1, ball_conf=0.10, min_track_samples=2,
        person_model_path=str(pose_pt), pose_mode="yolo",
        ball_detector="yolo", ball_model_path=str(ball_pt),
        ball_physics_gate=False,  # isolate projection + pixel-region decision from outlier gate
        track_court=True, annotate=False, save_diagnostic=False,
    )
    assert m_pan["ball_metrics"]["ball_region_per_frame"] is True
    by_f_pan = {b["frame"]: b for b in m_pan["ball_track"] if not b["is_interpolated"]}
    # Frames 6..10 (img_x=310..390, past static 299.2px!) survived & project inside court center!
    for fr in (6, 8, 10):
        assert fr in by_f_pan
        assert by_f_pan[fr]["img_x"] > 299.2
        assert 4.0 <= by_f_pan[fr]["court_x"] <= 5.2
    for fr in (7, 9):
        assert fr in by_f_pan
        assert 4.8 <= by_f_pan[fr]["court_x"] <= 6.2
    # Out-of-panned-court distraction frames 12..14 (img_x=615 > 499.2px) were rejected!
    for fr in (12, 13, 14):
        assert fr not in by_f_pan

    # 2. Static-camera path preserved (--track-court False): frame-0 pixel region rejects frames 6..10!
    m_static = clara.run(
        str(video), str(cal_p), output_dir=str(tmp_path / "out_static"),
        stride=1, ball_conf=0.10, min_track_samples=2,
        person_model_path=str(pose_pt), pose_mode="yolo",
        ball_detector="yolo", ball_model_path=str(ball_pt),
        ball_physics_gate=False,
        track_court=False, annotate=False, save_diagnostic=False,
    )
    assert m_static["ball_metrics"]["ball_region_per_frame"] is False
    by_f_static = {b["frame"]: b for b in m_static["ball_track"] if not b["is_interpolated"]}
    assert set(by_f_static.keys()) <= {0, 1, 2, 3, 4, 5}
