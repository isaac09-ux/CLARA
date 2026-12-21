"""Synthetic unit & integration tests for VBallNet V1/V4c contracts, pred-step 1/3,
per-frame homography projection, versioned cache, and run provenance/telemetry.

Designed for cloud pytest execution without downloading ONNX weights or running real networks.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import sys
import threading
import types

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import ball_vballnet as vb
import clara
import lucia_pipeline


def _make_stub_session(
    *,
    run_fn,
    in_name="input",
    in_shape=(1, 9, 288, 512),
    in_type="tensor(float)",
    out_name="activation_6",
    out_shape=(1, 9, 288, 512),
    out_type="tensor(float)",
    providers=("CPUExecutionProvider",),
    extra_inputs=(),
    extra_outputs=(),
):
    inputs = [types.SimpleNamespace(name=in_name, shape=list(in_shape), type=in_type)]
    inputs.extend(extra_inputs)
    outputs = [types.SimpleNamespace(name=out_name, shape=list(out_shape), type=out_type)]
    outputs.extend(extra_outputs)
    return types.SimpleNamespace(
        run=run_fn,
        get_inputs=lambda: list(inputs),
        get_outputs=lambda: list(outputs),
        get_providers=lambda: list(providers),
    )


def _write_synthetic_video(path: Path, n_frames: int, *, w=64, h=36, fps=30.0):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened()
    for i in range(n_frames):
        frame = np.full((h, w, 3), (i * 7) % 256, dtype=np.uint8)
        vw.write(frame)
    vw.release()


def _make_identity_cal(tmp_path: Path, *, half_court=False, w=640, h=360) -> Path:
    cal = {
        "homography_matrix": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 1.0]],
        "court_size_m": [9.0, 9.0 if half_court else 18.0],
        "pixels_per_meter": 10.0,
        "half_court": half_court,
        "net_y": 0.0 if half_court else 9.0,
        "pixel_corners": [[0.0, 0.0], [9.0, 0.0], [9.0, 18.0], [0.0, 18.0]],
    }
    cal_p = tmp_path / "cal.json"
    cal_p.write_text(json.dumps(cal), encoding="utf-8")
    return cal_p


# ============================================================
#  1. V1 PARITY, V4C SENTINEL RADIUS, NO DOUBLE SIGMOID, SCALING
# ============================================================

def test_v1_step1_exact_parity_across_ring_wraps_and_misses(monkeypatch):
    monkeypatch.setattr(vb, "MODEL_H", 6)
    monkeypatch.setattr(vb, "MODEL_W", 10)
    seen_planes = []

    def run_fn(_, feed):
        x = feed["input"]
        assert x.dtype == np.float32 and x.flags.c_contiguous
        np.testing.assert_array_equal(x, np.stack(seen_planes[-9:])[None])
        out = np.zeros((1, 9, 6, 10), dtype=np.float32)
        center_val = int(round(float(x[0, 4, 0, 0]) * 255.0))
        if center_val % 2 == 0:
            # Asymmetric peak at (y=2, x=5) to exercise subpixel refinement
            out[0, 4, 2, 4] = 0.40
            out[0, 4, 2, 5] = 0.80
            out[0, 4, 2, 6] = 0.60
            out[0, 4, 1, 5] = 0.30
            out[0, 4, 3, 5] = 0.50
        else:
            out[0, 4, 2, 5] = 0.49  # below threshold -> miss
        return [out]

    sess = _make_stub_session(
        run_fn=run_fn, in_name="input", in_shape=("batch", 9, 6, 10),
        out_name="activation_6", out_shape=("batch", 9, 6, 10),
    )
    monkeypatch.setattr(vb.device_utils, "make_ort_session", lambda *a, **kw: sess)
    pred = vb.VballNetPredictor("VballNetV1.onnx", threshold=0.5, verbose=False)

    hits = []
    for i in range(30):
        frame = np.full((120, 200, 3), i, dtype=np.uint8)
        seen_planes.append(vb._preprocess_frame(frame))
        res = pred.update(frame, i * 2)
        if i < 8:
            assert res is None
        else:
            center_i = i - 4
            if center_i % 2 == 0:
                assert isinstance(res, dict)
                assert res["frame"] == center_i * 2
                assert "v4c_radius_px" not in res
                assert res["peak"] == pytest.approx(0.80)
                assert res["confidence"] == pytest.approx(0.80)
                # dx = 0.5 * (0.40 - 0.60) / (0.40 + 0.60 - 1.60) = +1/6
                # dy = 0.5 * (0.30 - 0.50) / (0.30 + 0.50 - 1.60) = +1/8
                assert res["x"] == pytest.approx((5.0 + 1.0 / 6.0) * 200.0 / 10.0)
                assert res["y"] == pytest.approx((2.0 + 1.0 / 8.0) * 120.0 / 6.0)
                assert res["area"] == 5
                hits.append(res["frame"])
            else:
                assert res is None

    assert pred.flush() == []
    assert pred.flush() == []
    assert pred.admitted_frames == 30
    assert pred.eligible_frames == 22
    assert pred.forward_calls == 22
    assert pred.distinct_detections == len(hits) == 11


def test_v4c_sentinel_radius_never_influences_detection_and_scales_at_integer_peak(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(vb, "MODEL_H", 8)
    monkeypatch.setattr(vb, "MODEL_W", 12)

    v4c_file = tmp_path / "VballNetV4c_seq9_grayscale_20260908_213829.onnx"
    v4c_bytes = b"synthetic-v4c-checkpoint-payload"
    v4c_file.write_bytes(v4c_bytes)
    fake_pinned_sha = hashlib.sha256(v4c_bytes).hexdigest()
    monkeypatch.setattr(vb, "PINNED_VBALLNET_V4C_SHA256", fake_pinned_sha)

    call_idx = {"n": 0}

    def run_fn(_, feed):
        assert "clip" in feed
        out = np.zeros((1, 18, 8, 12), dtype=np.float32)
        # Sentinel radius planes vastly stronger than every probability map
        out[0, 9:18, :, :] = 999.0
        if call_idx["n"] == 0:
            # Below threshold in prob plane -> MUST remain a miss despite 999.0 radius!
            out[0, 4, 3, 5] = 0.49
        else:
            # Valid probability peak at (y=3, x=6); set specific normalized radius there
            out[0, 4, 3, 6] = 0.85
            out[0, 4, 3, 5] = 0.45
            out[0, 4, 3, 7] = 0.45
            out[0, 13, 3, 6] = 0.02  # 0.02 * 1920 = 38.4 px
        call_idx["n"] += 1
        return [out]

    sess = _make_stub_session(
        run_fn=run_fn, in_name="clip", in_shape=("B", 9, 8, 12),
        out_name="heatmaps", out_shape=("B", 18, 8, 12),
    )
    monkeypatch.setattr(vb.device_utils, "make_ort_session", lambda *a, **kw: sess)

    pred = vb.VballNetPredictor(v4c_file, threshold=0.5, verbose=False)
    assert pred.model_spec.contract == vb.CONTRACT_V4C_PROB9_RADIUS9
    assert pred.model_spec.verified_by == "pinned_v4c_sha256"
    assert pred.model_spec.has_radius_maps is True

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for i in range(9):
        res0 = pred.update(frame, i)
    assert res0 is None  # radius plane 999.0 never triggered a false hit

    res1 = pred.update(frame, 9)
    assert res1 is not None
    assert res1["frame"] == 5
    # Localization, area, peak, confidence, and V1-style radius match prob plane ONLY
    assert res1["peak"] == pytest.approx(0.85)
    assert res1["confidence"] == pytest.approx(0.85)
    assert res1["area"] == 3
    assert res1["x"] == pytest.approx(6.0 * 1920.0 / 12.0)
    assert res1["y"] == pytest.approx(3.0 * 1080.0 / 8.0)
    assert res1["radius"] == pytest.approx(2.0 * 1920.0 / 12.0)
    # Separate optional V4c radius sampled at integer peak (y=3, x=6) scaled by orig_w
    assert res1["v4c_radius_px"] == pytest.approx(0.02 * 1920.0)


def test_no_double_sigmoid_on_v1_or_v4c():
    # sigmoid(0.45) = 0.6106 > 0.50; must NOT apply a second sigmoid
    hm_miss = np.full((8, 12), 0.45, dtype=np.float32)
    assert vb._postprocess_heatmap(hm_miss, threshold=0.5, orig_w=1920, orig_h=1080) is None

    # sigmoid(0.60) = 0.6456; peak must stay exactly 0.60
    hm_hit = np.zeros((8, 12), dtype=np.float32)
    hm_hit[2, 4] = 0.60
    rad = np.full((8, 12), 0.015, dtype=np.float32)
    det = vb._postprocess_heatmap(hm_hit, threshold=0.5, orig_w=1920, orig_h=1080, radius_map=rad)
    assert det is not None
    assert det["peak"] == pytest.approx(0.60)
    assert det["confidence"] == pytest.approx(0.60)
    assert det["v4c_radius_px"] == pytest.approx(0.015 * 1920.0)


def test_coordinate_scaling_uses_actual_output_heatmap_dimensions(monkeypatch):
    # Input is 288x512, synthetic resized output is 144x256
    def run_fn(_, feed):
        out = np.zeros((1, 18, 144, 256), dtype=np.float32)
        out[0, 4, 72, 128] = 0.90  # exact center of 144x256
        out[0, 13, 72, 128] = 0.01
        return [out]

    sess = _make_stub_session(
        run_fn=run_fn, in_name="clip", in_shape=(1, 9, 288, 512),
        out_name="heatmaps", out_shape=(1, 18, 144, 256),
    )
    monkeypatch.setattr(vb.device_utils, "make_ort_session", lambda *a, **kw: sess)
    pred = vb.VballNetPredictor(
        "custom_v4c.onnx", threshold=0.5,
        model_contract=vb.CONTRACT_V4C_PROB9_RADIUS9, verbose=False,
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    det = None
    for i in range(9):
        det = pred.update(frame, i)
    assert det is not None
    assert det["x"] == pytest.approx(128.0 * 1920.0 / 256.0)
    assert det["y"] == pytest.approx(72.0 * 1080.0 / 144.0)
    assert det["v4c_radius_px"] == pytest.approx(0.01 * 1920.0)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        # Unverified 18-channel layout without pinned hash or explicit contract
        (dict(out_shape=(1, 18, 288, 512)), "18 canales"),
        # FP16 input / output rejection
        (dict(in_type="tensor(float16)"), "FP32"),
        (dict(out_type="tensor(float16)"), "FP32"),
        (dict(in_type="tensor(uint8)"), "FP32"),
        # Extra recurrent input (h0) and multiple outputs
        (dict(extra_inputs=[types.SimpleNamespace(name="h0", shape=[1, 64], type="tensor(float)")]), "inputs extra"),
        (dict(extra_outputs=[types.SimpleNamespace(name="aux", shape=[1, 9, 288, 512], type="tensor(float)")]), "2 outputs"),
        # 5D / 3D / RGB / 27-channel / Grid / fixed batch!=1
        (dict(in_shape=(1, 1, 9, 288, 512)), "5D"),
        (dict(in_shape=(9, 288, 512)), "3D"),
        (dict(in_shape=(1, 3, 288, 512)), "9 frames grayscale"),
        (dict(in_shape=(1, 27, 288, 512)), "9 frames grayscale"),
        (dict(in_shape=(1, 9, 432, 768)), "432x768"),
        (dict(in_shape=(2, 9, 288, 512)), "batch=2"),
        # Unknown output channel count or logits output name
        (dict(out_shape=(1, 10, 288, 512)), "canales=10"),
        (dict(out_shape=(1, 1, 288, 512)), "canales=1"),
        (dict(out_name="raw_logits"), "logits"),
    ],
)
def test_model_contract_rejects_invalid_dtypes_and_layouts(kwargs, match):
    sess = _make_stub_session(run_fn=lambda *a: [], **kwargs)
    with pytest.raises(ValueError, match=match):
        vb.inspect_vballnet_model(sess, "bad_model.onnx")


def test_model_contract_rejects_contract_mismatch_and_runtime_bad_dtype(monkeypatch):
    sess9 = _make_stub_session(run_fn=lambda *a: [], out_shape=(1, 9, 288, 512))
    with pytest.raises(ValueError, match="inconsistente"):
        vb.inspect_vballnet_model(sess9, "m.onnx", model_contract=vb.CONTRACT_V4C_PROB9_RADIUS9)

    sess18 = _make_stub_session(run_fn=lambda *a: [], out_shape=(1, 18, 288, 512))
    with pytest.raises(ValueError, match="inconsistente"):
        vb.inspect_vballnet_model(sess18, "m.onnx", model_contract=vb.CONTRACT_V1_PROB9)

    with pytest.raises(ValueError, match="desconocido"):
        vb.inspect_vballnet_model(sess9, "m.onnx", model_contract="unknown_contract")

    # Runtime float16 output rejected even if session metadata claimed float32
    monkeypatch.setattr(vb, "MODEL_H", 4)
    monkeypatch.setattr(vb, "MODEL_W", 4)
    sess_bad_rt = _make_stub_session(
        run_fn=lambda *a: [np.zeros((1, 9, 4, 4), dtype=np.float16)],
        in_shape=(1, 9, 4, 4), out_shape=(1, 9, 4, 4),
    )
    monkeypatch.setattr(vb.device_utils, "make_ort_session", lambda *a, **kw: sess_bad_rt)
    pred = vb.VballNetPredictor("rt_fp16.onnx", verbose=False)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    for i in range(8):
        pred.update(frame, i)
    with pytest.raises(ValueError, match="float32"):
        pred.update(frame, 8)


# ============================================================
#  2. STEP-3 SCHEDULE, EOF LENGTHS 0..14, OVERLAPS, 1800/10800
# ============================================================

@pytest.mark.parametrize("n_frames", list(range(0, 15)))
def test_step3_schedule_lengths_0_to_14_and_all_mod3_remainders(n_frames, monkeypatch):
    monkeypatch.setattr(vb, "MODEL_H", 4)
    monkeypatch.setattr(vb, "MODEL_W", 6)

    def run_fn(_, feed):
        assert "input" in feed
        out = np.zeros((1, 9, 4, 6), dtype=np.float32)
        for slot in range(9):
            # Mark every slot with a hit
            out[0, slot, 1, 2] = 0.85
        return [out]

    sess = _make_stub_session(
        run_fn=run_fn, in_shape=(1, 9, 4, 6), out_shape=(1, 9, 4, 6),
    )
    monkeypatch.setattr(vb.device_utils, "make_ort_session", lambda *a, **kw: sess)
    pred = vb.VballNetPredictor("v1.onnx", threshold=0.5, pred_step=3, verbose=False)

    emitted = []
    stride = 2
    for i in range(n_frames):
        frame = np.full((12, 18, 3), i, dtype=np.uint8)
        res = pred.update(frame, i * stride)
        assert isinstance(res, list)
        emitted.extend(res)
    flushed = pred.flush()
    assert isinstance(flushed, list)
    emitted.extend(flushed)
    # Repeated flush must be empty and not run any forward
    fwds_after_first_flush = pred.forward_calls
    assert pred.flush() == []
    assert pred.forward_calls == fwds_after_first_flush

    expected_eligible_adm = list(range(4, n_frames - 4)) if n_frames >= 9 else []
    expected_frames = [k * stride for k in expected_eligible_adm]
    assert [d["frame"] for d in emitted] == expected_frames
    assert pred.eligible_frames == len(expected_eligible_adm)
    assert pred.distinct_detections == len(expected_eligible_adm)

    if n_frames < 9:
        expected_fwds = 0
    else:
        expected_fwds = (n_frames - 9) // 3 + 1 + (1 if (n_frames - 9) % 3 == 2 else 0)
    assert pred.forward_calls == expected_fwds


def test_step3_overlap_never_replaces_already_evaluated_miss(monkeypatch):
    monkeypatch.setattr(vb, "MODEL_H", 4)
    monkeypatch.setattr(vb, "MODEL_W", 6)
    forward_n = {"i": 0}

    def run_fn(_, feed):
        out = np.zeros((1, 9, 4, 6), dtype=np.float32)
        if forward_n["i"] == 0:
            # Window s=0 (admitted 0..8): slot 4 (adm=4) HIT, slot 5 (adm=5) MISS!
            out[0, 4, 1, 2] = 0.80
            out[0, 5, 1, 2] = 0.10  # miss
        else:
            # Final EOF window s=2 (admitted 2..10):
            # slot 3 (adm=5, OVERLAP with earlier miss!) has 0.99 -> MUST NOT replace miss!
            # slot 4 (adm=6, uncovered eligible) has 0.88 -> MUST emit!
            # slot 5 (adm=7, ineligible > N-5=6) has 0.99 -> MUST NOT emit!
            out[0, 3, 1, 2] = 0.99
            out[0, 4, 2, 3] = 0.88
            out[0, 5, 1, 2] = 0.99
        forward_n["i"] += 1
        return [out]

    sess = _make_stub_session(
        run_fn=run_fn, in_shape=(1, 9, 4, 6), out_shape=(1, 9, 4, 6),
    )
    monkeypatch.setattr(vb.device_utils, "make_ort_session", lambda *a, **kw: sess)
    pred = vb.VballNetPredictor("v1.onnx", threshold=0.5, pred_step=3, verbose=False)

    emitted = []
    frame = np.zeros((12, 18, 3), dtype=np.uint8)
    for i in range(11):
        emitted.extend(pred.update(frame, i))
    emitted.extend(pred.flush())

    assert [d["frame"] for d in emitted] == [4, 6]
    assert emitted[0]["peak"] == pytest.approx(0.80)
    assert emitted[1]["peak"] == pytest.approx(0.88)
    assert pred.forward_calls == 2
    assert pred.eligible_frames == 3  # adm 4 (hit), adm 5 (miss), adm 6 (hit)
    assert pred.distinct_detections == 2


@pytest.mark.parametrize("n_admitted,exp_elig,exp_fwds", [
    (1800, 1792, 598),
    (10800, 10792, 3598),
])
def test_step3_1800_and_10800_exact_eligible_and_forward_counts(
    n_admitted, exp_elig, exp_fwds, monkeypatch
):
    monkeypatch.setattr(vb, "MODEL_H", 2)
    monkeypatch.setattr(vb, "MODEL_W", 2)
    zero_out = np.zeros((1, 9, 2, 2), dtype=np.float32)
    sess = _make_stub_session(
        run_fn=lambda *a: [zero_out], in_shape=(1, 9, 2, 2), out_shape=(1, 9, 2, 2),
    )
    monkeypatch.setattr(vb.device_utils, "make_ort_session", lambda *a, **kw: sess)
    # Bypass cv2.resize/cvtColor overhead for the 10,800-iteration count verification
    zero_plane = np.zeros((2, 2), dtype=np.float32)
    monkeypatch.setattr(vb, "_preprocess_frame", lambda f: zero_plane)

    pred = vb.VballNetPredictor("v1.onnx", threshold=0.5, pred_step=3, verbose=False)
    # Warmup must NOT be counted in forward_calls
    sess.get_providers = lambda: ["CUDAExecutionProvider"]
    assert pred.warmup() is True
    assert pred.forward_calls == 0

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    for i in range(n_admitted):
        pred.update(frame, i)
    assert pred.flush() == []
    assert pred.admitted_frames == n_admitted
    assert pred.eligible_frames == exp_elig
    assert pred.forward_calls == exp_fwds


def test_offline_detect_balls_matches_streaming_and_rejects_deshake_step3(
    tmp_path, monkeypatch
):
    video = tmp_path / "clip.mp4"
    _write_synthetic_video(video, 14, w=32, h=24, fps=30.0)
    model = tmp_path / "VballNetV1.onnx"
    model.write_bytes(b"v1-dummy-onnx")

    monkeypatch.setattr(vb, "MODEL_H", 4)
    monkeypatch.setattr(vb, "MODEL_W", 6)

    def run_fn(_, feed):
        x = feed["input"]
        out = np.zeros((1, 9, 4, 6), dtype=np.float32)
        for s in range(9):
            # Deterministic sparse hits based on frame mean
            val = float(x[0, s].mean())
            if int(round(val * 255)) % 2 == 0:
                out[0, s, 2, 3] = 0.85
        return [out]

    sess = _make_stub_session(
        run_fn=run_fn, in_shape=(1, 9, 4, 6), out_shape=(1, 9, 4, 6),
    )
    monkeypatch.setattr(vb.device_utils, "make_ort_session", lambda *a, **kw: sess)

    dets_off, meta = vb.detect_balls_with_metadata(
        video, model, threshold=0.5, stride=1, pred_step=3, verbose=False
    )
    assert meta["admitted_frames"] == 14
    assert meta["eligible_frames"] == 6  # frames 4..9
    assert meta["forward_calls"] == 3    # s=0, s=3, EOF s=5

    # Compare against streaming VballNetPredictor on the exact same frames
    pred = vb.VballNetPredictor(model, threshold=0.5, pred_step=3, verbose=False)
    cap = cv2.VideoCapture(str(video))
    dets_stream = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        dets_stream.extend(pred.update_many(fr, idx))
        idx += 1
    cap.release()
    dets_stream.extend(pred.flush())
    assert dets_off == dets_stream

    # Deshake + pred_step=3 must be rejected explicitly; deshake + pred_step=1 works
    with pytest.raises(ValueError, match="deshake"):
        vb.detect_balls(video, model, deshake=True, pred_step=3, verbose=False)

    dets_ds1 = vb.detect_balls(video, model, deshake=True, pred_step=1, verbose=False)
    assert isinstance(dets_ds1, list)


# ============================================================
#  3. CHANGING H (MOVING CAMERA), LIVE/CACHE EQUIVALENCE, GROUPED FLUSH
# ============================================================

def test_changing_homography_projects_delayed_kalman_and_cache_equivalently(
    tmp_path, monkeypatch
):
    import torch

    n_frames = 14
    video = tmp_path / "moving.mp4"
    _write_synthetic_video(video, n_frames, w=640, h=360, fps=30.0)
    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"fake-pose-weights")
    vball_onnx = tmp_path / "VballNetV1.onnx"
    vball_onnx.write_bytes(b"fake-vball-v1-weights")
    cal_path = _make_identity_cal(tmp_path, half_court=False)

    # CourtTracker that shifts court X by +5m starting at frame 8 and +10m starting at frame 12.
    # Base H maps (px_x, px_y) -> (10*px_x, 10*px_y) with ppm=10, so court = (px_x, px_y).
    H_by_frame_expected = {}

    class _FakeCourtTracker:
        def __init__(self, base_frame, H_img2court, court_w, court_h, ppm):
            self.calls = 0
            self.H = np.array(H_img2court, dtype=np.float64)

        def update(self, frame):
            # Clara calls update on even frame_idx: 0, 2, 4, 6, 8, 10, 12
            fidx = self.calls * 2
            self.calls += 1
            shift_m = 0.0 if fidx < 8 else (5.0 if fidx < 12 else 10.0)
            H_new = np.array([
                [10.0, 0.0, shift_m * 10.0],
                [0.0, 10.0, 0.0],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            self.H = H_new
            return H_new

    fake_ct_mod = types.ModuleType("court_tracker")
    fake_ct_mod.CourtTracker = _FakeCourtTracker
    monkeypatch.setitem(sys.modules, "court_tracker", fake_ct_mod)

    for f in range(n_frames):
        H_by_frame_expected[f] = 0.0 if f < 8 else (5.0 if f < 12 else 10.0)

    class _FakeYOLO:
        task = "pose"

        def __init__(self, p):
            self.ckpt_path = str(p)

        def to(self, d):
            return self

        def track(self, imgs, **kw):
            out = []
            for img in (imgs if isinstance(imgs, list) else [imgs]):
                boxes = types.SimpleNamespace(
                    cls=torch.tensor([0]),
                    conf=torch.tensor([0.92]),
                    xyxy=torch.tensor([[2.0, 2.0, 4.0, 6.0]]),
                    id=torch.tensor([1]),
                )
                kp = types.SimpleNamespace(
                    xy=np.full((1, 17, 2), 3.0, dtype=np.float32),
                    conf=np.full((1, 17), 0.9, dtype=np.float32),
                )
                out.append(types.SimpleNamespace(orig_img=img, boxes=boxes, keypoints=kp))
            return out

    # Real VballNetPredictor with stubbed ORT session and pred_step=3:
    # Emits ball at img=(0.0, 0.0) on frames 4, 5, 7, 8, 9 (MISS on frame 6 -> Kalman interpolates 6!)
    monkeypatch.setattr(vb, "MODEL_H", 4)
    monkeypatch.setattr(vb, "MODEL_W", 6)
    worker_threads = set()
    ort_sessions_opened = {"n": 0}
    warmup_calls = {"n": 0}
    fwd_counter = {"n": 0}

    def run_fn(_, feed):
        worker_threads.add(threading.get_ident())
        x = feed["input"]
        out = np.zeros((1, 9, 4, 6), dtype=np.float32)
        if not x.any():
            # Warmup dummy tensor (all zeros): do not advance real-window counter
            warmup_calls["n"] += 1
            return [out]
        w_start = [0, 3, 5][fwd_counter["n"]]
        fwd_counter["n"] += 1
        for slot in (3, 4, 5):
            adm = w_start + slot
            if adm in (4, 5, 7, 8, 9):
                out[0, slot, 0, 0] = 0.90
        return [out]

    def fake_make_ort(model_path, prefer=None):
        ort_sessions_opened["n"] += 1
        return _make_stub_session(
            run_fn=run_fn, in_name="input", in_shape=(1, 9, 4, 6),
            out_name="activation_6", out_shape=(1, 9, 4, 6),
            providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        )

    monkeypatch.setattr(vb.device_utils, "make_ort_session", fake_make_ort)
    monkeypatch.setattr(clara, "YOLO", _FakeYOLO)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CUDA test")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(clara, "_apply_cuda_thread_caps", lambda _: None)
    monkeypatch.setattr(clara, "validate_calibration", lambda *a, **kw: {"reprojection_error_px": 0.1})
    monkeypatch.setenv("CLARA_GIT_SHA", "abc1234")

    # Run 1: Live run with cache enabled (MISS -> populates cache) + yolo_group_size=4 + pred_step=3
    out_live = tmp_path / "out_live"
    m_live = clara.run(
        str(video), str(cal_path), output_dir=str(out_live),
        stride=1, min_track_samples=2,
        person_model_path=str(pose_pt), person_imgsz=640,
        pose_mode="yolo", yolo_group_size=4,
        ball_detector="vballnet", vballnet_model=str(vball_onnx),
        vballnet_cache=True, vballnet_pred_step=3,
        track_court=True, annotate=False, save_diagnostic=False,
        ball_physics_gate=True,
    )
    assert ort_sessions_opened["n"] == 1
    assert warmup_calls["n"] == 2
    assert len(worker_threads) == 1  # warmup + update + EOF flush stayed on the exact same ball worker
    assert m_live["vballnet"]["cache_hit"] is False
    assert m_live["vballnet"]["pred_step"] == 3
    assert m_live["ball_metrics"]["vballnet_executed_forwards"] == 3
    assert m_live["ball_metrics"]["vballnet_eligible_frames"] == 6
    assert m_live["ball_metrics"]["raw_detections"] == 5
    assert m_live["ball_metrics"]["moving_camera_homography_corrected"] is True
    assert m_live["ball_metrics"]["homography_snapshots"] == 3
    assert m_live["timing"]["calls"]["vballnet"] == n_frames
    assert m_live["timing"]["vballnet_counters"]["executed_forwards"] == 3

    # Verify frame-specific H projection BEFORE and AFTER Kalman (real & interpolated!)
    by_f = {b["frame"]: b for b in m_live["ball_track"]}
    assert set(by_f.keys()) == {4, 5, 6, 7, 8, 9}
    assert by_f[6]["is_interpolated"] is True
    assert by_f[4]["is_interpolated"] is False
    assert by_f[8]["is_interpolated"] is False
    # img_x == 0.0 -> court_x == shift_m of that exact frame (NOT final shift 10.0!)
    for fr in (4, 5, 6, 7, 8, 9):
        assert by_f[fr]["court_x"] == pytest.approx(H_by_frame_expected[fr], abs=0.05)

    # Check persisted scouting_data.json (unannotated path) has all fields on first write
    saved_live = json.loads((out_live / "scouting_data.json").read_text(encoding="utf-8"))
    assert saved_live["ball_metrics"]["raw_detections"] == 5
    assert saved_live["ball_metrics"]["vballnet_executed_forwards"] == 3
    assert saved_live["vballnet"]["model_sha256"] == hashlib.sha256(vball_onnx.read_bytes()).hexdigest()
    assert saved_live["timing"]["loop_fps"] > 0

    # Run 2: Cache HIT -> MUST NOT open an ORT session, 0 executed forwards, identical ball_track!
    out_cache = tmp_path / "out_cache"
    m_cache = clara.run(
        str(video), str(cal_path), output_dir=str(out_cache),
        stride=1, min_track_samples=2,
        person_model_path=str(pose_pt), person_imgsz=640,
        pose_mode="yolo", yolo_group_size=4,
        ball_detector="vballnet", vballnet_model=str(vball_onnx),
        vballnet_cache=True, vballnet_pred_step=3,
        track_court=True, annotate=False, save_diagnostic=False,
        ball_physics_gate=True,
    )
    assert ort_sessions_opened["n"] == 1  # zero sessions opened on cache hit
    assert m_cache["vballnet"]["cache_hit"] is True
    assert m_cache["vballnet"]["contract"] == vb.CONTRACT_V1_PROB9
    assert m_cache["vballnet"]["providers"] == []
    assert m_cache["ball_metrics"]["vballnet_executed_forwards"] == 0
    assert m_cache["ball_metrics"]["vballnet_eligible_frames"] == 6
    assert m_cache["timing"]["calls"]["vballnet"] == 0
    assert m_cache["ball_track"] == m_live["ball_track"]
    # Cache-hit status must remain outside deterministic run_id!
    assert m_cache["run"]["run_id"] == m_live["run"]["run_id"]


def test_partial_run_failure_never_persists_cache(tmp_path, monkeypatch):
    video = tmp_path / "fail_clip.mp4"
    _write_synthetic_video(video, 12, w=64, h=36, fps=30.0)
    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"pose")
    vball_onnx = tmp_path / "VballNetV1.onnx"
    vball_onnx.write_bytes(b"vball")
    cache_file = video.with_suffix(".vballnet_cache.json")

    class _ExplodingYOLO:
        task = "pose"

        def __init__(self, p):
            self.ckpt_path = str(p)
            self.calls = 0

        def to(self, d):
            return self

        def track(self, frame, **kw):
            self.calls += 1
            if self.calls >= 5:
                raise RuntimeError("simulated mid-run crash")
            return [types.SimpleNamespace(boxes=None, keypoints=None)]

    flush_called = {"n": 0}

    class _FakeBall:
        def __init__(self, *a, **kw):
            pass

        def update(self, img, idx):
            return {"frame": idx, "x": 10.0, "y": 10.0, "confidence": 0.9}

        def flush(self):
            flush_called["n"] += 1
            return []

    fake_vb = types.ModuleType("ball_vballnet")
    fake_vb.VballNetPredictor = _FakeBall
    fake_vb.PREPROC_DECODER_VERSION = vb.PREPROC_DECODER_VERSION
    monkeypatch.setitem(sys.modules, "ball_vballnet", fake_vb)
    monkeypatch.setattr(clara, "YOLO", _ExplodingYOLO)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CPU")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cpu")
    monkeypatch.setenv("CLARA_GIT_SHA", "abc1234")

    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        clara.run(
            str(video), None, output_dir=str(tmp_path / "out_fail"),
            stride=1, person_model_path=str(pose_pt), pose_mode="yolo",
            ball_detector="vballnet", vballnet_model=str(vball_onnx),
            vballnet_cache=True, vballnet_pred_step=3,
            allow_uncalibrated=True, annotate=False, save_diagnostic=False,
        )
    assert flush_called["n"] == 0
    assert not cache_file.exists()


# ============================================================
#  4. CACHE ISOLATION, SIGNATURE, PROVENANCE, CLI FORWARDING
# ============================================================

def test_cache_isolation_same_name_same_size_exact_threshold_and_stale(tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    vid_a = dir_a / "match.mp4"
    vid_b = dir_b / "match.mp4"
    vid_a.write_bytes(b"A" * 64)
    vid_b.write_bytes(b"B" * 64)  # same name, same size, different SHA-256

    mod_a = dir_a / "VballNet.onnx"
    mod_b = dir_b / "VballNet.onnx"
    mod_a.write_bytes(b"M1" * 32)
    mod_b.write_bytes(b"M2" * 32)  # same name, same size, different SHA-256

    cache_p = tmp_path / "shared.vballnet_cache.json"
    sample_dets = [{"frame": 4, "x": 12.0, "y": 34.0, "radius": 4.0, "confidence": 0.9}]

    assert clara._save_vballnet_cache(
        vid_a, mod_a, 0.5, 1, sample_dets, cache_path=cache_p,
        pred_step=1, eligible_frames=10, admitted_frames=18,
    )
    # Exact match -> HIT
    hit = clara._load_vballnet_cache(
        vid_a, mod_a, 0.5, 1, cache_path=cache_p, pred_step=1, return_meta=True
    )
    assert hit is not None and hit["detections"] == sample_dets and hit["eligible_frames"] == 10

    # Same-name same-size different video -> MISS
    assert clara._load_vballnet_cache(vid_b, mod_a, 0.5, 1, cache_path=cache_p, pred_step=1) is None
    # Same-name same-size different model -> MISS
    assert clara._load_vballnet_cache(vid_a, mod_b, 0.5, 1, cache_path=cache_p, pred_step=1) is None
    # Exact threshold distinction (would collide under old round(..., 4)!)
    assert clara._load_vballnet_cache(vid_a, mod_a, 0.50001, 1, cache_path=cache_p, pred_step=1) is None
    # pred_step 1 vs 3 -> MISS
    assert clara._load_vballnet_cache(vid_a, mod_a, 0.5, 1, cache_path=cache_p, pred_step=3) is None
    # Preprocessing/decoder version mismatch -> MISS
    assert clara._load_vballnet_cache(
        vid_a, mod_a, 0.5, 1, cache_path=cache_p, pred_step=1,
        preproc_decoder_version="vballnet_old_v1",
    ) is None


def test_signature_params_and_registro_run_distinguish_pred_step(tmp_path):
    from run_provenance import RegistroRun, sha256_archivo

    base = dict(ball_detector="vballnet", vballnet_threshold=0.5, stride=1,
                vballnet_stride=1, ball_conf=0.10, person_conf=0.4)
    p1 = clara.signature_params(**base, vballnet_pred_step=1)
    assert "vballnet_pred_step" not in p1
    p3 = clara.signature_params(**base, vballnet_pred_step=3)
    assert p3["vballnet_pred_step"] == 3

    v = tmp_path / "v.mp4"
    v.write_bytes(b"video-bytes")
    k = tmp_path / "ball.onnx"
    k.write_bytes(b"ball-bytes")

    def _build_run(step):
        r = RegistroRun()
        r.fuente(v)
        r.resolucion(1280)
        r.modelo("deteccion", nombre="yolo26x-pose", checkpoint_sha256=sha256_archivo(k))
        r.modelo("tracking", nombre="ByteTrack", version="8.4")
        r.modelo("ball", nombre="VballNet", checkpoint="ball.onnx",
                 checkpoint_sha256=sha256_archivo(k), pred_step=step)
        r.modelo("pose", habilitado=False)
        r.modelo("ocr", habilitado=False)
        r.calibracion(habilitado=False)
        return r.bloque()

    r1 = _build_run(1)
    r3 = _build_run(3)
    assert r1["modelos"]["ball"]["pred_step"] == 1
    assert r3["modelos"]["ball"]["pred_step"] == 3
    assert r1["run_id"] != r3["run_id"]


def test_cli_defaults_preserved_and_vballnet_pred_step_forwarded(tmp_path, monkeypatch):
    # LUCIA parser defaults preserved + --vballnet-pred-step {1, 3}
    parser = lucia_pipeline._build_argparser()
    defaults = parser.parse_args(["match.mp4"])
    assert defaults.ball_detector == "yolo"
    assert defaults.vballnet_stride == 1
    assert defaults.vballnet_pred_step == 1

    step3 = parser.parse_args(["match.mp4", "--vballnet-pred-step", "3"])
    assert step3.vballnet_pred_step == 3
    with pytest.raises(SystemExit):
        parser.parse_args(["match.mp4", "--vballnet-pred-step", "2"])

    # Check the real API before replacing clara.run with the forwarding spy.
    sig = inspect.signature(clara.run)
    assert sig.parameters["vballnet_pred_step"].default == 1
    assert sig.parameters["ball_detector"].default == "yolo"

    # Forward through lucia_pipeline.ingest_match -> clara.run
    monkeypatch.setattr(lucia_pipeline.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", lambda vp, **kw: {
        "processed_path": vp, "imgsz": 1280, "was_processed": False,
        "original_info": {"width": 1920, "height": 1080},
    })
    captured = {}
    monkeypatch.setattr(clara, "run", lambda *a, **kw: captured.update(kw))
    lucia_pipeline.ingest_match(
        tmp_path / "match.mp4", output_dir=str(tmp_path), mode="scouting",
        ball_detector="vballnet", vballnet_model="VballNetV1.onnx",
        vballnet_pred_step=3, stride=1,
    )
    assert captured["vballnet_pred_step"] == 3
    assert captured["vballnet_stride"] == 1


def test_homography_history_and_dense_reconstruction_per_frame_projection():
    import ball_trajectory

    h0 = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    h1 = np.array([[10.0, 0.0, 40.0], [0.0, 10.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    hist = clara.HomographyHistory(h0)
    hist.record(0, h0)
    hist.record(2, h0)  # duplicate ignored
    hist.record(5, h1)
    assert hist.snapshot_count == 2
    assert not hist.get(0).flags.writeable
    np.testing.assert_array_equal(hist.get(4), h0)
    np.testing.assert_array_equal(hist.get(5), h1)
    np.testing.assert_array_equal(hist.get(9), h1)

    # 4 real points on a clean flight (0, 3, 6, 9) -> interpolates frames 1,2,4,5,7,8
    pts = [
        {"frame": t, "img_x": float(t), "img_y": float(10 + t),
         "court_x": float(t) + (0.0 if t < 5 else 4.0), "court_y": float(10 + t), "conf": 0.9}
        for t in (0, 3, 6, 9)
    ]
    dense, summ = ball_trajectory.reconstruct_trajectory(
        pts, fps=30.0, H=h1, ppm=10.0, frame_w=1000, H_for_frame=hist.get
    )
    assert summ["interpolated"] == 6
    by_f = {d["frame"]: d for d in dense}
    # Interpolated frame 4 uses h0 (shift 0), NOT final h1 (shift +4m)
    assert by_f[4]["interp"] is True
    assert by_f[4]["court_x"] == pytest.approx(4.0, abs=0.1)
    # Interpolated frame 5 uses h1 (shift +4m)
    assert by_f[5]["interp"] is True
    assert by_f[5]["court_x"] == pytest.approx(9.0, abs=0.1)

