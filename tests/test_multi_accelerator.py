"""Mocked unit tests for CLARA explicit NVIDIA / Cloud TPU / Hybrid TPU+NVIDIA execution.

Runnable 100% on pure CPU (Cloud Build / developer workstation) with zero TPU or GPU
packages required. Verifies:
  1. Strict rejection of `auto` mode (`--accelerator auto` / `CLARA_ACCELERATOR=auto`) and
     explicit `--accelerator {nvidia,cuda,tpu,cpu}` selection with zero eager `torch_xla` imports.
  2. TPU-offloaded batched `LetterBox` (`interpolate` + `pad`) + `yolo26x-pose` `bf16` +
     coordinate unscaling fused inside the static `[B, 3, H, W]` XLA graph (zero padding leakage).
  3. Automatic disabling of TensorRT/FP16/NVENC in solo-TPU mode while preserving NVIDIA defaults.
  4. Concurrent single-match Hybrid `TPU + NVIDIA L4` orchestration (`hybrid_coordinator.py`):
     TPU runs 100% `yolo26x-pose` (0 ball forwards, 0 CPU video encode) while NVIDIA L4 runs
     100% `VBallNetV4c` CUDA in parallel + SHA-256 cache fusion + hardware `h264_nvenc` render.
  5. Deep OC-SORT ReID verification + persistent XLA compilation cache + GCP scaffolding checks.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import importlib.abc
import io
import json
from pathlib import Path
import sys
import types

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import accelerator  # noqa: E402
import ball_vballnet  # noqa: E402
import clara  # noqa: E402
import detections_adapter  # noqa: E402
import device_utils  # noqa: E402
import hybrid_coordinator  # noqa: E402
import lucia_pipeline  # noqa: E402
from yolo_pipeline import (  # noqa: E402
    TPUYoloPoseAdapter,
    compute_letterbox_geometry,
    compute_static_letterbox_hw,
)


def _make_mini_video(path: Path, n_frames: int = 5, w: int = 640, h: int = 360) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h)
    )
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((h, w, 3), 30 + (i % 12) * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


class _PoisonTorchXlaFinder(importlib.abc.MetaPathFinder):
    """Fails immediately if `torch_xla` is imported on NVIDIA or CPU runs."""

    def find_spec(self, fullname, path, target=None):
        if fullname == "torch_xla" or fullname.startswith("torch_xla."):
            raise AssertionError(
                f"Forbidden import of {fullname!r} when running NVIDIA or CPU profile!"
            )
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  1. Explicit accelerator modes (`nvidia`/`cuda`, `tpu`, `cpu`) & NO `auto`
# ═══════════════════════════════════════════════════════════════════════════════

def test_no_auto_mode_and_explicit_nvidia_tpu_cpu_profiles(monkeypatch):
    assert device_utils.RuntimeProfile is accelerator.RuntimeProfile
    assert device_utils.detect_runtime_profile is accelerator.detect_runtime_profile
    assert device_utils.sync_device is accelerator.sync_device
    accelerator._reset_gce_metadata_cache()

    # 1. `auto` is strictly forbidden everywhere (arg, env, and CLI parsers)
    with pytest.raises(ValueError, match="auto"):
        accelerator.resolve_requested_accelerator("auto", env={})
    with pytest.raises(ValueError, match="auto"):
        accelerator.detect_runtime_profile("auto", env={})
    with pytest.raises(ValueError, match="auto"):
        accelerator.detect_runtime_profile(None, env={"CLARA_ACCELERATOR": "auto"})

    lucia_parser = lucia_pipeline._build_argparser()
    with pytest.raises(SystemExit):
        lucia_parser.parse_args(["match.mp4", "--accelerator", "auto"])

    # 2. `--accelerator nvidia` and `--accelerator cuda` resolve to NVIDIA CUDA without touching torch_xla
    monkeypatch.delitem(sys.modules, "torch_xla", raising=False)
    poison = _PoisonTorchXlaFinder()
    monkeypatch.setattr(sys, "meta_path", [poison, *sys.meta_path])

    sync_events = []
    fake_torch_cuda = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda idx=0: "NVIDIA L4",
            synchronize=lambda *a: sync_events.append("cuda_sync"),
        ),
        device=lambda spec, *a: f"dev:{spec}",
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(accelerator, "_get_torch", lambda: fake_torch_cuda)

    for alias in ("nvidia", "cuda", None):
        prof_nv = accelerator.detect_runtime_profile(
            alias,
            yolo_half=True,
            yolo_trt=True,
            nvenc_available=True,
            trt_available=True,
            ort_cuda_available=True,
            env={},
        )
        assert prof_nv.accelerator == "cuda"
        assert prof_nv.tpu_runtime is None
        assert prof_nv.precision == "fp16"
        assert prof_nv.use_tensorrt is True
        assert prof_nv.vballnet_backend == "ort_cuda"
        assert prof_nv.video_encoder == "h264_nvenc"
        assert prof_nv.device_name == "NVIDIA L4"

    accelerator.sync_device(prof_nv)
    assert sync_events == ["cuda_sync"]

    # 3. Explicit `--accelerator cpu` never imports torch_xla and disables CUDA/TRT/NVENC
    prof_cpu = accelerator.detect_runtime_profile("cpu", env={"CLARA_ACCELERATOR": "tpu"})
    assert prof_cpu.accelerator == "cpu"
    assert prof_cpu.precision == "fp32"
    assert prof_cpu.use_tensorrt is False
    assert prof_cpu.video_encoder == "libx264"


def test_explicit_tpu_detection_torchtpu_and_torch_xla_and_errors(monkeypatch):
    accelerator._reset_gce_metadata_cache()
    sync_events = []

    # A. Native TorchTPU preferred when present
    fake_torch_tpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        tpu=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda idx=0: "Google TPU v6e-1",
            synchronize=lambda: sync_events.append("torchtpu_sync"),
        ),
        device=lambda spec, idx=None: f"{spec}:{idx}" if idx is not None else str(spec),
    )
    monkeypatch.setattr(accelerator, "_get_torch", lambda: fake_torch_tpu)
    prof_tt = accelerator.detect_runtime_profile(
        "tpu", tpu_batch_size=8, env={}, probe_metadata=False
    )
    assert prof_tt.accelerator == "tpu"
    assert prof_tt.tpu_runtime == "torchtpu"
    assert prof_tt.precision == "bf16"
    assert prof_tt.use_tensorrt is False
    assert prof_tt.yolo_batch_size == 8
    assert prof_tt.video_encoder == "libx264"
    accelerator.sync_device(prof_tt)
    assert sync_events == ["torchtpu_sync"]

    # B. `torch_xla` via `CLARA_ACCELERATOR=tpu`
    fake_torch_cpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        device=lambda spec: str(spec),
    )
    monkeypatch.setattr(accelerator, "_get_torch", lambda: fake_torch_cpu)
    fake_xla = types.ModuleType("torch_xla")
    fake_xla.device = lambda: "xla:0"
    fake_xla.sync = lambda: sync_events.append("xla_sync")
    monkeypatch.setitem(sys.modules, "torch_xla", fake_xla)

    prof_xla = accelerator.detect_runtime_profile(
        None,
        tpu_batch_size=16,
        env={"CLARA_ACCELERATOR": "tpu", "TPU_ACCELERATOR_TYPE": "v5litepod-1"},
        probe_metadata=False,
    )
    assert prof_xla.accelerator == "tpu"
    assert prof_xla.tpu_runtime == "torch_xla"
    assert prof_xla.yolo_batch_size == 16
    assert "v5litepod-1" in prof_xla.device_name
    accelerator.sync_device(prof_xla)
    assert sync_events[-1] == "xla_sync"

    # C. Missing TPU runtime raises clear error
    monkeypatch.setitem(sys.modules, "torch_xla", None)
    monkeypatch.setattr(accelerator, "_find_tpu_device_nodes", lambda: [])
    with pytest.raises(RuntimeError, match=r"(?i)tpu.*torch_xla"):
        accelerator.detect_runtime_profile("tpu", env={}, probe_metadata=False)

    # D. Generic `/dev/vfio/vfio` is ignored
    monkeypatch.setattr(
        accelerator.glob,
        "glob",
        lambda pattern: ["/dev/vfio/vfio"] if "vfio" in pattern else [],
    )
    assert accelerator._find_tpu_device_nodes() == []


# ═══════════════════════════════════════════════════════════════════════════════
#  2. TPU-offloaded LetterBox + static [B, 3, H, W] padding + coordinate unscale
# ═══════════════════════════════════════════════════════════════════════════════

class _FakeYoloPoseModule(torch.nn.Module):
    """End-to-end YOLO26-pose stub verifying `[B, 3, H_net, W_net]` `bfloat16` TPU tensors.

    Checks center image region (excluding 114/255 letterbox border) so zero-padded tail slots
    are distinguished from real frames, and injects a 0.99-confidence phantom box into padded
    slots to prove unpadding discards tail padding completely.
    """

    def __init__(self):
        super().__init__()
        self.dummy_weight = torch.nn.Parameter(torch.ones(1))
        self.names = {0: "person"}
        self.kpt_shape = (17, 3)
        self.end2end = True
        self.stride = torch.tensor([8, 16, 32])
        self.recorded_shapes: list[tuple[int, ...]] = []
        self.recorded_dtypes: list[torch.dtype] = []

    def forward(self, x: torch.Tensor):
        self.recorded_shapes.append(tuple(x.shape))
        self.recorded_dtypes.append(x.dtype)
        bsz = x.shape[0]
        out = torch.zeros((bsz, 300, 57), dtype=x.dtype, device=x.device)
        # Measure interior content (excluding letterbox top/bottom pad border)
        interior_means = x[:, :, 32:-32, 32:-32].float().mean(dim=(1, 2, 3))

        for b in range(bsz):
            if float(interior_means[b].item()) > 1e-4:
                shift = float(round(float(interior_means[b].item()) * 40.0, 2))
                x1, y1, x2, y2 = 180.0 + shift, 90.0, 240.0 + shift, 240.0
                out[b, 0, :6] = torch.tensor([x1, y1, x2, y2, 0.93, 0.0], dtype=x.dtype)
                for k in range(17):
                    out[b, 0, 6 + 3 * k:6 + 3 * k + 3] = torch.tensor(
                        [195.0 + shift + k, 100.0 + k * 7.0, 0.91], dtype=x.dtype
                    )
            else:
                out[b, 0, :6] = torch.tensor([10.0, 10.0, 120.0, 230.0, 0.99, 0.0], dtype=x.dtype)
        return (out, {"one2one": out})


def test_tpu_yolo_pose_adapter_offloaded_letterbox_and_static_padding():
    assert compute_static_letterbox_hw((1080, 1920), 1280, stride=32) == (736, 1280)
    geom = compute_letterbox_geometry((1080, 1920), (736, 1280))
    assert (geom["unpad_h"], geom["unpad_w"]) == (720, 1280)
    assert (geom["pad_top"], geom["pad_bottom"], geom["pad_left"], geom["pad_right"]) == (8, 8, 0, 0)

    raw_net = _FakeYoloPoseModule()

    class _FakeYoloContainer:
        def __init__(self, weights_path):
            self.task = "pose"
            self.names = {0: "person"}
            self.model = raw_net

    tpu_profile = accelerator.RuntimeProfile(
        accelerator="tpu",
        tpu_runtime="torchtpu",
        torch_device=torch.device("cpu"),
        precision="bf16",
        use_tensorrt=False,
        yolo_batch_size=8,
        vballnet_backend="ort_cpu_parallel",
        video_encoder="libx264",
        device_name="Cloud TPU (v6e-1)",
    )

    adapter = TPUYoloPoseAdapter(
        "yolo26x-pose.pt",
        tpu_profile,
        imgsz=640,
        tpu_compile=False,
        yolo_cls=_FakeYoloContainer,
    )
    adapter.start_tracker({"tracker_type": "bytetrack", "track_buffer": 30, "match_thresh": 0.8})

    # Disable CPU letterbox callable to PROVE preprocessing runs inside the TPU graph!
    assert adapter.warmup((360, 640, 3)) is True
    adapter._letterbox = lambda *a, **kw: pytest.fail("CPU LetterBox must NOT run on TPU fast path!")

    assert adapter.static_hw == (384, 640)
    assert adapter.forward_calls == 0
    assert raw_net.recorded_shapes == [(8, 3, 384, 640)]
    assert raw_net.recorded_dtypes == [torch.bfloat16]

    # Tail batch of 3 frames with B=8 -> TPU receives raw uint8 [8, 360, 640, 3], resizes in XLA
    # to [8, 3, 384, 640] bf16, unscales coordinates on TPU, and returns exact 3 Results
    tail_3 = [np.full((360, 640, 3), 50 + i * 30, dtype=np.uint8) for i in range(3)]
    res_3 = adapter.track_batch(tail_3, conf=0.25)
    assert len(res_3) == 3
    assert adapter.forward_calls == 1
    assert raw_net.recorded_shapes[-1] == (8, 3, 384, 640)
    assert raw_net.recorded_dtypes[-1] == torch.bfloat16

    for i, r in enumerate(res_3):
        assert r.orig_img is tail_3[i]
        assert len(r.boxes) == 1 and int(r.boxes.id.item()) == 1
        assert tuple(r.keypoints.xy.shape) == (1, 17, 2)
        # Subtracted top letterbox pad (12 px for 360->384) directly on TPU: y1 = 90 - 12 = 78
        assert float(r.boxes.xyxy[0, 1].item()) == pytest.approx(78.0, abs=1.0)
        assert float(r.boxes.xyxy[0, 0].item()) > 150.0  # No phantom padded box [10, 10, ...]

    # 11 frames (8 + 3) keeps every forward strictly [8, 3, 384, 640] bf16
    frames_11 = [np.full((360, 640, 3), 60 + (i % 5) * 15, dtype=np.uint8) for i in range(11)]
    res_11 = adapter.track_batch(frames_11, conf=0.25)
    assert len(res_11) == 11
    assert all(s == (8, 3, 384, 640) for s in raw_net.recorded_shapes)


# ═══════════════════════════════════════════════════════════════════════════════
#  3. Explicit NVIDIA vs TPU forwarding in lucia_pipeline & detections_adapter
# ═══════════════════════════════════════════════════════════════════════════════

def test_explicit_nvidia_and_tpu_forwarding_in_lucia_and_video_writers(tmp_path, monkeypatch):
    video = _make_mini_video(tmp_path / "clip.mp4", n_frames=3, w=640, h=360)
    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", lambda vp, **kw: {
        "processed_path": Path(vp),
        "imgsz": 1280,
        "was_processed": False,
        "original_info": {"width": 1920, "height": 1080, "duration": 5.0, "fps": 30.0},
    })

    parser = lucia_pipeline._build_argparser()
    parsed_nv = parser.parse_args([str(video), "--accelerator", "nvidia"])
    assert parsed_nv.accelerator == "nvidia"
    parsed_tpu = parser.parse_args([
        str(video), "--accelerator", "tpu", "--tpu-batch-size", "16",
        "--hybrid-sync-uri", "gs://bkt/out/.hyb"
    ])
    assert parsed_tpu.accelerator == "tpu"
    assert parsed_tpu.tpu_batch_size == 16
    assert parsed_tpu.hybrid_sync_uri == "gs://bkt/out/.hyb"

    # A. `--accelerator tpu` disables yolo_half & yolo_trt while promoting yolo26x-pose
    tpu_prof = accelerator.RuntimeProfile(
        accelerator="tpu",
        tpu_runtime="torch_xla",
        torch_device="xla:0",
        precision="bf16",
        use_tensorrt=False,
        yolo_batch_size=8,
        vballnet_backend="ort_cpu_parallel",
        video_encoder="libx264",
        device_name="Cloud TPU (v6e-1)",
    )
    monkeypatch.setattr(lucia_pipeline.device_utils, "pick_torch_device", lambda: "cpu")
    monkeypatch.setattr(
        lucia_pipeline.device_utils, "detect_runtime_profile", lambda *a, **kw: tpu_prof
    )

    captured_tpu = {}
    out_tpu = tmp_path / "out_lucia_tpu"
    out_tpu.mkdir()
    monkeypatch.setattr(
        clara,
        "run",
        lambda *a, **kw: (
            captured_tpu.update(kw),
            (out_tpu / "scouting_data.json").write_text('{"calibrated":false,"tracks":[]}'),
        ),
    )
    lucia_pipeline.ingest_match(
        video_path=video,
        output_dir=str(out_tpu),
        mode="scouting",
        ball_detector="vballnet",
        vballnet_model="VballNetV4c.onnx",
        yolo_half=True,
        yolo_trt=True,
        accelerator="tpu",
    )
    assert captured_tpu["pose_mode"] == "yolo"
    assert captured_tpu["person_model_path"] == "yolo26x-pose.pt"
    assert captured_tpu["yolo_half"] is False
    assert captured_tpu["yolo_trt"] is False

    # B. `--accelerator nvidia` preserves TensorRT FP16 defaults
    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__version__ = "10.16.1.11"
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(lucia_pipeline.device_utils, "pick_torch_device", lambda: "cuda")

    captured_nv = {}
    out_nv = tmp_path / "out_lucia_nv"
    out_nv.mkdir()
    monkeypatch.setattr(
        clara,
        "run",
        lambda *a, **kw: (
            captured_nv.update(kw),
            (out_nv / "scouting_data.json").write_text('{"calibrated":false,"tracks":[]}'),
        ),
    )
    lucia_pipeline.ingest_match(
        video_path=video,
        output_dir=str(out_nv),
        mode="scouting",
        ball_detector="vballnet",
        vballnet_model="VballNetV4c.onnx",
        accelerator="nvidia",
    )
    assert captured_nv["pose_mode"] == "yolo"
    assert captured_nv["yolo_half"] is True
    assert captured_nv["yolo_trt"] is True


# ═══════════════════════════════════════════════════════════════════════════════
#  4. Concurrent Hybrid `Cloud TPU + NVIDIA L4` Single-Match Execution
# ═══════════════════════════════════════════════════════════════════════════════

def test_parallel_hybrid_tpu_and_nvidia_single_match_coordination(tmp_path, monkeypatch):
    """Runs NVIDIA L4 worker + Cloud TPU worker CONCURRENTLY in 2 threads on the same 10-frame clip:
      - NVIDIA L4 runs VBallNetV4c (CUDAExecutionProvider) -> publishes verified vballnet_cache.json
        -> awaits TPU render_manifest.json -> encodes annotated.mp4 via h264_nvenc.
      - Cloud TPU runs yolo26x-pose bf16 static batch=4 (0 ball forwards on TPU/CPU) -> fuses L4's
        SHA-256-verified vballnet_cache.json -> writes scouting_data.json + render_manifest.json.
    """
    video = _make_mini_video(tmp_path / "hybrid_match10.mp4", n_frames=10, w=640, h=360)
    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"fake-yolo26x-pose-weights")
    vball_onnx = tmp_path / ball_vballnet.PINNED_VBALLNET_V4C_FILENAME
    vball_onnx.write_bytes(b"fake-v4c-weights")

    sync_dir = tmp_path / "hybrid_sync"
    tpu_out = tmp_path / "tpu_out"
    nv_out = tmp_path / "nv_out"

    raw_net = _FakeYoloPoseModule()

    class _FakeYoloContainer:
        def __init__(self, weights_path, task=None):
            self.task = "pose"
            self.names = {0: "person"}
            self.ckpt_path = str(weights_path)
            self.model = raw_net

    tpu_profile = accelerator.RuntimeProfile(
        accelerator="tpu",
        tpu_runtime="torch_xla",
        torch_device=torch.device("cpu"),
        precision="bf16",
        use_tensorrt=False,
        yolo_batch_size=4,
        vballnet_backend="ort_cpu_parallel",
        video_encoder="libx264",
        device_name="Cloud TPU (v6e-1)",
    )

    tpu_ort_sessions_opened = []

    def _forbid_tpu_ort_session(*a, **kw):
        tpu_ort_sessions_opened.append(a)
        raise AssertionError("TPU worker in hybrid mode must run 0 local VBallNet ORT sessions!")

    # Mock NVIDIA L4 VBallNet CUDA pass + NVENC video writer
    def _fake_nvidia_detect_balls_with_metadata(video_p, model_p, **kw):
        dets = [
            {
                "frame": f,
                "x": 300.0 + f * 3.0,
                "y": 150.0 + f * 2.0,
                "radius": 5.0,
                "confidence": 0.91,
                "area": 18,
                "peak": 0.91,
                "v4c_radius_px": 6.4,
            }
            for f in (4, 5)  # valid eligible frames for N=10 ([4, N-5] = [4, 5])
        ]
        meta = {
            "model_meta": {
                "model_name": ball_vballnet.PINNED_VBALLNET_V4C_FILENAME,
                "contract": "v4c_seq9_prob9_radius9",
                "verified_by": "pinned_v4c_sha256",
                "sha256": ball_vballnet.PINNED_VBALLNET_V4C_SHA256,
                "bytes": ball_vballnet.PINNED_VBALLNET_V4C_BYTES,
                "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "pred_step": 1,
                "input_stride": 1,
                "threshold": 0.5,
                "has_radius_maps": True,
                "preproc_decoder_version": ball_vballnet.PREPROC_DECODER_VERSION,
            },
            "eligible_frames": 2,
            "admitted_frames": 10,
            "decoded_frames": 10,
            "expected_frames": 10,
            "decode_complete": True,
        }
        return dets, meta

    nvenc_calls = []

    def _fake_annotate_video(vp, tracks_by_id, ball_track, out_p, *, dorsals=None, previews=None, video_encoder=None):
        nvenc_calls.append((str(out_p), video_encoder, len(tracks_by_id), len(ball_track)))
        Path(out_p).write_bytes(b"nvenc-encoded-mp4")
        return str(out_p)

    orig_hash = clara._hash_file_sha256_and_size

    def _patched_hash(p):
        if Path(str(p)).name == ball_vballnet.PINNED_VBALLNET_V4C_FILENAME:
            return (ball_vballnet.PINNED_VBALLNET_V4C_SHA256, ball_vballnet.PINNED_VBALLNET_V4C_BYTES)
        return orig_hash(p)

    monkeypatch.setattr(clara, "YOLO", _FakeYoloContainer)
    monkeypatch.setattr(clara.device_utils, "detect_runtime_profile", lambda *a, **kw: tpu_profile)
    monkeypatch.setattr(ball_vballnet.device_utils, "make_ort_session", _forbid_tpu_ort_session)
    monkeypatch.setattr(ball_vballnet, "detect_balls_with_metadata", _fake_nvidia_detect_balls_with_metadata)
    monkeypatch.setattr(detections_adapter, "annotate_video", _fake_annotate_video)
    monkeypatch.setattr(clara, "_hash_file_sha256_and_size", _patched_hash)
    monkeypatch.setattr(accelerator, "sync_device", lambda prof: None)
    monkeypatch.setenv("CLARA_GIT_SHA", "deadbeef1234")

    def _run_tpu_worker():
        with redirect_stdout(io.StringIO()):
            return clara.run(
                str(video),
                None,
                output_dir=str(tpu_out),
                stride=1,
                min_track_samples=2,
                person_model_path=str(pose_pt),
                person_imgsz=640,
                pose_mode="yolo",
                ball_detector="vballnet",
                vballnet_model=str(vball_onnx),
                vballnet_cache=False,
                allow_uncalibrated=True,
                annotate=True,
                save_diagnostic=False,
                accelerator="tpu",
                tpu_batch_size=4,
                tpu_compile=False,
                hybrid_sync_uri=str(sync_dir),
                hybrid_wait_timeout=15.0,
            )

    def _run_nvidia_worker():
        with redirect_stdout(io.StringIO()):
            return hybrid_coordinator.run_nvidia_hybrid_worker(
                video,
                vball_onnx,
                sync_dir,
                nv_out,
                expect_nvenc_render=True,
                wait_timeout_s=15.0,
                poll_interval_s=0.05,
                require_cuda_ep=True,
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_nv = pool.submit(_run_nvidia_worker)
        fut_tpu = pool.submit(_run_tpu_worker)
        metrics = fut_tpu.result(timeout=30)
        nv_summary = fut_nv.result(timeout=30)

    # 1. TPU opened ZERO local VBallNet ORT sessions (100% offloaded to NVIDIA L4!)
    assert tpu_ort_sessions_opened == []
    # TPU ran 1 warmup + 3 static batches (4 + 4 + padded 2) = 4 forwards of [4, 3, 384, 640]
    assert len(raw_net.recorded_shapes) == 4
    assert all(s == (4, 3, 384, 640) for s in raw_net.recorded_shapes)

    # 2. NVIDIA L4 ran CUDA VBallNetV4c AND encoded annotated.mp4 via h264_nvenc
    assert nv_summary["vballnet_providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert nv_summary["vballnet_detections"] == 2
    assert (nv_out / "annotated.mp4").read_bytes() == b"nvenc-encoded-mp4"
    assert len(nvenc_calls) == 1
    assert nvenc_calls[0][1] == "h264_nvenc"
    assert nvenc_calls[0][2] == 1  # 1 player track rendered by NVIDIA L4!

    # 3. Scouting JSON & progress.json reflect hybrid TPU + NVIDIA telemetry & V4c contract
    progress_disk = json.loads((tpu_out / "progress.json").read_text(encoding="utf-8"))
    scouting_disk = json.loads((tpu_out / "scouting_data.json").read_text(encoding="utf-8"))
    for doc in (metrics, scouting_disk, progress_disk):
        assert doc["accelerator"] == "tpu"
        assert doc["precision"] == "bf16"
        assert doc["video_encoder"] == "h264_nvenc"
        assert doc["hybrid_mode"] == "tpu_pose+nvidia_vball_nvenc"
    assert progress_disk["vballnet_providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert metrics["vballnet"]["contract"] == "v4c_seq9_prob9_radius9"
    assert len(metrics["ball_track"]) >= 2

    # 4. Tamper check: mismatched video SHA-256 in hybrid cache is rejected immediately
    with pytest.raises(RuntimeError, match="SHA-256"):
        hybrid_coordinator.await_and_load_hybrid_vballnet_cache(
            sync_dir,
            local_staging_dir=tmp_path / "tamper_stage",
            video_path=video,
            vballnet_model=vball_onnx,
            threshold=0.5,
            stride=1,
            pred_step=1,
            expected_frames=10,
            video_sha256="0" * 64,
            video_bytes=123,
            model_sha256=ball_vballnet.PINNED_VBALLNET_V4C_SHA256,
            model_bytes=ball_vballnet.PINNED_VBALLNET_V4C_BYTES,
            timeout_s=1.0,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  5. Deep OC-SORT on TPU + Persistent XLA Cache + GCP Scaffolding
# ═══════════════════════════════════════════════════════════════════════════════

def test_tpu_deepocsort_persistent_xla_cache_and_gcp_scripts(tmp_path, monkeypatch):
    import player_tracking
    from scripts.gcp import check_tpu_stack
    from ultralytics.trackers import deep_oc_sort

    dockerfile_tpu = (ROOT / "scripts" / "gcp" / "Dockerfile.tpu").read_text(encoding="utf-8")
    launch_tpu = (ROOT / "scripts" / "gcp" / "launch_match_tpu.sh").read_text(encoding="utf-8")
    launch_hybrid = (ROOT / "scripts" / "gcp" / "launch_match_hybrid.sh").read_text(encoding="utf-8")
    launch_nvidia = (ROOT / "scripts" / "gcp" / "launch_match.sh").read_text(encoding="utf-8")

    # Zero `--accelerator auto` anywhere in launchers or Dockerfile.tpu
    assert "--accelerator auto" not in launch_tpu
    assert "--accelerator auto" not in launch_hybrid
    assert "--accelerator tpu" in launch_tpu
    assert "--accelerator tpu" in launch_hybrid
    assert "CLARA_ACCELERATOR=tpu" in dockerfile_tpu
    assert "CLARA_ACCELERATOR=nvidia" in launch_hybrid
    assert "hybrid_coordinator.py nvidia-worker" in launch_hybrid
    assert "g2-standard-8" in launch_nvidia  # Solo-NVIDIA launcher preserved 100%

    # Persistent XLA cache idempotency
    monkeypatch.setattr(accelerator, "_initialized_xla_cache_dir", None)
    init_calls = []
    fake_xla = types.ModuleType("torch_xla")
    fake_xla_rt = types.ModuleType("torch_xla.runtime")
    fake_xla_rt.initialize_cache = lambda path, readonly=False: init_calls.append((path, readonly))
    fake_xla.runtime = fake_xla_rt
    monkeypatch.setitem(sys.modules, "torch_xla", fake_xla)
    monkeypatch.setitem(sys.modules, "torch_xla.runtime", fake_xla_rt)

    xla_cache = tmp_path / "xla_cache"
    tpu_profile = accelerator.RuntimeProfile(
        accelerator="tpu",
        tpu_runtime="torch_xla",
        torch_device=torch.device("cpu"),
        precision="bf16",
        use_tensorrt=False,
        yolo_batch_size=4,
        vballnet_backend="ort_cpu_parallel",
        video_encoder="libx264",
        device_name="Cloud TPU (v6e-1)",
    )
    assert accelerator.configure_tpu_persistent_cache(tpu_profile, xla_cache) == str(xla_cache.resolve())
    assert accelerator.configure_tpu_persistent_cache(tpu_profile, xla_cache) == str(xla_cache.resolve())
    assert init_calls == [(str(xla_cache.resolve()), False)]

    # Deep OC-SORT + DeepOCSortCheck on TPUYoloPoseAdapter
    class _FakeReIDEncoder:
        device = "cpu"

        def __call__(self, img, dets):
            return [np.array([1.0, 0.0], dtype=np.float32) for _ in range(len(dets))]

    reid_pt = tmp_path / "yolo26x-cls.pt"
    reid_pt.write_bytes(b"reid-weights-stub")
    _, deep_cfg = player_tracking.deepocsort_config(tmp_path, 30.0, reid_pt)
    deep_check = player_tracking.DeepOCSortCheck(deep_cfg)
    monkeypatch.setattr(deep_oc_sort, "build_encoder", lambda *a, **kw: _FakeReIDEncoder())
    monkeypatch.setattr(accelerator, "sync_device", lambda prof: None)

    raw_net = _FakeYoloPoseModule()

    class _FakeYoloContainer:
        def __init__(self, weights_path):
            self.task = "pose"
            self.names = {0: "person"}
            self.model = raw_net

    adapter = TPUYoloPoseAdapter(
        "yolo26x-pose.pt",
        tpu_profile,
        imgsz=640,
        tpu_compile=False,
        xla_cache_dir=xla_cache,
        yolo_cls=_FakeYoloContainer,
    )
    adapter.start_tracker(deep_cfg)
    frames_3 = [np.full((360, 640, 3), 60 + i * 20, dtype=np.uint8) for i in range(3)]
    res = adapter.track_batch(frames_3, conf=0.25)
    deep_check.observe(adapter.predictor, len(frames_3))
    assert deep_check.verified is True
    assert len(res) == 3

    # Live check_tpu_stack verification
    monkeypatch.setattr(accelerator, "detect_runtime_profile", lambda req="tpu": tpu_profile)
    monkeypatch.setattr(
        detections_adapter, "_probe_libx264_available", lambda ffmpeg_bin=None: (True, "/usr/bin/ffmpeg")
    )
    report = check_tpu_stack.check_tpu_live_runtime()
    assert report["mode"] == "live_tpu" and report["matmul_max_err"] == 0.0
