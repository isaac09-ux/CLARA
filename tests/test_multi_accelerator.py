"""Mocked unit tests for CLARA multi-accelerator support (NVIDIA CUDA + Cloud TPU + CPU).

Runnable 100% on pure CPU (Cloud Build / developer workstation) with zero TPU or GPU
packages required. Verifies:
  1. Auto-detection priority: CUDA > TorchTPU > torch_xla (signal-guarded) > CPU fallback.
  2. Explicit overrides (`--accelerator cpu`, `CLARA_ACCELERATOR=tpu`, actionable error when
     `--accelerator tpu` is forced without TPU runtime) and `sync_device(profile)`.
  3. Static-shape `[B, 3, H, W]` batch padding & unpadding in `TPUYoloPoseAdapter` (zero
     dynamic shape changes on tail batches, zero padding leakage, 1:1 COCO-17 alignment).
  4. Automatic disabling of TensorRT/FP16/NVENC on TPU while preserving CUDA defaults.
  5. Additive telemetry (`accelerator`, `tpu_runtime`, `precision`, `video_encoder`,
     `device_name`) in `progress.json` and `scouting_data.json` + VBallNetV4c SHA-256 contract.
  6. Isolated GCP TPU scaffolding (`Dockerfile.tpu`, `check_tpu_stack.py`, `launch_match_tpu.sh`)
     with zero modifications to `Dockerfile.base` or `Dockerfile.gcp`.
"""
from __future__ import annotations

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
import lucia_pipeline  # noqa: E402
from yolo_pipeline import TPUYoloPoseAdapter, compute_static_letterbox_hw  # noqa: E402


def _make_mini_video(path: Path, n_frames: int = 5, w: int = 640, h: int = 360) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h)
    )
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((h, w, 3), 25 + i * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


class _PoisonTorchXlaFinder(importlib.abc.MetaPathFinder):
    """Fails immediately if `torch_xla` is imported eagerly or without TPU hardware signals."""

    def find_spec(self, fullname, path, target=None):
        if fullname == "torch_xla" or fullname.startswith("torch_xla."):
            raise AssertionError(
                f"Forbidden import of {fullname!r} on a host without TPU hardware signals!"
            )
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  1. Auto-detection priority & lazy-import safety
# ═══════════════════════════════════════════════════════════════════════════════

def test_auto_detection_priority_cuda_over_tpu_and_cpu(monkeypatch):
    assert device_utils.RuntimeProfile is accelerator.RuntimeProfile
    assert device_utils.detect_runtime_profile is accelerator.detect_runtime_profile
    assert device_utils.sync_device is accelerator.sync_device
    accelerator._reset_gce_metadata_cache()

    # Fake torch_xla module available in sys.modules
    fake_xla = types.ModuleType("torch_xla")
    fake_xla.device = lambda: "xla:0"
    monkeypatch.setitem(sys.modules, "torch_xla", fake_xla)

    # A. CUDA wins even if PJRT_DEVICE=TPU and torch_xla are also present
    fake_torch_cuda = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda idx=0: "NVIDIA L4",
        ),
        device=lambda spec, *a: f"dev:{spec}",
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(accelerator, "_get_torch", lambda: fake_torch_cuda)
    prof_cuda = accelerator.detect_runtime_profile(
        "auto",
        yolo_half=True,
        yolo_trt=True,
        nvenc_available=True,
        trt_available=True,
        ort_cuda_available=True,
        env={"PJRT_DEVICE": "TPU", "TPU_ACCELERATOR_TYPE": "v6e-1"},
        probe_metadata=False,
    )
    assert prof_cuda.accelerator == "cuda"
    assert prof_cuda.tpu_runtime is None
    assert prof_cuda.precision == "fp16"
    assert prof_cuda.use_tensorrt is True
    assert prof_cuda.yolo_batch_size == 1
    assert prof_cuda.vballnet_backend == "ort_cuda"
    assert prof_cuda.video_encoder == "h264_nvenc"
    assert prof_cuda.device_name == "NVIDIA L4"

    # B. When CUDA is absent and native TorchTPU is available, TorchTPU wins over torch_xla
    fake_torch_tpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        tpu=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda idx=0: "Google TPU v6e-1",
        ),
        device=lambda spec, idx=None: f"{spec}:{idx}" if idx is not None else str(spec),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(accelerator, "_get_torch", lambda: fake_torch_tpu)
    prof_torchtpu = accelerator.detect_runtime_profile(
        "auto",
        tpu_batch_size=8,
        env={"PJRT_DEVICE": "TPU"},
        probe_metadata=False,
    )
    assert prof_torchtpu.accelerator == "tpu"
    assert prof_torchtpu.tpu_runtime == "torchtpu"
    assert prof_torchtpu.torch_device == "tpu:0"
    assert prof_torchtpu.precision == "bf16"
    assert prof_torchtpu.use_tensorrt is False
    assert prof_torchtpu.yolo_batch_size == 8
    assert prof_torchtpu.vballnet_backend == "ort_cpu_parallel"
    assert prof_torchtpu.video_encoder == "libx264"
    assert prof_torchtpu.device_name == "Google TPU v6e-1"

    # C. When TorchTPU is absent and TPU signal + torch_xla exist, torch_xla wins
    fake_torch_cpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        device=lambda spec: str(spec),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(accelerator, "_get_torch", lambda: fake_torch_cpu)
    prof_xla = accelerator.detect_runtime_profile(
        "auto",
        tpu_batch_size=16,
        env={"PJRT_DEVICE": "TPU", "TPU_ACCELERATOR_TYPE": "v5litepod-1"},
        probe_metadata=False,
    )
    assert prof_xla.accelerator == "tpu"
    assert prof_xla.tpu_runtime == "torch_xla"
    assert prof_xla.torch_device == "xla:0"
    assert prof_xla.precision == "bf16"
    assert prof_xla.use_tensorrt is False
    assert prof_xla.yolo_batch_size == 16
    assert prof_xla.vballnet_backend == "ort_cpu_parallel"
    assert prof_xla.video_encoder == "libx264"
    assert "v5litepod-1" in prof_xla.device_name

    # D. Legacy torch_xla without top-level `torch_xla.device()` falls back to `xm.xla_device()`
    fake_xla_legacy = types.ModuleType("torch_xla")
    fake_xla_core = types.ModuleType("torch_xla.core")
    fake_xm = types.ModuleType("torch_xla.core.xla_model")
    fake_xm.xla_device = lambda: "xla:0-xm"
    fake_xm.xla_device_hw = lambda dev: "TPU"
    fake_xla_core.xla_model = fake_xm
    fake_xla_legacy.core = fake_xla_core
    monkeypatch.setitem(sys.modules, "torch_xla", fake_xla_legacy)
    monkeypatch.setitem(sys.modules, "torch_xla.core", fake_xla_core)
    monkeypatch.setitem(sys.modules, "torch_xla.core.xla_model", fake_xm)
    monkeypatch.setattr(accelerator, "_find_tpu_device_nodes", lambda: ["/dev/accel0"])
    prof_xm = accelerator.detect_runtime_profile("auto", env={}, probe_metadata=False)
    assert prof_xm.accelerator == "tpu"
    assert prof_xm.tpu_runtime == "torch_xla"
    assert prof_xm.torch_device == "xla:0-xm"


def test_cpu_fallback_never_imports_torch_xla_without_tpu_signals(monkeypatch):
    fake_torch_cpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        device=lambda spec: str(spec),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(accelerator, "_get_torch", lambda: fake_torch_cpu)
    monkeypatch.setattr(accelerator, "_find_tpu_device_nodes", lambda: [])

    # 1. Poison meta_path finder ensures `import torch_xla` is NEVER even attempted on plain CPU
    monkeypatch.delitem(sys.modules, "torch_xla", raising=False)
    finder = _PoisonTorchXlaFinder()
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])

    prof_cpu = accelerator.detect_runtime_profile("auto", env={}, probe_metadata=False)
    assert prof_cpu.accelerator == "cpu"
    assert prof_cpu.tpu_runtime is None
    assert prof_cpu.precision == "fp32"
    assert prof_cpu.use_tensorrt is False
    assert prof_cpu.vballnet_backend == "ort_cpu"
    assert prof_cpu.video_encoder == "libx264"

    # 2. Generic `/dev/vfio/vfio` control node on Linux is NOT mistaken for a TPU device
    monkeypatch.setattr(
        accelerator.glob,
        "glob",
        lambda pattern: ["/dev/vfio/vfio"] if "vfio" in pattern else [],
    )
    assert accelerator._find_tpu_device_nodes() == []


# ═══════════════════════════════════════════════════════════════════════════════
#  2. Explicit overrides, actionable error messages, and sync_device
# ═══════════════════════════════════════════════════════════════════════════════

def test_explicit_overrides_env_precedence_and_sync_device(monkeypatch):
    sync_events = []

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda idx=0: "NVIDIA L4",
            synchronize=lambda *a: sync_events.append("cuda_sync"),
        ),
        device=lambda spec: str(spec),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(accelerator, "_get_torch", lambda: fake_torch)
    monkeypatch.setattr(accelerator, "_find_tpu_device_nodes", lambda: [])

    # 1. Explicit `--accelerator cpu` overrides CUDA and CLARA_ACCELERATOR=tpu
    prof_cpu = accelerator.detect_runtime_profile(
        "cpu", env={"CLARA_ACCELERATOR": "tpu"}, probe_metadata=False
    )
    assert prof_cpu.accelerator == "cpu"
    assert prof_cpu.precision == "fp32"
    assert prof_cpu.use_tensorrt is False
    accelerator.sync_device(prof_cpu)
    assert sync_events == []

    # 2. `CLARA_ACCELERATOR=tpu` overrides default `requested="auto"` even on a CUDA host
    fake_xla = types.ModuleType("torch_xla")
    fake_xla.device = lambda: "xla:0"
    fake_xla.sync = lambda: sync_events.append("xla_sync")
    monkeypatch.setitem(sys.modules, "torch_xla", fake_xla)

    prof_env_tpu = accelerator.detect_runtime_profile(
        "auto", env={"CLARA_ACCELERATOR": "tpu"}, probe_metadata=False
    )
    assert prof_env_tpu.accelerator == "tpu"
    assert prof_env_tpu.tpu_runtime == "torch_xla"
    accelerator.sync_device(prof_env_tpu)
    assert sync_events == ["xla_sync"]

    # 3. Forcing `--accelerator tpu` (or `CLARA_ACCELERATOR=tpu`) without TPU runtime fails clearly
    monkeypatch.setitem(sys.modules, "torch_xla", None)
    with pytest.raises(RuntimeError, match=r"(?i)tpu.*torch_xla"):
        accelerator.detect_runtime_profile("tpu", env={}, probe_metadata=False)
    with pytest.raises(RuntimeError, match=r"(?i)tpu.*torch_xla"):
        accelerator.detect_runtime_profile(
            "auto", env={"CLARA_ACCELERATOR": "tpu"}, probe_metadata=False
        )

    # 4. CUDA sync_device barrier
    prof_cuda = accelerator.detect_runtime_profile(
        "cuda", nvenc_available=True, trt_available=True, ort_cuda_available=True
    )
    accelerator.sync_device(prof_cuda)
    assert sync_events[-1] == "cuda_sync"


# ═══════════════════════════════════════════════════════════════════════════════
#  3. Static-shape batch padding & unpadding in TPUYoloPoseAdapter
# ═══════════════════════════════════════════════════════════════════════════════

class _FakeYoloPoseModule(torch.nn.Module):
    """End-to-end YOLO26-pose stub operating on real PyTorch `bfloat16`/`float32` tensors.

    Emits 1 high-confidence person box + 17 COCO keypoints for non-zero frames, AND
    intentionally injects a 0.99-confidence phantom detection in zero-padded tail slots
    to prove `TPUYoloPoseAdapter` slices padded predictions out before NMS/ByteTrack.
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
        bsz, _, h_net, w_net = x.shape
        # Output shape for end2end YOLO26-pose: [B, 300, 57] (4 xyxy + 1 conf + 1 cls + 51 kpts)
        out = torch.zeros((bsz, 300, 57), dtype=x.dtype, device=x.device)
        frame_means = x.float().mean(dim=(1, 2, 3))

        for b in range(bsz):
            if float(frame_means[b].item()) > 1e-4:
                # Real valid frame: encode frame brightness subtly in x1 so each frame is verifiable
                shift = float(round(float(frame_means[b].item()) * 40.0, 2))
                x1, y1, x2, y2 = 180.0 + shift, 90.0, 240.0 + shift, 240.0
                out[b, 0, :6] = torch.tensor([x1, y1, x2, y2, 0.93, 0.0], dtype=x.dtype)
                for k in range(17):
                    out[b, 0, 6 + 3 * k:6 + 3 * k + 3] = torch.tensor(
                        [195.0 + shift + k, 100.0 + k * 7.0, 0.91], dtype=x.dtype
                    )
            else:
                # Zero-padded slot: phantom detection that MUST be discarded by unpadding
                out[b, 0, :6] = torch.tensor([10.0, 10.0, 120.0, 280.0, 0.99, 0.0], dtype=x.dtype)
        # Return tuple `(y, aux_dict)` like Ultralytics Pose.forward(export=False)
        return (out, {"one2one": out})


def test_tpu_yolo_pose_adapter_static_shape_padding_and_unpadding():
    assert compute_static_letterbox_hw((1080, 1920), 1280, stride=32) == (736, 1280)
    assert compute_static_letterbox_hw((360, 640), 640, stride=32) == (384, 640)

    raw_net = _FakeYoloPoseModule()

    class _FakeYoloContainer:
        def __init__(self, weights_path):
            self.task = "pose"
            self.names = {0: "person"}
            self.model = raw_net

    tpu_profile = accelerator.RuntimeProfile(
        accelerator="tpu",
        tpu_runtime="torchtpu",
        torch_device=torch.device("cpu"),  # CPU executes real bfloat16 tensors in CI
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

    # 1. Warmup compiles static graph ONCE with [8, 3, 384, 640] bf16 without advancing forward_calls
    assert adapter.warmup((360, 640, 3)) is True
    assert adapter.static_hw == (384, 640)
    assert adapter.forward_calls == 0
    assert raw_net.recorded_shapes == [(8, 3, 384, 640)]
    assert raw_net.recorded_dtypes == [torch.bfloat16]

    # 2. Tail batch of 3 frames with B=8 -> executes forward with EXACT [8, 3, 384, 640]
    # and returns EXACTLY 3 frame outputs with matching orig_img references & COCO-17 pose
    tail_3 = [
        np.full((360, 640, 3), 50 + i * 30, dtype=np.uint8)
        for i in range(3)
    ]
    res_3 = adapter.track_batch(tail_3, conf=0.25)
    assert len(res_3) == 3
    assert adapter.forward_calls == 1
    assert raw_net.recorded_shapes[-1] == (8, 3, 384, 640)
    assert raw_net.recorded_dtypes[-1] == torch.bfloat16

    for i, r in enumerate(res_3):
        assert r.orig_img is tail_3[i]
        assert r.boxes is not None and len(r.boxes) == 1
        assert r.boxes.id is not None
        assert int(r.boxes.id.item()) == 1  # Continuous ByteTrack ID across frames!
        assert r.keypoints is not None
        assert tuple(r.keypoints.xy.shape) == (1, 17, 2)
        assert tuple(r.keypoints.conf.shape) == (1, 17)
        # Ensure phantom padded box [10, 10, 120, 280] never leaked
        assert float(r.boxes.xyxy[0, 0].item()) > 140.0

    # 3. Multi-chunk call of 11 frames (8 + 3) keeps every forward strictly [8, 3, 384, 640]
    frames_11 = [
        np.full((360, 640, 3), 60 + (i % 5) * 15, dtype=np.uint8)
        for i in range(11)
    ]
    res_11 = adapter.track_batch(frames_11, conf=0.25)
    assert len(res_11) == 11
    assert adapter.forward_calls == 3  # 1 earlier + 2 chunks (8 + 3)
    assert all(shape == (8, 3, 384, 640) for shape in raw_net.recorded_shapes)
    assert all(dt == torch.bfloat16 for dt in raw_net.recorded_dtypes)
    for i, r in enumerate(res_11):
        assert r.orig_img is frames_11[i]


# ═══════════════════════════════════════════════════════════════════════════════
#  4. Automatic disabling of TRT/FP16/NVENC on TPU while preserving CUDA defaults
# ═══════════════════════════════════════════════════════════════════════════════

def test_tpu_disables_trt_fp16_nvenc_in_lucia_and_detections_adapter(tmp_path, monkeypatch):
    video = _make_mini_video(tmp_path / "clip.mp4", n_frames=3, w=640, h=360)

    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", lambda vp, **kw: {
        "processed_path": Path(vp),
        "imgsz": 1280,
        "was_processed": False,
        "original_info": {"width": 1920, "height": 1080, "duration": 5.0, "fps": 30.0},
    })

    # Verify CLI parsing in both clara.py and lucia_pipeline.py
    lucia_parser = lucia_pipeline._build_argparser()
    parsed = lucia_parser.parse_args([
        str(video), "--accelerator", "tpu", "--tpu-batch-size", "16", "--tpu-fp32"
    ])
    assert parsed.accelerator == "tpu"
    assert parsed.tpu_batch_size == 16
    assert parsed.tpu_fp32 is True

    # A. TPU scouting auto-promotes yolo26x-pose while disabling yolo_half & yolo_trt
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

    def _capture_tpu_run(*a, **kw):
        captured_tpu.update(kw)
        (out_tpu / "scouting_data.json").write_text(
            json.dumps({"calibrated": False, "tracks": []}), encoding="utf-8"
        )

    monkeypatch.setattr(clara, "run", _capture_tpu_run)
    lucia_pipeline.ingest_match(
        video_path=video,
        output_dir=str(out_tpu),
        mode="scouting",
        ball_detector="vballnet",
        vballnet_model="VballNetV4c.onnx",
        yolo_half=True,
        yolo_trt=True,
        accelerator="tpu",
        tpu_batch_size=8,
    )
    assert captured_tpu["pose_mode"] == "yolo"
    assert captured_tpu["person_model_path"] == "yolo26x-pose.pt"
    assert captured_tpu["yolo_half"] is False
    assert captured_tpu["yolo_trt"] is False
    assert captured_tpu["accelerator"] == "tpu"
    assert captured_tpu["tpu_batch_size"] == 8

    # B. CUDA scouting preserves yolo_half=True and yolo_trt=True
    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__version__ = "10.16.1.11"
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(lucia_pipeline.device_utils, "pick_torch_device", lambda: "cuda")

    captured_cuda = {}
    out_cuda = tmp_path / "out_lucia_cuda"
    out_cuda.mkdir()

    def _capture_cuda_run(*a, **kw):
        captured_cuda.update(kw)
        (out_cuda / "scouting_data.json").write_text(
            json.dumps({"calibrated": False, "tracks": []}), encoding="utf-8"
        )

    monkeypatch.setattr(clara, "run", _capture_cuda_run)
    lucia_pipeline.ingest_match(
        video_path=video,
        output_dir=str(out_cuda),
        mode="scouting",
        ball_detector="vballnet",
        vballnet_model="VballNetV4c.onnx",
    )
    assert captured_cuda["pose_mode"] == "yolo"
    assert captured_cuda["yolo_half"] is True
    assert captured_cuda["yolo_trt"] is True

    # C. detections_adapter with video_encoder="libx264" skips NVENC and pipes to libx264 -preset veryfast
    monkeypatch.setattr(
        detections_adapter,
        "_probe_nvenc_available",
        lambda *a, **kw: pytest.fail("NVENC must NOT be probed when video_encoder='libx264'"),
    )
    monkeypatch.setattr(
        detections_adapter, "_probe_libx264_available", lambda ffmpeg_bin=None: (True, "/usr/bin/ffmpeg")
    )

    popen_cmds = []

    class _FakeStdin:
        def write(self, data):
            return len(data)

        def close(self):
            pass

    class _FakePopen:
        def __init__(self, cmd, stdin=None, stdout=None, stderr=None):
            popen_cmds.append(list(cmd))
            self.stdin = _FakeStdin()
            self.returncode = 0

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(detections_adapter.subprocess, "Popen", _FakePopen)
    out_mp4 = tmp_path / "annotated_tpu.mp4"
    ret = detections_adapter.annotate_video(
        video,
        {1: [{"frame": 0, "bbox": [100, 80, 160, 240]}]},
        [],
        out_mp4,
        video_encoder="libx264",
    )
    assert ret == str(out_mp4)
    assert len(popen_cmds) == 1
    assert "libx264" in popen_cmds[0]
    assert "veryfast" in popen_cmds[0]
    assert "h264_nvenc" not in popen_cmds[0]


# ═══════════════════════════════════════════════════════════════════════════════
#  5. End-to-end telemetry in progress.json & scouting_data.json + V4c contract
# ═══════════════════════════════════════════════════════════════════════════════

def test_end_to_end_tpu_pipeline_telemetry_and_v4c_contract(tmp_path, monkeypatch):
    # 5 frames with tpu_batch_size=4 exercises 1 full batch (4) + 1 padded tail batch (1)
    video = _make_mini_video(tmp_path / "match5.mp4", n_frames=5, w=640, h=360)
    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"fake-yolo26x-pose-weights")
    vball_onnx = tmp_path / ball_vballnet.PINNED_VBALLNET_V4C_FILENAME
    vball_onnx.write_bytes(b"fake-v4c-weights")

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

    ort_backends_seen = []

    def _fake_make_ort_session(model_path, prefer=None, sess_options=None, *, vballnet_backend=None):
        ort_backends_seen.append(vballnet_backend)
        out = np.zeros((1, 18, 288, 512), dtype=np.float32)
        out[0, 4, 144, 256] = 0.88   # central prob slot 4
        out[0, 13, 144, 256] = 0.02  # central V4c radius slot 13
        return types.SimpleNamespace(
            get_providers=lambda: ["CPUExecutionProvider"],
            get_inputs=lambda: [
                types.SimpleNamespace(name="input", shape=[1, 9, 288, 512], type="tensor(float)")
            ],
            get_outputs=lambda: [
                types.SimpleNamespace(name="output", shape=[1, 18, 288, 512], type="tensor(float)")
            ],
            run=lambda _, feed: [out],
        )

    monkeypatch.setattr(clara, "YOLO", _FakeYoloContainer)
    monkeypatch.setattr(clara.device_utils, "detect_runtime_profile", lambda *a, **kw: tpu_profile)
    monkeypatch.setattr(ball_vballnet.device_utils, "make_ort_session", _fake_make_ort_session)
    # Pin V4c SHA-256 so real inspect_vballnet_model verifies v4c_seq9_prob9_radius9 contract!
    orig_hash = clara._hash_file_sha256_and_size

    def _patched_hash(p):
        if Path(str(p)).name == ball_vballnet.PINNED_VBALLNET_V4C_FILENAME:
            return (ball_vballnet.PINNED_VBALLNET_V4C_SHA256, ball_vballnet.PINNED_VBALLNET_V4C_BYTES)
        return orig_hash(p)

    monkeypatch.setattr(clara, "_hash_file_sha256_and_size", _patched_hash)
    monkeypatch.setattr(accelerator, "sync_device", lambda prof: None)
    monkeypatch.setenv("CLARA_GIT_SHA", "deadbeef1234")

    out_dir = tmp_path / "out_tpu_e2e"
    buf = io.StringIO()
    with redirect_stdout(buf):
        metrics = clara.run(
            str(video),
            None,
            output_dir=str(out_dir),
            stride=1,
            min_track_samples=2,
            person_model_path=str(pose_pt),
            person_imgsz=640,
            pose_mode="yolo",
            ball_detector="vballnet",
            vballnet_model=str(vball_onnx),
            vballnet_cache=False,
            allow_uncalibrated=True,
            annotate=False,
            save_diagnostic=False,
            # Pass CUDA flags intentionally: TPU must disable them without spurious warnings
            yolo_half=True,
            yolo_trt=True,
            accelerator="tpu",
            tpu_batch_size=4,
            tpu_compile=False,
        )

    stdout_txt = buf.getvalue()
    assert "--yolo-half ignorado" not in stdout_txt
    assert "--yolo-trt ignorado" not in stdout_txt
    assert "[TPU YOLO]" in stdout_txt
    assert ort_backends_seen == ["ort_cpu_parallel"]

    # Static shape [4, 3, 384, 640] across warmup + full batch (4) + padded tail batch (1)
    assert len(raw_net.recorded_shapes) == 3
    assert all(s == (4, 3, 384, 640) for s in raw_net.recorded_shapes)

    # VBallNetV4c contract & providers intact
    assert metrics["vballnet"]["contract"] == "v4c_seq9_prob9_radius9"
    assert metrics["vballnet"]["contract_verified_by"] == "pinned_v4c_sha256"
    assert metrics["vballnet"]["providers"] == ["CPUExecutionProvider"]
    assert isinstance(metrics["vballnet"]["raw_sha256"], str)

    # Additive telemetry in scouting_data.json & progress.json
    scouting_disk = json.loads((out_dir / "scouting_data.json").read_text(encoding="utf-8"))
    progress_disk = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))

    for doc in (metrics, scouting_disk, progress_disk):
        assert doc["accelerator"] == "tpu"
        assert doc["tpu_runtime"] == "torch_xla"
        assert doc["precision"] == "bf16"
        assert doc["video_encoder"] == "libx264"
        assert doc["device_name"] == "Cloud TPU (v6e-1)"

    # Existing keys remain untouched
    assert progress_disk["yolo_trt"] is False
    assert progress_disk["yolo_fp16"] is False
    assert progress_disk["yolo_group_size"] == 4
    assert progress_disk["vballnet_providers"] == ["CPUExecutionProvider"]
    assert progress_disk["timing"]["calls"]["yolo_track"] == 2
    assert "pose_cpu" in progress_disk["timing_ms_per_frame"]
    assert len(metrics["tracks"]) == 1
    assert metrics["tracks"][0]["samples"] == 5


# ═══════════════════════════════════════════════════════════════════════════════
#  6. Isolated GCP TPU deployment scaffolding & check_tpu_stack verification
# ═══════════════════════════════════════════════════════════════════════════════

def test_gcp_tpu_scaffolding_and_live_stack_check(monkeypatch):
    from scripts.gcp import check_tpu_stack

    dockerfile_tpu = (ROOT / "scripts" / "gcp" / "Dockerfile.tpu").read_text(encoding="utf-8")
    launch_tpu = (ROOT / "scripts" / "gcp" / "launch_match_tpu.sh").read_text(encoding="utf-8")
    tpu_doc = (ROOT / "scripts" / "gcp" / "TPU.md").read_text(encoding="utf-8")

    assert "torch_xla[tpu]" in dockerfile_tpu
    assert "onnxruntime" in dockerfile_tpu
    assert "ffmpeg" in dockerfile_tpu
    assert "yolo26x-pose.pt" in dockerfile_tpu
    assert "yolo26x-cls.pt" in dockerfile_tpu
    assert "check_tpu_stack.py --build-only" in dockerfile_tpu

    assert "gcloud" in launch_tpu and "compute tpus tpu-vm create" in launch_tpu
    assert "TPU_TYPE" in launch_tpu and "TPU_ZONE" in launch_tpu and "BUCKET" in launch_tpu
    assert "--accelerator auto" in launch_tpu
    assert "CLARA_XLA_CACHE_DIR" in launch_tpu and "sync_xla_cache_to_gcs" in launch_tpu
    assert "v6e-1" in launch_tpu and "v5litepod-1" in tpu_doc

    # Verify check_tpu_live_runtime() runs static bf16 matmul + sync + ORT + libx264 check
    fake_prof = accelerator.RuntimeProfile(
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
    synced = []
    monkeypatch.setattr(accelerator, "detect_runtime_profile", lambda req="tpu": fake_prof)
    monkeypatch.setattr(accelerator, "sync_device", lambda prof: synced.append(prof.accelerator))
    monkeypatch.setattr(
        detections_adapter, "_probe_libx264_available", lambda ffmpeg_bin=None: (True, "/usr/bin/ffmpeg")
    )

    report = check_tpu_stack.check_tpu_live_runtime()
    assert report["mode"] == "live_tpu"
    assert report["profile"]["accelerator"] == "tpu"
    assert "CPUExecutionProvider" in report["ort_providers"]
    assert report["matmul_max_err"] == 0.0
    assert synced == ["tpu"]


# ═══════════════════════════════════════════════════════════════════════════════
#  7. Deep OC-SORT on TPU + Persistent XLA Compilation Cache
# ═══════════════════════════════════════════════════════════════════════════════

def test_tpu_deepocsort_reid_verification_and_persistent_xla_cache(tmp_path, monkeypatch):
    import player_tracking
    from ultralytics.trackers import deep_oc_sort

    # 1. Persistent XLA compilation cache configures XLA_PERSISTENT_CACHE_PATH idempotently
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
    resolved_cache = accelerator.configure_tpu_persistent_cache(tpu_profile, xla_cache)
    assert resolved_cache == str(xla_cache.resolve())
    assert xla_cache.is_dir()
    assert accelerator.os.environ["XLA_PERSISTENT_CACHE_PATH"] == str(xla_cache.resolve())
    # Second call in same process is idempotent (never calls initialize_cache twice)
    assert accelerator.configure_tpu_persistent_cache(tpu_profile, xla_cache) == resolved_cache
    assert init_calls == [(str(xla_cache.resolve()), False)]

    # 2. Deep OC-SORT + DeepOCSortCheck works natively on TPUYoloPoseAdapter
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
    for i, r in enumerate(res):
        assert r.orig_img is frames_3[i]
        assert r.boxes.id is not None
        assert tuple(r.keypoints.xy.shape) == (1, 17, 2)

