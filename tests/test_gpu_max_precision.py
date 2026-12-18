"""Tests del perfil GPU máxima precisión / stride=1 @ 60fps (GCP L4)."""
import io
import sys
import time
import types
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ball_tracker as bt  # noqa: E402
import device_utils  # noqa: E402
import lucia_pipeline  # noqa: E402


# ── 1. Ball Kalman tracker: 0.5 s occlusion window at 60 fps ─────────────────

def test_ball_tracker_60fps_scales_max_missed_to_half_second():
    opt30 = bt.BallTrajectoryOptimizer(fps=30)
    opt60 = bt.BallTrajectoryOptimizer(fps=60)
    assert opt30.tracker.max_missed == 15
    assert opt60.tracker.max_missed == 30

    # Gap de 25 frames @ 60fps (0.42s < 0.5s) debe interpolarse completo
    dets = [
        {"frame": 0, "img_x": 100.0, "img_y": 100.0},
        {"frame": 25, "img_x": 200.0, "img_y": 150.0},
    ]
    smoothed = bt.filter_ball_detections(dets, fps=60)
    assert len(smoothed) == 26
    assert smoothed[24]["is_interpolated"] is True

    # Gap de 40 frames @ 60fps corta tras 30 frames perdidos
    dets_long = [
        {"frame": 0, "img_x": 100.0, "img_y": 100.0},
        {"frame": 40, "img_x": 300.0, "img_y": 300.0},
    ]
    smoothed_long = bt.filter_ball_detections(dets_long, fps=60)
    frames = [s["frame"] for s in smoothed_long]
    assert 30 in frames
    assert 31 not in frames
    assert 40 in frames


# ── 2. device_utils: silent ORT CUDA drop warning & describe() ───────────────

def test_make_ort_session_warns_on_silent_gpu_ep_drop(monkeypatch):
    preload_called = []

    class _SilentDropSession:
        def __init__(self, path, sess_options=None, providers=None, provider_options=None):
            self._requested = providers

        def get_providers(self):
            return ["CPUExecutionProvider"]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    fake_ort.preload_dlls = lambda: preload_called.append(True)
    fake_ort.InferenceSession = _SilentDropSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    buf = io.StringIO()
    with redirect_stdout(buf):
        sess = device_utils.make_ort_session("dummy.onnx")
    assert preload_called == [True]
    assert sess.get_providers() == ["CPUExecutionProvider"]
    assert "descartado en silencio" in buf.getvalue()


def test_describe_labels_nvidia_cuda_and_warns_when_ort_missing_cuda(monkeypatch):
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    fake_torch.version = types.SimpleNamespace(hip=None)

    fake_ort_gpu = types.ModuleType("onnxruntime")
    fake_ort_gpu.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]

    fake_ort_cpu = types.ModuleType("onnxruntime")
    fake_ort_cpu.get_available_providers = lambda: ["CPUExecutionProvider"]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(device_utils, "detect_gpus",
                        lambda: [{"vendor": "nvidia", "name": "NVIDIA L4", "kind": "dgpu"}])
    monkeypatch.setattr(device_utils, "detect_cpu",
                        lambda: {"vendor": "intel", "brand": "Intel Xeon"})

    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort_gpu)
    text_ok = device_utils.describe("cuda")
    assert "GPU discreta NVIDIA (CUDA)" in text_ok
    assert "CUDAExecutionProvider" in text_ok
    assert "device=cuda" in text_ok

    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort_cpu)
    text_warn = device_utils.describe("cuda")
    assert "ONNX Runtime NO tiene CUDAExecutionProvider" in text_warn


# ── 3. pose_rtmlib: mode selection, .onnx cache resolution & dynamic batching ─

def test_pose_rtmlib_mode_onnx_cache_and_dynamic_batch(tmp_path, monkeypatch):
    import pose_rtmlib as pr

    # 3a. Sin caché local: performance apunta a rtmpose-x 384x288 URL
    monkeypatch.setattr(pr, "_ROOT", tmp_path)
    url_perf = pr._resolve_pose_model("body", "performance")
    assert "rtmpose-x" in url_perf and "384x288" in url_perf
    assert pr._POSE_MODELS["body"]["performance"]["input_size"] == (288, 384)

    # 3b. Un .zip local NO debe pasarse a RTMPose (evita crash protobuf en rtmlib)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "rtmpose-x_body7.zip").write_bytes(b"zip")
    assert pr._resolve_pose_model("body", "performance").startswith("http")

    # 3c. Un .onnx extraído en models/ SÍ se resuelve directo
    cached_onnx = tmp_path / "models" / "rtmpose-x_body7.onnx"
    cached_onnx.write_bytes(b"onnx")
    assert pr._resolve_pose_model("body", "performance") == str(cached_onnx)

    # 3d. Dynamic batching: 3 bboxes -> 1 sola llamada session.run con shape (3, 3, 384, 288)
    run_shapes = []

    class _FakeInput:
        name = "input"
        shape = ["batch", 3, 384, 288]

    class _FakeOutput:
        def __init__(self, name):
            self.name = name

    class _FakeSession:
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_inputs(self):
            return [_FakeInput()]

        def get_outputs(self):
            return [_FakeOutput("simcc_x"), _FakeOutput("simcc_y")]

        def run(self, out_names, feed):
            x = feed["input"]
            run_shapes.append(x.shape)
            n = x.shape[0]
            return [np.ones((n, 17, 576), dtype=np.float32),
                    np.ones((n, 17, 768), dtype=np.float32)]

    class _FakeRTMPose:
        init_calls = []

        def __init__(self, onnx_model, model_input_size, backend, device):
            self.init_calls.append((onnx_model, model_input_size, backend, device))
            if device == "cuda" and len(self.init_calls) == 1:
                raise RuntimeError("simulated CUDA init error")
            self.model_input_size = model_input_size
            self.session = _FakeSession()

        def preprocess(self, img, bbox):
            w, h = self.model_input_size
            return np.zeros((h, w, 3), dtype=np.float32), np.array([100.0, 100.0]), np.array([50.0, 80.0])

        def postprocess(self, outputs, center, scale):
            return np.zeros((1, 17, 2), dtype=np.float32), np.full((1, 17), 0.9, dtype=np.float32)

        def __call__(self, img, bboxes):
            n = len(bboxes)
            return np.zeros((n, 17, 2), dtype=np.float32), np.full((n, 17), 0.9, dtype=np.float32)

    monkeypatch.setattr(pr, "RTMPose", _FakeRTMPose)

    # First init simulates CUDA failure -> fallback to CPU cleanly
    est = pr.PoseEstimator(mode="performance", device="cuda", backend="onnxruntime")
    assert est.device == "cpu"
    assert est.input_size == (288, 384)
    assert est._dynamic_batch is True
    assert len(_FakeRTMPose.init_calls) == 2
    assert _FakeRTMPose.init_calls[0][1] == (288, 384)

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    bboxes = [[10, 20, 60, 150], [100, 30, 160, 180], [200, 40, 260, 190]]
    res = est.estimate_batch(frame, bboxes)
    assert len(res) == 3
    assert run_shapes == [(3, 3, 384, 288)]


# ── 4. clara: time-normalized reliability, O(N) save_pose_sample, --no-annotate ─

def _import_clara_safe(monkeypatch):
    if "clara" in sys.modules and not hasattr(sys.modules["clara"], "_track_reliability"):
        monkeypatch.delitem(sys.modules, "clara", raising=False)
    try:
        import clara
        return clara
    except OSError:
        fake_ultra = types.ModuleType("ultralytics")
        fake_ultra.__version__ = "8.4.0-test"
        fake_ultra.YOLO = object
        monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
        monkeypatch.delitem(sys.modules, "clara", raising=False)
        import clara
        return clara


def test_track_reliability_normalized_for_60fps_stride1(monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    # Histórico 30fps stride=5 (6 samples/s): 50 samples = 8.17s -> alta; 25 = 4.0s -> media
    assert clara._track_reliability(50, 245 / 30.0, fps=30.0, stride=5) == "alta"
    assert clara._track_reliability(25, 120 / 30.0, fps=30.0, stride=5) == "media"
    assert clara._track_reliability(15, 70 / 30.0, fps=30.0, stride=5) == "baja"

    # 60fps stride=1 (60 samples/s): 60 samples (1.0s) NO debe inflarse a 'alta'
    assert clara._track_reliability(60, 59 / 60.0, fps=60.0, stride=1) == "baja"
    assert clara._track_reliability(240, 239 / 60.0, fps=60.0, stride=1) == "media"
    assert clara._track_reliability(480, 479 / 60.0, fps=60.0, stride=1) == "alta"


def test_save_pose_sample_linear_time_on_large_tracks(tmp_path, monkeypatch):
    clara = _import_clara_safe(monkeypatch)

    # Video sintético de 15 frames
    video = tmp_path / "mini.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    for _ in range(15):
        w.write(np.zeros((120, 160, 3), dtype=np.uint8))
    w.release()

    # 4 tracks x 5,000 samples = 20,000 samples (antes O(N^2) tardaría minutos si best_count < 6)
    dummy_pose = {"kp": [[10, 10]] * 17, "sc": [0.9] * 17, "avg": 0.9}
    tracks = {
        tid: [{"frame": f % 10, "pose": dummy_pose} for f in range(5000)]
        for tid in range(4)
    }
    # Frame 12 tiene 5 tracks (máximo único)
    tracks[99] = [{"frame": 12, "pose": dummy_pose}]
    for tid in range(4):
        tracks[tid].append({"frame": 12, "pose": dummy_pose})

    fake_pose = types.ModuleType("pose_rtmlib")
    drawn_calls = []
    fake_pose.draw_pose = lambda frame, kp, sc: (drawn_calls.append(1) or frame)
    monkeypatch.setitem(sys.modules, "pose_rtmlib", fake_pose)

    out_png = tmp_path / "pose_sample.png"
    t0 = time.perf_counter()
    clara.save_pose_sample(str(video), tracks, out_png)
    dt = time.perf_counter() - t0
    assert out_png.exists()
    assert dt < 2.0, f"save_pose_sample demasiado lento ({dt:.2f}s) — posible regresión O(N^2)"


# ── 5. lucia_pipeline CLI flags: --pose-mode, --min-track-samples, --no-annotate ─

def test_lucia_pipeline_forwards_max_precision_flags(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    parser = lucia_pipeline._build_argparser()
    args = parser.parse_args([
        str(video),
        "--mode", "scouting",
        "--stride", "1",
        "--imgsz", "1280",
        "--pose", "rtmlib",
        "--pose-mode", "performance",
        "--min-track-samples", "60",
        "--no-annotate",
        "--person-model", "yolo26x.pt",
        "--ball-detector", "vballnet",
        "--vballnet-model", "VballNet.onnx",
    ])
    assert args.stride == 1
    assert args.imgsz_override == 1280
    assert args.pose_mode == "performance"
    assert args.min_track_samples == 60
    assert args.no_annotate is True

    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", lambda vp, skip_preprocess=False: {
        "processed_path": Path(vp),
        "imgsz": 640,
        "was_processed": False,
        "original_info": {"width": 1920, "height": 1080, "duration": 60.0},
    })
    captured = {}

    def fake_clara_run(*a, **kw):
        captured["args"] = a
        captured["kwargs"] = kw
        (out_dir / "scouting_data.json").write_text('{"calibrated": false, "tracks": []}', encoding="utf-8")

    fake_clara_mod = types.ModuleType("clara")
    fake_clara_mod.run = fake_clara_run
    monkeypatch.setitem(sys.modules, "clara", fake_clara_mod)

    lucia_pipeline.ingest_match(
        video_path=video,
        calibration_path=None,
        output_dir=str(out_dir),
        stride=args.stride,
        imgsz_override=args.imgsz_override,
        person_model_path=args.person_model,
        ball_detector=args.ball_detector,
        vballnet_model=args.vballnet_model,
        pose_mode=args.pose,
        pose_quality=args.pose_mode,
        min_track_samples=args.min_track_samples,
        annotate=not args.no_annotate,
        mode=args.mode,
    )

    assert captured["args"][3] == 1  # stride
    assert captured["kwargs"]["person_imgsz"] == 1280
    assert captured["kwargs"]["pose_quality"] == "performance"
    assert captured["kwargs"]["min_track_samples"] == 60
    assert captured["kwargs"]["annotate"] is False
    assert captured["kwargs"]["allow_uncalibrated"] is True
