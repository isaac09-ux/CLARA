"""Tests del perfil GPU máxima precisión / stride=1 @ 60fps (GCP L4)."""
import io
import os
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


# ── 6. ORT CUDA non-spinning SessionOptions, thread hygiene, --yolo-half & timing ─

def test_make_ort_session_configures_non_spinning_cuda_session_options(monkeypatch):
    created_sessions = []

    class _FakeSessionOptions:
        def __init__(self):
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.execution_mode = None
            self.config_entries = {}

        def add_session_config_entry(self, key, val):
            self.config_entries[key] = val

    class _FakeInferenceSession:
        def __init__(self, path, sess_options=None, providers=None, provider_options=None):
            self.path = path
            self.sess_options = sess_options
            self._providers = list(providers or [])
            created_sessions.append(self)

        def get_providers(self):
            return self._providers

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    fake_ort.SessionOptions = _FakeSessionOptions
    fake_ort.ExecutionMode = types.SimpleNamespace(ORT_SEQUENTIAL="ORT_SEQUENTIAL")
    fake_ort.InferenceSession = _FakeInferenceSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    sess = device_utils.make_ort_session("vballnet.onnx")
    so = sess.sess_options
    assert so is not None
    assert so.intra_op_num_threads == 2
    assert so.inter_op_num_threads == 1
    assert so.execution_mode == "ORT_SEQUENTIAL"
    assert so.config_entries == {
        "session.intra_op.allow_spinning": "0",
        "session.inter_op.allow_spinning": "0",
    }


def test_pose_rtmlib_replaces_cuda_session_with_non_spinning_make_ort_session(tmp_path, monkeypatch):
    fake_rtmlib = types.ModuleType("rtmlib")

    class _DefaultSpinningSession:
        def get_providers(self):
            return ["CUDAExecutionProvider"]

    onnx_file = tmp_path / "end2end.onnx"
    onnx_file.write_bytes(b"fake-onnx")

    class _FakeRTMPose:
        def __init__(self, onnx_model, model_input_size, backend, device):
            self.onnx_model = str(onnx_file)
            self.model_input_size = model_input_size
            self.session = _DefaultSpinningSession()

    fake_rtmlib.RTMPose = _FakeRTMPose
    monkeypatch.setitem(sys.modules, "rtmlib", fake_rtmlib)
    monkeypatch.delitem(sys.modules, "pose_rtmlib", raising=False)
    import pose_rtmlib as pr

    class _NonSpinSession:
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_inputs(self):
            return [types.SimpleNamespace(name="input", shape=["batch", 3, 384, 288])]

    replaced_calls = []

    def _fake_make_ort(path, prefer=None, sess_options=None):
        replaced_calls.append((str(path), prefer))
        return _NonSpinSession()

    monkeypatch.setattr(device_utils, "make_ort_session", _fake_make_ort)

    est = pr.PoseEstimator(mode="performance", device="cuda", backend="onnxruntime")
    assert replaced_calls == [(str(onnx_file), "cuda")]
    assert isinstance(est.pose_model.session, _NonSpinSession)
    assert est._dynamic_batch is True


def test_cuda_thread_hygiene_env_caps_and_dockerfile(monkeypatch):
    clara = _import_clara_safe(monkeypatch)

    root = Path(__file__).resolve().parents[1]
    dockerfile_base = (root / "Dockerfile.base").read_text(encoding="utf-8")
    dockerfile_gcp = (root / "Dockerfile.gcp").read_text(encoding="utf-8")
    for expected_env in (
        "OMP_NUM_THREADS=4",
        "OMP_WAIT_POLICY=PASSIVE",
        "OPENBLAS_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
    ):
        assert expected_env in dockerfile_base
    assert "clara:base-cu13" in dockerfile_gcp
    assert "FROM ${BASE_IMAGE}" in dockerfile_gcp

    for k in ("CLARA_CPU_THREADS", "OMP_NUM_THREADS", "OMP_WAIT_POLICY",
              "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(device_utils, "torch_accelerators", lambda: ["cuda"])
    device_utils.setup_runtime_env()
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert os.environ["OMP_WAIT_POLICY"] == "PASSIVE"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert os.environ["MKL_NUM_THREADS"] == "1"

    cv_threads, torch_threads = [], []
    fake_cv2 = types.SimpleNamespace(setNumThreads=lambda n: cv_threads.append(n))
    fake_torch = types.SimpleNamespace(set_num_threads=lambda n: torch_threads.append(n))

    assert clara._apply_cuda_thread_caps("cpu", cv2_mod=fake_cv2, torch_mod=fake_torch) is False
    assert cv_threads == [] and torch_threads == []

    assert clara._apply_cuda_thread_caps("cuda", cv2_mod=fake_cv2, torch_mod=fake_torch) is True
    assert cv_threads == [2]
    assert torch_threads == [4]


def test_yolo_half_and_stage_timing_breakdown_end_to_end(tmp_path, monkeypatch):
    import json
    import cv2

    clara = _import_clara_safe(monkeypatch)

    # Verificar forwarding en lucia_pipeline
    parser = lucia_pipeline._build_argparser()
    parsed = parser.parse_args([str(tmp_path / "x.mp4"), "--mode", "scouting", "--yolo-half"])
    assert parsed.yolo_half is True

    # Crear clip sintético corto (4 frames) y checkpoints dummy
    video = tmp_path / "mini.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 360))
    for _ in range(4):
        writer.write(np.zeros((360, 640, 3), dtype=np.uint8))
    writer.release()

    yolo_pt = tmp_path / "yolo26x.pt"
    yolo_pt.write_bytes(b"fake-yolo26x")
    vball_onnx = tmp_path / "VballNet.onnx"
    vball_onnx.write_bytes(b"fake-vball")

    class _T:
        def __init__(self, arr):
            self._a = np.asarray(arr)
        def int(self):
            return _T(self._a.astype(int))
        def cpu(self):
            return self
        def numpy(self):
            return self._a
        def tolist(self):
            return self._a.tolist()

    class _Boxes:
        cls = _T([0])
        xyxy = _T([[200.0, 100.0, 250.0, 260.0]])
        conf = _T([0.92])
        id = _T([7])

    track_kwargs_seen = []

    class _FakeYOLO:
        def __init__(self, p):
            self.ckpt_path = str(p)
        def to(self, d):
            return self
        def track(self, frame, **kw):
            track_kwargs_seen.append(dict(kw))
            return [types.SimpleNamespace(boxes=_Boxes())]

    class _FakeVballPredictor:
        def __init__(self, model_path, threshold=0.5):
            pass
        def update(self, frame, idx):
            return {"frame": idx, "x": 320.0, "y": 180.0, "confidence": 0.9}

    class _FakePoseEstimator:
        def __init__(self, **kw):
            pass
        def estimate_batch(self, frame, bboxes):
            return [{"keypoints": [[220.0, 150.0]] * 17, "scores": [0.9] * 17, "avg_score": 0.9}
                    for _ in bboxes]

    fake_vball_mod = types.ModuleType("ball_vballnet")
    fake_vball_mod.VballNetPredictor = _FakeVballPredictor
    monkeypatch.setitem(sys.modules, "ball_vballnet", fake_vball_mod)

    fake_pose_mod = types.ModuleType("pose_rtmlib")
    fake_pose_mod.PoseEstimator = _FakePoseEstimator
    fake_pose_mod.torso_lean_angle = lambda kp, sc, **kw: 15.0
    fake_pose_mod.stance_width = lambda kp, sc, **kw: 40.0
    fake_pose_mod.knee_flexion = lambda kp, sc, side="left", **kw: 155.0
    fake_pose_mod.draw_pose = lambda frame, kp, sc, **kw: frame
    monkeypatch.setitem(sys.modules, "pose_rtmlib", fake_pose_mod)

    fake_rtmlib = types.ModuleType("rtmlib")
    fake_rtmlib.__version__ = "0.0.13"
    monkeypatch.setitem(sys.modules, "rtmlib", fake_rtmlib)

    monkeypatch.setenv("CLARA_GIT_SHA", "abcdef123456")
    monkeypatch.setattr(clara, "YOLO", _FakeYOLO)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CUDA test")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(clara.device_utils, "rtmlib_device_backend", lambda *a, **kw: ("cuda", "onnxruntime"))

    out_dir = tmp_path / "out_cuda_half"
    buf = io.StringIO()
    with redirect_stdout(buf):
        metrics = clara.run(
            str(video), None, output_dir=str(out_dir),
            stride=1, min_track_samples=2,
            person_model_path=str(yolo_pt),
            ball_detector="vballnet", vballnet_model=str(vball_onnx),
            vballnet_cache=False,
            pose_mode="rtmlib", pose_quality="performance",
            allow_uncalibrated=True, annotate=False, save_diagnostic=False,
            yolo_half=True,
        )

    expected_fp16_kw = clara._yolo_fp16_kwargs(True)
    assert expected_fp16_kw in ({"quantize": 16}, {"half": True})
    for kw in track_kwargs_seen:
        for fk, fv in expected_fp16_kw.items():
            assert kw.get(fk) == fv
    assert metrics["yolo_half"] is True
    assert metrics["run"]["modelos"]["deteccion"]["precision"] == "fp16"
    assert metrics["run_signature"]["params"]["yolo_half"] is True

    # Verificar timing breakdown en banner, scouting_data.json y progress.json
    assert "Timing (ms/f): decode=" in buf.getvalue()
    saved_scouting = json.loads((out_dir / "scouting_data.json").read_text(encoding="utf-8"))
    saved_prog = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))

    for stage in ("decode", "yolo_track", "vballnet", "rtmpose", "post_loop"):
        assert stage in saved_scouting["timing"]["ms_per_frame"]
        assert stage in saved_scouting["timing"]["total_ms"]
        assert stage in saved_prog["timing_ms_per_frame"]
        assert saved_scouting["timing"]["total_ms"][stage] >= 0.0

    assert saved_scouting["timing"]["frames"] == 4
    assert saved_scouting["timing"]["calls"] == {
        "yolo_track": 4,
        "vballnet": 4,
        "rtmpose": 4,
    }

    # En CPU, --yolo-half se ignora (permanece FP32 y sin precision="fp16" en run)
    track_kwargs_seen.clear()
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cpu")
    out_cpu = tmp_path / "out_cpu_no_half"
    with redirect_stdout(io.StringIO()):
        metrics_cpu = clara.run(
            str(video), None, output_dir=str(out_cpu),
            stride=1, min_track_samples=2,
            person_model_path=str(yolo_pt),
            ball_detector="vballnet", vballnet_model=str(vball_onnx),
            vballnet_cache=False,
            pose_mode="none",
            allow_uncalibrated=True, annotate=False, save_diagnostic=False,
            yolo_half=True,
        )
    assert all("half" not in kw and "quantize" not in kw for kw in track_kwargs_seen)
    assert metrics_cpu["yolo_half"] is False
    assert "precision" not in metrics_cpu["run"]["modelos"]["deteccion"]
    assert "yolo_half" not in metrics_cpu["run_signature"]["params"]


# ── 7. Fast float32 RTMPose batch preprocessing, --pose-stride & quantize=16 ──

def test_pose_rtmlib_fast_batch_preprocess_matches_rtmlib_reference():
    from rtmlib import RTMPose as RealRTMPose
    import pose_rtmlib as pr

    rng = np.random.default_rng(1234)
    frame = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    bboxes = [
        [100.2, 420.5, 165.8, 610.1],
        [310.0, 380.3, 365.4, 540.9],
        [520.7, 350.0, 568.2, 490.5],
        [720.1, 450.2, 790.6, 650.8],
        [910.4, 340.6, 955.9, 460.2],
        [1120.3, 410.1, 1185.7, 595.4],
        [1320.8, 360.4, 1370.1, 505.2],
        [1510.2, 480.9, 1590.4, 710.3],
        [1720.5, 430.1, 1795.2, 625.8],
        [2.0, 500.0, 70.0, 700.0],
        [1860.0, 880.0, 1919.0, 1079.0],
        [800.0, 5.0, 860.0, 150.0],
    ]

    captured_batches = []

    class _CaptureSession:
        def get_inputs(self):
            return [types.SimpleNamespace(name="input", shape=["batch", 3, 384, 288])]

        def get_outputs(self):
            return [types.SimpleNamespace(name="simcc_x"), types.SimpleNamespace(name="simcc_y")]

        def run(self, out_names, feed):
            x = feed["input"]
            captured_batches.append(x.copy())
            n = x.shape[0]
            return [np.zeros((n, 17, 576), dtype=np.float32),
                    np.zeros((n, 17, 768), dtype=np.float32)]

    # Construir un RealRTMPose sin abrir archivo ONNX para comparar contra su preprocess real
    ref_model = object.__new__(RealRTMPose)
    ref_model.model_input_size = (288, 384)
    ref_model.mean = (123.675, 116.28, 103.53)
    ref_model.std = (58.395, 57.12, 57.375)
    ref_model.to_openpose = False
    ref_model.session = _CaptureSession()

    ref_prepped = [RealRTMPose.preprocess(ref_model, frame, bb) for bb in bboxes]
    ref_batch = np.stack(
        [np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32)
         for img, _, _ in ref_prepped],
        axis=0,
    )
    ref_centers = np.stack([c for _, c, _ in ref_prepped], axis=0)
    ref_scales = np.stack([s for _, _, s in ref_prepped], axis=0)

    # PoseEstimator usando ruta rápida _run_ort_batch; preprocess del modelo NO debe llamarse
    est = object.__new__(pr.PoseEstimator)
    est.input_size = (288, 384)
    est.backend = "onnxruntime"
    est._dynamic_batch = True
    fast_model = object.__new__(RealRTMPose)
    fast_model.model_input_size = (288, 384)
    fast_model.mean = (123.675, 116.28, 103.53)
    fast_model.std = (58.395, 57.12, 57.375)
    fast_model.to_openpose = False
    fast_model.session = _CaptureSession()
    fast_model.preprocess = lambda *a, **kw: (_ for _ in ()).throw(
        AssertionError("rtmlib float64 preprocess no debe invocarse en _run_ort_batch")
    )
    est.pose_model = fast_model

    fast_batch, fast_centers, fast_scales = est._preprocess_ort_batch(frame, bboxes)
    assert fast_batch.shape == (12, 3, 384, 288)
    assert fast_batch.dtype == np.float32
    assert fast_batch.flags.c_contiguous is True
    max_diff = float(np.max(np.abs(fast_batch - ref_batch)))
    assert max_diff < 1e-4, f"max abs diff {max_diff} >= 1e-4 vs rtmlib.RTMPose.preprocess"
    assert np.allclose(fast_centers, ref_centers, atol=1e-6)
    assert np.allclose(np.stack(fast_scales, axis=0), ref_scales, atol=1e-6)

    # _run_ort_batch end-to-end envía el mismo batch contiguo y decodifica 12 poses
    kpts, scs = est._run_ort_batch(frame, bboxes)
    assert kpts.shape == (12, 17, 2)
    assert scs.shape == (12, 17)
    assert len(captured_batches) == 1
    assert float(np.max(np.abs(captured_batches[0] - ref_batch))) < 1e-4

    # Crecimiento dinámico del buffer preasignado (>16 cajas) sigue contiguo y exacto
    bboxes_20 = bboxes + bboxes[:8]
    batch_20, _, _ = est._preprocess_ort_batch(frame, bboxes_20)
    assert batch_20.shape == (20, 3, 384, 288)
    assert batch_20.flags.c_contiguous is True
    assert float(np.max(np.abs(batch_20[:12] - ref_batch))) < 1e-4

    # Caso mean=None y caso frame float32 (ruta vectorizada general sin LUT)
    fast_model.mean = None
    ref_model_none = object.__new__(RealRTMPose)
    ref_model_none.model_input_size = (288, 384)
    ref_model_none.mean = None
    ref_model_none.std = None
    ref_none = np.stack(
        [np.ascontiguousarray(RealRTMPose.preprocess(ref_model_none, frame, bb)[0].transpose(2, 0, 1), dtype=np.float32)
         for bb in bboxes[:3]],
        axis=0,
    )
    fast_none, _, _ = est._preprocess_ort_batch(frame, bboxes[:3])
    assert float(np.max(np.abs(fast_none - ref_none))) < 1e-4

    fast_model.mean = (123.675, 116.28, 103.53)
    fast_model.std = (58.395, 57.12, 57.375)
    frame_f32 = frame.astype(np.float32)
    ref_f32 = np.stack(
        [np.ascontiguousarray(RealRTMPose.preprocess(ref_model, frame_f32, bb)[0].transpose(2, 0, 1), dtype=np.float32)
         for bb in bboxes[:3]],
        axis=0,
    )
    fast_f32, _, _ = est._preprocess_ort_batch(frame_f32, bboxes[:3])
    assert fast_f32.flags.c_contiguous is True
    assert float(np.max(np.abs(fast_f32 - ref_f32))) < 1e-4


def test_yolo_fp16_kwargs_uses_quantize_16_and_falls_back_to_half(monkeypatch):
    import logging
    clara = _import_clara_safe(monkeypatch)

    assert clara._yolo_fp16_kwargs(False) == {}

    modern_cfg_dict = types.SimpleNamespace(DEFAULT_CFG_DICT={"quantize": None, "imgsz": 640})
    assert clara._yolo_fp16_kwargs(True, cfg_mod=modern_cfg_dict) == {"quantize": 16}

    modern_cfg_keys = types.SimpleNamespace(CFG_KEYS={"quantize", "imgsz"})
    assert clara._yolo_fp16_kwargs(True, cfg_mod=modern_cfg_keys) == {"quantize": 16}

    legacy_cfg = types.SimpleNamespace(DEFAULT_CFG_DICT={"half": False, "imgsz": 640})
    assert clara._yolo_fp16_kwargs(True, cfg_mod=legacy_cfg) == {"half": True}

    # Con Ultralytics instalado: si declara quantize, pasar el kwarg a get_cfg no emite WARNING
    try:
        import ultralytics.cfg as real_ucfg
        from ultralytics.utils import LOGGER as ultra_logger
    except Exception:
        real_ucfg = None
    if real_ucfg is not None and "quantize" in getattr(real_ucfg, "DEFAULT_CFG_DICT", {}):
        kw = clara._yolo_fp16_kwargs(True)
        assert kw == {"quantize": 16}
        log_buf = io.StringIO()
        handler = logging.StreamHandler(log_buf)
        ultra_logger.addHandler(handler)
        try:
            cfg = real_ucfg.get_cfg(overrides=kw)
        finally:
            ultra_logger.removeHandler(handler)
        assert cfg.quantize == 16
        assert "deprecated" not in log_buf.getvalue().lower()


def test_pose_stride_forwarding_execution_stats_sample_and_provenance(tmp_path, monkeypatch):
    import json
    clara = _import_clara_safe(monkeypatch)

    # 1. Forwarding en lucia_pipeline CLI -> ingest_match -> clara.run
    parser = lucia_pipeline._build_argparser()
    args_def = parser.parse_args([str(tmp_path / "x.mp4"), "--mode", "scouting"])
    assert args_def.pose_stride == 1
    args_s3 = parser.parse_args([
        str(tmp_path / "x.mp4"), "--mode", "scouting",
        "--pose", "rtmlib", "--pose-stride", "3",
    ])
    assert args_s3.pose_stride == 3

    video = tmp_path / "mini7.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (640, 360))
    for i in range(7):
        # Color distinto por frame para poder verificar visualmente si hace falta
        writer.write(np.full((360, 640, 3), 20 + i * 20, dtype=np.uint8))
    writer.release()

    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", lambda vp, skip_preprocess=False: {
        "processed_path": Path(vp),
        "imgsz": 1280,
        "was_processed": False,
        "original_info": {"width": 640, "height": 360, "duration": 0.12},
    })
    forwarded = {}

    def _fake_clara_run(*a, **kw):
        forwarded.update(kw)
        (tmp_path / "fwd_out" / "scouting_data.json").write_text(
            '{"calibrated": false, "tracks": []}', encoding="utf-8"
        )

    (tmp_path / "fwd_out").mkdir()
    fake_clara_mod = types.ModuleType("clara")
    fake_clara_mod.run = _fake_clara_run
    monkeypatch.setitem(sys.modules, "clara", fake_clara_mod)
    lucia_pipeline.ingest_match(
        video_path=video, calibration_path=None,
        output_dir=str(tmp_path / "fwd_out"),
        pose_mode="rtmlib", pose_quality="performance",
        pose_stride=args_s3.pose_stride, mode="scouting",
    )
    assert forwarded["pose_stride"] == 3

    # 2. End-to-end en clara.run: pose_stride=1 vs pose_stride=3
    yolo_pt = tmp_path / "yolo26x.pt"
    yolo_pt.write_bytes(b"fake-yolo")
    vball_onnx = tmp_path / "VballNet.onnx"
    vball_onnx.write_bytes(b"fake-vball")

    class _T:
        def __init__(self, arr):
            self._a = np.asarray(arr)
        def int(self): return _T(self._a.astype(int))
        def cpu(self): return self
        def numpy(self): return self._a
        def tolist(self): return self._a.tolist()

    class _Boxes:
        cls = _T([0])
        xyxy = _T([[200.0, 100.0, 260.0, 260.0]])
        conf = _T([0.92])
        id = _T([7])

    class _FakeYOLO:
        def __init__(self, p): self.ckpt_path = str(p)
        def to(self, d): return self
        def track(self, frame, **kw): return [types.SimpleNamespace(boxes=_Boxes())]

    class _FakeVballPredictor:
        def __init__(self, model_path, threshold=0.5): pass
        def update(self, frame, idx):
            return {"frame": idx, "x": 320.0, "y": 180.0, "confidence": 0.9}

    pose_frames_seen = []

    class _FakePoseEstimator:
        def __init__(self, **kw): pass
        def estimate_batch(self, frame, bboxes):
            # Recuperar frame index codificado en intensidad (20 + i*20)
            pose_frames_seen.append(int(round((float(frame[0, 0, 0]) - 20.0) / 20.0)))
            return [{"keypoints": [[230.0, 150.0]] * 17, "scores": [0.9] * 17, "avg_score": 0.9}
                    for _ in bboxes]

    drawn_on_frames = []

    def _recording_draw_pose(frame, kp, sc, **kw):
        drawn_on_frames.append(int(round((float(frame[0, 0, 0]) - 20.0) / 20.0)))
        return frame

    fake_vball_mod = types.ModuleType("ball_vballnet")
    fake_vball_mod.VballNetPredictor = _FakeVballPredictor
    monkeypatch.setitem(sys.modules, "ball_vballnet", fake_vball_mod)

    fake_pose_mod = types.ModuleType("pose_rtmlib")
    fake_pose_mod.PoseEstimator = _FakePoseEstimator
    fake_pose_mod.torso_lean_angle = lambda kp, sc, **kw: 14.0
    fake_pose_mod.stance_width = lambda kp, sc, **kw: 42.0
    fake_pose_mod.knee_flexion = lambda kp, sc, side="left", **kw: 150.0
    fake_pose_mod.draw_pose = _recording_draw_pose
    monkeypatch.setitem(sys.modules, "pose_rtmlib", fake_pose_mod)

    fake_rtmlib = types.ModuleType("rtmlib")
    fake_rtmlib.__version__ = "0.0.13"
    monkeypatch.setitem(sys.modules, "rtmlib", fake_rtmlib)

    monkeypatch.setenv("CLARA_GIT_SHA", "abcdef123456")
    monkeypatch.setattr(clara, "YOLO", _FakeYOLO)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CUDA test")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(clara.device_utils, "rtmlib_device_backend", lambda *a, **kw: ("cuda", "onnxruntime"))

    # Default pose_stride=1: byte-identical schema (sin pose_stride en json/provenance/banner)
    out_s1 = tmp_path / "out_s1"
    buf_s1 = io.StringIO()
    with redirect_stdout(buf_s1):
        m_s1 = clara.run(
            str(video), None, output_dir=str(out_s1),
            stride=1, min_track_samples=2,
            person_model_path=str(yolo_pt),
            ball_detector="vballnet", vballnet_model=str(vball_onnx),
            vballnet_cache=False,
            pose_mode="rtmlib", pose_quality="performance", pose_stride=1,
            allow_uncalibrated=True, annotate=False, save_diagnostic=True,
        )
    assert "pose_stride" not in m_s1
    assert "stride" not in m_s1["run"]["modelos"]["pose"]
    assert "pose_stride" not in m_s1["run_signature"]["params"]
    assert "pose_stride=" not in buf_s1.getvalue()
    assert m_s1["timing"]["calls"] == {"yolo_track": 7, "vballnet": 7, "rtmpose": 7}
    assert m_s1["pose_stats"][7]["samples_with_pose"] == 7

    # pose_stride=3 sobre 7 frames: YOLO y VballNet 7/7, RTMPose solo frames 0, 3, 6 (3 llamadas)
    pose_frames_seen.clear()
    drawn_on_frames.clear()
    out_s3 = tmp_path / "out_s3"
    buf_s3 = io.StringIO()
    with redirect_stdout(buf_s3):
        m_s3 = clara.run(
            str(video), None, output_dir=str(out_s3),
            stride=1, min_track_samples=2,
            person_model_path=str(yolo_pt),
            ball_detector="vballnet", vballnet_model=str(vball_onnx),
            vballnet_cache=False,
            pose_mode="rtmlib", pose_quality="performance", pose_stride=3,
            allow_uncalibrated=True, annotate=False, save_diagnostic=True,
        )
    assert m_s3["timing"]["calls"] == {"yolo_track": 7, "vballnet": 7, "rtmpose": 3}
    assert pose_frames_seen == [0, 3, 6]
    assert m_s3["tracks"][0]["samples"] == 7
    assert m_s3["pose_stats"][7]["samples_with_pose"] == 3
    assert m_s3["pose_stats"][7]["torso_lean_deg_avg"] == 14.0
    assert (out_s3 / "pose_sample.png").exists()
    # pose_sample.png debe haberse dibujado en un frame que SÍ tuvo pose (0, 3 o 6)
    assert len(drawn_on_frames) == 1
    assert drawn_on_frames[0] in (0, 3, 6)

    # Banner + scouting_data.json + provenance registran pose_stride=3 y diferencian run_id
    assert "pose_stride=3" in buf_s3.getvalue()
    saved_s3 = json.loads((out_s3 / "scouting_data.json").read_text(encoding="utf-8"))
    assert saved_s3["pose_stride"] == 3
    assert saved_s3["run"]["modelos"]["pose"]["stride"] == 3
    assert saved_s3["run_signature"]["params"]["pose_stride"] == 3
    assert saved_s3["run"]["run_id"] != m_s1["run"]["run_id"]

    # pose_stride < 1 falla explícitamente
    with pytest.raises(ValueError, match="pose_stride"):
        clara.run(
            str(video), None, output_dir=str(tmp_path / "out_bad"),
            stride=1, pose_stride=0, allow_uncalibrated=True,
        )
