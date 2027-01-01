"""Unit tests for TensorRT FP16 engine caching/fallback and NVENC video annotation."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import threading
import types

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import detections_adapter  # noqa: E402
import lucia_pipeline  # noqa: E402


def _import_clara_safe(monkeypatch):
    existing = sys.modules.get("clara")
    if existing is not None and hasattr(existing, "_build_trt_engine_filename"):
        return existing
    if existing is not None:
        monkeypatch.delitem(sys.modules, "clara", raising=False)
    try:
        import clara
        return clara
    except (OSError, PermissionError):
        fake_ultra = types.ModuleType("ultralytics")
        fake_ultra.__version__ = "8.4.81"
        fake_ultra.YOLO = object
        monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
        monkeypatch.delitem(sys.modules, "clara", raising=False)
        import clara
        return clara


def _make_mini_video(path: Path, n_frames: int = 4, w: int = 640, h: int = 360) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h)
    )
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((h, w, 3), 20 + i * 5, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


class _TensorStub:
    def __init__(self, arr):
        self._a = np.asarray(arr)

    def int(self):
        return _TensorStub(self._a.astype(np.int64))

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._a

    def tolist(self):
        return self._a.tolist()

    def __len__(self):
        return len(self._a)


def _dummy_pose_result():
    boxes = types.SimpleNamespace(
        cls=_TensorStub([0]),
        xyxy=_TensorStub([[200.0, 80.0, 260.0, 240.0]]),
        conf=_TensorStub([0.92]),
        id=_TensorStub([11]),
    )
    kp = types.SimpleNamespace(
        xy=_TensorStub(np.full((1, 17, 2), 210.0, dtype=np.float32)),
        conf=_TensorStub(np.full((1, 17), 0.9, dtype=np.float32)),
    )
    return types.SimpleNamespace(boxes=boxes, keypoints=kp)


# ═══════════════════════════════════════════════════════════════════════════════
#  1. Deterministic TensorRT cache key naming & cache dir resolution
# ═══════════════════════════════════════════════════════════════════════════════

def test_trt_engine_cache_key_naming_and_cache_dir_resolution(tmp_path, monkeypatch):
    clara = _import_clara_safe(monkeypatch)

    k_l4 = clara._build_trt_engine_filename(
        "/app/yolo26x-pose.pt", "NVIDIA L4", 1280, "10.9.0.34"
    )
    assert k_l4 == "yolo26x-pose_nvidia-l4_imgsz1280_fp16_trt10.9.engine"

    # Variar GPU, imgsz o versión major.minor de TensorRT produce claves distintas
    k_t4 = clara._build_trt_engine_filename(
        "/app/yolo26x-pose.pt", "Tesla T4 (16GB)", 1280, "10.9.0.34"
    )
    k_1920 = clara._build_trt_engine_filename(
        "/app/yolo26x-pose.pt", "NVIDIA L4", 1920, "10.9.0.34"
    )
    k_trt86 = clara._build_trt_engine_filename(
        "/app/yolo26x-pose.pt", "NVIDIA L4", 1280, "8.6.1.6"
    )
    assert k_t4 == "yolo26x-pose_tesla-t4-16gb_imgsz1280_fp16_trt10.9.engine"
    assert k_1920 == "yolo26x-pose_nvidia-l4_imgsz1920_fp16_trt10.9.engine"
    assert k_trt86 == "yolo26x-pose_nvidia-l4_imgsz1280_fp16_trt8.6.engine"
    assert len({k_l4, k_t4, k_1920, k_trt86}) == 4

    # Misma major.minor de TRT (parche distinto) comparte engine compatible
    assert clara._build_trt_engine_filename(
        "yolo26x-pose.pt", "NVIDIA L4", 1280, "10.9.1.2"
    ) == k_l4

    # Precedencia de directorio de caché: flag > $CLARA_TRT_CACHE_DIR > junto al .pt
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    pt_file = weights_dir / "yolo26x-pose.pt"
    pt_file.write_bytes(b"pt")
    env_dir = tmp_path / "env_cache"
    flag_dir = tmp_path / "flag_cache"

    assert clara._resolve_trt_cache_dir(
        str(flag_dir), str(pt_file), env={"CLARA_TRT_CACHE_DIR": str(env_dir)}
    ) == flag_dir
    assert clara._resolve_trt_cache_dir(
        None, str(pt_file), env={"CLARA_TRT_CACHE_DIR": str(env_dir)}
    ) == env_dir
    assert clara._resolve_trt_cache_dir(
        None, str(pt_file), env={}
    ) == weights_dir.resolve()


# ═══════════════════════════════════════════════════════════════════════════════
#  2. Cache HIT (explicit task="pose"), Cache MISS export, & graceful fallbacks
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("group_size,half", [(1, True), (4, True), (1, False), (1, None)])
def test_trt_cache_hit_loads_engine_with_pose_task_end_to_end(tmp_path, monkeypatch, group_size, half):
    clara = _import_clara_safe(monkeypatch)
    import torch

    video = _make_mini_video(tmp_path / "clip.mp4", n_frames=4)
    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"source-pose-pt-weights")
    vball_onnx = tmp_path / "VballNet.onnx"
    vball_onnx.write_bytes(b"fake-vball-onnx")

    cache_dir = tmp_path / "engines"
    cache_dir.mkdir()
    expected_eng = cache_dir / "yolo26x-pose_nvidia-l4_imgsz1280_fp16_trt10.16.engine"
    expected_eng.write_bytes(b"serialized-trt-engine")

    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__version__ = "10.16.1.11"
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA L4")

    # Reloj virtual: dos segundos de preparación, luego 25 ms por frame real.
    now = 0.0
    monkeypatch.setattr(clara, "time", types.SimpleNamespace(perf_counter=lambda: now))
    init_calls = []
    predict_calls = []
    track_calls = []
    ball_frames = []
    workers = {}

    class _FakeYOLO:
        def __init__(self, model_path, task=None):
            init_calls.append((str(model_path), task))
            self.ckpt_path = str(model_path)
            self.task = task or ("pose" if "pose" in str(model_path) else "detect")
            self.is_engine = str(model_path).endswith(".engine")

        def to(self, dev):
            if self.is_engine:
                raise TypeError(".to() must NOT be called on TensorRT .engine models")
            return self

        def export(self, **kw):
            raise AssertionError("export() must NOT run on a cache hit")

        def predict(self, frame, **kw):
            nonlocal now
            self.predictor = types.SimpleNamespace(model=types.SimpleNamespace(fp16=half))
            workers["yolo"] = threading.get_ident()
            predict_calls.append((frame, kw))
            now += 0.75

        def track(self, frame, **kw):
            nonlocal now
            assert workers["yolo"] == threading.get_ident()
            frames = frame if isinstance(frame, list) else [frame]
            assert len(predict_calls) == 2 and all(img.any() for img in frames)
            now += 0.025 * len(frames)
            track_calls.append(dict(kw))
            return [_dummy_pose_result() for _ in frames]

    class _FakeVball:
        session = types.SimpleNamespace(
            get_providers=lambda: ["CUDAExecutionProvider"],
            get_inputs=lambda: [types.SimpleNamespace(type="tensor(float)")],
        )

        def __init__(self, *a, **kw):
            pass

        def warmup(self):
            nonlocal now
            workers["ball"] = threading.get_ident()
            now += 0.5
            return True

        def update(self, frame, idx):
            assert workers["ball"] == threading.get_ident()
            ball_frames.append(idx)
            return {"frame": idx, "x": 320.0, "y": 180.0, "confidence": 0.9}

    fake_vb_mod = types.ModuleType("ball_vballnet")
    fake_vb_mod.VballNetPredictor = _FakeVball
    monkeypatch.setitem(sys.modules, "ball_vballnet", fake_vb_mod)
    monkeypatch.setattr(clara, "YOLO", _FakeYOLO)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CUDA L4")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(clara, "_apply_cuda_thread_caps", lambda _: None)
    monkeypatch.setenv("CLARA_GIT_SHA", "deadbeef1234")

    out_dir = tmp_path / "out_hit"
    with redirect_stdout(io.StringIO()) as log:
        metrics = clara.run(
            str(video), None, output_dir=str(out_dir),
            stride=1, min_track_samples=2,
            person_model_path=str(pose_pt), person_imgsz=1280,
            pose_mode="yolo",
            ball_detector="vballnet", vballnet_model=str(vball_onnx),
            vballnet_cache=False,
            allow_uncalibrated=True, annotate=False, save_diagnostic=False,
            yolo_half=True, yolo_trt=True, trt_cache_dir=str(cache_dir),
            yolo_group_size=group_size,
        )

    # Cargó directamente el .engine con task="pose", sin cargar .pt ni exportar
    assert init_calls == [(str(expected_eng), "pose")]
    assert len(predict_calls) == 2
    for frame, kw in predict_calls:
        assert frame.shape == (360, 640, 3) and frame.dtype == np.uint8 and not frame.any()
        assert kw == {k: v for k, v in track_calls[0].items() if k not in ("persist", "tracker")}
        assert kw["verbose"] is False
    assert len(track_calls) == 4 // group_size
    assert ball_frames == [0, 1, 2, 3]
    for kw in track_calls:
        assert kw["persist"] is True
        assert kw["classes"] == [0]
        assert kw["imgsz"] == 1280
        assert "half" not in kw
        assert "quantize" not in kw

    lines = log.getvalue().splitlines()
    assert [s for s in lines if "[warmup]" in s] == [
        "[warmup] GPU listo en 2.0s (YOLO TRT + VballNet CUDA)"
    ]
    assert f"[progreso] {group_size}/4 ({group_size * 25:.1f}%) · 40.0 fps efectivos" in next(
        s for s in lines if s.startswith("[progreso]")
    )
    progress = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))
    assert progress["fps_bucle"] == progress["fps_efectivo"] == 40.0
    assert progress["elapsed_ms"] == pytest.approx(100)
    assert progress["timing"]["calls"] == {"yolo_track": 4 // group_size, "vballnet": 4}
    assert "rtmpose" not in progress["timing"]["calls"]
    assert "rtmpose" not in progress["timing_ms_per_frame"]

    assert metrics["yolo_trt"] is True
    assert metrics["yolo_half"] is progress["yolo_fp16"] is half
    assert metrics["yolo_fp16_requested"] is True
    assert metrics["yolo_input_dtype"] == {True: "fp16", False: "fp32", None: None}[half]
    assert "TensorRT FP16 activo" not in log.getvalue()
    assert metrics["pose_model"] == "yolo26x-pose"
    assert metrics["yolo_engine"] == expected_eng.name
    assert metrics["run"]["modelos"]["deteccion"]["backend"] == "tensorrt"
    assert metrics["run"]["modelos"]["pose"]["backend"] == "tensorrt"
    assert metrics["run_signature"]["params"]["yolo_trt"] is True


def test_warmup_skips_cpu_and_live_trackers_and_recovers_from_errors(monkeypatch, capsys):
    clara = _import_clara_safe(monkeypatch)
    tracker = types.SimpleNamespace(frame_id=7, ids=[11])
    calls = []

    class Model:
        predictor = None

        def predict(self, img, **kw):
            calls.append("predict")
            if self.predictor is not None:  # Un predict en un modelo con callbacks avanzaría el tracker
                tracker.frame_id += 1
                tracker.ids.append(12)
            self.predictor = object()
            raise RuntimeError("predict failed")

        def track(self, *a, **kw):
            pytest.fail("Warmup must never call track")

    def fail_ball():
        calls.append("ball")
        raise RuntimeError("session failed")

    model = Model()
    with ThreadPoolExecutor(1) as yolo, ThreadPoolExecutor(1) as ball:
        def warm(device, vb=None):
            clara._warmup_gpu(yolo, ball, model, vb, (32, 32, 3), {"device": device}, False)

        warm("cpu")
        model.predictor = types.SimpleNamespace(trackers=[tracker])
        warm("cuda")
        assert calls == [] and model.predictor.trackers == [tracker]
        assert (tracker.frame_id, tracker.ids) == (7, [11])
        model.predictor = None
        warm("cuda", types.SimpleNamespace(warmup=fail_ball))
        assert calls == ["predict", "ball"] and model.predictor is None
    log = capsys.readouterr().out
    assert "predict failed" in log and "session failed" in log and "GPU listo" not in log
    assert log.count("[warmup]") == 1


def test_warmup_skips_registered_bytetrack_after_predictor_reset():
    from collections import defaultdict
    from ultralytics.trackers import register_tracker
    from yolo_pipeline import warmup_yolo

    # Ultralytics mantiene los callbacks del modelo incluso al invalidar el predictor.
    class Model:
        predictor = None

        def __init__(self):
            # Ultralytics >=8.4.x indexa directamente model.callbacks[event] en register_tracker.
            self.callbacks = defaultdict(list)

        def add_callback(self, event, callback):
            self.callbacks[event].append(callback)

        def predict(self, *args, **kwargs):
            pytest.fail("predict would dispatch the registered tracker callbacks")

    model = Model()
    register_tracker(model, persist=True)
    assert not warmup_yolo(model, (32, 32, 3), is_trt=False, device="cuda")
    assert model.predictor is None


def test_vballnet_warmup_only_runs_cuda_and_preserves_window(monkeypatch):
    import ball_vballnet as vb

    inputs = []
    session = types.SimpleNamespace(
        get_providers=lambda: ["CPUExecutionProvider"],
        get_inputs=lambda: [
            types.SimpleNamespace(name="seq", shape=[1, 9, 288, 512], type="tensor(float)")
        ],
        get_outputs=lambda: [
            types.SimpleNamespace(name="activation_6", shape=[1, 9, 288, 512], type="tensor(float)")
        ],
        run=lambda _, feed: inputs.append(feed["seq"]),
    )
    monkeypatch.setattr(vb.device_utils, "make_ort_session", lambda *a, **kw: session)
    predictor = vb.VballNetPredictor("ball.onnx")
    predictor._planes.fill(1)
    assert not predictor.warmup() and inputs == []
    session.get_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert predictor.warmup()
    assert len(inputs) == 2
    for x in inputs:
        assert x.shape == (1, 9, 288, 512) and x.dtype == np.float32 and not x.any()
    assert predictor._next == 0 and predictor.buffer_indices == []
    assert np.all(predictor._planes == 1)


def test_warmup_detects_ort_fallback_during_first_run(monkeypatch, capsys):
    import ball_vballnet as vb

    clara = _import_clara_safe(monkeypatch)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = types.SimpleNamespace(
        get_providers=lambda: providers.copy(),
        run=lambda *_: providers.remove("CUDAExecutionProvider"),
    )
    predictor = object.__new__(vb.VballNetPredictor)
    predictor.session = session
    predictor.input_name = "seq"
    predictor._planes = np.empty(0, dtype=np.float32)
    with ThreadPoolExecutor(1) as yolo, ThreadPoolExecutor(1) as ball:
        clara._warmup_gpu(yolo, ball, None, predictor, (32, 32, 3), {"device": "cpu"}, False)
    log = capsys.readouterr().out
    assert "VballNet" in log and "CPUExecutionProvider" in log and "GPU listo" not in log
    assert predictor.providers == ["CPUExecutionProvider"]


def test_trt_cache_miss_exports_once_atomically_and_falls_back_on_error(tmp_path, monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    import torch

    pose_pt = tmp_path / "weights" / "yolo26x-pose.pt"
    pose_pt.parent.mkdir()
    pose_pt.write_bytes(b"pt-weights")
    cache_dir = tmp_path / "trt_cache"

    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__version__ = "10.8.0.43"
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA L4")
    monkeypatch.setattr(clara.device_utils, "free_torch_memory", lambda: None)

    export_calls = []
    load_calls = []

    class _FakeYOLOExportOK:
        def __init__(self, path, task=None):
            load_calls.append((str(path), task))
            self.ckpt_path = str(path)
            self.task = task or "pose"

        def to(self, dev):
            assert not str(self.ckpt_path).endswith(".engine")
            return self

        def export(self, **kw):
            export_calls.append(dict(kw))
            # Simula Ultralytics escribiendo .onnx y .engine junto al .pt
            onnx_p = Path(self.ckpt_path).with_suffix(".onnx")
            eng_p = Path(self.ckpt_path).with_suffix(".engine")
            onnx_p.write_bytes(b"temp-onnx")
            eng_p.write_bytes(b"compiled-fp16-engine")
            return str(eng_p)

    # 1. Primera corrida (cache MISS): exporta una vez, mueve atómicamente y carga con task="pose"
    model1, dev1, is_trt1, eng_path1 = clara._load_person_model_with_optional_trt(
        str(pose_pt),
        pose_mode="yolo",
        yolo_device="cuda:0",
        yolo_half=True,
        yolo_trt=True,
        imgsz=1280,
        trt_cache_dir=str(cache_dir),
        yolo_cls=_FakeYOLOExportOK,
    )
    assert is_trt1 is True
    assert dev1 == "cuda:0"
    assert eng_path1 == cache_dir / "yolo26x-pose_nvidia-l4_imgsz1280_fp16_trt10.8.engine"
    assert eng_path1.read_bytes() == b"compiled-fp16-engine"
    assert not list(cache_dir.glob("*.tmp"))
    assert not pose_pt.with_suffix(".onnx").exists()
    assert export_calls == [{
        "format": "engine",
        "imgsz": 1280,
        "half": True,
        "device": 0,
        "dynamic": False,
    }]
    assert load_calls[-1] == (str(eng_path1), "pose")

    # 2. Segunda corrida sobre el mismo cache_dir: Cache HIT sin re-exportar
    export_calls.clear()
    load_calls.clear()
    _, _, is_trt2, eng_path2 = clara._load_person_model_with_optional_trt(
        str(pose_pt),
        pose_mode="yolo",
        yolo_device="cuda:0",
        yolo_half=True,
        yolo_trt=True,
        imgsz=1280,
        trt_cache_dir=str(cache_dir),
        yolo_cls=_FakeYOLOExportOK,
    )
    assert is_trt2 is True
    assert eng_path2 == eng_path1
    assert export_calls == []
    assert load_calls == [(str(eng_path1), "pose")]

    # 3. Fallo en export() -> cae limpiamente a .pt FP16 en CUDA sin publicar engine corrupto
    class _FakeYOLOExportFail(_FakeYOLOExportOK):
        def export(self, **kw):
            raise RuntimeError("TRT builder failed")

    miss_dir = tmp_path / "trt_fail_cache"
    model_fb, dev_fb, is_trt_fb, eng_fb = clara._load_person_model_with_optional_trt(
        str(pose_pt),
        pose_mode="yolo",
        yolo_device="cuda",
        yolo_half=True,
        yolo_trt=True,
        imgsz=1280,
        trt_cache_dir=str(miss_dir),
        yolo_cls=_FakeYOLOExportFail,
    )
    assert is_trt_fb is False
    assert eng_fb is None
    assert dev_fb == "cuda"
    assert model_fb.ckpt_path == str(pose_pt)
    assert not list(miss_dir.glob("*.engine"))

    # 4. TensorRT ausente -> cae limpiamente a .pt FP16 sin error
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    model_notrt, dev_notrt, is_trt_notrt, eng_notrt = clara._load_person_model_with_optional_trt(
        str(pose_pt),
        pose_mode="yolo",
        yolo_device="cuda",
        yolo_half=True,
        yolo_trt=True,
        imgsz=1280,
        trt_cache_dir=str(miss_dir),
        yolo_cls=_FakeYOLOExportOK,
    )
    assert is_trt_notrt is False
    assert eng_notrt is None
    assert dev_notrt == "cuda"
    assert model_notrt.ckpt_path == str(pose_pt)


# ═══════════════════════════════════════════════════════════════════════════════
#  3. --yolo-trt / --no-yolo-trt CLI flags & CUDA scouting auto-default
# ═══════════════════════════════════════════════════════════════════════════════

def test_cli_yolo_trt_flags_and_scouting_cuda_auto_default(tmp_path, monkeypatch):
    video = tmp_path / "match.mp4"
    video.write_bytes(b"fake")
    parser = lucia_pipeline._build_argparser()

    args_default = parser.parse_args([str(video), "--mode", "scouting"])
    assert args_default.yolo_trt is None
    assert args_default.trt_cache_dir is None

    args_on = parser.parse_args([
        str(video), "--yolo-trt", "--trt-cache-dir", str(tmp_path / "engines")
    ])
    assert args_on.yolo_trt is True
    assert args_on.trt_cache_dir == str(tmp_path / "engines")

    args_off = parser.parse_args([str(video), "--no-yolo-trt"])
    assert args_off.yolo_trt is False

    with pytest.raises(SystemExit):
        parser.parse_args([str(video), "--yolo-trt", "--no-yolo-trt"])

    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", lambda vp, **kw: {
        "processed_path": Path(vp),
        "imgsz": 1280,
        "was_processed": False,
        "original_info": {"width": 1920, "height": 1080, "duration": 10.0, "fps": 60.0},
    })

    def _run_ingest(tag, device_str, trt_installed, **kw):
        out_dir = tmp_path / tag
        out_dir.mkdir(exist_ok=True)
        captured = {}

        def _fake_run(*a, **k):
            captured.update(k)
            (out_dir / "scouting_data.json").write_text(
                json.dumps({"calibrated": False, "tracks": []}), encoding="utf-8"
            )

        fake_clara = types.ModuleType("clara")
        fake_clara.run = _fake_run
        monkeypatch.setitem(sys.modules, "clara", fake_clara)
        monkeypatch.setattr(lucia_pipeline.device_utils, "pick_torch_device", lambda: device_str)
        if trt_installed:
            fake_trt = types.ModuleType("tensorrt")
            fake_trt.__version__ = "10.9.0.34"
            monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
        else:
            monkeypatch.setitem(sys.modules, "tensorrt", None)

        lucia_pipeline.ingest_match(
            video_path=video, calibration_path=None, output_dir=str(out_dir), **kw
        )
        return captured

    # A. Scouting + CUDA + TensorRT instalado -> auto-default yolo_trt=True & yolo_half=True
    c_auto = _run_ingest(
        "auto_trt", "cuda", True,
        mode="scouting", ball_detector="vballnet", vballnet_model="VballNet.onnx",
    )
    assert c_auto["pose_mode"] == "yolo"
    assert c_auto["yolo_half"] is True
    assert c_auto["yolo_trt"] is True

    # B. Scouting + CUDA + flags explícitos de launch_match.sh (--pose yolo --yolo-half) -> yolo_trt=True
    c_launch = _run_ingest(
        "launch_trt", "cuda", True,
        mode="scouting", pose_mode="yolo", yolo_half=True,
        ball_detector="vballnet", vballnet_model="VballNet.onnx",
    )
    assert c_launch["yolo_half"] is True
    assert c_launch["yolo_trt"] is True

    # C. Scouting + CUDA + --no-yolo-trt -> respeta opt-out, mantiene FP16 .pt
    c_optout = _run_ingest(
        "optout_trt", "cuda", True,
        mode="scouting", yolo_trt=False,
        ball_detector="vballnet", vballnet_model="VballNet.onnx",
    )
    assert c_optout["yolo_half"] is True
    assert c_optout["yolo_trt"] is False

    # D. Scouting + CUDA + --no-yolo-half -> FP32, no activa TRT FP16
    c_fp32 = _run_ingest(
        "fp32_no_trt", "cuda", True,
        mode="scouting", yolo_half=False,
        ball_detector="vballnet", vballnet_model="VballNet.onnx",
    )
    assert c_fp32["yolo_half"] is False
    assert c_fp32["yolo_trt"] is False

    # E. Scouting + CUDA sin TensorRT instalado -> yolo_trt=False, yolo_half=True
    c_no_pkg = _run_ingest(
        "no_pkg_trt", "cuda", False,
        mode="scouting", ball_detector="vballnet", vballnet_model="VballNet.onnx",
    )
    assert c_no_pkg["yolo_half"] is True
    assert c_no_pkg["yolo_trt"] is False


# ═══════════════════════════════════════════════════════════════════════════════
#  4. detections_adapter.py h264_nvenc selection & clean sv.VideoSink fallback
# ═══════════════════════════════════════════════════════════════════════════════

def test_detections_adapter_nvenc_writer_and_videosink_fallback(tmp_path, monkeypatch):
    src_video = _make_mini_video(tmp_path / "src.mp4", n_frames=5, w=640, h=360)
    tracks = {
        7: [{"frame": 0, "bbox": [100, 80, 160, 240]},
            {"frame": 2, "bbox": [110, 82, 170, 242]}],
    }
    ball_track = [{"frame": 1, "img_x": 320.0, "img_y": 180.0}]

    # A. Cuando el probe NVENC pasa, usa ffmpeg pipe con h264_nvenc y loguea (h264_nvenc)
    popen_calls = []

    class _FakeStdin:
        def __init__(self):
            self.total_bytes = 0
            self.closed = False

        def write(self, data):
            n = len(data)
            self.total_bytes += n
            return n

        def close(self):
            self.closed = True

    class _FakePopen:
        def __init__(self, cmd, stdin=None, stdout=None, stderr=None):
            self.cmd = list(cmd)
            self._orig_stdin = _FakeStdin()
            self.stdin = self._orig_stdin
            self._stderr_target = stderr
            self.returncode = 0
            popen_calls.append(self)

        def communicate(self, timeout=None):
            raise AssertionError("communicate() must NOT be called after closing stdin")

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(
        detections_adapter, "_probe_nvenc_available", lambda ffmpeg_bin=None: (True, "/usr/bin/ffmpeg")
    )
    monkeypatch.setattr(detections_adapter.subprocess, "Popen", _FakePopen)

    out_nvenc = tmp_path / "annotated_nvenc.mp4"
    buf_nv = io.StringIO()
    with redirect_stdout(buf_nv):
        ret_nv = detections_adapter.annotate_video(src_video, tracks, ball_track, out_nvenc)

    assert ret_nv == str(out_nvenc)
    assert len(popen_calls) == 1
    cmd = popen_calls[0].cmd
    assert cmd[0] == "/usr/bin/ffmpeg"
    assert "-nostats" in cmd
    assert "-loglevel" in cmd and cmd[cmd.index("-loglevel") + 1] == "error"
    assert "h264_nvenc" in cmd
    assert "-preset" in cmd and cmd[cmd.index("-preset") + 1] == "p2"
    assert "-cq" in cmd and cmd[cmd.index("-cq") + 1] == "23"
    assert "yuv420p" in cmd
    assert popen_calls[0]._orig_stdin.total_bytes == 5 * 640 * 360 * 3
    assert popen_calls[0]._orig_stdin.closed is True
    assert popen_calls[0].stdin is None
    assert "[supervision] video anotado (h264_nvenc):" in buf_nv.getvalue()
    assert "(5 frames)" in buf_nv.getvalue()

    # B. Cuando el probe NVENC falla, cae limpiamente a sv.VideoSink sin errores
    monkeypatch.setattr(
        detections_adapter, "_probe_nvenc_available", lambda ffmpeg_bin=None: (False, None)
    )
    out_cpu = tmp_path / "annotated_cpu.mp4"
    buf_cpu = io.StringIO()
    with redirect_stdout(buf_cpu):
        ret_cpu = detections_adapter.annotate_video(src_video, tracks, ball_track, out_cpu)

    assert ret_cpu == str(out_cpu)
    assert out_cpu.is_file() and out_cpu.stat().st_size > 0
    cap = cv2.VideoCapture(str(out_cpu))
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
    finally:
        cap.release()
    assert "[supervision] video anotado (sv.VideoSink):" in buf_cpu.getvalue()

    # C. Si el probe pasó pero ffmpeg/NVENC falla al escribir, cae a sv.VideoSink y completa el video
    class _FailingPopen(_FakePopen):
        def wait(self, timeout=None):
            self.returncode = 1
            if self._stderr_target is not None and hasattr(self._stderr_target, "write"):
                self._stderr_target.write(b"OpenEncodeSessionEx failed: out of memory")
            return self.returncode

    monkeypatch.setattr(
        detections_adapter, "_probe_nvenc_available", lambda ffmpeg_bin=None: (True, "/usr/bin/ffmpeg")
    )
    monkeypatch.setattr(detections_adapter.subprocess, "Popen", _FailingPopen)

    out_recover = tmp_path / "annotated_recover.mp4"
    buf_rec = io.StringIO()
    with redirect_stdout(buf_rec):
        ret_rec = detections_adapter.annotate_video(src_video, tracks, ball_track, out_recover)

    assert ret_rec == str(out_recover)
    assert out_recover.is_file() and out_recover.stat().st_size > 0
    assert "[supervision] video anotado (sv.VideoSink):" in buf_rec.getvalue()
    assert "código 1" in buf_rec.getvalue()
    assert "OpenEncodeSessionEx failed: out of memory" in buf_rec.getvalue()


def test_nvenc_video_writer_exit_real_subprocess_clean_and_error(tmp_path, monkeypatch):
    """Real subprocess regression test: __exit__ must close stdin cleanly and wait
    with returncode 0 (never ValueError: flush of closed file -> SIGKILL/-9), must not
    deadlock on >64KB stderr, and must surface real non-zero exit codes + stderr."""
    w, h, n_frames = 16, 16, 3
    expected_bytes = w * h * 3 * n_frames
    frame = np.full((h, w, 3), 42, dtype=np.uint8)

    # Verify real ffmpeg command includes -nostats -loglevel error
    cmd_check = detections_adapter._NvencVideoWriter(
        tmp_path / "out.mp4", w, h, 30.0, "/usr/bin/ffmpeg"
    )._build_cmd()
    assert "-y" in cmd_check
    assert "-nostats" in cmd_check
    assert cmd_check[cmd_check.index("-loglevel") + 1] == "error"

    # 1. Clean exit (returncode 0) consuming stdin + writing >100 KB stderr (no 64 KB pipe deadlock)
    writer_ok = detections_adapter._NvencVideoWriter(
        tmp_path / "ok.mp4", w, h, 30.0, "unused"
    )
    child_ok_code = (
        "import sys; "
        "sys.stderr.write('x' * 100000); sys.stderr.flush(); "
        "data = sys.stdin.buffer.read(); "
        f"sys.exit(0 if len(data) == {expected_bytes} else 2)"
    )
    monkeypatch.setattr(writer_ok, "_build_cmd", lambda: [sys.executable, "-c", child_ok_code])

    with writer_ok as sink:
        proc_ok = sink._proc
        assert proc_ok is not None
        for _ in range(n_frames):
            sink.write_frame(frame)
    assert proc_ok.returncode == 0
    assert proc_ok.stdin is None
    assert writer_ok._proc is None
    assert writer_ok._stderr_file is None

    # 2. Real non-zero exit surfaces exit code and stderr (not -9)
    writer_err = detections_adapter._NvencVideoWriter(
        tmp_path / "err.mp4", w, h, 30.0, "unused"
    )
    child_err_code = (
        "import sys; "
        "sys.stdin.buffer.read(); "
        "sys.stderr.write('nvenc test failure\\n'); "
        "sys.exit(1)"
    )
    monkeypatch.setattr(writer_err, "_build_cmd", lambda: [sys.executable, "-c", child_err_code])

    with pytest.raises(RuntimeError, match=r"código 1.*nvenc test failure"):
        with writer_err as sink:
            proc_err = sink._proc
            sink.write_frame(frame)
    assert proc_err.returncode == 1

    # 3. Unhandled body exception kills child and propagates original exception
    writer_abort = detections_adapter._NvencVideoWriter(
        tmp_path / "abort.mp4", w, h, 30.0, "unused"
    )
    child_wait_code = "import sys; sys.stdin.buffer.read()"
    monkeypatch.setattr(writer_abort, "_build_cmd", lambda: [sys.executable, "-c", child_wait_code])

    with pytest.raises(ValueError, match="boom"):
        with writer_abort as sink:
            proc_abort = sink._proc
            raise ValueError("boom")
    assert proc_abort.returncode is not None


# ═══════════════════════════════════════════════════════════════════════════════
#  5. Dockerfile.base/gcp, build_image.sh & startup_clara.sh checks
# ═══════════════════════════════════════════════════════════════════════════════

def test_build_gate_checks_loaded_and_linked_cudnn(tmp_path):
    from scripts.gcp.check_gpu_stack import check_cudnn_paths

    cudnn = tmp_path / "nvidia" / "cudnn" / "lib"
    cnn = (cudnn / "libcudnn_cnn.so.9").as_posix()
    graph = (cudnn / "libcudnn_graph.so.9").as_posix()
    other = "/usr/lib/x86_64-linux-gnu/libcudnn_cnn.so.9"
    maps = f"7f00-7fff r-xp 0 08:01 1 {cnn}\n7f00-7fff r-xp 0 08:01 2 {graph}"
    ldd = (f"libcudnn.so.9 => {cudnn.as_posix()}/libcudnn.so.9 (0x123)\n"
           f"libcudnn_cnn.so.9 => {cnn} (0x456)\nlibcuda.so.1 => not found")
    check_cudnn_paths(cudnn, maps, ldd)
    for bad_maps, bad_ldd in (
        (maps.replace(cnn, other), ldd),
        (maps, ldd.replace(cnn, other)),
        (maps, "libcudnn.so.9 => not found"),
        (maps, ldd + "\nlibcurand.so.10 => not found"),
        (maps, ""),
        ("", ldd),
    ):
        with pytest.raises(RuntimeError, match="cuDNN"):
            check_cudnn_paths(cudnn, bad_maps, bad_ldd)


def test_dockerfile_and_startup_clara_tensorrt_and_gcs_engine_sync():
    dockerfile_base = (ROOT / "Dockerfile.base").read_text(encoding="utf-8")
    dockerfile_gcp = (ROOT / "Dockerfile.gcp").read_text(encoding="utf-8")
    cloudbuild = (ROOT / "cloudbuild.yaml").read_text(encoding="utf-8")
    build_script = (ROOT / "scripts" / "gcp" / "build_image.sh").read_text(encoding="utf-8")
    requirements = (ROOT / "requirements-gcp.txt").read_text(encoding="utf-8")
    startup = (ROOT / "scripts" / "gcp" / "startup_clara.sh").read_text(encoding="utf-8")

    # Frozen base image keeps CUDA 13 + cuDNN 9 + TensorRT 10.16.1.11 + ORT GPU 1.27.0 checks
    assert "tensorrt==10.16.1.11" in dockerfile_base
    assert "torch==2.16.0" in requirements
    assert "onnxruntime-gpu==1.27.0" in requirements and "onnxruntime-gpu==1.27.0" in dockerfile_base
    assert "-cudnn-runtime" not in dockerfile_base and "LD_LIBRARY_PATH=${CUDNN_LIB}:" in dockerfile_base
    gate = 'RUN python /app/scripts/gcp/check_gpu_stack.py "tensorrt==10.16.1.11"'
    for dockerfile in (dockerfile_base, dockerfile_gcp):
        assert dockerfile.index("COPY scripts/gcp/check_gpu_stack.py /app/scripts/gcp/") < dockerfile.index(gate)
    check = (ROOT / "scripts/gcp/check_gpu_stack.py").read_text(encoding="utf-8")
    imports = [line.strip() for line in check.splitlines() if line.startswith("    import ")]
    assert imports[:4] == ["import torch", "import tensorrt as trt", "import onnxruntime as ort", "import ctypes"]
    assert "CUDAExecutionProvider" in check
    for lib in ("libcudnn_cnn.so.9", "libcudnn_graph.so.9"):
        assert f'ctypes.CDLL("{lib}", mode=os.RTLD_NOW)' in check

    # Code-only overlay inherits frozen base-cu13 with zero apt/pip/weight layers
    assert "ARG BASE_IMAGE=us-central1-docker.pkg.dev/gen-lang-client-0253000117/clara-repo/clara:base-cu13" in dockerfile_gcp
    assert "FROM ${BASE_IMAGE}" in dockerfile_gcp
    assert "ARG CLARA_GIT_SHA=unknown" in dockerfile_gcp
    assert "ARG CLARA_TRACKING_REVISION=${CLARA_GIT_SHA}" in dockerfile_gcp
    assert "ENV CLARA_GIT_SHA=${CLARA_TRACKING_REVISION}" in dockerfile_gcp
    assert "COPY src/ /app/src/" in dockerfile_gcp
    assert "COPY lucia_pipeline.py video_preprocessor.py match_report.py /app/" in dockerfile_gcp
    assert "COPY scripts/ /app/scripts/" in dockerfile_gcp
    assert 'ENTRYPOINT ["python", "src/clara.py"]' in dockerfile_gcp
    gcp_instructions = "\n".join(
        ln for ln in dockerfile_gcp.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    )
    assert [line for line in gcp_instructions.splitlines() if line.startswith("RUN ")] == [gate]
    for heavy_cmd in ("apt-get", "pip install", "yolo26x-pose.pt"):
        assert heavy_cmd not in gcp_instructions

    # Cloud Build default omits paid machineType (stays in free tier) and supports _DOCKERFILE
    assert "_DOCKERFILE: Dockerfile.gcp" in cloudbuild
    assert "_BASE_TAG: base-cu13" in cloudbuild
    assert "E2_HIGHCPU_8" not in cloudbuild

    # build_image.sh supports fast default, --base, and safe --prune (never --delete-tags)
    assert "--base" in build_script
    assert "--prune" in build_script
    assert "Dockerfile.base" in build_script
    assert "Dockerfile.gcp" in build_script
    assert "rev-parse --short HEAD" in build_script
    assert "base-cu13" in build_script
    assert "--delete-tags" not in build_script

    assert 'CLARA_TRT_CACHE_DIR=/mnt/scratch/modelos/engines' in startup
    assert 'gs://${BUCKET}/modelos/engines/' in startup
    assert 'sync_trt_engines_to_gcs' in startup
    # NVENC host install pins libnvidia-decode alongside libnvidia-encode and never aborts startup on apt failure
    assert 'DECODE_PKG="libnvidia-decode-${PKG_BRANCH}"' in startup
    assert 'if apt-get install -y -qq --no-install-recommends "${NVENC_SPECS[@]}"; then' in startup
