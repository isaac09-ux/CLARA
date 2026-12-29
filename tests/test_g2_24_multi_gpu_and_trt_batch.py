"""Tests para g2-standard-24 (2x L4 multi-GPU), TensorRT rectangular + batched
y tracking CPU desacoplado sin pérdida de precisión ni atribución de jugadoras."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import threading
import time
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

import ball_vballnet  # noqa: E402
import clara  # noqa: E402
import detections_adapter  # noqa: E402
import device_utils  # noqa: E402
import lucia_pipeline  # noqa: E402
import player_tracking  # noqa: E402
from scripts.gcp import benchmark_l4  # noqa: E402
import video_preprocessor  # noqa: E402
from yolo_pipeline import (  # noqa: E402
    CudaBatchedYoloPoseAdapter,
    _build_indexed_tracker,
    compute_static_letterbox_hw,
)


def _make_mini_video(path: Path, n_frames: int = 10, w: int = 640, h: int = 360) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h)
    )
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((h, w, 3), 35 + (i % 10) * 15, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


class _FakeStaticTrtBackend:
    """Simula AutoBackend con engine TensorRT estático [B, 3, H_net, W_net] en CPU."""

    def __init__(self, model_source, *, device, fp16=True):
        self.model_source = model_source
        self.device = device
        self.fp16 = False  # En pruebas CPU mantenemos float32 para exactitud con ops
        self.format = "engine"
        self.names = {0: "person"}
        self.kpt_shape = (17, 3)
        self.end2end = True
        self.stride = 32
        self.dynamic = False
        self.recorded_shapes: list[tuple[int, ...]] = []
        # Reutilizar un ÚNICO buffer de salida estático (como TensorRTBackend) para probar
        # que CudaBatchedYoloPoseAdapter copia/materializa antes de que el lote k+1 lo sobreescriba.
        self._static_out: torch.Tensor | None = None

    def __call__(self, x: torch.Tensor):
        self.recorded_shapes.append(tuple(x.shape))
        bsz = x.shape[0]
        if self._static_out is None or self._static_out.shape[0] != bsz:
            self._static_out = torch.zeros((bsz, 300, 57), dtype=torch.float32)
        self._static_out.zero_()
        # Medir región interior (fuera del padding 114/255)
        interior = x[:, :, 32:-32, 32:-32].float().mean(dim=(1, 2, 3))
        for b in range(bsz):
            mean_val = float(interior[b].item())
            if mean_val > 1e-4:
                shift = round(mean_val * 30.0, 2)
                x1, y1, x2, y2 = 180.0 + shift, 85.0, 240.0 + shift, 235.0
                self._static_out[b, 0, :6] = torch.tensor(
                    [x1, y1, x2, y2, 0.94, 0.0], dtype=torch.float32
                )
                for k in range(17):
                    self._static_out[b, 0, 6 + 3 * k:6 + 3 * k + 3] = torch.tensor(
                        [195.0 + shift + k, 95.0 + k * 7.0, 0.92], dtype=torch.float32
                    )
            else:
                # Caja fantasma en slots rellenados con ceros: debe ser descartada al rebanar [:n_valid]
                self._static_out[b, 0, :6] = torch.tensor(
                    [5.0, 5.0, 90.0, 190.0, 0.99, 0.0], dtype=torch.float32
                )
        return self._static_out


# ═══════════════════════════════════════════════════════════════════════════════
#  1. Multi-GPU Plan (g2-standard-24: GPU 0 YOLO, GPU 1 VBallNet + Aux + NVENC)
# ═══════════════════════════════════════════════════════════════════════════════

def test_cuda_gpu_plan_single_vs_dual_l4_and_env_overrides(monkeypatch):
    # A. 1x NVIDIA L4 (g2-standard-8): conserva defaults legados (sin -gpu ni device_id)
    fake_1gpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda idx=0: "NVIDIA L4",
        )
    )
    monkeypatch.setattr(device_utils, "_torch", lambda: fake_1gpu)
    plan1 = device_utils.resolve_cuda_gpu_plan("cuda", env={})
    assert plan1["multi_gpu"] is False
    assert plan1["gpu_count"] == 1
    assert plan1["yolo_device"] == "cuda"
    assert plan1["aux_device"] == "cuda"
    assert plan1["vballnet_device_id"] is None
    assert plan1["nvenc_gpu"] is None

    # B. 2x NVIDIA L4 (g2-standard-24): GPU 0 = YOLO, GPU 1 = VBallNet + Aux + NVENC
    fake_2gpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_name=lambda idx=0: f"NVIDIA L4 #{idx}",
        )
    )
    monkeypatch.setattr(device_utils, "_torch", lambda: fake_2gpu)
    plan2 = device_utils.resolve_cuda_gpu_plan("cuda", env={})
    assert plan2["multi_gpu"] is True
    assert plan2["gpu_count"] == 2
    assert plan2["yolo_device"] == "cuda:0"
    assert plan2["aux_device"] == "cuda:1"
    assert plan2["vballnet_device_id"] == 1
    assert plan2["nvenc_gpu"] == 1
    assert plan2["gpu_names"] == ("NVIDIA L4 #0", "NVIDIA L4 #1")

    # C. Overrides explícitos y validación fuera de rango
    plan_swap = device_utils.resolve_cuda_gpu_plan(
        "cuda", env={"CLARA_YOLO_GPU": "1", "CLARA_AUX_GPU": "0", "CLARA_NVENC_GPU": "0"}
    )
    assert plan_swap["yolo_device"] == "cuda:1"
    assert plan_swap["aux_device"] == "cuda:0"
    assert plan_swap["nvenc_gpu"] == 0

    with pytest.raises(ValueError, match="fuera de rango"):
        device_utils.resolve_cuda_gpu_plan("cuda", env={"CLARA_AUX_GPU": "3"})


def test_ort_vballnet_and_nvenc_pin_to_gpu1(monkeypatch, tmp_path):
    # 1. ORT CUDAExecutionProvider recibe {"device_id": "1"} cuando device_id=1
    fake_ort = types.SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    monkeypatch.setattr(device_utils, "_ort", lambda: fake_ort)
    provs_default, opts_default = device_utils.onnx_providers()
    assert provs_default == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert opts_default is None

    provs_g1, opts_g1 = device_utils.onnx_providers(device_id=1)
    assert provs_g1 == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert opts_g1 == [{"device_id": "1"}, {}]

    # 2. VballNetPredictor reenvía ort_device_id=1 a make_ort_session y lo registra en metadata
    seen_ort_kw = {}
    fake_sess = types.SimpleNamespace(
        get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        get_inputs=lambda: [
            types.SimpleNamespace(name="img", shape=[1, 9, 288, 512], type="tensor(float)")
        ],
        get_outputs=lambda: [
            types.SimpleNamespace(name="out", shape=[1, 9, 288, 512], type="tensor(float)")
        ],
    )

    def _fake_make_ort(path, prefer=None, **kw):
        seen_ort_kw.update(kw)
        return fake_sess

    monkeypatch.setattr(ball_vballnet.device_utils, "make_ort_session", _fake_make_ort)
    vb_pred = ball_vballnet.VballNetPredictor("vball.onnx", ort_device_id=1, verbose=False)
    assert seen_ort_kw == {"device_id": 1}
    assert vb_pred.model_metadata()["ort_device_id"] == 1

    # 3. NVENC en detections_adapter y video_preprocessor añade `-gpu 1` solo cuando se pide
    cmd_default = detections_adapter._NvencVideoWriter(
        tmp_path / "a.mp4", 640, 360, 30.0, "/usr/bin/ffmpeg"
    )._build_cmd()
    assert "-gpu" not in cmd_default

    cmd_g1 = detections_adapter._NvencVideoWriter(
        tmp_path / "b.mp4", 640, 360, 30.0, "/usr/bin/ffmpeg", gpu_index=1
    )._build_cmd()
    idx_cv = cmd_g1.index("h264_nvenc")
    assert cmd_g1[idx_cv + 1:idx_cv + 3] == ["-gpu", "1"]

    pp_cmd = video_preprocessor._build_ffmpeg_cmd(
        "/usr/bin/ffmpeg", Path("in.mp4"), Path("out.mp4"), "", "h264_nvenc", nvenc_gpu=1
    )
    pp_idx = pp_cmd.index("h264_nvenc")
    assert pp_cmd[pp_idx + 1:pp_idx + 3] == ["-gpu", "1"]


# ═══════════════════════════════════════════════════════════════════════════════
#  2. Rectangular + Batched TensorRT Engine Cache Key & Export
# ═══════════════════════════════════════════════════════════════════════════════

def test_trt_rectangular_and_batched_cache_keys_and_export(tmp_path, monkeypatch):
    # Legacy square batch=1 conserva exactamente la clave anterior
    k_legacy = clara._build_trt_engine_filename(
        "yolo26x-pose.pt", "NVIDIA L4", 1280, "10.16.1.11"
    )
    assert k_legacy == "yolo26x-pose_nvidia-l4_imgsz1280_fp16_trt10.16.engine"

    k_rect1 = clara._build_trt_engine_filename(
        "yolo26x-pose.pt", "NVIDIA L4", (736, 1280), "10.16.1.11", batch=1
    )
    k_rect4 = clara._build_trt_engine_filename(
        "yolo26x-pose.pt", "NVIDIA L4", (736, 1280), "10.16.1.11", batch=4
    )
    k_sq4 = clara._build_trt_engine_filename(
        "yolo26x-pose.pt", "NVIDIA L4", 1280, "10.16.1.11", batch=4
    )
    assert k_rect1 == "yolo26x-pose_nvidia-l4_imgsz736x1280_fp16_trt10.16.engine"
    assert k_rect4 == "yolo26x-pose_nvidia-l4_imgsz736x1280_b4_fp16_trt10.16.engine"
    assert k_sq4 == "yolo26x-pose_nvidia-l4_imgsz1280_b4_fp16_trt10.16.engine"
    assert len({k_legacy, k_rect1, k_rect4, k_sq4}) == 4

    # Exportación MISS con trt_imgsz_hw=(736, 1280) y trt_batch=4
    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"pt-weights")
    cache_dir = tmp_path / "engines"

    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__version__ = "10.16.1.11"
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA L4")
    monkeypatch.setattr(clara.device_utils, "free_torch_memory", lambda: None)

    export_calls = []

    class _FakeYOLO:
        def __init__(self, path, task=None):
            self.ckpt_path = str(path)
            self.task = task or "pose"

        def to(self, _):
            return self

        def export(self, **kw):
            export_calls.append(dict(kw))
            eng = Path(self.ckpt_path).with_suffix(".engine")
            eng.write_bytes(b"trt-rect-b4")
            return str(eng)

    _, dev, is_trt, eng_path = clara._load_person_model_with_optional_trt(
        str(pose_pt),
        pose_mode="yolo",
        yolo_device="cuda:0",
        yolo_half=True,
        yolo_trt=True,
        imgsz=1280,
        trt_cache_dir=str(cache_dir),
        yolo_cls=_FakeYOLO,
        trt_imgsz_hw=(736, 1280),
        trt_batch=4,
    )
    assert is_trt is True and dev == "cuda:0"
    assert eng_path == cache_dir / k_rect4
    assert export_calls == [{
        "format": "engine",
        "imgsz": [736, 1280],
        "batch": 4,
        "workspace": 4,
        "half": True,
        "device": 0,
        "dynamic": False,
    }]


# ═══════════════════════════════════════════════════════════════════════════════
#  3. CudaBatchedYoloPoseAdapter + 3-Stage Decoupled Overlap + DeepOCSORT Fix
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("dtype,expected", [(np.float32, torch.float32), (np.float16, torch.float16)])
def test_direct_trt_uses_image_binding_for_warmup_and_real_frames(dtype, expected):
    class Backend(_FakeStaticTrtBackend):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # El wrapper puede declarar fp16=False aunque el binding pida half.
            self.backend = types.SimpleNamespace(input_names=["images"], bindings={
                "output0": types.SimpleNamespace(dtype=np.float16),
                "images": types.SimpleNamespace(dtype=np.dtype(dtype), shape=(1, 3, 96, 128)),
            })
            self.received = []

        def __call__(self, x):
            self.received.append(x.dtype)
            return torch.zeros((1, 1, 57))

    model = CudaBatchedYoloPoseAdapter(
        "model_fp16.engine", device="cpu", batch_size=1, fp16=True, backend_cls=Backend,
    )
    assert model.input_source == "binding"
    assert model.fp16 is (expected == torch.float16)
    frame = np.zeros((96, 128, 3), dtype=np.uint8)
    assert model.warmup(frame.shape)
    model.forward_chunk([frame])
    assert model.backend.received == [expected] * 3


def test_trt_input_unsupported_or_missing_is_not_fp16():
    from yolo_pipeline import trt_input_precision
    assert trt_input_precision(None) == (None, None)
    assert trt_input_precision(types.SimpleNamespace(fp16=False)) == ("fp32", "backend.fp16")
    backend = types.SimpleNamespace(fp16=True, bindings={"images": types.SimpleNamespace(dtype=np.int8)})
    with pytest.raises(ValueError, match="no soportado"):
        trt_input_precision(backend)


def test_trt_rejects_autocast_against_fp32_binding():
    class ConflictingBackend(_FakeStaticTrtBackend):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.fp16 = True
            self.bindings = {"images": types.SimpleNamespace(dtype=np.float32)}

    with pytest.raises(ValueError, match="entrada FP32"):
        CudaBatchedYoloPoseAdapter("pose.engine", device="cpu", backend_cls=ConflictingBackend)


def test_cuda_batched_adapter_exact_letterbox_padding_and_decoupled_parity():
    from ultralytics.data.augment import LetterBox

    frames = [np.full((360, 640, 3), 40 + (i % 7) * 20, dtype=np.uint8) for i in range(11)]
    hw = compute_static_letterbox_hw((360, 640), 640, stride=32)
    assert hw == (384, 640)

    # A. Verificar 0.000000 deriva de píxel vs Ultralytics LetterBox
    ad_serial = CudaBatchedYoloPoseAdapter(
        "yolo26x-pose.engine",
        device="cpu",
        batch_size=4,
        imgsz=640,
        static_hw=hw,
        rect=True,
        fp16=False,
        backend_cls=_FakeStaticTrtBackend,
    )
    ad_serial.start_tracker({"tracker_type": "bytetrack", "track_buffer": 30, "match_thresh": 0.8})
    x_batch = ad_serial._prepare_batch_tensor(frames[:4])
    ref_lb = LetterBox(hw, auto=False, stride=32)
    for i in range(4):
        ref_np = ref_lb(image=frames[i])[..., ::-1].copy()
        ref_t = torch.from_numpy(ref_np).permute(2, 0, 1).float() / 255.0
        assert torch.equal(x_batch[i], ref_t), f"Deriva en preprocesado frame {i}"

    # B. Verificar warmup + lote final de 3 con B=4 (descarta caja fantasma y conserva 11 frames)
    assert ad_serial.warmup((360, 640, 3)) is True
    serial_res = ad_serial.track_batch(frames, conf=0.25)
    assert len(serial_res) == 11
    assert all(s == (4, 3, 384, 640) for s in ad_serial.backend.recorded_shapes)
    for i, r in enumerate(serial_res):
        assert r.orig_img is frames[i]
        assert len(r.boxes) == 1 and int(r.boxes.id.item()) == 1
        assert float(r.boxes.xyxy[0, 0].item()) > 150.0  # Sin caja fantasma del padding

    # C. Verificar paridad BIT-IDÉNTICA entre track_batch serial y _ordered_inference 3-etapas
    #    (yolo + assoc + ball concurrentes) y demostrar que assoc corre en su propio hilo
    ad_pipe = CudaBatchedYoloPoseAdapter(
        "yolo26x-pose.engine",
        device="cpu",
        batch_size=4,
        imgsz=640,
        static_hw=hw,
        rect=True,
        fp16=False,
        backend_cls=_FakeStaticTrtBackend,
    )
    ad_pipe.start_tracker({"tracker_type": "bytetrack", "track_buffer": 30, "match_thresh": 0.8})
    ad_pipe.warmup((360, 640, 3))

    thread_ids = {"yolo": set(), "assoc": set(), "ball": set()}
    ball_seen = []

    def _fwd(batch):
        thread_ids["yolo"].add(threading.get_ident())
        time.sleep(0.002)
        return ad_pipe.forward_chunk(batch), 0.002

    def _assoc(preds, batch):
        thread_ids["assoc"].add(threading.get_ident())
        return ad_pipe.finish_track_chunk(preds, batch, 0.25), 0.001

    def _ball(img, idx):
        thread_ids["ball"].add(threading.get_ident())
        ball_seen.append(idx)
        return idx

    it = iter(frames)
    rows = list(
        clara._ordered_inference(
            types.SimpleNamespace(get=it.__next__),
            len(frames),
            4,
            _fwd,
            _ball,
            1,
            finish_track=_assoc,
        )
    )
    ad_serial.close()
    ad_pipe.close()

    assert len(rows) == 11
    assert ball_seen == list(range(11))
    # 3 hilos distintos: yolo (GPU 0), assoc (CPU), ball (GPU 1)
    assert len(thread_ids["yolo"] | thread_ids["assoc"] | thread_ids["ball"]) == 3
    for i, (idx, img, res, fut, _, _, is_start) in enumerate(rows):
        assert idx == i and img is frames[i] and res.orig_img is frames[i]
        assert fut.result() == i
        assert is_start == (i % 4 == 0)
        assert torch.equal(res.boxes.data, serial_res[i].boxes.data)
        assert torch.equal(res.keypoints.data, serial_res[i].keypoints.data)


def test_ordered_inference_decoupled_propagates_errors_cleanly():
    frames = [object() for _ in range(4)]

    # Error en forward (GPU 0)
    it1 = iter(frames)
    with pytest.raises(RuntimeError, match="gpu0 boom"):
        list(
            clara._ordered_inference(
                types.SimpleNamespace(get=it1.__next__),
                4,
                2,
                lambda batch: (_ for _ in ()).throw(RuntimeError("gpu0 boom")),
                None,
                1,
                finish_track=lambda preds, batch: ([], 0.0),
            )
        )

    # Error en assoc (CPU)
    it2 = iter(frames)
    with pytest.raises(RuntimeError, match="assoc boom"):
        list(
            clara._ordered_inference(
                types.SimpleNamespace(get=it2.__next__),
                4,
                2,
                lambda batch: ("preds", 0.01),
                None,
                1,
                finish_track=lambda preds, batch: (_ for _ in ()).throw(RuntimeError("assoc boom")),
            )
        )


def test_indexed_deepocsort_skips_unused_low_conf_reid_and_routes_device(tmp_path, monkeypatch):
    from ultralytics.trackers import deep_oc_sort
    from yolo_pipeline import _IndexedBoxes

    encoder_calls = []

    class _SpyEncoder:
        def __init__(self):
            self.device = torch.device("cpu")
            self.is_pt = False

        def __call__(self, img, dets):
            encoder_calls.append(len(dets))
            return [np.array([1.0, 0.0], dtype=np.float32) for _ in range(len(dets))]

    reid_pt = tmp_path / "yolo26x-cls.pt"
    reid_pt.write_bytes(b"stub")
    _, deep_cfg = player_tracking.deepocsort_config(tmp_path, 60.0, reid_pt)
    spy = _SpyEncoder()
    monkeypatch.setattr(deep_oc_sort, "build_encoder", lambda *a, **kw: spy)

    tracker = _build_indexed_tracker(deep_cfg, reid_device="cuda:1")
    assert str(tracker.encoder.device) == "cuda:1"

    img = np.zeros((160, 160, 3), dtype=np.uint8)
    # 1 detección alta (0.90 >= 0.20) + 2 detecciones bajas (0.14 y 0.16 en (0.10, 0.20))
    boxes = _IndexedBoxes(
        np.array([
            [20.0, 20.0, 60.0, 140.0, 0.90, 0.0],
            [70.0, 20.0, 110.0, 140.0, 0.14, 0.0],
            [115.0, 20.0, 150.0, 140.0, 0.16, 0.0],
        ], dtype=np.float32),
        (160, 160),
    )
    tracks = tracker.update(boxes, img)
    # Con use_byte=False, el encoder ReID SOLO debe ejecutarse UNA vez (sobre la caja alta),
    # jamás una segunda vez desperdiciada sobre las 2 cajas bajas!
    assert encoder_calls == [1]
    assert len(tracks) == 1 and int(tracks[0, -1]) == 0


# ═══════════════════════════════════════════════════════════════════════════════
#  4. End-to-End Dual-GPU g2-standard-24 run & Scouting Attribution Parity Gate
# ═══════════════════════════════════════════════════════════════════════════════

def test_end_to_end_dual_l4_clara_run_and_lucia_cli(tmp_path, monkeypatch):
    video = _make_mini_video(tmp_path / "dual_l4.mp4", n_frames=10, w=640, h=360)
    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"pt-stub")
    vball_onnx = tmp_path / "VballNet.onnx"
    vball_onnx.write_bytes(b"onnx-stub")
    cache_dir = tmp_path / "engines"
    cache_dir.mkdir()
    eng = cache_dir / "yolo26x-pose_nvidia-l4_imgsz384x640_b4_fp16_trt10.16.engine"
    eng.write_bytes(b"trt-engine-stub")

    # Simular g2-standard-24 (2x NVIDIA L4)
    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__version__ = "10.16.1.11"
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(device_utils, "cuda_device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA L4")
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "2x NVIDIA L4")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(clara, "_apply_cuda_thread_caps", lambda _: None)
    monkeypatch.setenv("CLARA_GIT_SHA", "abcdef123456")

    class _FakeYOLOEngineLoader:
        def __init__(self, path, task=None):
            self.ckpt_path = str(path)
            self.task = task or "pose"

    seen = {"vball_dev": None, "nvenc_gpu": None, "adapter_dev": None, "adapter_reid": None}

    orig_adapter_cls = CudaBatchedYoloPoseAdapter

    class _TestCudaAdapter(orig_adapter_cls):
        def __init__(self, model_source, **kw):
            seen["adapter_dev"] = str(kw.get("device"))
            seen["adapter_reid"] = kw.get("reid_device")
            kw["device"] = "cpu"
            kw["fp16"] = False
            kw["backend_cls"] = _FakeStaticTrtBackend
            super().__init__(model_source, **kw)

    class _FakeVball:
        session = types.SimpleNamespace(
            get_providers=lambda: ["CUDAExecutionProvider"],
            get_inputs=lambda: [types.SimpleNamespace(type="tensor(float)")],
        )

        def __init__(self, model_path, **kw):
            seen["vball_dev"] = kw.get("ort_device_id")
            self.ort_device_id = kw.get("ort_device_id")

        def warmup(self):
            return True

        def update(self, img, idx):
            return {"frame": idx, "x": 300.0 + idx * 2.0, "y": 160.0, "confidence": 0.92}

    def _fake_annotate(vp, tracks_by_id, ball_track, out_p, **kw):
        seen["nvenc_gpu"] = kw.get("nvenc_gpu")
        Path(out_p).write_bytes(b"nvenc-gpu1")
        return str(out_p)

    monkeypatch.setattr(clara, "YOLO", _FakeYOLOEngineLoader)
    import yolo_pipeline as yp
    monkeypatch.setattr(yp, "CudaBatchedYoloPoseAdapter", _TestCudaAdapter)
    monkeypatch.setattr(ball_vballnet, "VballNetPredictor", _FakeVball)
    monkeypatch.setattr(detections_adapter, "annotate_video", _fake_annotate)

    out_dir = tmp_path / "out_dual"
    with redirect_stdout(io.StringIO()) as log:
        clara.run(
            str(video), None, output_dir=str(out_dir),
            stride=1, min_track_samples=2,
            person_model_path=str(pose_pt), person_imgsz=640,
            pose_mode="yolo",
            ball_detector="vballnet", vballnet_model=str(vball_onnx),
            vballnet_cache=False,
            allow_uncalibrated=True, annotate=True, save_diagnostic=False,
            yolo_half=True, yolo_trt=True, trt_cache_dir=str(cache_dir),
            yolo_trt_rect=True, yolo_trt_batch=4,
        )

    assert seen["adapter_dev"] == "cuda:0"
    assert seen["adapter_reid"] == "cuda:1"
    assert seen["vball_dev"] == 1
    assert seen["nvenc_gpu"] == 1
    assert "[Multi-GPU] 2 GPUs CUDA detectadas" in log.getvalue()

    progress = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))
    assert progress["multi_gpu"] is True
    assert progress["gpu_assignment"] == {
        "yolo": "cuda:0",
        "vballnet": "cuda:1",
        "aux": "cuda:1",
        "nvenc_gpu": 1,
        "gpu_count": 2,
    }
    assert progress["yolo_trt_rect"] is True
    assert progress["yolo_trt_batch"] == 4
    assert progress["yolo_static_hw"] == [384, 640]
    assert progress["timing"]["calls"] == {"yolo_track": 3, "vballnet": 10}
    data = json.loads((out_dir / "scouting_data.json").read_text(encoding="utf-8"))
    assert progress["yolo_fp16"] is data["yolo_half"] is False
    assert progress["yolo_input_dtype"] == data["yolo_input_dtype"] == "fp32"
    assert progress["yolo_compute_precision"] is None and progress["yolo_fp16_requested"] is True
    assert data["run"]["modelos"]["pose"]["input_dtype"] == "fp32"
    assert data["run"]["modelos"]["deteccion"]["input_dtype"] == "fp32"
    assert "yolo_half" not in data["run_signature"]["params"]
    assert "entrada=FP32" in log.getvalue() and "TensorRT FP16 activo" not in log.getvalue()

    # CLI lucia_pipeline parsea --yolo-trt-rect y --yolo-trt-batch
    parser = lucia_pipeline._build_argparser()
    parsed = parser.parse_args([str(video), "--yolo-trt-rect", "--yolo-trt-batch", "4"])
    assert parsed.yolo_trt_rect is True and parsed.yolo_trt_batch == 4


def test_scouting_parity_gate_catches_wrong_player_attribution_and_gcp_scripts():
    base_info = {"frames": 1000, "vballnet_raw_sha256": "abc", "fps_final": 24.5, "quality": 74}
    cand_info = dict(base_info, fps_final=48.2, quality=74)

    base_data = {
        "calibrated": True,
        "tracks": [
            {"id": 1, "side": "A", "avg_court_pos_m": [2.0, 4.0], "identity": {"number": 7}},
            {"id": 2, "side": "A", "avg_court_pos_m": [7.0, 4.0], "identity": {"number": 12}},
        ],
        "rallies": [{"id": 1}],
        "touches": [
            {"frame": 100, "track_id": 1, "side": "A"},
            {"frame": 140, "track_id": 2, "side": "A"},
        ],
    }
    # Misma jugadora (#7 y #12) aunque permutaron los track_id internos (101 y 202) -> PASA
    cand_ok = {
        "calibrated": True,
        "tracks": [
            {"id": 101, "side": "A", "avg_court_pos_m": [2.1, 4.0], "identity": {"number": 7}},
            {"id": 202, "side": "A", "avg_court_pos_m": [6.9, 4.0], "identity": {"number": 12}},
        ],
        "rallies": [{"id": 1}],
        "touches": [
            {"frame": 101, "track_id": 101, "side": "A"},
            {"frame": 140, "track_id": 202, "side": "A"},
        ],
    }
    ok_rep = benchmark_l4.compare_scouting_parity((base_info, base_data), (cand_info, cand_ok))
    assert ok_rep["passed"] is True
    assert ok_rep["touch_attribution_agreement_pct"] == 100.0

    # Acredita el remate de #12 a #7 (jugadora equivocada) -> REPRUEBA INMEDIATAMENTE
    cand_wrong_player = {
        **cand_ok,
        "touches": [
            {"frame": 100, "track_id": 101, "side": "A"},
            {"frame": 140, "track_id": 101, "side": "A"},  # Error: debía ser #12 (202)!
        ],
    }
    bad_rep = benchmark_l4.compare_scouting_parity(
        (base_info, base_data), (cand_info, cand_wrong_player)
    )
    assert bad_rep["passed"] is False
    assert bad_rep["touch_attribution_agreement_pct"] == 50.0

    # Verificar scripts GCP para g2-standard-24 (2 Local SSDs obligatorios en GCP) y 1x L4 max
    launch = (ROOT / "scripts" / "gcp" / "launch_match.sh").read_text(encoding="utf-8")
    launch_24 = (ROOT / "scripts" / "gcp" / "launch_match_g2_24.sh").read_text(encoding="utf-8")
    launch_l4 = (ROOT / "scripts" / "gcp" / "launch_match_l4_max.sh").read_text(encoding="utf-8")
    startup = (ROOT / "scripts" / "gcp" / "startup_clara.sh").read_text(encoding="utf-8")
    assert "g2-standard-24) LOCAL_SSD_COUNT=2" in launch
    assert "FALLBACK_ZONES" in launch
    assert "ZONE_RESOURCE_POOL_EXHAUSTED" in launch
    assert "zonesAvailable" in launch
    assert "g2-standard-24" in launch_24
    assert "--yolo-trt-rect" in launch_24 and "--yolo-trt-batch 4" in launch_24
    assert "--vballnet-pred-step 1" in launch_24 and "--stride 1" in launch_24
    assert "--vballnet-trt" in launch_l4 and "--vballnet-batch 4" in launch_l4
    assert "--yolo-trt-rect" in launch_l4 and "--yolo-trt-batch 4" in launch_l4
    assert "GPU_COUNT" in startup and "Multi-GPU" in startup


# ═══════════════════════════════════════════════════════════════════════════════
#  5. Single-L4 Max: VBallNet Batched Windows + TRT FP32 Key/Fallback + Ball Parity
# ═══════════════════════════════════════════════════════════════════════════════

def test_vballnet_update_batch_matches_serial_update_bit_for_bit(monkeypatch):
    monkeypatch.setattr(ball_vballnet, "MODEL_H", 6)
    monkeypatch.setattr(ball_vballnet, "MODEL_W", 10)

    def _run_fn(_, feed):
        x = feed["clip"]
        assert x.dtype == np.float32 and x.flags.c_contiguous
        bsz = x.shape[0]
        out = np.zeros((bsz, 18, 6, 10), dtype=np.float32)
        for b in range(bsz):
            center_px = int(round(float(x[b, 4, 0, 0]) * 255.0))
            if center_px % 2 == 0:
                px = 2 + (center_px % 6)
                out[b, 4, 3, px] = 0.86
                out[b, 4, 3, max(0, px - 1)] = 0.42
                out[b, 4, 3, min(9, px + 1)] = 0.51
                out[b, 13, 3, px] = 0.015
        return [out]

    def _make_sess():
        return types.SimpleNamespace(
            run=_run_fn,
            get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
            get_inputs=lambda: [
                types.SimpleNamespace(name="clip", shape=["batch", 9, 6, 10], type="tensor(float)")
            ],
            get_outputs=lambda: [
                types.SimpleNamespace(name="heatmaps", shape=["batch", 18, 6, 10], type="tensor(float)")
            ],
        )

    monkeypatch.setattr(ball_vballnet.device_utils, "make_ort_session", lambda *a, **kw: _make_sess())

    frames = [np.full((36, 60, 3), i * 5, dtype=np.uint8) for i in range(25)]

    serial = ball_vballnet.VballNetPredictor(
        "VballNetV4c.onnx",
        model_contract=ball_vballnet.CONTRACT_V4C_PROB9_RADIUS9,
        verbose=False,
    )
    serial_dets = []
    for i, f in enumerate(frames):
        d = serial.update(f, i)
        if d is not None:
            serial_dets.append(d)

    batched = ball_vballnet.VballNetPredictor(
        "VballNetV4c.onnx",
        model_contract=ball_vballnet.CONTRACT_V4C_PROB9_RADIUS9,
        batch_size=4,
        verbose=False,
    )
    batched_dets = []
    for start in range(0, len(frames), 4):
        chunk = frames[start:start + 4]
        indices = list(range(start, start + len(chunk)))
        per_frame = batched.update_batch(chunk, indices)
        assert len(per_frame) == len(chunk)
        for dlist in per_frame:
            batched_dets.extend(dlist)
    batched.close()

    assert batched_dets == serial_dets
    assert batched.admitted_frames == serial.admitted_frames == 25
    assert batched.eligible_frames == serial.eligible_frames == 17
    assert batched.distinct_detections == serial.distinct_detections
    # En vez de 17 forwards individuales (batch=1), ejecutó solo 5 forwards batched!
    assert serial.forward_calls == 17
    assert batched.forward_calls == 5

    # Clave de caché TRT FP32 de VBallNet y fallback limpio si TRT/CUDA no está disponible
    key = ball_vballnet._build_vballnet_trt_engine_filename(
        "VballNetV4c.onnx", "NVIDIA L4", "10.16.1.11", max_batch=4, file_sha256="8eea11cc9999"
    )
    assert key == "VballNetV4c_8eea11cc_nvidia-l4_b4_fp32_trt10.16.engine"
    fb = ball_vballnet.VballNetPredictor(
        "VballNetV4c.onnx",
        model_contract=ball_vballnet.CONTRACT_V4C_PROB9_RADIUS9,
        use_trt=True,
        batch_size=4,
        verbose=False,
    )
    assert fb.trt_active is False
    fb.close()


def test_ordered_inference_batched_ball_and_trt_ball_parity_gate():
    frames = [object() for _ in range(10)]
    it = iter(frames)
    ball_batches = []

    def _ball_batch(chunk, start_idx):
        ball_batches.append((start_idx, len(chunk)))
        return [[start_idx + j] for j in range(len(chunk))], 0.004

    rows = list(
        clara._ordered_inference(
            types.SimpleNamespace(get=it.__next__),
            10,
            4,
            lambda batch: (batch, 0.01),
            lambda img, i: ([i], 0.001),
            1,
            finish_track=lambda preds, batch: (
                [types.SimpleNamespace(orig_img=img) for img in batch],
                0.005,
            ),
            detect_ball_batch=_ball_batch,
        )
    )
    assert len(rows) == 10
    assert ball_batches == [(0, 4), (4, 4), (8, 2)]
    for i, (idx, img, res, fut, _, _, _) in enumerate(rows):
        assert idx == i and img is frames[i] and res.orig_img is frames[i]
        dets, dt = fut.result()
        assert dets == [i] and dt > 0

    # Gate de paridad espacial de balón cuando vballnet_trt=True
    base_info = {"frames": 100, "vballnet_raw_sha256": "aaa", "fps_final": 25.0, "quality": 72}
    cand_info = {"frames": 100, "vballnet_raw_sha256": "bbb", "fps_final": 52.0, "quality": 72, "vballnet_trt": True}
    ball_base = [{"frame": f, "img_x": 200.0 + f, "img_y": 150.0} for f in range(50)]
    ball_trt_ok = [{"frame": f, "img_x": 200.05 + f, "img_y": 150.02} for f in range(50)]
    ball_trt_bad = [{"frame": f, "img_x": 215.0 + f, "img_y": 150.0} for f in range(50)]
    base_d = {"tracks": [], "rallies": [], "touches": [], "ball_track": ball_base}
    ok_rep = benchmark_l4.compare_scouting_parity((base_info, base_d), (cand_info, {**base_d, "ball_track": ball_trt_ok}))
    assert ok_rep["passed"] is True and ok_rep["ball_frame_recall_pct"] == 100.0
    assert ok_rep["ball_median_err_px"] < 0.1
    bad_rep = benchmark_l4.compare_scouting_parity((base_info, base_d), (cand_info, {**base_d, "ball_track": ball_trt_bad}))
    assert bad_rep["passed"] is False and bad_rep["vballnet_ok"] is False

    # CLI lucia_pipeline parsea --vballnet-trt y --vballnet-batch
    parsed = lucia_pipeline._build_argparser().parse_args(
        ["match.mp4", "--vballnet-trt", "--vballnet-batch", "4"]
    )
    assert parsed.vballnet_trt is True and parsed.vballnet_batch == 4

