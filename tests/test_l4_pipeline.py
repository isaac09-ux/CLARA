"""Regresiones de la ruta L4, sin descargar pesos ni ejecutar redes."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import clara
import lucia_pipeline
from scripts.gcp import benchmark_l4


def test_ordered_inference_tail_and_temporal_stride():
    images = [object() for _ in range(11)]
    source = iter(images)
    calls, ball_frames = [], []

    def track(group):
        calls.append(list(group))
        return [SimpleNamespace(orig_img=img) for img in group], len(group) * 0.25

    def ball(img, i):
        assert img is images[i]
        ball_frames.append(i)
        return i

    rows = clara._ordered_inference(SimpleNamespace(get=source.__next__), 11, 4, track, ball, 2)
    for i, (idx, frame, result, future, _, seconds, start) in enumerate(rows):
        assert idx == i and frame is images[i] and result.orig_img is frame
        assert (future.result() if future else None) == (i if i % 2 == 0 else None)
        assert seconds == 0.25
        assert start == (i % 4 == 0)
    assert calls == [images[:4], images[4:8], images[8:]]
    assert ball_frames == list(range(0, 11, 2))


@pytest.mark.parametrize("fault", ["order", "missing", "decode", "exception"])
def test_incomplete_inference_fails(fault):
    frames = iter([object(), None if fault == "decode" else object()])

    def track(group):
        if fault == "exception":
            raise RuntimeError("inference failed")
        keep = group[::-1] if fault == "order" else group[:1]
        return [SimpleNamespace(orig_img=img) for img in keep], 0.1

    with pytest.raises(RuntimeError):
        list(clara._ordered_inference(SimpleNamespace(get=frames.__next__), 2, 4, track, None, 1))


def test_group_keeps_network_batch_one_and_uses_only_predictions(monkeypatch):
    import torch
    from yolo_pipeline import PosePredictor, SequentialPosePredictor

    seen = []

    def forward(self, x):
        seen.append(tuple(x.shape))
        return [x + 1, {"aux": x}]

    monkeypatch.setattr(PosePredictor, "inference", forward)
    predictor = object.__new__(SequentialPosePredictor)
    predictor.model = SimpleNamespace(end2end=True)
    predictor.dataset = SimpleNamespace(mode="image")
    x = torch.arange(12).reshape(4, 3, 1, 1)
    predictor.args = SimpleNamespace(mode="predict")
    assert torch.equal(predictor.inference(x[:1]), x[:1] + 1)
    assert not hasattr(predictor, "trackers")
    predictor.args.mode = "track"
    with pytest.raises(RuntimeError, match="ByteTrack"):
        predictor.inference(x)
    predictor.trackers = [object()]
    assert torch.equal(predictor.inference(x), x + 1)
    assert seen == [(1, 3, 1, 1)] * 5
    predictor.trackers.append(object())
    with pytest.raises(RuntimeError, match="ByteTrack"):
        predictor.inference(x)


@pytest.mark.parametrize("drift", [False, True])
def test_graph_requires_exact_equality_on_two_different_images(monkeypatch, drift):
    import torch
    import yolo_pipeline as yp

    frames = torch.arange(4, dtype=torch.float16).reshape(4, 1, 1, 1)
    group = SimpleNamespace(is_cuda=True, split=frames.split)
    monkeypatch.setattr(yp.PosePredictor, "inference", lambda self, x: [x + 1, None])
    replayed = []

    def capture(forward, sample):
        def replay(x):
            replayed.append(x.item())
            return forward(sample if drift else x)[0]
        return replay

    monkeypatch.setattr(yp, "_SingleFrameGraph", capture)
    predictor = object.__new__(yp.SequentialPosePredictor)
    predictor.model = SimpleNamespace(end2end=True)
    predictor.dataset = SimpleNamespace(mode="image")
    predictor.args = SimpleNamespace(mode="track")
    predictor.trackers = [object()]
    for _ in range(2):
        assert torch.equal(predictor.inference(group), frames + 1)
    assert (predictor.graph is None) == drift
    assert replayed == [0, 1] + ([] if drift else [0, 1, 2, 3] * 2)


def test_vball_window_matches_stack_over_multiple_wraps(monkeypatch):
    import ball_vballnet as vb

    monkeypatch.setattr(vb, "MODEL_H", 3)
    monkeypatch.setattr(vb, "MODEL_W", 5)
    planes = []

    def infer(_, feed):
        x = feed["img"]
        assert x.dtype == np.float32 and x.flags.c_contiguous
        np.testing.assert_array_equal(x, np.stack(planes[-9:])[None])
        return [np.ones_like(x)]

    session = SimpleNamespace(
        run=infer,
        get_providers=lambda: ["CPUExecutionProvider"],
        get_inputs=lambda: [
            SimpleNamespace(name="img", shape=[1, 9, 3, 5], type="tensor(float)")
        ],
        get_outputs=lambda: [
            SimpleNamespace(name="activation_6", shape=[1, 9, 3, 5], type="tensor(float)")
        ],
    )
    monkeypatch.setattr(vb.device_utils, "make_ort_session", lambda *a, **kw: session)
    predictor = vb.VballNetPredictor("test.onnx")
    for i in range(32):
        frame = np.full((6, 10, 3), i, dtype=np.uint8)
        planes.append(vb._preprocess_frame(frame))
        result = predictor.update(frame, i * 3)
        if i < 8:
            assert result is None
        else:
            assert result["frame"] == (i - 4) * 3


def test_raw_tracks_compact_matches_previous_bytes(tmp_path):
    sample = {"frame": 3, "pose": {"kp": [[15.25, 2.0]]}, "conf": 0.9021}
    tracks = {42: [sample] * 50_001, 44: [dict(sample, vit_emb=np.ones(2))], 45: []}
    path = tmp_path / "raw_tracks.json"
    clara._write_raw_tracks(path, tracks)
    expected = json.dumps({"42": tracks[42], "44": [sample], "45": []}, separators=(",", ":"))
    assert path.read_bytes() == expected.encode()
    assert "vit_emb" in tracks[44][0]


def test_lucia_forwards_group_without_changing_cuda_defaults(monkeypatch, tmp_path):
    parser = lucia_pipeline._build_argparser()
    assert parser.parse_args(["match.mp4"]).yolo_group_size == 1
    group = parser.parse_args(["match.mp4", "--yolo-group-size", "4"]).yolo_group_size
    monkeypatch.setattr(lucia_pipeline.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", lambda vp, **kw: {
        "processed_path": vp, "imgsz": 1920, "was_processed": False,
        "original_info": {"width": 1920, "height": 1080},
    })
    kwargs = {}
    monkeypatch.setattr(clara, "run", lambda *a, **kw: kwargs.update(kw))
    lucia_pipeline.ingest_match(
        tmp_path / "match.mp4", output_dir=str(tmp_path), mode="scouting",
        ball_detector="vballnet", yolo_group_size=group, stride=1,
    )
    assert kwargs["yolo_group_size"] == 4
    assert kwargs["person_model_path"] == "yolo26x-pose.pt"
    assert kwargs["yolo_half"] and kwargs["person_imgsz"] == 1920
    assert kwargs["pose_stride"] == kwargs["vballnet_stride"] == 1


def test_benchmark_requires_exact_outputs_and_strict_final_fps():
    info = {"frames": 10800, "raw_sha256": "raw", "vballnet_raw_sha256": "raw_ball",
            "fps_final": 23.7}
    data = {"tracks": [31], "ball_track": [1], "quality_score": 75}
    a = (info, data)
    fast = dict(info, fps_final=30.001)
    assert benchmark_l4.compare(a, (fast, data))["passed"]
    for other in [dict(fast, fps_final=30), dict(fast, raw_sha256="changed"),
                  dict(fast, vballnet_raw_sha256="changed"), dict(fast, frames=10799)]:
        assert not benchmark_l4.compare(a, (other, data))["passed"]
    for key in data:
        assert not benchmark_l4.compare(a, (fast, dict(data, **{key: None})))["passed"]


def test_grouped_run_no_cache_and_benchmark_parity(tmp_path, monkeypatch, capsys):
    import torch
    import ball_vballnet as vb
    import yolo_pipeline as yp

    synced = []
    cuda = SimpleNamespace(is_available=lambda: True, synchronize=synced.append)
    monkeypatch.setattr(yp, "torch", SimpleNamespace(cuda=cuda))

    video, pose, ball = (tmp_path / name for name in ("test.mp4", "yolo26x-pose.pt", "ball.onnx"))
    for p in (video, pose, ball):
        p.write_bytes(b"test")

    class Capture:
        def __init__(self, _):
            self.frames = iter(np.full((360, 640, 3), i, np.uint8) for i in range(11))

        def isOpened(self):
            return True

        def get(self, key):
            return {3: 640, 4: 360, 5: 60, 7: 11}[key]

        def read(self):
            frame = next(self.frames, None)
            return frame is not None, frame

        def release(self):
            pass

    class Pose:
        task = "pose"

        def __init__(self, path):
            self.ckpt_path = path
            self.i = 0
            self.warmup_calls = []

        def to(self, _):
            return self

        def predict(self, imgs, **kw):
            self.predictor = SimpleNamespace(device="cuda:0", model=SimpleNamespace(fp16=True))
            self.warmup_calls.append((imgs, kw))

        def track(self, imgs, **kw):
            assert synced == ["cuda"] and len(self.warmup_calls) == 2
            first, options = self.warmup_calls[0]
            assert options == {k: v for k, v in kw.items() if k not in ("tracker", "persist")}
            if isinstance(imgs, list):
                assert options["predictor"] is yp.SequentialPosePredictor
                assert len(first) == 2 and not np.array_equal(first[0], first[1])
            assert kw["persist"] and kw["imgsz"] == 1280 and kw["classes"] == [0]
            results = []
            for img in imgs if isinstance(imgs, list) else [imgs]:
                assert img[0, 0, 0] == self.i
                boxes = SimpleNamespace(cls=torch.tensor([0]), conf=torch.tensor([0.9]),
                                        xyxy=torch.tensor([[220., 80., 275., 220.]]), id=torch.tensor([7]))
                kp = SimpleNamespace(xy=np.full((1, 17, 2), 210.0 + self.i),
                                     conf=np.full((1, 17), 0.9))
                results.append(SimpleNamespace(orig_img=img, boxes=boxes, keypoints=kp))
                self.i += 1
            return results

    class Ball:
        session = SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"],
                                  get_inputs=lambda: [SimpleNamespace(type="tensor(float)")])

        def __init__(self, *a, **kw):
            self.i = 0

        def update(self, img, i):
            assert img[0, 0, 0] == i == self.i
            self.i += 1
            return {"frame": i, "x": 201.0 + 4 * i, "y": 155.0, "confidence": 0.93}

    monkeypatch.setattr(clara.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(clara, "YOLO", Pose)
    monkeypatch.setattr(vb, "VballNetPredictor", Ball)
    for fn in ("_load_vballnet_cache", "_save_vballnet_cache"):
        monkeypatch.setattr(clara, fn, lambda *a, **kw: pytest.fail("no debe acceder al caché"))
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CUDA test")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(clara, "_apply_cuda_thread_caps", lambda _: None)
    monkeypatch.setenv("CLARA_GIT_SHA", "0123456789ab")
    results = []
    for group in (1, 4):
        synced.clear()
        dest = tmp_path / str(group)
        clara.run(str(video), None, output_dir=dest, stride=1, allow_uncalibrated=True,
                  person_model_path=str(pose), pose_mode="yolo", yolo_half=True,
                  yolo_group_size=group, ball_detector="vballnet", vballnet_model=str(ball),
                  vballnet_cache=False, person_imgsz=1280, min_track_samples=2,
                  annotate=False, save_diagnostic=False)
        progress = [s for s in capsys.readouterr().out.splitlines() if s.startswith("[progreso]")]
        assert progress[0].startswith(f"[progreso] {group}/11 ")
        results.append(benchmark_l4._measure(dest, group, 2.0, False))
    assert benchmark_l4.compare(*results)["exact_match"]
    assert results[1][0]["timing"]["calls"] == {"yolo_track": 3, "vballnet": 11}
    assert "rtmpose" not in results[1][0]["timing"]["calls"]
    assert "rtmpose" not in results[1][0]["timing"]["ms_per_frame"]
    with pytest.raises(ValueError, match="yolo_group_size"):
        clara.run(str(video), None, output_dir=dest, yolo_group_size=0)
