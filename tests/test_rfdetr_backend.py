"""RF-DETR en CLARA. Detecciones sintéticas, ByteTrack real, sin pesos ni red."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import clara
import lucia_pipeline
import rfdetr_backend as rf


def pose_result(scores=(0.94,)):
    n = len(scores)
    xyxy = np.array([[220 + 80*i, 80, 275 + 80*i, 220] for i in range(n)],
                    dtype=np.float32).reshape(n, 4)
    xy = np.zeros((n, 17, 2), dtype=np.float32)
    xy[:, :, 0] = xyxy[:, 0, None] + 20
    xy[:, :, 1] = 120
    return SimpleNamespace(xy=xy, detection_confidence=np.array(scores),
                           keypoint_confidence=np.full((n, 17), 0.9),
                           data={"xyxy": xyxy})


def fake_models(tmp_path, monkeypatch):
    weights = tmp_path / "pose.pth"
    weights.write_bytes(b"pose")
    ball = tmp_path / "volleyball.pth"
    ball.write_bytes(b"ball")
    pose = SimpleNamespace(model_config=SimpleNamespace(pretrain_weights=str(weights)),
                           predict=lambda rgb, **kw: pose_result())
    detector = SimpleNamespace(
        model_config=SimpleNamespace(pretrain_weights=str(ball), resolution=704),
        class_names=["volleyball"],
        predict=lambda rgb, **kw: SimpleNamespace(
            xyxy=np.array([[100, 120, 112, 132]]), class_id=np.array([0]),
            confidence=np.array([0.88])),
    )
    package = SimpleNamespace(RFDETRKeypointPreview=lambda **kw: pose,
                              from_checkpoint=lambda path, **kw: detector)
    monkeypatch.setattr(rf, "_package", lambda: package)
    monkeypatch.setattr(rf, "version", lambda name: "test")
    return pose, detector, ball


def test_preserve_index_across_bytetrack_confidence_split(tmp_path, monkeypatch):
    model, _, _ = fake_models(tmp_path, monkeypatch)
    pose = rf.RFDetrPose(None, 888, "cpu")
    cfg = clara.build_runtime_tracker_cfg(
        ROOT / "src/bytetrack_clara.yaml", tmp_path, 60, buffer_s=0.75, match_thresh=0.75)
    pose.start_tracker(yaml.safe_load(Path(cfg).read_text(encoding="utf-8")))
    assert pose.tracker.args.track_buffer == 45
    assert pose.tracker.args.match_thresh == 0.75
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[0, 0] = [10, 20, 30]
    responses = iter([pose_result((0.20, 0.96)), pose_result(())])

    def predict(rgb, **kw):
        assert rgb[0, 0].tolist() == [30, 20, 10]
        assert kw == {"threshold": 0.1, "shape": (888, 888), "include_source_image": False}
        return next(responses)

    model.predict = predict
    result = pose.track_frame(frame, 0.1)
    assert len(result.boxes) == 1 and result.boxes.id.item() > 0
    assert result.boxes.xyxy[0, 0].item() == pytest.approx(300)
    xy, conf = clara._extract_frame_yolo_keypoints(result)
    entry = clara._build_yolo_pose_entry(xy, conf, 0)
    assert entry["kp"][9] == [320.0, 120.0]
    assert entry["sc"][9] == pytest.approx(0.9)
    assert result.boxes.conf.item() == pytest.approx(0.96)
    empty = pose.track_frame(frame, 0.1)
    assert len(empty.boxes) == 0 and pose.tracker.frame_id == 2
    assert clara._extract_frame_yolo_keypoints(empty) == (None, None)


def test_reordered_tracks_and_bad_associations():
    frame = np.zeros((360, 640, 3), np.uint8)
    r = pose_result((0.9, 0.8))
    rows = [[300, 80, 355, 220, 71, 0.8, 0, 1], [220, 80, 275, 220, 13, 0.9, 0, 0]]
    result = rf._tracked_frame(frame, rows, r.xy, r.keypoint_confidence)
    assert result.boxes.id.tolist() == [71, 13]
    assert result.keypoints.xy[:, 10, 0].tolist() == [320, 240]
    for index in (-1, 0, 0.5, 2):
        rows[0][-1] = index
        with pytest.raises(ValueError, match="Índice"):
            rf._tracked_frame(frame, rows, r.xy, r.keypoint_confidence)


def test_reject_incompatible_keypoints(tmp_path, monkeypatch):
    model, _, _ = fake_models(tmp_path, monkeypatch)
    pose = rf.RFDetrPose(None, 576, "cpu")
    result = pose_result()
    model.predict = lambda *a, **kw: result
    result.keypoint_confidence[0, 9] = np.nan
    with pytest.raises(ValueError, match="keypoint_confidence"):
        pose.track_frame(np.zeros((90, 160, 3), np.uint8), 0.1)
    result.xy = result.xy[:, :16]
    with pytest.raises(ValueError, match="xy"):
        pose.track_frame(np.zeros((90, 160, 3), np.uint8), 0.1)


def test_ball_requires_specialized_weights(tmp_path, monkeypatch):
    _, detector, weights = fake_models(tmp_path, monkeypatch)
    ball = rf.RFDetrBall(weights, "cpu")
    assert ball.shape == (704, 704)
    xy, scores = ball.detect(np.zeros((360, 640, 3), np.uint8), 0.1)
    assert xy.tolist() == [[100, 120, 112, 132]]
    assert scores == pytest.approx([0.88])
    for labels in (["person", "sports ball"], ["person"], []):
        detector.class_names = labels
        with pytest.raises(ValueError, match="única clase"):
            rf.RFDetrBall(weights, "cpu")


@pytest.mark.parametrize("kwargs, message", [
    (dict(pose_mode="rfdetr"), "separado"),
    (dict(pose_mode="rfdetr", yolo_trt=True), "FP32"),
    (dict(pose_mode="rfdetr", person_imgsz=1280), "576"),
    (dict(pose_mode="rfdetr", yolo_group_size=3), "group-size"),
    (dict(ball_detector="rfdetr"), "ball-model"),
    (dict(ball_detector="rfdetr", ball_model_path="wrong.pt"), "pth"),
])
def test_reject_before_video(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        clara.run("missing.mp4", None, output_dir=tmp_path, **kwargs)


@pytest.mark.parametrize("size", [None, 888])
def test_cli_forwarding_and_signatures(tmp_path, monkeypatch, size):
    parser = lucia_pipeline._build_argparser()
    args = parser.parse_args(["match.mp4", "--pose", "rfdetr", "--ball-detector", "vballnet"]
                             + (["--imgsz", str(size)] if size else []))
    assert parser.parse_args(["match.mp4", "--ball-detector", "rfdetr"]).ball_detector == "rfdetr"
    captured = {}
    monkeypatch.setattr(lucia_pipeline.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", lambda path, **kw: {
        "processed_path": path, "imgsz": 1920, "was_processed": False,
        "original_info": {"width": 1920, "height": 1080},
    })
    monkeypatch.setattr(clara, "run", lambda *a, **kw: captured.update(kw))
    lucia_pipeline.ingest_match(tmp_path / "match.mp4", output_dir=str(tmp_path), mode="scouting",
                                pose_mode=args.pose, ball_detector=args.ball_detector,
                                imgsz_override=args.imgsz_override, stride=1)
    assert captured["pose_mode"] == "rfdetr" and captured["person_model_path"] is None
    assert captured["person_imgsz"] == (size or 576)
    assert not captured["yolo_half"] and not captured["yolo_trt"]
    params = ("vballnet", 0.5, 1, 1, 0.1, 0.4)
    assert "rfdetr_imgsz" not in clara.signature_params(*params, pose_mode="yolo")
    assert clara.signature_params(*params, pose_mode="rfdetr", rfdetr_imgsz=size)["rfdetr_imgsz"] == (size or 576)


def test_native_backends_in_pipeline(tmp_path, monkeypatch):
    _, _, ball = fake_models(tmp_path, monkeypatch)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"test")
    out = tmp_path / "out"

    class Capture:
        def __init__(self, path):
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

    monkeypatch.setattr(clara.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(clara, "YOLO", lambda *a, **kw: pytest.fail("YOLO inesperado"))
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "test")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cpu")
    monkeypatch.setenv("CLARA_GIT_SHA", "0123456789ab")
    clara.run(str(video), None, output_dir=out, stride=2, allow_uncalibrated=True,
              pose_mode="rfdetr", person_imgsz=888, pose_stride=2,
              ball_detector="rfdetr", ball_model_path=str(ball), min_track_samples=2,
              annotate=False, save_diagnostic=False)
    data = json.loads((out / "scouting_data.json").read_text(encoding="utf-8"))
    calls = data["timing"]["calls"]
    assert calls["rfdetr_track"] == 11 and calls["rfdetr_ball"] == 6
    assert "yolo_track" not in calls and calls["vballnet"] == 0
    models = data["run"]["modelos"]
    assert models["pose"]["input_shape"] == [888, 888]
    assert models["pose"]["checkpoint_sha256"] == models["deteccion"]["checkpoint_sha256"]
    assert models["ball"]["checkpoint_sha256"] != models["pose"]["checkpoint_sha256"]
    assert data["ball_metrics"]["raw_unique_frames"] == 6
    raw = json.loads((out / "raw_tracks.json").read_text(encoding="utf-8"))
    samples, = raw.values()
    assert [s["frame"] for s in samples if "pose" in s] == [0, 4, 8]
