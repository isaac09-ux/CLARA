"""Tests del flujo --mode scouting sin calibración en lucia_pipeline.py."""
import argparse
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lucia_pipeline  # noqa: E402


def _fake_prep(video_path, skip_preprocess=False):
    return {
        "processed_path": Path(video_path),
        "imgsz": 640,
        "was_processed": False,
        "original_info": {
            "width": 1920,
            "height": 1080,
            "duration": 180.0,
            "fps": 30.0,
            "codec": "h264",
            "size_mb": 42.0,
        },
    }


def test_scouting_without_calibration_runs_full_cv_pass(tmp_path, monkeypatch):
    """--mode scouting sin cal.json NO debe salir en diagnóstico metadata-only;
    debe invocar clara.run(..., allow_uncalibrated=True) y generar scouting_rival.json."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", _fake_prep)

    captured = {}

    def fake_clara_run(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        scouting = {
            "calibrated": False,
            "frame_size_px": [1920, 1080],
            "court_size_m": None,
            "half_court": False,
            "net_y": None,
            "quality_score": 45,
            "rallies": [{"start_frame": 10, "end_frame": 100, "duration_s": 3.0}],
            "tracks": [
                {
                    "id": 1, "samples": 40, "seconds_tracked": 6.5,
                    "reliability": "media", "distance_m": None,
                    "avg_speed_m_per_s": None, "side": None, "team": None,
                    "dominant_zone": None, "zone_profile_pct": {},
                    "avg_court_pos_m": None, "avg_img_pos_px": [400.0, 700.0],
                    "pose_stats": {"samples_with_pose": 30, "torso_lean_deg_avg": 12.4},
                },
                {
                    "id": 2, "samples": 55, "seconds_tracked": 9.0,
                    "reliability": "alta", "distance_m": None,
                    "avg_speed_m_per_s": None, "side": None, "team": None,
                    "dominant_zone": None, "zone_profile_pct": {},
                    "avg_court_pos_m": None, "avg_img_pos_px": [1500.0, 680.0],
                    "pose_stats": None,
                },
            ],
            "track_samples": [
                {"id": 1, "samples": [{"frame": 0, "court_x": None, "court_y": None, "bbox": [350, 500, 450, 700]}]},
                {"id": 2, "samples": [{"frame": 0, "court_x": None, "court_y": None, "bbox": [1450, 480, 1550, 680]}]},
            ],
        }
        (out_dir / "scouting_data.json").write_text(json.dumps(scouting), encoding="utf-8")
        return scouting

    fake_clara_mod = types.ModuleType("clara")
    fake_clara_mod.run = fake_clara_run
    monkeypatch.setitem(sys.modules, "clara", fake_clara_mod)

    args = argparse.Namespace(
        calibration=None, court_model=None, court_seg_model=None,
        court_sam=None, force=False,
    )
    lucia_pipeline._validate_calibration_input(args, mode="scouting")
    assert args.force is True

    result = lucia_pipeline.ingest_match(
        video_path=video,
        calibration_path=None,
        output_dir=str(out_dir),
        person_model_path="yolo26x.pt",
        ball_detector="vballnet",
        vballnet_model="VballNet.onnx",
        pose_mode="rtmlib",
        track_court=True,
        use_roi=True,
        force=args.force,
        mode="scouting",
    )

    assert "kwargs" in captured, "clara.run() no fue invocado en modo scouting sin cal"
    assert captured["kwargs"]["allow_uncalibrated"] is True
    assert captured["kwargs"]["use_roi"] is False
    assert captured["kwargs"]["track_court"] is False
    assert captured["kwargs"]["person_model_path"] == "yolo26x.pt"
    assert captured["kwargs"]["ball_detector"] == "vballnet"
    assert captured["kwargs"]["pose_mode"] == "rtmlib"
    assert result["calibration_source"] is None
    assert result["force_no_cal"] is True

    rival_path = Path(result["scouting_report_path"])
    assert rival_path.exists()
    report = json.loads(rival_path.read_text(encoding="utf-8"))
    assert report["venue"]["calibrated"] is False
    assert report["venue"]["forced"] is True
    assert "1" in report["team_a"]["metrics_per_player"]
    assert "2" in report["team_b"]["metrics_per_player"]
    assert report["team_a"]["metrics_per_player"]["1"]["pose_stats"]["samples_with_pose"] == 30


def test_normal_mode_force_without_calibration_remains_metadata_only(tmp_path, monkeypatch):
    """--mode normal --force sin cal conserva el diagnóstico rápido sin llamar clara.run()."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", _fake_prep)
    monkeypatch.setattr(lucia_pipeline, "get_video_info", lambda p: _fake_prep(p)["original_info"])

    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("clara.run no debe correr en --mode normal --force sin cal")

    fake_clara_mod = types.ModuleType("clara")
    fake_clara_mod.run = fail_if_called
    monkeypatch.setitem(sys.modules, "clara", fake_clara_mod)

    result = lucia_pipeline.ingest_match(
        video_path=video,
        calibration_path=None,
        output_dir=str(tmp_path / "out"),
        force=True,
        mode="normal",
    )
    assert called is False
    assert result["force_no_cal"] is True
    assert result["calibration_source"] is None


def test_clara_run_uncalibrated_end_to_end(tmp_path, monkeypatch):
    """Ejecuta el src/clara.run() REAL con allow_uncalibrated=True sobre un MP4
    sintético (YOLO + VballNet + RTMPose simulados) y verifica que no hay ningún
    crash por None en proyección, stitch, Kalman, trayectoria, rallies, pose,
    proveniencia ni _build_scouting_report."""
    import cv2
    import numpy as np

    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    # Crear video MP4 sintético de 20 frames (640x360 @ 60fps)
    video = tmp_path / "synth.mp4"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (640, 360)
    )
    assert writer.isOpened()
    for i in range(20):
        frame = np.full((360, 640, 3), 40, dtype=np.uint8)
        cv2.circle(frame, (100 + i * 15, 180 - int(0.4 * (i - 10) ** 2)), 8, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    # Checkpoints falsos reales en disco para sha256_archivo de run_provenance
    fake_yolo_pt = tmp_path / "yolo26x.pt"
    fake_yolo_pt.write_bytes(b"fake-yolo26x-weights")
    fake_vball_onnx = tmp_path / "VballNet.onnx"
    fake_vball_onnx.write_bytes(b"fake-vballnet-onnx")

    # Importar clara (si torch/ultralytics falla en sandbox Windows, stubear solo ultralytics)
    if "clara" in sys.modules and not hasattr(sys.modules["clara"], "stitch_tracks"):
        monkeypatch.delitem(sys.modules, "clara", raising=False)
    try:
        import clara
    except OSError:
        fake_ultra = types.ModuleType("ultralytics")
        fake_ultra.__version__ = "8.4.0-test"
        fake_ultra.YOLO = object
        monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
        monkeypatch.delitem(sys.modules, "clara", raising=False)
        import clara

    # Stub ultralytics.__version__ si fue importado como mock
    if "ultralytics" not in sys.modules:
        fake_ultra = types.ModuleType("ultralytics")
        fake_ultra.__version__ = "8.4.0-test"
        monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)

    # Fake tensors estilo ultralytics Results.boxes
    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        def int(self):
            return _FakeTensor(self._arr.astype(np.int64))

        def cpu(self):
            return self

        def tolist(self):
            return self._arr.tolist()

        def numpy(self):
            return self._arr

    class _FakeBoxes:
        def __init__(self, frame_idx):
            # Dos jugadoras (izq y der); la jugadora 1 cambia de ID (1 -> 11) en frame 10
            # para ejercitar el pixel-fallback de stitch_tracks sin calibración.
            tid_left = 1 if frame_idx < 10 else 11
            self.cls = _FakeTensor([0, 0])
            self.xyxy = _FakeTensor([
                [120.0 + frame_idx * 1.5, 140.0, 170.0 + frame_idx * 1.5, 290.0],
                [460.0, 135.0, 510.0, 285.0],
            ])
            self.conf = _FakeTensor([0.92, 0.88])
            self.id = _FakeTensor([tid_left, 2])

    class _FakeRes:
        def __init__(self, frame_idx):
            self.boxes = _FakeBoxes(frame_idx)

    tracker_paths = set()

    class _FakeYOLO:
        def __init__(self, weights):
            self.ckpt_path = str(weights)
            self._n = 0

        def to(self, dev):
            return self

        def track(self, frame, **kwargs):
            tracker_paths.add(kwargs["tracker"])
            idx = self._n
            self._n += 1
            return [_FakeRes(idx)]

    class _FakeVballNet:
        def __init__(self, model_path, threshold=0.5):
            self.model_path = model_path

        def update(self, frame, frame_idx):
            # Emite arco parabólico con hueco en frame 12 para probar Kalman + reconstruct_trajectory
            if frame_idx < 4 or frame_idx == 12:
                return None
            return {
                "frame": frame_idx,
                "x": 100.0 + frame_idx * 15.0,
                "y": 180.0 - 0.5 * (frame_idx - 10) ** 2,
                "confidence": 0.9,
                "area": 18,
                "peak": 0.9,
            }

    class _FakePoseEstimator:
        def __init__(self, mode="balanced", device="cpu", backend="onnxruntime"):
            pass

        def estimate_batch(self, frame, bboxes):
            out = []
            for bb in bboxes:
                cx = (bb[0] + bb[2]) / 2.0
                kps = [[cx, bb[1] + 10.0 + j * 8.0] for j in range(17)]
                scs = [0.85] * 17
                out.append({"keypoints": kps, "scores": scs, "avg_score": 0.85})
            return out

    fake_vb_mod = types.ModuleType("ball_vballnet")
    fake_vb_mod.VballNetPredictor = _FakeVballNet
    monkeypatch.setitem(sys.modules, "ball_vballnet", fake_vb_mod)

    fake_rtmlib_pkg = types.ModuleType("rtmlib")
    fake_rtmlib_pkg.__version__ = "0.0.13"
    monkeypatch.setitem(sys.modules, "rtmlib", fake_rtmlib_pkg)

    fake_pose_mod = types.ModuleType("pose_rtmlib")
    fake_pose_mod.PoseEstimator = _FakePoseEstimator
    fake_pose_mod.torso_lean_angle = lambda kp, sc: 14.2
    fake_pose_mod.stance_width = lambda kp, sc: 42.0
    fake_pose_mod.knee_flexion = lambda kp, sc, side="left": 155.0
    fake_pose_mod.draw_pose = lambda frame, kp, sc: frame
    monkeypatch.setitem(sys.modules, "pose_rtmlib", fake_pose_mod)

    monkeypatch.setattr(clara, "YOLO", _FakeYOLO)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda *a, **kw: None)
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda *a, **kw: "cpu")
    monkeypatch.setattr(clara.device_utils, "rtmlib_device_backend", lambda *a, **kw: ("cpu", "onnxruntime"))
    monkeypatch.setattr(clara.device_utils, "free_torch_memory", lambda: None)

    # 1. Sin allow_uncalibrated sigue abortando duro si falta calibración
    with pytest.raises(RuntimeError, match="Falta calibracion"):
        clara.run(str(video), None, output_dir=str(tmp_path / "fail_out"))

    # 2. Con allow_uncalibrated=True corre el pase CV completo
    out_dir = tmp_path / "out_uncal"
    metrics = clara.run(
        str(video),
        None,
        output_dir=str(out_dir),
        stride=1,
        min_track_samples=3,
        person_model_path=str(fake_yolo_pt),
        ball_detector="vballnet",
        vballnet_model=str(fake_vball_onnx),
        vballnet_cache=False,
        pose_mode="rtmlib",
        track_court=True,   # debe desactivarse limpiamente sin fallar
        birdseye=True,      # debe desactivarse limpiamente sin fallar
        allow_uncalibrated=True,
    )

    assert metrics["calibrated"] is False
    assert metrics["court_size_m"] is None
    assert metrics["frame_size_px"] == [640, 360]
    assert metrics["run"]["calibracion"] == {"habilitado": False, "visual_qc": None}
    assert metrics["run"]["modelos"]["deteccion"]["nombre"] == "yolo26x"
    runtime_cfg = out_dir / "bytetrack_runtime.yaml"
    assert tracker_paths == {str(runtime_cfg)}
    assert yaml.safe_load(runtime_cfg.read_text(encoding="utf-8"))["track_buffer"] == 90
    tracking = metrics["run"]["modelos"]["tracking"]
    assert tracking["config"] == runtime_cfg.name
    assert tracking["config_sha256"] == hashlib.sha256(runtime_cfg.read_bytes()).hexdigest()
    assert metrics["ball_filter"] == "uncalibrated_image_only"
    assert metrics["ball_detections_oncourt"] > 0
    assert len(metrics["ball_track"]) > 0
    assert len(metrics["ball_track_reconstructed"]) > 0
    # Pixel-stitch debe haber cosido ID 1 + ID 11 en 2 tracks finales (izq + der)
    assert metrics["filtered_tracks"] == 2
    assert len(metrics["pose_stats"]) == 2
    assert (out_dir / "scouting_data.json").exists()
    assert (out_dir / "raw_tracks.json").exists()
    assert (out_dir / "diagnostic.png").exists()
    assert (out_dir / "pose_sample.png").exists()
    assert not (out_dir / "topdown.png").exists()

    # 3. _build_scouting_report consume el scouting_data.json real sin errores
    report = lucia_pipeline._build_scouting_report(out_dir, homography_score=None, forced=True)
    assert report["venue"]["calibrated"] is False
    assert report["venue"]["forced"] is True
    assert len(report["team_a"]["metrics_per_player"]) == 1
    assert len(report["team_b"]["metrics_per_player"]) == 1

