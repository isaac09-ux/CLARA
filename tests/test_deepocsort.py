"""Seguimiento de jugadoras, sin credenciales, pesos externos ni llamadas a GCP."""

import inspect
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import clara
import lucia_pipeline
import player_tracking as tracking
import run_signature


def test_defaults_signatures_and_forwarding(monkeypatch, tmp_path):
    parser = lucia_pipeline._build_argparser()
    default = parser.parse_args(["match.mp4"])
    assert default.player_tracker == inspect.signature(clara.run).parameters["player_tracker"].default == "bytetrack"
    assert default.reid_model is None
    common = ("vballnet", .5, 1, 1, .1, .4)
    assert "player_tracker" not in clara.signature_params(*common)
    assert clara.signature_params(*common, player_tracker="deepocsort")["player_tracker"] == "deepocsort"
    args = parser.parse_args(["match.mp4", "--player-tracker", "deepocsort", "--reid-model", "heavy.pt"])
    monkeypatch.setattr(lucia_pipeline.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", lambda path, **kw: {
        "processed_path": path, "imgsz": 1280, "was_processed": False,
        "original_info": {"width": 1920, "height": 1080},
    })
    got = {}
    monkeypatch.setattr(clara, "run", lambda *a, **kw: got.update(kw))
    lucia_pipeline.ingest_match(
        tmp_path / "match.mp4", output_dir=str(tmp_path), stride=1, mode="scouting",
        ball_detector="vballnet", vballnet_model="V4c.onnx", identify=True,
        player_tracker=args.player_tracker, reid_model=args.reid_model,
    )
    assert got["player_tracker"] == "deepocsort" and got["reid_model"] == "heavy.pt"
    assert got["pose_mode"] == "yolo" and got["person_model_path"] == "yolo26x-pose.pt"
    assert got["identify"] and got["vballnet_model"] == "V4c.onnx" and got["vballnet_pred_step"] == 1
    monkeypatch.setattr(run_signature, "_git", lambda *a: None)
    monkeypatch.setenv("CLARA_GIT_SHA", "d948e6c")
    assert run_signature.build_run_signature()["git_commit"] == "d948e6c"


def test_no_silent_fallback(tmp_path):
    for opts in (("deepocsort", "rfdetr", None), ("bytetrack", "yolo", "x.pt"), ("x", "yolo", None)):
        with pytest.raises(ValueError):
            tracking.validate_tracker(*opts)
    with pytest.raises(FileNotFoundError):
        tracking.deepocsort_config(tmp_path, 60, tmp_path / "missing.pt")
    check = tracking.DeepOCSortCheck({})
    with pytest.raises(RuntimeError, match="tracker activo"):
        check.observe(SimpleNamespace(trackers=[object()]), 1)


@pytest.mark.parametrize("fps,buffer,delta", [(30, 15, 2), (59.94, 30, 3), (120, 60, 6)])
def test_profile(tmp_path, monkeypatch, fps, buffer, delta):
    monkeypatch.chdir(tmp_path)
    Path("yolo26x-cls.pt").write_bytes(b"config only")
    path, cfg = tracking.deepocsort_config(tmp_path, fps)
    assert yaml.safe_load(Path(path).read_text()) == cfg
    assert cfg["tracker_type"] == "deepocsort" and cfg["with_reid"] and not cfg["use_byte"]
    assert cfg["track_buffer"] == buffer and cfg["delta_t"] == delta
    assert cfg["track_high_thresh"] <= .20 < .4 < cfg["new_track_thresh"]
    assert cfg["gmc_method"] == "none"
    assert Path(cfg["model"]) == tmp_path / "yolo26x-cls.pt"
    assert not (tmp_path / "bytetrack_runtime.yaml").exists()


def test_native_tracker_keeps_pose_indices_after_empty_frame_and_reordering(tmp_path, monkeypatch):
    import torch
    from ultralytics.engine.results import Results
    from ultralytics.trackers import deep_oc_sort, track

    class Encoder:
        device = "cpu"

        def __call__(self, img, dets):
            return [np.array([1., 0.] if x < 70 else [0., 1.]) for x in dets[:, 0]]

    weights = tmp_path / "x.pt"
    weights.write_bytes(b"encoder stub")
    path, cfg = tracking.deepocsort_config(tmp_path, 60, weights)
    check = tracking.DeepOCSortCheck(cfg)
    monkeypatch.setattr(deep_oc_sort, "build_encoder", lambda *a, **kw: Encoder())
    pred = SimpleNamespace(args=SimpleNamespace(mode="track", tracker=path, task="pose"),
                           dataset=SimpleNamespace(mode="image", bs=1), device=torch.device("cpu"))
    image = np.zeros((160, 160, 3), np.uint8)

    def frame(rows):
        track.on_predict_start(pred, persist=True)
        boxes = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
        kpts = torch.ones(len(rows), 17, 3)
        kpts[:, :, 0] = boxes[:, 0, None] + 5
        pred.results = [Results(image, "f.jpg", {0: "person"}, boxes=boxes, keypoints=kpts)]
        track.on_predict_postprocess_end(pred, persist=True)
        check.observe(pred, 1)
        r = pred.results[0]
        return {} if not len(r) else dict(zip(r.boxes.id.tolist(), r.keypoints.xy[:, 0, 0].tolist()))

    a, b = [10, 20, 50, 140, .92, 0], [90, 20, 130, 140, .94, 0]
    first = frame([a, b])
    assert set(first.values()) == {15, 95} and check.verified
    assert frame([]) == {}
    assert frame([b, [55, 12, 60, 145, .12, 0], a]) == first
    with pytest.raises(RuntimeError, match="continuidad"):
        check.observe(pred, 1)


def test_cloud_preflight_with_local_untrained_classifier(tmp_path):
    from ultralytics import YOLO
    from scripts.gcp.check_deepocsort import check_encoder

    config = tmp_path / "tiny-cls.yaml"
    config.write_text(yaml.safe_dump({
        "nc": 2, "backbone": [[-1, 1, "Conv", [8, 3, 2]]],
        "head": [[-1, 1, "Classify", ["nc"]]],
    }))
    weights = tmp_path / "tiny-cls.pt"
    YOLO(str(config), task="classify").save(str(weights))
    check_encoder(weights)


@pytest.mark.skipif(os.name != "posix" or not shutil.which("bash"), reason="Cloud Shell usa bash")
def test_l4_sandboxed_launcher(tmp_path):
    # Reproducir git archive incluso en Cloud Build, que omite .git.
    repo = tmp_path / "repo"
    for path in ("scripts/gcp/run_tracking_smoke.sh", "scripts/gcp/launch_match.sh",
                 "scripts/gcp/startup_clara.sh", "scripts/gcp/Dockerfile.deepocsort",
                 "cloudbuild.yaml", "src/deepocsort_clara.yaml", "lucia_pipeline.py",
                 "video_preprocessor.py", "match_report.py", ".dockerignore"):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, repo / path)
    for args in (["init", "-q"], ["add", "."], ["-c", "user.email=test@example.org",
                 "-c", "user.name=test", "commit", "-qm", "fixture"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    fake = tmp_path / "gcloud"
    fake.write_text('#!/bin/bash\necho "$*" >> "$LOG"\nif [[ "$1" == builds ]]; then exit "$RC"; fi\n')
    fake.chmod(0o755)
    log = tmp_path / "log"
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
               LOG=str(log), PROJECT_ID="fixture", BUCKET="test", RC="0")
    cmd = ["bash", "scripts/gcp/run_tracking_smoke.sh"]
    for name in ("deepocsort", "bytetrack"):
        log.write_text("")
        subprocess.run(cmd + [name], cwd=repo, env=env, check=True)
        calls = log.read_text()
        assert calls.count("compute instances create") == 1 and "builds submit" in calls
        assert f"out/smoke_20261010_{name}_" in calls and "preproc/smoke_20261010_clara.mp4" in calls
        assert "VballNetV4c" in calls and "--identify" in calls and "--vballnet-pred-step 1" in calls
        assert ("--reid-model /app/yolo26x-cls.pt" in calls) == (name == "deepocsort")
        flags = calls.split("|EXTRA_ARGS=")[1].split("|")[0].split()
        assert lucia_pipeline._build_argparser().parse_args(["match.mp4", *flags]).player_tracker == name
    log.write_text("")
    assert subprocess.run(cmd, cwd=repo, env=dict(env, RC="1")).returncode != 0
    assert "compute instances create" not in log.read_text()
