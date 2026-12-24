"""Pruebas en CPU sin pesos externos, GCP ni cobros de Vertex."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from ultralytics.engine.results import Results
from ultralytics.trackers import deep_oc_sort, track

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ball_vballnet as vb
import clara
from jersey_id import JerseyIdentifier, PreparedCrop
from spot_checkpoint import CheckpointError, Journal, image_identity


class Memory:
    def __init__(self):
        self.data = {}

    def keys(self, prefix):
        return {k for k in self.data if k.startswith(prefix)}

    def read(self, name):
        return self.data[name]

    def create(self, name, data):
        if self.data.setdefault(name, data) != data:
            raise CheckpointError("incompatible")


def test_resume_requires_launch_revision_and_identical_image():
    env = {"CLARA_GIT_SHA": "a" * 40, "CLARA_CHECKPOINT_REVISION": "a" * 40,
           "CLARA_CHECKPOINT_IMAGE_ID": "sha256:" + "b" * 64}
    store = Memory()
    Journal(store, image_identity(env), 300).close()
    for bad in ("unknown", "a" * 8, "c" * 40):
        with pytest.raises(CheckpointError, match="commit"):
            image_identity(dict(env, CLARA_GIT_SHA=bad))
    with pytest.raises(CheckpointError, match="imagen"):
        image_identity(dict(env, CLARA_CHECKPOINT_IMAGE_ID="tracking:latest"))
    env["CLARA_CHECKPOINT_IMAGE_ID"] = "sha256:" + "c" * 64
    with pytest.raises(CheckpointError, match="incompatible"):
        Journal(store, image_identity(env), 300)


class Encoder:
    def __call__(self, image, dets):
        return [np.array([1., 0.] if box[0] < 70 else [0., 1.], np.float32) for box in dets]


def predictor(kind, monkeypatch):
    monkeypatch.setattr(deep_oc_sort, "build_encoder", lambda *a, **kw: Encoder())
    cfg = yaml.safe_load((ROOT / "src" / (kind + "_clara.yaml")).read_text())
    tracker = track.TRACKER_MAP[kind](args=SimpleNamespace(**cfg, device="cpu"))
    return SimpleNamespace(trackers=[tracker], args=SimpleNamespace(task="pose", mode="track"),
                           dataset=SimpleNamespace(mode="image", bs=1),
                           callbacks={"on_predict_postprocess_end": []})


def ball_predictor(monkeypatch, channels):
    monkeypatch.setattr(vb, "MODEL_H", 6)
    monkeypatch.setattr(vb, "MODEL_W", 10)

    def run(_, feed):
        x = feed["input"]
        # Cada ventana debe ser consecutiva, incluso la primera tras la reanudación.
        seq = np.rint(x[0, :, 0, 0] * 255).astype(int)
        np.testing.assert_array_equal(np.diff(seq), np.ones(8))
        out = np.zeros((1, channels, 6, 10), dtype=np.float32)
        if seq[4] % 2 == 0:
            out[0, 4, 2, 5] = .8
            if channels == 18:
                out[0, 13, 2, 5] = .0625
        return [out]

    def node(name, count):
        return [SimpleNamespace(name=name, shape=[1, count, 6, 10], type="tensor(float)")]

    session = SimpleNamespace(run=run, get_inputs=lambda: node("input", 9),
                              get_outputs=lambda: node("activation_6", channels))
    monkeypatch.setattr(vb.device_utils, "make_ort_session", lambda *a, **kw: session)
    contract = vb.CONTRACT_V4C_PROB9_RADIUS9 if channels == 18 else vb.CONTRACT_V1_PROB9
    return vb.VballNetPredictor("fixture.onnx", model_contract=contract, verbose=False)


@pytest.mark.parametrize("kind", ["bytetrack", "deepocsort"])
@pytest.mark.parametrize("channels", [9, 18], ids=["v1", "v4c"])
def test_preemption_and_eof_replay_preserve_ids_poses_and_ball(monkeypatch, kind, channels):
    n = 19

    def execute(store, stop):
        journal = Journal(store, dict(tracker=kind), n, block=6)
        pred = predictor(kind, monkeypatch)
        ball = ball_predictor(monkeypatch, channels)
        images = iter(np.full((160, 160, 3), i, np.uint8) for i in range(n))
        reader = SimpleNamespace(get=lambda: next(images))
        seen = []
        rows = []

        def replay():
            yield from journal.replay(reader, pred, ball, None)
            return journal.resume_at

        def yolo(batch):
            img = batch[0]
            i = int(img[0, 0, 0])
            seen.append(i)
            a, b = [10, 20, 50, 140, .92, 0], [90, 20, 130, 140, .94, 0]
            # Una observación perdida antes del corte y un ID nuevo después.
            detections = [] if i == 11 else ([a] if i < 7 else [b, a])
            if i > 13:
                detections.append([53, 14, 76, 121, .95, 0])
            boxes = torch.tensor(detections, dtype=torch.float32).reshape(-1, 6)
            kp = torch.ones(len(boxes), 17, 3)
            kp[:, :, 0] = boxes[:, 0, None] + 5
            pred.results = [Results(img, "f", {0: "person"}, boxes=boxes, keypoints=kp)]
            for cb in pred.callbacks["on_predict_postprocess_end"]:
                cb(pred)
            track.on_predict_postprocess_end(pred, persist=True)
            return pred.results, 0.

        def forward(img, i):
            det = ball.update(img, i)
            return [det] if det else [], 0.

        loop = clara._ordered_inference(reader, n, 1, yolo, forward, 1, replay=replay)
        try:
            for i, img, res, future, _, _, _ in loop:
                dets, _ = future.result()
                assert img[0, 0, 0] == i
                rows.append((i, res.boxes.data.tolist(), res.keypoints.data.tolist(), dets))
                if i >= journal.resume_at:
                    journal.record(i, res, dets, pred.trackers[0], None, dict(elapsed=i + 1))
                if i + 1 == stop:
                    break
        finally:
            loop.close()
            journal.close()
        assert seen == list(range(journal.resume_at, stop))
        assert ball.forward_calls == max(0, stop - max(8, journal.resume_at))
        assert ball.eligible_frames == max(0, stop - 8)
        assert ball.flush() == []
        return rows

    baseline = execute(Memory(), n)
    if channels == 18:
        assert baseline[8][-1][0]["v4c_radius_px"] == 10.0
    bucket = Memory()
    assert execute(bucket, 14) == baseline[:14]
    assert len(bucket.keys("blocks/")) == 2
    assert execute(bucket, n) == baseline
    assert len(bucket.keys("blocks/")) == 4
    assert execute(bucket, n) == baseline
    with pytest.raises(CheckpointError):
        Journal(bucket, dict(tracker="otro"), n, block=6)
    key = sorted(bucket.keys("blocks/"))[0]
    bucket.data[key] = bucket.data[key][:-5]
    with pytest.raises(CheckpointError, match="dañado"):
        execute(bucket, n)
    del bucket.data[key]
    with pytest.raises(CheckpointError, match="Faltan"):
        Journal(bucket, dict(tracker=kind), n, block=6)


def test_ocr_reuses_only_successful_passes_and_exact_pixels():
    bucket = Memory()
    journal = Journal(bucket, {}, 1, block=1)
    calls = []

    def helium(crops, stage, budget):
        calls.append(stage)
        if len(calls) == 2:
            raise ValueError("fallo de servicio")
        return {"number": 16, "mixed_identities": False}

    ident = JerseyIdentifier(call_fn=helium)
    ident.checkpoint = journal
    crops = [PreparedCrop(0, 35, "tight", b"a", 1.)]
    first = ident._ocr_pass(42, crops, 1, 0)
    with pytest.raises(ValueError):
        ident._ocr_pass(42, crops, 2, 128)
    journal.close()
    # Una nueva VM lee el índice de respuestas al haber confirmado el último bloque.
    bucket.data[Journal._name(0)] = b"last"
    ident.checkpoint = Journal(bucket, {}, 1, block=1)
    assert ident._ocr_pass(42, crops, 1, 0) == first
    ident._ocr_pass(42, crops, 2, 128)
    ident._ocr_pass(42, crops, 2, 128)
    ident._ocr_pass(42, [PreparedCrop(0, 35, "tight", b"b", 1.)], 1, 0)
    ident.checkpoint.close()
    ident.close()
    assert calls == [1, 2, 2, 1]
    assert ident.last_resolve_stats["checkpoint_hits"] == 2


def test_automatic_retry_only_on_preemption_and_no_rebuild(tmp_path):
    import os
    import shutil
    import subprocess

    if not shutil.which("bash") or os.name != "posix":
        pytest.skip("Prueba del lanzador de Cloud Shell")
    repo = tmp_path / "repo"
    for path in ("scripts/gcp/run_tracking_smoke.sh", "scripts/gcp/launch_match.sh",
                 "scripts/gcp/startup_clara.sh", "cloudbuild.yaml", "src/deepocsort_clara.yaml",
                 "lucia_pipeline.py", "video_preprocessor.py", "match_report.py", ".dockerignore"):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, repo / path)
    for args in (["init", "-q"], ["add", "."], ["-c", "user.email=test@example.org",
                 "-c", "user.name=test", "commit", "-qm", "fixture"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    fake = tmp_path / "gcloud"
    fake.write_text("""#!/bin/bash
echo "$*" >> "$LOG"
case "$1 $2 $3" in
"storage cp --if-generation-match=0") cp launch.txt "$LOG.launch" ;;
"storage cat "*) cat "$LOG.launch" ;;
"storage ls "*) if [[ "$DONE" == 1 ]]; then echo "${3}_SUCCESS"; fi ;;
"compute instances describe") echo 123456789 ;;
"compute operations list") echo "$EVENT" ;;
esac
""")
    fake.chmod(0o755)
    (tmp_path / "sleep").write_text("#!/bin/bash\nexit 0\n")
    (tmp_path / "sleep").chmod(0o755)
    log = tmp_path / "log"
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
               LOG=str(log), PROJECT_ID="fixture", BUCKET="test")
    cmd = ["bash", "scripts/gcp/run_tracking_smoke.sh", "bytetrack"]
    for event, done, expected, rc in (("123456789", "0", 2, 0), ("123", "0", 1, 1), ("123456789", "1", 1, 0)):
        log.write_text("")
        proc = subprocess.run(cmd + ["--retry-once"], cwd=repo, env=dict(env, EVENT=event, DONE=done))
        assert proc.returncode == rc
        calls = log.read_text()
        assert calls.count("builds submit") == 1
        assert calls.count("compute instances create") == expected
        assert calls.count("SPOT_CHECKPOINT=1") == expected
        suffixes = [line.split("|OUTPUT_SUFFIX=")[1].split("|")[0] for line in calls.splitlines()
                    if "|OUTPUT_SUFFIX=" in line]
        assert len(set(suffixes)) == 1
    log.write_text("")
    subprocess.run(cmd + ["--resume", suffixes[0]], cwd=repo, env=dict(env, DONE="0"), check=True)
    assert "builds submit" not in log.read_text()
    assert log.read_text().count("compute instances create") == 1
    assert subprocess.run(cmd + ["--resume", "wrong"], cwd=repo, env=env).returncode != 0
