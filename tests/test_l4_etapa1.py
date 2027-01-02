"""Pruebas sintéticas del transporte FP32. No requieren GPU ni pesos."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import ball_vballnet as vb  # noqa: E402


def _session(monkeypatch, *, trt10=True, channels=18):
    """Bindings reales de Torch en CPU. Se simulan el stream CUDA y la red."""
    h, w = 6, 10
    monkeypatch.setattr(vb, "MODEL_H", h)
    monkeypatch.setattr(vb, "MODEL_W", w)
    s = vb._VballNetTrtSession.__new__(vb._VballNetTrtSession)
    s.max_batch = 4
    s.engine_path = Path("test.engine")
    s._dynamic_batch = True
    s._is_trt10 = trt10
    s._in_name, s._out_name = "clip", "maps"
    s._in_shape_meta = ("batch", 9, h, w)
    s._out_shape_meta = ("batch", channels, h, w)
    s._in_gpu = torch.empty(4, 9, h, w)
    s._out_gpu = torch.empty(4, channels, h, w)
    s._in_pin, s._out_pin = torch.empty_like(s._in_gpu), torch.empty_like(s._out_gpu)
    s.device = "cpu"
    s._torch = SimpleNamespace(
        cuda=SimpleNamespace(device=nullcontext, stream=nullcontext), empty_like=torch.empty_like
    )
    s._stream = SimpleNamespace(cuda_stream=42, synchronize=lambda: None)
    s._engine = SimpleNamespace(get_binding_index=lambda name: 0)
    s.received = []
    addresses = {}

    def shape(name, size):
        s.batch = size[0]
        return True

    def execute(stream):
        assert stream == 42
        assert addresses == {"clip": s._in_gpu.data_ptr(), "maps": s._out_gpu.data_ptr()}
        batch = s._in_gpu[:s.batch].clone()
        s.received.append(batch)
        s._out_gpu.fill_(0.99)  # Cualquier otro slot da otro resultado.
        for i, win in enumerate(batch):
            px = round(win[4, 0, 0].item() * 255)
            s._out_gpu[i, 4].zero_()
            if px % 3:
                s._out_gpu[i, 4, 3, 1:4] = torch.tensor([0.4, 0.9, 0.51])
            if channels == 18:
                s._out_gpu[i, 13, 3, 2] = px / 1000
        return True

    def execute_v2(bindings, stream):
        addresses["clip"], addresses["maps"] = bindings
        return execute(stream)

    s._context = SimpleNamespace(
        set_input_shape=shape, set_binding_shape=shape, set_tensor_address=addresses.__setitem__,
        execute_async_v3=execute, execute_async_v2=execute_v2,
    )
    # Stub compartido entre run(False) y run(True) en la misma prueba.
    s.close = lambda: None
    monkeypatch.setattr(vb, "_VballNetTrtSession", lambda *a, **kw: s)
    return s


@pytest.mark.parametrize("trt10", [True, False])
@pytest.mark.parametrize("chunks", [(4,) * 7, (3, 4, 3, 2, 4, 4, 3, 1), (4, 4, 5, 4)])
def test_compact_trt_preserves_windows_and_detections(monkeypatch, trt10, chunks):
    s = _session(monkeypatch, trt10=trt10)
    frames = [np.full((36, 60, 3), i * 5, np.uint8) for i in range(sum(chunks))]

    def run(enabled):
        monkeypatch.setenv("CLARA_VBALLNET_COMPACT", str(int(enabled)))
        p = vb.VballNetPredictor(
            "v4c.onnx", model_contract=vb.CONTRACT_V4C_PROB9_RADIUS9,
            batch_size=4, use_trt=True, verbose=False,
        )
        assert p.trt_active and p.warmup()
        assert p.forward_calls == p.compact_windows == 0
        s.received.clear()
        result = []
        for size in chunks:
            i = len(result)
            result.extend(p.update_batch(frames[i:i + size], list(range(i, i + size))))
        assert p.flush() == []
        p.close()
        assert p.eligible_frames == len(frames) - 8
        return p, result, torch.cat(s.received)

    ref, a, x = run(False)
    cand, b, y = run(True)
    assert torch.equal(x, y)
    assert x.shape == (len(frames) - 8, 9, 6, 10)
    assert a == b and any(d and d[0]["v4c_radius_px"] > 0 for d in a)
    assert ref.forward_calls == cand.forward_calls
    assert ref.compact_batches == 0
    assert cand.compact_windows == len(frames) - 8 - sum(n for n in chunks if n > 4 or n == 1)
    assert cand.compact_batches == sum(1 for i, n in enumerate(chunks)
                                         if 1 < n <= 4 and sum(chunks[:i + 1]) > 8)
    assert s._unique_gpu.shape[0] == 12
    if all(n == 4 for n in chunks):
        assert cand._batch_buf is None


@pytest.mark.parametrize("channels,step,stride", [(9, 1, 1), (18, 3, 1), (18, 1, 2)])
def test_compact_excludes_other_contracts(monkeypatch, channels, step, stride):
    _session(monkeypatch, channels=channels)
    monkeypatch.setenv("CLARA_VBALLNET_COMPACT", "1")
    p = vb.VballNetPredictor(
        "test.onnx", model_contract=vb.CONTRACT_V1_PROB9 if channels == 9 else vb.CONTRACT_V4C_PROB9_RADIUS9,
        batch_size=4, use_trt=True, pred_step=step, input_stride=stride, verbose=False,
    )
    assert p.trt_active and not p._compact
    p.close()


def test_compact_binding_limits_and_engine_failure(monkeypatch):
    s = _session(monkeypatch)
    with pytest.raises(ValueError):
        s.compact_input(5)
    s.compact_input(4).fill(0)
    s._context.execute_async_v3 = lambda stream: False
    with pytest.raises(RuntimeError, match="execute_async_v3"):
        s._execute(4, compact=True)


def test_benchmark_rejects_drift_noise_and_slow_loop():
    from scripts.gcp import benchmark_l4 as bench

    def run(seconds, ball="same", raw="same", pose=1, dtype="fp16"):
        return ({
            "yolo_input_dtype": dtype,
            "timing": {"loop_wall_s": seconds}, "vballnet_raw_sha256": ball,
            "raw_sha256": raw, "frames": 1800, "fps_final": 15,
        }, {"pose_stats": [pose]})

    ok = bench._stage1_report([run(72), run(69), run(70), run(73)])
    assert ok["passed"] and ok["exact_match"]
    assert ok["fps_loop_compact"] == round(3600 / 139, 3)
    for bad in [run(74), run(70, ball="changed"), run(70, raw="changed"), run(70, pose=2)]:
        assert not bench._stage1_report([run(72), run(69), bad, run(73)])["passed"]
    assert not bench._stage1_report([run(80), run(78), run(79), run(81)])["passed"]
    fp32 = [run(s, dtype="fp32") for s in (72, 69, 70, 73)]
    report = bench._stage1_report(fp32)
    assert report["vballnet_ab_passed"] and not report["passed"]
    assert not report["yolo_fp16_input"]
    fp32[2] = run(70)
    mixed = bench._stage1_report(fp32)
    assert not mixed["yolo_input_consistent"] and not mixed["vballnet_ab_passed"]


@pytest.mark.parametrize("dtype", ["fp16", "fp32"])
def test_benchmark_abba_cli_and_fallback(monkeypatch, tmp_path, dtype):
    import json
    import lucia_pipeline
    from scripts.gcp import benchmark_l4 as bench

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "NVIDIA L4")
    calls = []
    out = tmp_path / "bench"

    def simulate(cmd, *, check, env=None):
        assert check
        if cmd[0] == "ffmpeg":
            assert cmd[cmd.index("-frames:v") + 1] == "1800" and "copy" in cmd
            Path(cmd[-1]).touch()
            return
        args = lucia_pipeline._build_argparser().parse_args(cmd[2:])
        assert Path(args.video).exists() and args.skip_preprocess and args.no_vballnet_cache
        assert not args.identify and args.no_annotate
        assert args.stride == args.pose_stride == args.vballnet_stride == 1
        dest = Path(args.out)
        compact = int(env["CLARA_VBALLNET_COMPACT"])
        calls.append((dest.name, compact))
        seconds = 72 - 3 * compact
        precision = {"yolo_fp16_requested": True, "yolo_input_dtype": dtype,
                     "yolo_input_source": "binding", "yolo_compute_precision": None}
        progress = {
            **precision,
            "frame": 1800, "total": 1800, "phase": "done", "player_tracker": "bytetrack",
            "fps_bucle": 1800 / seconds, "elapsed_ms": 100000, "annotation_s": 0,
            "yolo_device": "cuda:0", "yolo_fp16": dtype == "fp16", "yolo_group_size": 4,
            "yolo_trt": True, "yolo_trt_rect": True, "yolo_trt_batch": 4,
            "yolo_static_hw": [736, 1280], "yolo_cuda_graph": False, "multi_gpu": False,
            "yolo_forward_s": 59, "yolo_assoc_s": 3,
            "vballnet_providers": ["TensorrtExecutionProvider"], "vballnet_dtype": "tensor(float)",
            "vballnet_trt": True, "vballnet_pred_step": 1, "vballnet_batch": 4,
            "vballnet_compact_windows": 1792 * compact, "vballnet_compact_batches": 448 * compact,
            "vballnet_raw_sha256": "abc",
            "timing": {"frames": 1800, "loop_wall_s": seconds,
                       "calls": {"vballnet": 1800, "yolo_track": 450},
                       "vballnet_counters": {"cache_hit": False, "eligible_frames": 1792,
                                            "executed_forwards": 448}},
        }
        data = {
            **precision,
            "fps": 60, "frame_size_px": [1920, 1080], "tracks": [1], "pose_stats": [1],
            "calibrated": True, "run": {"inference_resolution": 1280, "run_id": "abc",
                                       "modelos": {"deteccion": {}, "ocr": {"habilitado": False}}},
            "run_signature": {"params": {"stride": 1, "vballnet_stride": 1, "yolo_trt_batch": 4}},
            "samples_processed": 1800, "yolo_half": dtype == "fp16", "pose_mode": "yolo",
            "pose_model": "yolo26x-pose", "ball_detector": "vballnet",
            "ball_frames_oncourt": 600, "quality_score": 78, "timing": progress["timing"],
        }
        (dest / "progress.json").write_text(json.dumps(progress))
        (dest / "scouting_data.json").write_text(json.dumps(data))
        (dest / "raw_tracks.json").write_text('{"7":[1]}')

    monkeypatch.setattr(bench.subprocess, "run", simulate)
    flags = ["video.mp4", "--out", str(out), "--bench-etapa1", "--no-annotate",
             "--pose", "yolo", "--mode", "scouting", "--ball-detector", "vballnet",
             "--yolo-trt", "--yolo-trt-rect", "--yolo-trt-batch", "4",
             "--vballnet-trt", "--vballnet-batch", "4", "--player-tracker", "bytetrack"]
    assert bench.main(flags) == (0 if dtype == "fp16" else 1)
    assert calls == [("A1", 0), ("B1", 1), ("B2", 1), ("A2", 0)]
    report = json.loads((out / "benchmark.json").read_text())
    assert report["passed"] is (dtype == "fp16")
    assert report["vballnet_ab_passed"]
    assert all(run["yolo_input_dtype"] == dtype for run in report["runs"].values())
    with pytest.raises(ValueError):
        bench._measure_stage1(out / "A1", 80, True)
    path = out / "A1" / "progress.json"
    progress = json.loads(path.read_text())
    for invalid in (None, "fp32" if dtype == "fp16" else "fp16"):
        path.write_text(json.dumps({**progress, "yolo_input_dtype": invalid}))
        with pytest.raises(ValueError, match="entrada YOLO"):
            bench._measure_stage1(path.parent, 80, False)
    with pytest.raises(SystemExit):
        bench.main(flags + ["--identify"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(SystemExit):
        bench.main(flags)


@pytest.mark.skipif(sys.platform != "linux", reason="Lanzador Bash para Cloud Shell")
def test_one_spot_and_isolated_benchmark(monkeypatch, tmp_path):
    import os
    import shutil
    import subprocess
    import lucia_pipeline

    repo = tmp_path / "repo"
    for name in (
        "scripts/gcp/run_etapa1_l4.sh", "scripts/gcp/launch_match.sh", "scripts/gcp/startup_clara.sh",
        "Dockerfile.gcp", "cloudbuild.yaml", ".dockerignore", "src/ball_vballnet.py",
        "lucia_pipeline.py", "video_preprocessor.py", "match_report.py",
    ):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, repo / name)
    for flags in (["init", "-q"], ["add", "."], ["-c", "user.email=test@example.org",
                 "-c", "user.name=test", "commit", "-qm", "fixture"]):
        subprocess.run(["git", *flags], check=True, cwd=repo)
    log = tmp_path / "calls"
    fake = tmp_path / "gcloud"
    fake.write_text('#!/bin/bash\necho "$*" >> "$LOG"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("LOG", str(log))
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    monkeypatch.setenv("PROJECT_ID", "demo")
    monkeypatch.setenv("MACHINE_TYPE", "g2-standard-24")
    command = ["bash", "scripts/gcp/run_etapa1_l4.sh"]
    subprocess.run(command + ["--comprobar"], check=True, cwd=repo)
    assert all(line.startswith("storage ls ") for line in log.read_text().splitlines())
    subprocess.run(command + ["--ejecutar"], check=True, cwd=repo)
    calls = log.read_text().splitlines()
    assert sum(line.startswith("builds submit ") for line in calls) == 1
    vm, = [line for line in calls if line.startswith("compute instances create ")]
    assert "--machine-type=g2-standard-8 " in vm and "BENCHMARK_L4=1" in vm
    assert "--max-run-duration=45m " in vm and "--provisioning-model=SPOT" in vm
    assert "/benchmarks/" in vm and ":etapa1-" in vm and ":latest" not in vm
    flags = vm.split("|EXTRA_ARGS=")[1].split("|")[0].split()
    flags.remove("--bench-etapa1")
    args = lucia_pipeline._build_argparser().parse_args(["clip.mp4", "--device", "cuda", *flags])
    assert args.yolo_trt_batch == args.vballnet_batch == 4 and args.yolo_trt_rect
    assert args.calibration and args.no_annotate and not args.identify
