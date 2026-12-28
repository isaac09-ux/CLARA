"""No physical TPU, GPU or cloud authentication required."""
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from scripts.gcp.h17 import comprobar, evaluar  # noqa: E402


def test_ordered_pose_and_ball():
    comprobar.main(ROOT)


@pytest.mark.parametrize("times,expected", [
    ((100, 145, 104, 27), 45),  # L4 finishes encoding last
    ((108, 145, 100, 51), 51),  # TPU process terminates last
    ((100, 145, 104, 50), 54),
])
def test_hybrid_critical_path(times, expected):
    assert evaluar.combined_seconds(*times) == expected


@pytest.mark.parametrize("times", [(2, 2, 1, 12), (5, 9, 0, 2), (1, 2, 4, 9), (1, 4, 3, float("nan"))])
def test_invalid_clocks(times):
    with pytest.raises(ValueError):
        evaluar.combined_seconds(*times)


def test_reference_optional_and_verified(tmp_path, monkeypatch):
    monkeypatch.delenv("CLARA_REFERENCIA", raising=False)
    assert not evaluar.reference()
    path = tmp_path / "ref.csv"
    path.write_text("not the reference")
    monkeypatch.setenv("CLARA_REFERENCIA", str(path))
    with pytest.raises(ValueError, match="referencia"):
        evaluar.reference()


@pytest.mark.parametrize("enabled", [False, True])
def test_render_prefetch_preserves_frames(monkeypatch, tmp_path, enabled):
    import cv2
    import detections_adapter as video
    import supervision as sv

    reads = []
    written = []
    released = []
    main = threading.get_ident()
    source = iter(range(17))

    class Capture:
        def read(self):
            reads.append(threading.get_ident())
            frame = next(source, None)
            return frame is not None, frame

        def release(self):
            released.append(True)

    class Writer:
        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def write_frame(self, frame):
            written.append(frame)

    monkeypatch.setenv("CLARA_NVENC_PREFETCH", "1" if enabled else "0")
    info = SimpleNamespace(width=1920, height=1080, fps=60)
    monkeypatch.setattr(sv.VideoInfo, "from_video_path", staticmethod(lambda path: info))
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Capture())
    monkeypatch.setattr(video, "_NvencVideoWriter", Writer)
    monkeypatch.setattr(video, "_probe_nvenc_available", lambda: (True, "ffmpeg"))
    target = str(tmp_path / "video.mp4")
    assert video.annotate_video("in.mp4", {}, [], target) == target
    assert released == [True]
    assert written == list(range(17))
    assert len(reads) == 18 and len(set(reads)) == 1
    assert (main not in reads) == enabled


@pytest.mark.parametrize("scenario,expected", [("ok", 0), ("docker", 17), ("denied", 17), ("preflight", 9)])
def test_submit_build_preserves_error_and_scopes_logs(tmp_path, scenario, expected):
    import subprocess

    # A shell function replaces gcloud. No credentials, project or network.
    result = subprocess.run(["bash", "-c", r"""
set -euo pipefail
OUT=$1
PROJECT=test
source "$2"
scenario=$3
gcloud() {
    if [[ $1 == builds ]]; then
        [[ $scenario != preflight ]] || return 9
        echo 'Created [https://cloudbuild.googleapis.com/v1/projects/test/locations/global/builds/12345678-90ab-cdef-0000-123456789abc].' >&2
        [[ $scenario == ok ]] || return 17
    else
        echo "QUERY $*" >&2
        [[ $scenario != denied ]] || return 4
        echo '[{"textPayload":"Build failed"},{"textPayload":"Traceback\noriginal error"}]'
    fi
}
h17_submit_build l4 context
echo "proceed"
""", "test", str(tmp_path), str(ROOT / "scripts/gcp/h17/cloud_build.sh"), scenario],
        capture_output=True, text=True)
    assert result.returncode == expected
    assert ("proceed" in result.stdout) == (expected == 0)
    logs = (tmp_path / "build-l4.log").read_text()
    if scenario in ("docker", "denied"):
        assert 'resource.labels.build_id="12345678-90ab-cdef-0000-123456789abc"' in logs
        assert "--project=test" in logs
    else:
        assert "QUERY" not in logs
    if scenario == "docker":
        assert "Traceback\noriginal error\nBuild failed" in logs


def test_l4_prepares_without_tpu_files(tmp_path):
    import shutil
    import subprocess

    ctx = tmp_path / "ctx"
    dest = tmp_path / "dest"
    dest.mkdir()
    (ctx / "scripts/gcp").mkdir(parents=True)
    for rel in (
        "cloudbuild.yaml",
        "scripts/gcp/Dockerfile.deepocsort",
        "scripts/gcp/startup_clara.sh",
    ):
        shutil.copy2(ROOT / rel, ctx / rel)

    subprocess.run(
        [sys.executable, str(ROOT / "scripts/gcp/h17/preparar.py"), str(ctx), str(dest)],
        check=True,
    )
    prepared = (ctx / "scripts/gcp/Dockerfile.deepocsort").read_text(encoding="utf-8")
    assert "check_gpu_stack.py" in prepared and "torch_xla" not in prepared
    assert "ultralytics==8.4.254" in prepared
    assert (dest / "worker.sh").is_file()


@pytest.mark.parametrize("compare", [0, 1, None])
def test_l4_report_and_historical_comparison(tmp_path, monkeypatch, compare):
    import json

    monkeypatch.delenv("CLARA_REFERENCIA", raising=False)

    def save(path, **data):
        path.write_text(json.dumps(data))

    plan = dict(variante="h17_e2e", solo_l4=1, deep=0, git_base="rev", clip_sha256="clip", cal_sha256="cal")
    if compare is not None:
        plan["comparar_l4"] = compare
    save(tmp_path / "prueba.json", **plan)
    save(tmp_path / "preparacion.json", previos_s=5, imagenes_s=0, hosts_s=1)
    names = ["l4_base"] if compare == 0 else ["l4_base", "l4_byte"]
    for name in names:
        folder = tmp_path / name
        folder.mkdir()
        base = name == "l4_base"
        save(folder / "progress.json", phase="done", frame=1800, total=1800, player_tracker="bytetrack",
             accelerator="cuda", precision="fp16", yolo_trt=True, vballnet_providers=["CUDAExecutionProvider"],
             vballnet_pred_step=1, vballnet_cache_hit=False, vballnet_executed_forwards=1792,
             vballnet_raw_sha256="ball", fps_bucle=25, fps_efectivo=21, bench_loop_s=72,
             bench_warm_s=1, bench_ocr_s=2, bench_prefetch=not base, annotation_s=3)
        pose = dict(checkpoint_sha256="08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d")
        save(folder / "scouting_data.json", identify=True, id_max_workers=12 if base else 16, fps=60, stride=1,
             id_model="gemini-helium", run=dict(source_video_sha256="clip", clara_commit="rev",
             calibracion=dict(artefacto_sha256="cal"), inference_resolution=1280, modelos=dict(deteccion=pose)),
             vballnet=dict(model_sha256=evaluar.MODEL_SHA, input_stride=1, threshold=.5, raw_sha256="ball"))
        save(folder / "video.json", nb_read_packets=1800, codec_name="h264", width=1920, height=1080)
        save(folder / "raw_tracks.json")
        (folder / "wall_s.txt").write_text("90" if base else "88")

    evaluar.report(tmp_path)
    summary = evaluar.read(tmp_path / "resumen.json")
    assert list(summary["resultados"]) == names
    assert summary["resultados"]["l4_base"]["fps_efectivos"] == 20
    assert summary["resultados"]["l4_base"]["fps_bucle"] == 25
    assert summary["candidato"] == (None if compare == 0 else "l4_byte")
    assert summary["delta_s"] == (None if compare == 0 else 2)

    save(tmp_path / "preparacion.json", previos_s=1, imagenes_s=0, hosts_s=1, intento=2)
    evaluar.report(tmp_path)
    summary = evaluar.read(tmp_path / "resumen.json")
    assert not summary["benchmark_eligible"] and summary["delta_s"] is None
