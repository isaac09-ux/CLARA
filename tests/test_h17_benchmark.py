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


def test_ordered_pose_and_cpu_association():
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
