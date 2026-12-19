"""Configuración base y ajuste de ByteTrack por video."""
import sys
from pathlib import Path

import pytest
import yaml

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from clara import build_runtime_tracker_cfg  # noqa: E402

BASE_CFG = SRC / "bytetrack_clara.yaml"


def test_bytetrack_clara_defaults():
    assert yaml.safe_load(BASE_CFG.read_text(encoding="utf-8")) == {
        "tracker_type": "bytetrack",
        "track_high_thresh": 0.30,
        "track_low_thresh": 0.15,
        "new_track_thresh": 0.50,
        "track_buffer": 45,
        "match_thresh": 0.80,
        "fuse_score": True,
    }


@pytest.mark.parametrize("fps, expected", [
    (30, 45), (60, 90), (29.97, 45),
    (5, 15), (240, 180),
    (0, 45), (-1, 45), (None, 45), ("invalid", 45),
    (float("nan"), 45), (float("inf"), 45),
])
def test_runtime_buffer(tmp_path, fps, expected):
    path = build_runtime_tracker_cfg(BASE_CFG, tmp_path, fps)
    assert path == str(tmp_path / "bytetrack_runtime.yaml")
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    assert cfg["track_buffer"] == expected
    assert isinstance(cfg["track_buffer"], int)


@pytest.mark.parametrize("fps, expected", [(10, 25), (30, 60), (60, 80)])
def test_runtime_only_overrides_buffer(tmp_path, fps, expected):
    base = tmp_path / "custom.yaml"
    cfg = yaml.safe_load(BASE_CFG.read_text(encoding="utf-8"))
    cfg["extra"] = {"preserve": [1, 2]}
    base.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    path = build_runtime_tracker_cfg(base, tmp_path, fps, buffer_s=2.0,
                                     min_buffer=25, max_buffer=80)
    resolved = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    assert resolved == {**cfg, "track_buffer": expected}
    assert list(resolved) == list(cfg)
    assert yaml.safe_load(base.read_text(encoding="utf-8")) == cfg


def test_missing_base_uses_ultralytics_default(tmp_path):
    path = build_runtime_tracker_cfg(tmp_path / "missing.yaml", tmp_path, 60)
    assert path == "bytetrack.yaml"
    assert not (tmp_path / "bytetrack_runtime.yaml").exists()
