"""Tests de portabilidad Linux / GCP NVIDIA (temporales, headless GPU)."""
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import audio_events as ae  # noqa: E402
import device_utils  # noqa: E402


def test_audio_scratch_dir_uses_tempdir_and_env_override(monkeypatch, tmp_path):
    monkeypatch.delenv("CLARA_TMP_DIR", raising=False)
    d = ae._scratch_dir()
    assert d == tempfile.gettempdir()
    assert not hasattr(ae, "_SCRATCHPAD")
    assert "scratchpad" not in d.lower()

    custom = tmp_path / "clara_custom_tmp"
    monkeypatch.setenv("CLARA_TMP_DIR", str(custom))
    d2 = ae._scratch_dir()
    assert d2 == str(custom)
    assert custom.is_dir()


def test_detect_gpus_linux_headless_uses_torch_cuda():
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda idx=0: "NVIDIA L4",
    )
    saved_cache = device_utils._detect_gpus_cache
    device_utils._detect_gpus_cache = None
    try:
        with mock.patch.object(device_utils.platform, "system", lambda: "Linux"), \
             mock.patch("glob.glob", return_value=[]), \
             mock.patch.object(device_utils, "_torch", lambda: fake_torch), \
             mock.patch.object(device_utils, "_torch_is_rocm", lambda: False):
            gpus = device_utils.detect_gpus()
        assert gpus == [{"vendor": "nvidia", "name": "NVIDIA L4", "kind": "dgpu"}]
    finally:
        device_utils._detect_gpus_cache = saved_cache
