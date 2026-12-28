"""Geometría, telemetría y fallos de la prueba de pose sin reservar una TPU."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from ultralytics.utils.tal import make_anchors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import yolo_pipeline as pose  # noqa: E402


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_h17_anchor_cache_exact(dtype):
    head = SimpleNamespace(
        dynamic=False, export=False, stride=torch.tensor([8, 16, 32], dtype=dtype),
        cv2=[[SimpleNamespace(conv=SimpleNamespace(in_channels=384))]],
    )
    pose._prime_h17_anchors(head, (736, 1280), 8, dtype, "cpu")
    assert head.shape == (8, 384, 92, 160)
    features = [torch.empty(8, 1, h, w, dtype=dtype) for h, w in ((92, 160), (46, 80), (23, 40))]
    points, scales = make_anchors(features, head.stride, 0.5)
    assert torch.equal(points.T, head.anchors)
    assert torch.equal(scales.T, head.strides)
    assert head.anchors.dtype == head.strides.dtype == dtype
    with pytest.raises(ValueError, match="Geometría"):
        pose._prime_h17_anchors(head, (720, 1280), 8, dtype, "cpu")
    head.dynamic = True
    with pytest.raises(ValueError, match="Geometría"):
        pose._prime_h17_anchors(head, (736, 1280), 8, dtype, "cpu")


def test_h17_guard_skips_warmup_spikes_and_resumes():
    probe = pose._H17Probe(None, 780)
    for t in (125.8, 140, 154, 168, 182):
        probe.association(8, t, t, t)
    with pytest.raises(RuntimeError, match="4 lotes"):
        probe.association(8, 195, 195, 196)
    for budget, gaps in ((0, [14] * 16), (780, [14, 14, 14, .25] * 5), (780, [.4] * 11 + [14] * 5)):
        probe = pose._H17Probe(None, budget)
        t = 0
        for gap in gaps:
            t += gap
            probe.association(8, t, t, t)


def test_h17_fails_closed_and_reports_batch_deltas(monkeypatch, capsys):
    counts = {"ExecuteTime": (28,), "TransferFromDeviceTime": (1,)}
    metrics = SimpleNamespace(metric_data=counts.get, executed_fallback_ops=lambda: [])
    adapter = object.__new__(pose.TPUYoloPoseAdapter)
    adapter._h17_probe = pose._H17Probe(metrics, 0)
    adapter.static_hw = adapter.orig_hw = (32, 32)
    adapter.batch_size = 1
    adapter.compiled = adapter.warmed_up = True
    adapter.forward_calls = 0
    adapter.end2end = False
    adapter.runtime_profile = None
    monkeypatch.setattr(pose.accelerator, "sync_device", lambda profile: None)

    def predict(_):
        counts["ExecuteTime"] = (29,)
        return torch.full((1, 56, 10), float("nan"))

    batch = torch.zeros(1, 32, 32, 3, dtype=torch.uint8)
    adapter._forward_fn = predict
    with pytest.raises(RuntimeError, match="no finitas"):
        adapter._execute_static_forward(batch)
    assert "compilaciones=0 ejecuciones=1 lecturas=0" in capsys.readouterr().out

    def broken(_):
        raise RuntimeError("compiled graph failed")

    adapter._forward_fn = broken
    with pytest.raises(RuntimeError, match="compiled graph failed"):
        adapter._execute_static_forward(batch)
    assert adapter.compiled and adapter.forward_calls == 0
