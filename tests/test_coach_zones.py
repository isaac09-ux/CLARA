"""Geometría, procedencia y límites del revisor de zonas del coach."""
import ast
import copy
import json
from pathlib import Path
import sys
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coach_zones import build_review, generate_review, zones_at


def fixture():
    return {"fps": 30, "court_size_m": [9, 18], "half_court": False,
            "video": "partido.mp4", "run": {"run_id": "test"},
            "tracks": [{"id": 7, "identity": {"number": 12}}],
            "track_samples": [{"id": 7, "samples": [
                {"frame": 30, "court_x": 4.5, "court_y": 4.5}]}],
            "touches": [{"frame": 30, "track_id": 7},
                        {"frame": 30, "track_id": None, "court_x": 1, "court_y": 8},
                        {"frame": 60, "track_id": 7}]}


@pytest.mark.parametrize("side", ["A", "B"])
def test_nine_cells_both_sides(side):
    for y, row in [(1.5, (5, 6, 1)), (4.5, (7, 8, 9)), (7.5, (4, 3, 2))]:
        for x, number in zip((1.5, 4.5, 7.5), row):
            px, py = (x, y) if side == "A" else (9 - x, 18 - y)
            assert zones_at(px, py)["zone9"] == f"{side}{number}"


def test_six_zones_match_actual_clara_including_boundaries():
    # Execute just the pure function from CLARA, without loading YOLO/GPU.
    tree = ast.parse((ROOT / "src/clara.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "zone_for_court_pos")
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "clara_zone", "exec"), scope)
    legacy = scope["zone_for_court_pos"]
    for half, height, net in [(False, 18, 9), (True, 9, 0), (True, 9, 9)]:
        for x in [0, 1.5, 3, 4.5, 6, 7.5, 9]:
            for y in [0, 1.5, 3, 4.5, 6, 7.5, 9, height]:
                if y <= height:
                    assert zones_at(x, y, (9, height), half, net)["zone6"] == legacy(
                        x, y, 9, height, half_court=half, net_y=net)


def test_unknown_or_outside_is_not_assigned_a_zone():
    for x, y in [(-0.01, 1), (10, 1), (1, 19), (float("nan"), 1), (None, 1)]:
        assert zones_at(x, y) is None
    assert zones_at(1, 1, (9, 9), True) is None
    assert zones_at(1, 1, (9, 9), True, 4.5) is None


def test_player_track_only_and_stale_samples_stay_pending():
    data = fixture()
    before = copy.deepcopy(data)
    result = build_review(data)
    first, unassigned, stale = result["events"]
    assert first["proposed"] == {"zone6": "A6", "zone9": "A8"}
    assert first["player_number"] == 12
    assert first["sample_frame"] == 30
    assert unassigned["proposed"] is None  # Never use the airborne ball position.
    assert stale["proposed"] is None
    assert len({e["id"] for e in result["events"]}) == 3
    assert result["occupancy"][0]["zone9_counts"] == {"A8": 1}
    assert data == before
    assert build_review(data)["source_sha256"] == result["source_sha256"]
    data["touches"][0]["frame"] += 1
    assert build_review(data)["source_sha256"] != result["source_sha256"]


@pytest.mark.parametrize("bad_fps", [None, 0, -1, float("nan")])
def test_no_assumed_fps(bad_fps):
    data = fixture()
    data["fps"] = bad_fps
    with pytest.raises(ValueError, match="FPS"):
        build_review(data)


def test_clip_events_use_original_match_time():
    data = fixture()
    data["video_time_offset_s"] = 300
    event = build_review(data)["events"][0]
    assert event["time_s"] == 301
    assert event["clip_time_s"] == 1
    assert event["frame"] == 30
    data["video_time_offset_s"] = -1
    with pytest.raises(ValueError, match="inicio"):
        build_review(data)


def test_safe_html_and_preview_with_original_event_ids():
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "scouting.json"
        data = fixture()
        data["video"] = '</script><script>alert("x")</script>'
        source.write_text(json.dumps(data), encoding="utf-8")
        result = generate_review(source, video_url="/clara/test.mp4", preview_seconds=1.5,
                                 video_offset_seconds=300)
        html = result.read_text(encoding="utf-8")
        payload = html.split('id="coach-data" type="application/json">')[1].split('</script>')[0]
        model = json.loads(payload)
        assert model["video"] == data["video"]
        assert model["video_url"] == "/clara/test.mp4"
        assert len(model["events"]) == 2
        assert model["events"][0]["time_s"] == 301
        assert "<script>" not in payload
        assert json.loads(source.read_text(encoding="utf-8")) == data
        with pytest.raises(ValueError, match="aparte"):
            generate_review(source, output_path=source)
