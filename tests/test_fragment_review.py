"""v14 regression cases. No model downloads, OCR calls or private images."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ball_trajectory_physics as physics
import fragment_review as review
import jersey_id
import touch_machine
from tracking_continuity import supported_floor_pose, visual_gaps


def points(lo, hi, frag=1, x=2):
    return [dict(frame=f, _fragment=frag, court_x=x, court_y=3.,
                 bbox=[5., 10., 45., 60.]) for f in range(lo, hi)]


def split(samples, reads, number=2, mixed=False):
    identity = dict(number=number, mixed_identities=mixed, confidence=.99,
                    scope_stable=True, identity_scope="side:A", weight=4.,
                    per_image=[dict(frame=f, reading=n, legible=True, idx=i,
                                    crop_file=f"ocr_crops/track_1/{i}.png")
                               for i, (f, n) in enumerate(reads)])
    info = dict(side="A", identity_scope="side:A", scope_stable=True)
    return review.partition({1: samples}, {1: identity}, {1: info}, {1: 1, 2: 40},
                            60, 1, 9, 9, jersey_id.confirmed_dorsal)


def test_inherited_dorsal_does_not_cross_a_short_fragment():
    samples = points(700, 788) + points(799, 838, 2)
    tracks, ids, meta, src = split(samples, [(710, 2), (740, 2)])
    assert len(tracks) == 2 and src == {1: 1, 41: 1}
    assert tracks[1] + tracks[41] == samples
    assert jersey_id.confirmed_dorsal(ids[1]) == 2
    assert ids[41]["review_reason"] == "unsupported"
    assert ids[41]["proposed_number"] == 2
    assert ids[41]["per_image"] == [] and jersey_id.confirmed_dorsal(ids[41]) is None
    assert jersey_id.stitch_tracks_by_identity(tracks, ids, meta)["aliases"] == {}
    data = dict(tracks=[dict(id=41, identity=ids[41], raw_spans=[[40, 799, 837]])],
                human_review={"version": 1}, tracking_continuity={})
    touch = dict(track_id=41, frame=818)
    touch_machine._check_contact_evidence([touch], data)
    assert touch["track_id"] is None and touch["candidate_track_id"] == 41


def test_switch_requires_independent_reads_and_physical_break():
    samples = points(9914, 10196) + points(10201, 10396)
    evidence = [(9988, 18), (10132, 18), (10204, 1), (10252, 1)]
    tracks, ids, meta, _ = split(samples, evidence, None, True)
    assert len(tracks) == 2 and sum(map(len, tracks.values())) == len(samples)
    assert [v["proposed_number"] for v in ids.values()] == [18, 1]
    for tid, i in ids.items():
        assert i["number"] is None and i["review_reason"] == "switch"
        assert all(e["frame"] in meta[tid]["frames"] for e in i["per_image"])
        assert all(e["crop_file"].endswith(str(e["source_idx"]) + ".png") for e in i["per_image"])
    # A second view of one frame cannot prove a change of player.
    assert len(split(samples, evidence[:3] + [evidence[2]], None, True)[0]) == 1
    assert len(split(points(9914, 10396), evidence, None, True)[0]) == 1
    assert len(split(samples, evidence, 18, False)[0]) == 2


def test_static_sideline_separates_without_deleting_the_player():
    samples = points(3316, 3388, x=-.15) + points(3402, 3409) + points(3470, 3700, 2)
    tracks, ids, _, _ = split(samples, [(3582, 11), (3678, 11)], 11)
    assert len(tracks) == 3 and [v.get("review_reason") for v in ids.values()] == [
        "sideline", "unsupported", None]
    assert [len(x) for x in tracks.values()] == [72, 7, 230]
    assert jersey_id.confirmed_dorsal(ids[1]) == 11


def payload(tmp_path):
    tracks, ids, _, _ = split(points(1, 40) + points(41, 60, 2), [(2, 2), (27, 2)])
    rows = [dict(id=i, side="A", identity=ids[i]) for i in tracks]
    cases = review.review_cases(rows, tracks)
    d = dict(tracks=rows, human_review=dict(version=1, cases=cases),
             track_samples=[dict(id=i, samples=ss) for i, ss in tracks.items()],
             pose_stats={"41": {}}, video="</script><b>unsafe</b>", fps=60, total_frames=60)
    raw = json.dumps(d).encode()
    (tmp_path / "scouting_data.json").write_bytes(raw)
    return d, raw, dict(version=1, digest=hashlib.sha256(raw).hexdigest(),
                        changes=[dict(id=41, action="confirm", number=18)])


def test_review_is_offline_bound_and_non_destructive(tmp_path):
    data, raw, decisions = payload(tmp_path)
    review.write_review(tmp_path, data, {})
    html = (tmp_path / "revision.html").read_text(encoding="utf-8")
    assert "</script><b>" not in html and decisions["digest"] in html
    path = tmp_path / "decisiones.json"
    path.write_text(json.dumps(decisions))
    saved = review.save_reviewed(tmp_path, path)
    result = json.loads(saved.read_bytes())
    assert [t["number"] for t in result["roster_detected"]] == [2, 18]
    assert jersey_id.confirmed_dorsal(result["tracks"][1]["identity"]) == 18
    assert result["human_review"]["pending_ids"] == []
    assert result["human_review"]["changes"][0]["original"]["proposed_number"] == 2
    assert (tmp_path / "scouting_data.json").read_bytes() == raw
    with pytest.raises(FileExistsError):
        review.save_reviewed(tmp_path, path)
    with pytest.raises(ValueError):
        review.adjudicate(raw + b" ", decisions)


def test_pending_unknown_and_excluded_remain_distinct(tmp_path):
    _, raw, d = payload(tmp_path)
    for action in ("exclude", "unknown"):
        out = review.adjudicate(raw, dict(d, changes=[dict(id=41, action=action)]))
        assert len(out["tracks"]) == len(out["track_samples"]) == (1 if action == "exclude" else 2)
        assert ("41" in out["pose_stats"]) == (action != "exclude")
        assert out["human_review"]["pending_ids"] == []
        assert len(out["roster_detected"]) == 1


@pytest.mark.parametrize("value", [True, 100, 0, -1, 2.7, "21"])
def test_reject_bad_dorsals(tmp_path, value):
    _, raw, d = payload(tmp_path)
    d["changes"][0]["number"] = value
    with pytest.raises(ValueError):
        review.adjudicate(raw, d)


def test_reject_duplicate_and_simultaneous_assignments(tmp_path):
    data, raw, d = payload(tmp_path)
    with pytest.raises(ValueError):
        review.adjudicate(raw, dict(d, changes=d["changes"] * 2))
    data["track_samples"][1]["samples"][0]["frame"] = 12
    raw = json.dumps(data).encode()
    d["changes"][0]["number"] = 2
    with pytest.raises(ValueError, match="coincide"):
        review.adjudicate(raw, dict(d, digest=hashlib.sha256(raw).hexdigest()))


def test_v4c_isolated_detour_requires_two_supported_legs():
    frames = [8149, 8150, 8151, 8152, 8158, 8160, 8166, 8168]
    pts = [(1122, 783), (1111, 801), (1108, 824), (1105, 841),
           (659, 637), (651, 626), (1016, 900), (1022, 902)]
    detours = []
    mask = physics.gate_v4c_points(pts, frames, fps=60, stride=1, frame_width=1920, detours=detours)
    assert detours == [8158, 8160]
    assert mask.tolist() == [True, True, True, True, False, False, True, True]
    assert not physics._detours(np.asarray(pts[:-1]), np.asarray(frames[:-1]),
                                np.ones(7, bool), 60, 1920)


def test_low_confidence_floor_pose_and_visual_gap_limits():
    xy, sc = np.zeros((1, 17, 2)), np.ones((1, 17))
    xy[0, 5], xy[0, 11] = [15, 20], [60, 22]
    box = [0, 0, 90, 40]
    assert supported_floor_pose(xy, sc, 0, box)
    sc[0, 5] = .2
    assert not supported_floor_pose(xy, sc, 0, box)
    a, b = dict(frame=0, bbox=box, _fragment=3), dict(frame=22, bbox=box, _fragment=3)
    assert len(list(visual_gaps([a, b], 60))) == 21
    assert not list(visual_gaps([a, dict(b, frame=25)], 60))
    assert not list(visual_gaps([a, dict(b, _fragment=4)], 60))
