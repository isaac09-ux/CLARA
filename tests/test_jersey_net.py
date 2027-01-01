"""Synthetic torso crops only. No video, model weights, GPU or cloud credentials."""
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import appearance_recovery
import fragment_review
import identity_switch
import jersey_id as ji
from jersey_net import net_over_print


def crop(line=None, digit="8"):
    img = np.full((80, 94, 3), 225, dtype=np.uint8)
    if digit:
        cv2.putText(img, digit, (43, 33), cv2.FONT_HERSHEY_SIMPLEX, .42,
                    (15, 15, 15), 1, cv2.LINE_AA)
    if line is not None:
        cv2.line(img, (0, line), (93, line), (35, 35, 35), 1)
    return img


@pytest.mark.parametrize("digit", ["2", "3", "8"])
def test_intersection_not_proximity(digit):
    assert net_over_print(crop(28, digit))
    assert not net_over_print(crop(18, digit))
    assert not net_over_print(crop(42, digit))
    assert not net_over_print(crop(None, digit))


def test_ignore_empty_band_dark_jersey_and_too_little_context():
    assert not net_over_print(crop(28, ""))
    assert not net_over_print(np.full((90, 90, 3), 40, np.uint8))
    assert not net_over_print(crop(28)[:20])
    short = crop(28, "8")
    short[28, :20] = 220
    assert not net_over_print(short)


@pytest.mark.parametrize("mirror", [False, True])
def test_off_center_print_in_narrow_pose_crop(mirror):
    # On a turned torso, the printed stroke can land near one shoulder.
    # Only one column of the stroke reaches the central half of the crop.
    img = np.full((55, 36, 3), 210, dtype=np.uint8)
    img[18:20] = 45
    img[15:23, 7:10] = 50
    if mirror:
        img = cv2.flip(img, 1)
    assert net_over_print(img)


@pytest.mark.parametrize("top,start,stop,width", [
    (21, 7, 10, 36),  # Cord above the digit
    (15, 1, 4, 36),   # Too close to the edge for a fabric reference
    (15, 3, 10, 36),  # Broad seam in the shoulder area
    (15, 7, 10, 80),  # Background at the edge of a landscape crop
])
def test_reject_unreliable_off_center_marks(top, start, stop, width):
    img = np.full((55, width, 3), 210, dtype=np.uint8)
    img[18:20] = 45
    img[top:23, start:stop] = 50
    assert not net_over_print(img)


def candidate(f, blocked, score=1.):
    img = crop(28 if blocked else 18)
    png = cv2.imencode(".png", img)[1].tobytes()
    return ji.CropCandidate(f, score, 100., 80, .7, True, tight_png=png, wide_png=png)


def resolve(candidates, *, mixed=False):
    calls = []

    def ocr(crops, stage, budget):
        calls.append([c.frame for c in crops])
        return dict(number=None if mixed else 7, mixed_identities=mixed, confidence=.97,
                    distinct_numbers=[7, 15] if mixed else [7],
                    per_image=[dict(idx=c.idx, legible=True,
                                    reading=15 if mixed and c.frame >= 60 else 7)
                               for c in crops])

    reader = ji.JerseyIdentifier(call_fn=ocr, max_workers=1)
    reader._candidates[1] = candidates
    results, _ = reader.resolve(tracks_meta={1: {"side": "A", "frames": {c.frame for c in candidates}}})
    return results[1], reader.last_resolve_stats, calls


def test_no_confirmation_from_prefix_only_and_no_appearance_reuse():
    result, stats, calls = resolve([candidate(i, i >= 4) for i in range(6)])
    assert calls == [[0, 1, 2, 3]]
    assert result["net_blocked_frames"] == [4, 5]
    assert stats["net_blocked_frames"] == 2
    assert result["number"] is None and result["proposed_number"] == 7
    assert result["confirmed_frames"] == 0 and not result["auto_merge_eligible"]
    assert result["review_reason"] == "net_occlusion" and result["continuity_pending"]
    assert ji.confirmed_dorsal(result) is None
    assert not result["mixed_identities"]
    assert identity_switch._candidate_transitions([{"frame": f} for f in range(6)], result) == []
    out, summary = appearance_recovery.recover(None, {1: []}, {}, {1: result},
                                               {1: np.ones(1)}, None, 60, 1, {}, {})
    assert out == {} and summary["excluded"] == [1]


def test_no_request_when_every_frame_is_blocked():
    result, _, calls = resolve([candidate(i, True) for i in range(4)])
    assert not calls and result["total_crops"] == 0
    assert result["needs_review"] and result["number"] is None


def test_clean_support_around_block_and_genuine_switch_are_both_preserved():
    batch = [candidate(f, f == 45) for f in (0, 20, 45, 60, 80)]
    result, _, calls = resolve(batch)
    assert calls == [[0, 20, 60, 80]]
    assert result["number"] == 7 and result["auto_merge_eligible"]
    other, _, calls = resolve(batch, mixed=True)
    assert len(calls) == 2 and all(45 not in call for call in calls)
    assert other["mixed_identities"] and other["number"] is None
    samples = [dict(frame=f, _fragment=int(f >= 60)) for f in range(81)]
    change = identity_switch._candidate(samples, other)
    assert change["cut"] == 60
    _, parts, _, _ = fragment_review.partition(
        {1: samples}, {1: other}, {1: {}}, {1: 1}, 60, 1, None, None,
        ji.confirmed_dorsal, switches={1: change})
    assert [r["net_blocked_frames"] for r in parts.values()] == [[45], []]


def test_reserve_selection_is_frame_unique_and_capped(tmp_path):
    batch = [candidate(i, i == 20) for i in (0, 10, 20, 30)]
    batch.extend([candidate(20, False, .1), candidate(21, False, .1)])
    selected, blocked, added = ji._screen_net(batch, 4, None)
    assert [c.frame for c in selected] == [0, 10, 21, 30]
    assert blocked == [20] and added == 1
    # Same gate on the actual native spill format used by the worker.
    ji._write_native_crop(tmp_path / "wide.npy", crop(28))
    raw = ji.CropCandidate(1, 1., 1., 80, .7, True, wide_file="wide.npy")
    assert ji._screen_net([raw], 4, tmp_path) == ([], [1], 0)


def test_replay_uses_raw_spans_and_groups_duplicate_views():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.gcp.check_net_ocr import plan
    row = dict(id=55, raw_spans=[[15, 1, 12], [28, 14, 18]],
               identity={"per_image": [
                   dict(frame=8, legible=True, reading=18),
                   dict(frame=8, legible=False),
                   dict(frame=14, legible=True, reading=7)]})
    raw = {"15": [{"frame": 8}], "28": [{"frame": 14}]}
    result = plan({"tracks": [row]}, raw, [55])
    assert result[8] == [(55, [18], raw["15"][0])]
    assert result[14] == [(55, [7], raw["28"][0])]
    row["raw_spans"].append([11, 7, 10])
    with pytest.raises(ValueError, match="origen único"):
        plan({"tracks": [row]}, raw, [55])


def test_split_with_unverified_tail_does_not_restore_embedding():
    result, _, _ = resolve([candidate(i, i == 3) for i in range(4)])
    out, summary = appearance_recovery.recover(
        None, {12: []}, {}, {12: result}, {}, None, 60, 1, {3: {"cut": 5}}, {12: 3})
    assert out == {} and summary["excluded"] == [12]
