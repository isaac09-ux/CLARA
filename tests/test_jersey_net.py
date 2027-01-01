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
    assert result["net_ocr_before_veto"]["confirmed_frames"] == 4
    assert result["net_ocr_before_veto"]["confidence"] == .97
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
    other.update(net_ocr_before_veto=dict(confidence=.95), net_start_support=[dict(witness=2)])
    _, parts, _, _ = fragment_review.partition(
        {1: samples}, {1: other}, {1: {}}, {1: 1}, 60, 1, None, None,
        ji.confirmed_dorsal, switches={1: change})
    assert [r["net_blocked_frames"] for r in parts.values()] == [[45], []]
    assert all("net_ocr_before_veto" not in r and "net_start_support" not in r for r in parts.values())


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


def motion_samples(first=0, count=45):
    def sample(f):
        x = 120 + f
        kp = [[0, 0]] * 17
        kp[5], kp[6] = [x - 8, 40], [x + 8, 40]
        kp[11], kp[12] = [x - 6, 65], [x + 6, 65]
        return dict(frame=f, _fragment=1, bbox=[x-20, 15, x+20, 115],
                    pose=dict(kp=kp, sc=[.96] * 17))
    return [sample(f) for f in range(first, first+count)]


@pytest.mark.parametrize("workers", [1, 2])
def test_net_start_needs_two_own_votes_and_independent_support(workers):
    calls = []

    def ocr(crops, stage, budget):
        calls.append([c.frame for c in crops])
        return dict(number=17, mixed_identities=False, confidence=.92, distinct_numbers=[17],
                    per_image=[dict(idx=c.idx, legible=c.frame >= 25,
                                    reading=17 if c.frame >= 25 else None) for c in crops])

    tracks = {1: motion_samples(), 2: motion_samples(77, 25)}
    meta = {t: dict(side="A", scope_stable=True, frames={s["frame"] for s in ss})
            for t, ss in tracks.items()}
    reader = ji.JerseyIdentifier(call_fn=ocr, max_workers=workers, fps=30)
    reader._candidates = {
        1: [candidate(f, f < 9) for f in (0, 4, 8, 12, 20, 25, 39)],
        2: [candidate(f, False) for f in (77, 85, 90, 100)],
    }
    ids, _ = reader.resolve(tracks_meta=meta, physical_tracks=tracks, fps=30)
    assert sorted(calls) == [[12, 20, 25, 39], [77, 85, 90, 100]]
    proof = [dict(track=1, witness=2, votes=[25, 39])]
    assert ids[1]["net_start_support"] == proof
    assert ids[1]["confirmed_frames"] == 2 and ji.confirmed_dorsal(ids[1]) == 17
    assert ids[1]["confidence"] == .92 and ids[1]["net_blocked_frames"] == [0, 4, 8]
    merged = ji.stitch_tracks_by_identity(tracks, ids, tracks_meta=meta)
    assert merged["identities"][1]["net_start_support"] == proof
    assert merged["identities"][1]["confirmed_frames"] == 6
    assert merged["tracks"][1] == tracks[1] + tracks[2]


@pytest.mark.parametrize("bad", [
    "gap", "seam", "jump", "weak_pose", "missing_pose", "dive", "nan", "interpolated",
    "not_first", "late", "tail", "near_duplicates", "one_vote", "outside", "no_fps",
])
def test_net_start_abstains_on_bad_motion_or_unsupported_frames(bad):
    ss = motion_samples()
    blocked, votes, fps = [0, 8], {25, 39}, 30
    if bad == "gap":
        del ss[17]
    elif bad == "seam":
        ss[17]["_fragment"] = 7
    elif bad == "jump":
        ss[17]["bbox"][3] += 20
    elif bad == "weak_pose":
        ss[17]["pose"]["sc"][11] = .3
    elif bad == "missing_pose":
        del ss[17]["pose"]
    elif bad == "dive":
        ss[17]["_dive_anchor"] = 16
    elif bad == "nan":
        ss[17]["bbox"][1] = float("nan")
    elif bad == "interpolated":
        ss[17]["is_interpolated"] = True
    elif bad == "not_first":
        blocked = [8]
    elif bad == "late":
        blocked = [0, 17]
    elif bad == "tail":
        blocked, votes = [6, 9], {1, 5}
    elif bad == "near_duplicates":
        votes = {25, 26}
    elif bad == "one_vote":
        votes = {25}
    elif bad == "outside":
        votes = {25, 50}
    elif bad == "no_fps":
        fps = None
    assert not ji.continuous_net_start(ss, blocked, votes, fps)


@pytest.mark.parametrize("bad", [
    "missing", "scope", "unstable", "overlap", "far", "rival", "weak", "pending",
    "also_blocked", "no_own_confidence", "dissent", "alternative", "wrong_frames", "switch",
    "witness_conflict", "witness_alternative",
])
def test_net_start_never_borrows_a_number_or_displaces_a_rival(bad):
    def read(frames):
        return dict(number=17, confidence=.98, reason="", mixed_identities=False,
                    auto_merge_eligible=True, distinct_numbers=[17],
                    per_image=[dict(frame=f, reading=17, legible=True) for f in frames])

    meta = {1: dict(side="A", scope_stable=True, frames=set(range(45))),
            2: dict(side="A", scope_stable=True, frames=set(range(77, 102)))}
    ids = {1: dict(read([25, 39]), net_blocked_frames=[0, 4, 8]), 2: read([77, 85])}
    if bad == "missing":
        del ids[2]
    elif bad == "scope":
        meta[2]["side"] = "B"
    elif bad == "unstable":
        meta[1]["scope_stable"] = False
    elif bad == "overlap":
        meta[2]["frames"].add(44)
    elif bad == "far":
        meta[2]["frames"] = {150, 160}
        ids[2] = read([150, 160])
    elif bad == "rival":
        meta[3] = dict(side="A", frames={25, 40})
        ids[3] = read([25, 40])
    elif bad == "witness_conflict":
        meta[3] = dict(side="A", frames={79, 81})
        ids[3] = read([79, 81])
    elif bad == "witness_alternative":
        ids[2]["second_choice"] = 7
    elif bad == "weak":
        ids[2]["confidence"] = .8
    elif bad == "pending":
        ids[2]["continuity_pending"] = True
    elif bad == "also_blocked":
        ids[2]["net_blocked_frames"] = [79]
    elif bad == "no_own_confidence":
        ids[1]["confidence"] = .8
    elif bad == "dissent":
        ids[1]["per_image"].append(dict(frame=36, reading=7, legible=True))
    elif bad == "alternative":
        ids[1]["second_choice"] = 7
    elif bad == "wrong_frames":
        meta[1]["frames"].remove(14)
    elif bad == "switch":
        meta[1]["side_change_detected"] = True
    ji._guard_net_results(ids, meta, {1: motion_samples()}, 30)
    assert ids[1]["number"] is None and ids[1]["proposed_number"] == 17
    assert ids[1]["review_reason"] == "net_occlusion" and ids[1]["continuity_pending"]
    assert not ids[1].get("net_start_support")


def test_replay_includes_excluded_sources_and_motion_never_restores_votes():
    from scripts.gcp.check_net_ocr import check_motion, plan
    row = dict(id=8, raw_spans=[[1, 0, 44]], samples=45,
               identity=dict(proposed_number=17, net_blocked_frames=[0, 4, 8],
                             per_image=[dict(frame=f, legible=True, reading=17) for f in (25, 39)]))
    data, raw = dict(tracks=[row], fps=30), {"1": motion_samples()}
    tasks = plan(data, raw, [8])
    assert sorted(tasks) == [0, 4, 8, 25, 39] and tasks[0] == [(8, [], raw["1"][0])]
    assert list(check_motion(data, raw, [8]))[0]["solo_condicion_fisica"] is True
    assert row["identity"].get("number") is None
    row["raw_spans"] = [[1, 0, 12], [1, 14, 44]]
    assert list(check_motion(data, raw, [8]))[0]["solo_condicion_fisica"] is False


def test_split_cannot_use_a_sibling_as_net_start_support(tmp_path):
    def ocr(crops, stage, budget):
        return dict(number=9, mixed_identities=False, confidence=.97, distinct_numbers=[9],
                    per_image=[dict(idx=c.idx, legible=True, reading=9) for c in crops])

    reader = ji.JerseyIdentifier(call_fn=ocr, max_workers=2, fps=30, spill_root=tmp_path)
    reader._ensure_harvest_dir()
    reader._candidates = {1: [candidate(f, f == 0) for f in (0, 8, 19, 52, 72)]}
    meta = {1: dict(side="A", scope_stable=True, frames=set(range(40))),
            2: dict(side="A", scope_stable=True, frames=set(range(42, 73)))}
    try:
        ids, _ = reader.re_resolve_tracks([1, 2], identities={}, parent_by_piece={1: 1, 2: 1},
                                          tracks_meta=meta, fps=30)
    finally:
        reader.close()
    assert ji.confirmed_dorsal(ids[2]) == 9
    assert ids[1]["number"] is None and ids[1]["continuity_pending"]
    assert ids[1]["net_ocr_before_veto"]["confidence"] == .97
    assert ids[1]["review_reason"] == "net_occlusion"
