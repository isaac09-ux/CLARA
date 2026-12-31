"""Quality & reliability regression tests for Phase 1 + multi-switch (#2, #3, #6, 6v16, harvest, staff)."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fragment_review  # noqa: E402
import identity_switch  # noqa: E402
import jersey_id as ji  # noqa: E402
from player_registry import rebuild  # noqa: E402
from tracking_continuity import (  # noqa: E402
    detect_side_change_epochs,
    filter_sideline_staff_outliers,
)


def _textured_frame(seed: int, h: int = 360, w: int = 640) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    cv2.rectangle(img, (220, 80), (360, 310), (40, 60, 190), -1)
    cv2.putText(img, str((seed % 89) + 10), (255, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    return img


def _pose(cx: float = 290.0, top_y: float = 100.0):
    kp = [[0.0, 0.0] for _ in range(17)]
    sc = [0.0 for _ in range(17)]
    kp[0], sc[0] = [cx, top_y], 0.95       # nose
    kp[5], sc[5] = [cx - 32, top_y + 35], 0.95
    kp[6], sc[6] = [cx + 32, top_y + 35], 0.95
    kp[11], sc[11] = [cx - 26, top_y + 125], 0.95
    kp[12], sc[12] = [cx + 26, top_y + 125], 0.95
    return {"kp": kp, "sc": sc}


def _make_resp(crops, *, number, confidence=0.92, mixed=False, per_readings=None, distinct=None):
    if per_readings is None:
        per_readings = [number] * len(crops)
    per_image = [
        {
            "idx": c.idx,
            "frame": c.frame,
            "reading": r,
            "legible": r is not None,
            "view": "back" if r is not None else "blurry",
        }
        for c, r in zip(crops, per_readings)
    ]
    if distinct is None:
        distinct = sorted({r for r in per_readings if r is not None})
    return {
        "per_image": per_image,
        "number": number,
        "second_choice": None,
        "confidence": confidence,
        "mixed_identities": mixed,
        "distinct_numbers": distinct,
        "reason": "synthetic",
    }


class TestOcrRegistryParityAndPartialDigits(unittest.TestCase):
    def test_partial_digit_6_vs_16_blocked_when_6_active_on_same_side(self):
        # Exact Side B scenario from b5e51c: #6 (T4) and #16 (T26 clean, T27 partial) on same side.
        crops = [
            ji.PreparedCrop(0, 10, "tight", b"png", 0.9),
            ji.PreparedCrop(1, 20, "tight", b"png", 0.9),
            ji.PreparedCrop(2, 30, "wide", b"png", 0.9),
            ji.PreparedCrop(3, 40, "tight", b"png", 0.9),
        ]
        # Track 27 has 16 on tight/wide + partial 6 on tight crop.
        raw_27 = _make_resp(crops, number=16, confidence=0.90, per_readings=[16, 6, 16, 16])
        norm_27 = ji._normalize_helium_payload(raw_27, crops)
        self.assertTrue(norm_27["partial_digit_exception"])
        self.assertTrue(norm_27["auto_merge_eligible"])

        # Track 4 is confirmed #6 on the same side B; Track 26 is clean #16 (frames 100..150).
        ident_4 = dict(
            number=6, confidence=0.96, votes=2, confirmed_frames=2,
            mixed_identities=False, needs_review=False, auto_merge_eligible=True,
            per_image=[
                {"frame": 10, "reading": 6, "legible": True, "variant": "wide"},
                {"frame": 30, "reading": 6, "legible": True, "variant": "tight"},
            ],
        )
        ident_26 = dict(
            number=16, confidence=0.95, votes=2, confirmed_frames=2,
            mixed_identities=False, needs_review=False, auto_merge_eligible=True,
            per_image=[
                {"frame": 110, "reading": 16, "legible": True, "variant": "wide"},
                {"frame": 130, "reading": 16, "legible": True, "variant": "tight"},
            ],
        )
        ident_27 = dict(norm_27, votes=norm_27["agree_tiles"])
        identities = {4: ident_4, 26: ident_26, 27: ident_27}
        meta = {
            4: {"side": "B", "frames": set(range(0, 60))},
            26: {"side": "B", "frames": set(range(100, 160))},
            27: {"side": "B", "frames": set(range(0, 60))},
        }
        ji.resolve_side_conflicts(identities, meta)

        # Because #6 is active on side B, T27's partial_digit_exception MUST be revoked.
        self.assertFalse(identities[27]["partial_digit_exception"])
        self.assertTrue(identities[27]["needs_review"])
        self.assertFalse(identities[27]["auto_merge_eligible"])

        # Crucially: stitch_tracks_by_identity MUST NOT merge T27 into clean T26 (no poisoning!).
        filtered = {
            4: [{"frame": f, "court_x": 7.0, "court_y": 12.0} for f in range(0, 60)],
            26: [{"frame": f, "court_x": 4.0, "court_y": 15.0} for f in range(100, 160)],
            27: [{"frame": f, "court_x": 4.0, "court_y": 15.0} for f in range(0, 60)],
        }
        merged = ji.stitch_tracks_by_identity(filtered, identities, tracks_meta=meta)
        self.assertEqual(merged["aliases"], {})

        # Offline player_registry.rebuild() enforces the exact same rule even without resolve_side_conflicts.
        data = {
            "fps": 60, "stride": 1,
            "tracks": [
                {"id": 4, "side": "B", "identity": dict(ident_4, identity_scope="side:B", scope_stable=True)},
                {"id": 26, "side": "B", "identity": dict(ident_26, identity_scope="side:B", scope_stable=True)},
                {"id": 27, "side": "B", "identity": dict(norm_27, votes=3, identity_scope="side:B", scope_stable=True)},
            ],
            "track_samples": [
                {"id": 4, "samples": [{"frame": f} for f in range(0, 60)]},
                {"id": 26, "samples": [{"frame": f} for f in range(100, 160)]},
                {"id": 27, "samples": [{"frame": f} for f in range(0, 60)]},
            ],
        }
        rebuild(data)
        by_id = {r["id"]: r["player_status"] for r in data["tracks"]}
        self.assertEqual(by_id[4], "confirmed")
        self.assertEqual(by_id[26], "confirmed")
        self.assertEqual(by_id[27], "review")

    def test_partial_digit_allowed_consistently_when_single_digit_not_on_side_and_wide_clean(self):
        crops = [
            ji.PreparedCrop(0, 10, "tight", b"png", 0.9),
            ji.PreparedCrop(1, 20, "tight", b"png", 0.9),
            ji.PreparedCrop(2, 30, "wide", b"png", 0.9),
            ji.PreparedCrop(3, 40, "tight", b"png", 0.9),
        ]
        # Clean case: #6 is NOT on side B, partial 6 only on tight crop.
        raw_27 = _make_resp(crops, number=16, confidence=0.90, per_readings=[16, 6, 16, 16])
        norm_27 = ji._normalize_helium_payload(raw_27, crops)
        self.assertTrue(norm_27["partial_digit_exception"])
        data = {
            "fps": 60, "stride": 1,
            "tracks": [
                {"id": 27, "side": "B", "identity": dict(norm_27, votes=3, identity_scope="side:B", scope_stable=True)},
            ],
            "track_samples": [
                {"id": 27, "samples": [{"frame": f} for f in range(0, 60)]},
            ],
        }
        rebuild(data)
        self.assertEqual(data["tracks"][0]["player_status"], "confirmed")

        # Wide crop showing single digit 6 MUST NOT get partial_digit_exception!
        crops_wide_6 = [
            ji.PreparedCrop(0, 10, "tight", b"png", 0.9),
            ji.PreparedCrop(1, 20, "wide", b"png", 0.9),
            ji.PreparedCrop(2, 30, "tight", b"png", 0.9),
            ji.PreparedCrop(3, 40, "tight", b"png", 0.9),
        ]
        raw_w6 = _make_resp(crops_wide_6, number=16, confidence=0.92, per_readings=[16, 6, 16, 16])
        norm_w6 = ji._normalize_helium_payload(raw_w6, crops_wide_6)
        self.assertFalse(norm_w6["partial_digit_exception"])
        self.assertTrue(norm_w6["needs_review"])
        self.assertFalse(norm_w6["auto_merge_eligible"])

    def test_pass1_min_wide_two_selects_two_wide_and_two_tight(self):
        cands = [
            ji.CropCandidate(f, 0.7 + 0.02 * i, 100.0, 40, 0.5, True,
                             tight_png=b"t", wide_png=b"w")
            for i, f in enumerate([0, 20, 40, 60, 80, 100])
        ]
        p1 = ji.build_pass1_crops(cands, min_wide=2)
        self.assertEqual(len(p1), 4)
        self.assertEqual([c.variant for c in p1].count("wide"), 2)
        self.assertEqual([c.variant for c in p1].count("tight"), 2)


class TestHarvestStarvationAndStaffFilter(unittest.TestCase):
    def test_initial_burst_harvests_four_frames_in_one_second_track(self):
        with TemporaryDirectory() as tmp:
            ident = ji.JerseyIdentifier(
                fps=60.0,
                min_harvest_interval_s=0.4,
                initial_burst=4,
                spill_root=tmp,
                async_harvest=False,
            )
            self.addCleanup(ident.close)
            bbox = [220.0, 80.0, 360.0, 310.0]
            pose = _pose()
            for f in range(66):  # 1.1 seconds @ 60fps
                ident.observe(1, _textured_frame(f), bbox, pose=pose, frame_idx=f)
            merged = ident.merge_post_stitch_candidates()
            self.assertGreaterEqual(len(merged[1]), 4)

    def test_fallback_harvest_rescues_low_blur_track_while_preserving_face_privacy(self):
        with TemporaryDirectory() as tmp:
            ident = ji.JerseyIdentifier(
                fps=60.0,
                min_blur_var=5000.0,  # artificially reject all strict frames
                enable_fallback_harvest=True,
                fallback_min_blur_var=5.0,
                spill_root=tmp,
                async_harvest=True,
            )
            self.addCleanup(ident.close)
            bbox = [220.0, 80.0, 360.0, 310.0]
            pose = _pose(top_y=100.0)
            for f in range(60):
                ident.observe(7, _textured_frame(f), bbox, pose=pose, frame_idx=f)
            merged = ident.merge_post_stitch_candidates()
            self.assertEqual(len(ident._candidates.get(7, [])), 0)
            self.assertGreaterEqual(len(merged[7]), 2)
            self.assertLessEqual(len(merged[7]), 4)

    def test_sideline_staff_filter_excludes_coach_but_keeps_diving_player(self):
        base = np.zeros(32, dtype=np.float32)
        base[:16] = 1.0
        base /= np.linalg.norm(base)
        coach = np.zeros(32, dtype=np.float32)
        coach[16:] = 1.0
        coach /= np.linalg.norm(coach)

        filtered = {
            1: [{"frame": f, "court_x": 4.0, "court_y": 13.0} for f in range(30)],
            2: [{"frame": f, "court_x": 6.0, "court_y": 14.0} for f in range(30)],
            98: [{"frame": f, "court_x": -0.30, "court_y": 16.0} for f in range(30)],  # diving player
            55: [{"frame": f, "court_x": -0.32, "court_y": 16.6} for f in range(30)],  # coach
            63: [{"frame": f, "court_x": -0.45, "court_y": 16.6} for f in range(30)],  # coach
        }
        track_emb = {
            1: base,
            2: base,
            98: (0.98 * base + 0.02 * coach) / np.linalg.norm(0.98 * base + 0.02 * coach),
            55: (0.70 * base + 0.714 * coach) / np.linalg.norm(0.70 * base + 0.714 * coach),
            63: (0.74 * base + 0.672 * coach) / np.linalg.norm(0.74 * base + 0.672 * coach),
        }
        excluded = filter_sideline_staff_outliers(filtered, track_emb, court_w=9.0, court_h=18.0)
        self.assertEqual(set(excluded.keys()), {55, 63})
        self.assertNotIn(98, excluded)


class TestMultiSwitchReResolveAndEpochs(unittest.TestCase):
    def test_multi_switch_three_players_splits_into_three_pieces(self):
        # Track 7 contains 3 players: #11 (0..79), #23 (80..159), #6 (160..239)
        # with motion jumps at frames 80 and 160.
        samples = []
        for f in range(240):
            x = 0 if f < 80 else (50 if f < 160 else 100)
            samples.append({"frame": f, "_fragment": 7, "bbox": [x, 0, x + 40, 100], "court_y": 12.0})
        ident = {
            "number": None,
            "mixed_identities": True,
            "needs_review": True,
            "per_image": [
                {"frame": 10, "legible": True, "reading": 11},
                {"frame": 60, "legible": True, "reading": 11},
                {"frame": 95, "legible": True, "reading": 23},
                {"frame": 140, "legible": True, "reading": 23},
                {"frame": 175, "legible": True, "reading": 6},
                {"frame": 220, "legible": True, "reading": 6},
            ],
        }
        events = identity_switch.detect({7: samples}, {7: ident}, 60.0, 1)
        self.assertIn(7, events)
        self.assertEqual(events[7]["cuts"], [80, 160])

        meta = {7: {"side": "B", "identity_scope": "side:B:epoch:1", "scope_stable": True, "orientation_epoch": 1}}
        parts, ids, new_meta, sources = fragment_review.partition(
            {7: samples}, {7: ident}, meta, {7: 7}, 60.0, 1, None, 9.0, lambda _: None,
            switches=events, switches_only=True,
        )
        self.assertEqual(len(parts), 3)
        ranges = sorted((ss[0]["frame"], ss[-1]["frame"]) for ss in parts.values())
        self.assertEqual(ranges, [(0, 79), (80, 159), (160, 239)])
        # Epoch suffix is preserved on all 3 split pieces!
        for tid in parts:
            self.assertEqual(new_meta[tid]["identity_scope"], "side:B:epoch:1")

    def test_re_resolve_tracks_confirms_clean_pieces_and_keeps_weak_on_review(self):
        with TemporaryDirectory() as tmp:
            def mock_call(crops, pass_num, budget):
                frames = [c.frame for c in crops]
                if all(f < 100 for f in frames):
                    return _make_resp(crops, number=11, confidence=0.94)
                if all(f >= 100 for f in frames):
                    return _make_resp(crops, number=23, confidence=0.95)
                return _make_resp(crops, number=None, confidence=0.2, mixed=True, per_readings=[None] * len(crops))

            ident = ji.JerseyIdentifier(
                call_fn=mock_call, fps=60.0, initial_burst=4, max_workers=2, spill_root=tmp
            )
            self.addCleanup(ident.close)
            bbox = [220.0, 80.0, 360.0, 310.0]
            pose = _pose()
            for f in (10, 25, 40, 110, 125, 140):
                ident.observe(23, _textured_frame(f), bbox, pose=pose, frame_idx=f)

            identities = {
                23: {"number": None, "continuity_pending": True, "needs_review": True, "auto_merge_eligible": False},
                101: {"number": None, "continuity_pending": True, "needs_review": True, "auto_merge_eligible": False},
            }
            meta = {
                23: {"side": "B", "identity_scope": "side:B", "scope_stable": True, "frames": set(range(0, 100))},
                101: {"side": "B", "identity_scope": "side:B", "scope_stable": True, "frames": set(range(100, 200))},
            }
            identities, _ = ident.re_resolve_tracks(
                [23, 101],
                identities=identities,
                parent_by_piece={23: 23, 101: 23},
                tracks_meta=meta,
                fps=60.0,
            )
            self.assertEqual(identities[23]["number"], 11)
            self.assertFalse(identities[23]["continuity_pending"])
            self.assertTrue(identities[23]["re_resolved_after_switch"])
            self.assertEqual(identities[101]["number"], 23)
            self.assertFalse(identities[101]["continuity_pending"])
            self.assertTrue(identities[101]["re_resolved_after_switch"])

    def test_detect_side_change_epochs_isolates_opponents_across_sets(self):
        # Set 1 (frames 0..1799): team A on side A (y=4), team B on side B (y=14).
        # Set 2 (frames 1800..3599): swapped — team B on side A (y=4), team A on side B (y=14).
        filtered = {}
        teams = {}
        for i in range(3):
            filtered[1 + i] = [{"frame": f, "court_x": 2.0 + i, "court_y": 4.0} for f in range(0, 1800, 30)]
            teams[1 + i] = "A"
            filtered[11 + i] = [{"frame": f, "court_x": 2.0 + i, "court_y": 14.0} for f in range(0, 1800, 30)]
            teams[11 + i] = "B"
            filtered[21 + i] = [{"frame": f, "court_x": 2.0 + i, "court_y": 4.0} for f in range(1800, 3600, 30)]
            teams[21 + i] = "B"
            filtered[31 + i] = [{"frame": f, "court_x": 2.0 + i, "court_y": 14.0} for f in range(1800, 3600, 30)]
            teams[31 + i] = "A"
        # Track spanning the set boundary -> flagged side_change_detected!
        filtered[99] = [{"frame": f, "court_x": 4.0, "court_y": 4.0} for f in range(1700, 1900, 10)]
        teams[99] = "A"

        bounds, epochs = detect_side_change_epochs(filtered, teams, team_sep=0.45, net_y=9.0, fps=60.0)
        self.assertEqual(bounds, [1800])
        self.assertEqual(epochs[1]["orientation_epoch"], 0)
        self.assertEqual(epochs[21]["orientation_epoch"], 1)
        self.assertTrue(epochs[99]["side_change_detected"])

        # Player #15 on side A in Set 1 vs opponent #15 on side A in Set 2 NEVER merge in player_registry!
        data = {
            "fps": 60, "stride": 30,
            "tracks": [
                {
                    "id": 1, "side": "A", "orientation_epoch": 0,
                    "identity": {
                        "number": 15, "confidence": 0.96, "scope_stable": True,
                        "identity_scope": "side:A:epoch:0", "auto_merge_eligible": True,
                        "per_image": [{"frame": 0, "legible": True, "reading": 15},
                                      {"frame": 30, "legible": True, "reading": 15}],
                    },
                },
                {
                    "id": 21, "side": "A", "orientation_epoch": 1,
                    "identity": {
                        "number": 15, "confidence": 0.96, "scope_stable": True,
                        "identity_scope": "side:A:epoch:1", "auto_merge_eligible": True,
                        "per_image": [{"frame": 1800, "legible": True, "reading": 15},
                                      {"frame": 1830, "legible": True, "reading": 15}],
                    },
                },
            ],
            "track_samples": [
                {"id": 1, "samples": filtered[1]},
                {"id": 21, "samples": filtered[21]},
            ],
        }
        rebuild(data)
        self.assertNotEqual(data["tracks"][0]["player_id"], data["tracks"][1]["player_id"])

        # Manual set_boundaries works even when team_sep < 0.15!
        m_bounds, m_epochs = detect_side_change_epochs(
            filtered, {}, team_sep=0.02, net_y=9.0, fps=60.0, set_boundaries=[1800]
        )
        self.assertEqual(m_bounds, [1800])
        self.assertEqual(m_epochs[1]["orientation_epoch"], 0)
        self.assertEqual(m_epochs[21]["orientation_epoch"], 1)


if __name__ == "__main__":
    unittest.main()
