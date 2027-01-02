"""Regression cases modeled on smoke_20261010. Synthetic geometry, no API requests."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ball_trajectory_physics as physics
import ball_tracker
import ball_trajectory
import clara
import contact_events
import detections_adapter as da
import jersey_id
from rally_engine import poses as rally_poses
from tracking_continuity import CrossingGuard, dive_continuation, raw_spans, visual_gaps


def sample(f, x):
    return dict(frame=f, bbox=[x, 0, x+40, 100], court_x=2., court_y=4.)


def crossing(positions):
    guard = CrossingGuard(30, 1)
    tracks = {10: [], 33: []}
    for f, coords in enumerate(positions):
        people = []
        for tid, x in zip(tracks, coords):
            if x is not None:
                s = sample(f, x)
                tracks[tid].append(s)
                people.append((tid, s, s["bbox"]))
        guard.observe(f, people)
    return guard.partition(tracks)


def confirmed(number):
    return dict(number=number, confidence=.92, votes=2,
                identity_scope="side:A", scope_stable=True)


class TestCrossing(unittest.TestCase):
    def test_occlusion_cannot_be_stitched_back_by_distance(self):
        # T10 and T33 overlap and the incoming numbers are reversed at exit.
        tracks, starts, ends, ranges = crossing(
            [(0, 70), (10, 55), (20, 39), (28, None), (22, 40), (10, 55), (0, 70)])
        self.assertEqual(ends, {10, 33})
        self.assertEqual(starts, {34, 35})
        self.assertEqual(ranges[10], [(0, 1, 10), (5, 6, 34)])
        stopped = clara.stitch_tracks(tracks, 30, protected_starts=starts, protected_ends=ends)
        self.assertEqual(len(stopped), 4)
        labels = {10: confirmed(1), 33: confirmed(18), 34: confirmed(18), 35: confirmed(1)}
        result = clara.stitch_tracks_by_identity(stopped, labels)
        self.assertEqual(result["aliases"], {34: 33, 35: 10})
        self.assertEqual(result["segment_ranges"][10], [[0, 1], [5, 6]])
        labels[35]["mixed_identities"] = True
        self.assertNotIn(35, clara.stitch_tracks_by_identity(stopped, labels)["aliases"])

    def test_same_kit_rebound_vs_clean_pass_and_stationary_overlap(self):
        approach = [(0, 70), (10, 55), (20, 45), (29, 30)]
        bounced = crossing(approach + [(20, 45), (10, 55)])
        self.assertEqual(len(bounced[0]), 4)
        clean = crossing(approach + [(45, 20), (55, 10)])
        self.assertEqual(len(clean[0]), 2)
        self.assertFalse(clean[3])
        self.assertFalse(crossing([(0, 10)] * 40)[3])

    def test_crops_routed_by_time_and_disputed_pairs_removed(self):
        ident = object.__new__(jersey_id.JerseyIdentifier)
        ident._harvest_dir = Path("test-only")
        crops = [SimpleNamespace(frame=f) for f in [0, 3, 5]]
        ident._candidates = {10: crops}
        with patch.object(jersey_id, "_unlink_candidate_files") as unlink:
            ident.partition_candidates({10: [(0, 1, 10), (5, 6, 34)]})
        unlink.assert_called_once_with(crops[1], ident._harvest_dir)
        self.assertEqual(ident._candidates, {10: [crops[0]], 34: [crops[2]]})

    def test_final_poses_follow_correct_side_of_crossing(self):
        source = {"10": [sample(i, 10) for i in range(8)],
                  "33": [sample(i, 110) for i in range(8)]}
        final = [dict(sample(f, 0), _fragment=k)
                 for f, k in [(0, 10), (1, 10), (5, 35), (6, 35)]]
        spans = raw_spans(final, {10: 10, 35: 33}, 1)
        self.assertEqual(spans, [[10, 0, 1], [33, 5, 6]])
        data = {"tracks": [{"id": 10, "raw_spans": spans}]}
        mapped = rally_poses.canonical_poses(source, data)
        self.assertEqual(list(mapped), ["10"])
        self.assertEqual([s["bbox"][0] for s in mapped["10"]], [10, 10, 110, 110])
        rows = [dict(sample(1, 0), fragment=10), dict(sample(5, 5), fragment=35)]
        self.assertIsNone(contact_events.player_pos_at_frame(3, rows, 15))
        self.assertEqual(contact_events.player_pos_at_frame(1, rows, 15), (2., 4.))
        self.assertIs(rally_poses.canonical_poses(source, {}), source)

    def test_uncertain_contacts_remain_unassigned(self):
        data = {"tracking_continuity": {}, "tracks": [
            dict(id=10, raw_spans=[[10, 1, 20], [33, 31, 50]]),
            dict(id=33, raw_spans=[[33, 1, 20]], identity=dict(mixed_identities=True))]}
        touches = [dict(track_id=10, frame=5, is_interpolated=True),
                   dict(track_id=33, frame=5), dict(track_id=10, frame=25),
                   dict(track_id=10, frame=40)]
        contact_events.check_contact_evidence(touches, data)
        self.assertEqual([t["track_id"] for t in touches], [None, None, None, 10])
        self.assertEqual([t["candidate_track_id"] for t in touches[:3]], [10, 33, 10])

    def test_visual_persistence_preserves_identity_and_measurements(self):
        for fps in (30, 60):
            a, b = sample(0, 12), sample(round(.35 * fps) + 1, 32)
            filled = list(visual_gaps([a, b], fps))
            self.assertEqual(len(filled), b["frame"] - 1)
            self.assertTrue(all(12 < bb[0] < 32 for _, bb in filled))
            self.assertEqual(a, sample(0, 12))
            self.assertEqual(b["bbox"], [32, 0, 72, 100])
            self.assertFalse(list(visual_gaps([a], fps)))
            self.assertFalse(list(visual_gaps([a, b], fps, [b["frame"]])))
            self.assertFalse(list(visual_gaps([dict(a, fragment=1), dict(b, fragment=2)], fps)))
            for other in (dict(b, frame=b["frame"] + 1), sample(b["frame"], 180),
                          dict(b, bbox=[12, 0, 28, 100]), dict(b, bbox=[12, 0, 52, float("nan")])):
                self.assertFalse(list(visual_gaps([a, other], fps)))

    def test_dive_and_visual_gap_are_bounded(self):
        a = sample(0, 12)
        self.assertTrue(dive_continuation([a], [0, 55, 80, 100], 1, 60, 1))
        self.assertFalse(dive_continuation([a], [0, 55, 80, 100], 10, 60, 1))
        self.assertFalse(dive_continuation([a], [310, 55, 400, 100], 1, 60, 1))
        self.assertFalse(dive_continuation([a], [0, 0, 25, 90], 1, 60, 1))
        b = sample(4, 16)
        self.assertEqual(len(list(visual_gaps([a, b], 60))), 3)
        self.assertEqual(list(visual_gaps([a, dict(b, _fragment=2)], 60)), [])
        self.assertEqual(list(visual_gaps([a, sample(35, 16)], 60)), [])


class TestVideoAndBall(unittest.TestCase):
    def test_labels_need_confirmed_number(self):
        self.assertEqual(da.player_label(33), "T33")
        self.assertEqual(da.player_label(33, {}), "#? | T33")
        self.assertEqual(da.player_label(33, {33: 18}), "#18 | T33")
        self.assertEqual(da.player_label(33, {33: 18}, True), "~T33")
        ident = confirmed(18)
        self.assertEqual(jersey_id.confirmed_dorsal(ident), 18)
        for attr in (dict(mixed_identities=True), dict(confidence=.84),
                     dict(votes=1), dict(needs_review=True), dict(conflict_fallback=True)):
            self.assertIsNone(jersey_id.confirmed_dorsal(dict(ident, **attr)))

    def test_different_marks_for_measurement_prediction_and_pause(self):
        cv = Mock()
        p = dict(img_x=984, img_y=46)
        da.draw_ball(cv, None, p)
        cv.rectangle.assert_called_once()
        da.draw_ball(cv, None, dict(p, is_interpolated=True))
        cv.circle.assert_called_once()
        da.draw_ball(cv, None, dict(p, play_state="pause"))
        cv.putText.assert_called_once()
        self.assertEqual(cv.rectangle.call_count, 1)

    def test_v4c_accepts_supported_bounce_but_rejects_single_jump(self):
        frames = list(range(61))
        pts = [(12*f, 900-25*abs(30-f)) for f in frames]
        opts = dict(fps=60, stride=1, frame_width=1920)
        self.assertTrue(physics.gate_v4c_points(pts, frames, **opts)[30])
        pts[30] = (210, 113)
        self.assertFalse(physics.gate_v4c_points(pts, frames, **opts)[30])

    def test_no_blind_extrapolation_and_reconstruction_counts(self):
        def point(f, x, predicted=False):
            return dict(frame=f, img_x=x, img_y=100., is_interpolated=predicted,
                        court_x=None, court_y=None)
        bounded = list(ball_tracker._bounded_predictions([
            point(0, 10), point(1, 999, True), point(2, 30), point(3, 18, True),
            point(28, 370), point(29, 0, True)], 60, 1920))
        self.assertEqual([p["frame"] for p in bounded], [0, 1, 2, 28])
        self.assertEqual(bounded[1]["img_x"], 20)
        self.assertTrue(bounded[1]["is_interpolated"])
        _, summary = ball_trajectory.reconstruct_trajectory(bounded, 60, None, None)
        self.assertEqual(summary["real"], 3)

    def test_pause_splits_play_even_when_shorter_than_grouping_gap(self):
        points = [dict(frame=f, img_x=min(f, 60)*8 + max(f-90, 0)*8, img_y=420,
                       court_x=3., court_y=4.) for f in range(151)]
        pauses = clara._ball_pauses(points, 30, 1280)
        rallies, summary = clara.segment_rallies(points, 30, frame_w=1280)
        self.assertEqual(summary["n_rallies"], 2)
        counts = clara._mark_ball_play(points, rallies, pauses)
        self.assertEqual(sum(counts.values()), len(points))
        self.assertEqual(points[75]["play_state"], "pause")
        self.assertEqual(points[35]["play_state"], "rally")
        touches = [{"frame": f, "track_id": 1} for f in [50, 100]]
        self.assertEqual(len(contact_events.group_into_rallies(touches, 30, pauses=pauses)), 2)
        self.assertEqual(clara._ball_pauses(points[:40], 30, 1280), [])
        self.assertEqual(clara._ball_pauses([points[60], points[90]], 30, 1280), [])


if __name__ == "__main__":
    unittest.main()
