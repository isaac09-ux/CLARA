"""Reported readings and annotated frames, synthetic motion and shirt colors."""
from collections import Counter
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fragment_review
import identity_switch
import ocr_quota
from contact_events import check_contact_evidence as _check_contact_evidence


def track(start, stop, fragment=42, jump=None):
    samples = []
    for f in range(start, stop):
        x = 40 if jump is not None and f >= jump else 0
        samples.append(dict(frame=f, _fragment=fragment, bbox=[x, 0, x+40, 100]))
    return samples


def identity(values, mixed=True):
    return dict(number=None, mixed_identities=mixed, needs_review=True,
                per_image=[dict(frame=f, legible=n is not None, reading=n) for f, n in values])


class TestContinuity(unittest.TestCase):
    def setUp(self):
        self.tracks = {5: track(0, 1800, 5), 11: track(0, 194, 11, 73),
                       29: track(705, 845, 29)+track(887, 946, 34),
                       21: track(352, 500, 21, 466)}
        self.labels = {
            5: identity([(6, 2), (174, 2), (342, None), (462, None), (593, 2), (708, 2),
                         (854, 6), (1022, 6), (1118, 6), (1358, 6), (1592, 6), (1786, 6)]),
            11: identity([(0, 19), (24, 19), (121, 15), (145, None), (169, 15), (193, 15)]),
            29: identity([(705, 19), (782, None), (830, 13), (887, 3)]),
            21: identity([(352, None), (454, 5), (487, None)], mixed=False)}

    def test_split_only_with_local_evidence(self):
        def colors(video, windows):
            for lo, hi, ss, dest, _ in windows:
                if ss is self.tracks[5]:
                    dest.update({f: (175,)*3 if f < 831 else (30,)*3 for f in range(lo, hi+1)})

        with patch.object(identity_switch, "_colors", colors):
            events = identity_switch.detect(self.tracks, self.labels, 60., 1, "synthetic")
        self.assertEqual({i: (e["cut"], e["reason"]) for i, e in events.items()},
                         {5: (831, "shirt"), 11: (73, "motion"), 29: (887, "fragment")})
        tracks, identities, meta, sources = fragment_review.partition(
            self.tracks, self.labels, {t: {} for t in self.tracks}, {34: 34}, 60., 1,
            None, None, lambda _: None, switches=events, switches_only=True)
        self.assertEqual(len(tracks), 7)
        self.assertEqual(identities[21], self.labels[21])
        for t, ss in self.tracks.items():
            children = [k for k, src in sources.items() if t == src]
            self.assertEqual([s for k in children for s in tracks[k]], ss)
            if t == 21:
                continue
            self.assertEqual(tracks[children[1]][0]["frame"], events[t]["cut"])
            for k in children:
                self.assertTrue(identities[k]["needs_review"])
                self.assertFalse(identities[k]["auto_merge_eligible"])
                self.assertIsNone(identities[k]["number"])
                for crop in identities[k]["per_image"]:
                    self.assertIn(crop["frame"], meta[k]["frames"])
        child = next(k for k in tracks if k != 5 and sources[k] == 5)
        touches = [dict(track_id=child, frame=854)]
        _check_contact_evidence(touches, dict(tracking_continuity={}, tracks=[
            dict(id=child, identity=identities[child], raw_spans=[[5, 831, 1799]])]))
        self.assertIsNone(touches[0]["track_id"])

    def test_no_guessed_frame_from_ocr_or_two_jumps(self):
        events = identity_switch.detect(self.tracks, self.labels, 60., 1)
        self.assertEqual(events[5], dict(start=708, end=854, cut=None, reason="unresolved"))
        samples = track(0, 60, jump=30) + track(60, 194)
        event = identity_switch.detect({80: samples}, {80: self.labels[11]}, 60., 1)
        self.assertIsNone(event[80]["cut"])

    def test_shirt_before_or_after_occlusion_without_fixed_offset(self):
        # Real observation times, synthetic colors. Include alternative cuts
        # and different track IDs to rule out a fixed offset or memorized mark.
        five = [s for s in self.tracks[5] if not 785 < s["frame"] < 830]
        eleven = track(0, 75)+track(121, 123)+track(124, 125)+track(133, 134)
        eleven += track(144, 153)+track(160, 201)
        for tid, samples, cuts in ((5, five, (830, 831, 832)), (11, eleven, (72, 73, 74))):
            for cut in cuts:
                with self.subTest(cut=cut):
                    colors = {s["frame"]: (180,)*3 if s["frame"] < cut else (24,)*3 for s in samples}
                    event = identity_switch.detect({88: samples}, {88: self.labels[tid]}, 60., 1,
                                                   shirt_colors={88: colors})[88]
                    self.assertEqual((event["cut"], event["reason"]), (cut, "shirt"))

    def test_gap_or_one_bad_crop_does_not_imply_a_switch(self):
        samples = track(0, 63) + track(99, 194, jump=99)
        colors = {s["frame"]: (30,)*3 for s in samples}
        for flash in (None, 62, 99, 100):
            with self.subTest(flash=flash):
                rgb = dict(colors)
                if flash is not None:
                    rgb[flash] = (215,)*3
                event = identity_switch.detect({1: samples}, {1: self.labels[11]}, 60., 1,
                                               shirt_colors={1: rgb})[1]
                self.assertIsNone(event["cut"])
                self.assertEqual(event["reason"], "unresolved")

    def test_moderate_jump_needs_consistent_pose(self):
        for shift, expected in ((0, None), (-14, None), (14, 56)):
            samples = track(0, 194)
            for s in samples:
                after = s["frame"] >= 56
                x = 14 if after else 0
                s["bbox"] = [x, 0, x+80, 100]
                s["pose"] = dict(kp=[[40+(shift if after else 0), 30]]*17, sc=[.9]*17)
            event = identity_switch.detect({1: samples}, {1: self.labels[11]}, 60., 1)[1]
            self.assertEqual(event["cut"], expected)

    def test_stable_color_groups_across_gap_only_prioritize_observed_frames(self):
        samples = track(0, 65)+track(102, 104)+track(105, 194)
        colors = {s["frame"]: (90,)*3 if s["frame"] < 65 else (120,)*3 for s in samples}
        tracks, labels = {11: samples}, {11: self.labels[11]}
        events = identity_switch.detect(tracks, labels, 60., 1, shirt_colors={11: colors})
        e = events[11]
        self.assertEqual((e["start"], e["end"], e["cut"], e["reason"]), (24, 121, None, "unresolved"))
        self.assertEqual(e["review_gap"]["before"], [62, 63, 64])
        self.assertEqual(e["review_gap"]["after"], [102, 103, 105])
        self.assertEqual(e["review_gap"]["missing"], [65, 101])
        kept, ids, _, _ = fragment_review.partition(
            tracks, labels, {11: {}}, {42: 42}, 60., 1, None, None, lambda _: None,
            switches=events, switches_only=True)
        self.assertEqual(kept, tracks)
        self.assertTrue(ids[11]["needs_review"])
        self.assertFalse(ids[11]["auto_merge_eligible"])
        self.assertIsNone(ids[11]["number"])
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "gcp"))
        self.addCleanup(sys.path.pop, 0)
        import replay_etapa3
        row = replay_etapa3.score(events)[11]
        self.assertFalse(row["exacto"])
        self.assertEqual(row["revision_sugerida"]["sin_muestras"], [65, 101])

    def test_review_does_not_pick_competing_gaps_or_unstable_crops(self):
        samples = track(0, 45)+track(60, 82)+track(101, 194)
        colors = {s["frame"]: (90,)*3 if 60 <= s["frame"] <= 81 else (120,)*3 for s in samples}
        for seq, rgb in ((samples, colors), (track(0, 82)+track(101, 194), {**colors, 101: (90,)*3})):
            event = identity_switch.detect({7: seq}, {7: self.labels[11]}, 60., 1,
                                           shirt_colors={7: rgb})[7]
            self.assertIsNone(event["cut"])
            self.assertNotIn("review_gap", event)

    def test_review_links_only_a_unique_corroborated_source_without_cutting(self):
        def moving(start, stop, frag):
            return [dict(frame=f, _fragment=frag, bbox=[f, 0, f+40, 100], _torso_xy=[f+20, 30])
                    for f in range(start, stop)]

        target = track(0, 64)+moving(98, 194, 42)
        prior = moving(34, 97, 66)
        colors = {s["frame"]: (70,)*3 if s["frame"] < 64 else (100,)*3 for s in target}
        votes = identity([(40, 15), (79, 15)], mixed=False)

        def inspect(source, label, rival=None):
            tracks = {101: target, 66: source}
            if rival:
                tracks[67] = rival
            event = identity_switch.detect(tracks, {101: self.labels[11], 66: label}, 60., 1,
                                           shirt_colors={101: colors})[101]
            self.assertIsNone(event["cut"])
            return event["review_gap"].get("possible_source")

        match = inspect(prior, votes)
        self.assertEqual((match["track"], match["end"], match["resume"]), (66, 96, 98))
        self.assertEqual((match["forward_px"], match["backward_px"]), (0., 0.))
        self.assertIsNone(inspect(prior, votes, moving(50, 97, 67)))
        self.assertIsNone(inspect(prior, identity([(40, 15), (40, 15)], mixed=False)))
        self.assertIsNone(inspect(prior, identity([(40, 15), (79, 15)], mixed=True)))
        self.assertIsNone(inspect(prior, identity([(40, 13), (79, 13)], mixed=False)))
        self.assertIsNone(inspect(prior[:-10], votes))
        self.assertIsNone(inspect(prior[:-1]+[dict(prior[-1], _torso_xy=None)], votes))
        self.assertIsNone(inspect(prior[:-1]+[dict(prior[-1], _torso_xy=[96, 30])], votes))
        self.assertIsNone(inspect(prior[:-1]+[dict(prior[-1], bbox=[0, 0, 40, 100])], votes))

    def test_return_with_ocr_needs_repeated_full_numbers_and_physical_evidence(self):
        samples = track(0, 48)+track(83, 153)
        votes = [(3, 14), (26, 14), (83, 18), (139, 18)]

        def locate(v, mixed=True, delta=26):
            colors = {s["frame"]: (80+(delta if s["frame"] >= 83 else 0),)*3 for s in samples}
            return identity_switch.detect({91: samples}, {91: identity(v, mixed)}, 60., 1,
                                          shirt_colors={91: colors}).get(91, {})

        event = locate(votes)
        self.assertEqual((event["cut"], event["reason"]), (83, "return_reading"))
        self.assertEqual(event["reappearance"]["missing"], [48, 82])
        self.assertIsNone(locate(votes[:-1]).get("cut"))
        self.assertIsNone(locate(votes, mixed=False)["cut"])
        self.assertIsNone(locate(votes, delta=2)["cut"])
        self.assertIsNone(locate(votes[:2]+[(83, 4), (139, 4)])["cut"])
        self.assertIsNone(locate(votes[:2]+[(84, 18), (139, 18)])["cut"])

    def test_return_from_another_track_needs_a_matching_vote_during_absence(self):
        target = track(0, 63)+track(89, 194)
        prior = track(15, 88, 71)
        for sample in target+prior:
            sample["_torso_xy"] = [20, 30]
        colors = {s["frame"]: (110 if s["frame"] < 63 else 82,)*3 for s in target}

        def locate(end_vote, start=15):
            source = identity([(45, 15), (end_vote, 15)], mixed=False)
            tracks = {7: target, 71: [s for s in prior if s["frame"] >= start]}
            return identity_switch.detect(tracks, {7: self.labels[11], 71: source}, 60., 1,
                                          shirt_colors={7: colors})[7]

        event = locate(77)
        self.assertEqual((event["cut"], event["reason"]), (89, "return_track"))
        self.assertEqual(event["reappearance"]["possible_source"]["track"], 71)
        self.assertIsNone(locate(59)["cut"])
        self.assertIsNone(locate(77, start=28)["cut"])

    def test_partial_digit_duplicate_view_and_consistent_control(self):
        for votes in ([(0, 19), (24, 19), (121, 15), (121, 15)],
                      [(0, 15), (24, 15), (121, 5), (169, 5)],
                      [(0, 15), (24, 15), (121, 15), (169, 15)]):
            with self.subTest(votes=votes):
                self.assertFalse(identity_switch.detect({80: self.tracks[11]},
                                 {80: identity(votes, mixed=False)}, 60., 1))

    def test_shirt_patch_and_video_frame_numbering(self):
        import cv2
        import numpy as np
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder:
            video = str(Path(folder) / "sample.avi")
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 60, (120, 100))
            self.assertTrue(writer.isOpened())
            for f in range(210):
                writer.write(np.full((100, 120, 3), 200 if f < 97 else 35, dtype=np.uint8))
            writer.release()
            events = identity_switch.detect({900: track(0, 210)}, {900: self.labels[11]}, 60., 1, video)
            self.assertEqual(events[900]["cut"], 97)

    def test_partial_digit_requires_a_distinct_predecessor_and_stable_local_color(self):
        import numpy as np

        def player(start, stop, frag, offset):
            return [dict(frame=f, _fragment=frag, bbox=[offset, 0, offset+40, 100],
                         _torso_xy=[offset+20, 35]) for f in range(start, stop)]

        labels = {61: identity([(5, 28), (22, 28)], False), 90: identity([(110, 8)], False)}
        tracks = {61: player(0, 40, 61, 40), 90: player(25, 65, 90, 110)+player(110, 155, 90, 42)}

        def run(mode):
            def measure(video, windows):
                for lo, hi, samples, dest, extractor in windows:
                    for s in samples:
                        f = s["frame"]
                        if mode == "missing" and f == 113:
                            continue
                        frame = np.full((110, 200, 3), 110, dtype=np.uint8)
                        x = s["bbox"][0]
                        if x != 110 or mode == "same":
                            frame[90:100, x+10:x+30] = [20, 210, 110]
                        if mode == "floor" and f >= 110:
                            frame[90:100, :] = [20, 210, 110]
                        if mode == "only_flash" and f > 110:
                            frame[:] = 110
                        dest[f] = extractor(frame, s)

            with patch.object(identity_switch, "_colors", measure):
                return identity_switch.detect(tracks, labels, 60., 1, "synthetic")

        event = run("distinct")[90]
        self.assertEqual((event["cut"], event["reason"], event["supporting_track"]),
                         (110, "return_appearance", 61))
        self.assertEqual(event["missing"], [65, 109])
        for mode in ("missing", "same", "floor", "only_flash"):
            self.assertFalse(run(mode), mode)
        self.assertFalse(identity_switch.detect(tracks, labels, 60., 1))
        labels[61] = identity([(5, 29), (22, 29)], False)
        self.assertFalse(run("different number"))
        labels[61] = identity([(5, 28), (22, 28)], False)
        tracks[62] = player(0, 40, 62, 45)
        self.assertFalse(run("rival"))

    def test_no_split_across_long_occlusion_with_consistent_number(self):
        samples = track(0, 59)+track(100, 160, jump=100)
        labels = identity([(12, 6), (58, 6), (100, 6), (142, 6)], mixed=False)
        self.assertEqual(identity_switch.detect({100: samples}, {100: labels}, 60., 1), {})


    def test_replay_numeric_inputs_roundtrip_without_video(self):
        import io
        import json
        from contextlib import redirect_stdout
        from tempfile import TemporaryDirectory
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "gcp"))
        self.addCleanup(sys.path.pop, 0)
        import replay_etapa3

        def measure(video, windows):
            for lo, hi, ss, dest, _ in windows:
                if ss is self.tracks[5]:
                    dest.update({f: (170,)*3 if f < 799 else (10,)*3 for f in range(lo, hi+1)})

        self.labels[5]["reason"] = "private OCR text"
        self.tracks[5][799]["pose"] = dict(kp=[[25, 42]]*17, sc=[.8]*17)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "signals.json"
            with patch.object(identity_switch, "_colors", measure), redirect_stdout(io.StringIO()) as original:
                self.assertEqual(replay_etapa3.evaluate(self.tracks, self.labels, 60., 1, "clip", path), 1)
            payload = path.read_text()
            self.assertNotIn("private OCR text", payload)
            self.assertNotIn('"kp"', payload)
            self.assertNotIn("esperado", payload)
            with patch.object(identity_switch, "_colors", side_effect=AssertionError), \
                    redirect_stdout(io.StringIO()) as replayed:
                self.assertEqual(replay_etapa3.replay_signals(path), 1)
            self.assertEqual(json.loads(original.getvalue())["casos"], json.loads(replayed.getvalue())["casos"])
            with self.assertRaises(FileExistsError):
                replay_etapa3.save_signals(path, self.tracks, self.labels, {}, 60., 1)
            path.write_text(payload.replace(replay_etapa3.CLIP, "other"))
            with self.assertRaises(ValueError):
                replay_etapa3.replay_signals(path)

    def test_replay_uses_original_boxes_and_rejects_unknown_cuts(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "gcp"))
        self.addCleanup(sys.path.pop, 0)
        import replay_etapa3
        raw = {"29": [dict(frame=844, bbox=[0, 0, 2, 2])], "34": [dict(frame=887, bbox=[2, 2, 4, 4])]}
        data = dict(tracks=[dict(id=29, source_track_ids=[29], identity={},
                                 raw_spans=[[29, 844, 844], [34, 887, 887]])],
                    track_samples=[dict(id=29, samples=[dict(frame=844, fragment=29),
                                                        dict(frame=887, fragment=34)])])
        tracks, _ = replay_etapa3.reconstruct(data, raw)
        self.assertEqual([s["_fragment"] for s in tracks[29]], [29, 34])
        self.assertEqual(tracks[29][1]["bbox"], [2, 2, 4, 4])
        report = replay_etapa3.score({29: dict(start=830, end=887, cut=887),
                                       11: dict(start=24, end=121, cut=None)})
        self.assertTrue(report[29]["exacto"])
        self.assertFalse(report[21]["exacto"])
        self.assertFalse(report[11]["exacto"])
        self.assertFalse(report[5]["exacto"])
        observed = {5: (785, 830), 11: (74, 121), 29: (844, 887), 21: (401, 454)}
        predictions = {tid: dict(start=a, end=b, cut=b) for tid, (a, b) in observed.items()}
        self.assertTrue(all(r["exacto"] for r in replay_etapa3.score(predictions).values()))
        for f in (75, 85, 97, 112, 124):
            predictions[11]["cut"] = f
            self.assertFalse(replay_etapa3.score(predictions)[11]["exacto"])


class TestQuota(unittest.TestCase):
    def setUp(self):
        self.stats = Counter()
        self.gate = ocr_quota.QuotaGate()
        self.now = 100.
        self.clock = patch.object(ocr_quota, "time")
        clock = self.clock.start()
        self.addCleanup(self.clock.stop)
        clock.monotonic.side_effect = lambda: self.now
        clock.sleep.side_effect = lambda s: setattr(self, "now", self.now+s)

    def call(self, fn):
        return self.gate.call(fn, 2, lambda k, n=1: self.stats.update({k: n}))

    def test_retry_is_bounded_and_headers_respected(self):
        error = RuntimeError("429 RESOURCE_EXHAUSTED")
        from types import SimpleNamespace
        error.response = SimpleNamespace(headers={"Retry-After": "3"})
        def request():
            if self.stats["requests"] == 1:
                raise error
            return "success"
        self.assertEqual(self.call(request), "success")
        self.assertGreaterEqual(self.now, 103)
        self.assertEqual(self.stats["requests"], 2)
        self.assertEqual(self.stats["retry_recoveries"], 1)
        self.assertEqual(self.stats["rate_limit_events"], 1)

    def test_no_amplification_on_persistent_failure(self):
        def request():
            raise RuntimeError("RESOURCE_EXHAUSTED")
        with self.assertRaises(RuntimeError):
            self.call(request)
        self.assertEqual(self.stats["requests"], 2)
        self.assertEqual(self.stats["retry_recoveries"], 0)

    def test_long_backoff_pauses_other_workers(self):
        from types import SimpleNamespace
        error = RuntimeError("429")
        error.response = SimpleNamespace(headers={"Retry-After": "60"})
        def request():
            raise error
        with self.assertRaises(RuntimeError):
            self.call(request)
        with self.assertRaises(RuntimeError):
            self.call(lambda: "must not run")
        self.assertEqual(self.stats["requests"], 1)
        self.assertEqual(self.stats["cooldown_skips"], 1)

    def test_resolver_keeps_pass1_on_exhausted_second_pass(self):
        import jersey_id
        from types import SimpleNamespace
        first = jersey_id.PreparedCrop(0, 705, "tight", b"first", 1.)
        second = jersey_id.PreparedCrop(1, 887, "wide", b"second", 1.)
        def call(crops, stage, budget):
            if stage == 2:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return dict(number=None, confidence=0., mixed_identities=True,
                        per_image=[dict(idx=0, reading=19, legible=True, view="back")])
        ident = jersey_id.JerseyIdentifier(call_fn=call)
        self.addCleanup(ident.close)
        with patch.object(jersey_id, "build_pass1_crops", return_value=[first]), \
             patch.object(jersey_id, "build_pass2_crops", return_value=[first, second]):
            result = ident._resolve_single_track(29, [SimpleNamespace(frame=705, quality_score=1.)], None, None)
        self.assertEqual(result["pass_used"], 1)
        self.assertEqual(result["per_image"][0]["reading"], 19)
        self.assertTrue(result["needs_review"])
        self.assertFalse(result["auto_merge_eligible"])
        self.assertEqual(ident.last_resolve_stats["pass2_requests"], 2)
        self.assertEqual(ident.last_resolve_stats["throttling"], 1)

    def test_nonquota_errors_are_not_retried(self):
        def request():
            raise ValueError("Failed to generate response")
        with self.assertRaises(ValueError):
            self.call(request)
        self.assertEqual(self.stats["requests"], 1)
        self.assertNotIn("rate_limit_events", self.stats)
