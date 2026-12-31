"""Offline checks of noisy motion and both boundaries of a player track gap."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from player_registry import _motion_rejection, rebuild
from scripts.gcp import benchmark_players, check_t23


def path(start, count=10, frag=10, step=1):
    return [dict(frame=f, fragment=frag, court_x=1+.018*f, court_y=4+.003*f)
            for f in range(start, start+count*step, step)]


def add(data, tid, ss, number=None):
    votes = [dict(frame=s["frame"], reading=number, legible=True) for s in ss[:2]] if number else []
    data["tracks"].append(dict(
        id=tid, samples=len(ss), side="A", team="A", appearance_embedding=[1., 0.],
        identity=dict(number=number, identity_scope="side:A", scope_stable=True,
                      per_image=votes, confidence=.98)))
    data["track_samples"].append(dict(id=tid, samples=ss))


def hole(start=13, back=26):
    d = dict(fps=60, stride=1, tracks=[], track_samples=[])
    add(d, 1, path(0) + path(back, frag=19), 7)
    add(d, 2, path(start, frag=22))
    return d


def inspect(d):
    trace = {}
    registry = rebuild(d, visual_trace=trace)
    details = check_t23._audit_links({r["id"]: r for r in d["tracks"]},
                                     {g["id"]: g["samples"] for g in d["track_samples"]}, trace, d["fps"])
    return registry["appearance_suggestions"], details


class Motion(unittest.TestCase):
    def test_robust_slope_resists_jitter_and_scales_with_stride(self):
        for step, fps in ((1, 60), (2, 120)):
            left, right = path(0, step=step), path(22*step, step=step)
            # The original two-point prediction off a 13 cm error would miss
            # by 42 cm over a gap of 13 steps. No extra distance is allowed.
            left[-5]["court_y"] += .13
            right[4]["court_y"] -= .13
            info = {}
            self.assertIsNone(_motion_rejection(left, right, step, fps, info))
            self.assertLess(info["error_ida_m"], .01)
            self.assertLess(info["error_vuelta_m"], .01)
            self.assertEqual(info["muestras"], [9, 9])
            self.assertAlmostEqual(info["error_ajuste_m"], .13)

    def test_short_gap_uses_the_turn_nearest_the_boundary(self):
        left, right = path(0), path(11)
        for s in left[:5]:
            s["court_y"] += 1.
        info = {}
        self.assertIsNone(_motion_rejection(left, right, 1, 60, info))
        self.assertEqual(info["muestras"], [5, 5])

    def test_bad_heading_on_either_side_and_one_extreme_outlier(self):
        for side in (0, 1):
            left, right = path(0), path(22)
            for i, s in enumerate((left[::-1], right)[side]):
                s["court_y"] += i*.04
            info = {}
            self.assertEqual(_motion_rejection(left, right, 1, 60, info), "proyeccion")
            self.assertGreater(info[("error_ida_m", "error_vuelta_m")[side]], .35)
        left, right = path(0), path(22)
        left[-5]["court_y"] += 2
        self.assertEqual(_motion_rejection(left, right, 1, 60), "proyeccion")

    def test_observed_displacement_and_time_still_veto(self):
        left, right = path(0), path(11)
        right[0]["court_x"] += 3.35
        self.assertEqual(_motion_rejection(left, right, 1, 60), "desplazamiento")
        self.assertEqual(_motion_rejection(left, path(25), 1, 60), "hueco_largo")
        self.assertIsNone(_motion_rejection(left, path(24), 1, 60))
        for flag in ("is_interpolated", "ambiguous"):
            right = path(20)
            right[2][flag] = True
            self.assertTrue(_motion_rejection(left, right, 1, 60))

    def test_short_contiguous_edge_does_not_borrow_across_fragment(self):
        left, right = path(0), path(15)
        left[-6].update(fragment=55, court_x=999)
        info = {}
        self.assertIsNone(_motion_rejection(left, right, 1, 60, info))
        self.assertEqual(info["muestras"], [5, 7])
        right[4]["fragment"] = 55
        self.assertEqual(_motion_rejection(left, right, 1, 60), "extremos_discontinuos")


class InternalGap(unittest.TestCase):
    def test_two_boundaries_review_only_and_benchmark_checks_both(self):
        d = hole()
        d["touches"] = [dict(track_id=2, frame=18, gate_verdict="real")]
        orig = deepcopy(d)
        links, details = inspect(d)
        link, = links
        self.assertEqual((link["end_frame"], link["start_frame"]), (9, 13))
        self.assertEqual((link["return_end_frame"], link["return_start_frame"]), (22, 26))
        self.assertEqual(details[0]["pares"], {"propuesta": 1})
        self.assertEqual(len(d["player_registry"]["players"]), 2)
        self.assertEqual(d["tracks"][1]["player_status"], "provisional")
        self.assertIsNone(d["tracks"][1]["identity"]["number"])
        self.assertFalse(d["touches_by_player"])
        for old, new in zip(orig["track_samples"], d["track_samples"]):
            self.assertEqual(old["samples"], new["samples"])
        self.assertAlmostEqual(benchmark_players.audit(d)["cobertura_observaciones"], 2/3)
        for field in ("return_start_frame", "return_end_frame", "end_frame", "start_frame"):
            broken = deepcopy(d)
            del broken["player_registry"]["appearance_suggestions"][0][field]
            with self.assertRaises(ValueError):
                benchmark_players.audit(broken)
        d["tracks"].reverse()
        d["track_samples"].reverse()
        self.assertEqual(rebuild(d)["appearance_suggestions"], links)

    def test_one_bad_boundary_is_enough_to_abstain(self):
        for idx, bad in ((9, "entrada"), (10, "salida")):
            d = hole()
            d["track_samples"][0]["samples"][idx]["court_y"] += 1.
            links, details = inspect(d)
            self.assertEqual(links, [])
            checks = details[0]["sin_simultaneidad"][0]["movimiento"]
            self.assertEqual(checks[bad]["rechazo"], "desplazamiento")
            self.assertEqual(sum(v["rechazo"] is None for v in checks.values()), 1)

    def test_long_on_one_or_both_sides(self):
        for start, back in ((25, 38), (13, 38), (25, 63), (25, 70)):
            links, details = inspect(hole(start, back))
            self.assertFalse(links)
            checks = details[0]["sin_simultaneidad"][0]["movimiento"]
            self.assertEqual(checks["entrada"]["rechazo"], "hueco_largo" if start > 24 else None)
            self.assertEqual(checks["salida"]["rechazo"], "hueco_largo" if back-start-9 > 15 else None)

    def test_rival_at_one_boundary_without_descriptor_still_vetoes(self):
        for start in (10, 16):
            d = hole(14, 28)
            ss = path(start)
            # Only one of the two physical anchors fits this rival.
            ss[0 if start == 16 else -1]["court_y"] += 2
            add(d, 3, ss)
            d["tracks"][-1]["appearance_embedding"] = None
            self.assertFalse(rebuild(d)["appearance_suggestions"])

    def test_protected_origins_lookalikes_and_competing_hosts(self):
        for case in ("common", "sibling", "shared_raw", "side", "team", "epoch", "cosine", "host", "chain"):
            with self.subTest(case=case):
                d = hole()
                row, unknown = d["tracks"]
                if case == "common":
                    d["track_samples"][0]["samples"].insert(10, path(17)[0])
                if case == "sibling":
                    add(d, 3, path(15), 7)
                if case == "shared_raw":
                    row["raw_spans"] = [[8, 0, 9], [9, 26, 35]]
                    unknown["raw_spans"] = [[8, 13, 22]]
                if case == "side":
                    unknown.update(side="B")
                    unknown["identity"]["identity_scope"] = "side:B"
                if case == "team":
                    unknown.update(team="B")
                if case == "epoch":
                    unknown.update(orientation_epoch=2)
                if case == "cosine":
                    unknown["appearance_embedding"] = [0., 1.]
                if case == "host":
                    add(d, 3, path(0)+path(26), 18)
                if case == "chain":
                    add(d, 3, path(24))
                self.assertFalse(rebuild(d)["appearance_suggestions"])

    def test_interleaved_tracks_cannot_use_nearest_frames_only(self):
        d = hole()
        d["track_samples"][1]["samples"].extend(path(40))
        links, details = inspect(d)
        self.assertFalse(links)
        self.assertEqual(details[0]["pares"], {"sin_hueco_unico_en_confirmado": 1})
