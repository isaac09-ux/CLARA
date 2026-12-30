"""Synthetic player continuity tests. Only standard library, no cloud calls."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fragment_review
from player_registry import rebuild


def match(*entries):
    data = dict(fps=60, stride=1, tracks=[], track_samples=[])
    for tid, side, number, start in entries:
        votes = [dict(legible=True, frame=f, reading=number) for f in (start, start+4)] if number else []
        identity = dict(number=number, confidence=.98, scope_stable=True, identity_scope="side:"+side,
                        per_image=votes, auto_merge_eligible=bool(number))
        data["tracks"].append(dict(id=tid, side=side, identity=identity, appearance_embedding=[1., 0.]))
        samples = [dict(frame=f, fragment=tid, court_x=1+f*.01, court_y=3.) for f in range(start, start+10)]
        data["track_samples"].append(dict(id=tid, samples=samples))
    return data


def ids(data):
    return {r["id"]: r["player_id"] for r in data["tracks"]}


class TestPlayerRegistry(unittest.TestCase):
    def test_opponents_and_reviewed_return(self):
        d = match((31, "A", 15, 0), (10, "B", 15, 0), (22, "A", 15, 80))
        d["tracks"][-1]["identity"].update(source="human", review_status="verified", per_image=[])
        original = deepcopy(d)
        registry = rebuild(d)
        links = ids(d)
        self.assertEqual(links[31], links[22])
        self.assertNotEqual(links[31], links[10])
        self.assertEqual(links, {g["id"]: g["player_id"] for g in d["track_samples"]})
        self.assertEqual(len(registry["players"]), 2)
        for g, old in zip(d["track_samples"], original["track_samples"]):
            self.assertEqual(g["samples"], old["samples"])
        self.assertEqual([t["identity"] for t in d["tracks"]], [t["identity"] for t in original["tracks"]])
        d["tracks"].reverse()
        d["track_samples"].reverse()
        self.assertEqual(rebuild(d), registry)
        self.assertEqual(ids(d), links)

    def test_gap_not_occupied_but_one_shared_frame_vetoes_every_bridge(self):
        d = match((1, "B", 18, 0), (2, "B", 18, 10), (3, "B", 18, 30))
        a, b, c = [g["samples"] for g in d["track_samples"]]
        a.append(dict(frame=25))
        self.assertEqual(len(rebuild(d)["players"]), 1)
        b.append(dict(frame=c[0]["frame"]))
        players = rebuild(d)["players"]
        self.assertEqual(len({p["player_id"] for p in players}), 3)
        self.assertTrue(all(p["status"] == "conflict" and p["number"] is None for p in players))

    def test_blocked_evidence(self):
        one = dict(legible=True, frame=20, reading=12)
        for override in (dict(scope_stable=False), dict(identity_scope="side:B"),
                         dict(identity_scope="side:A:epoch:2"), dict(camera_cut=True), dict(set_boundary=True),
                         dict(conflict_fallback=True), dict(auto_merge_eligible=False),
                         dict(min_member_confidence=.84), dict(continuity_pending=True),
                         dict(needs_review=True), dict(confidence=float("nan")),
                         dict(per_image=[one, one]), dict(per_image=[one, dict(one, frame=99)]),
                         dict(per_image=[one, dict(one, frame=21), dict(one, frame=22, reading=2)])):
            with self.subTest(override=override):
                d = match((1, "A", 12, 0), (2, "A", 12, 20))
                d["tracks"][1]["identity"].update(override)
                rebuild(d)
                self.assertNotEqual(ids(d)[1], ids(d)[2])

    def test_unresolved_mix_gets_no_player(self):
        d = match((1, "A", 11, 0), (2, "A", 11, 20))
        d["tracks"][0]["identity"]["mixed_identities"] = True
        d["tracks"][1]["identity"]["continuity_pending"] = True
        r = rebuild(d)
        self.assertEqual(r["unresolved_track_ids"], [1])
        self.assertIsNone(ids(d)[1])
        self.assertIsNone(d["track_samples"][0]["player_id"])
        self.assertEqual(d["tracks"][1]["player_status"], "review")
        self.assertIsNone(r["players"][0]["number"])

    def test_short_unlabeled_gap(self):
        a, b = (8, "A", None, 0), (9, "A", None, 13)
        d = match(a, b)
        player, = rebuild(d)["players"]
        self.assertEqual(player["status"], "appearance")
        self.assertIsNone(player["number"])
        self.assertEqual(ids(d)[8], ids(d)[9])
        for scenario in ("rival", "chain", "distance", "team", "long", "vector", "pose", "ocr", "digit"):
            with self.subTest(scenario=scenario):
                d = match(a, b)
                if scenario == "rival":
                    d = match(a, b, (10, "A", None, 14))
                    d["tracks"][-1]["appearance_embedding"] = None
                elif scenario == "chain":
                    d = match(a, b, (10, "A", None, 27))
                elif scenario == "distance":
                    d["track_samples"][1]["samples"][0]["court_x"] += 2
                elif scenario == "team":
                    d = match(a, (9, "B", None, 13))
                elif scenario == "long":
                    d = match(a, (9, "A", None, 120))
                elif scenario == "vector":
                    d["tracks"][1]["appearance_embedding"] = [0., 1.]
                elif scenario == "pose":
                    d["track_samples"][1]["samples"][3]["court_x"] = None
                elif scenario == "ocr":
                    d = match(a, (9, "A", 5, 13))
                elif scenario == "digit":
                    d["tracks"][0]["identity"]["proposed_number"] = 5
                rebuild(d)
                self.assertEqual(len(set(ids(d).values())), len(d["tracks"]))

    def test_review_split_exclude_and_refresh(self):
        d = match((4, "A", 19, 0), (8, "A", 19, 20), (12, "B", 6, 0))
        rebuild(d)
        d["human_review"] = dict(version=1, cases=[dict(id=t, pending=True, reads=[]) for t in (8, 12)])
        raw = json.dumps(d).encode()
        decisions = dict(version=1, digest=hashlib.sha256(raw).hexdigest(),
                         changes=[dict(action="exclude", id=12), dict(id=8, action="split", parts=[
                             dict(start=20, end=24, action="confirm", number=19),
                             dict(start=25, end=29, action="confirm", number=15)])])
        result = fragment_review.adjudicate(raw, decisions)
        self.assertEqual(ids(result)[4], ids(result)[8])
        self.assertNotEqual(ids(result)[4], ids(result)[13])
        self.assertEqual(sorted(p["number"] for p in result["player_registry"]["players"]), [15, 19])
        self.assertEqual(set(ids(result)), {4, 8, 13})
        self.assertEqual(ids(result), {g["id"]: g["player_id"] for g in result["track_samples"]})

    def test_unpaired_groups_are_never_silently_dropped(self):
        d = match((2, "A", 15, 0))
        d["track_samples"].append(deepcopy(d["track_samples"][0]))
        with self.assertRaises(ValueError):
            rebuild(d)


class TestPlayerTouches(unittest.TestCase):
    @staticmethod
    def _data():
        d = match((7, "A", 11, 0), (17, "A", 11, 12), (23, "B", 11, 0))
        for row in d["tracks"]:
            row["raw_spans"] = [[row["id"], 0, 99]]
        rebuild(d)
        return d

    def test_rally_tracks_and_opponents(self):
        import touch_machine as tm
        from clara_reason import resumir_metricas
        data = self._data()
        touches = [dict(frame=f, track_id=t, court_y=0, gate_verdict="real")
                   for f, t in [(5, 7), (15, 17)]]
        tm._check_contact_evidence(touches, data)
        rally, = tm.group_into_rallies(touches, 60)
        self.assertEqual(rally["touches_by_player"], {"P0007": 2})
        self.assertEqual(rally["touches_by_track"], {7: 1, 17: 1})
        self.assertEqual(tm.label_touches_geometricos(touches, (9, 18)), 1)
        self.assertNotIn("label", touches[1])
        touches.append(dict(frame=7, track_id=23, gate_verdict="real", rally_id=0))
        data.update(touches=touches, touch_rallies=[dict(id=0, n_touches=3)])
        rebuild(data)
        summary = resumir_metricas(data)["toques"]
        expected = {"P0007": 2, "P0023": 1}
        self.assertEqual(summary["toques_por_jugadora"], expected)
        self.assertEqual(summary["secuencias_rally"][0]["por_jugadora"], expected)
        self.assertEqual(data["touches_by_player"], expected)
        data["tracks"][1]["identity"]["needs_review"] = True
        rebuild(data)
        self.assertEqual(data["touches_by_player"], {"P0007": 1, "P0023": 1})
        self.assertEqual(data["touch_rallies"][0]["touches_by_player"], data["touches_by_player"])
        self.assertEqual(resumir_metricas(data)["toques"]["toques_sin_atribuir"], 1)
        data["tracks"][1]["identity"].update(source="human", review_status="verified", needs_review=False)
        rebuild(data)
        rebuild(data)
        self.assertEqual(data["touches_by_player"], expected)
        self.assertEqual(data["touch_rallies"][0]["touches_by_player"], expected)
        self.assertNotIn("attribution_withheld", touches[1])
        self.assertNotIn("candidate_track_id", touches[1])
        self.assertEqual(touches[1]["track_id"], 17)

    def test_doubt_does_not_award_a_stat(self):
        from touch_machine import _check_contact_evidence, group_into_rallies
        data = self._data()
        data["tracks"][1]["identity"]["needs_review"] = True
        touches = [dict(frame=5, track_id=7, gate_verdict=v) for v in ("unknown", "reject", "suspect")]
        touches.extend([dict(frame=5, track_id=7),
                        dict(frame=2, track_id=7, gate_verdict="real", is_interpolated=True),
                        dict(frame=10, track_id=7, gate_verdict="real"),
                        dict(frame=15, track_id=17, gate_verdict="real")])
        _check_contact_evidence(touches, data)
        self.assertTrue(all(t["player_id"] is None and t["track_id"] is None for t in touches))
        self.assertEqual(touches[-1]["candidate_track_id"], 17)
        self.assertEqual(touches[-2]["attribution_withheld"], "missing_player_segment")
        self.assertFalse(group_into_rallies(touches, 60)[0]["touches_by_player"])
        data["touches"] = touches
        data["tracks"][1]["identity"]["needs_review"] = False
        touches[-1]["gate_rejected_track_id"] = 17
        rebuild(data)
        self.assertFalse(data["touches_by_player"])

    def test_stale_registration_and_team_conflicts(self):
        from touch_machine import _check_contact_evidence
        for field in ("scope", "number", "team", "group", "registry", "raw_spans"):
            d = self._data()
            if field == "team":
                d["tracks"][0]["team"], d["tracks"][1]["team"] = "red", "blue"
            elif field == "group":
                d["track_samples"][0]["player_id"] = "P9999"
            elif field == "registry":
                d["player_registry"]["players"][0]["track_ids"] = [17]
            elif field == "raw_spans":
                d["tracks"][0]["raw_spans"] = []
            else:
                d["player_registry"]["players"][0][field] = None
            touch = dict(frame=1, track_id=7, player_id="P0007", gate_verdict="real")
            _check_contact_evidence([touch], d)
            self.assertIsNone(touch["player_id"], field)
