"""CPU-only coverage, replay and proposed links. No cloud credentials or weights."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from appearance_buffer import AppearanceBuffer
import appearance_recovery as recovery
from fragment_review import partition
from identity_switch import detect
from player_registry import rebuild
from scripts.gcp import benchmark_players, check_t23


def piece(tid, start, stop):
    return [dict(frame=f, _fragment=tid, bbox=[8, 8, 32, 48], conf=.9) for f in range(start, stop)]


class Capture:
    def __init__(self):
        self.frame = 0
        self.closed = False

    def isOpened(self):
        return True

    def set(self, key, f):
        self.frame = f
        return True

    def get(self, key):
        return self.frame

    def grab(self):
        self.frame += 1
        return True

    def read(self):
        image = np.full((64, 64, 3), self.frame % 256, np.uint8)
        self.frame += 1
        return True, image

    def release(self):
        self.closed = True


class Model:
    def __init__(self):
        self.frames = []

    def embed_batch(self, crops):
        self.frames.append([int(crop[0, 0, 0]) for crop in crops])
        return np.eye(recovery.RADIO_DIM, dtype=np.float32)[np.asarray(self.frames[-1]) // 10]


class Recovery(unittest.TestCase):
    def test_split_uses_own_frames_batches_and_skips_existing_and_unresolved(self):
        tracks = {1: piece(1, 0, 9), 2: piece(1, 20, 29), 3: piece(3, 110, 119),
                  4: piece(4, 130, 139), 5: piece(5, 160, 169), 6: piece(6, 180, 189)}
        model, cap = Model(), Capture()
        fake = SimpleNamespace(VideoCapture=lambda _: cap, CAP_PROP_POS_FRAMES=1)
        old = {1: [1], 2: [1], 4: [2], 5: [3], 6: [4]}
        with patch.dict(sys.modules, cv2=fake), patch.object(recovery, "MAX_BATCH", 8):
            result, stats = recovery.recover(
                "video", tracks, tracks, {6: dict(mixed_identities=True)}, old, model, 60, 1,
                {1: dict(cut=20), 5: dict(cut=None)}, {1: 1, 2: 1, 3: 3, 4: 4, 5: 5, 6: 6})
        self.assertEqual(model.frames, [[3, 4, 5, 23, 24, 25, 113, 114], [115]])
        self.assertTrue(cap.closed)
        self.assertEqual(stats["recovered"], 3)
        self.assertEqual(stats["excluded"], [5, 6])
        self.assertEqual(stats["frames_by_track"][2], [23, 24, 25])
        self.assertEqual(set(result), {1, 2, 3, 4})
        self.assertIs(result[4], old[4])
        self.assertEqual([np.argmax(result[t]) for t in (1, 2, 3)], [0, 2, 11])
        self.assertTrue(all("vit_emb" not in s for ss in tracks.values() for s in ss))

    def test_full_width_crop_does_not_alias_the_decoder(self):
        buf, model = AppearanceBuffer(), Model()
        self.addCleanup(buf.close)
        image = np.full((48, 32, 3), 27, dtype=np.uint8)
        buf.observe(4, 0, image, [0, 8, 32, 44])
        image.fill(0)
        buf.flush(model, {4: [dict(frame=0)]}, strict=True)
        self.assertEqual(model.frames, [[27]])

    def test_reuses_only_the_exact_frames_of_each_child(self):
        buf, model = AppearanceBuffer(initial_burst=10), Model()
        self.addCleanup(buf.close)
        children = {3: piece(3, 0, 3), 5: piece(3, 20, 23)}
        scene = {3: children[3] + children[5]}
        for s in scene[3]:
            f = s["frame"]
            buf.observe(3, f, np.full((64, 64, 3), f, dtype=np.uint8), s["bbox"])
        self.assertEqual(buf.flush(model, scene, strict=True)[0], 6)
        buf.close()
        old = {3: [1], 5: [1]}
        with patch.object(recovery, "_read", side_effect=AssertionError):
            out, stats = recovery.recover("unused", children, scene, {}, old, model, 60, 1,
                                          {3: dict(cut=20)}, {3: 3, 5: 3})
        self.assertEqual([np.argmax(out[t]) for t in (3, 5)], [0, 2])
        self.assertEqual(stats["reused_crops"], 6)
        self.assertEqual(stats["valid_crops"], 0)
        self.assertEqual(len(model.frames), 1)
        children[5][1].pop("vit_emb")
        fake = SimpleNamespace(VideoCapture=lambda _: Capture(), CAP_PROP_POS_FRAMES=1)
        with patch.dict(sys.modules, cv2=fake):
            out, stats = recovery.recover("video", children, scene, {}, old, model, 60, 1,
                                          {3: dict(cut=20)}, {3: 3, 5: 3})
        self.assertEqual(stats["reused_crops"], 5)
        self.assertEqual(stats["frames_by_track"][5], [20, 21, 22])
        self.assertEqual(model.frames[-1], [21])

    def test_no_crop_on_overlap_gap_seam_or_dive(self):
        for scenario in ("overlap", "dive", "seam", "gap", "present"):
            with self.subTest(scenario=scenario):
                ss = piece(1, 0, 3)
                scene = {1: ss}
                if scenario == "overlap":
                    scene[2] = piece(2, 1, 2)
                if scenario == "dive":
                    ss[1]["_dive_anchor"] = 0
                if scenario == "seam":
                    ss[2]["_fragment"] = 2
                if scenario == "gap":
                    ss[2]["frame"] = 3
                old = {1: [1]} if scenario == "present" else {}
                with patch.object(recovery, "_read", side_effect=AssertionError):
                    out, _ = recovery.recover("unused", {1: ss}, scene, {}, old, Model(), 60, 1, {}, {})
                self.assertEqual(out, old)

    def test_failed_seek_inconsistent_or_partial_burst_abstains(self):
        for case in ("seek", "partial", "mismatch"):
            with self.subTest(case=case):
                tracks = {5: piece(5, 109, 112)}
                cap = Capture()
                if case == "seek":
                    cap.get = lambda _: cap.frame + 1
                if case == "partial":
                    cap.read = lambda: (False, None) if cap.frame == 111 else Capture.read(cap)
                fake = SimpleNamespace(VideoCapture=lambda _: cap, CAP_PROP_POS_FRAMES=1)
                with patch.dict(sys.modules, cv2=fake):
                    out, stats = recovery.recover("video", tracks, tracks, {}, {}, Model(), 60, 1, {}, {})
                self.assertTrue(cap.closed)
                self.assertEqual(stats["unavailable"], [5])
                self.assertFalse(out)

    def test_local_decoder(self):
        import cv2
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp)/"video.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 60, (64, 64))
            self.assertTrue(writer.isOpened())
            for i in range(100):
                writer.write(np.full((64, 64, 3), 2*i, np.uint8))
            writer.release()
            plan = {f: [(7, [8, 8, 32, 48])] for f in (0, 1, 7, 80, 81)}
            crops = list(recovery._read(path, plan, 60))
            self.assertEqual([f for _, f, _ in crops], list(plan))
            for _, f, crop in crops:
                self.assertAlmostEqual(float(crop.mean()), 2*f, delta=3)


def return_track(offset=0):
    # Observed court coordinates from the earlier reviewed clip. Synthetic
    # torso values model the reported distance, not a new video inference.
    points = {552: (3.54, 10.59), 555: (3.53, 10.53), 556: (3.51, 10.5),
              557: (3.50, 10.47), 584: (2.12, 8.90), 585: (2.98, 9.87),
              586: (3.22, 10.16), 596: (3.73, 10.94)}
    samples = []
    colors = {}
    for f in [*range(510, 558), *range(584, 680)]:
        x, y = points.get(f, (3.54, 10.59) if f < 558 else (3.73, 10.94))
        samples.append(dict(frame=f+offset, _fragment=9, court_x=x, court_y=y))
        colors[f+offset] = (80., 90., 100. if f < 558 else 142.19)
    votes = [dict(frame=f+offset, reading=n, legible=True)
             for f, n in [(527, 11), (552, 11), (596, 23), (670, 23)]]
    return samples, dict(mixed_identities=True, per_image=votes), colors


class ReturnGap(unittest.TestCase):
    def test_repeated_anchors_and_spatial_break_split_but_do_not_confirm(self):
        for shift in (0, 39, -192):
            ss, ident, colors = return_track(shift)
            tracks, labels = {81: ss}, {81: ident}
            events = detect(tracks, labels, 60, 1, shirt_colors={81: colors})
            self.assertEqual(events[81]["cut"], 584+shift)
            self.assertEqual(events[81]["reason"], "return_bracketed")
            parts, ids, _, _ = partition(tracks, labels, {81: {}}, {9: 9}, 60, 1, 9, 9,
                                          lambda _: None, switches=events, switches_only=True)
            self.assertEqual([s for group in parts.values() for s in group], ss)
            self.assertEqual(len(parts), 2)
            self.assertTrue(all(t["number"] is None and t["continuity_pending"]
                                and not t["auto_merge_eligible"] for t in ids.values()))

    def test_no_cut_from_votes_or_timing_alone(self):
        for case in ("color", "near", "missing", "multiple", "late", "partial", "single", "unmixed"):
            with self.subTest(case=case):
                ss, ident, colors = return_track()
                votes = ident["per_image"]
                if case == "color":
                    colors = {}
                if case == "near":
                    next(s for s in ss if s["frame"] == 586).update(court_x=3.5, court_y=10.47)
                if case == "missing":
                    next(s for s in ss if s["frame"] == 585)["court_y"] = None
                if case == "multiple":
                    ss = [s for s in ss if s["frame"] != 590]
                if case == "late":
                    votes[2]["frame"] = 625
                if case == "partial":
                    for v in votes[:2]:
                        v["reading"] = 3
                if case == "single":
                    votes.pop()
                if case == "unmixed":
                    ident["mixed_identities"] = False
                event = detect({1: ss}, {1: ident}, 60, 1, shirt_colors={1: colors}).get(1, {})
                self.assertIsNone(event.get("cut"))

    def test_real_ocr_groups_from_b5e51c_stay_separate_for_review(self):
        ss, ident, colors = return_track()
        # The two groups and gap are from the saved report. Unobserved
        # coordinates outside the anchors and the color scale are synthetic.
        ss = ([dict(ss[0], frame=f) for f in range(504, 510)] + ss
              + [dict(ss[-1], frame=f) for f in range(680, 881)])
        ident["per_image"] = [dict(frame=f, legible=bool(n), reading=n) for f, n in [
            (504, 11), (528, 11), (552, 11), (596, 23), (620, 23), (644, None),
            (686, 23), (742, 23), (766, 23), (814, 23), (838, None), (880, None)]]
        events = detect({23: ss}, {23: ident}, 60, 1, shirt_colors={23: colors})
        self.assertEqual(events[23]["cut"], 584)
        pieces, ids, _, _ = partition({23: ss}, {23: ident}, {23: {"side": "B"}},
                                     {9: 9}, 60, 1, 9, 9, lambda _: None,
                                     switches=events, switches_only=True)
        self.assertEqual([(part[0]["frame"], part[-1]["frame"]) for part in pieces.values()],
                         [(504, 557), (584, 880)])
        self.assertEqual([identity["proposed_number"] for identity in ids.values()], [11, 23])
        self.assertTrue(all(i["number"] is None and i["needs_review"] for i in ids.values()))

    def test_saved_gap_replay_is_not_a_passing_measurement(self):
        ss, ident, colors = return_track()
        events = detect({9: ss}, {9: ident}, 60, 1, shirt_colors={9: colors})
        info = events[9]
        info.update(cut=None, reason="unresolved", review_gap=info.pop("reappearance"))
        data = dict(fps=60, stride=1, total_frames=1800, tracking_continuity=dict(identity_switches=events),
                    tracks=[dict(id=9, identity=ident, player_status="unresolved")],
                    track_samples=[dict(id=9, samples=[dict(s, fragment=9) for s in ss])])
        raw = json.dumps(data).encode()
        report = dict(mode="etapa3_ids", clip_sha256=check_t23.CLIP, intervalo_s=[60, 90],
                      scouting_sha256=hashlib.sha256(raw).hexdigest())
        row = check_t23.check(report, raw)
        self.assertEqual(row["corte_recalculado_sobre_hueco"], 584)
        self.assertFalse(row["referencia_coincide"])
        for bad in (dict(report, clip_sha256="other"), dict(report, scouting_sha256="x")):
            with self.assertRaises(ValueError):
                check_t23.check(bad, raw)
        info.update(cut=584, segments=[9, 77])
        data["tracks"] = []
        data["track_samples"] = []
        for k, start, stop in [(9, 510, 557), (77, 584, 679)]:
            part = [dict(s, fragment=9) for s in ss if start <= s["frame"] <= stop]
            votes = [v for v in ident["per_image"] if start <= v["frame"] <= stop]
            data["tracks"].append(dict(id=k, side="B", identity=dict(continuity_pending=True, per_image=votes),
                                       player_status="review"))
            data["track_samples"].append(dict(id=k, samples=part))
        raw = json.dumps(data).encode()
        report["scouting_sha256"] = hashlib.sha256(raw).hexdigest()
        self.assertTrue(check_t23.check(report, raw)["referencia_coincide"])
        for row, number in zip(data["tracks"], (11, 23)):
            row.update(player_status="confirmed", player_id="P" + str(row["id"]))
            row["identity"].update(number=number, confidence=.96, re_resolved_after_switch=True,
                                   identity_scope="side:B", scope_stable=True, continuity_pending=False)
        raw = json.dumps(data).encode()
        report["scouting_sha256"] = hashlib.sha256(raw).hexdigest()
        self.assertTrue(check_t23.check(report, raw)["referencia_coincide"])
        data["tracks"][0]["identity"].pop("re_resolved_after_switch")
        raw = json.dumps(data).encode()
        report["scouting_sha256"] = hashlib.sha256(raw).hexdigest()
        self.assertFalse(check_t23.check(report, raw)["referencia_coincide"])
        data["track_samples"][0]["samples"][-1]["court_y"] += 1
        raw = json.dumps(data).encode()
        report["scouting_sha256"] = hashlib.sha256(raw).hexdigest()
        with self.assertRaises(ValueError):
            check_t23.check(report, raw)
        result = check_t23.check(report, raw, links_only=True)
        self.assertEqual(result["total_pares"], 0)
        self.assertNotIn("referencia_coincide", result)


def scenario(*specs):
    d = dict(fps=60, stride=1, tracks=[], track_samples=[])
    for tid, start, number in specs:
        votes = [dict(frame=f, reading=number, legible=True) for f in (start, start+5)] if number else []
        ident = dict(scope_stable=True, identity_scope="side:B", number=number, per_image=votes, confidence=.98)
        d["tracks"].append(dict(id=tid, side="B", team="B", identity=ident, samples=10,
                                appearance_embedding=[1., 0.]))
        ss = [dict(frame=f, court_x=3+.01*f, court_y=12, fragment=tid) for f in range(start, start+10)]
        d["track_samples"].append(dict(id=tid, samples=ss))
    return d


class Suggestions(unittest.TestCase):
    def test_both_directions_and_withheld_stats(self):
        for first, second in ((11, None), (None, 11)):
            d = scenario((1, 0, first), (2, 13, second))
            unknown = 2 if first else 1
            row = d["tracks"][unknown-1]
            group = d["track_samples"][unknown-1]
            d["touches"] = [dict(frame=group["samples"][0]["frame"], track_id=unknown, gate_verdict="real")]
            registry = rebuild(d)
            link, = registry["appearance_suggestions"]
            self.assertEqual(link["provisional_track_id"], unknown)
            self.assertEqual(link["confirmed_track_id"], 3-unknown)
            self.assertNotEqual(row["player_id"], link["candidate_player_id"])
            self.assertIsNone(row["identity"]["number"])
            self.assertEqual(row["player_status"], "provisional")
            self.assertFalse(d["touches_by_player"])
            self.assertEqual(benchmark_players.audit(d)["cobertura_observaciones"], .5)
            d["tracks"].reverse()
            self.assertEqual(rebuild(d), registry)
            row["identity"]["needs_review"] = True
            self.assertEqual(rebuild(d)["appearance_suggestions"], [])

    def test_motion_team_overlap_and_rival_veto(self):
        for case in ("side", "team", "vector", "motion", "rival", "overlap", "long",
                     "simultaneous_sibling", "conflict", "review", "chain", "weak", "digit"):
            with self.subTest(case=case):
                specs = [(41, 0, 11), (14, {"overlap": 9, "long": 80}.get(case, 13), None)]
                specs += {"rival": [(3, 13, None)], "simultaneous_sibling": [(3, 20, 11)],
                          "conflict": [(3, 3, 11)], "chain": [(3, 26, None)]}.get(case, [])
                d = scenario(*specs)
                known, unknown = d["tracks"][:2]
                if case == "side":
                    unknown.update(side="A")
                    unknown["identity"]["identity_scope"] = "side:A"
                if case == "team":
                    unknown.update(team="A")
                if case == "vector":
                    known.update(appearance_embedding=[1, 1])
                if case == "motion":
                    d["track_samples"][1]["samples"][0]["court_x"] = 7.
                if case == "rival":
                    d["tracks"][-1]["appearance_embedding"] = None
                if case == "review":
                    unknown["identity"]["needs_review"] = True
                if case == "weak":
                    known["identity"]["confidence"] = .84
                if case == "digit":
                    unknown["identity"]["proposed_number"] = 1
                self.assertFalse(rebuild(d)["appearance_suggestions"])

    def test_trace_reports_every_pair_without_changing_assignments(self):
        for reason in ("desplazamiento", "lado_o_equipo", "similitud",
                       "proyeccion", "muestras_insuficientes", "extremos_discontinuos", "sin_coordenadas",
                       "rival", "cadena", "propuesta", "hueco_largo", "intervalos_solapados"):
            with self.subTest(reason=reason):
                specs = [(1, 0, 11), (2, {"intervalos_solapados": 4, "hueco_largo": 80}.get(reason, 13), None)]
                if reason in ("rival", "cadena"):
                    specs.append((3, 13 if reason == "rival" else 26, None))
                d = scenario(*specs)
                if reason == "desplazamiento":
                    d["track_samples"][0]["samples"][-1]["court_y"] = 9.
                tail = d["track_samples"][0]["samples"]
                if reason == "proyeccion":
                    tail[-5]["court_y"] = 8.
                if reason == "muestras_insuficientes":
                    del d["track_samples"][1]["samples"][4:]
                if reason == "extremos_discontinuos":
                    tail[-2]["fragment"] = 85
                if reason == "sin_coordenadas":
                    tail[-2]["court_x"] = None
                if reason == "lado_o_equipo":
                    d["tracks"][0]["team"] = "A"
                if reason == "similitud":
                    d["tracks"][0]["appearance_embedding"] = [0., 1.]
                without = rebuild(d)
                trace = {}
                self.assertEqual(rebuild(d, visual_trace=trace), without)
                rows = {r["id"]: r for r in d["tracks"]}
                samples = {g["id"]: g["samples"] for g in d["track_samples"]}
                audit = check_t23._audit_links(rows, samples, trace, 60)
                self.assertEqual(next(r["pares"] for r in audit if r["id"] == 2), {reason: 1})

    def test_offline_audit_separates_holes_from_actual_coexistence(self):
        # One confirmed track spans two runs, the provisional sits in its gap.
        d = scenario((1, 0, 11), (2, 20, None), (3, 22, 12), (4, 80, 13))
        ss = d["track_samples"][0]["samples"]
        ss.extend([dict(s, frame=s["frame"]+40) for s in ss])
        d["tracks"][3]["team"] = "A"
        rows = {r["id"]: r for r in d["tracks"]}
        samples = {g["id"]: g["samples"] for g in d["track_samples"]}
        trace = {}
        self.assertFalse(rebuild(d, visual_trace=trace)["appearance_suggestions"])
        item, = check_t23._audit_links(rows, samples, trace, 60)
        self.assertEqual(item["solapes"], {"con_cuadros_comunes": 1, "sin_cuadros_comunes": 1})
        pair, = item["sin_simultaneidad"]
        self.assertEqual([pair["id"], pair["cuadros"], pair["delta"], pair["coseno"]],
                         [1, [20, 9], 11, 1.])
        self.assertEqual(rows[2]["player_status"], "provisional")
        # Another fragment of the same confirmed ID coexists with the provisional.
        rows[3]["identity"]["number"] = 11
        for vote in rows[3]["identity"]["per_image"]:
            vote["reading"] = 11
        rebuild(d, visual_trace={})
        item, = check_t23._audit_links(rows, samples, {}, 60)
        self.assertEqual(item["sin_simultaneidad"], [])

    def test_recovered_vectors_do_not_undo_protected_anonymous_split(self):
        d = scenario((70, 0, None), (72, 13, None))
        for row, ss in zip(d["tracks"], d["track_samples"]):
            row["raw_spans"] = [[5, ss["samples"][0]["frame"], ss["samples"][-1]["frame"]]]
        self.assertEqual(len(rebuild(d)["players"]), 2)
