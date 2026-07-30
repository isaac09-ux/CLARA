"""Tests de touch_gate.py (guarda espacial de la atribución de toques).

El núcleo de touch_gate es lógica pura (solo stdlib: math/json), así que estos
tests corren SIN el stack pesado. La clase de wiring importa touch_machine (numpy
+ scipy, lo que ya pide) para blindar la integración end-to-end. Correr:
    python -m unittest tests.test_touch_gate
    pytest tests/test_touch_gate.py

Blindan: la geometría balón→silueta en píxeles, el escalado por torso, los tres
veredictos (real/suspect/reject) y su contact_confidence, que la confianza por
keypoint (sc) descarta keypoints alucinados, el casado por frame con ventana
(pre/post-stitch), la política de desatribución, y que touch_machine corre la
guarda cuando hay raw_tracks.json (y NO cambia de comportamiento sin él).
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import touch_gate as tg  # noqa: E402


# Pose COCO-17 de pie: hombros ~y140, cadera ~y210, tobillos ~y278; ancho ~x108-132.
# bbox 40x180 px. Torso (hombro→cadera) = 70 px → escala = max(180, 2.2*70) = 180.
STANDING_KP = [
    [120, 110],  # 0 nose
    [116, 107], [124, 107],  # 1,2 eyes
    [112, 110], [128, 110],  # 3,4 ears
    [108, 140], [132, 140],  # 5,6 shoulders
    [104, 175], [136, 175],  # 7,8 elbows
    [102, 205], [138, 205],  # 9,10 wrists
    [112, 210], [128, 210],  # 11,12 hips
    [110, 245], [130, 245],  # 13,14 knees
    [110, 278], [130, 278],  # 15,16 ankles
]
STANDING_SC = [0.9] * 17
STANDING_BBOX = [100, 100, 140, 280]   # alto = 180 px


def mk_sample(frame, kp=None, sc=None, bbox=None, pose=True):
    s = {"frame": frame, "bbox": bbox or list(STANDING_BBOX)}
    if pose:
        s["pose"] = {"kp": kp or STANDING_KP, "sc": sc or STANDING_SC, "avg": 0.9}
    return s


class TestGeometry(unittest.TestCase):
    def test_pt_seg_endpoint_and_interior(self):
        # punto sobre el segmento → 0; punto perpendicular → la altura
        self.assertAlmostEqual(tg._pt_seg(5, 0, 0, 0, 10, 0), 0.0, places=6)
        self.assertAlmostEqual(tg._pt_seg(5, 3, 0, 0, 10, 0), 3.0, places=6)
        # fuera del segmento → distancia al extremo más cercano
        self.assertAlmostEqual(tg._pt_seg(15, 0, 0, 0, 10, 0), 5.0, places=6)

    def test_ball_on_body_is_near_zero(self):
        d = tg.ball_to_body_px((138, 205), STANDING_KP, STANDING_BBOX, STANDING_SC)
        self.assertLess(d, 1.0)

    def test_ball_far_is_large(self):
        d = tg.ball_to_body_px((600, 205), STANDING_KP, STANDING_BBOX, STANDING_SC)
        self.assertGreater(d, 400)

    def test_bbox_fallback_when_no_pose(self):
        # sin keypoints cae al borde del bbox: (200,200) está 60 px a la derecha.
        d = tg.ball_to_body_px((200, 200), None, STANDING_BBOX, None)
        self.assertAlmostEqual(d, 60.0, places=6)

    def test_body_scale_uses_torso_then_bbox_floor(self):
        self.assertAlmostEqual(
            tg.body_scale_px(STANDING_KP, STANDING_BBOX, STANDING_SC), 180.0, places=6)
        # sin pose → piso del bbox (alto 140 aquí)
        self.assertAlmostEqual(
            tg.body_scale_px(None, [0, 0, 50, 140], None), 140.0, places=6)


class TestGateTouch(unittest.TestCase):
    def test_real_when_ball_on_body(self):
        r, v, cc = tg.gate_touch((138, 205), STANDING_KP, STANDING_BBOX, STANDING_SC)
        self.assertEqual(v, "real")
        self.assertEqual(cc, 1.0)
        self.assertLess(r, tg.ACCEPT_RATIO)

    def test_reject_when_ball_far(self):
        r, v, cc = tg.gate_touch((600, 205), STANDING_KP, STANDING_BBOX, STANDING_SC)
        self.assertEqual(v, "reject")
        self.assertEqual(cc, 0.0)
        self.assertGreaterEqual(r, tg.REJECT_RATIO)

    def test_suspect_in_between_with_decaying_conf(self):
        # ~126 px del cuerpo / 180 = 0.70 estaturas → banda suspect
        r, v, cc = tg.gate_touch((264, 205), STANDING_KP, STANDING_BBOX, STANDING_SC)
        self.assertEqual(v, "suspect")
        self.assertTrue(0.0 < cc < 1.0)
        self.assertAlmostEqual(r, 0.70, places=2)

    def test_kp_conf_ignores_hallucinated_keypoint(self):
        # Una muñeca ALUCINADA encima del balón lejano (600,205):
        kp = [list(p) for p in STANDING_KP]
        kp[9] = [600, 205]            # left_wrist saltado al balón
        ball = (600, 205)
        # Sin confianzas: la muñeca falsa cuenta → parece "real" (el bug).
        _, v_none, _ = tg.gate_touch(ball, kp, STANDING_BBOX, kp_conf=None)
        self.assertEqual(v_none, "real")
        # Con sc baja en esa muñeca: se descarta → vuelve a ser "reject".
        sc = list(STANDING_SC)
        sc[9] = 0.1
        _, v_conf, _ = tg.gate_touch(ball, kp, STANDING_BBOX, kp_conf=sc)
        self.assertEqual(v_conf, "reject")


class TestRawTracks(unittest.TestCase):
    def test_load_sorts_by_frame(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "raw_tracks.json")
            with open(p, "w") as f:
                json.dump({"1": [mk_sample(20), mk_sample(10)]}, f)
            rt = tg.load_raw_tracks(p)
            self.assertEqual([s["frame"] for s in rt["1"]], [10, 20])

    def test_nearest_sample_respects_window(self):
        samples = [mk_sample(10), mk_sample(20)]
        self.assertEqual(tg._nearest_sample(samples, 12, 3)["frame"], 10)
        # frame 16: el más cercano (20) queda a 4 > 3 → None
        self.assertIsNone(tg._nearest_sample(samples, 16, 3))

    def test_pose_bbox_at_missing_and_bbox_only(self):
        rt = {"1": [mk_sample(10), mk_sample(10, pose=False)]}
        # track inexistente → None
        self.assertIsNone(tg.pose_bbox_at(rt, 99, 10, 5))
        # con pose → (kp, sc, bbox)
        kp, sc, bbox = tg.pose_bbox_at(rt, 1, 10, 5)
        self.assertIsNotNone(kp)
        self.assertEqual(bbox, STANDING_BBOX)
        # sample solo-bbox (sin --pose) sigue siendo gateable
        rt2 = {"2": [mk_sample(10, pose=False)]}
        kp2, sc2, bbox2 = tg.pose_bbox_at(rt2, 2, 10, 5)
        self.assertIsNone(kp2)
        self.assertEqual(bbox2, STANDING_BBOX)


class TestGateAttributed(unittest.TestCase):
    def test_policy_real_reject_unknown_unattributed(self):
        raw_tracks = {"1": [mk_sample(10), mk_sample(20)]}
        touches = [
            {"track_id": 1, "frame": 10, "img_x": 138, "img_y": 205},  # en el cuerpo
            {"track_id": 1, "frame": 20, "img_x": 600, "img_y": 205},  # imposible
            {"track_id": 1, "frame": 80, "img_x": 138, "img_y": 205},  # sin muestra
            {"track_id": None, "frame": 10},                            # sin atribuir
        ]
        stats = tg.gate_attributed_touches(touches, raw_tracks, fps=30)

        # real: conserva atribución
        self.assertEqual(touches[0]["track_id"], 1)
        self.assertEqual(touches[0]["gate_verdict"], "real")
        self.assertEqual(touches[0]["contact_confidence"], 1.0)
        # reject: DESATRIBUYE pero deja el rastro
        self.assertIsNone(touches[1]["track_id"])
        self.assertEqual(touches[1]["gate_verdict"], "reject")
        self.assertEqual(touches[1]["gate_rejected_track_id"], 1)
        # unknown (fuera de ventana): conserva atribución, marcado
        self.assertEqual(touches[2]["track_id"], 1)
        self.assertEqual(touches[2]["gate_verdict"], "unknown")
        # sin atribuir: no se toca
        self.assertNotIn("gate_verdict", touches[3])

        self.assertEqual(stats["rejected_attributions"], 1)
        self.assertEqual(stats["counts"],
                         {"real": 1, "suspect": 0, "reject": 1,
                          "unknown": 1, "unattributed": 1})

    def test_bbox_only_still_gates(self):
        raw_tracks = {"1": [mk_sample(10, pose=False)]}
        touches = [{"track_id": 1, "frame": 10, "img_x": 5000, "img_y": 205}]
        tg.gate_attributed_touches(touches, raw_tracks, fps=30)
        self.assertEqual(touches[0]["gate_verdict"], "reject")
        self.assertIsNone(touches[0]["track_id"])


# ── Wiring con touch_machine (necesita numpy+scipy, ya requeridos) ──
import touch_machine as tm  # noqa: E402


def mk_ball_track(start=(200.0, 200.0), ppm=60.0):
    """Trayectoria sintética con quiebres en 30/60/90 (igual idea que
    test_touch_machine): un pico de aceleración limpio en cada frontera."""
    segs = [(12.0, 0.0), (0.0, 12.0), (-12.0, 0.0), (0.0, -12.0)]
    x, y = start
    out = []
    for f in range(120):
        out.append({"frame": f, "img_x": round(x, 3), "img_y": round(y, 3),
                    "court_x": round(x / ppm, 3), "court_y": round(y / ppm, 3),
                    "conf": 0.9})
        vx, vy = segs[min(f // 30, 3)]
        x, y = x + vx, y + vy
    return out


class TestTouchMachineWiring(unittest.TestCase):
    def _scouting(self):
        # Jugadora 1 plausible cerca del 1er quiebre para que la atribución
        # (en metros) le cuelgue los toques; luego la guarda los revisa.
        return {
            # regla dura 2026-07-12: sin bloque run touch_machine hace
            # SystemExit — este fixture quedó roto en silencio hasta el
            # barrido del plan v3 (2026-07-29)
            "run": {"run_id": "test000000000000"},
            "duration_s": 2.0,
            "ball_track": mk_ball_track(),
            "track_samples": [
                {"id": 1, "samples": [{"frame": f, "court_x": 8.5, "court_y": 3.3}
                                      for f in range(0, 120, 5)]},
            ],
        }

    def test_gate_runs_and_unattributes_far_touches(self):
        # raw_tracks con el cuerpo de la jugadora 1 LEJOS (esquina sup. izq.) de
        # donde está el balón en píxeles → todo toque atribuido es imposible.
        far_kp = [[10 + (i % 3) * 5, 170 + i * 7] for i in range(17)]
        raw = {"1": [{"frame": f, "bbox": [5, 160, 25, 300],
                      "pose": {"kp": far_kp, "sc": [0.9] * 17, "avg": 0.9}}
                     for f in range(120)]}
        with tempfile.TemporaryDirectory() as d:
            inp = os.path.join(d, "scouting_data.json")
            outp = os.path.join(d, "enriched.json")
            with open(inp, "w") as f:
                json.dump(self._scouting(), f)
            # raw_tracks.json hermano del INPUT → touch_machine lo encuentra solo
            with open(os.path.join(d, "raw_tracks.json"), "w") as f:
                json.dump(raw, f)

            tm.run(inp, out_path=outp, plot=False)
            with open(outp) as f:
                enriched = json.load(f)

        self.assertIn("touch_gate_summary", enriched)
        self.assertEqual(enriched["touch_gate_version"], tg.VERSION)
        gated = [t for t in enriched["touches"] if "gate_verdict" in t]
        self.assertTrue(gated, "ningún toque pasó por la guarda")
        self.assertGreaterEqual(enriched["touch_gate_summary"]["rejected_attributions"], 1)
        rej = [t for t in enriched["touches"] if t.get("gate_verdict") == "reject"]
        self.assertTrue(rej)
        for t in rej:
            self.assertIsNone(t["track_id"])
            self.assertEqual(t.get("gate_rejected_track_id"), 1)

    def test_no_raw_tracks_keeps_old_behavior(self):
        # Sin raw_tracks.json la guarda se omite: nada de campos gate_*.
        with tempfile.TemporaryDirectory() as d:
            inp = os.path.join(d, "scouting_data.json")
            outp = os.path.join(d, "enriched.json")
            with open(inp, "w") as f:
                json.dump(self._scouting(), f)
            tm.run(inp, out_path=outp, plot=False)
            with open(outp) as f:
                enriched = json.load(f)
        self.assertNotIn("touch_gate_summary", enriched)
        self.assertFalse(any("gate_verdict" in t for t in enriched["touches"]))


if __name__ == "__main__":
    unittest.main()
