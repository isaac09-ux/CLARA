"""Tests de no-regresion de jump_index.py (post-procesador de indice de salto).

Solo dependen de numpy + scipy (lo mismo que pide jump_index); NO importan
clara.py, asi que corren sin el stack pesado (cv2/ultralytics). Correr:
    python -m unittest tests.test_jump_index
    pytest tests/test_jump_index.py

Blindan: el contrato de raw_tracks.json de CLARA (dict {tid: [samples]} con
pose {kp,sc} y bbox), la deteccion de despegues como caidas de la y de cadera,
la normalizacion por estatura en px (bbox, o torso*5 como fallback), el gate de
pose minima y el nombrado por roster (named vs anonimo).
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import jump_index as ji  # noqa: E402

N_KP = 17  # COCO


def mk_pose_sample(frame, hip_y, bbox_h=400.0, torso=100.0, conf=0.9,
                   with_bbox=True):
    """Una muestra estilo raw_tracks.json: pose con caderas (11/12) y hombros
    (5/6). En imagen la y crece hacia abajo, asi que saltar = hip_y BAJA.
    El alto del bbox es constante (= estatura en px) para que la escala sea
    estable y el cociente rise/estatura quede invariante a la distancia.
    """
    kp = [[10.0, 0.0] for _ in range(N_KP)]
    sc = [0.0] * N_KP
    for i in (ji.L_HIP, ji.R_HIP):           # caderas a la altura hip_y
        kp[i] = [10.0, hip_y]
        sc[i] = conf
    for i in (ji.L_SHO, ji.R_SHO):           # hombros 'torso' px por encima
        kp[i] = [10.0, hip_y - torso]
        sc[i] = conf
    s = {
        "frame": frame,
        "court_x": 5.0, "court_y": 5.0,
        "conf": 0.9,
        "pose": {"kp": kp, "sc": sc, "avg": conf},
    }
    if with_bbox:
        s["bbox"] = [0.0, hip_y - bbox_h + 100.0, 50.0, hip_y + 100.0]
    return s


def _dip(f, center, depth, half):
    """Triangulo: 0 lejos del centro, 'depth' justo en el centro."""
    return max(0.0, depth * (1.0 - abs(f - center) / half))


def mk_jumper(n=60, base=600.0, jumps=((30, 140.0), (50, 80.0)), half=6, **kw):
    """Track con despegues: la y de cadera baja 'depth' px alrededor de cada
    'center' (y vuelve al piso), simulando saltos limpios."""
    out = []
    for f in range(n):
        d = max((_dip(f, c, depth, half) for c, depth in jumps), default=0.0)
        out.append(mk_pose_sample(f, base - d, **kw))
    return out


def mk_stander(n=60, base=600.0, **kw):
    """Track de pie: cadera quieta, sin despegues."""
    return [mk_pose_sample(f, base, **kw) for f in range(n)]


class TestHelpers(unittest.TestCase):
    def test_pt_y_respects_confidence(self):
        kp = [[1.0, 2.0], [3.0, 4.0]]
        self.assertEqual(ji._pt_y(kp, [0.9, 0.9], 0), 2.0)
        self.assertIsNone(ji._pt_y(kp, [0.1, 0.9], 0))   # bajo el umbral
        self.assertIsNone(ji._pt_y(kp, [0.9], 1))        # indice fuera de rango

    def test_pt_y_kp_mas_corto_que_sc_no_truena(self):
        # JSON externo malformado: sc trae 2 scores pero kp solo 1 punto.
        # Antes solo se validaba len(sc) y kp[i] moría con IndexError.
        kp = [[1.0, 2.0]]
        sc = [0.9, 0.9]
        self.assertIsNone(ji._pt_y(kp, sc, 1))

    def test_hip_center_is_mean_of_hips(self):
        kp = [[0.0, 0.0] for _ in range(N_KP)]
        sc = [0.0] * N_KP
        kp[ji.L_HIP] = [0.0, 100.0]
        kp[ji.R_HIP] = [0.0, 200.0]
        sc[ji.L_HIP] = sc[ji.R_HIP] = 0.9
        self.assertEqual(ji._hip_center_y(kp, sc), 150.0)

    def test_hip_center_none_when_unreliable(self):
        kp = [[0.0, 0.0] for _ in range(N_KP)]
        self.assertIsNone(ji._hip_center_y(kp, [0.0] * N_KP))

    def test_torso_len_is_shoulder_hip_gap(self):
        kp = [[0.0, 0.0] for _ in range(N_KP)]
        sc = [0.0] * N_KP
        for i in (ji.L_SHO, ji.R_SHO):
            kp[i] = [0.0, 500.0]
            sc[i] = 0.9
        for i in (ji.L_HIP, ji.R_HIP):
            kp[i] = [0.0, 620.0]
            sc[i] = 0.9
        self.assertAlmostEqual(ji._torso_len(kp, sc), 120.0)


class TestJumpDetection(unittest.TestCase):
    def test_detects_takeoffs(self):
        res = ji.jump_index_for_track(mk_jumper())
        self.assertIsNotNone(res)
        self.assertEqual(res["n_jumps"], 2)
        # Los dos despegues reales estan en 30/50; tolerancia +-2 frames.
        for f in (j["frame"] for j in res["jumps"]):
            self.assertTrue(min(abs(f - c) for c in (30, 50)) <= 2,
                            f"despegue en frame {f} lejos de un salto real")
        # Escala = alto del bbox (400 px). El salto mayor (~140 px) ~= 0.3.
        self.assertEqual(res["scale_px"], 400.0)
        self.assertGreater(res["max_index"], 0.25)
        self.assertLess(res["max_index"], 0.40)
        # jumps ordenados por indice descendente; max_index es el primero.
        indices = [j["index"] for j in res["jumps"]]
        self.assertEqual(indices, sorted(indices, reverse=True))
        self.assertEqual(res["max_index"], indices[0])

    def test_standing_has_no_jumps(self):
        res = ji.jump_index_for_track(mk_stander())
        self.assertIsNotNone(res)              # hay pose suficiente
        self.assertEqual(res["n_jumps"], 0)    # pero nunca despega
        self.assertEqual(res["max_index"], 0.0)
        self.assertEqual(res["jumps"], [])

    def test_too_few_pose_samples_returns_none(self):
        few = mk_stander(n=ji.MIN_POSE_SAMPLES - 1)
        self.assertIsNone(ji.jump_index_for_track(few))

    def test_falls_back_to_torso_scale_without_bbox(self):
        # Sin bbox la escala = mediana(torso) * 5 (100 * 5 = 500 px).
        res = ji.jump_index_for_track(
            mk_jumper(jumps=((30, 200.0),), with_bbox=False))
        self.assertIsNotNone(res)
        self.assertEqual(res["scale_px"], 500.0)
        self.assertGreaterEqual(res["n_jumps"], 1)

    def test_low_confidence_hips_are_skipped(self):
        # Caderas por debajo del umbral en todos los frames -> sin muestras
        # fiables -> no se puede evaluar el track.
        samples = mk_stander(conf=ji.MIN_KP_CONF - 0.05)
        self.assertIsNone(ji.jump_index_for_track(samples))

    def test_result_has_documented_contract(self):
        res = ji.jump_index_for_track(mk_jumper())
        for k in ("pose_samples", "scale_px", "n_jumps", "max_index",
                  "topN_mean_index", "jumps"):
            self.assertIn(k, res)
        for k in ("frame", "rise_px", "index"):
            self.assertIn(k, res["jumps"][0])


class TestRunWithRoster(unittest.TestCase):
    def _write(self, d, name, obj):
        p = os.path.join(d, name)
        with open(p, "w") as f:
            json.dump(obj, f)
        return p

    def test_names_from_roster_and_keeps_anonymous(self):
        with tempfile.TemporaryDirectory() as d:
            raw = {
                "7": mk_jumper(),          # salta, esta en el roster
                "3": mk_stander(),         # de pie, esta en el roster
                "21": mk_stander(),        # rival -> anonimo (no en roster)
                "5": mk_stander(n=5),      # pose insuficiente -> se descarta
            }
            raw_p = self._write(d, "raw_tracks.json", raw)
            roster_p = self._write(d, "roster.json",
                                   {"players": {"7": "Ana", "3": "Bea"}})

            out = ji.run(raw_p, roster_p)

            self.assertEqual(set(out), {"7", "3", "21"})   # "5" cae por pose
            self.assertEqual(out["7"]["player_name"], "Ana")
            self.assertEqual(out["7"]["jersey"], "7")
            self.assertGreaterEqual(out["7"]["n_jumps"], 1)
            self.assertEqual(out["3"]["player_name"], "Bea")
            self.assertEqual(out["3"]["n_jumps"], 0)
            self.assertIsNone(out["21"]["player_name"])    # rival anonimo

    def test_runs_without_roster(self):
        with tempfile.TemporaryDirectory() as d:
            raw_p = self._write(d, "raw_tracks.json", {"7": mk_jumper()})
            out = ji.run(raw_p)
            self.assertIn("7", out)
            self.assertIsNone(out["7"]["player_name"])


if __name__ == "__main__":
    unittest.main()
