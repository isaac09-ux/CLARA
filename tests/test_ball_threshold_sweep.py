"""Tests de ball_threshold_sweep.py (barrido del umbral de VballNet).

La lógica de barrido/evaluación es PURA: no importa cv2/onnxruntime, así que
corre sin el stack pesado. Correr:
    python -m unittest tests.test_ball_threshold_sweep
    pytest tests/test_ball_threshold_sweep.py

Blindan: el parseo de la rejilla, el conteo por umbral (≤1 det por frame), el
recall/precision/F1 contra ground-truth, la elección del mejor F1 y el lector
del ball.csv.
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import ball_threshold_sweep as bts  # noqa: E402


class TestParseThresholds(unittest.TestCase):
    def test_orders_and_dedups(self):
        self.assertEqual(bts.parse_thresholds("0.5,0.1,0.5,0.3"), [0.1, 0.3, 0.5])

    def test_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            bts.parse_thresholds("0.5,1.5")

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            bts.parse_thresholds(" , ")


class TestSweepCounts(unittest.TestCase):
    def setUp(self):
        # Una detección por frame, confianzas 0.2/0.4/0.6/0.8.
        self.dets = [
            {"frame": 0, "x": 10, "y": 10, "confidence": 0.2},
            {"frame": 1, "x": 10, "y": 10, "confidence": 0.4},
            {"frame": 2, "x": 10, "y": 10, "confidence": 0.6},
            {"frame": 3, "x": 10, "y": 10, "confidence": 0.8},
        ]

    def test_counts_decrease_with_threshold(self):
        rows = bts.sweep_counts(self.dets, [0.1, 0.5, 0.9])
        self.assertEqual([r["n_frames"] for r in rows], [4, 2, 0])
        # ≤1 det por frame ⇒ n_det == n_frames
        self.assertEqual([r["n_det"] for r in rows], [4, 2, 0])

    def test_keeps_most_confident_per_frame(self):
        dets = [
            {"frame": 5, "x": 0, "y": 0, "confidence": 0.3},
            {"frame": 5, "x": 0, "y": 0, "confidence": 0.7},
        ]
        rows = bts.sweep_counts(dets, [0.5])
        self.assertEqual(rows[0]["n_frames"], 1)  # el frame cuenta una vez


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        # 3 frames con balón real; detecciones: f0 acierta, f1 falla por sitio,
        # f2 acierta pero con baja confianza, f3 es un falso positivo (no hay GT).
        self.truth = {0: (100.0, 100.0), 1: (100.0, 100.0), 2: (100.0, 100.0)}
        self.dets = [
            {"frame": 0, "x": 102.0, "y": 101.0, "confidence": 0.9},  # TP cerca
            {"frame": 1, "x": 300.0, "y": 300.0, "confidence": 0.9},  # FP lejos
            {"frame": 2, "x": 100.0, "y": 100.0, "confidence": 0.4},  # TP si t<=0.4
            {"frame": 3, "x": 100.0, "y": 100.0, "confidence": 0.9},  # FP sin GT
        ]

    def test_recall_precision_at_low_threshold(self):
        # t=0.3: entran las 4 detecciones. TP = f0 y f2 = 2; FP = f1 y f3 = 2.
        row = bts.evaluate(self.dets, self.truth, [0.3], match_radius_px=12.0)[0]
        self.assertEqual(row["tp"], 2)
        self.assertEqual(row["fp"], 2)
        self.assertEqual(row["fn"], 1)            # f1 quedó sin acierto
        self.assertAlmostEqual(row["recall"], 2 / 3, places=3)
        self.assertAlmostEqual(row["precision"], 2 / 4, places=3)

    def test_high_threshold_drops_weak_true_positive(self):
        # t=0.5: cae la detección de f2 (conf 0.4). TP=1 (f0), FP=1 (f1, f3).
        row = bts.evaluate(self.dets, self.truth, [0.5], match_radius_px=12.0)[0]
        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["fp"], 2)
        self.assertAlmostEqual(row["recall"], 1 / 3, places=3)

    def test_match_radius_matters(self):
        # Con radio enorme, la detección "lejos" de f1 ahora acierta.
        row = bts.evaluate(self.dets, self.truth, [0.3], match_radius_px=1000.0)[0]
        self.assertEqual(row["tp"], 3)            # f0, f1, f2

    def test_best_by_f1(self):
        rows = bts.evaluate(self.dets, self.truth,
                            [0.1, 0.3, 0.5, 0.95], match_radius_px=12.0)
        best = bts.best_by_f1(rows)
        self.assertIsNotNone(best)
        # F1 máximo debe estar en los umbrales bajos (más TP), no en 0.95 (0 det).
        self.assertLessEqual(best["threshold"], 0.5)
        self.assertEqual(bts.best_by_f1([]), None)


class TestLoadTruthCsv(unittest.TestCase):
    def test_reads_visible_only_any_case(self):
        csv_text = "Frame,Visibility,X,Y,Radius\n0,1,10,20,5\n1,0,0,0,0\n2,1,30,40,5\n"
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write(csv_text)
            path = f.name
        try:
            truth = bts.load_truth_csv(path)
            self.assertEqual(set(truth.keys()), {0, 2})   # el frame 1 (vis=0) fuera
            self.assertEqual(truth[0], (10.0, 20.0))
        finally:
            os.unlink(path)

    def test_missing_columns_raises(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write("a,b,c\n1,2,3\n")
            path = f.name
        try:
            with self.assertRaises(ValueError):
                bts.load_truth_csv(path)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
