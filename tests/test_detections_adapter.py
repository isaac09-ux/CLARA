"""Tests de detections_adapter (Paso 3 del prompt de Fase 1, sustrato supervision)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import detections_adapter as da  # noqa: E402


class TestDetectionsAdapter(unittest.TestCase):
    def test_players_to_sv(self):
        det = da.players_to_sv([[100, 100, 140, 200], [300, 120, 350, 240]],
                               confidences=[0.9, 0.8])
        self.assertEqual(len(det), 2)
        self.assertEqual(det.class_id.tolist(), [0, 0])
        self.assertEqual(det.confidence.shape, (2,))

    def test_ball_to_sv(self):
        ball = da.ball_to_sv((640.0, 360.0), radius_px=6.0, confidence=0.7)
        self.assertEqual(len(ball), 1)
        self.assertEqual(ball.class_id.tolist(), [1])

    def test_ball_none_and_nan_empty(self):
        self.assertEqual(len(da.ball_to_sv(None)), 0)
        self.assertEqual(len(da.ball_to_sv((np.nan, 5.0))), 0)

    def test_detections_to_court_metric(self):
        det = da.players_to_sv([[100, 100, 140, 200]])
        court = da.detections_to_court(det, np.eye(3), ppm=40.0)
        # pie = ((100+140)/2, 200) = (120, 200) px -> (3.0, 5.0) m con H=I/ppm
        self.assertAlmostEqual(court[0, 0], 3.0, places=5)
        self.assertAlmostEqual(court[0, 1], 5.0, places=5)


if __name__ == "__main__":
    unittest.main()
