"""Tests for Ball Kalman Tracker and Trajectory Optimizer (src/ball_tracker.py)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import ball_tracker as bt


class TestBallTrackerHappyPath(unittest.TestCase):
    def test_kalman_tracker_happy_path(self):
        """Verify that BallKalmanTracker updates and predicts correct locations."""
        tracker = bt.BallKalmanTracker(dt=1.0)
        # First update initializes
        x, y = tracker.update(10.0, 20.0)
        self.assertTrue(tracker.initialized)
        self.assertEqual(x, 10.0)
        self.assertEqual(y, 20.0)

        # Subsequent updates should return estimation close to input
        x2, y2 = tracker.update(11.0, 21.0)
        self.assertAlmostEqual(x2, 11.0, delta=2.0)
        self.assertAlmostEqual(y2, 21.0, delta=2.0)

        # Predict should return predictions
        px, py = tracker.predict()
        self.assertIsNotNone(px)
        self.assertIsNotNone(py)
        self.assertEqual(tracker.gap_frames, 1)

    def test_trajectory_optimizer_happy_path(self):
        """Verify that BallTrajectoryOptimizer processes detections correctly."""
        optimizer = bt.BallTrajectoryOptimizer(fps=30)
        
        # Real detection
        res = optimizer.process(1, 100.0, 200.0)
        self.assertEqual(res["frame"], 1)
        self.assertFalse(res["is_interpolated"])
        self.assertEqual(res["gap_frames"], 0)
        self.assertAlmostEqual(res["x"], 100.0, delta=0.1)
        self.assertAlmostEqual(res["y"], 200.0, delta=0.1)

        # Missing detection (interpolation)
        res_interp = optimizer.process(2, None, None)
        self.assertEqual(res_interp["frame"], 2)
        self.assertTrue(res_interp["is_interpolated"])
        self.assertEqual(res_interp["gap_frames"], 1)
        self.assertIsNotNone(res_interp["x"])
        self.assertIsNotNone(res_interp["y"])

    def test_filter_ball_detections_happy_path(self):
        """Verify filter_ball_detections sorts, filters and interpolates gaps."""
        detections = [
            {"frame": 3, "img_x": 30.0, "img_y": 40.0, "conf": 0.9},
            {"frame": 1, "img_x": 10.0, "img_y": 20.0, "conf": 0.8},
            # Gap on frame 2
        ]
        
        smoothed = bt.filter_ball_detections(detections, fps=30)
        
        # Should contain frames 1, 2, and 3 (frame 2 is interpolated)
        self.assertEqual(len(smoothed), 3)
        self.assertEqual(smoothed[0]["frame"], 1)
        self.assertFalse(smoothed[0]["is_interpolated"])
        self.assertEqual(smoothed[0]["conf"], 0.8)

        self.assertEqual(smoothed[1]["frame"], 2)
        self.assertTrue(smoothed[1]["is_interpolated"])
        self.assertEqual(smoothed[1]["gap_frames"], 1)

        self.assertEqual(smoothed[2]["frame"], 3)
        self.assertFalse(smoothed[2]["is_interpolated"])
        self.assertEqual(smoothed[2]["conf"], 0.9)


class TestBallTrackerEdgeCases(unittest.TestCase):
    def test_empty_detections(self):
        """Verify filter_ball_detections handles empty list gracefully."""
        self.assertEqual(bt.filter_ball_detections([]), [])

    def test_interpolation_confidence_bounds(self):
        """Verify _interpolation_confidence output constraints."""
        # gap_frames <= 0 returns 1.0
        self.assertEqual(bt._interpolation_confidence(0), 1.0)
        self.assertEqual(bt._interpolation_confidence(-5), 1.0)

        # Decay behavior and clamping
        conf_gap_1 = bt._interpolation_confidence(1)
        conf_gap_10 = bt._interpolation_confidence(10)
        self.assertTrue(0.25 <= conf_gap_1 <= 0.90)
        self.assertTrue(0.25 <= conf_gap_10 <= 0.90)
        self.assertLess(conf_gap_10, conf_gap_1)

    def test_max_missed_frames_cutoff(self):
        """Verify that predictions halt when gap exceeds max_missed."""
        tracker = bt.BallKalmanTracker(max_missed=2)
        tracker.update(10.0, 10.0)
        
        # Predict 1
        x1, y1 = tracker.predict()
        self.assertIsNotNone(x1)
        self.assertEqual(tracker.gap_frames, 1)

        # Predict 2
        x2, y2 = tracker.predict()
        self.assertIsNotNone(x2)
        self.assertEqual(tracker.gap_frames, 2)

        # Predict 3 (exceeds max_missed=2)
        x3, y3 = tracker.predict()
        self.assertIsNone(x3)
        self.assertIsNone(y3)
        self.assertEqual(tracker.gap_frames, 3)

    def test_filter_ball_detections_large_gap(self):
        """Verify filter_ball_detections discards frames when gap is too large."""
        # BallKalmanTracker default max_missed is 15. Let's make a gap of 20 frames.
        detections = [
            {"frame": 0, "img_x": 100.0, "img_y": 100.0},
            {"frame": 20, "img_x": 300.0, "img_y": 300.0},
        ]
        smoothed = bt.filter_ball_detections(detections, fps=30)
        # Default tracker will stop interpolating after 15 missed frames.
        # Total frames from 0 to 20 is 21. Frame 0 is real, frames 1..15 are interpolated (15 frames),
        # frames 16..19 are not appended because they exceed max_missed. Frame 20 is real.
        # So we expect 1 (real frame 0) + 15 (interpolated 1..15) + 1 (real frame 20) = 17 frames.
        self.assertEqual(len(smoothed), 17)
        frames_in_smoothed = [s["frame"] for s in smoothed]
        self.assertNotIn(16, frames_in_smoothed)
        self.assertNotIn(19, frames_in_smoothed)
        self.assertIn(20, frames_in_smoothed)


class TestBallTrackerFailureModes(unittest.TestCase):
    def test_missing_img_coordinates_key(self):
        """Verify behavior when detection dict is missing 'img_x' key."""
        detections = [
            {"frame": 0, "img_x": 100.0, "img_y": 100.0},
            {"frame": 1, "img_y": 100.0},  # Missing 'img_x'
        ]
        # In filter_ball_detections:
        # det_map = {d['frame']: (d['img_x'], d['img_y'], d.get('conf', 1.0)) for d in detections}
        # This will raise KeyError since 'img_x' is missing for frame 1.
        with self.assertRaises(KeyError):
            bt.filter_ball_detections(detections)

    def test_malformed_input_type(self):
        """Verify behavior when detections is not a list of dicts.

        Contrato REAL (deliberado): entrada None/vacía degrada a [] en vez de
        tumbar el pipeline a media corrida — `if not detections: return []`.
        Lo que sí es malformado de verdad (elementos no-dict) truena.
        """
        # None / vacía → lista vacía, sin excepción (tolerancia deliberada).
        self.assertEqual(bt.filter_ball_detections(None), [])
        self.assertEqual(bt.filter_ball_detections([]), [])

        # Passing list containing None
        with self.assertRaises(TypeError):
            bt.filter_ball_detections([None])

    def test_invalid_data_types_in_detections(self):
        """Verify behavior when coordinates cannot be converted to float."""
        detections = [
            {"frame": 0, "img_x": "not_a_float", "img_y": 100.0}
        ]
        # This will raise ValueError when cv2/numpy tries to convert or when float() conversion happens.
        with self.assertRaises((ValueError, TypeError)):
            bt.filter_ball_detections(detections)


if __name__ == "__main__":
    unittest.main()
