"""Tests for Ball Trajectory Reconstruction (src/ball_trajectory.py)."""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import ball_trajectory as bt


class TestBallTrajectoryHappyPath(unittest.TestCase):
    def test_dedup_by_frame(self):
        """Verify _dedup_by_frame selects the highest confidence detection per frame."""
        pts = [
            {"frame": 1, "img_x": 10.0, "img_y": 20.0, "conf": 0.5},
            {"frame": 1, "img_x": 11.0, "img_y": 21.0, "conf": 0.8},
            {"frame": 2, "img_x": 30.0, "img_y": 40.0, "conf": 0.9},
            {"frame": 2, "img_x": 31.0, "img_y": 41.0, "conf": 0.2},
        ]
        deduped = bt._dedup_by_frame(pts)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0]["frame"], 1)
        self.assertEqual(deduped[0]["conf"], 0.8)
        self.assertEqual(deduped[1]["frame"], 2)
        self.assertEqual(deduped[1]["conf"], 0.9)

    def test_split_temporal(self):
        """Verify _split_temporal splits runs when the gap exceeds threshold."""
        pts = [
            {"frame": 1},
            {"frame": 2},
            {"frame": 10},  # Gap of 8 frames
            {"frame": 11},
        ]
        runs = bt._split_temporal(pts, max_gap_frames=5)
        self.assertEqual(len(runs), 2)
        self.assertEqual(len(runs[0]), 2)
        self.assertEqual(runs[0][0]["frame"], 1)
        self.assertEqual(runs[0][1]["frame"], 2)
        self.assertEqual(len(runs[1]), 2)
        self.assertEqual(runs[1][0]["frame"], 10)
        self.assertEqual(runs[1][1]["frame"], 11)

    def test_reconstruct_trajectory_happy_path(self):
        """Verify happy path trajectory interpolation with parabolic fit."""
        # Simple parabolic motion in image:
        # t: 0, 1, 2, 3, 4
        # x: 10, 20, 30, 40, 50 (linear)
        # y: 100, 105, 108, 109, 108 (parabolic: y = -t^2 + 6t + 100)
        ball_pts = [
            {"frame": 0, "img_x": 10.0, "img_y": 100.0, "court_x": 1.0, "court_y": 10.0},
            {"frame": 1, "img_x": 20.0, "img_y": 105.0, "court_x": 2.0, "court_y": 10.5},
            # Frame 2 missing
            {"frame": 3, "img_x": 40.0, "img_y": 109.0, "court_x": 4.0, "court_y": 10.9},
            {"frame": 4, "img_x": 50.0, "img_y": 108.0, "court_x": 5.0, "court_y": 10.8},
        ]
        H = np.eye(3)
        ppm = 10.0
        dense, summary = bt.reconstruct_trajectory(ball_pts, fps=30, H=H, ppm=ppm, min_pts_fit=3)
        
        # Verify summary counts
        self.assertEqual(summary["real"], 4)
        self.assertEqual(summary["interpolated"], 1)
        self.assertEqual(summary["total"], 5)
        self.assertEqual(summary["flights"], 1)
        self.assertEqual(summary["reconstructed_flights"], 1)

        # Verify frame 2 is interpolated
        frames = [p["frame"] for p in dense]
        self.assertEqual(frames, [0, 1, 2, 3, 4])
        self.assertTrue(dense[2]["interp"])
        self.assertEqual(dense[2]["flight"], 1)
        
        # Verify interpolated coordinates are close to the expected parabola
        self.assertAlmostEqual(dense[2]["img_x"], 30.0, delta=1.5)
        self.assertAlmostEqual(dense[2]["img_y"], 108.0, delta=1.5)
        # Projected: court_x = img_x/ppm = 30/10 = 3.0, court_y = img_y/ppm = 108/10 = 10.8
        self.assertAlmostEqual(dense[2]["court_x"], 3.0, delta=0.2)
        self.assertAlmostEqual(dense[2]["court_y"], 10.8, delta=0.2)


class TestBallTrajectoryEdgeCases(unittest.TestCase):
    def test_empty_ball_pts(self):
        """Verify reconstruct_trajectory handles empty list."""
        dense, summary = bt.reconstruct_trajectory([], fps=30, H=np.eye(3), ppm=10.0)
        self.assertEqual(dense, [])
        self.assertEqual(summary["real"], 0)
        self.assertEqual(summary["interpolated"], 0)
        self.assertEqual(summary["total"], 0)
        self.assertEqual(summary["flights"], 0)

    def test_single_detection(self):
        """Verify reconstruct_trajectory handles a single point without fitting."""
        ball_pts = [{"frame": 5, "img_x": 15.0, "img_y": 25.0, "court_x": 1.5, "court_y": 2.5}]
        dense, summary = bt.reconstruct_trajectory(ball_pts, fps=30, H=np.eye(3), ppm=10.0)
        self.assertEqual(len(dense), 1)
        self.assertEqual(dense[0]["frame"], 5)
        self.assertFalse(dense[0]["interp"])
        self.assertEqual(summary["real"], 1)
        self.assertEqual(summary["interpolated"], 0)
        self.assertEqual(summary["flights"], 1)
        self.assertEqual(summary["reconstructed_flights"], 0)

    def test_large_temporal_gap_no_interpolation(self):
        """Verify reconstruct_trajectory does not fill large temporal gaps."""
        # 1-second gap at 30 fps is 30 frames.
        ball_pts = [
            {"frame": 0, "img_x": 10.0, "img_y": 20.0, "court_x": 1.0, "court_y": 2.0},
            {"frame": 1, "img_x": 12.0, "img_y": 22.0, "court_x": 1.2, "court_y": 2.2},
            # Gap of 40 frames (> 30 frames threshold)
            {"frame": 42, "img_x": 80.0, "img_y": 90.0, "court_x": 8.0, "court_y": 9.0},
            {"frame": 43, "img_x": 82.0, "img_y": 92.0, "court_x": 8.2, "court_y": 9.2},
        ]
        dense, summary = bt.reconstruct_trajectory(ball_pts, fps=30, H=np.eye(3), ppm=10.0, max_gap_s=1.0)
        
        # We expect two flights (split by the gap), and since min_pts_fit is 4, neither run has >= 4 points,
        # so fit is None and no interpolation occurs.
        self.assertEqual(summary["real"], 4)
        self.assertEqual(summary["interpolated"], 0)
        self.assertEqual(summary["flights"], 2)
        self.assertEqual(summary["reconstructed_flights"], 0)
        self.assertEqual(len(dense), 4)

    def test_contact_split_reconstruction(self):
        """Verify split-and-fit segmentation splits at collision point.

        OJO con la escala: reconstruct_trajectory tiene un PISO deliberado de
        6 px de residual (anti-ruido) — max(residual_frac·frame_w, 6.0). Un
        "pico" de 4 px como el del test original produce rms≈1.1 px y NUNCA
        puede disparar el split (por diseño: eso es ruido de detección, no un
        contacto). Un contacto real cambia la trayectoria decenas de px, como
        este quiebre de 40 px, cuyo rms de parábola única ≈ 11 px > 6.
        """
        ball_pts = [
            {"frame": 0, "img_x": 0.0, "img_y": 95.0, "court_x": 0.0, "court_y": 9.5},
            {"frame": 1, "img_x": 10.0, "img_y": 100.0, "court_x": 1.0, "court_y": 10.0},
            {"frame": 2, "img_x": 20.0, "img_y": 95.0, "court_x": 2.0, "court_y": 9.5},
            {"frame": 3, "img_x": 30.0, "img_y": 60.0, "court_x": 3.0, "court_y": 6.0},  # contacto
            {"frame": 4, "img_x": 40.0, "img_y": 95.0, "court_x": 4.0, "court_y": 9.5},
            {"frame": 5, "img_x": 50.0, "img_y": 100.0, "court_x": 5.0, "court_y": 10.0},
            {"frame": 6, "img_x": 60.0, "img_y": 95.0, "court_x": 6.0, "court_y": 9.5},
        ]
        dense, summary = bt.reconstruct_trajectory(
            ball_pts, fps=30, H=np.eye(3), ppm=10.0, min_pts_fit=3,
            residual_frac=0.005, frame_w=1000
        )
        # We expect a split.
        self.assertGreater(summary["flights"], 1)

    def test_no_split_below_noise_floor(self):
        """Desviaciones de pocos px NO parten el vuelo (piso anti-ruido 6 px)."""
        ball_pts = [
            {"frame": i, "img_x": i * 10.0, "img_y": y, "court_x": i, "court_y": y / 10}
            for i, y in enumerate([99.0, 100.0, 99.0, 96.0, 99.0, 100.0, 99.0])
        ]
        dense, summary = bt.reconstruct_trajectory(
            ball_pts, fps=30, H=np.eye(3), ppm=10.0, min_pts_fit=3,
            residual_frac=0.005, frame_w=1000
        )
        self.assertEqual(summary["flights"], 1)

    def test_uncalibrated_none_homography_reconstructs_in_pixels(self):
        """Sin calibración (H=None, court_x/y=None), reconstruye vuelo en px sin fallar."""
        ball_pts = [
            {"frame": 0, "img_x": 100.0, "img_y": 200.0, "court_x": None, "court_y": None},
            # Frame 1 faltante -> debe interpolarse en píxeles con court_x/y=None
            {"frame": 2, "img_x": 120.0, "img_y": 164.0, "court_x": None, "court_y": None},
            {"frame": 3, "img_x": 130.0, "img_y": 152.0, "court_x": None, "court_y": None},
            {"frame": 4, "img_x": 140.0, "img_y": 144.0, "court_x": None, "court_y": None},
        ]
        dense, summary = bt.reconstruct_trajectory(
            ball_pts, fps=30, H=None, ppm=None, min_pts_fit=3, frame_w=1280
        )
        self.assertEqual(summary["real"], 4)
        self.assertEqual(summary["interpolated"], 1)
        interp = [p for p in dense if p["interp"]]
        self.assertEqual(len(interp), 1)
        self.assertEqual(interp[0]["frame"], 1)
        self.assertIsNone(interp[0]["court_x"])
        self.assertIsNone(interp[0]["court_y"])
        self.assertAlmostEqual(interp[0]["img_x"], 110.0, delta=1.0)


class TestBallTrajectoryFailureModes(unittest.TestCase):
    def test_missing_court_coordinates_key(self):
        """Verify behavior when court_x or court_y are missing."""
        # When len(ball_pts) < 2
        ball_pts_short = [{"frame": 0, "img_x": 10.0, "img_y": 20.0}] # Missing court_x/court_y
        with self.assertRaises(KeyError):
            bt.reconstruct_trajectory(ball_pts_short, fps=30, H=np.eye(3), ppm=10.0)

        # When len(ball_pts) >= 2
        ball_pts_long = [
            {"frame": 0, "img_x": 10.0, "img_y": 20.0},
            {"frame": 1, "img_x": 20.0, "img_y": 30.0}
        ]
        with self.assertRaises(KeyError):
            bt.reconstruct_trajectory(ball_pts_long, fps=30, H=np.eye(3), ppm=10.0)

    def test_invalid_homography_matrix(self):
        """Verify perspectiveTransform error with invalid homography matrix H."""
        # Must have at least 3 points to trigger interpolation where _project_to_court is called.
        ball_pts = [
            {"frame": 0, "img_x": 10.0, "img_y": 20.0, "court_x": 1.0, "court_y": 2.0},
            # Frame 1 is missing, triggers interpolation
            {"frame": 2, "img_x": 30.0, "img_y": 40.0, "court_x": 3.0, "court_y": 4.0},
            {"frame": 3, "img_x": 40.0, "img_y": 50.0, "court_x": 4.0, "court_y": 5.0},
        ]
        
        # Wrong shape: H must be 3x3
        invalid_H = np.eye(2)
        with self.assertRaises(Exception):
            bt.reconstruct_trajectory(ball_pts, fps=30, H=invalid_H, ppm=10.0, min_pts_fit=2)


if __name__ == "__main__":
    unittest.main()
