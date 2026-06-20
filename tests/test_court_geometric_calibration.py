"""Tests de court_geometric_calibration (Paso 3 del prompt de calibración geométrica)."""
import os
import sys
import tempfile
import unittest

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import court_geometric_calibration as gc  # noqa: E402


def _virtual_camera():
    W, H = 1280, 720
    K = gc.approx_intrinsics_from_fov((W, H), 67.0)
    rvec = np.array([[1.2], [0.05], [0.02]])
    tvec = np.array([[-4.5], [-2.0], [16.0]])
    clicked = {}
    for n, p in gc.LANDMARKS.items():
        img, _ = cv2.projectPoints(np.array([(*p, 0.0)], float), rvec, tvec, K, None)
        clicked[n] = tuple(img.reshape(2))
    return clicked, (W, H), K, rvec, tvec


class TestAssistedCalibration(unittest.TestCase):
    def test_recovers_homography(self):
        clicked, size, K, _, _ = _virtual_camera()
        res = gc.calibrate_from_clicks(clicked, size, intrinsics=K, camera_id="gymA")
        self.assertLess(res.rmse_px, 1.0)
        self.assertGreater(res.confidence, 0.9)
        self.assertEqual(res.method, "assisted_pnp")

    def test_ball_ray_backprojection_on_ray(self):
        clicked, size, K, _, _ = _virtual_camera()
        res = gc.calibrate_from_clicks(clicked, size, intrinsics=K)
        ball = np.array([4.5, 9.0, 2.4])
        px = gc.project_court_point(ball, res.intrinsics, res.rvec, res.tvec)
        c, d = gc.backproject_pixel_to_ray(px, res.intrinsics, res.rvec, res.tvec)
        dist = float(np.linalg.norm(np.cross(d, ball - c)))
        self.assertLess(dist, 1e-2)

    def test_save_load_round_trip(self):
        clicked, size, K, _, _ = _virtual_camera()
        res = gc.calibrate_from_clicks(clicked, size, intrinsics=K)
        p = os.path.join(tempfile.gettempdir(), "_calib_test.json")
        res.save(p)
        res2 = gc.CalibrationResult.load(p)
        self.assertTrue(np.allclose(res.H(), res2.H()))

    def test_refine_with_distractor_lines_does_not_crash_or_tank(self):
        """Multiuso: líneas de la cancha + distractoras (basket). El refinamiento
        debe correr y devolver una confianza válida (rechazando las falsas)."""
        clicked, size, K, _, _ = _virtual_camera()
        res = gc.calibrate_from_clicks(clicked, size, intrinsics=K)
        W, H = size
        frame = np.zeros((H, W, 3), np.uint8)
        H_inv = np.linalg.inv(res.H())
        # dibuja las líneas reales de la cancha
        for (p0, p1) in gc.COURT_LINES.values():
            a = gc._apply_h(H_inv, [p0])[0]
            b = gc._apply_h(H_inv, [p1])[0]
            cv2.line(frame, tuple(a.astype(int)), tuple(b.astype(int)), (255, 255, 255), 2)
        # líneas distractoras (basket) en ángulos/posiciones ajenas
        cv2.line(frame, (50, 700), (1200, 650), (255, 255, 255), 2)
        cv2.line(frame, (200, 50), (260, 700), (255, 255, 255), 2)
        out = gc.refine_homography_with_lines(res, frame)
        self.assertIsInstance(out, gc.CalibrationResult)
        self.assertTrue(0.0 <= out.confidence <= 1.0)


if __name__ == "__main__":
    unittest.main()
