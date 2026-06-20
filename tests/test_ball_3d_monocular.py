"""Tests de ball_3d_monocular (Paso 3 del prompt de Fase 1, balón 3D monocular)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import ball_3d_monocular as m3  # noqa: E402
import ball_trajectory_physics as bp  # noqa: E402
import court_geometric_calibration as gc  # noqa: E402


class TestMonocularFit(unittest.TestCase):
    def setUp(self):
        self.phys = bp.VolleyballPhysics()
        self.K = gc.approx_intrinsics_from_fov((1280, 720), 67.0)
        self.rvec = np.array([1.2, 0.05, 0.02])
        self.tvec = np.array([-4.5, -2.0, 16.0])

    def test_observable_fit_recovers_speed(self):
        """Arco con fuerte movimiento vertical+lateral -> observable, speed OK."""
        p0 = np.array([2.0, 2.0, 2.6]); v0 = np.array([3.0, 6.0, 5.0])
        t, pos, _ = bp.simulate_trajectory(p0, v0, np.zeros(3), self.phys,
                                           fps=120, stop_at_floor=True)
        px = m3._project(pos, self.K, self.rvec, self.tvec)
        rng = np.random.default_rng(0)
        px_noisy = px + rng.normal(0, 1.0, px.shape)
        fit = m3.fit_ball_monocular(t, px_noisy, self.K, self.rvec, self.tvec, self.phys)
        self.assertIsNotNone(fit)
        self.assertTrue(fit["observable"])
        self.assertLess(abs(fit["launch_speed_ms"] - float(np.linalg.norm(v0))), 1.0)

    def test_inconsistent_pixels_not_falsely_confident(self):
        """Píxeles que NO corresponden a un vuelo drag+Magnus (zigzag) -> el fit
        NO debe publicar un número confiable: rmse alto -> observable=False (o
        None). El gate de observabilidad es la garantía del prompt."""
        t = np.arange(20) / 60.0
        # zigzag: ninguna trayectoria física lo ajusta bien -> rmse alto
        zig = np.array([[640 + (40 if i % 2 else -40), 360 + 3 * i]
                        for i in range(20)], float)
        fit = m3.fit_ball_monocular(t, zig, self.K, self.rvec, self.tvec, self.phys)
        self.assertTrue(fit is None or not fit["observable"],
                        "datos inconsistentes deberían dar no-observable, no un número falso")

    def test_too_few_points_returns_none(self):
        fit = m3.fit_ball_monocular([0.0, 0.1], [[100, 100], [110, 110]],
                                    self.K, self.rvec, self.tvec, self.phys)
        self.assertIsNone(fit)


if __name__ == "__main__":
    unittest.main()
