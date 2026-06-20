"""Tests de ball_trajectory_physics (Paso 3 del prompt de física de balón)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import ball_trajectory_physics as bp  # noqa: E402


class TestFit3D(unittest.TestCase):
    def test_round_trip_launch_speed(self):
        phys = bp.VolleyballPhysics()
        p0 = np.array([0.0, 0.0, 2.6]); v0 = np.array([16.0, 0.5, 4.0])
        spin = np.array([0.0, -60.0, 0.0])
        t, pos, vel = bp.simulate_trajectory(p0, v0, spin, phys, fps=120, net_x=9.0)
        rng = np.random.default_rng(0)
        s = slice(0, len(t), 4)
        noisy = pos[s] + rng.normal(0, 0.02, pos[s].shape)
        fit = bp.fit_trajectory_3d(t[s], noisy, phys, fit_spin=False)
        self.assertLess(abs(fit["launch_speed_ms"] - float(np.linalg.norm(v0))), 0.5)
        self.assertIn("apex_height_m", fit)
        self.assertIn("landing_xyz_m", fit)


class TestPixelPrior(unittest.TestCase):
    def _fake_pixels(self):
        phys = bp.VolleyballPhysics()
        p0 = np.array([0.0, 0.0, 2.6]); v0 = np.array([16.0, 0.5, 4.0])
        t, pos, _ = bp.simulate_trajectory(p0, v0, (0, -60, 0), phys, fps=120)
        px = np.stack([pos[:, 0] * 40 + 320, 720 - pos[:, 2] * 40], axis=1)
        return px

    def test_gate_flags_outlier(self):
        px = self._fake_pixels()
        px[30] += [60, -40]                 # outlier inyectado
        keep = bp.gate_outliers(px, window=9)
        self.assertFalse(keep[30])
        self.assertTrue(keep[20])           # punto vecino limpio sobrevive

    def test_interpolate_fills_short_gap_respects_max(self):
        px = self._fake_pixels()
        px[50:58] = np.nan                  # hueco corto (8) -> se rellena
        filled, was = bp.interpolate_gaps(px, max_gap=12)
        self.assertTrue(was[50] and was[57])
        self.assertTrue(np.all(np.isfinite(filled[50:58])))

    def test_gap_longer_than_max_stays_nan(self):
        px = self._fake_pixels()
        px[40:60] = np.nan                  # hueco de 20 > max_gap 12 -> queda NaN
        filled, was = bp.interpolate_gaps(px, max_gap=12)
        self.assertFalse(was[50])
        self.assertFalse(np.all(np.isfinite(filled[50])))


if __name__ == "__main__":
    unittest.main()
