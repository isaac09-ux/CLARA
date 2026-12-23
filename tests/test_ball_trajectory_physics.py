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


class TestBoxGate(unittest.TestCase):
    @staticmethod
    def box(frame, x, y, conf=0.4):
        return dict(frame=frame, img_x=x, img_y=y, conf=conf, court_x=None)

    def gate(self, rows, n=480, **kw):
        kept, drops = bp.gate_box_candidates(
            rows, fps=60, frame_width=1920, evaluated_frames=n,
            stride=kw.pop("stride", 1), **kw,
        )
        self.assertEqual(len(kept) + sum(drops.values()), len(rows))
        self.assertEqual([d["frame"] for d in kept], sorted({d["frame"] for d in kept}))
        return kept, drops

    def test_stationary_distractor_removed_before_ranking_high_arc(self):
        # Jitter across bin boundaries. Same trajectory at two different offsets.
        for x, y in [(210, 113), (1440, 864)]:
            roof = [self.box(i, x + (i % 5) - 2, y + (-1) ** i, 0.9)
                    for i in range(480)]
            arc = [self.box(i, 984 + 12 * (i - 220), 49 + (i - 220) ** 2)
                   for i in range(200, 241)]
            rows = roof + arc
            snapshot = [dict(d) for d in rows]
            kept, drops = self.gate(rows)
            self.assertEqual(kept, arc)
            self.assertEqual(drops["ball_static_background"], len(roof))
            self.assertEqual(rows, snapshot)
            self.assertEqual(self.gate(rows[::-1]), (kept, drops))
            # A camera pan invalidates image-space persistence.
            _, moving = self.gate(rows, fixed_camera=False)
            self.assertEqual(moving["ball_static_background"], 0)

    def test_short_hold_duplicates_and_missing_frames_are_not_persistence(self):
        fixed = [self.box(i, 210, 113, 0.9) for i in range(40)]
        other = [self.box(i, 800 + i, 250) for i in range(40)]
        kept, drops = self.gate(fixed * 12 + other)
        self.assertEqual(kept, fixed)
        self.assertEqual(drops["ball_same_frame"], 480)
        # Six seconds of sightings in a much longer video, with misses.
        fixed = [self.box(i, 210, 113, 0.9) for i in range(360)]
        self.assertEqual(self.gate(fixed + other, n=1800)[0], fixed)
        # A stationary ball with no competing evidence may be held.
        self.assertEqual(self.gate(fixed)[0], fixed)

    def test_multiple_boxes_stride_and_gap_use_source_time(self):
        flight = [self.box(i, 120 + i * 5, 450 - i * 4 + 0.1 * i ** 2)
                  for i in range(0, 60, 3) if i != 21]
        after = [self.box(i, 1400 - (i - 900) * 3, 80) for i in range(900, 930, 3)]
        rows = flight + after + [self.box(12, 1500, 650, 0.2)]
        rows[10] = self.box(flight[10]["frame"], 1640, 950)
        kept, drops = self.gate(rows[::-1], stride=3)
        self.assertEqual(kept, flight[:10] + flight[11:] + after)
        self.assertEqual(drops["ball_physics_outlier"], 1)
        self.assertEqual(drops["ball_same_frame"], 1)

    def test_empty_and_nonfinite_measurements(self):
        self.assertEqual(self.gate([])[0], [])
        bad = [self.box(1, np.nan, 30), self.box(2, 200, 40, np.inf)]
        kept, drops = self.gate(bad)
        self.assertEqual(kept, [])
        self.assertEqual(drops["ball_invalid"], 2)


if __name__ == "__main__":
    unittest.main()
