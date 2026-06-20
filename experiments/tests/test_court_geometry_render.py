"""Tests for court geometry (`src/court/court_geometry.py`)."""
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from court import court_geometry as cg

class TestCourtGeometry(unittest.TestCase):
    def test_in_court_happy_path(self):
        """Test in_court with points clearly inside and outside the court."""
        # Inside
        self.assertTrue(cg.in_court(4.5, 9.0))
        self.assertTrue(cg.in_court(0.0, 0.0))
        self.assertTrue(cg.in_court(cg.COURT_WIDTH, cg.COURT_LENGTH))

        # Outside
        self.assertFalse(cg.in_court(-0.5, 9.0))
        self.assertFalse(cg.in_court(4.5, -0.5))
        self.assertFalse(cg.in_court(cg.COURT_WIDTH + 0.1, 9.0))
        self.assertFalse(cg.in_court(4.5, cg.COURT_LENGTH + 0.1))

    def test_in_court_edge_cases(self):
        """Test in_court with margin and boundary values."""
        # Marginally outside, but within margin
        self.assertTrue(cg.in_court(-0.1, 9.0, margin=0.2))
        self.assertTrue(cg.in_court(4.5, -0.1, margin=0.2))
        self.assertTrue(cg.in_court(cg.COURT_WIDTH + 0.1, 9.0, margin=0.2))
        self.assertTrue(cg.in_court(4.5, cg.COURT_LENGTH + 0.1, margin=0.2))

        # Marginally outside, even with margin
        self.assertFalse(cg.in_court(-0.3, 9.0, margin=0.2))

    def test_in_court_failure_modes(self):
        """Test in_court failure modes with invalid input types."""
        with self.assertRaises(TypeError):
            cg.in_court(None, 9.0)
        with self.assertRaises(TypeError):
            cg.in_court(4.5, "invalid")

    def test_side_of_happy_path(self):
        """Test side_of for correct court side (A or B)."""
        self.assertEqual(cg.side_of(3.0), 'A')
        self.assertEqual(cg.side_of(15.0), 'B')

    def test_side_of_edge_cases(self):
        """Test side_of boundary values."""
        # y = 9.0 (NET_Y) should be 'B'
        self.assertEqual(cg.side_of(9.0), 'B')
        self.assertEqual(cg.side_of(8.999), 'A')
        self.assertEqual(cg.side_of(9.001), 'B')

    def test_side_of_failure_modes(self):
        """Test side_of failure modes with invalid inputs."""
        with self.assertRaises(TypeError):
            cg.side_of(None)
        with self.assertRaises(TypeError):
            cg.side_of("invalid")

    def test_classify_zone_happy_path(self):
        """Test classify_zone with standard FIVB zones."""
        # Side A - Attack Line is at y = 6.0
        # Z1: Back right relative to team. For side A (looking +y), right is x > 6.
        # x = 7.5 (col 2), y = 3.0 (is_front = False) -> 1
        self.assertEqual(cg.classify_zone(7.5, 3.0, 'A'), 1)
        # Z6: Back center. x = 4.5 (col 1), y = 3.0 (is_front = False) -> 6
        self.assertEqual(cg.classify_zone(4.5, 3.0, 'A'), 6)
        # Z5: Back left. x = 1.5 (col 0), y = 3.0 (is_front = False) -> 5
        self.assertEqual(cg.classify_zone(1.5, 3.0, 'A'), 5)
        # Z2: Front right. x = 7.5 (col 2), y = 7.5 (is_front = True) -> 2
        self.assertEqual(cg.classify_zone(7.5, 7.5, 'A'), 2)
        # Z3: Front center. x = 4.5 (col 1), y = 7.5 (is_front = True) -> 3
        self.assertEqual(cg.classify_zone(4.5, 7.5, 'A'), 3)
        # Z4: Front left. x = 1.5 (col 0), y = 7.5 (is_front = True) -> 4
        self.assertEqual(cg.classify_zone(1.5, 7.5, 'A'), 4)

        # Side B - Attack Line is at y = 12.0. Team B looks -y (towards red at y=9).
        # So team B's left is image right (x > 6) and team B's right is image left (x < 3).
        # Z1: Back right relative to team B. That is image left (col_img=0, so col=2).
        # x = 1.5 (col_img=0, col=2), y = 15.0 (is_front = False) -> 1
        self.assertEqual(cg.classify_zone(1.5, 15.0, 'B'), 1)
        # Z6: Back center. x = 4.5 (col_img=1, col=1), y = 15.0 -> 6
        self.assertEqual(cg.classify_zone(4.5, 15.0, 'B'), 6)
        # Z5: Back left. x = 7.5 (col_img=2, col=0), y = 15.0 -> 5
        self.assertEqual(cg.classify_zone(7.5, 15.0, 'B'), 5)
        # Z2: Front right. x = 1.5 (col_img=0, col=2), y = 10.5 (is_front = True) -> 2
        self.assertEqual(cg.classify_zone(1.5, 10.5, 'B'), 2)
        # Z3: Front center. x = 4.5 (col_img=1, col=1), y = 10.5 -> 3
        self.assertEqual(cg.classify_zone(4.5, 10.5, 'B'), 3)
        # Z4: Front left. x = 7.5 (col_img=2, col=0), y = 10.5 -> 4
        self.assertEqual(cg.classify_zone(7.5, 10.5, 'B'), 4)

    def test_classify_zone_edge_cases(self):
        """Test classify_zone with out-of-bounds x, boundary values, and flip_lr."""
        # Out of bounds x
        self.assertEqual(cg.classify_zone(-0.1, 5.0, 'A'), 0)
        self.assertEqual(cg.classify_zone(9.1, 5.0, 'A'), 0)

        # Boundary values for x (exactly at 3.0, 6.0)
        # x = 3.0: col_img = 1 (since x < 3.0 is False, x < 6.0 is True)
        self.assertEqual(cg.classify_zone(3.0, 3.0, 'A'), 6)
        # x = 6.0: col_img = 2 (since x < 6.0 is False)
        self.assertEqual(cg.classify_zone(6.0, 3.0, 'A'), 1)

        # flip_lr = True on side A (inverts the columns: col = 2 - col)
        # Z1 (normally x=7.5, zone 1) with flip_lr=True becomes col=0, returns 5
        self.assertEqual(cg.classify_zone(7.5, 3.0, 'A', flip_lr=True), 5)
        # Z5 (normally x=1.5, zone 5) with flip_lr=True becomes col=2, returns 1
        self.assertEqual(cg.classify_zone(1.5, 3.0, 'A', flip_lr=True), 1)

    def test_classify_zone_failure_modes(self):
        """Test classify_zone with invalid input types/values."""
        with self.assertRaises(TypeError):
            cg.classify_zone(None, 5.0, 'A')
        with self.assertRaises(TypeError):
            cg.classify_zone(1.5, None, 'A')

    def test_m2px_render_happy_path(self):
        """Test m2px_render conversion from meters to pixels."""
        # scale = 40, margin = 40
        # px = margin + x * scale
        # py = margin + (COURT_LENGTH - y) * scale
        px, py = cg.m2px_render(4.5, 9.0, scale=40, margin=40)
        self.assertEqual(px, 220)
        self.assertEqual(py, 400)

    def test_make_topdown_canvas(self):
        """Test creating top-down canvas."""
        scale = 40
        margin = 40
        img = cg.make_topdown_canvas(scale=scale, margin=margin)
        expected_w = int(cg.COURT_WIDTH * scale) + 2 * margin # 9 * 40 + 80 = 440
        expected_h = int(cg.COURT_LENGTH * scale) + 2 * margin # 18 * 40 + 80 = 800
        self.assertEqual(img.shape, (expected_h, expected_w, 3))
        self.assertEqual(img.dtype, np.uint8)
        # Check bg color
        self.assertTrue(np.all(img[0, 0] == [34, 34, 40]))

    def test_draw_court(self):
        """Test drawing court lines on the canvas."""
        img = cg.make_topdown_canvas(scale=40, margin=40)
        out_img = cg.draw_court(img, scale=40, margin=40, draw_zone_grid=True)
        # Verify it modified/returned the image with the same shape
        self.assertEqual(out_img.shape, img.shape)
        # Verify drawing occurred (some pixels should be changed from bg)
        bg_pixels = np.all(img == [34, 34, 40], axis=-1)
        self.assertFalse(np.all(bg_pixels)) # Not all pixels are bg anymore

if __name__ == "__main__":
    unittest.main()
