"""Tests for geometric validator (`src/geometric_validator.py`)."""
import os
import sys
import unittest
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from geometric_validator import GeometricCourtValidator, CalibrationError

class TestGeometricValidator(unittest.TestCase):
    def setUp(self):
        # Create a synthetic frame and mask
        self.h, self.w = 600, 800
        self.frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Fill frame with white lines on black background
        self.mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.mask[50:550, 50:750] = 255 # Mask covers the lines area

    def test_get_dynamic_threshold(self):
        """Test the dynamic threshold calculation based on resolution and side view."""
        # For w=800: resolution_factor = 800 / 1280 = 0.625
        # base_threshold = 0.40 * (0.70 + 0.30 * 0.625) = 0.40 * 0.8875 = 0.355
        validator = GeometricCourtValidator(self.frame, self.mask, side_view=False)
        self.assertAlmostEqual(validator._get_dynamic_threshold(), 0.355, places=4)

        # Side view: 0.355 - 0.10 = 0.255
        validator_side = GeometricCourtValidator(self.frame, self.mask, side_view=True)
        self.assertAlmostEqual(validator_side._get_dynamic_threshold(), 0.255, places=4)

        # Resolution extremely small: base_threshold gets small, capped at max(0.20, threshold)
        small_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        validator_small = GeometricCourtValidator(small_frame, self.mask, side_view=True)
        self.assertAlmostEqual(validator_small._get_dynamic_threshold(), 0.20, places=4)

    def test_sample_line_color(self):
        """Test sampling color along a line."""
        # Draw a solid color block on the frame
        self.frame[100:200, 100:200] = [120, 150, 180] # BGR
        validator = GeometricCourtValidator(self.frame, self.mask)

        # Line fully inside the colored block
        line = np.array([120, 150, 180, 150]) # horizontal line at y=150 from x=120 to 180
        color = validator._sample_line_color(line, num_samples=10)
        self.assertIsNotNone(color)
        np.testing.assert_allclose(color, [120, 150, 180], atol=1.0)

        # Line outside the mask
        self.mask[150, :] = 0 # unmask y=150
        color_unmasked = validator._sample_line_color(line, num_samples=10)
        self.assertIsNone(color_unmasked)

    def test_score_geometry_various_ratios(self):
        """Test geometry scoring based on line orientation and aspect ratio."""
        validator = GeometricCourtValidator(self.frame, self.mask)

        # 3 horizontal lines (length 400)
        # 2 vertical lines (length 200)
        # Aspect Ratio = 400 / 200 = 2.0 (FIVB ratio)
        lines = [
            np.array([100, 100, 500, 100]), # H1
            np.array([100, 200, 500, 200]), # H2
            np.array([100, 300, 500, 300]), # H3
            np.array([100, 100, 100, 300]), # V1
            np.array([500, 100, 500, 300]), # V2
        ]
        # Base (0.3) + Ratio (0.4) + len(H)>=3 (0.15) = 0.85
        score = validator._score_geometry(lines)
        self.assertAlmostEqual(score, 0.85, places=4)

        # Fewer lines than minimum (e.g., only 1 vertical line)
        insufficient_lines = [
            np.array([100, 100, 500, 100]),
            np.array([100, 200, 500, 200]),
            np.array([100, 100, 100, 300]),
        ]
        self.assertEqual(validator._score_geometry(insufficient_lines), 0.1)

    def test_validate_happy_path(self):
        """Test validation with valid input lines."""
        # Setup synthetic lines with white color in the frame
        # Draw white lines on the BGR frame so KMeans has a clear cluster
        white = [255, 255, 255]
        cv2.line(self.frame, (100, 100), (500, 100), white, 2)
        cv2.line(self.frame, (100, 200), (500, 200), white, 2)
        cv2.line(self.frame, (100, 300), (500, 300), white, 2)
        cv2.line(self.frame, (100, 100), (100, 300), white, 2)
        cv2.line(self.frame, (500, 100), (500, 300), white, 2)

        lines = np.array([
            [[100, 100, 500, 100]],
            [[100, 200, 500, 200]],
            [[100, 300, 500, 300]],
            [[100, 100, 100, 300]],
            [[500, 100, 500, 300]],
        ])

        validator = GeometricCourtValidator(self.frame, self.mask)
        winner, score = validator.validate(lines)
        self.assertEqual(len(winner), 5)
        self.assertGreater(score, 0.5)

    def test_validate_failure_modes(self):
        """Test validation failure modes."""
        validator = GeometricCourtValidator(self.frame, self.mask)

        # 1. Insufficient lines (None or < 4)
        with self.assertRaises(CalibrationError) as ctx:
            validator.validate(None)
        self.assertIn("Insumo de líneas insuficiente", str(ctx.exception))

        with self.assertRaises(CalibrationError) as ctx:
            validator.validate(np.array([[[100, 100, 500, 100]]]))
        self.assertIn("Insumo de líneas insuficiente", str(ctx.exception))

        # 2. Too few lines within mask
        # Set mask to zeros, so no lines can be sampled
        empty_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        validator_empty_mask = GeometricCourtValidator(self.frame, empty_mask)
        lines = np.array([
            [[100, 100, 500, 100]],
            [[100, 200, 500, 200]],
            [[100, 300, 500, 300]],
            [[100, 100, 100, 300]],
        ])
        with self.assertRaises(CalibrationError) as ctx:
            validator_empty_mask.validate(lines)
        self.assertIn("No hay suficientes líneas dentro de la máscara SAM", str(ctx.exception))

        # 3. Bad geometry (aspect ratio off, low score)
        # Let's pass 4 lines that all lie horizontal (no vertical lines)
        all_horizontal = np.array([
            [[100, 100, 500, 100]],
            [[100, 200, 500, 200]],
            [[100, 300, 500, 300]],
            [[100, 400, 500, 400]],
        ])
        # We need to paint them white so they pass color check
        white = [255, 255, 255]
        for l in all_horizontal:
            cv2.line(self.frame, (l[0][0], l[0][1]), (l[0][2], l[0][3]), white, 2)
        with self.assertRaises(CalibrationError) as ctx:
            validator.validate(all_horizontal)
        self.assertIn("Ningún clúster de color cumple la geometría", str(ctx.exception))

    def test_validate_attribute_error_failure(self):
        """Test failure mode when invalid type frame is passed (AttributeError)."""
        # passing list instead of np.ndarray for frame
        validator = GeometricCourtValidator([1, 2, 3], self.mask)
        with self.assertRaises(AttributeError):
            validator.validate(np.array([[[100, 100, 500, 100]]]))

if __name__ == "__main__":
    unittest.main()
