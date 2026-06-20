"""Tests for geometric court validator (`src/geometric_court_validator.py`)."""
import os
import sys
import unittest
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# To avoid conflict with the other class name which is also GeometricCourtValidator
# we import it with an alias.
from geometric_court_validator import GeometricCourtValidator as GCV, CalibrationError

class TestGeometricCourtValidator(unittest.TestCase):
    def setUp(self):
        # Create a synthetic frame and mask
        self.h, self.w = 600, 800
        self.frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self.mask = np.zeros((self.h, self.w), dtype=np.uint8)
        self.mask[50:550, 50:750] = 255 # Mask covers the lines area

    def test_sample_line_color(self):
        """Test line color sampling with stricter threshold (num_samples // 2)."""
        self.frame[100:200, 100:200] = [100, 150, 200]
        validator = GCV(self.frame, self.mask)

        # Line fully inside the colored block (10 samples, all inside mask)
        line = np.array([120, 150, 180, 150])
        color = validator._sample_line_color(line, num_samples=10)
        self.assertIsNotNone(color)
        np.testing.assert_allclose(color, [100, 150, 200], atol=1.0)

        # Line partially outside the mask
        # Make the second half of the line lie in unmasked area (mask = 0)
        self.mask[150, 150:200] = 0
        # Out of 10 samples, 5 will be masked out.
        # num_samples // 2 = 5. So length of colors must be >= 5 to succeed.
        # Let's verify what happens.
        color_boundary = validator._sample_line_color(line, num_samples=10)
        # Should be None if colors count is < 5.
        # Let's check: x is from 120 to 180.
        # Sample points: 120, 126.6, 133.3, 140, 146.6, 153.3, 160, 166.6, 173.3, 180
        # Points inside mask (mask > 0): 120, 127, 133, 140, 147 (5 points)
        # Points outside mask: 153, 160, 167, 173, 180 (5 points)
        # Since exactly 5 points are inside, len(colors) = 5.
        # `len(colors) < num_samples // 2` is `5 < 5` which is False.
        # So it should NOT return None.
        self.assertIsNotNone(color_boundary)

        # Now mask out one more point (e.g. x=145 to 200)
        self.mask[150, 145:150] = 0
        color_too_few = validator._sample_line_color(line, num_samples=10)
        self.assertIsNone(color_too_few)

    def test_get_line_params(self):
        """Test _get_line_params return value structure and angle/length logic."""
        validator = GCV(self.frame, self.mask)
        line = np.array([100, 100, 200, 200]) # 45 degrees, length ~141.42
        angle, length, midpoint = validator._get_line_params(line)
        self.assertAlmostEqual(angle, 45.0, places=4)
        self.assertAlmostEqual(length, 141.4214, places=4)
        self.assertEqual(midpoint, (150.0, 150.0))

    def test_evaluate_geometry(self):
        """Test geometry evaluation including aspect ratio and central symmetry."""
        validator = GCV(self.frame, self.mask)

        # 3 horizontal lines (length 400)
        # 2 vertical lines (length 200)
        # Aspect Ratio = 400 / 200 = 2.0 (falls in [1.5, 3.0])
        # Horizontals: H1 (y=100), H2 (y=200), H3 (y=300)
        # Symmetry check:
        # y_coords = [100, 200, 300]
        # mid_gap = abs((200-100) - (300-200)) = 0
        # total_h = 200
        # mid_gap / total_h = 0 < 0.2 -> score gets central symmetry bonus (+0.2)
        lines = [
            np.array([100, 100, 500, 100]), # H1
            np.array([100, 200, 500, 200]), # H2
            np.array([100, 300, 500, 300]), # H3
            np.array([100, 100, 100, 300]), # V1
            np.array([500, 100, 500, 300]), # V2
        ]
        # Base (0.2) + Ratio (0.3) + Central Symmetry (0.2) = 0.7
        score = validator._evaluate_geometry(lines)
        self.assertAlmostEqual(score, 0.7, places=4)

        # Non-symmetric layout (no symmetry bonus)
        unsymmetric_lines = [
            np.array([100, 100, 500, 100]), # H1
            np.array([100, 150, 500, 150]), # H2 (close to H1)
            np.array([100, 300, 500, 300]), # H3
            np.array([100, 100, 100, 300]), # V1
            np.array([500, 100, 500, 300]), # V2
        ]
        # Base (0.2) + Ratio (0.3) = 0.5
        score_unsymmetric = validator._evaluate_geometry(unsymmetric_lines)
        self.assertAlmostEqual(score_unsymmetric, 0.5, places=4)

    def test_validate_happy_path(self):
        """Test validate method with valid lines."""
        white = [255, 255, 255]
        # Draw white lines on the BGR frame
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

        validator = GCV(self.frame, self.mask)
        winner, score = validator.validate(lines)
        self.assertEqual(len(winner), 5)
        self.assertGreaterEqual(score, 0.3) # threshold is 0.3

    def test_validate_failure_modes(self):
        """Test validate failure modes."""
        validator = GCV(self.frame, self.mask)

        # 1. Insufficient lines (None or < 4)
        with self.assertRaises(CalibrationError) as ctx:
            validator.validate(None)
        self.assertIn("No hay suficientes líneas para validar", str(ctx.exception))

        with self.assertRaises(CalibrationError) as ctx:
            validator.validate(np.array([[[100, 100, 500, 100]]]))
        self.assertIn("No hay suficientes líneas para validar", str(ctx.exception))

        # 2. Too few lines within mask
        empty_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        validator_empty_mask = GCV(self.frame, empty_mask)
        lines = np.array([
            [[100, 100, 500, 100]],
            [[100, 200, 500, 200]],
            [[100, 300, 500, 300]],
            [[100, 100, 100, 300]],
        ])
        with self.assertRaises(CalibrationError) as ctx:
            validator_empty_mask.validate(lines)
        self.assertIn("Muy pocas líneas caen dentro de la máscara de la cancha", str(ctx.exception))

        # 3. Score below threshold (0.3)
        # All horizontal lines, score is 0.1 (since < 2 verticals)
        all_horizontal = np.array([
            [[100, 100, 500, 100]],
            [[100, 200, 500, 200]],
            [[100, 300, 500, 300]],
            [[100, 400, 500, 400]],
        ])
        white = [255, 255, 255]
        for l in all_horizontal:
            cv2.line(self.frame, (l[0][0], l[0][1]), (l[0][2], l[0][3]), white, 2)
        with self.assertRaises(CalibrationError) as ctx:
            validator.validate(all_horizontal)
        self.assertIn("Ningún clúster de color parece una cancha", str(ctx.exception))

    def test_validate_attribute_error_failure(self):
        """Test failure mode when invalid type frame is passed (AttributeError)."""
        validator = GCV([1, 2, 3], self.mask)
        with self.assertRaises(AttributeError):
            validator.validate(np.array([[[100, 100, 500, 100]]]))

if __name__ == "__main__":
    unittest.main()
