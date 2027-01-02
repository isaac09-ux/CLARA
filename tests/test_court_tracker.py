"""Tests for Court Tracker (src/court_tracker.py)."""

import os
import sys
import unittest
from unittest.mock import patch
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import court_tracker as ct


def _create_synthetic_frame(width=400, height=400):
    """Create a black frame with a grid of white squares to provide trackable corners."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(50, height - 50, 40):
        for x in range(50, width - 50, 40):
            cv2.rectangle(frame, (x, y), (x + 15, y + 15), (255, 255, 255), -1)
    return frame


class TestCourtTrackerHappyPath(unittest.TestCase):
    def test_tracker_initialization(self):
        """Verify that CourtTracker initializes with key gray image and seeds points."""
        frame = _create_synthetic_frame()
        H_init = np.eye(3, dtype=np.float64)
        tracker = ct.CourtTracker(frame, H_init, max_pts=100, reseed_min_pts=10)

        # Check key properties
        self.assertIsNotNone(tracker.key_gray)
        self.assertEqual(tracker.key_gray.shape, (400, 400))
        self.assertEqual(tracker.H.shape, (3, 3))
        self.assertFalse(tracker.lost)
        # Should have found some key points since synthetic frame has corners
        self.assertGreater(len(tracker.key_pts), 0)

    def test_tracker_update_translation(self):
        """Verify CourtTracker correctly tracks translation between frames."""
        frame1 = _create_synthetic_frame()
        H_init = np.eye(3, dtype=np.float64)
        tracker = ct.CourtTracker(frame1, H_init, max_pts=100, reseed_min_pts=5)

        # Shift the second frame by 3 pixels in x, 2 pixels in y
        M_trans = np.float32([[1, 0, 3], [0, 1, 2]])
        frame2 = cv2.warpAffine(frame1, M_trans, (400, 400))

        H_updated = tracker.update(frame2)

        # Tracker should update homography and not be lost
        self.assertFalse(tracker.lost)
        self.assertIsNotNone(H_updated)
        self.assertEqual(H_updated.shape, (3, 3))

        # Check that the tracking update is not identity anymore
        # (It should reflect translation via M^-1)
        self.assertFalse(np.allclose(H_updated, H_init))


class TestCourtTrackerEdgeCases(unittest.TestCase):
    def test_uniform_frame_no_corners(self):
        """Verify behavior when frame has no corners/features to track."""
        uniform_frame = np.zeros((400, 400, 3), dtype=np.uint8)
        H_init = np.eye(3, dtype=np.float64)
        # Seed on a uniform frame will find 0 points
        tracker = ct.CourtTracker(uniform_frame, H_init, max_pts=100, reseed_min_pts=10)

        self.assertEqual(len(tracker.key_pts), 0)
        
        # update on another uniform frame
        H_updated = tracker.update(uniform_frame)
        
        # A blank anchor cannot validate a later frame under the original H.
        self.assertTrue(np.allclose(H_updated, H_init))
        self.assertTrue(tracker.lost)
        tracker.update(_create_synthetic_frame())
        self.assertEqual(len(tracker.key_pts), 0)
        self.assertEqual(tracker.stats()["reasons"], {"initial_points": 2})

    def test_rejects_low_consensus_then_recovers_from_previous_anchor(self):
        frame = _create_synthetic_frame()
        tracker = ct.CourtTracker(frame, np.eye(3), max_pts=100, reseed_min_pts=10)
        initial = tracker.key_gray
        pts = tracker.key_pts.copy()
        n = len(pts)
        self.assertGreater(n, 40)
        valid = np.ones((n, 1), np.uint8)
        minority = valid.copy()
        minority[n // 4:] = 0
        shift = np.eye(3)
        shift[0, 2] = 3
        # Aislar LK. La relocalización ORB también llama a findHomography.
        with patch.object(tracker, "_try_relocalize", return_value=False), \
                patch.object(cv2, "calcOpticalFlowPyrLK", return_value=(pts, valid, None)), \
                patch.object(cv2, "findHomography", side_effect=[
                    (shift, minority), (np.zeros((3, 3)), valid), (shift, valid)]):
            np.testing.assert_array_equal(tracker.update(frame), np.eye(3))
            self.assertTrue(tracker.lost)
            np.testing.assert_array_equal(tracker.update(frame), np.eye(3))
            self.assertIs(tracker.key_gray, initial)
            np.testing.assert_allclose(tracker.update(frame), np.linalg.inv(shift))
        stats = tracker.stats()
        self.assertEqual(stats["reasons"], {"consensus": 1, "estimation": 1})
        self.assertEqual((stats["updates"], stats["accepted"], stats["held"]), (3, 1, 2))
        self.assertEqual(stats["max_consecutive_held"], 2)
        self.assertFalse(stats["lost"])

    def test_relocalize_when_flow_fails(self):
        # Textura no periódica para que ORB recupere el ancla sin ambigüedad.
        frame = np.random.default_rng(7).integers(0, 256, (400, 400), np.uint8)
        tracker = ct.CourtTracker(frame, np.eye(3))
        with patch.object(cv2, "calcOpticalFlowPyrLK", return_value=(None, None, None)):
            recovered = tracker.update(frame)
        np.testing.assert_allclose(recovered, np.eye(3), atol=1e-5)
        self.assertEqual(tracker.stats()["recoveries"], 1)
        self.assertFalse(tracker.lost)

    def test_unusable_reseed_preserves_anchor(self):
        frame = _create_synthetic_frame()
        tracker = ct.CourtTracker(frame, np.eye(3))
        pts = tracker.key_pts
        tracker._rekey(np.zeros_like(tracker.key_gray), np.eye(3))
        self.assertIs(tracker.key_pts, pts)
        self.assertTrue(tracker.key_gray.any())
        tracker.update(frame, exclude_boxes=[[0, 0, 400, 400]])
        self.assertEqual(tracker.stats()["reasons"], {"points": 1})

    def test_tracking_lost(self):
        """Verify tracker goes to 'lost' mode when features cannot be tracked."""
        frame1 = _create_synthetic_frame()
        H_init = np.eye(3, dtype=np.float64)
        tracker = ct.CourtTracker(frame1, H_init, max_pts=100, reseed_min_pts=10)

        # Feed a completely different frame (e.g. all white) so LK tracking fails to match
        white_frame = np.full((400, 400, 3), 255, dtype=np.uint8)
        H_updated = tracker.update(white_frame)

        # Tracker should mark status as lost and return the last valid H
        self.assertTrue(tracker.lost)
        self.assertTrue(np.allclose(H_updated, H_init))

    def test_different_frame_dimensions(self):
        """Verify behavior when next frame has different dimensions than base frame."""
        frame1 = _create_synthetic_frame(400, 400)
        H_init = np.eye(3, dtype=np.float64)
        tracker = ct.CourtTracker(frame1, H_init, max_pts=100, reseed_min_pts=10)

        # Feed frame of size 300x300
        frame2 = _create_synthetic_frame(300, 300)
        
        # cv2.calcOpticalFlowPyrLK expects same sizes and will raise cv2.error
        with self.assertRaises(cv2.error):
            tracker.update(frame2)


class TestCourtTrackerFailureModes(unittest.TestCase):
    def test_invalid_homography_matrix_shape(self):
        """Verify behavior when H_img2court does not have 3x3 shape."""
        frame = _create_synthetic_frame()
        # 2x2 matrix
        invalid_H = np.eye(2, dtype=np.float64)
        
        # If H is 2x2, perspectiveTransform in _court_mask raises cv2.error
        with self.assertRaises(cv2.error):
            ct.CourtTracker(frame, invalid_H, max_pts=100, reseed_min_pts=10)

    def test_malformed_base_frame(self):
        """Verify behavior when base frame is invalid (e.g. None or wrong type)."""
        H_init = np.eye(3, dtype=np.float64)
        
        with self.assertRaises((AttributeError, TypeError, cv2.error)):
            ct.CourtTracker(None, H_init)


if __name__ == "__main__":
    unittest.main()
