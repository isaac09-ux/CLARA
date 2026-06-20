"""Tests para `src/court/court_calibration.py`."""
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import cv2

# Asegurar que el directorio src está en el path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from court.court_calibration import CourtCalibrator, corners_from_mask, order_points
from court.court_geometry import COURT_CORNERS_M, LANDMARKS_M


class TestOrderPoints(unittest.TestCase):
    def test_order_points_happy_path(self):
        """order_points debe ordenar 4 puntos a [TL, TR, BR, BL]."""
        pts = np.array([
            [10.0, 10.0],  # BR (max sum)
            [0.0, 0.0],    # TL (min sum)
            [0.0, 10.0],   # BL (min diff x-y = -10)
            [10.0, 0.0],   # TR (max diff x-y = 10)
        ], dtype=np.float32)
        
        ordered = order_points(pts)
        expected = np.array([
            [0.0, 0.0],    # TL
            [10.0, 0.0],   # TR
            [10.0, 10.0],  # BR
            [0.0, 10.0],   # BL
        ], dtype=np.float32)
        
        np.testing.assert_array_almost_equal(ordered, expected)

    def test_order_points_empty_fails(self):
        """order_points con entrada vacía o malformada debe lanzar IndexError o ValueError."""
        with self.assertRaises((ValueError, IndexError, TypeError)):
            order_points([])
        with self.assertRaises((ValueError, IndexError, TypeError)):
            order_points(np.zeros((0, 2)))


class TestCornersFromMask(unittest.TestCase):
    def test_corners_from_mask_happy_path(self):
        """corners_from_mask debe extraer 4 esquinas de un rectángulo en la máscara."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(mask, (20, 20), (80, 80), 255, -1)
        
        corners = corners_from_mask(mask)
        self.assertIsNotNone(corners)
        self.assertEqual(len(corners), 4)
        
        expected = np.array([
            [20.0, 20.0],
            [80.0, 20.0],
            [80.0, 80.0],
            [20.0, 80.0],
        ], dtype=np.float32)
        
        for c in corners:
            closest_dist = np.min(np.linalg.norm(expected - c, axis=1))
            self.assertLess(closest_dist, 5.0)

    def test_corners_from_mask_empty_mask(self):
        """corners_from_mask con máscara vacía debe retornar None."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        corners = corners_from_mask(mask)
        self.assertIsNone(corners)

    def test_corners_from_mask_non_quad_fallback(self):
        """corners_from_mask con una forma no cuadrangular debe caer a minAreaRect y retornar 4 esquinas."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(mask, (50, 50), 25, 255, -1)
        
        corners = corners_from_mask(mask)
        self.assertIsNotNone(corners)
        self.assertEqual(len(corners), 4)


class TestCourtCalibrator(unittest.TestCase):
    def setUp(self):
        self.cal = CourtCalibrator()
        self.img_corners = np.array([
            [100.0, 100.0],
            [900.0, 100.0],
            [800.0, 700.0],
            [200.0, 700.0]
        ], dtype=np.float32)

    def test_from_corners_and_projections(self):
        """Establecer calibración desde esquinas y probar transformaciones imagen <-> metros."""
        self.cal.from_corners(self.img_corners)
        self.assertIsNotNone(self.cal.H)
        self.assertIsNotNone(self.cal.H_inv)
        
        m_pts = self.cal.image_to_court(self.img_corners)
        np.testing.assert_array_almost_equal(m_pts, COURT_CORNERS_M, decimal=2)
        
        img_pts = self.cal.court_to_image(COURT_CORNERS_M)
        np.testing.assert_array_almost_equal(img_pts, self.img_corners, decimal=2)

    def test_from_points_with_landmarks(self):
        """Establecer calibración usando landmarks con nombre."""
        landmarks = ["A_corner_left", "A_corner_right", "B_corner_right", "B_corner_left"]
        self.cal.from_points(self.img_corners, landmarks)
        
        m_pts = self.cal.image_to_court(self.img_corners)
        np.testing.assert_array_almost_equal(m_pts, COURT_CORNERS_M, decimal=2)

    def test_set_fewer_than_4_points_raises_value_error(self):
        """Intentar calibrar con menos de 4 puntos debe levantar ValueError."""
        with self.assertRaises(ValueError):
            self.cal._set(self.img_corners[:3], COURT_CORNERS_M[:3])

    def test_set_colinear_points_raises_runtime_error(self):
        """Puntos colineares deben provocar fallo en findHomography o linalg.inv."""
        colinear_src = np.array([
            [100.0, 100.0],
            [200.0, 100.0],
            [300.0, 100.0],
            [400.0, 100.0]
        ], dtype=np.float32)
        
        with self.assertRaises((RuntimeError, np.linalg.LinAlgError)):
            self.cal._set(colinear_src, COURT_CORNERS_M)

    def test_from_court_model_happy_path(self):
        """Prueba from_court_model mockeando la salida del modelo de predicción."""
        mock_model = MagicMock()
        mock_res = MagicMock()
        
        mask_data = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(mask_data, (20, 20), (80, 80), 1, -1)
        
        mock_masks = MagicMock()
        mock_masks.data.cpu().numpy.return_value = np.array([mask_data], dtype=np.float32)
        mock_res.masks = mock_masks
        mock_model.predict.return_value = [mock_res]
        
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        corners = self.cal.from_court_model(frame, mock_model)
        self.assertIsNotNone(corners)
        self.assertEqual(len(corners), 4)
        self.assertIsNotNone(self.cal.H)

    def test_from_court_model_no_segmentation_raises_runtime_error(self):
        """Si el modelo de predicción no segmenta nada, debe lanzar RuntimeError."""
        mock_model = MagicMock()
        mock_res = MagicMock()
        mock_res.masks = None
        mock_model.predict.return_value = [mock_res]
        
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with self.assertRaises(RuntimeError) as cm:
            self.cal.from_court_model(frame, mock_model)
        self.assertIn("el modelo no segmentó cancha", str(cm.exception).lower())

    def test_from_court_model_empty_segmentation_raises_runtime_error(self):
        """Si la lista de máscaras es vacía, debe lanzar RuntimeError."""
        mock_model = MagicMock()
        mock_res = MagicMock()
        mock_res.masks = []
        mock_model.predict.return_value = [mock_res]
        
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with self.assertRaises(RuntimeError) as cm:
            self.cal.from_court_model(frame, mock_model)
        self.assertIn("el modelo no segmentó cancha", str(cm.exception).lower())

    def test_from_court_model_corners_failed_raises_runtime_error(self):
        """Si no se extraen esquinas de la máscara, lanza RuntimeError."""
        mock_model = MagicMock()
        mock_res = MagicMock()
        
        mask_data = np.zeros((100, 100), dtype=np.uint8)
        mock_masks = MagicMock()
        mock_masks.data.cpu().numpy.return_value = np.array([mask_data], dtype=np.float32)
        mock_res.masks = mock_masks
        mock_model.predict.return_value = [mock_res]
        
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with self.assertRaises(RuntimeError) as cm:
            self.cal.from_court_model(frame, mock_model)
        self.assertIn("no se pudieron extraer esquinas", str(cm.exception).lower())

    @patch("cv2.namedWindow")
    @patch("cv2.setMouseCallback")
    @patch("cv2.imshow")
    @patch("cv2.destroyWindow")
    @patch("cv2.waitKey")
    def test_from_clicks_happy_path(self, mock_waitkey, mock_destroy, mock_imshow, mock_set_callback, mock_named_win):
        """Simular clicks exitosos en from_clicks."""
        mouse_cb = None
        def save_callback(win_name, cb):
            nonlocal mouse_cb
            mouse_cb = cb
            
        mock_set_callback.side_effect = save_callback
        
        call_count = 0
        def fake_waitkey(delay):
            nonlocal call_count, mouse_cb
            if mouse_cb is not None and call_count < 4:
                x, y = int(self.img_corners[call_count][0]), int(self.img_corners[call_count][1])
                mouse_cb(cv2.EVENT_LBUTTONDOWN, x, y, None, None)
                call_count += 1
            return 20
            
        mock_waitkey.side_effect = fake_waitkey
        
        frame = np.zeros((500, 500, 3), dtype=np.uint8)
        clicks = self.cal.from_clicks(frame)
        
        self.assertEqual(len(clicks), 4)
        np.testing.assert_array_almost_equal(clicks, self.img_corners, decimal=1)
        self.assertIsNotNone(self.cal.H)

    @patch("cv2.namedWindow")
    @patch("cv2.setMouseCallback")
    @patch("cv2.imshow")
    @patch("cv2.destroyWindow")
    @patch("cv2.waitKey")
    def test_from_clicks_cancel_raises_runtime_error(self, mock_waitkey, mock_destroy, mock_imshow, mock_set_callback, mock_named_win):
        """Simular que el usuario cancela con la tecla 'q' en from_clicks."""
        mock_waitkey.return_value = ord('q')
        frame = np.zeros((500, 500, 3), dtype=np.uint8)
        
        with self.assertRaises(RuntimeError) as cm:
            self.cal.from_clicks(frame)
        self.assertIn("calibración cancelada por el usuario", str(cm.exception).lower())

    def test_save_and_load_happy_path(self):
        """Guardar y cargar la calibración desde un archivo JSON temporal."""
        self.cal.from_corners(self.img_corners)
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            tmp_name = tmp.name
        
        try:
            self.cal.save(tmp_name)
            
            loaded_cal = CourtCalibrator.load(tmp_name)
            
            np.testing.assert_array_almost_equal(loaded_cal.H, self.cal.H)
            np.testing.assert_array_almost_equal(loaded_cal.H_inv, self.cal.H_inv)
            np.testing.assert_array_almost_equal(loaded_cal.src_pts, self.cal.src_pts)
            np.testing.assert_array_almost_equal(loaded_cal.dst_pts, self.cal.dst_pts)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    def test_save_without_homography_raises_runtime_error(self):
        """Intentar guardar cuando no hay homografía debe levantar RuntimeError."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
            tmp_name = tmp.name
        try:
            with self.assertRaises(RuntimeError) as cm:
                self.cal.save(tmp_name)
            self.assertIn("no hay homografía que guardar", str(cm.exception).lower())
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    def test_draw_overlay(self):
        """draw_overlay debe retornar una copia de la imagen con las líneas dibujadas."""
        self.cal.from_corners(self.img_corners)
        frame = np.zeros((500, 500, 3), dtype=np.uint8)
        
        overlay = self.cal.draw_overlay(frame)
        self.assertEqual(overlay.shape, frame.shape)
        self.assertFalse(np.array_equal(overlay, frame))


if __name__ == "__main__":
    unittest.main()
