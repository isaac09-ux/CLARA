"""Tests para `src/calibrate_assisted.py`."""
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
import numpy as np
import cv2

# Asegurar que el directorio src está en el path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import calibrate_assisted as ca


class TestCalibrateAssisted(unittest.TestCase):
    def setUp(self):
        self.corners = np.array([
            [100.0, 100.0],
            [900.0, 100.0],
            [800.0, 700.0],
            [200.0, 700.0]
        ], dtype=np.float32)
        self.court_size = (9.0, 18.0)
        self.ppm = 40

    def test_build_homography(self):
        """build_homography calcula la homografía normal y la de vista lateral (rotada)."""
        H_normal = ca.build_homography(self.corners, self.court_size, self.ppm, side_view=False)
        self.assertEqual(H_normal.shape, (3, 3))

        H_side = ca.build_homography(self.corners, self.court_size, self.ppm, side_view=True)
        self.assertEqual(H_side.shape, (3, 3))
        self.assertFalse(np.array_equal(H_normal, H_side))

    def test_draw_overlay_happy_path(self):
        """draw_overlay debe dibujar el contorno e indicativos en el frame."""
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)
        out = ca.draw_overlay(frame, self.corners, self.court_size, self.ppm, half=False)
        self.assertEqual(out.shape, frame.shape)
        self.assertFalse(np.array_equal(out, frame))

    def test_draw_overlay_degenerate_corners_warning(self):
        """draw_overlay con esquinas degeneradas/colineares debe capturar el error y pintar texto de advertencia."""
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)
        # 4 esquinas colineares
        colinear_corners = np.array([[100, 100], [200, 100], [300, 100], [400, 100]], dtype=np.float32)
        
        # Debe correr sin lanzar excepciones y dibujar la advertencia
        out = ca.draw_overlay(frame, colinear_corners, self.court_size, self.ppm, half=False)
        self.assertFalse(np.array_equal(out, frame))

    def test_default_corners(self):
        """default_corners debe retornar un trapecio de 4 puntos escalado al frame."""
        corners = ca.default_corners(1000, 500)
        self.assertEqual(corners.shape, (4, 2))
        # TL, TR, BR, BL
        self.assertTrue(corners[0][0] < corners[1][0])
        self.assertTrue(corners[3][0] < corners[2][0])

    @patch("cv2.namedWindow")
    @patch("cv2.setMouseCallback")
    @patch("cv2.imshow")
    @patch("cv2.destroyWindow")
    @patch("cv2.waitKey")
    def test_edit_corners_drag_and_save(self, mock_waitkey, mock_destroy, mock_imshow, mock_set_callback, mock_named_win):
        """edit_corners simula arrastrar una esquina y guardar ('s')."""
        mouse_cb = None
        def save_callback(win_name, cb):
            nonlocal mouse_cb
            mouse_cb = cb
        mock_set_callback.side_effect = save_callback

        call_count = 0
        def fake_waitkey(delay):
            nonlocal call_count, mouse_cb
            if mouse_cb is not None and call_count == 0:
                # 1. Hacer click en la esquina 0 (100, 100) para seleccionarla
                mouse_cb(cv2.EVENT_LBUTTONDOWN, 100, 100, None, None)
                # 2. Mover a (150, 150)
                mouse_cb(cv2.EVENT_MOUSEMOVE, 150, 150, None, None)
                # 3. Soltar click
                mouse_cb(cv2.EVENT_LBUTTONUP, 150, 150, None, None)
                call_count += 1
                return 20
            # 4. Retornar 's' para guardar
            return ord('s')

        mock_waitkey.side_effect = fake_waitkey
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)
        
        final_corners = ca.edit_corners(frame, self.corners, self.court_size, self.ppm, half=False)
        self.assertIsNotNone(final_corners)
        # La esquina 0 debe haberse movido a (150, 150)
        np.testing.assert_array_almost_equal(final_corners[0], np.array([150.0, 150.0]))
        # Las demás deben seguir igual
        np.testing.assert_array_almost_equal(final_corners[1:], self.corners[1:])

    @patch("cv2.namedWindow")
    @patch("cv2.setMouseCallback")
    @patch("cv2.imshow")
    @patch("cv2.destroyWindow")
    @patch("cv2.waitKey")
    def test_edit_corners_cancel(self, mock_waitkey, mock_destroy, mock_imshow, mock_set_callback, mock_named_win):
        """edit_corners retorna None si el usuario cancela con 'q'."""
        mock_waitkey.return_value = ord('q')
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)
        
        final_corners = ca.edit_corners(frame, self.corners, self.court_size, self.ppm, half=False)
        self.assertIsNone(final_corners)

    @patch("cv2.namedWindow")
    @patch("cv2.setMouseCallback")
    @patch("cv2.imshow")
    @patch("cv2.destroyWindow")
    @patch("cv2.waitKey")
    def test_edit_corners_reset(self, mock_waitkey, mock_destroy, mock_imshow, mock_set_callback, mock_named_win):
        """edit_corners restablece a la semilla original al presionar 'r'."""
        mouse_cb = None
        def save_callback(win_name, cb):
            nonlocal mouse_cb
            mouse_cb = cb
        mock_set_callback.side_effect = save_callback

        call_count = 0
        def fake_waitkey(delay):
            nonlocal call_count, mouse_cb
            if mouse_cb is not None and call_count == 0:
                # Arrastrar esquina 0 a (300, 300)
                mouse_cb(cv2.EVENT_LBUTTONDOWN, 100, 100, None, None)
                mouse_cb(cv2.EVENT_MOUSEMOVE, 300, 300, None, None)
                mouse_cb(cv2.EVENT_LBUTTONUP, 300, 300, None, None)
                call_count += 1
                return ord('r')  # Presionar reset
            return ord('s')      # Guardar

        mock_waitkey.side_effect = fake_waitkey
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)

        final_corners = ca.edit_corners(frame, self.corners, self.court_size, self.ppm, half=False)
        self.assertIsNotNone(final_corners)
        # Deben ser idénticos a los iniciales debido al reset
        np.testing.assert_array_almost_equal(final_corners, self.corners)

    # Parchear DONDE se usan (calibrate_assisted los importó con `from ...
    # import`, así que tiene su propia referencia; patchear court_segmentation.*
    # no afectaría a la ya importada).
    @patch("calibrate_assisted.court_mask_from_result")
    @patch("calibrate_assisted.mask_quality")
    def test_seg_corners(self, mock_mask_quality, mock_court_mask):
        """_seg_corners retorna esquinas a partir de la predicción de YOLO."""
        mock_model = MagicMock()
        mock_res = MagicMock()
        mock_model.predict.return_value = [mock_res]
        
        mock_court_mask.return_value = np.zeros((100, 100), dtype=np.uint8)
        mock_mask_quality.return_value = (0.9, self.corners)
        
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)
        corners = ca._seg_corners(frame, mock_model, conf=0.25)
        np.testing.assert_array_equal(corners, self.corners)

    @patch("cv2.VideoCapture")
    def test_pick_frame_and_corners_no_model(self, mock_video_capture_class):
        """pick_frame_and_corners sin modelo retorna el primer frame y esquinas None."""
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, np.zeros((800, 1000, 3), dtype=np.uint8))
        mock_video_capture_class.return_value = mock_cap

        frame, corners = ca.pick_frame_and_corners("video.mp4", seg_model_path=None, conf=0.25, frame_idx=0, n_sample=1)
        self.assertIsNotNone(frame)
        self.assertIsNone(corners)

    @patch("cv2.VideoCapture")
    def test_pick_frame_and_corners_invalid_video_raises_exit(self, mock_video_capture_class):
        """pick_frame_and_corners con video no legible termina con SystemExit."""
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_video_capture_class.return_value = mock_cap
        
        with self.assertRaises(SystemExit):
            ca.pick_frame_and_corners("nonexistent.mp4", None, 0.25, 0, 1)

    def test_save_training_example_happy_path(self):
        """save_training_example guarda la imagen y los metadatos JSON."""
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            lp = ca.save_training_example(
                frame, self.corners, self.corners, self.court_size,
                "partido.mp4", frame_idx=10, half=False, side_view=False,
                labels_dir=tmp_dir, seed_method="seg"
            )
            
            self.assertIsNotNone(lp)
            self.assertTrue(os.path.exists(lp))
            
            # Verificar metadatos JSON
            data = json.loads(Path(lp).read_text())
            self.assertEqual(data["video"], "partido.mp4")
            self.assertEqual(data["frame_idx"], 10)
            self.assertFalse(data["half_court"])
            self.assertEqual(data["seed_method"], "seg")
            self.assertEqual(len(data["corners_true"]), 4)

    @patch("calibrate_assisted.Path.mkdir", side_effect=OSError("permiso denegado"))
    def test_save_training_example_mkdir_failure_returns_none(self, _mock_mkdir):
        """save_training_example maneja el OSError al crear la carpeta y retorna
        None. Mockeamos mkdir (en vez de una ruta 'imposible', que en Windows sí
        es creable) para probar el manejo de error de forma portable."""
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)
        lp = ca.save_training_example(
            frame, self.corners, self.corners, self.court_size,
            "partido.mp4", frame_idx=0, half=False, side_view=False,
            labels_dir="data/court_labels"
        )
        self.assertIsNone(lp)


if __name__ == "__main__":
    unittest.main()
