"""Tests para `src/court_motion_calibration.py`."""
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

import court_motion_calibration as cmc
from court_segmentation import CORNER_METERS


class TestCourtMotionCalibration(unittest.TestCase):
    def test_corner_meters(self):
        """Prueba _corner_meters para cancha completa y media cancha."""
        m_full = cmc._corner_meters(9.0, 18.0)
        self.assertEqual(m_full.shape, (4, 2))
        np.testing.assert_array_equal(m_full, np.array([[0, 0], [9, 0], [9, 18], [0, 18]], dtype=np.float32))

        m_half = cmc._corner_meters(9.0, 9.0)
        np.testing.assert_array_equal(m_half, np.array([[0, 0], [9, 0], [9, 9], [0, 9]], dtype=np.float32))

    def test_build_homography_happy_path(self):
        """build_homography debe calcular la homografía correctamente."""
        corners = np.array([[10, 10], [90, 10], [90, 190], [10, 190]], dtype=np.float32)
        H = cmc.build_homography(corners, 9.0, 18.0, ppm=40)
        self.assertIsNotNone(H)
        self.assertEqual(len(H), 3)
        self.assertEqual(len(H[0]), 3)

    def test_build_homography_edge_cases(self):
        """build_homography con entradas vacías, pocas esquinas o inválidas debe retornar None."""
        self.assertIsNone(cmc.build_homography(None, 9.0, 18.0))
        self.assertIsNone(cmc.build_homography(np.array([[1, 1], [2, 2]], dtype=np.float32), 9.0, 18.0))
        
        # Puntos colineares
        colinear = np.array([[10, 10], [20, 10], [30, 10], [40, 10]], dtype=np.float32)
        self.assertIsNone(cmc.build_homography(colinear, 9.0, 18.0))

    def test_resolve_device(self):
        """_resolve_device debe correr sin fallas y retornar un string."""
        device = cmc._resolve_device()
        self.assertIsInstance(device, str)

    @patch("cv2.VideoCapture")
    @patch("ultralytics.YOLO")
    def test_collect_foot_points_happy_path(self, mock_yolo_class, mock_video_capture_class):
        """collect_foot_points debe leer frames del video y extraer bboxes usando YOLO."""
        # Mock VideoCapture
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_COUNT: 100,
            cv2.CAP_PROP_FRAME_WIDTH: 1280,
            cv2.CAP_PROP_FRAME_HEIGHT: 720,
        }.get(prop, 0.0)
        
        # Retorna ok=True y un frame en blanco
        mock_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        mock_cap.read.return_value = (True, mock_frame)
        mock_video_capture_class.return_value = mock_cap

        # Mock YOLO model predict result
        mock_yolo = MagicMock()
        mock_res = MagicMock()
        
        # Simular bboxes para personas: xyxy = [x1, y1, x2, y2]
        # x_mid = (x1+x2)/2, y_foot = y2, height = y2-y1
        boxes = MagicMock()
        boxes.xyxy.cpu().numpy.return_value = np.array([
            [100.0, 200.0, 120.0, 300.0],  # 110.0, 300.0, h=100
            [500.0, 400.0, 530.0, 520.0],  # 515.0, 520.0, h=120
        ], dtype=np.float32)
        mock_res.boxes = boxes
        mock_yolo.predict.return_value = [mock_res]
        mock_yolo_class.return_value = mock_yolo

        points, heights, frame_shape, qc_frame = cmc.collect_foot_points(
            "dummy_video.mp4", person_model="dummy_yolo.pt", n_sample_frames=5, verbose=False
        )

        self.assertEqual(frame_shape, (720, 1280))
        self.assertIsNotNone(qc_frame)
        self.assertEqual(qc_frame.shape, (720, 1280, 3))
        
        # Se llamaron 5 frames, cada uno reportando 2 personas
        self.assertEqual(len(points), 10)
        self.assertEqual(len(heights), 10)
        
        # Verificar un punto
        self.assertAlmostEqual(float(points[0][0]), 110.0)
        self.assertAlmostEqual(float(points[0][1]), 300.0)
        self.assertAlmostEqual(float(heights[0]), 100.0)

    @patch("cv2.VideoCapture")
    def test_collect_foot_points_invalid_video_raises_error(self, mock_video_capture_class):
        """collect_foot_points debe levantar FileNotFoundError si no puede abrir el video."""
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_video_capture_class.return_value = mock_cap

        with self.assertRaises(FileNotFoundError):
            cmc.collect_foot_points("nonexistent.mp4", person_model="dummy_yolo.pt")

    def test_collect_ball_points(self):
        """collect_ball_points debe retornar puntos del balón si detect_balls está disponible.

        OJO: @patch(\"sys.modules\") reemplazaba TODO sys.modules por un
        MagicMock — el `from ball_vballnet import ...` interno nunca veía el
        mock, importaba el módulo REAL, y detect_balls fallaba con el video
        dummy → 0 puntos. patch.dict inyecta el mock donde el import lo busca.
        """
        mock_vballnet = MagicMock()
        mock_vballnet.detect_balls.return_value = [
            {"x": 150.0, "y": 250.0},
            {"x": 600.0, "y": 450.0},
        ]
        self._ctx = patch.dict(sys.modules, {"ball_vballnet": mock_vballnet})
        self._ctx.start()
        self.addCleanup(self._ctx.stop)

        # bbox de pies para filtrar: (xmin, ymin, xmax, ymax)
        bbox = (100.0, 200.0, 700.0, 500.0)
        pts = cmc.collect_ball_points("dummy.mp4", "model.onnx", foot_bbox=bbox, verbose=False)
        
        self.assertEqual(len(pts), 2)
        np.testing.assert_array_almost_equal(pts, np.array([[150.0, 250.0], [600.0, 450.0]], dtype=np.float32))

        # Test filter out balls outside bbox
        bbox_restrictive = (200.0, 200.0, 500.0, 500.0)
        pts_filtered = cmc.collect_ball_points("dummy.mp4", "model.onnx", foot_bbox=bbox_restrictive, verbose=False)
        self.assertEqual(len(pts_filtered), 0)

        # Limpiar
        sys.modules.pop('ball_vballnet', None)

    def test_motion_envelope_mask(self):
        """motion_envelope_mask debe retornar un heatmap suavizado y umbralizado."""
        points = np.array([
            [50, 50], [51, 50], [50, 51], [51, 51],
            [10, 10],  # Outlier aislado
        ], dtype=np.float32)
        
        mask = cmc.motion_envelope_mask(points, (100, 100), percentile=75, sigma=5.0)
        self.assertEqual(mask.shape, (100, 100))
        self.assertEqual(mask.dtype, np.uint8)
        
        # El área alrededor de (50,50) debe estar activa (255)
        self.assertEqual(mask[50, 50], 255)
        # El outlier aislado (10,10) debe haber sido descartado por el percentil 75
        self.assertEqual(mask[10, 10], 0)

    def test_corners_from_points_happy_path(self):
        """corners_from_points debe retornar las 4 esquinas envolventes a partir de puntos de pie."""
        # Generar puntos aleatorios dentro de un trapecio con ruido
        np.random.seed(42)
        quad = np.array([[20, 20], [80, 25], [90, 85], [10, 80]], dtype=np.float32)
        
        # Muestrear puntos dentro del trapecio
        pts = []
        for _ in range(200):
            # Combinación convexa simple
            u, v = np.random.rand(2)
            if u + v > 1.0:
                u, v = 1.0 - u, 1.0 - v
            p = quad[0] + u*(quad[1]-quad[0]) + v*(quad[3]-quad[0])
            pts.append(p)
            
            u, v = np.random.rand(2)
            if u + v > 1.0:
                u, v = 1.0 - u, 1.0 - v
            p = quad[2] + u*(quad[1]-quad[2]) + v*(quad[3]-quad[2])
            pts.append(p)
            
        pts = np.array(pts, dtype=np.float32)
        
        corners = cmc.corners_from_points(pts, (100, 100), trim_pct=5.0)
        self.assertIsNotNone(corners)
        self.assertEqual(len(corners), 4)

    def test_corners_from_points_too_few_returns_none(self):
        """corners_from_points con menos de 8 puntos debe retornar None."""
        self.assertIsNone(cmc.corners_from_points(np.zeros((7, 2)), (100, 100)))

    def test_detect_orientation(self):
        """detect_orientation determina el flip_vertical en base al promedio del alto del bbox."""
        # top: y < Hf/2 (arriba), bot: y >= Hf/2 (abajo)
        # flip = True si promedio(top) > promedio(bot)
        
        # Caso 1: Jugadores más grandes arriba (flip=True)
        points_top_heavy = np.array([
            [100, 100], [200, 100],
            [100, 400], [200, 400]
        ], dtype=np.float32)
        heights_top_heavy = np.array([
            150.0, 160.0,  # grandes arriba
            50.0, 60.0     # chicos abajo
        ], dtype=np.float32)
        self.assertTrue(cmc.detect_orientation(points_top_heavy, heights_top_heavy, (500, 500)))

        # Caso 2: Jugadores más grandes abajo (flip=False)
        heights_bot_heavy = np.array([
            50.0, 60.0,    # chicos arriba
            150.0, 160.0   # grandes abajo
        ], dtype=np.float32)
        self.assertFalse(cmc.detect_orientation(points_top_heavy, heights_bot_heavy, (500, 500)))

        # Caso 3: Menos de 4 puntos (False)
        self.assertFalse(cmc.detect_orientation(points_top_heavy[:3], heights_top_heavy[:3], (500, 500)))

    def test_detect_net_side(self):
        """detect_net_side debe analizar el frame rectificado y reportar el extremo ganador o None."""
        # Si frame es None,cw<2,ch<6 -> None
        self.assertIsNone(cmc.detect_net_side(None, np.eye(3), 9, 9, 40))
        
        # Crear un frame sintético con una línea horizontal marcada
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        # Dibujamos línea de ataque en y = 33 (1/3 de 100px)
        # Para que Sobel la detecte fuerte
        cv2.line(frame, (0, 33), (200, 33), (255, 255, 255), 2)
        
        H = np.eye(3)  # Mapeo directo 1 a 1 para simplificar
        # ppm=1, court_w=200, court_h=100
        # ataque si red en y=0 es y = court_h/3 = 33.3
        # ataque si red en y=court_h es y = court_h*2/3 = 66.6
        # Como dibujamos en y=33, la red debería detectarse en y=0
        net_y = cmc.detect_net_side(frame, H, 200, 100, ppm=1, verbose=False)
        self.assertEqual(net_y, 0.0)

    def test_rectangle_aspect(self):
        """rectangle_aspect debe calcular la focal y el aspecto métrico en cámara oblicua."""
        # Esquinas sintéticas proyectadas con perspectiva de una cancha de 9x18 (aspecto = 2)
        # Usamos esquinas exactas con dos puntos de fuga
        corners = np.array([
            [400.0, 200.0],  # TL
            [880.0, 200.0],  # TR
            [1080.0, 600.0], # BR
            [200.0, 600.0],  # BL
        ], dtype=np.float64)
        
        aspect, reliable = cmc.rectangle_aspect(corners, (720, 1280))
        self.assertTrue(reliable)
        self.assertAlmostEqual(aspect, 2.0, delta=0.25)

        # Caso degenerado o menos de 4 puntos
        aspect_bad, reliable_bad = cmc.rectangle_aspect(corners[:3], (720, 1280))
        self.assertFalse(reliable_bad)

    def test_detect_court_size(self):
        """detect_court_size debe retornar los valores adecuados."""
        # Forzado
        self.assertEqual(cmc.detect_court_size(None, (500, 500), "full", verbose=False), (9.0, 18.0, False))
        self.assertEqual(cmc.detect_court_size(None, (500, 500), "half", verbose=False), (9.0, 9.0, True))

        # Auto - aspect >= 1.5 -> full
        corners_oblique_full = np.array([[400.0, 200.0], [880.0, 200.0], [1080.0, 600.0], [200.0, 600.0]])
        self.assertEqual(cmc.detect_court_size(corners_oblique_full, (720, 1280), "auto", verbose=False), (9.0, 18.0, False))

    @patch("cv2.HoughLinesP")
    @patch("cv2.fitLine")
    def test_refine_corners_to_lines_fallback(self, mock_fit_line, mock_hough):
        """refine_corners_to_lines debe caer al quad original si no hay suficientes líneas."""
        # Hough retorna None
        mock_hough.return_value = None
        corners = np.array([[10, 10], [90, 10], [90, 90], [10, 90]], dtype=np.float32)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        refined = cmc.refine_corners_to_lines(frame, corners, verbose=False)
        np.testing.assert_array_equal(refined, corners)

    @patch("court_motion_calibration.collect_foot_points")
    def test_auto_calibrate_motion_fail_few_points(self, mock_collect):
        """auto_calibrate_motion retorna None si hay muy pocos puntos."""
        mock_collect.return_value = (np.zeros((5, 2)), np.zeros(5), (500, 500), None)
        cal = cmc.auto_calibrate_motion("video.mp4", verbose=False)
        self.assertIsNone(cal)


if __name__ == "__main__":
    unittest.main()
