"""Candados de geometría de setup_calibration.build_cal.

Blindan el bug histórico de la homografía TRANSPUESTA: el dst viejo de cancha
completa mapeaba la baseline de 9 m sobre el eje de 18 m (cancha rotada 90°),
y el de media cancha invertía cercana/lejana respecto a su propio comentario,
dejando net_y apuntando al borde equivocado.

Solo dependen de cv2 + numpy. Correr:
    pytest tests/test_setup_calibration.py
"""
import os
import sys
import unittest

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import setup_calibration as sc  # noqa: E402

# Clics en el orden de CORNER_NAMES: cercana_izq, cercana_der, lejana_der,
# lejana_izq — un trapecio plausible de cámara detrás de la línea de fondo.
CLICKS = [(100, 600), (700, 620), (640, 200), (180, 190)]
FRAME_SHAPE = (720, 1280, 3)


def to_meters(cal, pt):
    """Proyecta un punto de imagen por la H del cal → metros de cancha."""
    H = np.array(cal["homography_matrix"], dtype=np.float64)
    p = np.array([[pt]], dtype=np.float32)
    out = cv2.perspectiveTransform(p, H.astype(np.float32))[0][0]
    return out / cal["pixels_per_meter"]


class TestBuildCalFullCourt(unittest.TestCase):
    def test_mapeo_canonico_de_las_4_esquinas(self):
        cal = sc.build_cal(CLICKS, "v.mp4", FRAME_SHAPE)
        # Convención canónica: lejana → y=0, cercana → y=18.
        expected = {0: (0.0, 18.0),   # cercana_izq
                    1: (9.0, 18.0),   # cercana_der
                    2: (9.0, 0.0),    # lejana_der
                    3: (0.0, 0.0)}    # lejana_izq
        for i, (mx, my) in expected.items():
            x, y = to_meters(cal, CLICKS[i])
            self.assertAlmostEqual(x, mx, delta=0.02,
                                   msg=f"esquina {sc.CORNER_NAMES[i]} (x)")
            self.assertAlmostEqual(y, my, delta=0.02,
                                   msg=f"esquina {sc.CORNER_NAMES[i]} (y)")

    def test_no_transpuesta(self):
        """La baseline cercana mide 9 m y la banda 18 m (el bug las cruzaba)."""
        cal = sc.build_cal(CLICKS, "v.mp4", FRAME_SHAPE)
        p_ci = np.array(to_meters(cal, CLICKS[0]))   # cercana_izq
        p_cd = np.array(to_meters(cal, CLICKS[1]))   # cercana_der
        p_li = np.array(to_meters(cal, CLICKS[3]))   # lejana_izq
        self.assertAlmostEqual(float(np.hypot(*(p_cd - p_ci))), 9.0, delta=0.05,
                               msg="baseline cercana debe medir 9 m")
        self.assertAlmostEqual(float(np.hypot(*(p_ci - p_li))), 18.0, delta=0.05,
                               msg="banda lateral debe medir 18 m")

    def test_metadatos(self):
        cal = sc.build_cal(CLICKS, "ruta/v.mp4", FRAME_SHAPE)
        self.assertEqual(cal["court_size_m"], [9, 18])
        self.assertEqual(cal["net_y"], 9.0)           # red al medio
        self.assertFalse(cal["half_court"])
        self.assertEqual(cal["video_reference"], "v.mp4")
        self.assertEqual(cal["frame_shape"], [720, 1280])
        self.assertEqual(len(cal["pixel_corners"]), 4)


class TestBuildCalHalfCourt(unittest.TestCase):
    def test_net_far_es_y0(self):
        cal = sc.build_cal(CLICKS, "v.mp4", FRAME_SHAPE,
                           half_court=True, net_side="far")
        self.assertEqual(cal["net_y"], 0.0)
        # Y la lejana (donde está la red) de verdad proyecta a y=0.
        _, y = to_meters(cal, CLICKS[3])
        self.assertAlmostEqual(y, 0.0, delta=0.02)
        _, y = to_meters(cal, CLICKS[0])
        self.assertAlmostEqual(y, 9.0, delta=0.02)

    def test_net_near_es_court_h(self):
        cal = sc.build_cal(CLICKS, "v.mp4", FRAME_SHAPE,
                           half_court=True, net_side="near")
        self.assertEqual(cal["net_y"], 9.0)
        self.assertEqual(cal["court_size_m"], [9, 9])


if __name__ == "__main__":
    unittest.main()
