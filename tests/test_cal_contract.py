"""Contrato cal.json: lo que escriben los generadores vs lo que clara.py lee.

Blindan:
  1. clara.validate_calibration — claves requeridas con error claro (no
     KeyError críptico) y sanity de formas.
  2. Que los generadores emitan pixel_corners a nivel raíz (activa el filtro
     del balón EN PÍXELES; sin la clave clara cae al filtro por proyección y
     pierde la mayoría de detecciones aéreas).
  3. Convención canónica compartida (lejana → y=0, cercana → y=court_h).
  4. Que los cal.json de ejemplo del repo pasen el contrato completo.

Importa clara.py (stack pesado: cv2/ultralytics). Correr:
    pytest tests/test_cal_contract.py
"""
import inspect
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import clara                      # noqa: E402
import setup_calibration as sc    # noqa: E402
import court_segmentation as cseg  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CLICKS = [(100, 600), (700, 620), (640, 200), (180, 190)]
FRAME_SHAPE = (720, 1280, 3)


def _cal_ok():
    return sc.build_cal(CLICKS, "v.mp4", FRAME_SHAPE)


class TestValidateCalibration(unittest.TestCase):
    def test_cal_completa_pasa(self):
        clara.validate_calibration(_cal_ok(), source="test")

    def test_clave_faltante_da_error_claro(self):
        for missing in ("homography_matrix", "court_size_m",
                        "pixels_per_meter"):
            cal = _cal_ok()
            del cal[missing]
            with self.assertRaises(RuntimeError) as cm:
                clara.validate_calibration(cal, source="test")
            self.assertIn(missing, str(cm.exception),
                          "el error debe NOMBRAR la clave faltante")

    def test_homografia_no_3x3_da_error(self):
        cal = _cal_ok()
        cal["homography_matrix"] = [[1, 0], [0, 1]]
        with self.assertRaises(RuntimeError):
            clara.validate_calibration(cal)

    def test_homografia_con_nan_da_error(self):
        # NaN/Inf pasan el chequeo de forma pero envenenan TODAS las
        # proyecciones en silencio (la corrida sale "vacía" sin explicación).
        for malo in (float("nan"), float("inf")):
            cal = _cal_ok()
            cal["homography_matrix"][1][1] = malo
            with self.assertRaises(RuntimeError) as cm:
                clara.validate_calibration(cal)
            self.assertIn("finito", str(cm.exception))

    def test_ppm_invalido_da_error(self):
        cal = _cal_ok()
        cal["pixels_per_meter"] = 0
        with self.assertRaises(RuntimeError):
            clara.validate_calibration(cal)

    def test_court_size_invalido_da_error(self):
        cal = _cal_ok()
        cal["court_size_m"] = [9]
        with self.assertRaises(RuntimeError):
            clara.validate_calibration(cal)


class TestPixelCornersContract(unittest.TestCase):
    """pixel_corners a nivel raíz => ball_valid_region devuelve polígono."""

    def test_setup_calibration_activa_filtro_pixel(self):
        cal = _cal_ok()
        region = clara.ball_valid_region(cal, FRAME_SHAPE[0], FRAME_SHAPE[1])
        self.assertIsNotNone(region)
        self.assertEqual(len(region), 4)

    def test_balon_alto_sobre_cancha_baja(self):
        # smoke_20261010, cuadro 1908. El antiguo corte en y=362 perdía el balón.
        cal = {"pixel_corners": [[1311, 686], [1930, 721], [868, 1063], [181, 834]]}
        region = clara.ball_valid_region(cal, 1080, 1920)
        self.assertIsNotNone(region)
        self.assertTrue(clara.point_in_polygon(983.7, 48.6, region))
        self.assertTrue(clara.point_in_polygon(984, 0, region))
        self.assertFalse(clara.point_in_polygon(984, -1, region))

    def test_region_balon_conserva_margenes_laterales_e_inferior(self):
        cal = {"pixel_corners": [[300, 320], [700, 320], [800, 450], [200, 450]]}
        region = clara.ball_valid_region(cal, 500, 1000)
        # El margen del 3 % permite 30 px a cada lado y 15 px por debajo.
        for x, y in [(170, 10), (830, 10), (500, 465)]:
            self.assertTrue(clara.point_in_polygon(x, y, region))
        for x, y in [(169, 10), (831, 10), (500, 466)]:
            self.assertFalse(clara.point_in_polygon(x, y, region))

    def test_backends_auto_emiten_pixel_corners(self):
        """Candado de código: el cal de seg/keypoints DEBE emitir pixel_corners,
        directo o vía build_calibration_core (el SoT que lo emite).

        (auto_calibrate necesita un modelo YOLO real para ejecutarse, así que
        aquí se inspecciona la fuente — si alguien quita la emisión de
        pixel_corners, este test lo delata.)
        """
        import court_keypoints as ckp
        import court_constants as cc
        for fn in (cseg.auto_calibrate_seg, ckp.auto_calibrate):
            src = inspect.getsource(fn)
            self.assertTrue(
                '"pixel_corners"' in src or "build_calibration_core" in src,
                f"{fn.__name__} ya no emite pixel_corners")
        # El SoT compartido SÍ emite la clave (garantía de comportamiento).
        core = cc.build_calibration_core(
            [[300, 200], [500, 200], [640, 460], [160, 460]],
            (720, 1280), 40, court_size="full")
        self.assertIsNotNone(core)
        self.assertIn("pixel_corners", core)
        self.assertEqual(len(core["pixel_corners"]), 4)

    def test_cal_sin_pixel_corners_cae_a_none(self):
        cal = _cal_ok()
        del cal["pixel_corners"]
        self.assertIsNone(
            clara.ball_valid_region(cal, FRAME_SHAPE[0], FRAME_SHAPE[1]))


class TestConvencionCanonica(unittest.TestCase):
    def test_homography_from_corners_es_canonica(self):
        """court_segmentation: TL,TR,BR,BL → (0,0),(9,0),(9,18),(0,18)."""
        corners = np.float32([(180, 190), (640, 200), (700, 620), (100, 600)])
        H = np.array(cseg.homography_from_corners(corners, ppm=40),
                     dtype=np.float32)
        pts = corners.reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(pts, H).reshape(-1, 2) / 40.0
        expected = [(0, 0), (9, 0), (9, 18), (0, 18)]
        for (x, y), (mx, my) in zip(out, expected):
            self.assertAlmostEqual(float(x), mx, delta=0.02)
            self.assertAlmostEqual(float(y), my, delta=0.02)

    def test_setup_calibration_coincide_con_seg(self):
        """La MISMA esquina física da las MISMAS coords con ambos escritores."""
        cal = _cal_ok()
        Hs = np.array(cal["homography_matrix"], dtype=np.float32)
        # lejana_izq con setup_calibration:
        p = cv2.perspectiveTransform(
            np.array([[CLICKS[3]]], dtype=np.float32), Hs)[0][0] / 40.0
        self.assertAlmostEqual(float(p[0]), 0.0, delta=0.02)
        self.assertAlmostEqual(float(p[1]), 0.0, delta=0.02)


class TestEjemplosDelRepo(unittest.TestCase):
    def test_cal_examples_validan_y_activan_filtro_pixel(self):
        examples = sorted((ROOT / "calibration").glob("example_*.json"))
        self.assertTrue(examples, "no se encontraron cal de ejemplo")
        for f in examples:
            cal = json.loads(f.read_text(encoding="utf-8"))
            clara.validate_calibration(cal, source=f.name)
            h, w = cal.get("frame_shape", [720, 1280])
            self.assertIsNotNone(
                clara.ball_valid_region(cal, h, w),
                f"{f.name} debería traer pixel_corners utilizables")


if __name__ == "__main__":
    unittest.main()
