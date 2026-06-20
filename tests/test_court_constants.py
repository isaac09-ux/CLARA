"""Tests del SoT de geometría de producción + gate geométrico (court_constants).

Cubre el código NUEVO crítico: canonical_corners, to_clara_corners,
measure_reprojection_error (incl. A3: subconjunto de rotaciones), validate_geometry
(invertibilidad, size<->half, net_y, reproyección), build_calibration_core
(detección de tamaño + consistencia) y resolve_axes (precedencia de categorías).
"""
import os
import sys
import unittest

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import court_constants as cc


def _consistent_cal(court_l=18.0, ppm=40.0, half=False):
    """Cal internamente consistente: H ajustada a sus esquinas + tamaño."""
    pc = np.array([[300, 200], [500, 200], [640, 460], [160, 460]],
                  dtype=np.float64)            # [TL,TR,BR,BL]
    canon_px = (cc.canonical_corners(court_l) * ppm).astype(np.float32)
    H = cv2.getPerspectiveTransform(pc.astype(np.float32), canon_px)
    return {
        "homography_matrix": H.tolist(),
        "court_size_m": [9, court_l],
        "pixels_per_meter": ppm,
        "pixel_corners": pc.tolist(),
        "half_court": half,
        "net_y": (0.0 if half else court_l / 2.0),
    }


class TestCanonicalCorners(unittest.TestCase):
    def test_full_order_and_values(self):
        c = cc.canonical_corners(18.0)
        self.assertEqual(c.shape, (4, 2))
        np.testing.assert_allclose(c, [[0, 0], [9, 0], [9, 18], [0, 18]])

    def test_half(self):
        np.testing.assert_allclose(cc.canonical_corners(9.0),
                                   [[0, 0], [9, 0], [9, 9], [0, 9]])

    def test_to_clara_corners_normaliza_barajado(self):
        pc = np.array([[300, 200], [500, 200], [640, 460], [160, 460]],
                      dtype=np.float64)
        shuffled = pc[[2, 0, 3, 1]]
        np.testing.assert_allclose(cc.to_clara_corners(shuffled), pc)


class TestReprojection(unittest.TestCase):
    def test_cero_si_consistente(self):
        cal = _consistent_cal()
        err = cc.measure_reprojection_error(
            cal["homography_matrix"], cal["pixel_corners"],
            cal["court_size_m"], cal["pixels_per_meter"])
        self.assertLess(err, 0.5)

    def test_grande_con_tamano_equivocado(self):
        cal = _consistent_cal(court_l=18.0)
        err = cc.measure_reprojection_error(
            cal["homography_matrix"], cal["pixel_corners"],
            [9, 9], cal["pixels_per_meter"])   # dice 9 pero H es de 18
        self.assertGreater(err, 50)

    def test_a3_rotacion_equivocada_da_error_alto(self):
        """A3: forzar k=1 (orientación rotada 90°) debe dar error alto — base del
        tiebreaker de la red en media cancha (el cuadrado no se desambigua solo)."""
        cal = _consistent_cal()
        err_k0 = cc.measure_reprojection_error(
            cal["homography_matrix"], cal["pixel_corners"],
            cal["court_size_m"], cal["pixels_per_meter"], allowed_ks=[0])
        err_k1 = cc.measure_reprojection_error(
            cal["homography_matrix"], cal["pixel_corners"],
            cal["court_size_m"], cal["pixels_per_meter"], allowed_ks=[1])
        self.assertLess(err_k0, 0.5)
        self.assertGreater(err_k1, 50)

    def test_inf_si_singular(self):
        err = cc.measure_reprojection_error(
            [[1, 0, 0], [2, 0, 0], [0, 0, 1]],
            [[0, 0], [1, 0], [1, 1], [0, 1]], [9, 18], 40)
        self.assertFalse(np.isfinite(err))


class TestValidateGeometry(unittest.TestCase):
    def test_acepta_cal_limpia(self):
        ok, reason, m = cc.validate_geometry(_consistent_cal())
        self.assertTrue(ok, reason)
        self.assertLess(m["reprojection_error_px"], 0.5)

    def test_rechaza_singular(self):
        cal = _consistent_cal()
        cal["homography_matrix"] = [[1, 0, 0], [2, 0, 0], [0, 0, 1]]
        ok, reason, _ = cc.validate_geometry(cal)
        self.assertFalse(ok)
        self.assertIn("singular", reason.lower())

    def test_rechaza_size_half_inconsistente(self):
        cal = _consistent_cal(court_l=18.0, half=False)
        cal["half_court"] = True            # dice media pero court_size es 18
        ok, reason, _ = cc.validate_geometry(cal)
        self.assertFalse(ok)
        self.assertIn("half_court", reason)

    def test_rechaza_net_y_fuera_de_rango(self):
        cal = _consistent_cal()
        cal["net_y"] = 99.0
        ok, reason, _ = cc.validate_geometry(cal)
        self.assertFalse(ok)
        self.assertIn("net_y", reason)

    def test_reproyeccion_sobre_umbral_falla(self):
        cal = _consistent_cal()
        cal["court_size_m"] = [9, 9]         # inconsistente con la H de 18
        ok, reason, _ = cc.validate_geometry(cal, max_reproj_px=10.0)
        self.assertFalse(ok)


class TestBuildCalibrationCore(unittest.TestCase):
    def test_emite_todas_las_claves(self):
        pc = [[300, 200], [500, 200], [640, 460], [160, 460]]
        core = cc.build_calibration_core(pc, (720, 1280), 40,
                                         court_size="full")
        for k in ("court_size_m", "pixels_per_meter", "pixel_corners",
                  "homography_matrix", "half_court", "net_y",
                  "reprojection_error_px"):
            self.assertIn(k, core)
        self.assertEqual(len(core["pixel_corners"]), 4)
        self.assertLess(core["reprojection_error_px"], 0.5)

    def test_force_half_vs_full(self):
        pc = [[300, 200], [500, 200], [640, 460], [160, 460]]
        full = cc.build_calibration_core(pc, (720, 1280), 40, court_size="full")
        half = cc.build_calibration_core(pc, (720, 1280), 40, court_size="half")
        self.assertEqual(full["court_size_m"], [9.0, 18.0])
        self.assertFalse(full["half_court"])
        self.assertEqual(half["court_size_m"], [9.0, 9.0])
        self.assertTrue(half["half_court"])

    def test_none_si_degenerado(self):
        # 4 puntos colineales -> homografía singular
        self.assertIsNone(cc.build_calibration_core(
            [[0, 0], [1, 1], [2, 2], [3, 3]], (720, 1280), 40, court_size="full"))


class TestResolveAxes(unittest.TestCase):
    def test_default(self):
        pps, cs, sif, cat = cc.resolve_axes()
        self.assertEqual((pps, cs, sif, cat), (6, "auto", 2, None))

    def test_categoria(self):
        self.assertEqual(cc.resolve_axes(category="centellas"),
                         (3, "half", 2, "centellas"))
        self.assertEqual(cc.resolve_axes(category="minis", sides_in_frame=1),
                         (4, "half", 1, "minis"))

    def test_flag_override_categoria(self):
        pps, cs, sif, cat = cc.resolve_axes(
            category="centellas", players_per_side=2, court_size="full")
        self.assertEqual((pps, cs), (2, "full"))   # flags ganan

    def test_categoria_desconocida_falla(self):
        with self.assertRaises(ValueError):
            cc.resolve_axes(category="no-existe")

    def test_expected_tracks_desacoplado(self):
        # expected_tracks = sides * players (la fórmula que usa clara.run)
        pps, _, sif, _ = cc.resolve_axes(category="centellas")        # 3, half, 2
        self.assertEqual(sif * pps, 6)                               # 3v3 ambos lados
        pps, _, sif, _ = cc.resolve_axes(category="centellas", sides_in_frame=1)
        self.assertEqual(sif * pps, 3)                               # scouting: 1 lado


if __name__ == "__main__":
    unittest.main()
