"""Tests del detector de esquinas por CONSENSO (court_detector.py).

Sin SAM, sin red, sin pesos: la etapa de líneas y el score se prueban sobre
una cancha SINTÉTICA en perspectiva (líneas blancas sobre piso oscuro), y el
consenso/juez con candidatos inyectados (juez_fn fake). Correr:
    python -m unittest tests.test_court_detector
"""
import os
import sys
import unittest

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import court_detector as cd  # noqa: E402

W, H = 1280, 720
# Cancha sintética en perspectiva [TL, TR, BR, BL] (fondo arriba, cerca abajo)
TRUE_CORNERS = np.array([[420, 180], [860, 180], [1100, 620], [180, 620]],
                        np.float32)


def frame_sintetico(grosor=4):
    """Gimnasio sintético: piso gris, cancha de líneas blancas EN PERSPECTIVA
    con línea central y de ataque (las interiores NO deben confundir a la
    etapa de líneas, que usa las EXTREMAS de cada orientación)."""
    img = np.full((H, W, 3), 70, np.uint8)
    img += np.random.default_rng(7).integers(
        0, 12, (H, W, 3), dtype=np.uint8)          # textura de madera pobre
    c = TRUE_CORNERS.astype(int)
    cv2.polylines(img, [c.reshape(-1, 1, 2)], True, (255, 255, 255), grosor)
    # homografía verdad → líneas interiores (central y ataque) bien puestas
    canon = (cd.CANONICAL_CORNERS).astype(np.float32)
    H_c2i = cv2.getPerspectiveTransform(canon, TRUE_CORNERS)

    def to_img(pts_m):
        p = np.array(pts_m, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, H_c2i).reshape(-1, 2).astype(int)

    cy = cd.COURT_L / 2.0
    for y in (cy, cy - 3.0, cy + 3.0):
        a, b = to_img([[0, y], [cd.COURT_W, y]])
        cv2.line(img, tuple(a), tuple(b), (255, 255, 255), grosor - 1)
    return img


class TestEtapaLineas(unittest.TestCase):
    def test_recupera_las_esquinas_sinteticas(self):
        corners, diag = cd.etapa_lineas(frame_sintetico())
        self.assertIsNotNone(corners, f"diag={diag}")
        got = cd._reordenar_por_posicion(corners)
        want = cd._reordenar_por_posicion(TRUE_CORNERS)
        err = float(np.mean(np.linalg.norm(got - want, axis=1)))
        self.assertLess(err, 25.0, f"error medio {err:.1f}px (diag={diag})")

    def test_sin_lineas_devuelve_none_con_diag(self):
        liso = np.full((H, W, 3), 70, np.uint8)
        corners, diag = cd.etapa_lineas(liso)
        self.assertIsNone(corners)
        self.assertIn("error", diag)

    def test_quad_angosto_tipo_red_se_rechaza(self):
        """Fallo medido en vivo: la RED (banda blanca vertical) producía un
        quad angosto que pasaba el área mínima. El gate de extensión lo mata."""
        img = np.full((H, W, 3), 70, np.uint8)
        # "red": quad angosto y alto en el centro (ancho ~250px << 45% de W)
        red = np.array([[520, 30], [760, 35], [700, 640], [560, 635]], int)
        cv2.polylines(img, [red.reshape(-1, 1, 2)], True, (255, 255, 255), 4)
        corners, diag = cd.etapa_lineas(img)
        self.assertIsNone(corners, f"no debió aceptar el quad de la red: {diag}")
        self.assertIn("error", diag)


class TestScore(unittest.TestCase):
    def test_esquinas_correctas_puntuan_alto(self):
        s = cd.score_esquinas(frame_sintetico(), TRUE_CORNERS)
        self.assertGreater(s, 0.6, f"score={s}")

    def test_esquinas_malas_puntuan_bajo(self):
        malas = np.array([[10, 10], [W - 10, 10], [W - 10, H - 10],
                          [10, H - 10]], np.float32)   # frame entero
        s_mal = cd.score_esquinas(frame_sintetico(), malas)
        s_bien = cd.score_esquinas(frame_sintetico(), TRUE_CORNERS)
        self.assertLess(s_mal, s_bien)

    def test_degeneradas_dan_menos_uno(self):
        colineales = np.array([[0, 0], [100, 0], [200, 0], [300, 0]],
                              np.float32)
        self.assertEqual(cd.score_esquinas(frame_sintetico(), colineales), -1.0)

    def test_score_atenua_quads_chicos(self):
        """Consciente de escala: un quad chico en zona densa de bordes no debe
        ganarle a la cancha real por concentración espuria de alineación."""
        frame = frame_sintetico()
        chico = np.array([[600, 300], [720, 300], [730, 420], [590, 420]],
                         np.float32)   # ~1.5% del frame, sobre la zona central
        s_chico = cd.score_esquinas(frame, chico)
        s_real = cd.score_esquinas(frame, TRUE_CORNERS)
        self.assertLess(s_chico, 0.45, "el factor de área debe atenuarlo")
        self.assertGreater(s_real, s_chico)


class TestConsenso(unittest.TestCase):
    A = TRUE_CORNERS
    B_CERCA = TRUE_CORNERS + 8.0      # acuerdo (~8px << 4% de 1280)
    B_LEJOS = TRUE_CORNERS + np.array([200.0, 0.0], np.float32)

    def test_acuerdo_promedia(self):
        final, fuente, diag = cd.consensuar(self.A, self.B_CERCA, 0.8, 0.6, W)
        self.assertEqual(fuente, "acuerdo")
        # promedio ponderado queda ENTRE ambos candidatos
        a = cd._reordenar_por_posicion(self.A)
        self.assertLess(float(np.abs(final - a).max()), 8.0)
        self.assertIn("acuerdo_px", diag)

    def test_desacuerdo_sin_juez_gana_el_score(self):
        final, fuente, _ = cd.consensuar(self.A, self.B_LEJOS, 0.3, 0.9, W)
        self.assertEqual(fuente, "score->lineas")
        b = cd._reordenar_por_posicion(self.B_LEJOS)
        self.assertTrue(np.allclose(final, b))

    def test_desacuerdo_con_juez_gana_el_juez(self):
        llamado = {"n": 0}

        def juez_fake():
            llamado["n"] += 1
            return {"ganador": "A", "confianza": 0.9, "razon": "test"}

        final, fuente, diag = cd.consensuar(self.A, self.B_LEJOS, 0.3, 0.9, W,
                                            juez_fn=juez_fake)
        self.assertEqual(fuente, "juez->sam3")
        self.assertEqual(llamado["n"], 1)
        self.assertEqual(diag["juez"]["ganador"], "A")

    def test_acuerdo_no_gasta_juez(self):
        llamado = {"n": 0}

        def juez_fake():
            llamado["n"] += 1
            return {"ganador": "B", "confianza": 1.0, "razon": ""}

        _, fuente, _ = cd.consensuar(self.A, self.B_CERCA, 0.8, 0.6, W,
                                     juez_fn=juez_fake)
        self.assertEqual(fuente, "acuerdo")
        self.assertEqual(llamado["n"], 0, "con acuerdo NO se llama al VLM")

    def test_juez_ninguno_falla_claro(self):
        """Si el juez ve que NINGUN candidato es la cancha, el consenso
        devuelve None en vez de elegir 'el menos malo'."""
        def juez_fake():
            return {"ganador": "ninguno", "confianza": 0.9,
                    "razon": "uno es el piso entero y el otro la red"}

        final, fuente, diag = cd.consensuar(self.A, self.B_LEJOS, 0.3, 0.9, W,
                                            juez_fn=juez_fake)
        self.assertIsNone(final)
        self.assertEqual(fuente, "juez->ninguno")
        self.assertEqual(diag["juez"]["ganador"], "ninguno")

    def test_un_solo_candidato_pasa_directo(self):
        final, fuente, _ = cd.consensuar(self.A, None, 0.7, -1, W)
        self.assertEqual(fuente, "sam3")
        final, fuente, _ = cd.consensuar(None, self.B_LEJOS, -1, 0.7, W)
        self.assertEqual(fuente, "lineas")
        final, fuente, _ = cd.consensuar(None, None, -1, -1, W)
        self.assertIsNone(final)
        self.assertEqual(fuente, "ninguna")


class TestEvidenciaJuez(unittest.TestCase):
    def test_overlay_semilla_pinta_la_mascara(self):
        frame = frame_sintetico()
        mask = np.zeros((H, W), np.uint8)
        mask[200:600, 300:1000] = 255
        out = cd._overlay_semilla(frame, mask)
        self.assertEqual(out.shape, frame.shape)
        # dentro de la máscara el frame cambió (tinte amarillo); fuera, no
        self.assertFalse(np.array_equal(out[400, 650], frame[400, 650]))
        self.assertTrue(np.array_equal(out[50, 50], frame[50, 50]))

    def test_prompt_describe_las_tres_imagenes(self):
        self.assertIn("Imagen 1", cd.JUEZ_PROMPT)
        self.assertIn("SEMILLA", cd.JUEZ_PROMPT)
        self.assertIn("Imagen 3", cd.JUEZ_PROMPT)
        self.assertIn("ninguno", cd.JUEZ_PROMPT)


class TestParseVeredicto(unittest.TestCase):
    def test_json_limpio(self):
        v = cd._parse_veredicto('{"ganador":"B","confianza":0.8,"razon":"x"}')
        self.assertEqual(v["ganador"], "B")

    def test_con_fences_y_texto(self):
        raw = 'Claro: ```json\n{"ganador": "A", "confianza": 0.7, ' \
              '"razon": "sigue las lineas"}\n``` listo'
        v = cd._parse_veredicto(raw)
        self.assertEqual(v["ganador"], "A")
        self.assertAlmostEqual(v["confianza"], 0.7)

    def test_basura_devuelve_none(self):
        self.assertIsNone(cd._parse_veredicto("no hay json aqui"))
        self.assertIsNone(cd._parse_veredicto('{"ganador":"C"}'))
        self.assertIsNone(cd._parse_veredicto(""))


class TestContratoCal(unittest.TestCase):
    def test_cal_del_consenso_cumple_el_contrato_de_clara(self):
        import clara
        ordered = cd._reordenar_por_posicion(TRUE_CORNERS)
        canon_px = (cd.CANONICAL_CORNERS * 40).astype(np.float32)
        cal = {
            "video_reference": "v.mp4", "frame_shape": [H, W],
            "court_size_m": [float(cd.COURT_W), float(cd.COURT_L)],
            "pixels_per_meter": 40,
            "homography_matrix": cv2.getPerspectiveTransform(
                ordered, canon_px).tolist(),
            "half_court": False, "net_y": float(cd.COURT_L) / 2.0,
            "pixel_corners": ordered.astype(int).tolist(),
        }
        clara.validate_calibration(cal, source="consenso-test")
        self.assertIsNotNone(clara.ball_valid_region(cal, H, W))


if __name__ == "__main__":
    unittest.main()
