"""Tests de no-regresion de la logica pura de CLARA.

Sin dependencias extra (stdlib unittest). Corre con:
    .venv\\Scripts\\python.exe -m unittest discover tests

Blindan las formulas que rediseñamos a mano (score de calidad simetrico,
blend de estabilidad, stitch de tracks). Si alguien las toca y cambia el
comportamiento, estos tests truenan.
"""
import sys
import os
import types
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import clara
import clara_report
import ball_trajectory


def mk_track(n, x=1.0, y=1.0):
    """Track sintetico de n samples en una posicion fija."""
    return [{"frame": i * 5, "court_x": x, "court_y": y, "conf": 0.7} for i in range(n)]


class TestQualityScore(unittest.TestCase):
    def test_conteo_exacto_da_tracks_llenos(self):
        # 6 tracks para 6 jugadoras (media cancha) -> tracks 30/30
        tracks = {i: mk_track(100) for i in range(6)}
        zones = {f"A{z}": 50 for z in range(1, 7)}
        total, bd = clara.compute_quality_score(
            tracks, zones, ball_frames=0, rejected={},
            total_samples=200, expected_tracks=6, half_court=True)
        self.assertTrue(bd["tracks"].startswith("30/30"))

    def test_relevos_no_son_sobredeteccion(self):
        tracks = {i: [{"frame": f + 100*(i//6)} for f in range(100)] for i in range(12)}
        _, bd = clara.compute_quality_score(tracks, {}, 0, {}, 200, 6, True)
        self.assertTrue(bd["tracks"].startswith("30/30"))
        # Una detección repetida de la misma trayectoria tampoco suma otra persona.
        tracks[0] *= 2
        _, bd = clara.compute_quality_score(tracks, {}, 0, {}, 200, 6, True)
        self.assertTrue(bd["tracks"].startswith("30/30"))

    def test_sobre_deteccion_tanquea_tracks(self):
        # 48 tracks para 6 jugadoras: el bug viejo daba 30/30. Ahora debe ser bajo.
        tracks = {i: mk_track(30) for i in range(48)}
        zones = {f"A{z}": 50 for z in range(1, 7)}
        total, bd = clara.compute_quality_score(
            tracks, zones, ball_frames=0, rejected={},
            total_samples=650, expected_tracks=6, half_court=True)
        track_pts = int(bd["tracks"].split("/")[0])
        self.assertLessEqual(track_pts, 6,
                             f"sobre-deteccion deberia tanquear tracks, dio {track_pts}")

    def test_sub_deteccion_tambien_penaliza(self):
        # 3 tracks para 6 esperadas -> ratio 3/6 = 0.5 -> 15/30
        tracks = {i: mk_track(100) for i in range(3)}
        total, bd = clara.compute_quality_score(
            tracks, {}, 0, {}, 200, 6, True)
        self.assertEqual(int(bd["tracks"].split("/")[0]), 15)

    def test_estabilidad_es_blend_con_componentes(self):
        tracks = {i: mk_track(100) for i in range(6)}
        total, bd = clara.compute_quality_score(
            tracks, {}, 0, {}, 200, 6, True)
        # 6/6 tracks, top6 duran 100/200=50% -> persist 1.0, consol 1.0 -> 10/10
        self.assertTrue(bd["estabilidad"].startswith("10/10"))
        self.assertIn("persist", bd["estabilidad"])
        self.assertIn("consol", bd["estabilidad"])

    def test_ball_rate_alto_da_20(self):
        tracks = {0: mk_track(50)}
        total, bd = clara.compute_quality_score(
            tracks, {}, ball_frames=100, rejected={},
            total_samples=100, expected_tracks=6, half_court=True)
        self.assertTrue(bd["balon"].startswith("20/20"))

    def test_filtrado_gimnasio_lleno_da_15(self):
        # Tracks limpios en cancha + 10,000 rechazos de escena (público/oclusores)
        # NO deben penalizar `filtrado`.
        tracks = {i: mk_track(100) for i in range(6)}  # kept_dets = 600
        zones = {f"A{z}": 100 for z in range(1, 7)}
        rejected = {
            "fg_outside_roi": 8000,
            "fg_occluder_edge": 1200,
            "fg_occluder_oversized": 800,
        }
        _, bd = clara.compute_quality_score(
            tracks, zones, ball_frames=0, rejected=rejected,
            total_samples=200, expected_tracks=6, half_court=True)
        self.assertTrue(bd["filtrado"].startswith("15/15"), bd["filtrado"])
        self.assertIn("rechazos: 10000", bd["filtrado"])
        self.assertIn("ruido: 0", bd["filtrado"])
        self.assertIn("escena: 10000", bd["filtrado"])

        # Alias históricos de classify_detection también cuentan como escena
        legacy_rej = {"fg_at_edge": 3000, "fg_too_large": 1500, "fg_below_horizon": 500}
        _, bd_leg = clara.compute_quality_score(
            tracks, zones, ball_frames=0, rejected=legacy_rej,
            total_samples=200, expected_tracks=6, half_court=True)
        self.assertTrue(bd_leg["filtrado"].startswith("15/15"), bd_leg["filtrado"])
        self.assertIn("ruido: 0", bd_leg["filtrado"])
        self.assertIn("escena: 5000", bd_leg["filtrado"])

    def test_filtrado_ruido_en_cancha_penaliza_proporcionalmente(self):
        # kept_dets = 1000; ruido = 1000 -> ratio 0.5 -> round(7.5) = 8/15,
        # invariante a 10,000 espectadores filtrados fuera de cancha.
        tracks = {i: mk_track(100) for i in range(10)}
        rej_half = {
            "fg_outside_roi": 10000,
            "ball_physics_outlier": 600,
            "ball_isolated": 400,
        }
        _, bd_half = clara.compute_quality_score(
            tracks, {}, ball_frames=0, rejected=rej_half,
            total_samples=200, expected_tracks=12, half_court=False)
        self.assertEqual(int(bd_half["filtrado"].split("/")[0]), 8)
        self.assertIn("rechazos: 11000", bd_half["filtrado"])
        self.assertIn("ruido: 1000", bd_half["filtrado"])
        self.assertIn("escena: 10000", bd_half["filtrado"])

        # Ruido severo (3x kept_dets, incluyendo claves genéricas de calidad) -> 4/15
        rej_heavy = {"low_conf": 1500, "short_track": 1500}
        _, bd_heavy = clara.compute_quality_score(
            tracks, {}, ball_frames=0, rejected=rej_heavy,
            total_samples=200, expected_tracks=12, half_court=False)
        self.assertEqual(int(bd_heavy["filtrado"].split("/")[0]), 4)
        self.assertLess(
            int(bd_heavy["filtrado"].split("/")[0]),
            int(bd_half["filtrado"].split("/")[0]),
        )

    def test_corrida_vacia_da_cero_en_filtrado_y_zonas(self):
        _, bd = clara.compute_quality_score(
            tracks={}, zones={}, ball_frames=0,
            rejected={"fg_outside_roi": 5000, "ball_isolated": 20},
            total_samples=500, expected_tracks=12, half_court=False)
        self.assertTrue(bd["filtrado"].startswith("0/15"), bd["filtrado"])
        self.assertIn("rechazos: 5020", bd["filtrado"])
        self.assertIn("ruido: 20", bd["filtrado"])
        self.assertIn("escena: 5000", bd["filtrado"])
        self.assertTrue(bd["zonas"].startswith("0/25"), bd["zonas"])

        # Sin tracks ni rechazos (half-court) también da 0/15 y 0/25
        _, bd_zero = clara.compute_quality_score(
            tracks={}, zones={}, ball_frames=0, rejected={},
            total_samples=100, expected_tracks=6, half_court=True)
        self.assertTrue(bd_zero["filtrado"].startswith("0/15"), bd_zero["filtrado"])
        self.assertTrue(bd_zero["zonas"].startswith("0/25"), bd_zero["zonas"])

    def test_zonas_partido_largo_no_satura_con_ruido_espurio(self):
        # 10,000 samples en 2 zonas y solo 4 muestras sueltas en las otras 10:
        # la fórmula vieja (`v > 3`) otorgaba 25/25; ahora debe quedar muy abajo.
        tracks = {i: mk_track(100) for i in range(12)}
        zones_full = {"A1": 5000, "A2": 5000}
        for z in ("A3", "A4", "A5", "A6", "B1", "B2", "B3", "B4", "B5", "B6"):
            zones_full[z] = 4
        _, bd_full = clara.compute_quality_score(
            tracks, zones_full, ball_frames=0, rejected={},
            total_samples=10800, expected_tracks=12, half_court=False)
        zone_pts_full = int(bd_full["zonas"].split("/")[0])
        self.assertLess(zone_pts_full, 10, bd_full["zonas"])
        self.assertEqual(zone_pts_full, 6)  # (2 + 10 * 4/40) / 12 * 25 = 6.25 -> 6
        self.assertIn("2 de 12", bd_full["zonas"])
        self.assertIn("min=40", bd_full["zonas"])

        # Igual en media cancha (2 zonas reales + 4 con ruido espurio)
        zones_half = {"A1": 5000, "A2": 5000, "A3": 4, "A4": 4, "A5": 4, "A6": 4}
        _, bd_half = clara.compute_quality_score(
            tracks, zones_half, ball_frames=0, rejected={},
            total_samples=10800, expected_tracks=6, half_court=True)
        zone_pts_half = int(bd_half["zonas"].split("/")[0])
        self.assertLess(zone_pts_half, 15, bd_half["zonas"])
        self.assertEqual(zone_pts_half, 10)  # (2 + 4 * 4/40) / 6 * 25 = 10.0
        self.assertIn("2 de 6", bd_half["zonas"])
        self.assertIn("min=40", bd_half["zonas"])

    def test_zonas_clip_corto_balanceado_da_25(self):
        tracks = {i: mk_track(10) for i in range(6)}
        zones_full = {f"{side}{z}": 5 for side in ("A", "B") for z in range(1, 7)}
        _, bd_full = clara.compute_quality_score(
            tracks, zones_full, ball_frames=0, rejected={},
            total_samples=60, expected_tracks=12, half_court=False)
        self.assertTrue(bd_full["zonas"].startswith("25/25"), bd_full["zonas"])
        self.assertIn("12 de 12", bd_full["zonas"])
        self.assertIn("min=3", bd_full["zonas"])

        zones_half = {f"A{z}": 5 for z in range(1, 7)}
        _, bd_half = clara.compute_quality_score(
            tracks, zones_half, ball_frames=0, rejected={},
            total_samples=60, expected_tracks=6, half_court=True)
        self.assertTrue(bd_half["zonas"].startswith("25/25"), bd_half["zonas"])
        self.assertIn("6 de 6", bd_half["zonas"])
        self.assertIn("min=3", bd_half["zonas"])

        # Cobertura parcial suave: 2 samples/zona (min=3) da crédito parcial (17/25), no 0/25
        zones_partial = {f"A{z}": 2 for z in range(1, 7)}
        _, bd_part = clara.compute_quality_score(
            tracks, zones_partial, ball_frames=0, rejected={},
            total_samples=30, expected_tracks=6, half_court=True)
        self.assertEqual(int(bd_part["zonas"].split("/")[0]), 17)
        self.assertIn("0 de 6", bd_part["zonas"])

    def test_zonas_half_vs_full_court_y_tope_25(self):
        tracks = {i: mk_track(100) for i in range(6)}
        side_a_only = {f"A{z}": 100 for z in range(1, 7)}

        # Solo lado A: 25/25 en half-court, 12/25 (mitad) en full-court
        _, bd_half = clara.compute_quality_score(
            tracks, side_a_only, ball_frames=0, rejected={},
            total_samples=200, expected_tracks=6, half_court=True)
        self.assertTrue(bd_half["zonas"].startswith("25/25"), bd_half["zonas"])
        self.assertIn("6 de 6", bd_half["zonas"])

        _, bd_full = clara.compute_quality_score(
            tracks, side_a_only, ball_frames=0, rejected={},
            total_samples=200, expected_tracks=12, half_court=False)
        self.assertEqual(int(bd_full["zonas"].split("/")[0]), 12)
        self.assertIn("6 de 12", bd_full["zonas"])

        # Claves desconocidas / fuera de cancha NO pueden inflar cobertura
        polluted_full = dict(side_a_only)
        polluted_full.update({"unknown": 500, "outside": 500, "C1": 500,
                              "C2": 500, "C3": 500, "C4": 500})
        _, bd_polluted = clara.compute_quality_score(
            tracks, polluted_full, ball_frames=0, rejected={},
            total_samples=200, expected_tracks=12, half_court=False)
        self.assertEqual(int(bd_polluted["zonas"].split("/")[0]), 12)
        self.assertIn("6 de 12", bd_polluted["zonas"])

        # Half-court con claves B1..B6 + desconocidas sigue topado en 25/25 (6 de 6)
        both_sides = {f"{side}{z}": 100 for side in ("A", "B") for z in range(1, 7)}
        both_sides["unknown"] = 999
        _, bd_capped = clara.compute_quality_score(
            tracks, both_sides, ball_frames=0, rejected={},
            total_samples=200, expected_tracks=6, half_court=True)
        self.assertTrue(bd_capped["zonas"].startswith("25/25"), bd_capped["zonas"])
        self.assertIn("6 de 6", bd_capped["zonas"])

    def test_presupuesto_total_100_puntos(self):
        tracks = {i: mk_track(100) for i in range(6)}
        zones = {f"A{z}": 100 for z in range(1, 7)}
        total, bd = clara.compute_quality_score(
            tracks, zones, ball_frames=120,
            rejected={"fg_outside_roi": 10000},
            total_samples=200, expected_tracks=6, half_court=True)
        self.assertEqual(total, 100)
        self.assertEqual(
            sum(int(v.split("/")[0]) for v in bd.values()),
            100,
        )


class TestStitch(unittest.TestCase):
    def test_une_fragmentos_secuenciales_cercanos(self):
        raw = {
            1: [{"frame": f, "court_x": 1.0, "court_y": 1.0} for f in (0, 5, 10)],
            2: [{"frame": f, "court_x": 1.2, "court_y": 1.1} for f in (20, 25, 30)],
        }
        out = clara.stitch_tracks(raw, fps=30, max_gap_s=5.0, max_jump_m=6.0)
        self.assertEqual(len(out), 1, "fragmentos contiguos y cercanos deben unirse")

    def test_no_une_si_el_hueco_temporal_es_grande(self):
        raw = {
            1: [{"frame": f, "court_x": 1.0, "court_y": 1.0} for f in (0, 5)],
            2: [{"frame": f, "court_x": 1.0, "court_y": 1.0} for f in (500, 505)],
        }
        out = clara.stitch_tracks(raw, fps=30, max_gap_s=5.0, max_jump_m=6.0)
        self.assertEqual(len(out), 2, "hueco > max_gap no debe unir")

    def test_no_une_si_el_salto_espacial_es_grande(self):
        raw = {
            1: [{"frame": f, "court_x": 1.0, "court_y": 1.0} for f in (0, 5)],
            2: [{"frame": f, "court_x": 50.0, "court_y": 50.0} for f in (10, 15)],
        }
        out = clara.stitch_tracks(raw, fps=30, max_gap_s=5.0, max_jump_m=6.0)
        self.assertEqual(len(out), 2, "salto > max_jump no debe unir")


class TestGeometry(unittest.TestCase):
    def test_is_in_court(self):
        self.assertTrue(clara.is_in_court(4.5, 4.5, 9, 9))
        self.assertFalse(clara.is_in_court(20, 20, 9, 9))
        # margen: justo afuera pero dentro del margen default (0.5)
        self.assertTrue(clara.is_in_court(9.3, 4.5, 9, 9))


class TestROI(unittest.TestCase):
    """ROI de imagen. Con H identidad y ppm=1, metros == píxeles de imagen,
    así que el polígono es la cancha expandida por el margen directamente."""
    IDENT = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    def test_poligono_es_cancha_mas_margen(self):
        poly = clara.court_roi_polygon(self.IDENT, 9, 9, ppm=1, margin_m=2.0)
        xs, ys = poly[:, 0], poly[:, 1]
        self.assertEqual((xs.min(), xs.max()), (-2, 11))
        self.assertEqual((ys.min(), ys.max()), (-2, 11))

    def test_punto_dentro_pasa(self):
        poly = clara.court_roi_polygon(self.IDENT, 9, 9, ppm=1, margin_m=2.0)
        self.assertTrue(clara.point_in_polygon(4.5, 4.5, poly))   # centro
        self.assertTrue(clara.point_in_polygon(10.0, 4.5, poly))  # dentro del margen

    def test_punto_fuera_se_descarta(self):
        poly = clara.court_roi_polygon(self.IDENT, 9, 9, ppm=1, margin_m=2.0)
        self.assertFalse(clara.point_in_polygon(50.0, 50.0, poly))  # tribuna lejana
        self.assertFalse(clara.point_in_polygon(4.5, 30.0, poly))   # fondo lejano

    def test_roi_none_no_filtra(self):
        # ROI desactivado (--no-roi): todo punto pasa
        self.assertTrue(clara.point_in_polygon(999, 999, None))

    def test_homografia_no_invertible_da_none(self):
        singular = [[1, 0, 0], [2, 0, 0], [0, 0, 1]]  # filas dependientes
        self.assertIsNone(
            clara.court_roi_polygon(singular, 9, 9, ppm=1, margin_m=2.0))


class TestRallies(unittest.TestCase):
    @staticmethod
    def _run(start, end, step=5, x=2.0, y=5.0):
        return [{"frame": f, "court_x": x, "court_y": y}
                for f in range(start, end + 1, step)]

    def test_separa_rallies_por_hueco_grande(self):
        # rally A (0-150f) + hueco de 200f + rally B (350-450f) -> 2 rallies
        pts = self._run(0, 150) + self._run(350, 450)
        rallies, summ = clara.segment_rallies(pts, fps=30, court_h=18)
        self.assertEqual(summ["n_rallies"], 2)
        self.assertEqual(summ["n_serves"], 2)

    def test_huecos_chicos_no_cortan_el_rally(self):
        # un solo rally continuo (gaps de 5f << 60f) -> 1 rally
        pts = self._run(0, 300)
        rallies, summ = clara.segment_rallies(pts, fps=30, court_h=18)
        self.assertEqual(summ["n_rallies"], 1)
        self.assertAlmostEqual(rallies[0]["duration_s"], 10.0, places=1)

    def test_grupos_espurios_se_descartan(self):
        # 2 puntos aislados (< min_points) no son un rally
        pts = self._run(0, 150) + [{"frame": 800, "court_x": 1, "court_y": 1},
                                   {"frame": 803, "court_x": 1, "court_y": 1}]
        rallies, summ = clara.segment_rallies(pts, fps=30, court_h=18)
        self.assertEqual(summ["n_rallies"], 1)

    def test_lado_de_saque_por_posicion(self):
        # cancha completa: inicio en y<9 -> lado A, y>9 -> lado B
        a = self._run(0, 150, y=2.0)
        b = self._run(350, 500, y=15.0)
        rallies, summ = clara.segment_rallies(a + b, fps=30, court_h=18,
                                              half_court=False)
        sides = {r["serve_side"] for r in rallies}
        self.assertEqual(sides, {"A", "B"})

    def test_sin_balon_no_truena(self):
        rallies, summ = clara.segment_rallies([], fps=30)
        self.assertEqual(summ["n_rallies"], 0)
        self.assertEqual(rallies, [])


class TestReport(unittest.TestCase):
    def test_quality_verdict_umbrales(self):
        self.assertEqual(clara_report.quality_verdict(85)[0], "excelente")
        self.assertEqual(clara_report.quality_verdict(72)[0], "bueno")
        self.assertEqual(clara_report.quality_verdict(50)[0], "regular")
        self.assertEqual(clara_report.quality_verdict(20)[0], "bajo")

    def test_fmt_secs(self):
        self.assertEqual(clara_report.fmt_secs(45), "45s")
        self.assertEqual(clara_report.fmt_secs(89), "1m 29s")
        self.assertEqual(clara_report.fmt_secs(None), "0s")


class TestBallTrajectory(unittest.TestCase):
    """Reconstrucción de trayectoria (ball_trajectory.py). H identidad y ppm=1
    => court == img, así se valida la lógica sin una homografía real."""
    IDENT = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    @staticmethod
    def _flight(frames, ax, bx, ay, by, cy):
        """Vuelo sintético: img_x = ax*t+bx (recta), img_y = ay*t^2+by*t+cy."""
        out = []
        for t in frames:
            x = ax * t + bx
            y = ay * t * t + by * t + cy
            out.append({"frame": t, "img_x": x, "img_y": y,
                        "court_x": x, "court_y": y, "conf": 0.8})
        return out

    def test_rellena_huecos_de_un_vuelo(self):
        # Parábola limpia, sólo 1 de cada 3 frames detectado (0..18).
        det = self._flight(range(0, 19, 3), ax=6, bx=120, ay=0.8, by=-14, cy=300)
        dense, summ = ball_trajectory.reconstruct_trajectory(
            det, fps=30, H=self.IDENT, ppm=1, frame_w=1000)
        self.assertEqual(summ["real"], 7)
        self.assertEqual(summ["reconstructed_flights"], 1)
        # Rellena los 12 frames faltantes -> 19 puntos continuos.
        self.assertEqual(summ["total"], 19)
        self.assertEqual(summ["interpolated"], 12)
        frames = [d["frame"] for d in dense]
        self.assertEqual(frames, list(range(0, 19)))  # continuo y ordenado
        # El punto interpolado en t=1 cae sobre la parábola verdadera.
        p1 = next(d for d in dense if d["frame"] == 1)
        self.assertTrue(p1["interp"])
        self.assertAlmostEqual(p1["img_x"], 126.0, delta=0.5)   # 6*1+120
        self.assertAlmostEqual(p1["img_y"], 286.8, delta=0.5)   # .8-14+300

    def test_court_reproyectado_con_identidad(self):
        det = self._flight(range(0, 19, 3), ax=6, bx=120, ay=0.8, by=-14, cy=300)
        dense, _ = ball_trajectory.reconstruct_trajectory(
            det, fps=30, H=self.IDENT, ppm=1, frame_w=1000)
        # Con H identidad y ppm=1, court == img también en los interpolados.
        interp = next(d for d in dense if d["interp"])
        self.assertAlmostEqual(interp["court_x"], interp["img_x"], delta=0.1)
        self.assertAlmostEqual(interp["court_y"], interp["img_y"], delta=0.1)

    def test_no_interpola_con_pocos_puntos(self):
        # 3 puntos (< min_pts_fit=4) -> passthrough, sin relleno.
        det = self._flight([0, 3, 6], ax=6, bx=120, ay=0.8, by=-14, cy=300)
        dense, summ = ball_trajectory.reconstruct_trajectory(
            det, fps=30, H=self.IDENT, ppm=1, frame_w=1000)
        self.assertEqual(summ["interpolated"], 0)
        self.assertEqual(summ["real"], 3)
        self.assertTrue(all(not d["interp"] for d in dense))

    def test_no_puentea_hueco_temporal(self):
        # Dos vuelos separados por un hueco enorme (>> max_gap_s*fps).
        a = self._flight(range(0, 19, 3), ax=6, bx=120, ay=0.8, by=-14, cy=300)
        b = self._flight(range(200, 219, 3), ax=-6, bx=900, ay=0.8, by=-14, cy=300)
        dense, summ = ball_trajectory.reconstruct_trajectory(
            a + b, fps=30, H=self.IDENT, ppm=1, frame_w=1000, max_gap_s=1.0)
        self.assertGreaterEqual(summ["flights"], 2)
        # Ningún frame inventado dentro del hueco muerto (19..199).
        gap_frames = [d["frame"] for d in dense if 19 <= d["frame"] <= 199]
        self.assertEqual(gap_frames, [])

    def test_corta_en_contacto(self):
        # Un solo run temporal, pero la x se INVIERTE a mitad (un toque): una
        # sola recta no ajusta -> split-and-fit debe partirlo en >=2 vuelos.
        f1 = self._flight([0, 2, 4, 6, 8], ax=10, bx=100, ay=0.5, by=-9, cy=300)
        # segundo vuelo: x baja (rebote/devolución), arranca donde quedó f1.
        f2 = []
        for t in [10, 12, 14, 16, 18]:
            x = 180 - 10 * (t - 8)        # invierte dirección horizontal
            y = 0.5 * (t - 9) ** 2 - 5 * (t - 9) + 250
            f2.append({"frame": t, "img_x": x, "img_y": y,
                       "court_x": x, "court_y": y, "conf": 0.8})
        dense, summ = ball_trajectory.reconstruct_trajectory(
            f1 + f2, fps=30, H=self.IDENT, ppm=1, frame_w=1000, max_gap_s=1.0)
        self.assertGreaterEqual(summ["flights"], 2,
                                "la inversión de dirección es un contacto")
        # No hay frames duplicados pese al corte.
        frames = [d["frame"] for d in dense]
        self.assertEqual(len(frames), len(set(frames)))

    def test_sin_balon_no_truena(self):
        dense, summ = ball_trajectory.reconstruct_trajectory(
            [], fps=30, H=self.IDENT, ppm=1)
        self.assertEqual(dense, [])
        self.assertEqual(summ["total"], 0)
        self.assertEqual(summ["interpolated"], 0)


class TestVballNetCache(unittest.TestCase):
    """Cache versionado en disco de la pasada de VballNet (la parte lenta).

    Se stubea detect_balls para CONTAR cuantas veces corre la pasada: el cache
    debe saltarla en re-corridas y reinvalidarse al cambiar video/modelo/stride/
    pred_step/umbral/contenido, usando archivos reales con SHA-256.
    """

    def setUp(self):
        self.calls = {"n": 0}
        fake = types.ModuleType("ball_vballnet")
        fake.PREPROC_DECODER_VERSION = "vballnet_gray_area_fp32_subpix_v2"

        def detect_balls(video_path, model_path, threshold=0.5, stride=1,
                         verbose=True, device=None, pred_step=1):
            self.calls["n"] += 1
            return [{"frame": 4 * int(stride), "x": 1.0, "y": 2.0, "radius": 3.0,
                     "confidence": 0.9}]

        fake.detect_balls = detect_balls
        self._patch = mock.patch.dict(sys.modules, {"ball_vballnet": fake})
        self._patch.start()
        self._tmp = tempfile.TemporaryDirectory()
        self.video = os.path.join(self._tmp.name, "match.mp4")
        with open(self.video, "wb") as f:
            f.write(b"x" * 128)
        self.model = os.path.join(self._tmp.name, "VballNetV1.onnx")
        with open(self.model, "wb") as f:
            f.write(b"model-v1-bytes-01")
        self.cache = os.path.join(self._tmp.name, "c.json")

    def tearDown(self):
        self._patch.stop()
        self._tmp.cleanup()

    def _detect(self, **over):
        kw = dict(video_path=self.video, model_path=self.model,
                  threshold=0.5, stride=1, verbose=False, cache_path=self.cache,
                  pred_step=1)
        kw.update(over)
        return clara._vballnet_detect_cached(**kw)

    def test_miss_then_hit(self):
        r1 = self._detect()
        self.assertEqual(self.calls["n"], 1)
        self.assertTrue(os.path.exists(self.cache))
        r2 = self._detect()
        self.assertEqual(self.calls["n"], 1, "cache HIT no debe recomputar")
        self.assertEqual(r1, r2)

    def test_stride_change_invalidates(self):
        self._detect()
        self._detect(stride=3)
        self.assertEqual(self.calls["n"], 2, "cambiar stride invalida el cache")

    def test_pred_step_and_model_bytes_change_invalidate(self):
        self._detect(pred_step=1)
        self._detect(pred_step=3)
        self.assertEqual(self.calls["n"], 2, "cambiar pred_step invalida el cache")
        # Mismo nombre y mismo tamaño de bytes, pero contenido/SHA-256 distinto
        with open(self.model, "wb") as f:
            f.write(b"model-v1-bytes-02")
        self._detect(pred_step=3)
        self.assertEqual(self.calls["n"], 3, "cambiar SHA-256 del modelo invalida el cache")

    def test_use_cache_false_always_recomputes(self):
        self._detect(use_cache=False)
        self._detect(use_cache=False)
        self.assertEqual(self.calls["n"], 2)

    def test_corrupt_and_legacy_cache_fall_back(self):
        self._detect()
        with open(self.cache, "w", encoding="utf-8") as f:
            f.write("{ broken json")
        self._detect()  # no debe reventar, recomputa
        self.assertEqual(self.calls["n"], 2)

        # Entrada legada v1 (sin cache_version ni sha256) debe invalidarse
        with open(self.cache, "w", encoding="utf-8") as f:
            import json
            json.dump({
                "key": {"video": "match.mp4", "size": 128, "mtime": 0,
                        "model": "VballNetV1.onnx", "threshold": 0.5, "stride": 1},
                "detections": [{"frame": 4, "x": 9.0, "y": 9.0, "confidence": 0.9}],
            }, f)
        self._detect()
        self.assertEqual(self.calls["n"], 3)

    def test_key_is_versioned_and_calibration_independent(self):
        # El cache guarda coords CRUDAS en pixeles; la proyeccion a cancha se
        # rehace al cargar, asi que recalibrar no debe invalidarlo.
        k = clara._vballnet_cache_key(self.video, self.model, 0.5, 1, pred_step=1)
        self.assertIsNotNone(k)
        self.assertEqual(
            set(k),
            {
                "cache_version",
                "video", "video_bytes", "video_sha256",
                "model", "model_bytes", "model_sha256",
                "threshold", "stride", "pred_step",
                "preproc_decoder_version",
            },
        )
        self.assertEqual(k["cache_version"], clara.VBALLNET_CACHE_VERSION)
        self.assertEqual(len(k["video_sha256"]), 64)
        self.assertEqual(len(k["model_sha256"]), 64)
        # Modelo inexistente no produce clave ambigua
        self.assertIsNone(
            clara._vballnet_cache_key(
                self.video, os.path.join(self._tmp.name, "missing.onnx"), 0.5, 1
            )
        )


if __name__ == "__main__":
    unittest.main()
