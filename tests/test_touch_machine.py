"""Tests de no-regresion de touch_machine.py (post-procesador de toques).

Solo dependen de numpy + scipy (lo que ya pide touch_machine); NO importan
clara.py, asi que corren sin el stack pesado (cv2/ultralytics). Correr:
    python -m unittest tests.test_touch_machine
    pytest tests/test_touch_machine.py

Blindan: el contrato del JSON de CLARA (track_samples vs el resumen `tracks`),
la deteccion de quiebres de trayectoria, la atribucion al jugador mas cercano
y el corte de rallies por hueco temporal.
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import touch_machine as tm  # noqa: E402


def mk_ball_track(start=(200.0, 200.0), ppm=60.0):
    """Trayectoria sintetica: 4 tramos rectos con quiebres en frames 30/60/90.

    Velocidad constante por tramo y giro de 90 entre tramos -> un pico de
    aceleracion limpio en cada frontera. court_x/court_y = img / ppm.
    ppm=60 deja las court coords dentro de la cancha 9x18 (+margen): la
    atribucion DESCARTA coords implausibles (balon aereo cerca del horizonte),
    asi que el fixture debe ser fisicamente plausible.
    """
    segs = [(12.0, 0.0), (0.0, 12.0), (-12.0, 0.0), (0.0, -12.0)]

    def vel(f):
        return segs[min(f // 30, 3)]

    x, y = start
    out = []
    for f in range(120):
        out.append({
            "frame": f,
            "img_x": round(x, 3), "img_y": round(y, 3),
            "court_x": round(x / ppm, 3), "court_y": round(y / ppm, 3),
            "conf": 0.9,
        })
        vx, vy = vel(f)
        x += vx
        y += vy
    return out


class TestExtractTracks(unittest.TestCase):
    def test_prefers_track_samples(self):
        # Con ambos campos presentes debe usar track_samples (la serie cruda),
        # nunca el resumen `tracks`.
        data = {
            "track_samples": [
                {"id": 3, "samples": [{"frame": 0, "court_x": 1.0, "court_y": 2.0}]}
            ],
            "tracks": [{"id": 9, "samples": 5, "reliability": "alta"}],
        }
        out = tm._extract_tracks(data)
        self.assertEqual(set(out), {3})
        self.assertEqual(out[3][0]["court_x"], 1.0)

    def test_summary_tracks_ignored_not_crash(self):
        # Regresion: el `tracks` coach-facing de CLARA trae 'samples' ENTERO.
        # Antes reventaba (sorted(int)); ahora se ignora y avisa con None.
        data = {"tracks": [{"id": 1, "samples": 50, "reliability": "alta"}]}
        self.assertIsNone(tm._extract_tracks(data))

    def test_dict_form(self):
        data = {"track_samples": {"7": [{"frame": 0, "court_x": 0.0, "court_y": 0.0}]}}
        out = tm._extract_tracks(data)
        self.assertIn(7, out)

    def test_load_scouting_rejects_int_samples(self):
        # End-to-end del contrato: ball_track presente pero solo resumen `tracks`
        # -> load_scouting debe abortar con mensaje claro, no con TypeError.
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "scouting_data.json")
            with open(p, "w") as f:
                json.dump({
                    "ball_track": mk_ball_track(),
                    "tracks": [{"id": 1, "samples": 50}],
                }, f)
            with self.assertRaises(ValueError):
                tm.load_scouting(p)


class TestDetectTouches(unittest.TestCase):
    def test_detects_trajectory_breaks(self):
        ball = tm.reconstruct_ball(mk_ball_track(), max_gap_interp=5, smooth_w=1)
        touches, accel, _ = tm.detect_touches(ball, fps=60)
        frames = sorted(t["frame"] for t in touches)
        # Los tres quiebres reales estan en 30/60/90; tolerancia de +-2 frames.
        self.assertGreaterEqual(len(touches), 2)
        for f in frames:
            self.assertTrue(min(abs(f - b) for b in (30, 60, 90)) <= 2,
                            f"toque en frame {f} no cae cerca de un quiebre")

    def test_flat_trajectory_no_touches(self):
        # Balon quieto -> aceleracion ~0 -> sin toques fantasma.
        flat = [{"frame": f, "img_x": 100.0, "img_y": 100.0,
                 "court_x": 2.5, "court_y": 2.5, "conf": 0.9} for f in range(60)]
        ball = tm.reconstruct_ball(flat, max_gap_interp=5, smooth_w=1)
        touches, _, _ = tm.detect_touches(ball, fps=60)
        self.assertEqual(touches, [])


class TestAttribution(unittest.TestCase):
    def test_picks_nearest_player(self):
        touches = [{"frame": 50}]
        tracks = {
            1: [{"frame": 40, "court_x": 1.0, "court_y": 1.0},
                {"frame": 60, "court_x": 1.0, "court_y": 1.0}],
            2: [{"frame": 40, "court_x": 8.0, "court_y": 8.0},
                {"frame": 60, "court_x": 8.0, "court_y": 8.0}],
        }
        ball_by_frame = {50: {"frame": 50, "court_x": 1.2, "court_y": 1.0}}
        out = tm.attribute_touches(touches, tracks, ball_by_frame)
        self.assertEqual(out[0]["track_id"], 1)
        self.assertLessEqual(out[0]["player_distance_m"], tm.MAX_ATTRIBUTION_DIST_M)

    def test_far_ball_is_unattributed(self):
        touches = [{"frame": 50}]
        tracks = {2: [{"frame": 40, "court_x": 8.0, "court_y": 8.0},
                      {"frame": 60, "court_x": 8.0, "court_y": 8.0}]}
        ball_by_frame = {50: {"frame": 50, "court_x": 50.0, "court_y": 50.0}}
        out = tm.attribute_touches(touches, tracks, ball_by_frame)
        self.assertIsNone(out[0]["track_id"])


class TestRallies(unittest.TestCase):
    def test_split_by_gap(self):
        fps = 60
        gap = int(tm.RALLY_GAP_SECONDS * fps)  # 210 frames
        touches = [
            {"frame": 10, "track_id": 1},
            {"frame": 40, "track_id": 2},
            {"frame": 40 + gap + 30, "track_id": 1},
            {"frame": 40 + gap + 60, "track_id": 2},
        ]
        rallies = tm.group_into_rallies(touches, fps)
        self.assertEqual(len(rallies), 2)
        self.assertEqual(rallies[0]["n_touches"], 2)
        self.assertEqual(rallies[1]["n_touches"], 2)
        # Los touches quedan anotados con su rally.
        self.assertEqual(touches[0]["rally_id"], 0)
        self.assertEqual(touches[0]["seq_in_rally"], 0)

    def test_small_gaps_stay_one_rally(self):
        touches = [{"frame": f, "track_id": 1} for f in range(0, 200, 20)]
        rallies = tm.group_into_rallies(touches, fps=60)
        self.assertEqual(len(rallies), 1)


class TestRunEndToEnd(unittest.TestCase):
    def test_full_pipeline_writes_enriched_json(self):
        scouting = {
            # Bloque run minimo: la regla dura (2026-07-12) hace SystemExit
            # sin el — estos fixtures se escribieron antes de esa regla y
            # quedaron rotos en silencio.
            "run": {"run_id": "test000000000000"},
            "duration_s": 2.0,
            "ball_track": mk_ball_track(),
            "track_samples": [
                # Jugadora parada cerca del 1er quiebre (frame 30: balon en
                # px (560,200) -> court (9.33, 3.33)). Dentro del radio de
                # atribucion para que el camino feliz quede ejercitado.
                {"id": 1, "samples": [{"frame": f, "court_x": 8.5, "court_y": 3.3}
                                      for f in range(0, 120, 5)]},
            ],
        }
        with tempfile.TemporaryDirectory() as d:
            inp = os.path.join(d, "scouting_data.json")
            outp = os.path.join(d, "enriched.json")
            with open(inp, "w") as f:
                json.dump(scouting, f)

            data = tm.run(inp, out_path=outp, plot=False)
            self.assertIsNotNone(data)
            self.assertTrue(os.path.exists(outp))

            with open(outp) as f:
                enriched = json.load(f)
            self.assertEqual(enriched["touch_machine_version"], tm.VERSION)
            self.assertGreaterEqual(len(enriched["touches"]), 2)
            self.assertGreaterEqual(len(enriched["touch_rallies"]), 1)
            # touch_rallies serializadas no arrastran la lista anidada de touches.
            self.assertNotIn("touches", enriched["touch_rallies"][0])
            # La atribucion funciona con coords plausibles (no se sobre-filtra).
            attributed = [t for t in enriched["touches"]
                          if t.get("track_id") is not None]
            self.assertGreaterEqual(len(attributed), 1,
                                    "ningun toque atribuido en el fixture")

    def test_preserva_rallies_de_clara_y_usa_fps_del_json(self):
        """El JSON de CLARA trae `rallies` (segment_rallies) y `fps`; antes
        touch_machine PISABA rallies con su propio esquema e INFERÍA el fps."""
        clara_rallies = [{"start_frame": 0, "end_frame": 100,
                          "duration_s": 1.7, "serve_side": "A"}]
        scouting = {
            "run": {"run_id": "test000000000000"},
            "duration_s": 2.0,
            "fps": 60.0,
            "rallies": clara_rallies,
            "ball_track": mk_ball_track(),
            "track_samples": [
                {"id": 1, "samples": [{"frame": f, "court_x": 14.0,
                                       "court_y": 5.0}
                                      for f in range(0, 120, 5)]},
            ],
        }
        with tempfile.TemporaryDirectory() as d:
            inp = os.path.join(d, "scouting_data.json")
            outp = os.path.join(d, "enriched.json")
            with open(inp, "w") as f:
                json.dump(scouting, f)
            tm.run(inp, out_path=outp, plot=False)
            with open(outp) as f:
                enriched = json.load(f)
            # rallies de CLARA intactos (serve_side incluido); los de toques
            # viven aparte en touch_rallies.
            self.assertEqual(enriched["rallies"], clara_rallies)
            self.assertIn("touch_rallies", enriched)


class TestSpacingEscalaConFps(unittest.TestCase):
    def test_detect_touches_usa_fps_para_el_spacing(self):
        """MIN_TOUCH_SPACING_S se convierte a frames con el fps real: dos
        quiebres a 8 frames se separan a 30fps (dist=6) pero se funden en un
        pico a 60fps (dist=12)."""
        # Trayectoria con quiebres de 90° en frames 30 y 38 (a 8 frames).
        segs = [(12.0, 0.0), (0.0, 12.0), (-12.0, 0.0)]
        out, x, y = [], 200.0, 200.0
        for f in range(0, 70):
            seg = 0 if f < 30 else (1 if f < 38 else 2)
            vx, vy = segs[seg]
            out.append({"frame": f, "img_x": x, "img_y": y,
                        "court_x": x / 40.0, "court_y": y / 40.0, "conf": 0.9})
            x, y = x + vx, y + vy
        ball = tm.reconstruct_ball(out, tm.MAX_GAP_INTERP_FRAMES,
                                   tm.SMOOTH_WINDOW)
        t30, _, _ = tm.detect_touches(ball, fps=30)
        t60, _, _ = tm.detect_touches(ball, fps=60)
        self.assertGreaterEqual(len(t30), len(t60),
                                "a menor fps el spacing en frames debe bajar")
        self.assertGreaterEqual(len(t30), 2,
                                "a 30fps ambos quiebres deben separarse")


class TestCalibracionFlags(unittest.TestCase):
    """Fase A del plan touch_machine v3 (2026-07-29): umbrales como flags
    con default byte-idéntico y persistencia con VALOR."""

    def _scouting(self):
        return {
            "run": {"run_id": "test000000000000"},
            "duration_s": 2.0,
            "fps": 60.0,
            "ball_track": mk_ball_track(),
            "track_samples": [
                {"id": 1, "samples": [{"frame": f, "court_x": 8.5,
                                       "court_y": 3.3}
                                      for f in range(0, 120, 5)]},
            ],
        }

    def test_default_puro_a_a_sha_identico(self):
        """Determinismo medido: dos corridas default → mismo sha256."""
        import hashlib
        shas = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as d:
                inp = os.path.join(d, "scouting_data.json")
                outp = os.path.join(d, "enriched.json")
                with open(inp, "w") as f:
                    json.dump(self._scouting(), f)
                tm.run(inp, out_path=outp, plot=False)
                with open(outp, "rb") as f:
                    shas.append(hashlib.sha256(f.read()).hexdigest())
        self.assertEqual(shas[0], shas[1])

    def test_override_explicito_igual_al_default_en_resultado(self):
        """--accel-pct 92 --min-prominence 3.0 --min-spacing-s 0.2 produce
        touches/touch_rallies IDÉNTICOS al default (el bloque de flags
        aparece, por eso NO se compara el JSON completo)."""
        resultados = []
        for kwargs in ({}, {"accel_pct": 92.0, "min_prominence": 3.0,
                            "min_spacing_s": 0.2}):
            with tempfile.TemporaryDirectory() as d:
                inp = os.path.join(d, "scouting_data.json")
                outp = os.path.join(d, "enriched.json")
                with open(inp, "w") as f:
                    json.dump(self._scouting(), f)
                tm.run(inp, out_path=outp, plot=False, **kwargs)
                with open(outp) as f:
                    resultados.append(json.load(f))
        base, override = resultados
        self.assertEqual(base["touches"], override["touches"])
        self.assertEqual(base["touch_rallies"], override["touch_rallies"])
        self.assertNotIn("touch_machine_flags", base)
        self.assertIn("touch_machine_flags", override)

    def test_quiebre_debil_solo_con_umbral_laxo(self):
        """Un giro suave que 92/3.0 no ve, 80/1.5 sí."""
        # Trayectoria recta con un giro de ~18° en el frame 60 (quiebre débil)
        # y un quiebre FUERTE en el 30 para dominar el percentil.
        segs = [(14.0, 0.0), (0.0, 14.0), (5.9, 12.7)]
        out, x, y = [], 100.0, 100.0
        for f in range(0, 120):
            seg = 0 if f < 30 else (1 if f < 60 else 2)
            vx, vy = segs[seg]
            out.append({"frame": f, "img_x": x, "img_y": y,
                        "court_x": x / 40.0, "court_y": y / 40.0,
                        "conf": 0.9})
            x, y = x + vx, y + vy
        ball = tm.reconstruct_ball(out, tm.MAX_GAP_INTERP_FRAMES,
                                   tm.SMOOTH_WINDOW)
        estricto, _, _ = tm.detect_touches(ball, fps=60)
        laxo, _, _ = tm.detect_touches(ball, fps=60, accel_pct=80.0,
                                       min_prominence=1.5)
        frames_estricto = {t["frame"] for t in estricto}
        frames_laxo = {t["frame"] for t in laxo}
        self.assertGreater(len(frames_laxo), len(frames_estricto),
                           "el umbral laxo debe ver más quiebres")

    def test_persistencia_y_reconstruccion_de_flags(self):
        with tempfile.TemporaryDirectory() as d:
            inp = os.path.join(d, "scouting_data.json")
            outp = os.path.join(d, "enriched.json")
            with open(inp, "w") as f:
                json.dump(self._scouting(), f)
            tm.run(inp, out_path=outp, plot=False, accel_pct=88.0,
                   min_prominence=2.5)
            with open(outp) as f:
                enriched = json.load(f)
            mf = enriched["touch_machine_flags"]
            self.assertEqual(mf["accel_pct"], 88.0)
            self.assertEqual(mf["min_prominence"], 2.5)
            self.assertNotIn("min_spacing_s", mf)
            det = enriched["touch_machine_detector"]
            self.assertEqual(det["accel_pct"], 88.0)
            self.assertEqual(det["min_spacing_s"], tm.MIN_TOUCH_SPACING_S)
            flags = tm._flags_de_enriched(enriched)
            self.assertIn("--accel-pct 88", flags)
            self.assertIn("--min-prominence 2.5", flags)


if __name__ == "__main__":
    unittest.main()
