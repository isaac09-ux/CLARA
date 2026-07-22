"""Tests del scope de sondas (P1, plan 2026-07-21).

Blindan: la jerarquía de fuentes de rally_intervals (silbato > touch_rallies
con pad > none declarado), límites inclusivos, el orden de predicados P1.4
(rally antes que separación; `ultimo` solo avanza con aceptadas), que shadow
NO cambia lo pagado, y el determinismo de la selección. Correr:
    pytest tests/test_video_judge_selection.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import rally_intervals as ri  # noqa: E402
import video_judge as vj      # noqa: E402


def mk_enriched(fps=60.0):
    """Balón cada 5 frames en 0..2000; jugadora trackeada cerca todo el
    tiempo; toques detectados en 1000 (medido) y 1100 (video_recovered)."""
    ball = [{"frame": f, "court_x": 4.0, "court_y": 9.0}
            for f in range(0, 2001, 5)]
    return {
        "fps": fps,
        "touches": [{"frame": 1000, "track_id": 3, "accel": 5.0},
                    {"frame": 1100, "track_id": None,
                     "source": "video_recovered",
                     "vjudge_window_id": "sonda_f1100"}],
        "ball_track": ball,
        "track_samples": [{"id": 9, "samples": [
            {"frame": f, "court_x": 4.2, "court_y": 9.3}
            for f in range(0, 2001, 5)]}],
    }


class TestRallyIntervals(unittest.TestCase):
    def test_silbato_preferido(self):
        e = {"fps": 60.0,
             "audio_events": {"rallies": [
                 {"start_s": 1.0, "end_s": 5.0},
                 {"start_s": 10.0, "end_s": 14.0},
                 {"start_frame": 1200, "end_frame": 1500}]},
             "touch_rallies": [{"start_frame": 0, "end_frame": 99}]}
        r = ri.construir_intervalos_auditables(e)
        self.assertEqual(r["source"], "audio_whistle")
        self.assertEqual(r["intervalos"][0]["start_frame"], 60)   # 1.0s*60
        self.assertEqual(r["intervalos"][2]["end_frame"], 1500)

    def test_pocos_silbatos_no_bastan(self):
        e = {"fps": 60.0,
             "audio_events": {"rallies": [{"start_s": 1, "end_s": 2}]},
             "touch_rallies": [{"start_frame": 300, "end_frame": 500}]}
        r = ri.construir_intervalos_auditables(e, pad_serve_s=3.0)
        self.assertEqual(r["source"], "touch_rallies_padded")
        # pad de 3s a 60fps = 180 frames pre-arranque, clampeado a 0
        self.assertEqual(r["intervalos"][0]["start_frame"], 120)
        self.assertEqual(r["intervalos"][0]["end_frame"], 500)

    def test_pad_clampea_a_cero(self):
        e = {"fps": 60.0,
             "touch_rallies": [{"start_frame": 50, "end_frame": 200}]}
        r = ri.construir_intervalos_auditables(e, pad_serve_s=3.0)
        self.assertEqual(r["intervalos"][0]["start_frame"], 0)

    def test_sin_fuentes_declarado(self):
        r = ri.construir_intervalos_auditables({"fps": 60.0})
        self.assertEqual(r["source"], "none")
        self.assertEqual(r["intervalos"], [])

    def test_limites_inclusivos(self):
        ivs = [{"start_frame": 100, "end_frame": 200,
                "source": "x", "confidence": 1}]
        self.assertTrue(ri.dentro_de_intervalo(100, ivs))
        self.assertTrue(ri.dentro_de_intervalo(200, ivs))
        self.assertFalse(ri.dentro_de_intervalo(99, ivs))
        self.assertFalse(ri.dentro_de_intervalo(201, ivs))


class TestProbeScope(unittest.TestCase):
    IVS = [{"start_frame": 1500, "end_frame": 2000,
            "source": "test", "confidence": 1.0}]

    def _sondas(self, windows):
        return [w["frame"] for w in windows if w["tipo"] == "sonda"]

    def test_legacy_ignora_intervalos(self):
        e = mk_enriched()
        w1, p1 = vj.seleccionar_ventanas(e, 0, 50, 60.0)
        w2, p2 = vj.seleccionar_ventanas(e, 0, 50, 60.0,
                                         probe_scope="legacy",
                                         intervalos=self.IVS)
        self.assertEqual(self._sondas(w1), self._sondas(w2))
        self.assertEqual(p1["probe_scope"], "legacy")

    def test_shadow_no_cambia_lo_pagado_y_anota(self):
        e = mk_enriched()
        legacy, _ = vj.seleccionar_ventanas(e, 0, 50, 60.0)
        shadow, p = vj.seleccionar_ventanas(e, 0, 50, 60.0,
                                            probe_scope="shadow",
                                            intervalos=self.IVS)
        self.assertEqual(self._sondas(legacy), self._sondas(shadow))
        sondas = [w for w in shadow if w["tipo"] == "sonda"]
        self.assertTrue(all("shadow_in_rally" in w for w in sondas))
        fuera = [w for w in sondas if w["shadow_in_rally"] is False]
        self.assertEqual(len(fuera), p["probe_diag"]["n_shadow_selected_outside"])
        self.assertGreater(len(fuera), 0)     # el fixture tiene sondas <1500

    def test_in_rally_solo_dentro_y_limite_inclusivo(self):
        e = mk_enriched()
        w, p = vj.seleccionar_ventanas(e, 0, 50, 60.0,
                                       probe_scope="in-rally",
                                       intervalos=self.IVS)
        frames = self._sondas(w)
        self.assertTrue(frames, "debe seleccionar sondas dentro del rally")
        self.assertTrue(all(1500 <= f <= 2000 for f in frames))
        # límite inclusivo + P1.4: las rechazadas fuera de rally NO
        # consumieron separación → la primera aceptada es el borde exacto.
        self.assertEqual(frames[0], 1500)
        self.assertGreater(p["probe_diag"]["n_rejected_outside_rally"], 0)

    def test_determinismo(self):
        e = mk_enriched()
        a, _ = vj.seleccionar_ventanas(e, 5, 10, 60.0,
                                       probe_scope="in-rally",
                                       intervalos=self.IVS)
        b, _ = vj.seleccionar_ventanas(e, 5, 10, 60.0,
                                       probe_scope="in-rally",
                                       intervalos=self.IVS)
        self.assertEqual(a, b)

    def test_diag_persistible_en_params(self):
        e = mk_enriched()
        _, p = vj.seleccionar_ventanas(e, 0, 10, 60.0, probe_scope="shadow",
                                       intervalos=self.IVS)
        d = p["probe_diag"]
        for k in ("n_ball_frames_seen", "n_outside_rally",
                  "n_rejected_near_touch", "n_rejected_without_candidate",
                  "n_probes_selected"):
            self.assertIn(k, d)
        self.assertGreater(d["n_ball_frames_seen"], 0)


if __name__ == "__main__":
    unittest.main()
