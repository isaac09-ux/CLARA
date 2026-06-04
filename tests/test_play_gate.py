"""Tests de play_gate.py (gate PLAY/NO-PLAY independiente del balón).

Solo dependen de numpy (lo que ya pide play_gate); NO importan clara.py, así que
corren sin el stack pesado. Correr:
    python -m unittest tests.test_play_gate
    pytest tests/test_play_gate.py

Blindan: el contrato de track_samples, el gate por movimiento (las ventanas
quietas no son PLAY), el puenteo de huecos cortos, el descarte de segmentos
cortos, el gate por ocupación y el cruce con los rallies del balón.
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import play_gate as pg  # noqa: E402


def mk_windows(motions, n_active, start0=0, win=15):
    """Lista de ventanas {start,end,n_active,motion} contiguas."""
    rows = []
    f = start0
    for m in motions:
        rows.append({"start": f, "end": f + win - 1,
                     "n_active": n_active, "motion": float(m)})
        f += win
    return rows


class TestExtractPlayerSeries(unittest.TestCase):
    def test_prefers_track_samples_over_summary(self):
        data = {
            "track_samples": [
                {"id": 3, "samples": [
                    {"frame": 0, "court_x": 1.0, "court_y": 2.0},
                    {"frame": 5, "court_x": 1.5, "court_y": 2.5}]}],
            "tracks": [{"id": 9, "samples": 5}],  # resumen (int) -> ignorado
        }
        series = pg.extract_player_series(data)
        self.assertEqual(set(series.keys()), {3})
        self.assertEqual(series[3][0], (0, 1.0, 2.0))

    def test_accepts_dict_shape(self):
        data = {"track_samples": {"7": [{"frame": 2, "court_x": 4.0, "court_y": 9.0}]}}
        series = pg.extract_player_series(data)
        self.assertIn(7, series)


class TestGateMotion(unittest.TestCase):
    def test_still_windows_are_not_play(self):
        # quietas(0) … movimiento(5)×5 … quietas(0): solo el bloque de 5 es PLAY.
        motions = [0, 0, 5, 5, 5, 5, 5, 0, 0]
        windows = mk_windows(motions, n_active=6)
        segs, floor = pg.gate_windows(windows, fps=30, min_players=4)
        self.assertEqual(len(segs), 1)
        # el segmento arranca en la primera ventana con movimiento (índice 2)
        self.assertEqual(segs[0]["start_frame"], windows[2]["start"])
        self.assertEqual(segs[0]["end_frame"], windows[6]["end"])
        self.assertGreater(floor, 0)

    def test_occupancy_gate(self):
        # mucho movimiento pero pocas jugadoras -> nunca PLAY.
        windows = mk_windows([5, 5, 5, 5, 5], n_active=1)
        segs, _ = pg.gate_windows(windows, fps=30, min_players=4)
        self.assertEqual(segs, [])


class TestGateBridgeAndMinSegment(unittest.TestCase):
    def test_bridges_short_gap(self):
        # play, play, hueco corto (1 ventana=0.5s < bridge 2s), play, play -> 1 seg.
        windows = mk_windows([5, 5, 0, 5, 5], n_active=6)
        segs, _ = pg.gate_windows(windows, fps=30, min_players=4)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]["start_frame"], windows[0]["start"])
        self.assertEqual(segs[0]["end_frame"], windows[4]["end"])

    def test_drops_short_segment(self):
        # un solo blip de PLAY (0.5s) seguido de mucho NO-PLAY -> se descarta.
        windows = mk_windows([5] + [0] * 6, n_active=6)
        segs, _ = pg.gate_windows(windows, fps=30, min_players=4)
        self.assertEqual(segs, [])


class TestWindowFeatures(unittest.TestCase):
    def _series(self, moving):
        """6 jugadoras; si moving=True oscilan, si no quedan quietas en cancha."""
        series = {}
        for p in range(6):
            base_y = 2.0 + p * 2.5
            triples = []
            for frame in range(0, 150, 5):
                if moving:
                    x = 4.5 + 1.5 * math.sin(0.5 * frame + p)
                    y = base_y + 1.0 * math.cos(0.4 * frame + p)
                else:
                    x, y = 4.5, base_y
                triples.append((frame, x, y))
            series[p] = triples
        return series

    def test_moving_has_motion_still_does_not(self):
        fps, court = 30, (9.0, 18.0)
        wm = pg.window_features(self._series(True), fps, court)
        ws = pg.window_features(self._series(False), fps, court)
        self.assertTrue(all(w["n_active"] == 6 for w in wm))   # todas en cancha
        self.assertGreater(max(w["motion"] for w in wm), 0.5)  # se mueven
        self.assertEqual(max(w["motion"] for w in ws), 0.0)    # quietas: 0

    def test_endtoend_moving_becomes_one_segment(self):
        fps, court = 30, (9.0, 18.0)
        windows = pg.window_features(self._series(True), fps, court)
        segs, _ = pg.gate_windows(windows, fps, min_players=4)
        self.assertEqual(len(segs), 1)
        self.assertGreaterEqual(segs[0]["duration_s"], 1.5)


class TestCompareToRallies(unittest.TestCase):
    def test_overlap_and_gate_only(self):
        play = [{"start_frame": 0, "end_frame": 100}]
        rallies = [{"start_frame": 0, "end_frame": 50}]   # el balón cubrió la mitad
        cmp = pg.compare_to_rallies(play, rallies, fps=10)
        self.assertEqual(cmp["n_rallies_ball"], 1)
        self.assertEqual(cmp["n_rallies_ball_in_gate"], 1)  # el rally cae dentro
        self.assertGreater(cmp["gate_only_play_s"], 0)      # gate rescató PLAY
        self.assertTrue(0 < cmp["iou"] < 1)

    def test_no_rallies(self):
        cmp = pg.compare_to_rallies([{"start_frame": 0, "end_frame": 10}], [], fps=10)
        self.assertEqual(cmp["n_rallies_ball"], 0)
        self.assertEqual(cmp["iou"], 0.0)


if __name__ == "__main__":
    unittest.main()
