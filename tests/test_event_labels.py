"""Tests de event_labels.py (bootstrap de labels para event spotting).

Lógica pura, sin stack pesado. Correr:
    python -m unittest tests.test_event_labels
    pytest tests/test_event_labels.py

Blindan: la inferencia serve/contact desde seq_in_rally, el orden por frame,
el formato E2E-Spot (num_events, comment con track), el formato SoccerNet
(gameTime/position) y el histograma de clases.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import event_labels as el  # noqa: E402


TOUCHES = [
    {"frame": 30, "track_id": 5, "seq_in_rally": 0, "rally_id": 0},   # serve
    {"frame": 45, "track_id": 7, "seq_in_rally": 1, "rally_id": 0},   # contact
    {"frame": 60, "track_id": None, "seq_in_rally": 2, "rally_id": 0},  # contact, sin track
    {"frame": 200, "track_id": 3, "seq_in_rally": 0, "rally_id": 1},  # serve (nuevo rally)
]
DATA = {"video": "partido.mp4", "fps": 30.0, "duration_s": 10.0, "touches": TOUCHES}


class TestTouchesToEvents(unittest.TestCase):
    def test_serve_inference_and_order(self):
        events = el.touches_to_events(TOUCHES)
        self.assertEqual([e["frame"] for e in events], [30, 45, 60, 200])
        self.assertEqual([e["label"] for e in events],
                         ["serve", "contact", "contact", "serve"])

    def test_unsorted_input_is_sorted(self):
        events = el.touches_to_events(list(reversed(TOUCHES)))
        self.assertEqual([e["frame"] for e in events], [30, 45, 60, 200])

    def test_no_serves_flag(self):
        events = el.touches_to_events(TOUCHES, label_serves=False)
        self.assertTrue(all(e["label"] == "contact" for e in events))

    def test_histogram(self):
        hist = el.label_histogram(el.touches_to_events(TOUCHES))
        self.assertEqual(hist, {"serve": 2, "contact": 2})


class TestE2ESpot(unittest.TestCase):
    def test_entry_shape(self):
        events = el.touches_to_events(TOUCHES)
        entry = el.to_e2espot(DATA, events)
        self.assertEqual(entry["video"], "partido.mp4")
        self.assertEqual(entry["num_events"], 4)
        self.assertEqual(entry["num_frames"], 300)   # 10s * 30fps
        self.assertEqual(entry["fps"], 30.0)
        self.assertEqual(entry["events"][0]["comment"], "track_5")
        self.assertEqual(entry["events"][2]["comment"], "")  # track_id None
        self.assertNotIn("width", entry)               # CLARA no guarda dims

    def test_includes_dims_when_present(self):
        data = dict(DATA, width=1920, height=1080)
        entry = el.to_e2espot(data, el.touches_to_events(TOUCHES))
        self.assertEqual((entry["width"], entry["height"]), (1920, 1080))


class TestSoccerNet(unittest.TestCase):
    def test_gametime_and_position(self):
        self.assertEqual(el.frame_to_gametime(90, 30.0), ("1 - 00:03", "3000"))
        self.assertEqual(el.frame_to_gametime(1800, 30.0), ("1 - 01:00", "60000"))

    def test_annotations(self):
        events = el.touches_to_events(TOUCHES)
        sn = el.to_soccernet(DATA, events)
        self.assertEqual(sn["UrlLocal"], "partido.mp4")
        self.assertEqual(len(sn["annotations"]), 4)
        a0 = sn["annotations"][0]
        self.assertEqual(a0["label"], "serve")
        self.assertEqual(a0["gameTime"], "1 - 00:01")   # frame 30 @ 30fps = 1s
        self.assertEqual(a0["position"], "1000")
        self.assertIn("team", a0)
        self.assertIn("visibility", a0)


if __name__ == "__main__":
    unittest.main()
