"""Tests de event_labels.py (bootstrap de labels para event spotting).

Lógica pura, sin stack pesado. Correr:
    python -m unittest tests.test_event_labels
    pytest tests/test_event_labels.py

Blindan la API v0.2: la inferencia de clases VolleyVision (7 clases) desde
seq_in_rally, el orden por frame, el formato E2E-Spot (num_events, comment con
track+rally) y el histograma de clases. El exportador SoccerNet de v0.1 se
retiró en la reescritura v0.2 (ba662ed); si vuelve, restaurar TestSoccerNet
desde el commit 2bbd49a.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import event_labels as el  # noqa: E402


TOUCHES = [
    {"frame": 30, "track_id": 5, "seq_in_rally": 0, "rally_id": 0},   # serve
    {"frame": 45, "track_id": 7, "seq_in_rally": 1, "rally_id": 0},   # reception
    {"frame": 60, "track_id": None, "seq_in_rally": 2, "rally_id": 0},  # set, sin track
    {"frame": 200, "track_id": 3, "seq_in_rally": 0, "rally_id": 1},  # serve (nuevo rally)
]
DATA = {"video": "partido.mp4", "fps": 30.0, "duration_s": 10.0, "touches": TOUCHES}


class TestTouchesToEvents(unittest.TestCase):
    def test_class_inference_and_order(self):
        # Heurística por seq_in_rally: 0=serve, 1=reception, 2=set, 3=attack.
        events = el.touches_to_events(TOUCHES)
        self.assertEqual([e["frame"] for e in events], [30, 45, 60, 200])
        self.assertEqual([e["label"] for e in events],
                         ["serve", "reception", "set", "serve"])

    def test_unsorted_input_is_sorted(self):
        events = el.touches_to_events(list(reversed(TOUCHES)))
        self.assertEqual([e["frame"] for e in events], [30, 45, 60, 200])

    def test_heuristics_off_is_all_freeball(self):
        events = el.touches_to_events(TOUCHES, label_heuristics=False)
        self.assertTrue(all(e["label"] == "freeball" for e in events))

    def test_histogram(self):
        hist = el.label_histogram(el.touches_to_events(TOUCHES))
        self.assertEqual(hist, {"serve": 2, "reception": 1, "set": 1})


class TestE2ESpot(unittest.TestCase):
    def test_entry_shape(self):
        events = el.touches_to_events(TOUCHES)
        entry = el.to_e2espot(DATA, events)
        self.assertEqual(entry["video"], "partido.mp4")
        self.assertEqual(entry["num_events"], 4)
        self.assertEqual(entry["num_frames"], 300)   # 10s * 30fps
        self.assertEqual(entry["fps"], 30.0)
        self.assertEqual(entry["events"][0]["comment"], "track_5 rally_0")
        self.assertEqual(entry["events"][2]["comment"], "track_None rally_0")  # track_id None
        self.assertNotIn("width", entry)               # CLARA no guarda dims

    def test_event_carries_label_id(self):
        events = el.touches_to_events(TOUCHES)
        entry = el.to_e2espot(DATA, events)
        # label_id sigue la taxonomía VolleyVision (serve == 0).
        self.assertEqual(entry["events"][0]["label_id"],
                         el.VolleyVision.get_id("serve"))
        self.assertEqual(entry["events"][0]["label_id"], 0)


if __name__ == "__main__":
    unittest.main()
