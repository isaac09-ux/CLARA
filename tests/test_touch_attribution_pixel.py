"""Tests del rescate de atribución en píxeles (touch_machine, 2026-07-25).

El caso que lo motiva: balón AÉREO en contacto — proyección de cancha a
metros de la jugadora (atribución court la pierde), pero en PÍXELES el
balón está sobre su silueta. Corre con:
    .venv\\Scripts\\python.exe -m pytest tests/test_touch_attribution_pixel.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import touch_machine


def track(tid, frame, bbox):
    return {str(tid): [{"frame": frame, "bbox": bbox}]}


class TestRescatePixel(unittest.TestCase):
    def setUp(self):
        # jugadora A: bbox 100x200 en (500,400)-(600,600); B lejos
        self.raw = {}
        self.raw.update(track(7, 100, [500, 400, 600, 600]))
        self.raw.update(track(9, 100, [1500, 400, 1600, 600]))

    def test_rescata_huerfano_cerca_en_pixeles(self):
        # balón a 30px del bbox de A (ratio 30/200=0.15 « 0.9)
        ts = [{"frame": 100, "img_x": 630, "img_y": 500, "track_id": None}]
        n = touch_machine.rescue_attribution_pixel(ts, self.raw, fps=30.0)
        self.assertEqual(n, 1)
        self.assertEqual(ts[0]["track_id"], 7)
        self.assertEqual(ts[0]["attribution_mode"], "pixel_rescue")
        self.assertLess(ts[0]["attribution_ratio"], 0.2)

    def test_no_rescata_lejos(self):
        # balón a >0.9 estaturas de todas (200px de A = 1.0 ratio)
        ts = [{"frame": 100, "img_x": 900, "img_y": 500, "track_id": None}]
        n = touch_machine.rescue_attribution_pixel(ts, self.raw, fps=30.0)
        self.assertEqual(n, 0)
        self.assertIsNone(ts[0]["track_id"])

    def test_elige_a_la_mas_cercana(self):
        ts = [{"frame": 100, "img_x": 1470, "img_y": 500, "track_id": None}]
        touch_machine.rescue_attribution_pixel(ts, self.raw, fps=30.0)
        self.assertEqual(ts[0]["track_id"], 9)

    def test_no_toca_atribuciones_existentes(self):
        # atribuida por court a la 9 aunque el pixel diga 7: se respeta
        ts = [{"frame": 100, "img_x": 630, "img_y": 500, "track_id": 9}]
        n = touch_machine.rescue_attribution_pixel(ts, self.raw, fps=30.0)
        self.assertEqual(n, 0)
        self.assertEqual(ts[0]["track_id"], 9)
        self.assertNotIn("attribution_mode", ts[0])

    def test_fuera_de_ventana_temporal(self):
        # muestra a 60 frames del toque (> ventana ±9 a 30fps): no rescata
        ts = [{"frame": 160, "img_x": 630, "img_y": 500, "track_id": None}]
        n = touch_machine.rescue_attribution_pixel(ts, self.raw, fps=30.0)
        self.assertEqual(n, 0)

    def test_sin_coordenadas_de_imagen(self):
        ts = [{"frame": 100, "img_x": None, "img_y": None, "track_id": None}]
        n = touch_machine.rescue_attribution_pixel(ts, self.raw, fps=30.0)
        self.assertEqual(n, 0)


if __name__ == "__main__":
    unittest.main()
