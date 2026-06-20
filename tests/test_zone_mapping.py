"""Tests de zone_for_court_pos (clara.py) — la geometría núcleo que alimenta
dominant_zone, zone_visits y el quality score, antes SIN cobertura.

Cubre: mapeo full-court lados A/B, half-court con red en y=0 y en y=court_h
(rotación 180°), fronteras (línea de ataque court_h/3, red court_h/2) y el
descarte fuera de margen (None).
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from clara import zone_for_court_pos as zone   # noqa: E402

CW, CH = 9.0, 18.0       # cancha completa
HW, HH = 9.0, 9.0        # media cancha


class TestFullCourt(unittest.TestCase):
    def test_lado_A_frente_centro(self):
        # y=8 (lado A, cerca de la red y=9), x=4.5 centro -> A3 (frente-centro)
        self.assertEqual(zone(4.5, 8.0, CW, CH), "A3")

    def test_lado_A_zaga_izquierda(self):
        # y=1 (zaga A), x=1.5 izquierda -> A5
        self.assertEqual(zone(1.5, 1.0, CW, CH), "A5")

    def test_lado_A_zaga_derecha_es_zona1(self):
        # y=1 zaga, x=7.5 derecha -> A1 (saque)
        self.assertEqual(zone(7.5, 1.0, CW, CH), "A1")

    def test_lado_B_espejado(self):
        # y=16 (lado B, zaga), x=4.5 centro -> B6
        self.assertEqual(zone(4.5, 16.0, CW, CH), "B6")
        # lado B espeja izq/der: x=1.5 en zaga -> B1 (no B5)
        self.assertEqual(zone(1.5, 17.0, CW, CH), "B1")

    def test_frontera_linea_ataque(self):
        # court_h/3 = 6: justo encima es frente, justo debajo es zaga (lado A)
        self.assertEqual(zone(4.5, 6.5, CW, CH), "A3")   # frente
        self.assertEqual(zone(4.5, 5.5, CW, CH), "A6")   # zaga-centro

    def test_fuera_de_margen_es_none(self):
        self.assertIsNone(zone(4.5, 25.0, CW, CH, margin=0.5))
        self.assertIsNone(zone(-3.0, 9.0, CW, CH, margin=0.5))


class TestHalfCourtNetEnCero(unittest.TestCase):
    """Media cancha canónica: red en y=0, jugadoras hacia +y; front = y<court_h/3."""

    def test_frente_centro(self):
        # y=1 (a <3m de la red en y=0), x=4.5 -> A3
        self.assertEqual(zone(4.5, 1.0, HW, HH, half_court=True, net_y=0.0), "A3")

    def test_zaga_izquierda(self):
        # y=8 (lejos de la red), x=1.5 -> A5
        self.assertEqual(zone(1.5, 8.0, HW, HH, half_court=True, net_y=0.0), "A5")

    def test_seis_zonas_distintas(self):
        pts = [(1.5, 1), (4.5, 1), (7.5, 1), (1.5, 8), (4.5, 8), (7.5, 8)]
        zonas = {zone(x, y, HW, HH, half_court=True, net_y=0.0) for x, y in pts}
        self.assertEqual(zonas, {"A4", "A3", "A2", "A5", "A6", "A1"})


class TestHalfCourtNetEnBorde(unittest.TestCase):
    """Red en y=court_h: zone_for_court_pos rota 180° para reusar el mapeo."""

    def test_rotacion_pone_frente_cerca_de_la_red(self):
        # con net_y=court_h, un punto cerca de y=court_h (la red) debe ser FRENTE
        self.assertEqual(zone(4.5, 8.0, HW, HH, half_court=True, net_y=HH), "A3")
        # y un punto lejos de la red (y=1) debe ser ZAGA-centro
        self.assertEqual(zone(4.5, 1.0, HW, HH, half_court=True, net_y=HH), "A6")

    def test_rotacion_espeja_izq_der(self):
        # net en borde rota x tambien: x=1.5 cerca de red -> A2 (no A4)
        self.assertEqual(zone(1.5, 8.0, HW, HH, half_court=True, net_y=HH), "A2")


if __name__ == "__main__":
    unittest.main()
