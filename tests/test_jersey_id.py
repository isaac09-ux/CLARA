"""Tests del cascade de identificación por jersey (`src/jersey_id.py`).

NO descargan modelos: inyectan motores OCR FALSOS (fast_engine/strong_engine)
en JerseyIdentifier, así la lógica del cascade — PARSeq-small rápido → GLM-OCR
adjudicador, votación por track, filtro de roster, bono de acuerdo y plegado de
aliases del cosido — se ejercita en milisegundos y sin GPU. Sólo dependen de
numpy + opencv + pillow (lo que ya pide CLARA), no de torch/transformers.

Correr:
    python -m unittest tests.test_jersey_id
    pytest tests/test_jersey_id.py

Blindan: que PARSeq seguro NO gaste GLM; que una lectura dudosa ESCALE a GLM;
el bono cuando ambos coinciden; el rescate a media confianza de la lectura
débil de PARSeq; el conjunto cerrado (roster) y open-set; el tope de escaladas
a GLM; los modos sólo-parseq / sólo-glm; y que resolve(aliases) pliegue los
votos de tracks cosidos al superviviente.
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

import jersey_id as ji  # noqa: E402


class FakeEngine:
    """Motor OCR de prueba: devuelve (texto, conf) predefinidos por llamada.

    `results` es una lista de tuplas (texto, conf); la última se repite si se
    llama más veces. Cuenta las llamadas para verificar el ruteo del cascade.
    """

    def __init__(self, name, results):
        self.name = name
        self.device = "cpu"
        self._results = list(results)
        self.calls = 0

    def read(self, pil_img):
        self.calls += 1
        idx = min(self.calls - 1, len(self._results) - 1)
        return self._results[idx]


def _frame_and_bbox():
    """Frame sintético + bbox cuyo torso_crop supera min_crop_px (40)."""
    frame = np.zeros((500, 500, 3), dtype=np.uint8)
    bbox = [100, 100, 300, 400]   # 200x300 -> crop ~152x111
    return frame, bbox


def _ident(fast=None, strong=None, engine="cascade", roster=None, **kw):
    """JerseyIdentifier con motores inyectados (sin cargar modelos reales)."""
    return ji.JerseyIdentifier(
        roster_path=roster, engine=engine,
        fast_engine=fast, strong_engine=strong, **kw)


class TestCascadeRouting(unittest.TestCase):
    def test_parseq_seguro_no_gasta_glm(self):
        """PARSeq por encima de fast_accept_conf vota solo; GLM no se llama."""
        fast = FakeEngine("parseq", [("7", 0.9)])
        strong = FakeEngine("glm", [("99", 0.99)])
        ident = _ident(fast, strong)            # open-set: 7 es válido
        frame, bbox = _frame_and_bbox()
        for _ in range(3):
            ident.observe(1, frame, bbox)
        self.assertEqual(strong.calls, 0, "GLM no debe correr si PARSeq está seguro")
        self.assertEqual(fast.calls, 3)
        out = ident.resolve()
        self.assertEqual(out[1]["number"], 7)

    def test_escala_a_glm_si_parseq_duda(self):
        """PARSeq sin número válido / baja conf -> escala a GLM, que sí lee."""
        fast = FakeEngine("parseq", [("", 0.1)])     # sin dígitos
        strong = FakeEngine("glm", [("7", 0.9)])
        ident = _ident(fast, strong)
        frame, bbox = _frame_and_bbox()
        for _ in range(2):
            ident.observe(1, frame, bbox)
        self.assertEqual(strong.calls, 2, "GLM debe adjudicar cuando PARSeq duda")
        out = ident.resolve()
        self.assertEqual(out[1]["number"], 7)

    def test_bono_de_acuerdo(self):
        """Si PARSeq (dudoso) y GLM coinciden, el peso lleva el bono."""
        # fast 0.5 < accept 0.75 -> escala; ambos dicen 7.
        fast = FakeEngine("parseq", [("7", 0.5)])
        strong = FakeEngine("glm", [("7", 0.8)])
        ident = _ident(fast, strong)             # pesos 1.0, bono 0.5
        frame, bbox = _frame_and_bbox()
        ident.observe(1, frame, bbox)
        # w = conf_glm*1.0 + conf_parseq*1.0*0.5 = 0.8 + 0.25 = 1.05
        self.assertAlmostEqual(ident._votes[1][7], 1.05, places=5)

    def test_sin_acuerdo_sin_bono(self):
        """GLM lee, PARSeq no dio número -> peso = sólo el de GLM (sin bono)."""
        fast = FakeEngine("parseq", [("", 0.1)])
        strong = FakeEngine("glm", [("7", 0.8)])
        ident = _ident(fast, strong)
        frame, bbox = _frame_and_bbox()
        ident.observe(1, frame, bbox)
        self.assertAlmostEqual(ident._votes[1][7], 0.8, places=5)

    def test_bono_exige_lectura_creible_de_parseq(self):
        """Una lectura BASURA de PARSeq (conf < ocr_conf_min) que coincide con
        GLM por azar NO es confirmación: el peso queda sin bono."""
        fast = FakeEngine("parseq", [("7", 0.1)])    # 0.1 < ocr_conf_min 0.3
        strong = FakeEngine("glm", [("7", 0.8)])
        ident = _ident(fast, strong)
        frame, bbox = _frame_and_bbox()
        ident.observe(1, frame, bbox)
        self.assertAlmostEqual(ident._votes[1][7], 0.8, places=5,
                               msg="coincidencia con conf basura no debe sumar bono")

    def test_fallo_de_glm_no_quema_su_cuota(self):
        """Una excepción de GLM (OOM/driver) no debe consumir el cupo de
        escaladas del track: el siguiente intento puede volver a escalar."""
        class FlakyEngine(FakeEngine):
            def read(self, pil_img):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("hipo transitorio")
                return ("7", 0.9)

        fast = FakeEngine("parseq", [("", 0.0)])     # siempre escala
        strong = FlakyEngine("glm", [])
        ident = _ident(fast, strong, max_strong_per_track=1)
        frame, bbox = _frame_and_bbox()
        ident.observe(1, frame, bbox)    # GLM revienta -> cuota intacta
        ident.observe(1, frame, bbox)    # GLM reintenta y lee
        self.assertEqual(ident._votes[1][7], 0.9 * 1.0)
        self.assertEqual(ident._strong_obs[1], 1, "solo la lectura exitosa cuenta")

    def test_rescate_parseq_debil_a_media_confianza(self):
        """PARSeq dudoso pero válido y GLM no lee nada -> voto a media (0.5x)."""
        fast = FakeEngine("parseq", [("7", 0.5)])    # válido, < accept
        strong = FakeEngine("glm", [("", 0.0)])      # no aporta número
        ident = _ident(fast, strong)
        frame, bbox = _frame_and_bbox()
        ident.observe(1, frame, bbox)
        # etapa 3: conf*peso*0.5 = 0.5*1.0*0.5 = 0.25
        self.assertAlmostEqual(ident._votes[1][7], 0.25, places=5)

    def test_tope_de_escaladas_a_glm(self):
        """En cascade, GLM se topa con max_strong_per_track; PARSeq sigue libre."""
        fast = FakeEngine("parseq", [("", 0.0)])     # nunca da número -> escala
        strong = FakeEngine("glm", [("", 0.0)])
        ident = _ident(fast, strong, max_strong_per_track=2)
        frame, bbox = _frame_and_bbox()
        for _ in range(5):
            ident.observe(1, frame, bbox)
        self.assertEqual(fast.calls, 5, "PARSeq corre en cada observación")
        self.assertEqual(strong.calls, 2, "GLM se detiene en el tope de escaladas")


class TestRosterMatching(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False)
        json.dump({"team": "T", "players": {"7": "Ana", "12": "Bea"}}, self.tmp)
        self.tmp.close()

    def tearDown(self):
        os.unlink(self.tmp.name)

    def test_conjunto_cerrado_descarta_fuera_de_roster(self):
        """Un número que no está en el roster no acumula votos."""
        fast = FakeEngine("parseq", [("33", 0.95)])   # 33 no está en el roster
        strong = FakeEngine("glm", [("33", 0.95)])
        ident = _ident(fast, strong, roster=self.tmp.name)
        frame, bbox = _frame_and_bbox()
        for _ in range(3):
            ident.observe(1, frame, bbox)
        out = ident.resolve()
        self.assertIsNone(out[1]["number"])
        self.assertEqual(out[1]["name"], "desconocida")

    def test_conjunto_cerrado_nombra_del_roster(self):
        fast = FakeEngine("parseq", [("7", 0.9)])
        ident = _ident(fast, FakeEngine("glm", []), roster=self.tmp.name)
        frame, bbox = _frame_and_bbox()
        for _ in range(3):
            ident.observe(1, frame, bbox)
        out = ident.resolve()
        self.assertEqual(out[1]["number"], 7)
        self.assertEqual(out[1]["name"], "Ana")

    def test_best_number_prefiere_dos_digitos(self):
        ident = _ident(FakeEngine("p", []), FakeEngine("g", []))  # open-set
        self.assertEqual(ident._best_number("127"), 12)
        self.assertEqual(ident._best_number("7"), 7)
        self.assertIsNone(ident._best_number("sin numeros"))

    def test_open_set_acepta_1_a_99(self):
        ident = _ident(FakeEngine("p", []), FakeEngine("g", []))
        self.assertTrue(ident._is_valid(50))
        self.assertFalse(ident._is_valid(0))
        self.assertFalse(ident._is_valid(100))


class TestEngineModes(unittest.TestCase):
    def test_solo_parseq(self):
        fast = FakeEngine("parseq", [("9", 0.9)])
        ident = _ident(fast=fast, strong=None, engine="parseq")
        self.assertEqual(ident.engines, ["parseq"])
        frame, bbox = _frame_and_bbox()
        for _ in range(3):
            ident.observe(1, frame, bbox)
        self.assertEqual(ident.resolve()[1]["number"], 9)

    def test_solo_glm_corre_hasta_max_obs(self):
        """Sin PARSeq, GLM es el único lector y NO se limita a max_strong."""
        strong = FakeEngine("glm", [("9", 0.9)])
        ident = _ident(fast=None, strong=strong, engine="glm",
                       max_strong_per_track=2)
        self.assertEqual(ident.engines, ["glm"])
        frame, bbox = _frame_and_bbox()
        for _ in range(5):
            ident.observe(1, frame, bbox)
        self.assertEqual(strong.calls, 5, "en sólo-glm el tope es max_obs, no max_strong")
        self.assertEqual(ident.resolve()[1]["number"], 9)

    def test_engine_invalido_lanza(self):
        with self.assertRaises(ValueError):
            _ident(FakeEngine("p", []), FakeEngine("g", []), engine="bogus")


class TestResolveAliases(unittest.TestCase):
    def test_pliega_votos_de_tracks_cosidos(self):
        """resolve(aliases) suma los votos de un track fusionado al superviviente."""
        fast = FakeEngine("parseq", [("7", 0.9)])
        ident = _ident(fast, FakeEngine("glm", []))
        frame, bbox = _frame_and_bbox()
        # El track 2 acumula la evidencia...
        for _ in range(3):
            ident.observe(2, frame, bbox)
        # ...pero stitch_tracks lo cosió dentro del track 1.
        out = ident.resolve(aliases={2: 1})
        self.assertIn(1, out)
        self.assertNotIn(2, out)
        self.assertEqual(out[1]["number"], 7)
        self.assertEqual(out[1]["votes"], 3)

    def test_suma_evidencia_de_dos_fragmentos(self):
        """Dos fragmentos del mismo jugador suman peso al superviviente."""
        fast = FakeEngine("parseq", [("7", 0.9)])
        ident = _ident(fast, FakeEngine("glm", []), vote_threshold=2.0)
        frame, bbox = _frame_and_bbox()
        ident.observe(5, frame, bbox)              # 1 voto, peso 0.9
        ident.observe(8, frame, bbox)              # 1 voto, peso 0.9
        # Por separado ninguno llega a vote_threshold=2.0; cosidos sí (1.8 < 2.0
        # aún no, sumemos uno más en cada uno).
        ident.observe(5, frame, bbox)
        ident.observe(8, frame, bbox)             # ahora 4 votos * 0.9 = 3.6
        out = ident.resolve(aliases={8: 5})
        self.assertEqual(out[5]["number"], 7)
        self.assertEqual(out[5]["votes"], 4)
        self.assertAlmostEqual(out[5]["weight"], 3.6, places=5)


if __name__ == "__main__":
    unittest.main()
