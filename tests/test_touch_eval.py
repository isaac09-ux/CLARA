# -*- coding: utf-8 -*-
"""Tests de touch_eval (plan touch_machine v3, Fase B).

Corre:  .venv\\Scripts\\python.exe -m pytest tests/test_touch_eval.py
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import touch_eval as te  # noqa: E402


def _escribir(d, nombre, filas):
    p = os.path.join(d, nombre)
    with open(p, "w", encoding="utf-8") as f:
        for fila in filas:
            f.write(json.dumps(fila) + "\n")
    return p


class TestCargarVerdad(unittest.TestCase):
    def _base(self, etiquetas):
        with tempfile.TemporaryDirectory() as d:
            man = _escribir(d, "man.jsonl", [
                {"id": "scout_x:t0", "out": "scout_x", "frame": 100,
                 "fps": 30.0, "tier": "C", "vista": "detras"},
                {"id": "scout_x:neg0", "out": "scout_x", "frame": 900,
                 "fps": 30.0, "tier": "NEG", "vista": "detras"},
            ])
            eti = _escribir(d, "eti.jsonl", etiquetas)
            return te.cargar_verdad(man, eti)

    def test_join_normaliza_ids_y_clasifica(self):
        verdad, stats = self._base([
            {"id": "scout_x_t0", "contact": True, "contact_type": "play",
             "visibility": "clear"},
            {"id": "scout_x_neg0", "contact": False, "contact_type": "none",
             "visibility": "clear"},
        ])
        filas = verdad["scout_x"]
        self.assertEqual(len(filas), 2)
        self.assertEqual(sum(f["y"] for f in filas), 1)

    def test_junk_cuenta_como_negativo(self):
        verdad, _ = self._base([
            {"id": "scout_x_t0", "contact": True, "contact_type": "junk",
             "visibility": "clear"},
            {"id": "scout_x_neg0", "contact": True, "contact_type": "play",
             "visibility": "clear"},
        ])
        por_frame = {f["frame"]: f["y"] for f in verdad["scout_x"]}
        self.assertEqual(por_frame[100], 0)   # junk NO es juego
        self.assertEqual(por_frame[900], 1)

    def test_poor_se_excluye_y_reporta(self):
        verdad, stats = self._base([
            {"id": "scout_x_t0", "contact": True, "contact_type": "play",
             "visibility": "poor"},
            {"id": "scout_x_neg0", "contact": True, "contact_type": "play",
             "visibility": "clear"},
        ])
        self.assertEqual(stats["n_poor"], 1)
        self.assertEqual(len(verdad["scout_x"]), 1)

    def test_cero_positivos_falla_ruidosamente(self):
        with self.assertRaises(SystemExit) as cm:
            self._base([
                {"id": "scout_x_t0", "contact": True, "contact_type": "hard",
                 "visibility": "clear"},
                {"id": "scout_x_neg0", "contact": False,
                 "contact_type": "none", "visibility": "clear"},
            ])
        self.assertIn("hard", str(cm.exception))  # vocabulario real impreso


class TestEvaluarTouchSet(unittest.TestCase):
    def test_matching_en_segundos_con_fps_distintos(self):
        # label a frame 60 @ 30fps = 2.0s; pred a frame 120 @ 60fps = 2.0s
        filas = [{"frame": 60, "fps": 30.0, "vista": "v", "y": 1}]
        r = te.evaluar_touch_set([120], 60.0, filas)
        self.assertEqual(r["tp"], 1)

    def test_borde_de_tolerancia(self):
        filas = [{"frame": 0, "fps": 30.0, "vista": "v", "y": 1}]
        dentro = te.evaluar_touch_set([9], 30.0, filas)    # 0.30s exacto
        fuera = te.evaluar_touch_set([10], 30.0, filas)    # 0.33s
        self.assertEqual(dentro["tp"], 1)
        self.assertEqual(fuera["tp"], 0)
        self.assertEqual(fuera["fn"], 1)

    def test_greedy_uno_a_uno(self):
        # dos labels cerca de UNA sola predicción: solo una puede ser TP
        filas = [{"frame": 30, "fps": 30.0, "vista": "v", "y": 1},
                 {"frame": 33, "fps": 30.0, "vista": "v", "y": 1}]
        r = te.evaluar_touch_set([31], 30.0, filas)
        self.assertEqual(r["tp"], 1)
        self.assertEqual(r["fn"], 1)

    def test_negativo_matcheado_es_fp(self):
        filas = [{"frame": 30, "fps": 30.0, "vista": "v", "y": 0}]
        r = te.evaluar_touch_set([30], 30.0, filas)
        self.assertEqual(r["fp"], 1)
        self.assertEqual(r["tp"], 0)

    def test_umbral_laxo_domina_en_seleccion(self):
        """Simula el sweep: el combo que ve el toque débil gana en F1."""
        filas = [{"frame": 30, "fps": 30.0, "vista": "v", "y": 1},
                 {"frame": 300, "fps": 30.0, "vista": "v", "y": 1}]
        estricto = te.evaluar_touch_set([30], 30.0, filas)       # ve 1 de 2
        laxo = te.evaluar_touch_set([30, 300], 30.0, filas)      # ve 2 de 2
        self.assertGreater(laxo["f1"], estricto["f1"])


if __name__ == "__main__":
    unittest.main()
