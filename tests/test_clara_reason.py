"""Tests de clara_reason.py (capa de razonamiento vía Ollama).

Solo dependen de la stdlib (clara_reason no importa cv2/torch a nivel módulo;
device_utils solo bajo __main__ y cv2 solo dentro de extraer_keyframes — estos
tests NO llaman main() ni extraer_keyframes). Correr:
    python -m unittest tests.test_clara_reason
    pytest tests/test_clara_reason.py

Blindan: el resumen de métricas (base vs ENRIQUECIDO con toques/pose), el
presupuesto de tokens, la carga con preferencia del *_enriched.json hermano,
la ingesta tolerante del análisis previo de CLARA-VLM (destilación), el guard
de payload de Ollama sin 'message' y el gate de visión para keyframes.
"""
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import clara_reason as cr  # noqa: E402


def mk_scouting(n_tracks=3, enriched=True, identities=None):
    """Fixture al estilo de out/val_full30s: base de clara + (opcional) los
    campos del enriquecido de touch_machine. identities: {tid: dorsal}."""
    identities = identities or {}
    tracks = []
    for i in range(1, n_tracks + 1):
        ident = ({"number": identities[i], "name": f"#{identities[i]}",
                  "confidence": 0.9, "votes": 5, "weight": 3.0}
                 if i in identities else None)
        tracks.append({
            "id": i, "samples": 100, "seconds_tracked": 25.0 + i,
            "reliability": "alta", "distance_m": 30.0 - i,
            "avg_speed_m_per_s": 1.2, "side": "A" if i % 2 else "B",
            "team": "A" if i % 2 else "B", "dominant_zone": "A4",
            "zone_profile_pct": {"A4": 60, "A3": 25, "A2": 10, "A5": 5},
            "avg_court_pos_m": [3.456, 7.891],
            "pose_stats": {"samples_with_pose": 40,
                           "torso_lean_deg_avg": 22.5,
                           "torso_lean_deg_max": 61.0,
                           "stance_width_px_avg": 55.1,
                           "knee_flexion_deg_avg": 150.2},
            "identity": ident,
        })
    d = {
        "clara_version": "0.8", "video": "clip.mp4", "duration_s": 30.0,
        "fps": 60.0, "pixels_per_meter": 40, "court_size_m": [9, 18],
        "half_court": False, "quality_score": 84,
        "quality_breakdown": {"tracks": "20/30"},
        "ball_detection_rate": 0.52,
        "zone_visits_total": {"A4": 50, "A3": 30, "B2": 40, "B6": 20},
        "play_summary": {"n_rallies": 1, "n_serves": 1, "avg_rally_s": 29.9},
        "ball_trajectory": [[i, 1.0, 2.0] for i in range(100)],
        "rallies": [{"start_frame": 0, "end_frame": 1700,
                     "duration_s": 29.9, "serve_side": "B"}],
        "tracks": tracks,
    }
    if enriched:
        d["touch_machine_version"] = "0.1"
        d["touches"] = (
            [{"frame": 100, "track_id": 1, "player_distance_m": 1.0},
             {"frame": 150, "track_id": 1, "player_distance_m": 2.0},
             {"frame": 200, "track_id": 2, "player_distance_m": 0.5},
             {"frame": 250, "track_id": None, "player_distance_m": 4.0}])
        d["touch_rallies"] = [
            {"id": 0, "start_frame": 100, "end_frame": 250, "duration_s": 2.5,
             "n_touches": 4, "touches_by_player": {"1": 2, "2": 1}},
        ]
    return d


class TestResumirMetricas(unittest.TestCase):
    def test_base_sin_enriquecido_no_truena(self):
        m = cr.resumir_metricas(mk_scouting(enriched=False))
        self.assertNotIn("toques", m)
        self.assertEqual(m["n_tracks"], 3)
        # señales extra por track presentes
        t0 = m["tracks"][0]
        self.assertIn("seg_seguido", t0)
        self.assertIn("zonas_pct", t0)
        self.assertEqual(len(t0["zonas_pct"]), 3)
        self.assertIn("pose", t0)
        self.assertEqual(t0["pose"]["torso"], 22.5)
        self.assertEqual(t0["pos_m"], [3.5, 7.9])

    def test_enriquecido_incluye_toques(self):
        m = cr.resumir_metricas(mk_scouting())
        tq = m["toques"]
        self.assertEqual(tq["toques_por_jugadora"], {"1": 2, "2": 1})
        self.assertEqual(tq["toques_sin_atribuir"], 1)
        self.assertEqual(len(tq["secuencias_rally"]), 1)
        sec = tq["secuencias_rally"][0]
        self.assertEqual(sec["n"], 4)
        # claves normalizadas a str (touch_rallies usa str, touches usa int)
        self.assertEqual(sec["por_jugadora"], {"1": 2, "2": 1})

    def test_roster_etiqueta_toques(self):
        d = mk_scouting(identities={1: 9})
        m = cr.resumir_metricas(d, roster={9: "Ana"})
        self.assertIn("#9 Ana", m["toques"]["toques_por_jugadora"])
        # el track 2 no se identificó: conserva su id de tracking
        self.assertIn("2", m["toques"]["toques_por_jugadora"])

    def test_dorsal_sin_roster_etiqueta_numero(self):
        d = mk_scouting(identities={1: 12})
        m = cr.resumir_metricas(d)
        self.assertIn("#12", m["toques"]["toques_por_jugadora"])

    def test_presupuesto_de_tokens(self):
        # 30 tracks y 20 rallies: los topes deben mantener el resumen acotado.
        d = mk_scouting(n_tracks=30)
        d["touch_rallies"] = [dict(d["touch_rallies"][0], id=i)
                              for i in range(20)]
        m = cr.resumir_metricas(d)
        self.assertLessEqual(len(m["tracks"]), 14)
        self.assertLessEqual(len(m["toques"]["secuencias_rally"]), 8)
        s = json.dumps(m, ensure_ascii=False)
        self.assertLess(len(s), 12000,   # ~3k tokens de techo duro
                        f"resumen demasiado grande: {len(s)} chars")

    def test_sin_pose_omite_bloque(self):
        d = mk_scouting(enriched=False)
        for t in d["tracks"]:
            t["pose_stats"] = None
        m = cr.resumir_metricas(d)
        self.assertNotIn("pose", m["tracks"][0])


class TestCargarScouting(unittest.TestCase):
    def test_prefiere_enriquecido_hermano(self):
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "scouting_data.json")
            enr = os.path.join(td, "scouting_data_enriched.json")
            json.dump({"video": "base"}, open(base, "w"))
            json.dump({"video": "enr"}, open(enr, "w"))
            data, usado = cr.cargar_scouting(base)
            self.assertEqual(data["video"], "enr")
            self.assertTrue(str(usado).endswith("_enriched.json"))

    def test_enriquecido_directo_sin_doble_resolucion(self):
        with tempfile.TemporaryDirectory() as td:
            enr = os.path.join(td, "scouting_data_enriched.json")
            json.dump({"video": "enr"}, open(enr, "w"))
            data, usado = cr.cargar_scouting(enr)
            self.assertEqual(data["video"], "enr")

    def test_sin_hermano_usa_el_dado(self):
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "scouting_data.json")
            json.dump({"video": "base"}, open(base, "w"))
            data, usado = cr.cargar_scouting(base)
            self.assertEqual(data["video"], "base")


class TestCargarVlmPrevio(unittest.TestCase):
    def test_sobre_completo(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "clip_scouting.json")
            json.dump({"source": "CLARA-VLM", "clip_id": "clip.mp4",
                       "metadata": {"model": "gemini-3-pro"},
                       "scouting": {"resumen_general": "x"}}, open(p, "w"))
            v = cr.cargar_vlm_previo(p)
            self.assertEqual(v["clip_id"], "clip.mp4")
            self.assertEqual(v["model"], "gemini-3-pro")
            self.assertEqual(v["scouting"], {"resumen_general": "x"})

    def test_scouting_pelado_y_drift(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "x.json")
            json.dump({"resumen_general": "pelado"}, open(p, "w"))
            v = cr.cargar_vlm_previo(p)
            self.assertEqual(v["scouting"]["resumen_general"], "pelado")
            self.assertIsNone(v["clip_id"])

    def test_json_invalido_aborta_claro(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "roto.json")
            open(p, "w").write("{no json")
            with self.assertRaises(SystemExit):
                cr.cargar_vlm_previo(p)


class TestOllamaChat(unittest.TestCase):
    def _fake_response(self, payload):
        class R(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return R(json.dumps(payload).encode())

    def test_payload_sin_message_aborta_con_snippet(self):
        with mock.patch.object(cr.urllib.request, "urlopen",
                               return_value=self._fake_response(
                                   {"error": "modelo no disponible"})):
            with self.assertRaises(SystemExit) as cm:
                cr.ollama_chat("http://x", None, "m",
                               [{"role": "user", "content": "hola"}])
            self.assertIn("modelo no disponible", str(cm.exception))

    def test_payload_normal_devuelve_contenido(self):
        with mock.patch.object(cr.urllib.request, "urlopen",
                               return_value=self._fake_response(
                                   {"message": {"content": "{\"ok\":1}"}})):
            out = cr.ollama_chat("http://x", None, "m",
                                 [{"role": "user", "content": "hola"}])
            self.assertEqual(out, '{"ok":1}')


class TestLMStudioChat(unittest.TestCase):
    def _fake_response(self, payload):
        class R(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return R(json.dumps(payload).encode())

    def test_payload_normal_devuelve_contenido(self):
        with mock.patch.object(cr.urllib.request, "urlopen",
                               return_value=self._fake_response(
                                   {"choices": [{"message": {
                                       "content": "{\"ok\":1}"}}]})):
            out = cr.lmstudio_chat("http://x", None, "m",
                                   [{"role": "user", "content": "hola"}])
            self.assertEqual(out, '{"ok":1}')

    def test_payload_sin_choices_aborta_con_snippet(self):
        with mock.patch.object(cr.urllib.request, "urlopen",
                               return_value=self._fake_response(
                                   {"error": "sin modelo cargado"})):
            with self.assertRaises(SystemExit) as cm:
                cr.lmstudio_chat("http://x", None, "m",
                                 [{"role": "user", "content": "hola"}])
            self.assertIn("sin modelo cargado", str(cm.exception))

    def test_schema_viaja_como_response_format(self):
        capturado = {}

        def fake_urlopen(req, timeout=None):
            capturado["body"] = json.loads(req.data)
            return self._fake_response(
                {"choices": [{"message": {"content": "{}"}}]})

        with mock.patch.object(cr.urllib.request, "urlopen", fake_urlopen):
            cr.lmstudio_chat("http://x", None, "m",
                             [{"role": "user", "content": "hola"}],
                             schema={"type": "object"})
        rf = capturado["body"]["response_format"]
        self.assertEqual(rf["type"], "json_schema")
        self.assertEqual(rf["json_schema"]["schema"], {"type": "object"})

    def test_modelo_cargado_filtra_por_state(self):
        with mock.patch.object(cr.urllib.request, "urlopen",
                               return_value=self._fake_response(
                                   {"data": [
                                       {"id": "emb", "type": "embeddings",
                                        "state": "loaded"},
                                       {"id": "qwen3.5", "type": "llm",
                                        "state": "loaded"},
                                       {"id": "gemma-4-12b", "type": "vlm",
                                        "state": "not-loaded"}]})):
            self.assertEqual(cr.lmstudio_modelo_cargado("http://x"),
                             ("qwen3.5", "llm"))


class TestStripThink(unittest.TestCase):
    def test_quita_bloque_think(self):
        raw = "<think>hmm dorsales...</think>\n{\"ok\": 1}"
        self.assertEqual(cr._try_parse_json(raw), {"ok": 1})

    def test_think_sin_cierre_no_revienta(self):
        self.assertIsNone(cr._try_parse_json("<think>a medias"))

    def test_sin_think_intacto(self):
        self.assertEqual(cr._strip_think('{"ok": 1}'), '{"ok": 1}')


class TestGateVision(unittest.TestCase):
    def test_keyframes_con_default_de_texto_aborta(self):
        with self.assertRaises(SystemExit):
            cr.validar_modelo_vision(cr.DEFAULT_MODEL, 4, model_explicit=False)

    def test_keyframes_con_modelo_explicito_pasa(self):
        cr.validar_modelo_vision("qwen2.5-vl", 4, model_explicit=True)

    def test_sin_keyframes_no_exige_nada(self):
        cr.validar_modelo_vision(cr.DEFAULT_MODEL, 0, model_explicit=False)


class TestMismoClip(unittest.TestCase):
    def test_stem_vs_nombre_con_extension(self):
        # clara_vlm escribe el STEM; clara.py guarda el nombre con extensión.
        self.assertTrue(cr._mismo_clip("clip_30s_1080p", "clip_30s_1080p.mp4"))
        self.assertTrue(cr._mismo_clip("clip.mp4", "clip.mp4"))

    def test_clips_distintos(self):
        self.assertFalse(cr._mismo_clip("clip_a", "clip_b.mp4"))
        self.assertFalse(cr._mismo_clip(None, "clip.mp4"))
        self.assertFalse(cr._mismo_clip("clip.mp4", ""))


class TestCargarRoster(unittest.TestCase):
    def test_formato_players_y_plano(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = os.path.join(td, "r1.json")
            json.dump({"players": {"9": "Ana", "x": "mala"}}, open(p1, "w"))
            self.assertEqual(cr.cargar_roster(p1), {9: "Ana"})
            p2 = os.path.join(td, "r2.json")
            json.dump({"7": "Eva"}, open(p2, "w"))
            self.assertEqual(cr.cargar_roster(p2), {7: "Eva"})


if __name__ == "__main__":
    unittest.main()
