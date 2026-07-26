"""Tests de video_judge.py (P0, plan 2026-07-21).

Blindan: el contrato estricto del dictamen (un {"contact": "false"} jamás
cuenta como contacto), la extracción de JSON en TODAS las parts, los retries
de transitorios HTTP con backoff, el parser estricto de --marcar, y el cierre
del lote SOLO con la muestra obligatoria completa (el hueco de la marca
única, cerrado). Correr:
    pytest tests/test_video_judge.py
"""
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import video_judge as vj  # noqa: E402


class TestValidarDictamen(unittest.TestCase):
    def _d(self, **kw):
        base = {"contact": True, "contact_type": "hard", "action": "attack",
                "description": "x"}
        base.update(kw)
        return base

    def test_valido_con_contacto(self):
        v, razon = vj.validar_dictamen(self._d())
        self.assertIsNone(razon)
        self.assertTrue(v["contact"])

    def test_valido_sin_contacto(self):
        v, razon = vj.validar_dictamen(
            self._d(contact=False, contact_type="none", action="none"))
        self.assertIsNone(razon)

    def test_bool_como_string_rechazado(self):
        v, razon = vj.validar_dictamen(self._d(contact="false"))
        self.assertIsNone(v)
        self.assertEqual(razon, "contact_no_booleano")

    def test_int_no_es_bool(self):
        _, razon = vj.validar_dictamen(self._d(contact=1))
        self.assertEqual(razon, "contact_no_booleano")

    def test_enums_desconocidos(self):
        _, razon = vj.validar_dictamen(self._d(contact_type="grazed"))
        self.assertEqual(razon, "contact_type_invalido")
        _, razon = vj.validar_dictamen(self._d(action="tip"))
        self.assertEqual(razon, "action_invalida")

    def test_inconsistente_sin_contacto(self):
        _, razon = vj.validar_dictamen(
            self._d(contact=False, contact_type="soft", action="none"))
        self.assertEqual(razon, "dictamen_inconsistente_sin_contacto")

    def test_no_objeto(self):
        _, razon = vj.validar_dictamen("hubo contacto")
        self.assertEqual(razon, "dictamen_no_es_objeto")

    # ── visibility (prompt v3, reforma judicial 2026-07-26) ──
    def test_visibility_valida(self):
        for vis in ("clear", "partial", "poor"):
            v, razon = vj.validar_dictamen(self._d(visibility=vis))
            self.assertIsNone(razon)
            self.assertEqual(v["visibility"], vis)

    def test_visibility_invalida_rechazada(self):
        _, razon = vj.validar_dictamen(self._d(visibility="borroso"))
        self.assertEqual(razon, "visibility_invalida")

    def test_visibility_ausente_compat_v2(self):
        # findings v2 (sin visibility) siguen validando — compat de replays
        v, razon = vj.validar_dictamen(self._d())
        self.assertIsNone(razon)
        self.assertNotIn("visibility", v)

    def test_prompt_v3_pregunta_toque_de_juego(self):
        self.assertEqual(vj.PROMPT_VERSION, "v3")
        self.assertIn("TOQUE DE JUEGO", vj.PROMPT)
        self.assertIn("botes pre-saque", vj.PROMPT)
        self.assertIn("visibility", vj.PROMPT)

    def test_description_invalida(self):
        _, razon = vj.validar_dictamen(self._d(description=None))
        self.assertEqual(razon, "description_invalida")


class TestExtraerJson(unittest.TestCase):
    def _resp(self, parts):
        return {"candidates": [{"content": {"parts": parts}}]}

    def test_json_en_part_posterior(self):
        d = self._resp([{"text": "razonamiento sin json"},
                        {"text": ' {"contact": true} '}])
        self.assertEqual(vj._extraer_json_de_respuesta(d), {"contact": True})

    def test_sin_json(self):
        self.assertIsNone(
            vj._extraer_json_de_respuesta(self._resp([{"text": "nada"}])))

    def test_respuesta_vacia(self):
        self.assertIsNone(vj._extraer_json_de_respuesta({}))

    def test_json_truncado(self):
        d = self._resp([{"text": '{"contact": tru'}])
        self.assertIsNone(vj._extraer_json_de_respuesta(d))


class _Resp:
    def __init__(self, cuerpo):
        self._b = json.dumps(cuerpo).encode()

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _resp_dictamen(dictamen):
    return _Resp({"candidates": [{"content": {"parts": [
        {"text": json.dumps(dictamen)}]}}]})


class TestJuzgarClipRetries(unittest.TestCase):
    def setUp(self):
        f = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        f.write(b"fake-clip")
        f.close()
        self.ruta = Path(f.name)

    def tearDown(self):
        os.unlink(self.ruta)

    def _http_error(self, code):
        return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(b""))

    def _correr(self, secuencia):
        def urlopen(req, timeout=0):
            r = secuencia.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        with mock.patch("urllib.request.urlopen", urlopen), \
                mock.patch.object(vj.time, "sleep") as sl, \
                mock.patch.object(vj.random, "uniform", return_value=0):
            d = vj.juzgar_clip(self.ruta, "modelo", "key")
        return d, sl

    def test_503_y_500_reintentan_y_recuperan(self):
        ok = {"contact": True, "contact_type": "hard", "action": "serve",
              "description": "saque"}
        d, sl = self._correr([self._http_error(503), self._http_error(500),
                              _resp_dictamen(ok)])
        self.assertTrue(d.get("contact"))
        self.assertEqual(sl.call_count, 2)

    def test_404_no_reintenta(self):
        d, sl = self._correr([self._http_error(404)])
        self.assertEqual(d.get("error"), "HTTP 404")
        self.assertEqual(sl.call_count, 0)

    def test_dictamen_invalido_es_error_reintentable(self):
        malo = {"contact": "false", "contact_type": "none", "action": "none",
                "description": "x"}
        d, _ = self._correr([_resp_dictamen(malo)])
        self.assertEqual(d.get("error"),
                         "dictamen_invalido:contact_no_booleano")
        self.assertNotIn("contact", d)

    def test_respuesta_sin_json_es_error(self):
        d, _ = self._correr([_Resp({"candidates": [{"content": {"parts": [
            {"text": "puro razonamiento"}]}}]})])
        self.assertEqual(d.get("error"), "sin_json_en_respuesta")


class TestParsearMarcas(unittest.TestCase):
    def test_feliz(self):
        self.assertEqual(vj._parsear_marcas("a=s, b=n,c=d"),
                         {"a": "s", "b": "n", "c": "d"})

    def test_par_sin_igual(self):
        with self.assertRaises(SystemExit):
            vj._parsear_marcas("a=s,b")

    def test_id_duplicado(self):
        with self.assertRaises(SystemExit):
            vj._parsear_marcas("a=s,a=n")

    def test_valor_invalido(self):
        with self.assertRaises(SystemExit):
            vj._parsear_marcas("a=si")

    def test_vacio(self):
        with self.assertRaises(SystemExit):
            vj._parsear_marcas(",,")


def _hallazgo(wid, frame, tipo_contacto):
    return {"window_id": wid, "tipo": "sonda", "frame": frame,
            "juez": {"contact": True, "contact_type": tipo_contacto,
                     "action": "set" if tipo_contacto == "soft" else "attack",
                     "description": "x", "ms": 100}}


class TestMuestraObligatoria(unittest.TestCase):
    """P0.2 end-to-end: una sola marca NO aprueba; completar la muestra sí."""

    def _preparar(self, tmp):
        out_dir = Path(tmp)
        salida = out_dir / "video_judge_findings.json"
        findings = {"audited_run_id": "r", "windows": [
            {"window_id": "control_f1", "tipo": "control", "frame": 1,
             "juez": {"contact": True, "contact_type": "hard",
                      "action": "serve", "description": "c", "ms": 1}},
            _hallazgo("sonda_f10", 10, "soft"),
            _hallazgo("sonda_f20", 20, "hard"),
        ]}
        salida.write_text(json.dumps(findings), encoding="utf-8")
        return out_dir, salida

    def test_seleccion_es_determinista_y_prioriza_soft(self):
        hallazgos = [_hallazgo(f"sonda_f{i}", i, "soft") for i in range(10)]
        req = vj.seleccionar_muestra_review(hallazgos)
        self.assertEqual(req, vj.seleccionar_muestra_review(hallazgos))
        self.assertLessEqual(len(req), vj.MAX_REVIEW)
        self.assertTrue(all(w.startswith("sonda_") for w in req))

    def test_marca_unica_no_cierra_lote(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, salida = self._preparar(tmp)
            vj.revisar(out_dir, salida, vj.MAX_REVIEW, "test",
                       marcas={"sonda_f10": "s"})
            f = json.loads(salida.read_text(encoding="utf-8"))
            self.assertNotIn("human_verification", f)
            self.assertEqual(f["review_policy"]["version"], "v2")
            self.assertEqual(sorted(f["review_policy"]["required_window_ids"]),
                             ["sonda_f10", "sonda_f20"])

    def test_muestra_completa_cierra_lote(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, salida = self._preparar(tmp)
            vj.revisar(out_dir, salida, vj.MAX_REVIEW, "test",
                       marcas={"sonda_f10": "s"})
            vj.revisar(out_dir, salida, vj.MAX_REVIEW, "test",
                       marcas={"sonda_f20": "d"})
            f = json.loads(salida.read_text(encoding="utf-8"))
            hv = f["human_verification"]
            self.assertTrue(hv["sample_complete"])
            self.assertTrue(hv["sample_pass"])       # d no tumba
            self.assertEqual(hv["n_dudoso"], 1)
            self.assertEqual(hv["review_policy_version"], "v2")

    def test_n_tumba_el_lote_completo(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, salida = self._preparar(tmp)
            vj.revisar(out_dir, salida, vj.MAX_REVIEW, "test",
                       marcas={"sonda_f10": "s", "sonda_f20": "n"})
            f = json.loads(salida.read_text(encoding="utf-8"))
            self.assertFalse(f["human_verification"]["sample_pass"])


class TestFingerprintV2(unittest.TestCase):
    def test_mover_no_invalida_reemplazar_si(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "v.mp4"
            a.write_bytes(b"contenido-del-video" * 1000)
            fp1 = vj._video_fingerprint(a)
            self.assertTrue(fp1.startswith("sv2-"))
            b = Path(tmp) / "sub"
            b.mkdir()
            movido = b / "renombrado.mp4"
            a.rename(movido)
            self.assertEqual(vj._video_fingerprint(movido), fp1)  # mover ≠ otro
            movido.write_bytes(b"OTRO-contenido-mismo??" * 1000)
            self.assertNotEqual(vj._video_fingerprint(movido), fp1)


if __name__ == "__main__":
    unittest.main()
