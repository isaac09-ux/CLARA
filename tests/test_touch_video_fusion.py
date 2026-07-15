"""Tests de touch_video_fusion.py (fusión juez-de-video, docs/touch_video_fusion.md).

Solo dependen de la stdlib + numpy/scipy (vía touch_machine en los de
integración). Correr:
    pytest tests/test_touch_video_fusion.py

Blindan: el passthrough idéntico ante CADA candado fail-closed, el contrato
exacto de la fila video_recovered (track_id=None, sin label, sin
contact_confidence, sin img_x/accel), la invariante toque_idx (la lista
filtrada track_id!=None no cambia), la idempotencia por window_id, el
anti-doble-conteo, el techo max_add, y que el camino de touch_machine SIN
--video-fusion no gana claves nuevas.
"""
import copy
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import touch_video_fusion as tvf  # noqa: E402

RUN_ID = "750f5464fa0a0398"
FPS = 60.0


def mk_touches():
    """3 toques del detector, uno atribuido con label geometrico."""
    return [
        {"frame": 100, "img_x": 10.0, "img_y": 20.0, "accel": 5.0,
         "accel_z": 1.5, "is_interpolated": False, "track_id": 7,
         "player_distance_m": 1.1, "court_x": 4.0, "court_y": 16.5,
         "rally_id": 0, "seq_in_rally": 0,
         "label": "serve", "label_source": "heuristic_pos"},
        {"frame": 400, "img_x": 11.0, "img_y": 21.0, "accel": 6.0,
         "accel_z": 2.0, "is_interpolated": False, "track_id": None,
         "player_distance_m": None, "rally_id": 0, "seq_in_rally": 1},
        {"frame": 900, "img_x": 12.0, "img_y": 22.0, "accel": 7.0,
         "accel_z": 2.5, "is_interpolated": True, "track_id": 3,
         "player_distance_m": 0.8, "court_x": 5.0, "court_y": 3.0,
         "rally_id": 1, "seq_in_rally": 0},
    ]


def mk_rallies():
    return [{"id": 0, "start_frame": 100, "end_frame": 500},
            {"id": 1, "start_frame": 850, "end_frame": 1000}]


def mk_findings(*, run_id=RUN_ID, n_controls=12, sens_ok=True,
                verificado=True, sample_pass=True):
    """Findings sintetico: n_controls controles (el 1o en f100 casa con un
    toque real y contact=True; el 2o en f400 casa y contact=False — el falso
    negativo del juez es dato, no descarte; el resto no casa con toques) + 2
    sondas con contacto (1 soft revisada 's', 1 hard no revisada) + 1 sonda
    sin contacto. Con sens_ok=False todos los controles dan contact=False."""
    windows = []
    frames_ctrl = [100, 400] + [110 + i for i in range(max(0, n_controls - 2))]
    for i, fr in enumerate(frames_ctrl[:n_controls]):
        contact = sens_ok and i != 1     # solo el 2o es falso negativo
        windows.append({"window_id": f"control_f{fr}", "tipo": "control",
                        "frame": fr, "seq": 0,
                        "juez": {"contact": contact, "contact_type": "hard",
                                 "action": "attack", "description": "x",
                                 "ms": 100}})
    windows += [
        {"window_id": "sonda_f2000", "tipo": "sonda", "frame": 2000,
         "ball_court_x": 3.4, "ball_court_y": 6.0,
         "candidates": [{"track_id": 17, "dist_m": 0.92},
                        {"track_id": 4, "dist_m": 1.4}],
         "review": "s",
         "juez": {"contact": True, "contact_type": "soft", "action": "set",
                  "description": "colocada", "ms": 2692}},
        {"window_id": "sonda_f3000", "tipo": "sonda", "frame": 3000,
         "juez": {"contact": True, "contact_type": "hard", "action": "attack",
                  "description": "remate", "ms": 1500}},
        {"window_id": "sonda_f4000", "tipo": "sonda", "frame": 4000,
         "juez": {"contact": False, "contact_type": "none", "action": "none",
                  "description": "nada", "ms": 900}},
    ]
    f = {"video_judge_version": "0.1", "model": "gemini-flash-lite-latest",
         "prompt_version": "v2", "audited_run_id": run_id,
         "params": {"radio_m": 1.5, "ventana_f": 90, "sep_min_f": 240,
                    "max_probes": 15},
         "windows": windows}
    if verificado:
        f["human_verification"] = {"reviewed_window_ids": ["sonda_f2000"],
                                   "n_ok": 1, "n_fail": 0 if sample_pass else 1,
                                   "n_dudoso": 0, "sample_pass": sample_pass,
                                   "reviewer": "test", "date": "2026-07-14"}
    return f


def fuse(touches=None, findings=None, **kw):
    kw.setdefault("run_id", RUN_ID)
    kw.setdefault("rallies", mk_rallies())
    kw.setdefault("enable", True)
    return tvf.fuse_video_touches(
        touches if touches is not None else mk_touches(),
        findings if findings is not None else mk_findings(), FPS, **kw)


class TestCandadosFailClosed(unittest.TestCase):
    """Cada candado: passthrough IDENTICO (claves y orden), 0 filas, reason."""

    def _assert_passthrough(self, out, diag, reason, original):
        self.assertEqual(out, original)
        self.assertIsNot(out, original)          # copia, no alias
        self.assertEqual(diag["reason"], reason)
        self.assertFalse(diag["applied"])
        self.assertEqual(diag["n_recuperados"], 0)
        self.assertEqual(diag["n_descartados"], 0)

    def test_disabled(self):
        orig = mk_touches()
        out, diag = fuse(copy.deepcopy(orig), enable=False)
        self._assert_passthrough(out, diag, "disabled", orig)

    def test_no_findings(self):
        orig = mk_touches()
        out, diag = fuse(copy.deepcopy(orig), findings={})
        self._assert_passthrough(out, diag, "no_findings", orig)

    def test_run_mismatch(self):
        orig = mk_touches()
        out, diag = fuse(copy.deepcopy(orig),
                         findings=mk_findings(run_id="otro_regimen_0000"))
        self._assert_passthrough(out, diag, "run_mismatch", orig)

    def test_run_mismatch_sin_run_id_local(self):
        # Sin run_id del scouting tampoco se fusiona (nunca adivinar).
        orig = mk_touches()
        out, diag = fuse(copy.deepcopy(orig), run_id=None)
        self._assert_passthrough(out, diag, "run_mismatch", orig)

    def test_sensitivity_low_por_tasa(self):
        orig = mk_touches()
        out, diag = fuse(copy.deepcopy(orig), findings=mk_findings(sens_ok=False))
        self._assert_passthrough(out, diag, "sensitivity_low", orig)
        self.assertEqual(diag["sensibilidad_controles"], 0.0)

    def test_sensitivity_low_por_pocos_controles(self):
        orig = mk_touches()
        out, diag = fuse(copy.deepcopy(orig), findings=mk_findings(n_controls=5))
        self._assert_passthrough(out, diag, "sensitivity_low", orig)

    def test_sample_not_verified(self):
        orig = mk_touches()
        out, diag = fuse(copy.deepcopy(orig),
                         findings=mk_findings(verificado=False))
        self._assert_passthrough(out, diag, "sample_not_verified", orig)

    def test_human_sample_failed(self):
        orig = mk_touches()
        out, diag = fuse(copy.deepcopy(orig),
                         findings=mk_findings(sample_pass=False))
        self._assert_passthrough(out, diag, "human_sample_failed", orig)


class TestInsercion(unittest.TestCase):
    def test_contrato_de_fila_recuperada(self):
        out, diag = fuse()
        self.assertEqual(diag["reason"], "ok")
        self.assertTrue(diag["applied"] and diag["reliable"])
        recs = [t for t in out if t.get("source") == "video_recovered"]
        self.assertEqual(len(recs), 2)
        self.assertEqual(diag["n_recuperados"], 2)

        r = next(t for t in recs if t["vjudge_window_id"] == "sonda_f2000")
        self.assertIsNone(r["track_id"])
        self.assertTrue(r["video_recovered"] and r["is_interpolated"])
        self.assertEqual(r["frame_precision"], "window_1.5s")
        self.assertEqual(r["attribution_basis"], "none")
        self.assertEqual(r["vjudge_contact_type"], "soft")
        self.assertEqual(r["vjudge_action"], "set")
        self.assertEqual(r["vjudge_action_reliability"], "approximate")
        self.assertEqual(r["vjudge_nearest_track_id"], 17)
        self.assertEqual(r["vjudge_nearest_dist_m"], 0.92)
        self.assertTrue(r["vjudge_human_verified"])
        self.assertEqual(r["court_x"], 3.4)
        # la sonda sin ball_court ni candidates: claves AUSENTES, no None.
        r2 = next(t for t in recs if t["vjudge_window_id"] == "sonda_f3000")
        self.assertNotIn("court_x", r2)
        self.assertNotIn("vjudge_nearest_track_id", r2)
        self.assertFalse(r2["vjudge_human_verified"])   # validada por lote
        # rally_id por lookup: f2000/f3000 caen FUERA de los rallies → ausente.
        self.assertNotIn("rally_id", r)
        self.assertNotIn("rally_id", r2)

    def test_sin_label_ni_confidence_jamas(self):
        # LUCIA (ir.py:702-704) asciende cualquier label presente a señal
        # FUERTE; y contact_confidence sin física detrás no se escribe.
        out, _ = fuse()
        for t in out:
            if t.get("source") == "video_recovered":
                self.assertNotIn("label", t)
                self.assertNotIn("label_source", t)
                self.assertNotIn("contact_confidence", t)
                self.assertNotIn("seq_in_rally", t)
                self.assertNotIn("img_x", t)
                self.assertNotIn("accel", t)
                self.assertNotIn("accel_z", t)

    def test_rally_id_por_lookup(self):
        f = mk_findings()
        f["windows"].append(
            {"window_id": "sonda_f950", "tipo": "sonda", "frame": 950,
             "juez": {"contact": True, "contact_type": "soft", "action": "set",
                      "description": "y", "ms": 100}})
        out, _ = fuse(findings=f)
        r = next(t for t in out if t.get("vjudge_window_id") == "sonda_f950")
        self.assertEqual(r["rally_id"], 1)      # dentro de [850, 1000]

    def test_preexistentes_intactos_e_invariante_toque_idx(self):
        orig = mk_touches()
        out, _ = fuse(copy.deepcopy(orig))
        # cada toque preexistente: byte-idéntico salvo claves vjudge_* aditivas
        # (anotación de controles). Ninguna clave original cambia de valor.
        previos = [t for t in out if t.get("source") != "video_recovered"]
        self.assertEqual(len(previos), len(orig))
        for antes, despues in zip(orig, previos):
            for k, v in antes.items():
                self.assertEqual(despues[k], v)
            extras = set(despues) - set(antes)
            self.assertTrue(all(e.startswith("vjudge_") for e in extras))
        # invariante toque_idx: la lista filtrada track_id!=None es IDENTICA
        # (pose/aduana/biomecanica se acoplan por posición en esa lista).
        filt_antes = [t for t in orig if t["track_id"] is not None]
        filt_despues = [{k: v for k, v in t.items()
                         if not k.startswith("vjudge_")}
                        for t in out if t.get("track_id") is not None]
        self.assertEqual(filt_despues, filt_antes)

    def test_anotacion_de_controles(self):
        out, diag = fuse()
        t100 = next(t for t in out if t["frame"] == 100)
        self.assertTrue(t100["vjudge_confirmed"])
        self.assertEqual(t100["vjudge_window_id"], "control_f100")
        # f400: el juez NO vio el contacto — falso negativo anotado como dato;
        # el toque sigue ahí (nunca descarta).
        t400 = next(t for t in out if t["frame"] == 400)
        self.assertFalse(t400["vjudge_confirmed"])
        self.assertEqual(len(out), 5)            # 3 previos + 2 recuperados
        self.assertEqual(diag["n_confirmados"], 1)

    def test_orden_por_frame(self):
        out, _ = fuse()
        frames = [t["frame"] for t in out]
        self.assertEqual(frames, sorted(frames))


class TestExclusiones(unittest.TestCase):
    def test_review_n_y_d_excluyen(self):
        f = mk_findings()
        for w in f["windows"]:
            if w["window_id"] == "sonda_f2000":
                w["review"] = "d"                # dudoso: no entra, no tumba
        f["human_verification"]["n_dudoso"] = 1
        out, diag = fuse(findings=f)
        self.assertEqual(diag["reason"], "ok")
        ids = {t.get("vjudge_window_id") for t in out}
        self.assertNotIn("sonda_f2000", ids)
        self.assertIn("sonda_f3000", ids)
        self.assertEqual(diag["n_excluidas_review"], 1)

    def test_anti_doble_conteo_spacing(self):
        f = mk_findings()
        f["windows"].append(
            {"window_id": "sonda_f905", "tipo": "sonda", "frame": 905,
             "juez": {"contact": True, "contact_type": "hard",
                      "action": "attack", "description": "z", "ms": 100}})
        out, diag = fuse(findings=f)
        # 905 está a 5 frames (<0.2s*60=12) del toque existente en 900.
        ids = {t.get("vjudge_window_id") for t in out}
        self.assertNotIn("sonda_f905", ids)
        self.assertEqual(diag["n_omitidas_spacing"], 1)

    def test_max_add(self):
        out, diag = fuse(max_add=1)
        recs = [t for t in out if t.get("source") == "video_recovered"]
        self.assertEqual(len(recs), 1)
        self.assertEqual(diag["n_omitidas_max_add"], 1)

    def test_idempotencia_por_window_id(self):
        out1, d1 = fuse()
        out2, d2 = fuse(touches=out1)
        self.assertEqual(d2["n_recuperados"], 0)
        self.assertEqual(len(out2), len(out1))

    def test_ventana_con_error_se_ignora(self):
        f = mk_findings()
        f["windows"].append({"window_id": "sonda_f5000", "tipo": "sonda",
                             "frame": 5000, "juez": {"error": "HTTP 429"}})
        out, diag = fuse(findings=f)
        ids = {t.get("vjudge_window_id") for t in out}
        self.assertNotIn("sonda_f5000", ids)

    def test_nunca_descarta(self):
        # vjudge_confirmed=False en un control NO borra el toque.
        orig = mk_touches()
        out, diag = fuse(copy.deepcopy(orig))
        self.assertEqual(diag["n_descartados"], 0)
        previos = [t for t in out if t.get("source") != "video_recovered"]
        self.assertEqual(len(previos), len(orig))


class TestIntegracionTouchMachine(unittest.TestCase):
    """El camino de run() sin --video-fusion no gana claves; con findings que
    no pasa candados, el enriched queda con diag declarado y 0 filas."""

    def _scouting(self):
        from test_touch_machine import mk_ball_track
        return {
            "run": {"run_id": RUN_ID},
            "duration_s": 2.0,
            "fps": 60.0,
            "ball_track": mk_ball_track(),
            "track_samples": [
                {"id": 1, "samples": [{"frame": f, "court_x": 8.5,
                                       "court_y": 3.3}
                                      for f in range(0, 120, 5)]},
            ],
        }

    def test_sin_flag_no_gana_claves(self):
        import touch_machine as tm
        with tempfile.TemporaryDirectory() as d:
            inp = os.path.join(d, "scouting_data.json")
            outp = os.path.join(d, "enriched.json")
            with open(inp, "w") as f:
                json.dump(self._scouting(), f)
            tm.run(inp, out_path=outp, plot=False)
            with open(outp) as f:
                enriched = json.load(f)
            self.assertNotIn("touch_video_fusion_version", enriched)
            self.assertNotIn("touch_video_fusion", enriched)
            for t in enriched["touches"]:
                self.assertNotIn("source", t)      # sin fusiones: ni 'visual'

    def test_con_flag_y_candado_cerrado_diag_declarado(self):
        import touch_machine as tm
        with tempfile.TemporaryDirectory() as d:
            inp = os.path.join(d, "scouting_data.json")
            outp = os.path.join(d, "enriched.json")
            fnd = os.path.join(d, "video_judge_findings.json")
            with open(inp, "w") as f:
                json.dump(self._scouting(), f)
            with open(fnd, "w") as f:
                json.dump(mk_findings(verificado=False), f)
            tm.run(inp, out_path=outp, plot=False, video_fusion=fnd)
            with open(outp) as f:
                enriched = json.load(f)
            diag = enriched["touch_video_fusion"]
            self.assertEqual(diag["reason"], "sample_not_verified")
            self.assertEqual(diag["n_recuperados"], 0)
            self.assertEqual(enriched["touch_video_fusion_version"],
                             tvf.VERSION)
            self.assertTrue(diag["findings_sha256"])
            recs = [t for t in enriched["touches"]
                    if t.get("source") == "video_recovered"]
            self.assertEqual(recs, [])


if __name__ == "__main__":
    unittest.main()
