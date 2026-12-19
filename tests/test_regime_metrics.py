"""Tests del bloque `regime` (R1) y del contrato de equivalencia de firma.

Sin video: regime_metrics y signature_params son funciones puras.
Corre con: .venv\\Scripts\\python.exe -m unittest tests.test_regime_metrics
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import clara


def _regime(**kw):
    base = dict(fragment_lens=[20, 30, 25], sample_heights_px=[200.0] * 100,
                person_confs_prefilter=[0.6] * 100,
                n_person_prefilter=100, n_person_postconf=90,
                samples_processed=20, eff_imgsz=960, frame_max_side=1920)
    base.update(kw)
    return clara.regime_metrics(**base)


class TestRegimeMetrics(unittest.TestCase):
    def test_regimen_sano_seg1(self):
        # seg1 medido: 202px fullframe con imgsz 960 -> ~101px de input = sano
        r = _regime(sample_heights_px=[202.0] * 100)
        self.assertEqual(r["classification"], "ok")
        self.assertAlmostEqual(r["median_bbox_px_detector_input"], 101.0)
        self.assertAlmostEqual(r["median_bbox_px_fullframe"], 202.0)

    def test_regimen_chico_por_escala(self):
        # Hormigas medido: 110px con imgsz 960 -> 55px de input = muerto
        r = _regime(sample_heights_px=[110.0] * 100)
        self.assertEqual(r["classification"], "small")
        self.assertAlmostEqual(r["median_bbox_px_detector_input"], 55.0)

    def test_regimen_chico_por_dets_por_muestra(self):
        # bbox sano pero casi sin detecciones: 40 dets / 20 muestras = 2.0
        r = _regime(sample_heights_px=[200.0] * 40, samples_processed=20)
        self.assertEqual(r["classification"], "small")
        self.assertEqual(r["dets_per_sample"], 2.0)

    def test_fragmentar_ids_sin_perder_detecciones_no_cambia_regimen(self):
        # Las mismas 100 detecciones en cinco tracks o en 100 fragmentos.
        for lengths in ([20] * 5, [1] * 100):
            r = _regime(fragment_lens=lengths)
            self.assertEqual(r["n_fragments"], len(lengths))
            self.assertEqual(r["classification"], "ok")

    def test_fisico_vs_deteccion_divergen_con_imgsz(self):
        # El MISMO video físico (110px) con imgsz 1920 entra a 110px = ok:
        # la clasificación mide dificultad de DETECCIÓN, no el video.
        r = _regime(sample_heights_px=[110.0] * 100, eff_imgsz=1920)
        self.assertEqual(r["classification"], "ok")
        self.assertAlmostEqual(r["median_bbox_px_fullframe"], 110.0)
        self.assertAlmostEqual(r["median_bbox_px_detector_input"], 110.0)

    def test_sin_detecciones_no_data(self):
        r = _regime(sample_heights_px=[], person_confs_prefilter=[],
                    n_person_prefilter=0, n_person_postconf=0)
        self.assertEqual(r["classification"], "no_data")
        self.assertIsNone(r["median_bbox_px_fullframe"])
        self.assertEqual(r["dets_per_sample"], 0.0)
        # los fragmentos se reportan aunque no haya alturas (dicts volcados)
        self.assertEqual(r["n_fragments"], 3)

    def test_fragmentos_y_percentiles(self):
        r = _regime(fragment_lens=[5, 6, 5, 40],
                    person_confs_prefilter=[0.2, 0.3, 0.4, 0.5, 0.6])
        self.assertEqual(r["n_fragments"], 4)
        self.assertAlmostEqual(r["median_fragment_samples"], 5.5)
        self.assertAlmostEqual(r["person_conf_p50"], 0.4)
        self.assertLess(r["person_conf_p10"], 0.3)

    def test_conteos_del_filtro_person_conf(self):
        r = _regime(n_person_prefilter=500, n_person_postconf=120)
        self.assertEqual(r["samples_before_person_conf_filter"], 500)
        self.assertEqual(r["samples_after_person_conf_filter"], 120)


class TestSignatureParams(unittest.TestCase):
    BASE = dict(ball_detector="vballnet", vballnet_threshold=0.5, stride=5,
                vballnet_stride=2, ball_conf=0.10, person_conf=0.4)

    def test_default_no_entra_a_la_firma(self):
        # Contrato de equivalencia: con min_track_samples=15 (default) los
        # params son BYTE-idénticos a los de versiones previas de clara.
        p = clara.signature_params(**self.BASE, min_track_samples=15)
        self.assertNotIn("min_track_samples", p)
        self.assertEqual(p, {"ball_detector": "vballnet",
                             "vballnet_threshold": 0.5, "stride": 5,
                             "vballnet_stride": 2, "ball_conf": 0.10,
                             "person_conf": 0.4})

    def test_no_default_si_entra(self):
        p = clara.signature_params(**self.BASE, min_track_samples=8)
        self.assertEqual(p["min_track_samples"], 8)

    def test_pose_stride_default_omitido_y_no_default_incluido(self):
        p_def = clara.signature_params(**self.BASE, pose_stride=1)
        self.assertNotIn("pose_stride", p_def)
        p_s2 = clara.signature_params(**self.BASE, pose_stride=2)
        self.assertEqual(p_s2["pose_stride"], 2)


if __name__ == "__main__":
    unittest.main()
