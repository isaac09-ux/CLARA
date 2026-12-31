"""Tests de la rama "color" de equipos (team_classifier.py).

Dos cosas que blindar, ambas SIN torch/umap/sklearn reales (se inyectan fakes en
sys.modules, como test_device_utils.py):

  1. cluster_teams: receta UMAP+KMeans cuando hay deps y muestras; fallback al
     2-means esférico si faltan; separación BAJA en un clip de un solo color (el
     gate cae a `side`) y ALTA con dos colores distintos.
  2. SiglipEmbedder.embed_batch: el reparto iGPU+CPU procesa TODOS los recortes,
     respeta el alineamiento (ceros en los inválidos) y USA LOS DOS workers
     (ambos reparten carga).

Corre con:  pytest tests/test_team_classifier.py
"""
import os
import sys
import time
import types
import unittest
from contextlib import contextmanager

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import team_classifier as tc


# ============================================================
#  Fakes de umap / sklearn (inyectados en sys.modules)
# ============================================================
def _fake_umap():
    """umap.UMAP cuyo fit_transform es identidad (devuelve las features tal cual).

    Así el split lo decide el KMeans fake sobre las features reales — el test
    controla el resultado sin depender del manifold real de UMAP.
    """
    m = types.ModuleType("umap")

    class UMAP:
        def __init__(self, **kw):
            self.kw = kw

        def fit_transform(self, X):
            return np.asarray(X, dtype=np.float32)

    m.UMAP = UMAP
    return m


def _fake_sklearn():
    """sklearn.cluster.KMeans que parte por el signo de la 1ª dim (umbral=media)."""
    pkg = types.ModuleType("sklearn")
    sub = types.ModuleType("sklearn.cluster")

    class KMeans:
        def __init__(self, **kw):
            self.kw = kw

        def fit_predict(self, proj):
            proj = np.asarray(proj)
            return (proj[:, 0] > proj[:, 0].mean()).astype(int)

    sub.KMeans = KMeans
    pkg.cluster = sub
    return pkg, sub


@contextmanager
def deps(umap="present", sklearn="present"):
    """Parchea sys.modules para umap y sklearn(.cluster).

    'present' -> fakes funcionales; 'absent' -> import falla (ImportError).
    """
    saved = {n: sys.modules.get(n, "UNSET")
             for n in ("umap", "sklearn", "sklearn.cluster")}
    try:
        sys.modules["umap"] = None if umap == "absent" else _fake_umap()
        if sklearn == "absent":
            sys.modules["sklearn"] = None
            sys.modules["sklearn.cluster"] = None
        else:
            pkg, sub = _fake_sklearn()
            sys.modules["sklearn"] = pkg
            sys.modules["sklearn.cluster"] = sub
        yield
    finally:
        for n, prev in saved.items():
            if prev == "UNSET":
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = prev


def _norm(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def _two_color_tracks(n_per_team=3, samples=6):
    """track_emb + samples_by_track de DOS equipos bien separados (a vs b)."""
    a, b = _norm([1, 0, 0, 0]), _norm([0, 1, 0, 0])
    track_emb, samples_by_track = {}, {}
    tid = 0
    for base in (a, b):
        for _ in range(n_per_team):
            track_emb[tid] = base
            samples_by_track[tid] = [base for _ in range(samples)]
            tid += 1
    return track_emb, samples_by_track


# ============================================================
#  cluster_teams
# ============================================================
class TestClusterTeams(unittest.TestCase):
    def test_trivial_one_track(self):
        labels, sep, method = tc.cluster_teams({0: _norm([1, 0])}, {0: []})
        self.assertEqual(method, "trivial")
        self.assertEqual(sep, 0.0)
        self.assertEqual(labels, {0: "A"})

    def test_default_pca_2means_separates_two_colors_without_umap_or_sklearn(self):
        te, sbt = _two_color_tracks()
        with deps(umap="absent", sklearn="absent"):
            labels, sep, method = tc.cluster_teams(te, sbt)
        self.assertEqual(method, "pca+2means")
        # Separación alta (coseno A·B = 0) -> el gate confía en el color.
        self.assertGreaterEqual(sep, 0.15)
        team1 = {labels[t] for t in (0, 1, 2)}
        team2 = {labels[t] for t in (3, 4, 5)}
        self.assertEqual(len(team1), 1)
        self.assertEqual(len(team2), 1)
        self.assertNotEqual(team1, team2)

    def test_default_single_color_clip_low_separation_gate_falls_to_side(self):
        same = _norm([1, 0, 0, 0])
        te = {i: same for i in range(6)}
        sbt = {i: [same for _ in range(6)] for i in range(6)}
        with deps(umap="absent", sklearn="absent"):
            _, sep, method = tc.cluster_teams(te, sbt)
        self.assertEqual(method, "pca+2means")
        self.assertLess(sep, 0.15)

    def test_umap_kmeans_opt_in_separates_two_colors(self):
        te, sbt = _two_color_tracks()
        with deps():
            labels, sep, method = tc.cluster_teams(te, sbt, method="umap")
        self.assertEqual(method, "umap+kmeans")
        self.assertGreaterEqual(sep, 0.15)
        team1 = {labels[t] for t in (0, 1, 2)}
        team2 = {labels[t] for t in (3, 4, 5)}
        self.assertEqual(len(team1), 1)
        self.assertEqual(len(team2), 1)
        self.assertNotEqual(team1, team2)

    def test_umap_opt_in_single_color_clip_low_separation(self):
        same = _norm([1, 0, 0, 0])
        te = {i: same for i in range(6)}
        sbt = {i: [same for _ in range(6)] for i in range(6)}
        with deps():
            _, sep, method = tc.cluster_teams(te, sbt, method="umap")
        self.assertEqual(method, "umap+kmeans")
        self.assertLess(sep, 0.15)

    def test_umap_opt_in_fallback_when_umap_absent(self):
        te, sbt = _two_color_tracks()
        with deps(umap="absent"):
            labels, sep, method = tc.cluster_teams(te, sbt, method="umap")
        self.assertEqual(method, "spherical-2means")
        # Mismo resultado que el 2-means esférico directo (sin regresión).
        from vit_processor import assign_teams
        exp_labels, exp_sep = assign_teams(te)
        self.assertEqual(labels, exp_labels)
        self.assertAlmostEqual(sep, exp_sep, places=5)

    def test_umap_opt_in_fallback_when_sklearn_absent(self):
        te, sbt = _two_color_tracks()
        with deps(sklearn="absent"):
            _, _, method = tc.cluster_teams(te, sbt, method="umap")
        self.assertEqual(method, "spherical-2means")

    def test_too_few_samples_uses_spherical(self):
        # Menos de MIN_UMAP_SAMPLES recortes -> cae a 2-means esférico.
        a, b = _norm([1, 0, 0, 0]), _norm([0, 1, 0, 0])
        te = {0: a, 1: b}
        sbt = {0: [a, a], 1: [b, b]}          # 4 muestras << 24
        with deps():
            _, _, method = tc.cluster_teams(te, sbt)
        self.assertEqual(method, "spherical-2means")


# ============================================================
#  SiglipEmbedder.embed_batch — reparto iGPU+CPU
# ============================================================
def _make_embedder(coexec):
    """Construye un SiglipEmbedder SIN cargar torch/SigLIP (vía __new__).

    _embed_on se stubbea para devolver features etiquetadas por device:
      fila = [2,2,2] si la procesó la iGPU (device != 'cpu'); [1,1,1] si la CPU.
    Así el test ve qué worker hizo cada recorte (y que AMBOS reparten carga).
    """
    obj = tc.SiglipEmbedder.__new__(tc.SiglipEmbedder)
    obj.dim = 3
    obj.batch_size = 1                 # 1 recorte por lote -> muchos lotes en la cola
    obj.device = "xpu"
    obj.model = "GPU_MODEL"
    obj.processor = "P_GPU"
    obj._torch = None
    obj._coexec = coexec
    obj.cpu_model = "CPU_MODEL" if coexec else None
    obj.cpu_processor = "P_CPU" if coexec else None

    def fake_embed_on(model, device, processor, pil):
        time.sleep(0.005)             # fuerza el interleave de los 2 workers
        val = 1.0 if device == "cpu" else 2.0
        return np.full((len(pil), obj.dim), val, dtype=np.float32)

    obj._embed_on = fake_embed_on
    obj._to_pil = lambda c: c          # identidad: el recorte pasa tal cual
    return obj


class TestSiglipSplit(unittest.TestCase):
    def test_coexec_uses_both_workers_and_aligns(self):
        emb = _make_embedder(coexec=True)
        # 8 válidos + 2 inválidos (None) intercalados.
        crops = []
        valid_pos = []
        for i in range(10):
            if i in (3, 7):
                crops.append(None)
            else:
                crops.append(np.ones((10, 10, 3), dtype=np.uint8))
                valid_pos.append(i)

        out = emb.embed_batch(crops)
        self.assertEqual(out.shape, (10, 3))
        # Inválidos -> fila de ceros; válidos -> no-cero.
        for i in range(10):
            if i in (3, 7):
                self.assertFalse(out[i].any(), f"inválido {i} debería ser 0")
            else:
                self.assertTrue(out[i].any(), f"válido {i} debería ser no-cero")
        # Reparto real: AMBOS workers (iGPU=2.0 y CPU=1.0) procesaron recortes.
        vals = {out[i][0] for i in valid_pos}
        self.assertIn(1.0, vals, "la CPU no procesó ningún recorte")
        self.assertIn(2.0, vals, "la iGPU no procesó ningún recorte")

    def test_single_device_path(self):
        emb = _make_embedder(coexec=False)
        crops = [np.ones((10, 10, 3), dtype=np.uint8) for _ in range(4)]
        out = emb.embed_batch(crops)
        self.assertEqual(out.shape, (4, 3))
        # Sin co-ejecución, todo lo hace la iGPU (2.0).
        self.assertTrue(np.all(out == 2.0))

    def test_all_invalid_returns_zeros(self):
        emb = _make_embedder(coexec=True)
        crops = [None, np.zeros((0, 0, 3), dtype=np.uint8),
                 np.ones((4, 4, 3), dtype=np.uint8)]   # 3º: < 8 px -> inválido
        out = emb.embed_batch(crops)
        self.assertEqual(out.shape, (3, 3))
        self.assertFalse(out.any())

    def test_lote_que_falla_en_ambos_workers_se_refillea_sincrono(self):
        """Un fallo parcial NO deja filas en cero en silencio: tras agotar los
        reintentos de la cola, el lote se reintenta SÍNCRONO en la CPU."""
        emb = _make_embedder(coexec=True)
        calls = {"n": 0}

        def flaky_embed_on(model, device, processor, pil):
            calls["n"] += 1
            # Los DOS primeros intentos de cualquier lote fallan (iGPU y el
            # reintento encolado); el refill síncrono posterior SÍ funciona.
            if calls["n"] <= 2:
                raise RuntimeError("hipo transitorio del EP")
            val = 1.0 if device == "cpu" else 2.0
            return np.full((len(pil), emb.dim), val, dtype=np.float32)

        emb._embed_on = flaky_embed_on
        crops = [np.ones((10, 10, 3), dtype=np.uint8)]   # 1 solo lote
        out = emb.embed_batch(crops)
        self.assertEqual(out.shape, (1, 3))
        self.assertTrue(out[0].any(),
                        "el refill síncrono debió llenar la fila, no dejarla 0")

    def test_fallo_total_levanta_error(self):
        emb = _make_embedder(coexec=True)

        def always_fail(model, device, processor, pil):
            raise RuntimeError("modelo roto en ambos devices")

        emb._embed_on = always_fail
        crops = [np.ones((10, 10, 3), dtype=np.uint8)]
        with self.assertRaises(RuntimeError):
            emb.embed_batch(crops)


if __name__ == "__main__":
    unittest.main()
