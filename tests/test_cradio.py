"""C-RADIO crop and descriptor contract. The optional smoke test uses synthetic pixels."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import radio_embedder as radio


class TestRadio(unittest.TestCase):
    def test_rgb_order_invalid_rows_and_microbatches(self):
        model = radio.RadioEmbedder.__new__(radio.RadioEmbedder)
        crop = np.full((21, 12, 3), (1, 25, 233), np.uint8)
        crops = [None, crop, crop[:6], *([crop] * radio.MAX_BATCH), crop[:0]]
        counts = []

        def forward(images):
            counts.append(len(images))
            self.assertEqual(images[0].shape, (*radio.RADIO_HW, 3))
            self.assertEqual(images[0][0, 0].tolist(), [233, 25, 1])
            vectors = np.zeros((len(images), radio.RADIO_DIM), np.float32)
            vectors[:, :2] = [3., 4.]
            return vectors

        with patch.object(model, "_forward", forward):
            result = model.embed_batch(crops)
            self.assertEqual(model.embed_batch([]).shape, (0, radio.RADIO_DIM))
            self.assertFalse(model.embed_batch([None, None]).any())
        self.assertEqual(counts, [radio.MAX_BATCH, 1])
        self.assertFalse(result[[0, 2, -1]].any())
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result[1, :2], [.6, .8])
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), [0, 1, 0] + [1]*radio.MAX_BATCH + [0])

    def test_invalid_descriptors_abort(self):
        model = radio.RadioEmbedder.__new__(radio.RadioEmbedder)
        for vectors in (np.zeros((1, radio.RADIO_DIM)), np.full((1, radio.RADIO_DIM), np.nan),
                        np.ones((2, radio.RADIO_DIM)), np.ones((1, 768))):
            with patch.object(model, "_forward", return_value=vectors), self.assertRaises(ValueError):
                model.embed_batch([np.ones((20, 10, 3), np.uint8)])

    def test_failed_load_cannot_use_another_model(self):
        with patch.object(radio, "RadioEmbedder", side_effect=ImportError("test")), self.assertRaises(ImportError):
            radio.make_embedder(radio.RADIO_MODEL, "cuda")

    @unittest.skipUnless(os.getenv("CLARA_RADIO_SMOKE") == "1" or os.getenv("GITHUB_ACTIONS") == "true",
                         "requires the NVIDIA checkpoint")
    def test_official_weights_on_cpu(self):
        import torch
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(min(old, 4))
        model = radio.make_embedder(radio.RADIO_MODEL, "cpu")
        self.assertEqual(model.identity()["revision"], radio.RADIO_REVISION)
        self.assertEqual(model.identity()["precision"], "fp32")
        crop = np.random.default_rng(73).integers(0, 256, (72, 40, 3), dtype=np.uint8)
        features = model.embed_batch([crop, None, crop, np.zeros_like(crop)])
        self.assertEqual(features.shape, (4, radio.RADIO_DIM))
        np.testing.assert_allclose(np.linalg.norm(features, axis=1), [1, 0, 1, 1], atol=1e-5)
        np.testing.assert_allclose(features[0], features[2], atol=1e-5)
        self.assertLess(float(features[0] @ features[3]), .9999)
        from vit_processor import aggregate_track_embeddings
        tracks = {7: [{"vit_emb": v} for v in features[:3]]}
        actual = aggregate_track_embeddings(tracks)[7]
        np.testing.assert_allclose(actual, features[0], atol=1e-5)
