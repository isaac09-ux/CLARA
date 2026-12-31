"""Regression and parity tests for the Etapa 3 50-FPS pipeline optimizations."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from appearance_buffer import AppearanceBuffer  # noqa: E402
import jersey_id  # noqa: E402
import radio_embedder as radio  # noqa: E402
import team_classifier  # noqa: E402
import yolo_pipeline  # noqa: E402


def _make_textured_frame(seed: int, h: int = 240, w: int = 320) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    cv2.rectangle(img, (80, 40), (180, 210), (30 + (seed * 17) % 180, 120, 210), -1)
    cv2.putText(img, str(seed % 99), (105, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    return img


def _make_dummy_radio():
    model = radio.RadioEmbedder.__new__(radio.RadioEmbedder)
    model._prep_pool = None
    model._pin_buf = None
    model.device = "cpu"
    model.bf16 = False

    def fake_forward(images):
        vecs = np.zeros((len(images), radio.RADIO_DIM), dtype=np.float32)
        for i, img in enumerate(images):
            # Deterministic signature directly from RGB means so parity is exact.
            means = img.mean(axis=(0, 1)).astype(np.float32)
            vecs[i, :3] = means + 1.0
        return vecs

    model._forward = fake_forward
    return model


class TestAppearanceBufferAndRadio(unittest.TestCase):
    def test_post_crossing_fragments_both_receive_embeddings_and_skip_disputed(self):
        # Raw track 5 runs frames 0..300; CrossingGuard splits it into pre (0..99)
        # and post (121..300), dropping disputed frames 100..120.
        buf = AppearanceBuffer(fps=60.0, sample_interval_s=0.25, initial_burst=3,
                               pre_resize_fn=radio.prepare_crop)
        self.addCleanup(buf.close)

        raw_samples = []
        for f in range(0, 301):
            frame = np.full((200, 200, 3), (20, 40, (f * 3) % 255), dtype=np.uint8)
            bb = [40.0, 20.0, 120.0, 180.0]
            sample = {"frame": f, "bbox": bb}
            raw_samples.append(sample)
            buf.observe(5, f, frame, bb)

        # Simulate CrossingGuard partition: frag 5 (0..99) and frag 70 (121..300).
        raw_tracks = {
            5: [s for s in raw_samples if s["frame"] < 100],
            70: [s for s in raw_samples if s["frame"] > 120],
        }
        origins = {5: 5, 70: 5}
        disputed = [s for s in raw_samples if 100 <= s["frame"] <= 120]

        embedder = _make_dummy_radio()
        valid_crops, elapsed = buf.flush(embedder, raw_tracks, origins=origins,
                                         max_obs_per_track=20, strict=True)
        self.assertGreater(valid_crops, 0)
        self.assertGreaterEqual(elapsed, 0.0)

        pre_embs = [s["vit_emb"] for s in raw_tracks[5] if "vit_emb" in s]
        post_embs = [s["vit_emb"] for s in raw_tracks[70] if "vit_emb" in s]
        self.assertGreaterEqual(len(pre_embs), 3)
        self.assertGreaterEqual(len(post_embs), 3)
        self.assertLessEqual(len(pre_embs), 20)
        self.assertLessEqual(len(post_embs), 20)
        # Disputed frames excluded from raw_tracks never receive embeddings.
        self.assertTrue(all("vit_emb" not in s for s in disputed))

        from vit_processor import aggregate_track_embeddings
        agg = aggregate_track_embeddings(raw_tracks)
        self.assertEqual(set(agg.keys()), {5, 70})
        for vec in agg.values():
            self.assertEqual(vec.shape, (radio.RADIO_DIM,))
            self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)

    def test_disk_spill_parity_and_cleanup(self):
        with TemporaryDirectory() as tmp:
            # 150 KB fits 1 pre-resized 256x144x3 crop (~110 KB); rest spill to disk.
            buf_spill = AppearanceBuffer(
                fps=60.0, sample_interval_s=0.1, initial_burst=2,
                pre_resize_fn=radio.prepare_crop,
                max_ram_bytes=150_000, spill_root=tmp,
            )
            buf_ram = AppearanceBuffer(
                fps=60.0, sample_interval_s=0.1, initial_burst=2,
                pre_resize_fn=radio.prepare_crop,
                max_ram_bytes=64 * 1024 * 1024,
            )
            self.addCleanup(buf_spill.close)
            self.addCleanup(buf_ram.close)

            samples_spill, samples_ram = [], []
            for f in range(0, 60, 6):
                img = _make_textured_frame(f)
                bb = [60.0, 20.0, 190.0, 220.0]
                s1, s2 = {"frame": f}, {"frame": f}
                samples_spill.append(s1)
                samples_ram.append(s2)
                buf_spill.observe(11, f, img, bb)
                buf_ram.observe(11, f, img, bb)

            emb = _make_dummy_radio()
            c1, _ = buf_spill.flush(emb, {11: samples_spill}, max_obs_per_track=20, strict=True)
            c2, _ = buf_ram.flush(emb, {11: samples_ram}, max_obs_per_track=20, strict=True)
            self.assertGreater(buf_spill.spilled_crops, 0)
            self.assertEqual(buf_ram.spilled_crops, 0)
            self.assertEqual(c1, c2)
            for s1, s2 in zip(samples_spill, samples_ram):
                self.assertEqual("vit_emb" in s1, "vit_emb" in s2)
                if "vit_emb" in s1:
                    np.testing.assert_allclose(s1["vit_emb"], s2["vit_emb"], atol=1e-6)

            spill_dir = buf_spill._spill_dir
            self.assertIsNotNone(spill_dir)
            self.assertTrue(spill_dir.exists())
            buf_spill.close()
            self.assertFalse(spill_dir.exists())

    def test_strict_failure_raises_and_non_strict_degrades(self):
        img = _make_textured_frame(7)
        bb = [60.0, 20.0, 190.0, 220.0]

        class BrokenEmbedder:
            def embed_prepared(self, images):
                raise ValueError("broken model")

        buf1 = AppearanceBuffer(fps=60.0, pre_resize_fn=radio.prepare_crop)
        self.addCleanup(buf1.close)
        buf1.observe(1, 0, img, bb)
        with self.assertRaises(RuntimeError):
            buf1.flush(BrokenEmbedder(), {1: [{"frame": 0}]}, strict=True)

        buf2 = AppearanceBuffer(fps=60.0, pre_resize_fn=radio.prepare_crop)
        self.addCleanup(buf2.close)
        s = {"frame": 0}
        buf2.observe(1, 0, img, bb)
        valid, _ = buf2.flush(BrokenEmbedder(), {1: [s]}, strict=False)
        self.assertEqual(valid, 0)
        self.assertNotIn("vit_emb", s)

    def test_radio_embed_prepared_matches_embed_batch(self):
        model = _make_dummy_radio()
        crops = [_make_textured_frame(i)[20:200, 60:180] for i in range(10)]
        mixed = [None, crops[0], crops[1][:4], *crops[2:]]
        direct = model.embed_batch(mixed)
        prepared = [radio.prepare_crop(c) for c in mixed]
        from_prep = model.embed_prepared(prepared)
        np.testing.assert_allclose(direct, from_prep, atol=1e-6)
        self.assertEqual(radio.MAX_BATCH, 32)


class TestAsyncOcrHarvestParity(unittest.TestCase):
    def test_async_failure_drains_queue_and_refuses_partial_ocr(self):
        import threading
        identifier = jersey_id.JerseyIdentifier(async_harvest=True)
        self.addCleanup(identifier.close)
        worker = identifier._harvest_worker
        finished = threading.Event()
        with patch.object(identifier, "_commit_harvest_result", side_effect=ValueError("bad crop")) as commit:
            for i in range(12):
                identifier.observe(7, None, [0, 0, 12, 20], frame_idx=i)
            threading.Thread(target=lambda: (identifier._harvest_q.join(), finished.set()), daemon=True).start()
            self.assertTrue(finished.wait(timeout=3), "La cola quedó bloqueada")
            with self.assertRaisesRegex(RuntimeError, "asíncrona") as ctx:
                identifier.merge_post_stitch_candidates()
            self.assertIsInstance(ctx.exception.__cause__, ValueError)
            self.assertEqual(commit.call_count, 1)
        identifier.close()
        self.assertFalse(worker.is_alive())

    def test_async_harvest_matches_sync_bit_for_bit(self):
        with TemporaryDirectory() as tmp:
            sync_id = jersey_id.JerseyIdentifier(
                fps=62.5,  # gap=25, retry=6 -> non-divisible edge case!
                min_harvest_interval_s=0.4,
                spill_root=Path(tmp) / "sync",
                async_harvest=False,
            )
            async_id = jersey_id.JerseyIdentifier(
                fps=62.5,
                min_harvest_interval_s=0.4,
                spill_root=Path(tmp) / "async",
                async_harvest=True,
            )
            self.addCleanup(sync_id.close)
            self.addCleanup(async_id.close)

            # Mix sharp frames, blurry frames (flat color), and two track IDs.
            for f in range(0, 80):
                blurry = (f % 11 == 0)
                frame = (np.full((240, 320, 3), 128, dtype=np.uint8)
                         if blurry else _make_textured_frame(f + 100))
                for tid, x_off in ((1, 0), (2, 40)):
                    bb = [60.0 + x_off, 20.0, 170.0 + x_off, 220.0]
                    sync_id.observe(tid, frame, bb, pose=None, frame_idx=f)
                    async_id.observe(tid, frame, bb, pose=None, frame_idx=f)

            # Auto-flush inside merge_post_stitch_candidates / endpoint color.
            sync_merged = sync_id.merge_post_stitch_candidates()
            async_merged = async_id.merge_post_stitch_candidates()
            self.assertEqual(set(sync_merged.keys()), set(async_merged.keys()))
            self.assertGreater(len(sync_merged[1]), 0)

            for tid in sync_merged:
                sc = sync_merged[tid]
                ac = async_merged[tid]
                self.assertEqual([c.frame for c in sc], [c.frame for c in ac])
                self.assertEqual([c.quality_score for c in sc], [c.quality_score for c in ac])
                self.assertEqual([c.blur_var for c in sc], [c.blur_var for c in ac])
                for c1, c2 in zip(sc, ac):
                    np.testing.assert_array_equal(
                        c1.load_tight_bgr(sync_id._harvest_dir),
                        c2.load_tight_bgr(async_id._harvest_dir),
                    )
                    np.testing.assert_array_equal(
                        c1.load_wide_bgr(sync_id._harvest_dir),
                        c2.load_wide_bgr(async_id._harvest_dir),
                    )
                self.assertEqual(
                    sync_id.compute_fragment_endpoint_color(tid, "tail"),
                    async_id.compute_fragment_endpoint_color(tid, "tail"),
                )


class TestYoloReusableBuffers(unittest.TestCase):
    def test_reusable_input_buffer_zero_pads_partial_batches_cleanly(self):
        class StubBackend:
            format = "pt"
            fp16 = False
            names = {0: "person"}
            kpt_shape = (17, 3)
            end2end = False
            stride = 32

            def __init__(self, *args, **kwargs):
                pass

            def __call__(self, x):
                return torch.zeros((x.shape[0], 1, 6), dtype=torch.float32)

        adapter = yolo_pipeline.CudaBatchedYoloPoseAdapter(
            "stub.pt", device="cpu", batch_size=4, imgsz=320, rect=True, fp16=False,
            backend_cls=StubBackend,
        )
        self.addCleanup(adapter.close)

        full_chunk = [np.full((180, 320, 3), (10, 50, 200), dtype=np.uint8) for _ in range(4)]
        x_full = adapter._prepare_batch_tensor(full_chunk).clone()
        self.assertEqual(tuple(x_full.shape), (4, 3, 192, 320))
        # Center pixel RGB order: R=200/255, G=50/255, B=10/255.
        np.testing.assert_allclose(
            x_full[0, :, 96, 160].numpy(),
            [200.0 / 255.0, 50.0 / 255.0, 10.0 / 255.0],
            atol=1e-4,
        )

        # Now feed a partial chunk (n=2): slots 2..3 must be exact zeros, not stale data.
        part_chunk = [np.full((180, 320, 3), (255, 0, 0), dtype=np.uint8) for _ in range(2)]
        x_part = adapter._prepare_batch_tensor(part_chunk)
        self.assertTrue(torch.all(x_part[2:] == 0.0).item())
        np.testing.assert_allclose(
            x_part[1, :, 96, 160].numpy(),
            [0.0, 0.0, 1.0],
            atol=1e-4,
        )


class TestTeamClassifierHighDimAndStartupCaches(unittest.TestCase):
    def test_high_dim_radio_vectors_cluster_cleanly_fast_numpy_and_umap_opt_in(self):
        import time
        import types
        rng = np.random.default_rng(123)
        base_a = np.zeros(radio.RADIO_DIM, dtype=np.float32)
        base_b = np.zeros(radio.RADIO_DIM, dtype=np.float32)
        base_a[:200] = 1.0
        base_b[200:400] = 1.0
        track_emb = {}
        samples_by_track = {}
        for tid in range(1, 25):
            base = base_a if tid <= 12 else base_b
            pts = []
            for _ in range(40):
                v = base + rng.normal(0.0, 0.05, size=radio.RADIO_DIM).astype(np.float32)
                v /= np.linalg.norm(v)
                pts.append(v)
            samples_by_track[tid] = pts
            m = np.median(np.stack(pts), axis=0)
            track_emb[tid] = (m / np.linalg.norm(m)).astype(np.float32)

        # Default path: pure NumPy pca+2means on 960x2304, zero umap/sklearn imports.
        t0 = time.perf_counter()
        with patch.dict(sys.modules, {"umap": None, "sklearn": None, "sklearn.cluster": None}):
            labels, sep, method = team_classifier.cluster_teams(track_emb, samples_by_track)
        elapsed_s = time.perf_counter() - t0
        self.assertEqual(method, "pca+2means")
        self.assertLess(elapsed_s, 1.0)
        self.assertGreater(sep, 0.5)
        group_a = {labels[t] for t in range(1, 13)}
        group_b = {labels[t] for t in range(13, 25)}
        self.assertEqual(len(group_a), 1)
        self.assertEqual(len(group_b), 1)
        self.assertNotEqual(group_a, group_b)

        # Explicit opt-in UMAP path still reduces 2304 -> 64 before UMAP.
        seen_shapes = []
        fake_umap = types.ModuleType("umap")

        class _FakeUMAP:
            def __init__(self, **kw):
                pass

            def fit_transform(self, X):
                seen_shapes.append(X.shape)
                return np.asarray(X[:, :3], dtype=np.float32)

        fake_umap.UMAP = _FakeUMAP
        with patch.dict(sys.modules, {"umap": fake_umap}):
            labels_u, sep_u, method_u = team_classifier.cluster_teams(
                track_emb, samples_by_track, method="umap"
            )
        self.assertEqual(method_u, "umap+kmeans")
        self.assertEqual(seen_shapes, [(960, 64)])
        self.assertGreater(sep_u, 0.5)
        self.assertEqual(len({labels_u[t] for t in range(1, 13)}), 1)
        self.assertEqual(len({labels_u[t] for t in range(13, 25)}), 1)

    def test_startup_clara_caches_hf_and_numba_for_vit_runs(self):
        script = (ROOT / "scripts" / "gcp" / "startup_clara.sh").read_text(encoding="utf-8")
        self.assertIn('HF_HOME=${HF_CACHE_LOCAL}', script)
        self.assertIn('NUMBA_CACHE_DIR=${NUMBA_CACHE_LOCAL}', script)
        self.assertIn('gs://${BUCKET}/cache/hf/', script)
        self.assertIn('gs://${BUCKET}/cache/numba/', script)
        self.assertIn('sync_runtime_caches_to_gcs', script)


class TestPostLoopSpeedAndQuotaBurst(unittest.TestCase):
    def test_quota_gate_16_worker_burst_recovers_from_429(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import ocr_quota

        gate = ocr_quota.QuotaGate()
        stats = {}
        lock = threading.Lock()
        first_fail = {"done": False}

        def bump(key, delta=1):
            with lock:
                stats[key] = stats.get(key, 0) + delta

        def fake_call(idx):
            with lock:
                if idx == 0 and not first_fail["done"]:
                    first_fail["done"] = True
                    err = RuntimeError("429 RESOURCE_EXHAUSTED")
                    err.status_code = 429
                    raise err
            return idx

        with patch.object(ocr_quota, "_delay", return_value=0.05):
            with ThreadPoolExecutor(max_workers=16) as pool:
                futs = [
                    pool.submit(gate.call, lambda i=i: fake_call(i), 1, bump)
                    for i in range(16)
                ]
                results = [f.result() for f in futs]

        self.assertEqual(results, list(range(16)))
        self.assertEqual(stats.get("rate_limit_events"), 1)
        self.assertEqual(stats.get("retry_requests"), 1)
        self.assertEqual(stats.get("retry_recoveries"), 1)
        self.assertEqual(stats.get("cooldown_skips", 0), 0)

    def test_save_diagnostic_frame_uses_cached_frame_without_opening_video(self):
        import clara

        frame = _make_textured_frame(19, h=180, w=320)
        with TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "diagnostic.png"
            with patch.object(clara.cv2, "VideoCapture", side_effect=AssertionError("should not open video")):
                clara.save_diagnostic_frame(
                    "nonexistent.mp4",
                    {"pixel_corners": [[10, 10], [300, 10], [300, 170], [10, 170]]},
                    {"fg_occluder": 3},
                    out_png,
                    np.eye(3),
                    40.0,
                    cached_frame=frame,
                )
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 0)

    def test_write_raw_tracks_compact_for_small_clips_and_timing_breakdown(self):
        import json
        import clara

        sample = {"frame": 5, "bbox": [1.0, 2.0, 3.0, 4.0], "vit_emb": np.ones(4, dtype=np.float32)}
        tracks = {7: [sample]}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw_tracks.json"
            clara._write_raw_tracks(path, tracks)
            raw = path.read_text(encoding="utf-8")
            self.assertNotIn("\n", raw)
            parsed = json.loads(raw)
            self.assertEqual(parsed, {"7": [{"frame": 5, "bbox": [1.0, 2.0, 3.0, 4.0]}]})
            self.assertIn("vit_emb", sample)

        summary = clara._format_timing_summary(
            1800, 0.1, 20.0, 10.0, 45.0, 450, 1800,
            loop_wall_s=33.7,
            post_loop_breakdown_s={"team_cluster_s": 0.012345, "ocr_wait_s": 31.23456},
        )
        self.assertEqual(
            summary["post_loop_breakdown_s"],
            {"team_cluster_s": 0.0123, "ocr_wait_s": 31.2346},
        )


if __name__ == "__main__":
    unittest.main()
