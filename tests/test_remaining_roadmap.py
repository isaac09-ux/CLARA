"""Tests integrales para la Ola 1, contrato `contact_events`, memoria larga (#5)
y partidos completos en L4 Spot (#9).

Cubren sin GPU ni llamadas de red:
  - Ola 1 (bloqueadores P0 de partido completo y veracidad de reportes):
       * `requirements-gcp.txt` y `Dockerfile.etapa3` incluyen `google-cloud-storage`
         y tope `ultralytics<8.4.266`; `Dockerfile.gcp` propaga `CLARA_TRACKING_REVISION`;
       * `startup_clara.sh` sube `run.log` ANTES del rsync de caches y reutiliza `raw/` en GCS;
       * `run_full_match_l4.sh` usa LF, 6h default, cuotas 65s/4 intentos y vigila el último intento;
       * `JerseyIdentifier` sube `DEFAULT_MAX_RAW_FRAGMENTS=25000` y reporta `evicted_fragments`;
       * `AppearanceBuffer` adelgaza progresivamente tramos largos sin perder cobertura de cola;
       * `QuotaGate` soporta `CLARA_OCR_QUOTA_MAX_WAIT_S=65` y `4` intentos para ventanas RPM de 60 s;
       * `clara._compact_raw_sample` redondea floats (~55 % menos disco) sin mutar el dict en RAM;
       * `lucia_pipeline._build_scouting_report` jamás emite `fast_offense` con 0 toques;
       * `match_report` nunca fabrica `Jump Index` desde `torso_lean_deg_max` ni clasifica
         toques sin etiqueta como `Freeball`;
       * `src/touch_machine.py` fue retirado limpiamente y `src/contact_events.py` preserva
         proveniencia `run`, penalización exponencial por hueco y etiquetado de saque en piso.
  - #5 Memoria de jugadoras (> 0.25 s) vía C-RADIOv4 centrado por media de equipo.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from appearance_buffer import AppearanceBuffer  # noqa: E402
import clara  # noqa: E402
import contact_events as ce  # noqa: E402
import jersey_id  # noqa: E402
import lucia_pipeline  # noqa: E402
import ocr_quota  # noqa: E402
from player_registry import rebuild  # noqa: E402
from rally_engine import poses as rally_poses  # noqa: E402
from scripts.gcp import benchmark_players  # noqa: E402


def _unit_vec(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return (arr / np.linalg.norm(arr)).tolist()


def _team_embedding(trait_axis, trait_weight=0.22, dim=16, noise=0.0):
    v = np.zeros(dim, dtype=np.float64)
    v[0] = 1.0
    v[trait_axis] = trait_weight
    if noise:
        v[dim - 1] = noise
    return _unit_vec(v)


def _make_match_with_gallery(fps=60, include_epoch=None):
    data = dict(fps=fps, stride=1, tracks=[], track_samples=[])
    confirmed_specs = [
        (1, 2, 1, 0, 200),
        (2, 11, 2, 0, 200),
        (3, 14, 3, 0, 200),
        (4, 19, 4, 0, 200),
    ]
    for tid, num, axis, start, end in confirmed_specs:
        votes = [dict(legible=True, frame=start, reading=num),
                 dict(legible=True, frame=start + 10, reading=num)]
        ident = dict(number=num, confidence=0.98, scope_stable=True,
                     identity_scope="side:A", per_image=votes,
                     auto_merge_eligible=True)
        row = dict(
            id=tid, samples=end - start, side="A", team="A",
            appearance_embedding=_team_embedding(axis),
            raw_spans=[[tid, start, end - 1]],
            identity=ident,
        )
        if include_epoch is not None:
            row["orientation_epoch"] = include_epoch
        data["tracks"].append(row)
        data["track_samples"].append(dict(
            id=tid,
            samples=[dict(frame=f, fragment=tid, court_x=2.0, court_y=4.0)
                     for f in range(start, end)],
        ))
    return data


def _add_provisional(data, tid, start, end, emb, *, side="A", team="A",
                     raw_origin=None, epoch=None):
    row = dict(
        id=tid, samples=end - start, side=side, team=team,
        appearance_embedding=emb,
        raw_spans=[[raw_origin if raw_origin is not None else tid, start, end - 1]],
        identity=dict(number=None, confidence=0.0, scope_stable=True,
                      identity_scope=f"side:{side}", per_image=[],
                      auto_merge_eligible=False),
    )
    if epoch is not None:
        row["orientation_epoch"] = epoch
    data["tracks"].append(row)
    data["track_samples"].append(dict(
        id=tid,
        samples=[dict(frame=f, fragment=tid, court_x=6.0, court_y=5.0)
                 for f in range(start, end)],
    ))


class TestLongAbsenceMemory(unittest.TestCase):
    """#5: Memoria de jugadoras tras ausencias prolongadas (> 0.25 s)."""

    def test_team_centered_radio_recovers_15min_return_review_only(self):
        d = _make_match_with_gallery(fps=60)
        q_emb = _team_embedding(trait_axis=3, trait_weight=0.23, noise=0.02)
        _add_provisional(d, 50, 54000, 54060, q_emb)
        raw_vs_other = sum(a * b for a, b in zip(q_emb, d["tracks"][0]["appearance_embedding"]))
        self.assertGreater(raw_vs_other, 0.95)

        d["touches"] = [dict(frame=54020, track_id=50, gate_verdict="real")]
        reg = rebuild(d)

        self.assertEqual(reg["appearance_suggestions"], [])
        self.assertEqual(len(reg["long_absence_suggestions"]), 1)
        prop = reg["long_absence_suggestions"][0]
        self.assertEqual(prop["provisional_track_id"], 50)
        self.assertEqual(prop["candidate_player_id"], "P0003")
        self.assertEqual(prop["confirmed_track_ids"], [3])
        self.assertTrue(prop["review_required"])
        self.assertEqual(prop["gap_frames"], 54000 - 199)
        self.assertGreaterEqual(prop["centered_cosine"], 0.85)
        self.assertGreaterEqual(prop["margin"], 0.50)

        row50 = next(r for r in d["tracks"] if r["id"] == 50)
        self.assertEqual(row50["player_status"], "provisional")
        self.assertIsNone(row50["identity"]["number"])
        self.assertFalse(d["touches_by_player"])

        d_rev = deepcopy(d)
        d_rev["tracks"].reverse()
        d_rev["track_samples"].reverse()
        self.assertEqual(rebuild(d_rev)["long_absence_suggestions"], reg["long_absence_suggestions"])

    def test_abstains_on_coexistence_low_margin_short_gap_coach_and_side_change(self):
        d = _make_match_with_gallery(fps=60)
        _add_provisional(d, 50, 100, 150, _team_embedding(3))
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        d = _make_match_with_gallery(fps=60)
        ambig = np.zeros(16)
        ambig[0] = 1.0
        ambig[3] = 0.16
        ambig[4] = 0.15
        _add_provisional(d, 50, 5000, 5060, _unit_vec(ambig))
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        d = _make_match_with_gallery(fps=60)
        _add_provisional(d, 50, 209, 250, _team_embedding(3))
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        d = _make_match_with_gallery(fps=60)
        coach = np.zeros(16)
        coach[0] = 0.70
        coach[3] = 0.20
        coach[10] = 0.68
        _add_provisional(d, 50, 5000, 5060, _unit_vec(coach))
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        d = _make_match_with_gallery(fps=60, include_epoch=1)
        _add_provisional(d, 50, 5000, 5060, _team_embedding(3), epoch=2)
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        d = _make_match_with_gallery(fps=60)
        _add_provisional(d, 50, 5000, 5060, _team_embedding(3), raw_origin=3)
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        d = _make_match_with_gallery(fps=60)
        d["tracks"] = d["tracks"][:2]
        d["track_samples"] = d["track_samples"][:2]
        _add_provisional(d, 50, 5000, 5060, _team_embedding(1))
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        d = _make_match_with_gallery(fps=60)
        _add_provisional(d, 50, 5000, 5060, _team_embedding(3))
        _add_provisional(d, 51, 5020, 5080, _team_embedding(3))
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

    def test_benchmark_audit_validates_long_absence_suggestions(self):
        d = _make_match_with_gallery(fps=60)
        _add_provisional(d, 50, 1200, 1260, _team_embedding(3))
        rebuild(d)
        report = benchmark_players.audit(d)
        self.assertEqual(len(report["propuestas_ausencia_larga"]), 1)

        broken = deepcopy(d)
        broken["player_registry"]["long_absence_suggestions"][0]["margin"] = 0.05
        with self.assertRaises(ValueError):
            benchmark_players.audit(broken)


class TestWave1TruthfulnessAndContactContract(unittest.TestCase):
    """Ola 1: veracidad de métricas, retiro de touch_machine y contrato contact_events."""

    def test_touch_machine_and_touch_gate_removed_and_contracts_preserved(self):
        self.assertFalse((ROOT / "src" / "touch_machine.py").exists())
        self.assertFalse((ROOT / "src" / "touch_gate.py").exists())
        # Etiquetado de saque prefiere pies de la sacadora (z=0) sobre balón aéreo
        touches = [
            {"frame": 100, "rally_id": 0, "seq_in_rally": 0, "track_id": 7, "court_y": 4.5},
            {"frame": 150, "rally_id": 0, "seq_in_rally": 1, "track_id": 12, "court_y": 14.0},
        ]
        tracks = {
            7: [{"frame": 100, "court_x": 4.0, "court_y": 0.3}],
            12: [{"frame": 150, "court_x": 4.5, "court_y": 14.0}],
        }
        self.assertEqual(ce.label_serve_and_reception(deepcopy(touches), (9.0, 18.0)), 0)
        self.assertEqual(ce.label_serve_and_reception(touches, (9.0, 18.0), tracks=tracks, fps=60.0), 2)
        self.assertEqual(touches[0]["label"], "serve")
        self.assertEqual(touches[1]["label"], "reception")

        # Lector streaming acotado en RAM en rally_engine.poses filtra solo cuadros vecinos
        with tempfile.TemporaryDirectory() as d:
            rp = Path(d) / "raw_tracks.json"
            rp.write_text(json.dumps({
                "1": [{"frame": f, "bbox": [100, 100, 140, 280]} for f in range(0, 500, 10)],
                "2": [{"frame": f, "bbox": [200, 100, 240, 280]} for f in range(0, 500, 10)],
            }), encoding="utf-8")
            streamed = rally_poses.load_raw_tracks_for_frames(rp, [100, 300], max_gap=15)
            self.assertEqual([s["frame"] for s in streamed["1"]], [90, 100, 110, 290, 300, 310])

    def test_lucia_scouting_report_never_hallucinates_fast_offense_without_touches(self):
        data = {
            "calibrated": True,
            "court_size_m": [9.0, 18.0],
            "rallies": [{"start_frame": 0, "end_frame": 200}, {"start_frame": 300, "end_frame": 500}],
            "tracks": [{"id": 1, "side": "A", "samples": 120, "dominant_zone": "A4",
                        "zone_profile_pct": {"A4": 80}}],
            "track_samples": [{"id": 1, "samples": [{"frame": 10, "court_x": 2.0, "court_y": 4.0}]}],
        }
        with tempfile.TemporaryDirectory() as d:
            report = lucia_pipeline._build_scouting_report(Path(d), data=data)
        flags = report["tactical_flags"]
        self.assertNotIn("fast_offense", flags)
        self.assertEqual(flags["touches_status"], "pending_contact_detection")
        self.assertIn("ocupación", flags["zone_preference"])

    def test_match_report_no_fake_jump_index_and_no_fake_freeball(self):
        import match_report
        data = {
            "quality_score": 82,
            "play_summary": {"n_rallies": 1, "total_play_s": 5.0},
            "tracks": [
                {"id": 1, "distance_m": 45.2, "avg_speed_m_per_s": 1.8, "dominant_zone": "A6",
                 "pose_stats": {"torso_lean_deg_max": 68.0}, "reliability": "alta"},
            ],
            "touches": [
                {"frame": 30, "track_id": 1, "label": "serve"},
                {"frame": 90, "track_id": 1},  # sin clasificar: NUNCA "Freeball"
            ],
        }
        html = match_report.generate_normal_mode(data)
        self.assertNotIn("0.68", html)  # torso_lean/100 eliminado
        self.assertIn("N/D", html)
        self.assertIn("Sin clasificar", html)
        self.assertNotIn("Freeball", html)


class TestWave1FullMatchScalingAndGcpContracts(unittest.TestCase):
    """Ola 1: escalabilidad 90-120 min, cuotas Vertex, Docker y scripts Spot."""

    def test_jersey_id_raises_fragment_limit_and_tracks_evictions(self):
        self.assertGreaterEqual(jersey_id.DEFAULT_MAX_RAW_FRAGMENTS, 25000)
        ident = jersey_id.JerseyIdentifier(max_raw_fragments=16)
        self.addCleanup(ident.close)
        ident._candidates = {i: [] for i in range(16)}
        ident._evict_fragment_if_full(99)
        self.assertEqual(ident._evicted_fragments, 1)

    def test_appearance_buffer_adaptive_thinning_bounds_long_track_spill(self):
        buf = AppearanceBuffer(fps=60.0, sample_interval_s=0.25, max_crops_per_track=20)
        self.addCleanup(buf.close)
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        accepted = 0
        for f in range(0, 60 * 300, 15):  # 5 minutos a 4 Hz = 1200 intentos
            if buf.observe(1, f, img, [10, 10, 60, 80]):
                accepted += 1
        # Sin adelgazamiento serían 1200 recortes; con adelgazamiento se reduce >5x
        # manteniendo cobertura hasta el final del tramo.
        self.assertLess(accepted, 200)
        self.assertGreater(accepted, 30)
        self.assertGreater(buf._last_frame[1], 60 * 250)

    def test_quota_gate_survives_60s_rpm_window_when_configured(self):
        stats = Counter()
        gate = ocr_quota.QuotaGate(max_wait_s=65.0, max_attempts=4)
        now = 100.0
        with patch.object(ocr_quota, "time") as mock_time:
            mock_time.monotonic.side_effect = lambda: now
            def _sleep(s):
                nonlocal now
                now += s
            mock_time.sleep.side_effect = _sleep

            calls = 0
            def _req():
                nonlocal calls
                calls += 1
                if calls <= 2:
                    err = RuntimeError("429 RESOURCE_EXHAUSTED")
                    err.response = SimpleNamespace(headers={"Retry-After": "30"})
                    raise err
                return "ok"

            out = gate.call(_req, 1, lambda k, n=1: stats.update({k: n}))
        self.assertEqual(out, "ok")
        self.assertEqual(stats["retry_recoveries"], 1)
        self.assertEqual(stats["cooldown_skips"], 0)
        self.assertGreaterEqual(now, 160.0)

    def test_compact_raw_sample_rounds_without_mutating_original(self):
        sample = {
            "frame": 42,
            "court_x": 3.123456789,
            "court_y": 7.987654321,
            "conf": 0.9123456,
            "bbox": [100.12345, 200.67891, 160.44444, 380.99999],
            "pose": {"kp": [[110.1234, 220.5678]], "sc": [0.987654], "avg": 0.91234},
            "vit_emb": [0.1, 0.2],
        }
        compact = clara._compact_raw_sample(sample)
        self.assertNotIn("vit_emb", compact)
        self.assertEqual(compact["bbox"], [100.1, 200.7, 160.4, 381.0])
        self.assertEqual(compact["court_x"], 3.123)
        self.assertEqual(compact["pose"]["kp"], [[110.1, 220.6]])
        self.assertEqual(compact["pose"]["sc"], [0.988])
        # Original intacto
        self.assertIn("vit_emb", sample)
        self.assertAlmostEqual(sample["bbox"][0], 100.12345)

    def test_gcp_packaging_dockerfiles_and_spot_scripts_contracts(self):
        reqs = (ROOT / "requirements-gcp.txt").read_text(encoding="utf-8")
        self.assertIn("google-cloud-storage", reqs)
        self.assertIn("ultralytics>=8.4.0,<8.4.266", reqs)
        self.assertNotIn("pytorch-lightning", reqs)

        df_e3 = (ROOT / "scripts" / "gcp" / "Dockerfile.etapa3").read_text(encoding="utf-8")
        self.assertIn("google-cloud-storage", df_e3)
        self.assertNotIn("distutils", df_e3)

        df_gcp = (ROOT / "Dockerfile.gcp").read_text(encoding="utf-8")
        self.assertIn("CLARA_TRACKING_REVISION", df_gcp)

        startup = (ROOT / "scripts" / "gcp" / "startup_clara.sh").read_text(encoding="utf-8")
        idx_log = startup.index('gcloud storage cp "${LOG_FILE}"')
        idx_sync = startup.index("sync_trt_engines_to_gcs || true")
        self.assertLess(idx_log, idx_sync, "run.log debe subirse ANTES del rsync de caches")
        self.assertIn('RAW_GCS="gs://${BUCKET}/raw/${MATCH_ID}.mp4"', startup)

        script = ROOT / "scripts" / "gcp" / "run_full_match_l4.sh"
        raw = script.read_bytes()
        self.assertNotIn(b"\r\n", raw, "El script bash debe usar fin de línea LF")
        text = raw.decode("utf-8")
        for token in (
            'MAX_RUN_DURATION="${MAX_RUN_DURATION:-6h}"',
            "SPOT_CHECKPOINT=1",
            "CLARA_OCR_QUOTA_MAX_WAIT_S",
            "CLARA_OCR_QUOTA_MAX_ATTEMPTS",
            "--yolo-trt-rect",
            "--yolo-trt-batch 4",
            "--vballnet-trt",
            "--vballnet-batch 4",
            "nvidia/C-RADIOv4-SO400M",
            "gemini-helium",
            "CLARA_VBALLNET_COMPACT=1",
            "Dockerfile.etapa3",
            "--resume",
            "compute.instances.preempted",
            "retries_used >= MAX_RETRIES",
        ):
            self.assertIn(token, text, f"Falta {token} en run_full_match_l4.sh")


if __name__ == "__main__":
    unittest.main()
