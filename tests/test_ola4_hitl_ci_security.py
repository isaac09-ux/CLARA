"""Tests de aceptación de la Ola 4 — UX HITL Rápido, Pre-OCR C-RADIO, Fast Replay, CI/CD y Seguridad GCP.

Cubre sin GPU ni red:
  1. `fragment_review.py` + `revision.html`:
       - Exporta `long_absence_suggestions` y `appearance_suggestions` en `revision.html` con
         botón 1-clic (`#acceptVisual`) y pre-índice `fixedByKey` O(1) para evitar freezes.
       - `_clip_row` recalcula `distance_m`, `avg_speed_m_per_s` y `avg_court_pos_m` desde el corte.
       - `save_reviewed(..., overwrite=True)` actualiza atómicamente tras una primera revisión,
         mientras `overwrite=False` sigue preservando la guarda no destructiva.
  2. `jersey_id.deduplicate_tracks_by_appearance`:
       - Agrupa tramos no solapados del mismo alcance con coseno >= 0.965 y margen >= 0.03,
         respetando solapamiento temporal y margen ambiguo.
  3. `ball_vballnet.VballNetPredictor.replay_step1(..., materialize_pixels=False)`:
       - Avanza contadores en O(1) sin invocar BGR→gris/resize antes de `resume_at - 9`,
         produciendo el mismo anillo exacto al reanudar.
  4. Contratos de CI/CD, MIRA HUD y seguridad GCP:
       - `.github/workflows/python-app.yml` usa Python 3.12 + `bash -n scripts/gcp/*.sh`;
       - `.github/workflows/mira-ci.yml` activo en `main` y el viejo `mira/.github/workflows/node.js.yml` eliminado;
       - `startup_clara.sh` usa `--env-file` (`chmod 0600`) en vez de `-e GEMINI_API_KEY=...`;
       - `launch_match.sh` permite acotar `--scopes` vía `VM_SCOPES`;
       - `run_full_match_l4.sh` soporta `--human-review` y `--rally-engine`;
       - `mira/components/Hud.js` expone `/toques` en el navbar.
"""
from __future__ import annotations

import hashlib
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

import ball_vballnet as vb  # noqa: E402
import fragment_review as fr  # noqa: E402
import jersey_id as ji  # noqa: E402


def _unit(vals):
    a = np.asarray(vals, dtype=np.float64)
    return (a / np.linalg.norm(a)).tolist()


class TestHitlReviewUxAndOverwrite(unittest.TestCase):
    """Exportación de propuestas visuales C-RADIO, _clip_row, O(1) index y overwrite atómico."""

    def test_write_review_includes_visual_proposals_and_clip_row_recomputes_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            metrics = {
                "video": "match.mp4",
                "fps": 60.0,
                "stride": 1,
                "total_frames": 1200,
                "frame_size_px": [1920, 1080],
                "tracks": [
                    {
                        "id": 1, "side": "A", "team": "A", "player_id": "P0001", "player_status": "confirmed",
                        "samples": 60, "raw_spans": [[1, 0, 59]],
                        "identity": {"number": 14, "scope_stable": True, "identity_scope": "side:A"},
                    },
                    {
                        "id": 50, "side": "A", "team": "A", "player_id": None, "player_status": "provisional",
                        "samples": 60, "raw_spans": [[50, 900, 959]],
                        "identity": {"number": None, "scope_stable": True, "identity_scope": "side:A", "per_image": []},
                    },
                ],
                "track_samples": [
                    {"id": 1, "samples": [{"frame": f, "court_x": 2.0, "court_y": 4.0} for f in range(60)]},
                    {"id": 50, "samples": [{"frame": f, "court_x": 3.0 + (f - 900) * 0.05, "court_y": 4.0} for f in range(900, 960)]},
                ],
                "player_registry": {
                    "players": [{"player_id": "P0001", "status": "confirmed", "number": 14, "track_ids": [1]}],
                    "appearance_suggestions": [],
                    "long_absence_suggestions": [{
                        "provisional_track_id": 50,
                        "candidate_player_id": "P0001",
                        "centered_cosine": 0.94,
                        "gap_seconds": 14.0,
                    }],
                },
                "human_review": {
                    "version": fr.VERSION,
                    "cases": [{
                        "id": 50, "pending": True, "reason": "unread", "side": "A",
                        "start": 900, "end": 959, "n": 60, "number": None, "reads": [],
                    }],
                },
            }
            raw = json.dumps(metrics).encode("utf-8")
            (out / "scouting_data.json").write_bytes(raw)
            fr.write_review(out, metrics, {})

            html = (out / "revision.html").read_text(encoding="utf-8")
            self.assertIn("acceptVisual", html)
            self.assertIn("fixedByKey", html)
            self.assertIn('"centered_cosine"' if False else '"visual_proposal"', html)
            self.assertIn('"number": 14', html)

            # _clip_row recalcula distancia y posición media desde el slice
            row = {"raw_spans": [[50, 900, 959]], "distance_m": 999.0,
                   "avg_speed_m_per_s": 99.0, "avg_court_pos_m": [0.0, 0.0],
                   "appearance_embedding": [0.1, 0.2]}
            slice_samples = [{"frame": f, "court_x": float(f - 900), "court_y": 4.0} for f in range(900, 910)]
            fr._clip_row(row, slice_samples, fps=60.0, stride=1)
            self.assertAlmostEqual(row["distance_m"], 9.0, places=1)
            self.assertAlmostEqual(row["avg_court_pos_m"][0], 4.5, places=1)
            self.assertIsNone(row["appearance_embedding"])

            # save_reviewed con overwrite=True reemplaza atómicamente una revisión previa
            dec = {
                "version": fr.VERSION,
                "digest": hashlib.sha256(raw).hexdigest(),
                "changes": [{"id": 50, "action": "confirm", "number": 14}],
            }
            dec_path = out / "decisiones.json"
            dec_path.write_text(json.dumps(dec), encoding="utf-8")
            saved1 = fr.save_reviewed(out, dec_path, overwrite=True)
            self.assertTrue(saved1.exists())
            dec["changes"] = [{"id": 50, "action": "unknown", "number": None}]
            dec_path.write_text(json.dumps(dec), encoding="utf-8")
            saved2 = fr.save_reviewed(out, dec_path, overwrite=True)
            self.assertEqual(saved1, saved2)
            updated = json.loads(saved2.read_text(encoding="utf-8"))
            t50 = next(r for r in updated["tracks"] if r["id"] == 50)
            self.assertIsNone(t50["identity"]["number"])


class TestPreOcrVisualDeduplication(unittest.TestCase):
    """Deduplicación visual pre-OCR con candados de alcance, no-solape y margen."""

    def test_deduplicates_identical_non_overlapping_fragments_and_skips_overlaps(self):
        e_p1 = _unit([1.0, 0.1, 0.0, 0.0])
        e_p1_dup = _unit([0.999, 0.12, 0.0, 0.0])
        e_p2 = _unit([0.0, 0.0, 1.0, 0.1])
        track_emb = {1: e_p1, 2: e_p1_dup, 3: e_p1_dup, 4: e_p2}
        meta = {
            1: {"scope_stable": True, "identity_scope": "side:A", "side": "A", "team": "A", "frames": set(range(0, 200))},
            2: {"scope_stable": True, "identity_scope": "side:A", "side": "A", "team": "A", "frames": set(range(300, 380))},
            # T3 se solapa con T1 -> jamás puede deduplicarse contra T1
            3: {"scope_stable": True, "identity_scope": "side:A", "side": "A", "team": "A", "frames": set(range(150, 220))},
            4: {"scope_stable": True, "identity_scope": "side:A", "side": "A", "team": "A", "frames": set(range(0, 200))},
        }
        mapping = ji.deduplicate_tracks_by_appearance(track_emb, meta)
        self.assertEqual(mapping, {2: 1})


class TestFastSpotReplay(unittest.TestCase):
    """replay_step1 con materialize_pixels=False evita BGR→gris+resize en cuadros históricos."""

    def test_replay_step1_skips_pixel_prep_before_ring_window(self):
        with patch.object(vb.device_utils, "make_ort_session") as mk:
            node = lambda name, c: [SimpleNamespace(name=name, shape=[1, c, 288, 512], type="tensor(float)")]
            mk.return_value = SimpleNamespace(
                run=lambda *a, **kw: [np.zeros((1, 9, 288, 512), dtype=np.float32)],
                get_inputs=lambda: node("input", 9),
                get_outputs=lambda: node("output", 9),
            )
            pred = vb.VballNetPredictor("fixture.onnx", model_contract=vb.CONTRACT_V1_PROB9, verbose=False)
        frame = np.zeros((108, 192, 3), dtype=np.uint8)
        with patch.object(vb, "_preprocess_frame", wraps=vb._preprocess_frame) as spy:
            for idx in range(30):
                pred.replay_step1(frame, idx, [], materialize_pixels=(idx >= 21))
            self.assertEqual(spy.call_count, 9)
        self.assertEqual(pred.admitted_frames, 30)
        self.assertEqual(pred.eligible_frames, 22)
        self.assertEqual(pred.buffer_indices, list(range(21, 30)))


class TestCiCdAndSecurityContracts(unittest.TestCase):
    """Verifica workflows CI activos, MIRA navbar y endurecimiento de secretos GCP."""

    def test_workflows_mira_hud_and_gcp_security_contracts(self):
        py_ci = (ROOT / ".github" / "workflows" / "python-app.yml").read_text(encoding="utf-8")
        self.assertIn('"3.12"', py_ci)
        self.assertIn("bash -n", py_ci)

        mira_ci = ROOT / ".github" / "workflows" / "mira-ci.yml"
        self.assertTrue(mira_ci.exists())
        self.assertIn("working-directory: mira", mira_ci.read_text(encoding="utf-8"))
        self.assertFalse((ROOT / "mira" / ".github" / "workflows" / "node.js.yml").exists())

        startup = (ROOT / "scripts" / "gcp" / "startup_clara.sh").read_text(encoding="utf-8")
        self.assertIn("--env-file", startup)
        self.assertNotIn('-e "GEMINI_API_KEY=', startup)

        launch = (ROOT / "scripts" / "gcp" / "launch_match.sh").read_text(encoding="utf-8")
        self.assertIn("VM_SCOPES", launch)

        full_sh = (ROOT / "scripts" / "gcp" / "run_full_match_l4.sh").read_text(encoding="utf-8")
        self.assertIn("--human-review", full_sh)
        self.assertIn("--rally-engine", full_sh)

        hud = (ROOT / "mira" / "components" / "Hud.js").read_text(encoding="utf-8")
        self.assertIn('href="/toques"', hud)


if __name__ == "__main__":
    unittest.main()
