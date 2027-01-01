"""Suite de aceptación de Ola 5: Conector Neural, Modo Sombra, `--dump-windows`,
Set-of-Mark (SoM) + HITL y Empaquetado de Shards `.safetensors`.

Cubre sin red ni GPU real:
  1. `NeuralInteractionBackend` (arquitectura exacta `ModelConfig(128, 4, 384, 2, 2)`):
     - Carga pesos y temperaturas (`temperature_who`, `temperature_action`) desde `.safetensors`;
     - Aplica `softmax(logits / temperature)` exacto;
     - Mantiene shapes estáticos XLA/L4 con 2, 6, 12 y 14 jugadoras y cero masa en padding.
  2. Modo `shadow`:
     - No altera el veredicto de `biomechanical`;
     - Reporta `who_agreement`, `action_agreement` y `mean_entropy_diff`;
     - Fallback limpio con warning cuando falta `--scorer-weights`.
  3. `--dump-windows`:
     - Exporta tensores exactos `(31, 10)`, `(31, 12, 78)`, `(31, 12)`, `(31, 4)`, `(10,)`
       en `float16`/`bool`;
     - Clasifica `tier1_auto_silver`, `tier2_vlm_gold` y muestrea `tier3_hard_negative`
       (`WHO_FALSE_CP=14`, `ACTION_NONE=7`).
  4. `tools/dataset_builder/build_som_labels.py`:
     - Valida JSON cerrado, descarta `UNCERTAIN`/`OTHER_PLAYER` y contradicciones FIVB,
       re-centra ventanas cuando `contact_frame_offset != 0`, renderiza micro-clip SoM
       y aplica prioridad HITL (`sample_weight = 1.0`).
  5. `tools/dataset_builder/pack_shards.py`:
     - 0 fuga de `match_id` entre `train`, `val` y `test`;
     - Shards `.safetensors` con las 9 claves exactas legibles por `safetensors.torch.load_file`
       y compatibles end-to-end con `NeuralInteractionBackend.predict_batch`;
     - Prioridad de etiquetas HITL (`sample_weight = 1.0`), `manifest` y `vocab.json`.
  6. Higiene de repo y contratos CLI/GCP (`.gitignore`, `run_full_match_l4.sh`, `lucia_pipeline.py`).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from safetensors.torch import load_file
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import lucia_pipeline  # noqa: E402
from player_registry import rebuild  # noqa: E402
from rally_engine import (  # noqa: E402
    ACTION_NONE,
    Changepoint3D,
    GRAVITY_MPS2,
    InteractionScorer,
    InteractionScorerConfig,
    ModelConfig,
    NeuralInteractionBackend,
    RallyEngine,
    RallyEngineConfig,
    TIER_AUTO_SILVER,
    TIER_HARD_NEGATIVE,
    TIER_VLM_GOLD,
    WHO_FALSE_CP,
    build_interaction_window,
    window_to_neural_tensors,
)
from rally_engine.engine import main as rally_engine_main  # noqa: E402
from tools.dataset_builder import (  # noqa: E402
    SHARD_TENSOR_KEYS,
    apply_hitl_overrides,
    build_som_labels,
    pack_shards,
    recenter_window_tensors,
    render_som_clip,
    split_matches_strict,
    validate_som_response,
)
from tests.test_rally_engine import (  # noqa: E402
    _make_broadcast_camera,
    _make_skeleton_3d,
    _project_skeleton_sample,
    _simulate_piecewise_ball,
)


def _build_synthetic_scouting_rally(match_id: str = "match_synth", seed: int = 29) -> dict:
    """Genera un partido sintético completo con 2 contactos reales y vuelo libre intermedio."""
    fps = 60.0
    cam, K, rvec, tvec = _make_broadcast_camera()
    f1, f2 = 36, 120
    p1 = np.array([4.5, 0.8, 2.35], dtype=np.float64)
    p2 = np.array([4.8, 14.5, 1.20], dtype=np.float64)
    dt12 = (f2 - f1) / fps
    v12 = (p2 - p1) / dt12 + np.array([0.0, 0.0, 0.5 * GRAVITY_MPS2 * dt12])

    v_toss = np.array([0.0, 0.2, -1.0], dtype=np.float64)
    dt_pre = -f1 / fps
    p0 = p1 + v_toss * dt_pre + np.array([0.0, 0.0, -0.5 * GRAVITY_MPS2 * dt_pre * dt_pre])
    v0 = v_toss + np.array([0.0, 0.0, -GRAVITY_MPS2 * dt_pre])
    v23 = np.array([0.5, -5.5, 5.2], dtype=np.float64)

    ball_track, _ = _simulate_piecewise_ball(
        [(0, f1, p0, v0), (f1, f2, p1, v12), (f2, 165, p2, v23)],
        fps, cam, noise_px=0.35, seed=seed,
    )

    kp_a1 = _make_skeleton_3d(4.5, 0.8, jump_z=0.15, arm_target=tuple(p1))
    kp_b1 = _make_skeleton_3d(4.8, 14.5, jump_z=0.0, arm_target=tuple(p2))
    # Jugadora de paso bajo la parábola (genera cruce 2D útil para hard negative)
    kp_mid = _make_skeleton_3d(4.6, 8.0, jump_z=0.0, wrist_reach_z=1.35)

    scouting = {
        "match_id": match_id,
        "video": f"{match_id}.mp4",
        "fps": fps,
        "stride": 1,
        "court_size_m": [9.0, 18.0],
        "net_y": 9.0,
        "frame_size_px": [1920, 1080],
        "calibration": {"K": K.tolist(), "rvec": rvec.tolist(), "tvec": tvec.tolist()},
        "run": {"run_id": f"run_{match_id}", "git_sha": "test_ola5"},
        "ball_track": ball_track,
        "tracks": [
            {
                "id": 1, "side": "A", "team": "A", "samples": 166,
                "raw_spans": [[1, 0, 165]],
                "identity": {
                    "number": 7, "confidence": 0.98, "scope_stable": True,
                    "identity_scope": "side:A", "auto_merge_eligible": True,
                    "per_image": [{"legible": True, "frame": 10, "reading": 7},
                                  {"legible": True, "frame": 40, "reading": 7}],
                },
            },
            {
                "id": 2, "side": "B", "team": "B", "samples": 166,
                "raw_spans": [[2, 0, 165]],
                "identity": {
                    "number": 12, "confidence": 0.98, "scope_stable": True,
                    "identity_scope": "side:B", "auto_merge_eligible": True,
                    "per_image": [{"legible": True, "frame": 100, "reading": 12},
                                  {"legible": True, "frame": 130, "reading": 12}],
                },
            },
            {
                "id": 3, "side": "A", "team": "A", "samples": 166,
                "raw_spans": [[3, 0, 165]],
                "identity": {
                    "number": 4, "confidence": 0.98, "scope_stable": True,
                    "identity_scope": "side:A", "auto_merge_eligible": True,
                    "per_image": [{"legible": True, "frame": 60, "reading": 4},
                                  {"legible": True, "frame": 90, "reading": 4}],
                },
            },
        ],
        "track_samples": [
            {"id": 1, "samples": [_project_skeleton_sample(f, 4.5, 0.8, kp_a1, cam) for f in range(166)]},
            {"id": 2, "samples": [_project_skeleton_sample(f, 4.8, 14.5, kp_b1, cam) for f in range(166)]},
            {"id": 3, "samples": [_project_skeleton_sample(f, 4.6, 8.0, kp_mid, cam) for f in range(166)]},
        ],
    }
    rebuild(scouting)
    return scouting


class TestNeuralInteractionBackendAndShadow(unittest.TestCase):
    """Criterio 1 y 2: Carga .safetensors, temperatura, shapes estáticos y modo sombra."""

    def test_neural_backend_safetensors_temperature_and_static_shapes(self):
        torch.manual_seed(123)
        cfg = ModelConfig(d_model=128, n_heads=4, d_ff=384, n_spatial_layers=2, n_temporal_layers=2)
        src_backend = NeuralInteractionBackend(model_config=cfg, device="cpu")

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "scorer_ola5.safetensors"
            src_backend.save_checkpoint(ckpt, temperature_who=2.5, temperature_action=0.5)

            loaded = NeuralInteractionBackend(ckpt, model_config=cfg, device="cpu")
            self.assertAlmostEqual(loaded.temperature_who, 2.5, places=5)
            self.assertAlmostEqual(loaded.temperature_action, 0.5, places=5)

            cam, _, _, _ = _make_broadcast_camera()
            f_c = 40
            cp = Changepoint3D(
                frame_idx=f_c, time_s=f_c / 60.0, img_x=960.0, img_y=450.0,
                pos_3d=(4.5, 8.5, 2.2), vel_in_3d=(0.0, -3.0, -1.0),
                vel_out_3d=(0.5, 4.0, 2.5), impulse_vec_3d=(0.5, 7.0, 3.5),
                ballistic_residual=10.0, changepoint_confidence=0.92,
                changepoint_type="player_contact", bic_gain=180.0,
            )
            traj = {f: (4.5, 8.5, 2.2) for f in range(f_c - 15, f_c + 16)}
            vel = {f: (0.5, 7.0, 3.5) for f in range(f_c - 15, f_c + 16)}

            scorer_neural = InteractionScorer(
                InteractionScorerConfig(backend="neural", scorer_weights=str(ckpt), neural_model=cfg),
                device="cpu",
            )

            for n_players in (2, 6, 12, 14):
                tracks = {}
                meta = {}
                for i in range(n_players):
                    gx = 1.0 + (i % 6) * 1.4
                    gy = 4.0 + (i // 6) * 6.0
                    kp3 = _make_skeleton_3d(gx, gy, jump_z=0.0, wrist_reach_z=1.5)
                    tracks[i + 1] = [
                        _project_skeleton_sample(f, gx, gy, kp3, cam)
                        for f in range(f_c - 15, f_c + 16)
                    ]
                    meta[i + 1] = {"side": "A" if gy < 9.0 else "B", "player_id": f"P{i + 1:04d}"}

                win = build_interaction_window(
                    cp, fps=60.0, camera=cam, trajectory_3d=traj, velocity_3d=vel,
                    track_samples=tracks, track_meta=meta, net_y=9.0,
                )
                tensors = window_to_neural_tensors(win, cp, net_y=9.0)
                self.assertEqual(tensors["ball_seq"].shape, (31, 10))
                self.assertEqual(tensors["player_seq"].shape, (31, 12, 78))
                self.assertEqual(tensors["player_mask"].shape, (31, 12))
                self.assertEqual(tensors["audio_seq"].shape, (31, 4))
                self.assertEqual(tensors["event_vec"].shape, (10,))

                who_p, act_p, who_logits, act_logits = loaded.predict_batch(
                    torch.from_numpy(tensors["ball_seq"]).unsqueeze(0),
                    torch.from_numpy(tensors["player_seq"]).unsqueeze(0),
                    torch.from_numpy(tensors["player_mask"]).unsqueeze(0),
                    torch.from_numpy(tensors["audio_seq"]).unsqueeze(0),
                    torch.from_numpy(tensors["event_vec"]).unsqueeze(0),
                )
                self.assertEqual(who_p.shape, (1, 15))
                self.assertEqual(act_p.shape, (1, 8))
                self.assertAlmostEqual(float(who_p[0].sum()), 1.0, places=5)
                self.assertAlmostEqual(float(act_p[0].sum()), 1.0, places=5)

                # Verificar softmax(logits / temperature) exacto en cabeza action
                exp_act = torch.softmax(torch.from_numpy(act_logits[0]) / 0.5, dim=-1).numpy()
                np.testing.assert_allclose(act_p[0], exp_act, rtol=1e-4, atol=1e-5)

                # Verificar cero masa en slots con padding
                active_n = min(n_players, 12)
                if active_n < 12:
                    self.assertEqual(float(who_p[0, active_n:12].sum()), 0.0)

                scores = scorer_neural.score(win, cp, net_y=9.0)
                self.assertEqual(scores.backend, "neural")
                self.assertAlmostEqual(sum(c.prob for c in scores.candidates), 1.0, places=5)
                if active_n < 12:
                    self.assertEqual(float(scores.player_action_probs[active_n:, :].sum()), 0.0)

        # Neural sin pesos debe fallar explícitamente
        with self.assertRaises(ValueError):
            InteractionScorer(InteractionScorerConfig(backend="neural", scorer_weights=None))

    def test_shadow_mode_preserves_biomechanical_verdict_and_reports_agreement(self):
        torch.manual_seed(7)
        scouting = _build_synthetic_scouting_rally("match_shadow")

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "shadow.safetensors"
            NeuralInteractionBackend().save_checkpoint(ckpt, temperature_who=1.2, temperature_action=1.1)

            eng_bio = RallyEngine(RallyEngineConfig(scorer=InteractionScorerConfig(backend="biomechanical")))
            out_bio = eng_bio.process(scouting)

            eng_shadow = RallyEngine(
                RallyEngineConfig(
                    scorer=InteractionScorerConfig(backend="shadow", scorer_weights=str(ckpt))
                )
            )
            out_shadow = eng_shadow.process(scouting)

            # El modo sombra JAMÁS altera los toques ni decisiones de biomechanical
            self.assertEqual(out_shadow["touches"], out_bio["touches"])
            st = out_shadow["rally_engine_summary"]["shadow_telemetry"]
            self.assertTrue(st["active"])
            self.assertGreater(st["evaluated"], 0)
            self.assertGreaterEqual(st["who_agreement"], 0.0)
            self.assertLessEqual(st["who_agreement"], 1.0)
            self.assertGreaterEqual(st["action_agreement"], 0.0)
            self.assertLessEqual(st["action_agreement"], 1.0)
            self.assertIsNotNone(st["mean_entropy_diff"])

            # Fallback limpio cuando --scorer-weights no existe en modo shadow
            with self.assertLogs("clara.rally_engine", level=logging.WARNING) as logs:
                eng_missing = RallyEngine(
                    RallyEngineConfig(
                        scorer=InteractionScorerConfig(
                            backend="shadow",
                            scorer_weights=str(Path(td) / "no_existe.safetensors"),
                        )
                    )
                )
                out_missing = eng_missing.process(scouting)
            self.assertTrue(any("Modo shadow sin checkpoint" in m for m in logs.output))
            self.assertEqual(out_missing["touches"], out_bio["touches"])
            self.assertFalse(out_missing["rally_engine_summary"]["shadow_telemetry"]["active"])


class TestWindowDumperAndDatasetBuilder(unittest.TestCase):
    """Criterios 3, 4 y 5: `--dump-windows`, SoM + HITL y `pack_shards.py`."""

    def test_dump_windows_exact_shapes_dtypes_and_tiers(self):
        scouting = _build_synthetic_scouting_rally("match_dump_01")
        with tempfile.TemporaryDirectory() as td:
            dump_dir = Path(td) / "dumped"
            eng = RallyEngine(RallyEngineConfig(scorer=InteractionScorerConfig(backend="biomechanical")))
            out = eng.process(scouting, dump_windows_dir=dump_dir, match_id="match_dump_01")

            wd = out["rally_engine_summary"]["window_dump"]
            npz_path = Path(wd["windows_npz"])
            meta_path = Path(wd["meta_jsonl"])
            self.assertTrue(npz_path.is_file())
            self.assertTrue(meta_path.is_file())

            rows = [json.loads(ln) for ln in meta_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertGreaterEqual(len(rows), 3)

            with np.load(npz_path) as arrs:
                n = len(rows)
                self.assertEqual(arrs["ball_seq"].shape, (n, 31, 10))
                self.assertEqual(arrs["player_seq"].shape, (n, 31, 12, 78))
                self.assertEqual(arrs["player_mask"].shape, (n, 31, 12))
                self.assertEqual(arrs["audio_seq"].shape, (n, 31, 4))
                self.assertEqual(arrs["event_vec"].shape, (n, 10))

                self.assertEqual(arrs["ball_seq"].dtype, np.float16)
                self.assertEqual(arrs["player_seq"].dtype, np.float16)
                self.assertEqual(arrs["player_mask"].dtype, np.bool_)
                self.assertEqual(arrs["audio_seq"].dtype, np.float16)
                self.assertEqual(arrs["event_vec"].dtype, np.float16)
                for k in ("ball_seq", "player_seq", "audio_seq", "event_vec"):
                    self.assertTrue(np.all(np.isfinite(arrs[k])))

            # Verificar metadatos y presencia automática de hard negatives (WHO_FALSE_CP=14, ACTION_NONE=7)
            tiers = {r["tier"] for r in rows}
            self.assertIn(TIER_HARD_NEGATIVE, tiers)
            self.assertTrue(tiers & {TIER_AUTO_SILVER, TIER_VLM_GOLD})
            for r in rows:
                self.assertEqual(r["match_id"], "match_dump_01")
                self.assertEqual(len(r["slot_to_track_id"]), 12)
                self.assertIn("top4_slots", r)
                if r["tier"] == TIER_HARD_NEGATIVE:
                    self.assertEqual(r["viterbi_who"], WHO_FALSE_CP)
                    self.assertEqual(r["viterbi_action"], ACTION_NONE)
                elif r["tier"] == TIER_AUTO_SILVER:
                    self.assertAlmostEqual(r["sample_weight"], 0.55, places=3)

    def test_som_labeling_recentering_fivb_filter_clip_and_hitl_override(self):
        # 1) Validación del JSON cerrado
        valid, err = validate_som_response({
            "winner_mark": "2",
            "action": "ATTACK",
            "contact_frame_offset": -3,
            "audio_impact_heard": True,
            "confidence": 0.91,
            "reason": "Impacto claro de la atacante [2] con sonido seco.",
        })
        self.assertIsNone(err)
        assert valid is not None
        self.assertEqual(valid["winner_mark"], "2")

        bad, err_bad = validate_som_response({
            "winner_mark": "NONE_NET",
            "action": "ATTACK",  # incompatible
            "contact_frame_offset": 0,
            "audio_impact_heard": False,
            "confidence": 0.8,
            "reason": "inconsistente",
        })
        self.assertIsNone(bad)
        self.assertIsNotNone(err_bad)

        # 2) Re-centrado de ventana cuando contact_frame_offset != 0
        dummy = {
            "ball_seq": np.arange(31 * 10, dtype=np.float16).reshape(31, 10),
            "player_seq": np.zeros((31, 12, 78), dtype=np.float16),
            "player_mask": np.ones((31, 12), dtype=bool),
            "audio_seq": np.zeros((31, 4), dtype=np.float16),
            "event_vec": np.zeros((10,), dtype=np.float16),
        }
        dummy["ball_seq"][:, 9] = 1.0
        shifted_pos = recenter_window_tensors(dummy, offset=3)
        np.testing.assert_array_equal(shifted_pos["ball_seq"][15], dummy["ball_seq"][18])
        self.assertFalse(bool(shifted_pos["player_mask"][-1].any()))

        shifted_neg = recenter_window_tensors(dummy, offset=-2)
        np.testing.assert_array_equal(shifted_neg["ball_seq"][15], dummy["ball_seq"][13])
        self.assertFalse(bool(shifted_neg["player_mask"][0].any()))

        # 3) Flujo completo build_som_labels (incluye clip SoM, descarte UNCERTAIN,
        #    contradicción FIVB 4 toques y sobrescritura HITL con sample_weight = 1.0)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Crear un mini-video sintético de 40 cuadros para probar render_som_clip
            import cv2
            vid_path = root / "mini_match.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 180))
            for f in range(40):
                img = np.full((180, 320, 3), 30, dtype=np.uint8)
                writer.write(img)
            writer.release()

            clip_out = root / "clip_test.mp4"
            ok_clip, _ = render_som_clip(
                vid_path,
                frame_idx=20,
                fps=30.0,
                dest_mp4=clip_out,
                top4_slots=[0, 1],
                slot_anchors_uv={"0": [100.0, 90.0], "1": [220.0, 90.0]},
                ball_uv_window={"0": [160.0, 60.0]},
                half_overlay_frames=10,
                clip_duration_s=1.0,
                ffmpeg_bin="",
            )
            self.assertTrue(ok_clip)
            self.assertTrue(clip_out.is_file() and clip_out.stat().st_size > 0)

            # Preparar 6 ventanas:
            #   w0..w3: rally 0 (4 toques del mismo equipo A -> w3 marcado por SoM contradice FIVB)
            #   w4: rally 1 (SoM acepta [1] ATTACK con offset=+2 -> re-centrado)
            #   w5: rally 2 (SoM responde UNCERTAIN -> descartado, pero HITL lo rescata con weight=1.0)
            n = 6
            ball_seq = np.zeros((n, 31, 10), dtype=np.float16)
            for i in range(n):
                for t in range(31):
                    ball_seq[i, t, 0] = float(t)
                    ball_seq[i, t, 9] = 1.0
            npz_path = root / "m_som_windows.npz"
            np.savez_compressed(
                npz_path,
                ball_seq=ball_seq,
                player_seq=np.zeros((n, 31, 12, 78), dtype=np.float16),
                player_mask=np.ones((n, 31, 12), dtype=bool),
                audio_seq=np.zeros((n, 31, 4), dtype=np.float16),
                event_vec=np.zeros((n, 10), dtype=np.float16),
            )

            base_slots = [10, 11, 12, 13] + [-1] * 8
            base_sides = ["A", "A", "A", "A"] + [None] * 8
            meta_rows = [
                {"window_idx": 0, "match_id": "m_som", "rally_id": 0, "frame_idx": 100, "fps": 60.0,
                 "slot_to_track_id": base_slots, "slot_to_player_id": ["P1", "P2", "P3", "P4"] + [None] * 8,
                 "slot_sides": base_sides, "top4_slots": [0, 1, 2, 3],
                 "viterbi_who": 0, "viterbi_action": 1, "tier": TIER_AUTO_SILVER, "sample_weight": 0.55},
                {"window_idx": 1, "match_id": "m_som", "rally_id": 0, "frame_idx": 135, "fps": 60.0,
                 "slot_to_track_id": base_slots, "slot_to_player_id": ["P1", "P2", "P3", "P4"] + [None] * 8,
                 "slot_sides": base_sides, "top4_slots": [0, 1, 2, 3],
                 "viterbi_who": 1, "viterbi_action": 2, "tier": TIER_AUTO_SILVER, "sample_weight": 0.55},
                {"window_idx": 2, "match_id": "m_som", "rally_id": 0, "frame_idx": 170, "fps": 60.0,
                 "slot_to_track_id": base_slots, "slot_to_player_id": ["P1", "P2", "P3", "P4"] + [None] * 8,
                 "slot_sides": base_sides, "top4_slots": [0, 1, 2, 3],
                 "viterbi_who": 2, "viterbi_action": 6, "tier": TIER_AUTO_SILVER, "sample_weight": 0.55},
                {"window_idx": 3, "match_id": "m_som", "rally_id": 0, "frame_idx": 205, "fps": 60.0,
                 "slot_to_track_id": base_slots, "slot_to_player_id": ["P1", "P2", "P3", "P4"] + [None] * 8,
                 "slot_sides": base_sides, "top4_slots": [3, 0, 1, 2],
                 "viterbi_who": 3, "viterbi_action": 3, "tier": TIER_VLM_GOLD, "sample_weight": 0.90},
                {"window_idx": 4, "match_id": "m_som", "rally_id": 1, "frame_idx": 400, "fps": 60.0,
                 "slot_to_track_id": base_slots, "slot_to_player_id": ["P1", "P2", "P3", "P4"] + [None] * 8,
                 "slot_sides": base_sides, "top4_slots": [1, 0, 2, 3],
                 "viterbi_who": 0, "viterbi_action": 6, "tier": TIER_VLM_GOLD, "sample_weight": 0.90},
                {"window_idx": 5, "match_id": "m_som", "rally_id": 2, "frame_idx": 700, "fps": 60.0,
                 "slot_to_track_id": base_slots, "slot_to_player_id": ["P1", "P2", "P3", "P4"] + [None] * 8,
                 "slot_sides": base_sides, "top4_slots": [2, 0, 1, 3],
                 "viterbi_who": 2, "viterbi_action": 2, "tier": TIER_VLM_GOLD, "sample_weight": 0.90},
            ]
            meta_path = root / "m_som_meta.jsonl"
            meta_path.write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n", encoding="utf-8")

            def fake_vlm(_clip, row):
                idx = row["window_idx"]
                if idx == 3:
                    return {
                        "winner_mark": "1",  # top4_slots[0] == slot 3 (4º toque equipo A -> falta FIVB)
                        "action": "ATTACK",
                        "contact_frame_offset": 0,
                        "audio_impact_heard": True,
                        "confidence": 0.85,
                        "reason": "Cuarto toque sospechoso.",
                    }
                if idx == 4:
                    return {
                        "winner_mark": "1",  # top4_slots[0] == slot 1
                        "action": "ATTACK",
                        "contact_frame_offset": 2,
                        "audio_impact_heard": True,
                        "confidence": 0.95,
                        "reason": "Remate limpio dos cuadros después.",
                    }
                return {
                    "winner_mark": "UNCERTAIN",
                    "action": "NONE",
                    "contact_frame_offset": 0,
                    "audio_impact_heard": False,
                    "confidence": 0.2,
                    "reason": "Oclusión severa.",
                }

            hitl_path = root / "scouting_data.reviewed.json"
            hitl_path.write_text(json.dumps({
                "human_review": {"applied_at": "2026-12-31T00:00:00Z", "excluded_ids": []},
                "touches": [
                    {"frame": 700, "track_id": 12, "label": "set", "source": "human", "human_verified": True}
                ],
            }), encoding="utf-8")

            res = build_som_labels(
                npz_path,
                meta_path,
                out_dir=root / "labeled",
                hitl_review_path=hitl_path,
                vlm_fn=fake_vlm,
            )
            self.assertEqual(res["n_recentered"], 1)
            self.assertEqual(res["n_fivb_contradictions"], 1)
            self.assertEqual(res["n_hitl_overrides"], 1)

            out_rows = [
                json.loads(ln)
                for ln in Path(res["meta_jsonl"]).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            # w3 descartado por contradicción FIVB
            self.assertTrue(out_rows[3]["drop"])
            self.assertEqual(out_rows[3]["som_status"], "discarded_fivb_contradiction")
            # w4 aceptado, mapeado a slot 1 (top4_slots[0]), ATTACK=3, re-centrado +2
            self.assertFalse(out_rows[4]["drop"])
            self.assertEqual(out_rows[4]["target_who"], 1)
            self.assertEqual(out_rows[4]["target_action"], 3)
            self.assertEqual(out_rows[4]["frame_idx"], 402)
            with np.load(res["windows_npz"]) as lab_arr:
                self.assertEqual(float(lab_arr["ball_seq"][4, 15, 0]), 17.0)
            # w5 rescatado por HITL con sample_weight = 1.0 y slot 2 (track_id=12), SET=2
            self.assertFalse(out_rows[5]["drop"])
            self.assertEqual(out_rows[5]["target_who"], 2)
            self.assertEqual(out_rows[5]["target_action"], 2)
            self.assertEqual(out_rows[5]["sample_weight"], 1.0)
            self.assertEqual(out_rows[5]["label_source"], "hitl_override")

            # Verificar exclusión directa desde fragment_review (`excluded_ids`)
            excl_rows = [{"window_idx": 0, "match_id": "m_ex", "frame_idx": 50,
                          "slot_to_track_id": [77] + [-1] * 11, "target_who": 0, "target_action": 3}]
            n_ex = apply_hitl_overrides(excl_rows, {"human_review": {"excluded_ids": [77]}})
            self.assertEqual(n_ex, 1)
            self.assertEqual(excl_rows[0]["target_who"], WHO_FALSE_CP)
            self.assertEqual(excl_rows[0]["target_action"], ACTION_NONE)
            self.assertEqual(excl_rows[0]["sample_weight"], 1.0)

    def test_pack_shards_zero_match_leakage_hitl_priority_and_neural_forward(self):
        # 1) Split estricto en 10 partidos
        split_map = split_matches_strict([f"m{i}" for i in range(10)], val_ratio=0.2, test_ratio=0.2, seed=42)
        by_sp = {"train": set(), "val": set(), "test": set()}
        for m, sp in split_map.items():
            by_sp[sp].add(m)
        self.assertTrue(by_sp["train"].isdisjoint(by_sp["val"]))
        self.assertTrue(by_sp["train"].isdisjoint(by_sp["test"]))
        self.assertTrue(by_sp["val"].isdisjoint(by_sp["test"]))
        self.assertEqual(len(by_sp["train"]) + len(by_sp["val"]) + len(by_sp["test"]), 10)

        # 2) Empaquetado real de 5 partidos + prioridad HITL + lectura con safetensors.torch.load_file
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "windows"
            in_dir.mkdir()
            pairs = []
            for m_idx in range(5):
                mid = f"partido_{m_idx:02d}"
                n_samples = 6
                npz_p = in_dir / f"{mid}_windows.npz"
                meta_p = in_dir / f"{mid}_meta.jsonl"
                np.savez_compressed(
                    npz_p,
                    ball_seq=np.ones((n_samples, 31, 10), dtype=np.float16) * 0.25,
                    player_seq=np.ones((n_samples, 31, 12, 78), dtype=np.float16) * 0.1,
                    player_mask=np.ones((n_samples, 31, 12), dtype=bool),
                    audio_seq=np.zeros((n_samples, 31, 4), dtype=np.float16),
                    event_vec=np.ones((n_samples, 10), dtype=np.float16) * 0.5,
                )
                rows = [
                    {
                        "window_idx": i,
                        "match_id": mid,
                        "rally_id": i // 2,
                        "frame_idx": 100 + i * 50,
                        "slot_to_track_id": [101, 102] + [-1] * 10,
                        "slot_to_player_id": ["P001", "P002"] + [None] * 10,
                        "viterbi_who": i % 2,
                        "viterbi_action": 2,
                        "tier": TIER_AUTO_SILVER,
                        "sample_weight": 0.55,
                        "is_parallax": (i % 3 == 0),
                    }
                    for i in range(n_samples)
                ]
                meta_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                pairs.append((npz_p, meta_p))

            # HITL override para partido_00 frame 100 -> slot 1 (track 102), BLOCK (4), weight = 1.0
            hitl_file = root / "hitl_overrides.json"
            hitl_file.write_text(json.dumps({
                "touch_overrides": [
                    {"match_id": "partido_00", "frame_idx": 100, "track_id": 102, "action": "BLOCK"}
                ]
            }), encoding="utf-8")

            ds_dir = root / "dataset"
            summary = pack_shards(
                pairs,
                ds_dir,
                shard_size=4,
                val_ratio=0.2,
                test_ratio=0.2,
                seed=7,
                hitl_review_paths=[hitl_file],
                manifest_format="jsonl",
            )

            # Cero fuga de match_id entre train, val y test
            tr_m = set(summary["split_matches"]["train"])
            va_m = set(summary["split_matches"]["val"])
            te_m = set(summary["split_matches"]["test"])
            self.assertTrue(tr_m and va_m and te_m)
            self.assertTrue(tr_m.isdisjoint(va_m))
            self.assertTrue(tr_m.isdisjoint(te_m))
            self.assertTrue(va_m.isdisjoint(te_m))

            # Comprobar manifest y vocab.json
            manifest_rows = [
                json.loads(ln)
                for ln in Path(summary["manifest_path"]).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(manifest_rows), 30)
            m_by_split = {"train": set(), "val": set(), "test": set()}
            hitl_row = None
            for mr in manifest_rows:
                m_by_split[mr["split"]].add(mr["match_id"])
                if mr["match_id"] == "partido_00" and mr["frame_idx"] == 100:
                    hitl_row = mr
            self.assertTrue(m_by_split["train"].isdisjoint(m_by_split["val"]))
            self.assertTrue(m_by_split["train"].isdisjoint(m_by_split["test"]))
            self.assertIsNotNone(hitl_row)
            assert hitl_row is not None
            self.assertEqual(hitl_row["sample_weight"], 1.0)
            self.assertEqual(hitl_row["target_who"], 1)
            self.assertEqual(hitl_row["target_action"], 4)
            self.assertEqual(hitl_row["label_source"], "hitl_override")

            vocab = json.loads(Path(summary["vocab_path"]).read_text(encoding="utf-8"))
            self.assertEqual(vocab["num_who_classes"], 15)
            self.assertEqual(vocab["num_action_classes"], 8)

            # Cargar cada shard con safetensors.torch.load_file y verificar las 9 claves + forward neural
            backend = NeuralInteractionBackend()
            for sp_files in summary["shard_files"].values():
                for sf in sp_files:
                    tensors = load_file(sf)
                    self.assertEqual(set(tensors.keys()), set(SHARD_TENSOR_KEYS))
                    bs = int(tensors["ball_seq"].shape[0])
                    self.assertLessEqual(bs, 4)
                    self.assertEqual(tuple(tensors["ball_seq"].shape), (bs, 31, 10))
                    self.assertEqual(tuple(tensors["player_seq"].shape), (bs, 31, 12, 78))
                    self.assertEqual(tuple(tensors["player_mask"].shape), (bs, 31, 12))
                    self.assertEqual(tuple(tensors["audio_seq"].shape), (bs, 31, 4))
                    self.assertEqual(tuple(tensors["event_vec"].shape), (bs, 10))
                    self.assertEqual(tensors["target_who"].dtype, torch.int64)
                    self.assertEqual(tensors["target_action"].dtype, torch.int64)
                    self.assertEqual(tensors["sample_weight"].dtype, torch.float32)
                    self.assertEqual(tensors["is_parallax"].dtype, torch.bool)
                    who_p, act_p, _, _ = backend.predict_batch(
                        tensors["ball_seq"],
                        tensors["player_seq"],
                        tensors["player_mask"],
                        tensors["audio_seq"],
                        tensors["event_vec"],
                    )
                    self.assertEqual(who_p.shape, (bs, 15))
                    self.assertEqual(act_p.shape, (bs, 8))

            # Verificar que el shard donde cayó el HITL conserva sample_weight == 1.0 en disco
            hitl_shard = load_file(str(ds_dir / hitl_row["shard_file"]))
            idx_s = int(hitl_row["index_in_shard"])
            self.assertAlmostEqual(float(hitl_shard["sample_weight"][idx_s].item()), 1.0, places=5)
            self.assertEqual(int(hitl_shard["target_who"][idx_s].item()), 1)
            self.assertEqual(int(hitl_shard["target_action"][idx_s].item()), 4)


class TestOla5RepoHygieneAndCliContracts(unittest.TestCase):
    """Criterio 4: `.gitignore`, CLI flags, GCP scripts y cero dependencias prohibidas."""

    def test_gitignore_and_no_forbidden_dependencies(self):
        gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for pat in ("checkpoints/", "datasets/", "*.safetensors", "*.parquet"):
            self.assertIn(pat, gi)

        for req_name in ("requirements.txt", "requirements-gcp.txt"):
            active_lines = "\n".join(
                ln.split("#", 1)[0].strip().lower()
                for ln in (ROOT / req_name).read_text(encoding="utf-8").splitlines()
                if ln.split("#", 1)[0].strip()
            )
            for forbidden in ("paddleocr", "parseq", "rtmlib", "rtmpose"):
                self.assertNotIn(forbidden, active_lines, f"{forbidden} prohibido en {req_name}")

    def test_cli_parsers_and_gcp_script_expose_ola5_flags(self):
        parser = lucia_pipeline._build_argparser()
        args = parser.parse_args([
            "video.mp4",
            "--rally-engine",
            "--scorer-backend", "shadow",
            "--scorer-weights", "checkpoints/m.safetensors",
            "--dump-windows", "datasets/raw_win",
        ])
        self.assertTrue(args.rally_engine)
        self.assertEqual(args.rally_engine_backend, "shadow")
        self.assertEqual(args.scorer_weights, "checkpoints/m.safetensors")
        self.assertEqual(args.dump_windows, "datasets/raw_win")

        # Verificar que `run_full_match_l4.sh` conserva LF y expone los 3 flags
        full_sh = ROOT / "scripts" / "gcp" / "run_full_match_l4.sh"
        raw = full_sh.read_bytes()
        self.assertNotIn(b"\r\n", raw)
        txt = raw.decode("utf-8")
        for flag in ("--dump-windows", "--scorer-backend", "--scorer-weights"):
            self.assertIn(flag, txt)

        # Smoke test del CLI de rally_engine/engine.py con --dump-windows
        scouting = _build_synthetic_scouting_rally("cli_smoke")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_json = root / "scouting_data.json"
            in_json.write_text(json.dumps(scouting), encoding="utf-8")
            out_json = root / "enriched.json"
            win_dir = root / "wins"
            rc = rally_engine_main([
                str(in_json),
                "-o", str(out_json),
                "--scorer-backend", "biomechanical",
                "--dump-windows", str(win_dir),
                "--match-id", "cli_smoke",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((win_dir / "cli_smoke_windows.npz").is_file())
            self.assertTrue((win_dir / "cli_smoke_meta.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
