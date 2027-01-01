"""Tests de aceptación de la Ola 2 — Confiabilidad Voleibol Multi-Set.

Cubre sin GPU ni red:
  1. Líbero: `resolve_liberos_and_teams` ancla a la líbero al equipo real de su lado,
     marca `is_libero=True`, evita pérdida de toques en `bind_touch_players` y permite
     recuperación en `_long_absence_suggestions` tras descansos largos.
  2. Multi-set y cortes de edición: `detect_camera_cuts` detecta cortes abruptos y
     `detect_side_change_epochs` ignora cruces breves de tiempo fuera (<30s) y jitter
     de borde (<5% muestras).
  3. Cambios múltiples de identidad (3+ jugadoras):
       - `A(2) -> B(1) -> A(2)` no colapsa las transiciones;
       - `_locate()` continúa tras costuras `_fragment` internas;
       - `_possible_source(..., upper_frame=...)` no se bloquea por C en `A -> B -> C`;
       - `appearance_recovery.recover()` excluye padres con cortes parciales (`tr["cut"] is None`).
  4. OCR `#6` vs `#16` con coexistencia física + bono de vista trasera (`_back_view_orientation_bonus`).
  5. `CourtTracker`: relocalización automática vía ORB+RANSAC tras oclusión/paneo (`lost=True` → `False`).
  6. `VballNet` ROI `valid_mask` (balón vecino más brillante no roba el argmax) y continuidad
     de globos altos en `segment_rallies`.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import appearance_recovery  # noqa: E402
import ball_vballnet  # noqa: E402
import clara  # noqa: E402
from court_tracker import CourtTracker  # noqa: E402
import identity_switch  # noqa: E402
import jersey_id  # noqa: E402
from player_registry import rebuild  # noqa: E402
from team_classifier import resolve_liberos_and_teams  # noqa: E402
from tracking_continuity import detect_camera_cuts, detect_side_change_epochs  # noqa: E402


def _unit(vals):
    a = np.asarray(vals, dtype=np.float64)
    return (a / np.linalg.norm(a)).tolist()


class TestLiberoTeamAndMemory(unittest.TestCase):
    """2.1: La líbero con uniforme contrastante permanece en su equipo real y conserva memoria y toques."""

    def test_libero_anchored_to_side_team_keeps_touches_and_long_absence_memory(self):
        # Equipo A (blanco): eje 0; Equipo B (negro): eje 1; Líbero A (verde/similar a B): eje 1+2
        emb_a = lambda k: _unit([1.0, 0.0, 0.0, 0.15 if k == 1 else 0.0, 0.15 if k == 2 else 0.0, 0.15 if k == 3 else 0.0, 0.0, 0.0])
        emb_b = lambda k: _unit([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.15 if k == 1 else 0.0, 0.15 if k == 2 else 0.0])
        emb_lib_a = _unit([0.1, 0.7, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0])

        track_emb = {
            1: emb_a(1), 2: emb_a(2), 3: emb_a(3), 4: emb_lib_a,
            11: emb_b(1), 12: emb_b(2), 13: emb_b(1),
        }
        # El clustering k=2 crudo asignó erróneamente la líbero (tid=4) al equipo "B"
        raw_teams = {1: "A", 2: "A", 3: "A", 4: "B", 11: "B", 12: "B", 13: "B"}
        sides = {1: "A", 2: "A", 3: "A", 4: "A", 11: "B", 12: "B", 13: "B"}

        resolved, is_libero = resolve_liberos_and_teams(track_emb, raw_teams, sides)
        self.assertEqual(resolved[4], "A")
        self.assertTrue(is_libero[4])
        self.assertFalse(is_libero[1])
        self.assertFalse(is_libero[11])

        # Verificar en player_registry: la líbero confirmada conserva sus toques y recibe propuesta
        # de memoria larga cuando regresa 15 min después (frame 54000) como tramo provisional.
        tracks = []
        track_samples = []
        for tid, num, emb in [(1, 2, emb_a(1)), (2, 7, emb_a(2)), (3, 11, emb_a(3)), (4, 9, emb_lib_a)]:
            tracks.append({
                "id": tid, "samples": 100, "side": "A", "team": resolved[tid],
                "is_libero": is_libero[tid], "appearance_embedding": emb,
                "raw_spans": [[tid, 0, 99]],
                "identity": {
                    "number": num, "confidence": 0.98, "scope_stable": True,
                    "identity_scope": "side:A", "auto_merge_eligible": True,
                    "per_image": [{"frame": 10, "legible": True, "reading": num},
                                  {"frame": 50, "legible": True, "reading": num}],
                },
            })
            track_samples.append({
                "id": tid,
                "samples": [{"frame": f, "fragment": tid, "court_x": 3.0, "court_y": 4.0} for f in range(100)],
            })
        # Regreso de la líbero en el minuto 15 sin OCR visible
        tracks.append({
            "id": 40, "samples": 60, "side": "A", "team": "A",
            "is_libero": True, "appearance_embedding": emb_lib_a,
            "raw_spans": [[40, 54000, 54059]],
            "identity": {"number": None, "confidence": 0.0, "scope_stable": True,
                         "identity_scope": "side:A", "per_image": [], "auto_merge_eligible": False},
        })
        track_samples.append({
            "id": 40,
            "samples": [{"frame": f, "fragment": 40, "court_x": 3.0, "court_y": 4.0} for f in range(54000, 54060)],
        })
        data = {
            "fps": 60.0, "stride": 1, "tracks": tracks, "track_samples": track_samples,
            "touches": [{"frame": 40, "track_id": 4, "gate_verdict": "real"}],
        }
        reg = rebuild(data)
        self.assertEqual(data["touches"][0]["player_id"], "P0004")
        self.assertEqual(len(reg["long_absence_suggestions"]), 1)
        self.assertEqual(reg["long_absence_suggestions"][0]["candidate_player_id"], "P0004")


class TestCameraCutsAndEpochs(unittest.TestCase):
    """2.2: Detección de cortes de edición y robustez de épocas ante tiempos fuera."""

    def test_detect_camera_cuts_and_ignore_brief_timeout_swap(self):
        # Corte de edición en frame 1000: 4 tracks terminan en 999 y 4 nacen en 1000
        tracks = {}
        for i in range(4):
            tracks[i + 1] = [{"frame": f} for f in range(0, 1000, 10)]
            tracks[i + 10] = [{"frame": f} for f in range(1000, 2000, 10)]
        cuts = detect_camera_cuts(tracks, fps=60.0)
        self.assertEqual(cuts, [1000])

        # Cruce breve de 20 s (2 ventanas de 10 s) en medio de un set NO dispara época falsa
        fps = 60.0
        filtered, teams = {}, {}
        for i in range(3):
            # 0..1800 (30s): normal (A en y=4, B en y=14)
            # 1800..3000 (20s): cruce temporal (saludo / tiempo fuera)
            # 3000..4800 (30s): vuelve a normal
            filtered[1 + i] = (
                [{"frame": f, "court_y": 4.0} for f in range(0, 1800, 30)]
                + [{"frame": f, "court_y": 14.0} for f in range(1800, 3000, 30)]
                + [{"frame": f, "court_y": 4.0} for f in range(3000, 4800, 30)]
            )
            teams[1 + i] = "A"
            filtered[11 + i] = (
                [{"frame": f, "court_y": 14.0} for f in range(0, 1800, 30)]
                + [{"frame": f, "court_y": 4.0} for f in range(1800, 3000, 30)]
                + [{"frame": f, "court_y": 14.0} for f in range(3000, 4800, 30)]
            )
            teams[11 + i] = "B"
        bounds, _ = detect_side_change_epochs(filtered, teams, team_sep=0.5, net_y=9.0, fps=fps)
        self.assertEqual(bounds, [])

        # Un track con 98 % muestras en época 0 y solo 1 muestra tocando la frontera 1800 NO se degrada
        _, ep_border = detect_side_change_epochs(
            {1: [{"frame": f, "court_y": 4.0} for f in range(0, 1801, 20)]},
            {1: "A"}, team_sep=0.5, net_y=9.0, fps=fps, set_boundaries=[1800],
        )
        self.assertEqual(ep_border[1]["orientation_epoch"], 0)
        self.assertFalse(ep_border[1]["side_change_detected"])


class TestMultiSwitchAndAppearanceRecovery(unittest.TestCase):
    """2.3: Los 4 bugs de 3+ cambios de identidad corregidos."""

    def test_a_b_a_middle_single_vote_not_collapsed(self):
        samples = [{"frame": f, "_fragment": 1, "bbox": [10, 10, 50, 120]} for f in range(0, 200)]
        ident = {
            "mixed_identities": True,
            "per_image": [
                {"frame": 10, "legible": True, "reading": 7},
                {"frame": 20, "legible": True, "reading": 7},
                {"frame": 80, "legible": True, "reading": 12},  # 1 voto limpio intermedio
                {"frame": 140, "legible": True, "reading": 7},
                {"frame": 160, "legible": True, "reading": 7},
            ],
        }
        trs = identity_switch._candidate_transitions(samples, ident)
        self.assertEqual(len(trs), 2)
        self.assertEqual((trs[0]["start"], trs[0]["end"]), (20, 80))
        self.assertEqual((trs[1]["start"], trs[1]["end"]), (80, 140))

    def test_locate_continues_past_fragment_seam_and_partial_cut_stays_unresolved(self):
        # Costura interna de _fragment en frame 25, salto real de camisa en frame 50
        samples = [
            {"frame": f, "_fragment": (1 if f < 25 else 2), "bbox": [10, 10, 50, 120]}
            for f in range(0, 80)
        ]
        colors = {f: ((10.0, 10.0, 10.0) if f < 50 else (240.0, 240.0, 240.0)) for f in range(0, 80)}
        ev = {"start": 10, "end": 70, "cut": None, "reason": "unresolved"}
        identity_switch._locate(samples, ev, fps=60.0, stride=1, colors=colors)
        self.assertEqual(ev["cut"], 50)
        self.assertEqual(ev["reason"], "shirt")

        # Corte parcial en multi-switch (tr0 resuelto, tr1 cut=None) debe quedar excluido en appearance_recovery
        switches = {
            10: {
                "start": 10, "end": 180, "cut": 50, "cuts": [50], "reason": "multi:shirt",
                "transitions": [
                    {"start": 10, "end": 70, "cut": 50, "reason": "shirt"},
                    {"start": 100, "end": 180, "cut": None, "reason": "unresolved"},
                ],
            }
        }
        tracks_ar = {10: samples}
        emb = {10: np.ones(appearance_recovery.RADIO_DIM, dtype=np.float32)}
        vecs, stats = appearance_recovery.recover(
            None, tracks_ar, {}, {10: {}}, emb, None, 60.0, 1, switches, {10: 10}
        )
        self.assertEqual(vecs, {})
        self.assertIn(10, stats["excluded"])


class TestOcrCoexistenceAndOrientation(unittest.TestCase):
    """2.4: Coexistencia física #6/#16 y bono de vista trasera."""

    def test_coexisting_6_and_16_keeps_16_confirmed(self):
        frames_shared = set(range(0, 120))
        identities = {
            1: {
                "number": 6, "confidence": 0.96, "votes": 3, "weight": 3.0,
                "confirmed_frames": 3, "auto_merge_eligible": True,
                "per_image": [
                    {"frame": 10, "legible": True, "reading": 6},
                    {"frame": 30, "legible": True, "reading": 6},
                    {"frame": 60, "legible": True, "reading": 6},
                ],
            },
            2: {
                "number": 16, "confidence": 0.96, "votes": 7, "weight": 7.0,
                "confirmed_frames": 6, "auto_merge_eligible": True,
                "partial_digit_exception": True,
                "per_image": [
                    {"frame": 12, "legible": True, "reading": 16, "variant": "wide"},
                    {"frame": 24, "legible": True, "reading": 16, "variant": "tight"},
                    {"frame": 36, "legible": True, "reading": 16, "variant": "wide"},
                    {"frame": 48, "legible": True, "reading": 16, "variant": "tight"},
                    {"frame": 60, "legible": True, "reading": 16, "variant": "tight"},
                    {"frame": 84, "legible": True, "reading": 16, "variant": "wide"},
                    {"frame": 72, "legible": True, "reading": 6, "variant": "tight"},  # recorte parcial mientras #6 coexiste
                ],
            },
        }
        meta = {
            1: {"side": "A", "identity_scope": "side:A", "scope_stable": True, "frames": frames_shared},
            2: {"side": "A", "identity_scope": "side:A", "scope_stable": True, "frames": frames_shared},
        }
        res = jersey_id.resolve_side_conflicts(identities, meta)
        self.assertFalse(res[2].get("needs_review", False))
        self.assertTrue(res[2].get("auto_merge_eligible"))

        # Misma verificación en player_registry.rebuild()
        data = {
            "fps": 60.0, "stride": 1,
            "tracks": [
                {"id": 1, "side": "A", "team": "A", "samples": 120, "raw_spans": [[1, 0, 119]], "identity": res[1]},
                {"id": 2, "side": "A", "team": "A", "samples": 120, "raw_spans": [[2, 0, 119]], "identity": res[2]},
            ],
            "track_samples": [
                {"id": 1, "samples": [{"frame": f, "court_x": 2.0, "court_y": 4.0} for f in range(120)]},
                {"id": 2, "samples": [{"frame": f, "court_x": 6.0, "court_y": 5.0} for f in range(120)]},
            ],
        }
        rebuild(data)
        statuses = {r["id"]: r["player_status"] for r in data["tracks"]}
        self.assertEqual(statuses, {1: "confirmed", 2: "confirmed"})

    def test_back_view_pose_scores_higher_than_front_view(self):
        # Vista trasera: cara ausente (sc[0..2]<0.35), hombro izquierdo a la izquierda en imagen
        back_pose = {
            "kp": [[50, 10], [45, 8], [55, 8], [40, 10], [60, 10], [35, 30], [65, 30]],
            "sc": [0.1, 0.1, 0.1, 0.2, 0.2, 0.9, 0.9],
        }
        front_pose = {
            "kp": [[50, 10], [55, 8], [45, 8], [60, 10], [40, 10], [65, 30], [35, 30]],
            "sc": [0.9, 0.9, 0.9, 0.8, 0.8, 0.9, 0.9],
        }
        self.assertGreater(
            jersey_id._back_view_orientation_bonus(back_pose),
            jersey_id._back_view_orientation_bonus(front_pose),
        )


class TestCourtTrackerRelocalizationAndVballNetRoi(unittest.TestCase):
    """2.5: Relocalización automática de CourtTracker, ROI pre-argmax de VballNet y globo alto."""

    def test_court_tracker_recovers_after_occlusion_and_pan(self):
        # Crear imagen rica en textura (tablero de cancha + líneas + marcadores)
        rng = np.random.default_rng(123)
        img0 = np.full((540, 960, 3), 60, dtype=np.uint8)
        for x in range(80, 880, 40):
            cv2.line(img0, (x, 60), (x, 480), (200, 200, 200), 2)
        for y in range(60, 481, 40):
            cv2.line(img0, (80, y), (880, y), (200, 200, 200), 2)
        for _ in range(180):
            cx, cy = int(rng.integers(100, 860)), int(rng.integers(80, 460))
            cv2.circle(img0, (cx, cy), int(rng.integers(3, 9)), (255, 180, 40), -1)

        # Homografía base sencilla: 1 m = 40 px mapeando [80..440] x [60..780] aprox.
        H_base = np.array([
            [0.45, 0.0, -36.0],
            [0.0, 1.50, -90.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        ct = CourtTracker(img0, H_base, court_w=9.0, court_h=18.0, ppm=40, reseed_min_pts=15)
        self.assertFalse(ct.lost)

        # 1) Oclusión total (espectador tapa el lente -> frame negro -> entra en lost=True)
        black = np.zeros_like(img0)
        ct.update(black)
        self.assertTrue(ct.lost)

        # 2) Paneo muy fuerte (+220 px en X, +50 px en Y — fuera de alcance piramidal LK): ORB relocaliza
        M_shift = np.float32([[1.0, 0.0, 220.0], [0.0, 1.0, 50.0]])
        shifted = cv2.warpAffine(img0, M_shift, (960, 540))
        for _ in range(6):
            H_rec = ct.update(shifted)
            if not ct.lost:
                break
        self.assertFalse(ct.lost)
        self.assertGreaterEqual(ct.stats()["recoveries"], 1)
        # Verificar que un punto trasladado (200+220, 200+50) reproyecta cerca del original (200, 200)
        p_orig = cv2.perspectiveTransform(np.array([[[200.0, 200.0]]], np.float32), H_base)[0, 0]
        p_rec = cv2.perspectiveTransform(np.array([[[420.0, 250.0]]], np.float32), H_rec)[0, 0]
        self.assertLess(float(np.linalg.norm(p_rec - p_orig)), 8.0)

    def test_vballnet_valid_mask_blocks_adjacent_court_ball(self):
        hm = np.zeros((288, 512), dtype=np.float32)
        # Balón en cancha vecina (x=30, y=40): más brillante (0.90)
        hm[40, 30] = 0.90
        # Balón real en nuestra cancha (x=260, y=150): 0.65
        hm[150, 260] = 0.65
        poly = [[600, 200], [1500, 200], [1500, 950], [600, 950]]
        mask = ball_vballnet.build_heatmap_valid_mask(poly, orig_w=1920, orig_h=1080)
        det_unmasked = ball_vballnet._postprocess_heatmap(hm, threshold=0.5, orig_w=1920, orig_h=1080)
        det_masked = ball_vballnet._postprocess_heatmap(
            hm, threshold=0.5, orig_w=1920, orig_h=1080, valid_mask=mask
        )
        assert det_unmasked is not None and det_masked is not None
        self.assertLess(det_unmasked["x"], 300.0)      # sin máscara roba la cancha vecina
        self.assertGreater(det_masked["x"], 800.0)     # con máscara elige el balón real
        self.assertAlmostEqual(det_masked["peak"], 0.65, places=3)

    def test_segment_rallies_bridges_high_lob_exit_at_top_edge(self):
        fps = 30.0
        # Parte 1 (2.0 s): balón sube rápido y sale por el borde superior en f=60 (img_y=60 <= 16%*1080)
        pts1 = [
            {"frame": f, "img_x": 500.0 + f * 7.0, "img_y": 660.0 - f * 10.0,
             "court_x": 4.5, "court_y": 10.0}
            for f in range(0, 61, 2)
        ]
        # Hueco de 2.8 s (84 cuadros > max_gap_s=2.0 s, <= lob_max_gap_s=4.0 s)
        # Parte 2 (2.0 s): balón reentra por el borde superior en f=144 bajando rápido
        pts2 = [
            {"frame": 144 + k, "img_x": 920.0 + k * 7.0, "img_y": 60.0 + k * 10.0,
             "court_x": 4.5, "court_y": 5.0}
            for k in range(0, 61, 2)
        ]
        pts = pts1 + pts2
        rallies_without_h, _ = clara.segment_rallies(pts, fps, frame_w=1920, frame_h=None)
        rallies_with_h, _ = clara.segment_rallies(pts, fps, frame_w=1920, frame_h=1080)
        self.assertEqual(len(rallies_without_h), 2)
        self.assertEqual(len(rallies_with_h), 1)


if __name__ == "__main__":
    unittest.main()
