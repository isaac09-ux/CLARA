"""Tests de aceptación de la Ola 3 — Inteligencia Táctica LUCIA y Calibración de Calidad v2.

Cubre:
  1. `tactical_analytics.py`:
       - Detección de colocadora (Setter ID) por equipo;
       - Calificación geométrica Data Volley de recepción (`#`, `+`, `/`, `=` y promedio 0–3);
       - Inferencia de rotaciones FIVB (`P1–P6`) y separación delantera/zaguera al saque;
       - Matriz origen→destino de ataques y resultado de rallies (kill, error_out, fault);
       - Consolidación por `player_id` confirmado con cubeta separada para rivales/provisionales.
  2. `event_labels.py`:
       - Preserva etiquetas de `rally_engine` y usa pies de la jugadora (z=0) / `pos_3d[1]`
         para evitar paralaje aéreo sobre la red.
  3. `clara.compute_quality_score` v2:
       - Penaliza pérdida de `CourtTracker` (`lost=True` / `held > 15%`) y baja cobertura de
         identidad cuando `--identify` está activo, impidiendo falsos `91/100 EXCELENTE`.
  4. Integración en `lucia_pipeline._build_scouting_report` y `match_report.generate_report`.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import clara  # noqa: E402
import event_labels  # noqa: E402
import lucia_pipeline  # noqa: E402
import match_report  # noqa: E402
import tactical_analytics as ta  # noqa: E402


def _make_tactical_match() -> dict:
    """Partido sintético con 6 jugadoras por lado, 3 rallies y 3 calidades de recepción (#, /, =)."""
    tracks = []
    track_samples = []
    # Lado A (6 jugadoras confirmadas: P0001..P0006; P0002 es colocadora en P2 delantera)
    a_positions = [
        (1, "P0001", 7, 1.5, 2.0),   # P1 zaguera der
        (2, "P0002", 4, 2.0, 7.2),   # P2 delantera der (colocadora)
        (3, "P0003", 11, 4.5, 7.5),  # P3 delantera centro
        (4, "P0004", 14, 7.5, 7.2),  # P4 delantera izq
        (5, "P0005", 9, 7.5, 2.5),   # P5 zaguera izq (líbero)
        (6, "P0006", 19, 4.5, 2.2),  # P6 zaguera centro
    ]
    for tid, pid, num, x, y in a_positions:
        tracks.append({
            "id": tid, "player_id": pid, "player_status": "confirmed",
            "side": "A", "team": "A", "is_libero": (tid == 5),
            "seconds_tracked": 30.0, "distance_m": 45.0, "avg_speed_m_per_s": 1.5,
            "dominant_zone": "A4", "zone_profile_pct": {"A4": 60},
            "identity": {"number": num, "name": f"Jugadora {num}"},
        })
        track_samples.append({
            "id": tid,
            "samples": [{"frame": f, "court_x": x, "court_y": y} for f in range(0, 400, 10)],
        })
    # Segundo tramo confirmado de la misma jugadora P0002 (debe consolidarse en una sola fila)
    tracks.append({
        "id": 20, "player_id": "P0002", "player_status": "confirmed",
        "side": "A", "team": "A", "is_libero": False,
        "seconds_tracked": 15.0, "distance_m": 20.0, "avg_speed_m_per_s": 1.3,
        "dominant_zone": "A2", "zone_profile_pct": {"A2": 70},
        "identity": {"number": 4, "name": "Jugadora 4"},
    })
    track_samples.append({
        "id": 20,
        "samples": [{"frame": f, "court_x": 2.0, "court_y": 7.2} for f in range(400, 500, 10)],
    })
    # Lado B (rivales provisionales sin dorsal confirmado: T11..T13)
    for tid, x, y in [(11, 4.5, 17.2), (12, 6.0, 11.0), (13, 2.5, 13.5)]:
        tracks.append({
            "id": tid, "player_id": None, "player_status": "provisional",
            "side": "B", "team": "B", "is_libero": False,
            "seconds_tracked": 25.0, "distance_m": 30.0, "avg_speed_m_per_s": 1.2,
            "dominant_zone": "B4", "zone_profile_pct": {"B4": 50},
        })
        track_samples.append({
            "id": tid,
            "samples": [{"frame": f, "court_x": x, "court_y": y} for f in range(0, 400, 10)],
        })

    # Rally 0: Saque B(T11) -> Recepción perfecta '#' A(P0005) -> Colocada A(P0002) en bolsa (5.5, 7.5)
    #          -> Remate A(P0004) desde (7.5, 8.2) -> Kill en piso lado B (2.0, 15.5)
    r0_touches = [
        {"frame": 10, "rally_id": 0, "seq_in_rally": 0, "team": "B", "track_id": None,
         "candidate_track_id": 11, "attribution_withheld": "unverified_identity",
         "court_x": 4.5, "court_y": 17.2, "label": "serve"},
        {"frame": 50, "rally_id": 0, "seq_in_rally": 1, "team": "A", "track_id": 5, "player_id": "P0005",
         "court_x": 6.5, "court_y": 3.0, "label": "reception"},
        {"frame": 90, "rally_id": 0, "seq_in_rally": 2, "team": "A", "track_id": 2, "player_id": "P0002",
         "court_x": 5.5, "court_y": 7.5, "label": "set"},
        {"frame": 130, "rally_id": 0, "seq_in_rally": 3, "team": "A", "track_id": 4, "player_id": "P0004",
         "court_x": 7.5, "court_y": 8.2, "z_meters": 2.75, "label": "attack"},
    ]
    # Rally 1: Saque B(T11) -> Overpass '/' A(P0006) -> Ataque directo rival B(T12)
    r1_touches = [
        {"frame": 200, "rally_id": 1, "seq_in_rally": 0, "team": "B", "track_id": None,
         "candidate_track_id": 11, "attribution_withheld": "unverified_identity",
         "court_x": 4.5, "court_y": 17.2, "label": "serve"},
        {"frame": 240, "rally_id": 1, "seq_in_rally": 1, "team": "A", "track_id": 6, "player_id": "P0006",
         "court_x": 4.5, "court_y": 3.5, "label": "reception"},
        {"frame": 270, "rally_id": 1, "seq_in_rally": 2, "team": "B", "track_id": None,
         "candidate_track_id": 12, "attribution_withheld": "unverified_identity",
         "court_x": 5.0, "court_y": 9.8, "label": "attack"},
    ]
    # Rally 2: Saque B(T11) -> Error de recepción '=' A(P0001) seguido de bote en piso lado A
    r2_touches = [
        {"frame": 320, "rally_id": 2, "seq_in_rally": 0, "team": "B", "track_id": None,
         "candidate_track_id": 11, "attribution_withheld": "unverified_identity",
         "court_x": 4.5, "court_y": 17.2, "label": "serve"},
        {"frame": 360, "rally_id": 2, "seq_in_rally": 1, "team": "A", "track_id": 1, "player_id": "P0001",
         "court_x": 1.5, "court_y": 2.5, "label": "reception"},
    ]

    all_touches = r0_touches + r1_touches + r2_touches
    touch_rallies = [
        {
            "id": 0, "start_frame": 10, "end_frame": 130, "n_touches": 4, "has_fault": False,
            "touches": r0_touches,
            "environment_events": [{"frame": 155, "entity_id": "NONE_FLOOR", "pos_3d": [2.0, 15.5, 0.0]}],
        },
        {
            "id": 1, "start_frame": 200, "end_frame": 270, "n_touches": 3, "has_fault": False,
            "touches": r1_touches, "environment_events": [],
        },
        {
            "id": 2, "start_frame": 320, "end_frame": 360, "n_touches": 2, "has_fault": False,
            "touches": r2_touches,
            "environment_events": [{"frame": 380, "entity_id": "NONE_FLOOR", "pos_3d": [1.0, 1.5, 0.0]}],
        },
    ]
    return {
        "video": "match_tactical.mp4",
        "fps": 60.0,
        "calibrated": True,
        "court_size_m": [9.0, 18.0],
        "net_y": 9.0,
        "quality_score": 82,
        "rallies": [{"start_frame": 10, "end_frame": 155}, {"start_frame": 200, "end_frame": 270},
                    {"start_frame": 320, "end_frame": 380}],
        "tracks": tracks,
        "track_samples": track_samples,
        "touches": all_touches,
        "touch_rallies": touch_rallies,
    }


class TestTacticalAnalytics(unittest.TestCase):
    """Primitivas tácticas de DOCTRINA_COACH.md."""

    def test_setter_reception_grades_rotations_attacks_and_consolidation(self):
        data = _make_tactical_match()
        summary = ta.compute_tactical_summary(data)

        # 1. Colocadora detectada en equipo A = P0002
        self.assertEqual(summary["setters"]["A"]["player_id"], "P0002")
        self.assertEqual(summary["setters"]["A"]["set_count"], 1)

        # 2. Recepciones Data Volley: '#', '/', '=' -> promedio (3 + 0 + 0)/3 = 1.0
        recs = summary["reception_quality"]["receptions"]
        self.assertEqual([r["grade"] for r in recs], ["#", "/", "="])
        self.assertAlmostEqual(summary["reception_quality"]["by_team"]["A"]["avg_rating_0_3"], 1.0, places=3)
        self.assertAlmostEqual(summary["reception_quality"]["by_team"]["A"]["perfect_pct"], 1 / 3, places=3)

        # 3. Rotaciones FIVB al saque: P0002 (colocadora) está en P2 delantera en Rally 0
        rot0_a = summary["rotations"][0]["sides"]["A"]
        self.assertEqual(rot0_a["setter_rotation"], "P2")
        self.assertEqual(len(rot0_a["front_row_ids"]), 3)
        self.assertEqual(len(rot0_a["back_row_ids"]), 3)
        self.assertIn("P0002", rot0_a["front_row_ids"])
        self.assertIn("P0005", rot0_a["back_row_ids"])

        # 4. Ataques y resultados: Rally 0 = kill ganador A (A4 -> B5)
        att_info = summary["attack_analysis"]
        self.assertEqual(att_info["rally_outcomes"][0]["outcome"], "kill")
        self.assertEqual(att_info["rally_outcomes"][0]["winner_team"], "A")
        self.assertIn("A4->B5", att_info["origin_dest_counts"])

        # 5. Consolidación: P0002 fusiona tramos [2, 20] (45s, 65m) y T11 rival conserva sus 3 saques aparte
        cons = summary["players_consolidated"]
        self.assertEqual(cons["confirmed_players"]["P0002"]["track_ids"], [2, 20])
        self.assertAlmostEqual(cons["confirmed_players"]["P0002"]["distance_m"], 65.0, places=1)
        self.assertEqual(cons["provisional_tracks"]["T11"]["touches_total"], 3)


class TestEventLabelsParallaxFix(unittest.TestCase):
    """event_labels usa pies en piso (z=0) y respeta etiquetas de rally_engine."""

    def test_ground_feet_eliminate_aerial_net_parallax_and_preserve_rally_engine(self):
        # Toque en la red (seq=2) donde el balón aéreo proyectó a court_y=12.5 (parece lejos de red),
        # pero los pies de la bloqueadora están en court_y=9.4 (<= 1.0 m de net_y=9.0 -> BLOCK!).
        touches = [
            {"frame": 10, "rally_id": 0, "seq_in_rally": 0, "track_id": 1, "court_y": 1.0},
            {"frame": 40, "rally_id": 0, "seq_in_rally": 1, "track_id": 2, "court_y": 7.5},
            {"frame": 50, "rally_id": 0, "seq_in_rally": 2, "track_id": 3, "court_y": 12.5},
        ]
        tracks = {
            1: [{"frame": 10, "court_x": 4.5, "court_y": 1.0}],
            2: [{"frame": 40, "court_x": 4.5, "court_y": 8.0}],
            3: [{"frame": 50, "court_x": 4.5, "court_y": 9.4}],
        }
        ev_without_feet = event_labels.touches_to_events(touches, net_geom=(9.0, 18.0))
        ev_with_feet = event_labels.touches_to_events(touches, net_geom=(9.0, 18.0), tracks=tracks, fps=60.0)
        self.assertEqual(ev_without_feet[2]["label"], "dig")
        self.assertEqual(ev_with_feet[2]["label"], "block")

        # Si el toque ya viene de rally_engine, se preserva exactamente
        re_touches = [
            {"frame": 100, "rally_id": 1, "seq_in_rally": 2, "label": "block",
             "label_source": "rally_engine_viterbi", "pos_3d": [4.5, 9.1, 2.5]},
        ]
        ev_re = event_labels.touches_to_events(re_touches, net_geom=(9.0, 18.0))
        self.assertEqual(ev_re[0]["label"], "block")


class TestHonestQualityScoreV2AndReports(unittest.TestCase):
    """quality_score v2 penaliza cámara perdida / identidad ausente e integra reportes."""

    def test_quality_score_v2_penalizes_lost_camera_and_zero_id_coverage(self):
        tracks = {
            i: [{"frame": f, "court_x": 4.0, "court_y": 4.0} for f in range(0, 600, 10)]
            for i in range(1, 13)
        }
        zones = {f"A{z}": 50 for z in range(1, 7)} | {f"B{z}": 50 for z in range(1, 7)}

        base_score, _ = clara.compute_quality_score(
            tracks, zones, ball_frames=350, rejected={}, total_samples=600,
            expected_tracks=12, half_court=False, ball_frames_evaluated=600,
        )
        self.assertGreaterEqual(base_score, 90)

        # Con CourtTracker perdido (80% held) + --identify con 0% cobertura -> jamás puede marcar EXCELENTE (>=85)
        honest_score, bd = clara.compute_quality_score(
            tracks, zones, ball_frames=350, rejected={}, total_samples=600,
            expected_tracks=12, half_court=False, ball_frames_evaluated=600,
            court_tracker_stats={"updates": 100, "held": 80, "lost": True},
            identify_enabled=True,
            confirmed_id_coverage=0.0,
        )
        self.assertLess(honest_score, 65)
        self.assertIn("camara", bd)
        self.assertIn("identidad", bd)

    def test_lucia_report_and_match_report_include_tactical_analytics(self):
        data = _make_tactical_match()
        with tempfile.TemporaryDirectory() as d:
            rep = lucia_pipeline._build_scouting_report(Path(d), data=data)
            self.assertIn("tactical_analytics", rep)
            self.assertEqual(rep["tactical_flags"]["setters_detected"]["A"], "P0002")
            self.assertAlmostEqual(rep["tactical_flags"]["reception_avg_0_3"]["A"], 1.0, places=2)

            html = match_report.generate_normal_mode(data)
            self.assertIn("Inteligencia Táctica (Data Volley)", html)
            self.assertIn("Recepción Equipo A (0–3)", html)
            self.assertIn("P0002", html)


if __name__ == "__main__":
    unittest.main()
