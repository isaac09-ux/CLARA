"""Tests integrales para los pendientes finales del roadmap (#5, #7 y #9).

Cubren sin GPU ni llamadas de red:
  - #5 Memoria de jugadoras (> 0.25 s) vía C-RADIOv4 centrado por media de equipo:
       * separa compañeras con coseno crudo ~0.97-0.985 cuando sus rasgos
         individuales divergen tras ausencias largas (ej. 15 min / sustituciones);
       * se abstiene ante margen bajo, coexistencia temporal, cambio de lado/equipo/época,
         galería < 3 jugadoras, origen físico compartido (raw_spans), no-jugadora
         (entrenador/espectador con coseno crudo bajo) o propuestas simultáneas rivales;
       * estricto solo-revisión: jamás confirma dorsales ni acredita toques;
       * validado por benchmark_players.audit() e independiente del orden de pistas.
  - #7 Seguimiento de balón y precisión de contactos:
       * rescate post-gate en `--attribution pixel-rescue` cuando la proyección de piso
         atribuyó erróneamente a otra jugadora y touch_gate la rechazó;
       * `--attribution pixel-first` directo en imagen, inmune al paralaje aéreo de 2-3 m;
       * propagación real de `gap_frames` en toques interpolados y activación efectiva del
         decaimiento exponencial `max(0.30, 0.85 ** gap)` en touch_gate;
       * etiquetado de saque (`label_touches_geometricos`) anclado a los pies de la
         jugadora sacadora (z=0) en vez del balón aéreo;
       * default `--attribution court` determinista y sin regresiones.
  - #9 Partidos completos en L4 Spot + checkpointing acelerado:
       * el lanzador `run_full_match_l4.sh` existe con formato LF limpio y perfil acelerado
         sin tope de 45 min.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from player_registry import rebuild  # noqa: E402
from scripts.gcp import benchmark_players  # noqa: E402
import touch_gate as tg  # noqa: E402
import touch_machine as tm  # noqa: E402


def _unit_vec(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return (arr / np.linalg.norm(arr)).tolist()


def _team_embedding(trait_axis, trait_weight=0.22, dim=16, noise=0.0):
    """Simula un embedding C-RADIOv4 real: ~97% energía en la dirección común
    del uniforme/gimnasio (eje 0) y ~3% en el rasgo individual (trenza, tenis,
    rodilleras, complexión) en un eje ortogonal."""
    v = np.zeros(dim, dtype=np.float64)
    v[0] = 1.0
    v[trait_axis] = trait_weight
    if noise:
        v[dim - 1] = noise
    return _unit_vec(v)


def _make_match_with_gallery(fps=60, include_epoch=None):
    """4 jugadoras confirmadas del lado A (dorsales 2, 11, 14, 19) con coseno
    crudo entre compañeras ~0.954-0.976 (realista de C-RADIOv4) y 1 tramo
    provisional que regresa 15 minutos después (54,000 frames) sin dorsal."""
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
        # Jugadora #14 (eje 3) regresa tras 15 minutos (54,000 frames) sin dorsal.
        # Su coseno crudo contra #2, #11, #19 también es ~0.954 (como en Etapa 3),
        # pero al restar la media del equipo su residuo apunta únicamente a #14.
        q_emb = _team_embedding(trait_axis=3, trait_weight=0.23, noise=0.02)
        _add_provisional(d, 50, 54000, 54060, q_emb)
        # Confirmar que el coseno crudo contra una compañera distinta es alto (>0.95).
        raw_vs_other = sum(a * b for a, b in zip(q_emb, d["tracks"][0]["appearance_embedding"]))
        self.assertGreater(raw_vs_other, 0.95)

        # Incluir toque para verificar que jamás se acredita automáticamente.
        d["touches"] = [dict(frame=54020, track_id=50, gate_verdict="real")]
        reg = rebuild(d)

        # Corto plazo (<=0.25 s) debe seguir vacío; ausencia larga propone #14 (P0003).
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

        # Integridad estricta: estado sigue provisional, sin dorsal, 0 toques acreditados.
        row50 = next(r for r in d["tracks"] if r["id"] == 50)
        self.assertEqual(row50["player_status"], "provisional")
        self.assertIsNone(row50["identity"]["number"])
        self.assertFalse(d["touches_by_player"])

        # Determinismo al invertir orden de pistas/muestras.
        d_rev = deepcopy(d)
        d_rev["tracks"].reverse()
        d_rev["track_samples"].reverse()
        self.assertEqual(rebuild(d_rev)["long_absence_suggestions"], reg["long_absence_suggestions"])

    def test_abstains_on_coexistence_low_margin_short_gap_coach_and_side_change(self):
        # 1. Coexistencia temporal con la candidata (#14 presente en frames 0..200)
        d = _make_match_with_gallery(fps=60)
        _add_provisional(d, 50, 100, 150, _team_embedding(3))
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        # 2. Margen pequeño (mezcla ambigua entre #14 y #19)
        d = _make_match_with_gallery(fps=60)
        ambig = np.zeros(16)
        ambig[0] = 1.0
        ambig[3] = 0.16
        ambig[4] = 0.15
        _add_provisional(d, 50, 5000, 5060, _unit_vec(ambig))
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        # 3. Hueco corto <= 0.25 s (10 frames @ 60 fps): no puede saltarse la física
        d = _make_match_with_gallery(fps=60)
        _add_provisional(d, 50, 209, 250, _team_embedding(3))
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        # 4. No-jugadora (ej. entrenador/chamarra con coseno crudo ~0.70)
        d = _make_match_with_gallery(fps=60)
        coach = np.zeros(16)
        coach[0] = 0.70
        coach[3] = 0.20
        coach[10] = 0.68
        _add_provisional(d, 50, 5000, 5060, _unit_vec(coach))
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        # 5. Cambio de época / set (no mezclar antes y después de cambio de cancha)
        d = _make_match_with_gallery(fps=60, include_epoch=1)
        _add_provisional(d, 50, 5000, 5060, _team_embedding(3), epoch=2)
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        # 6. Origen físico compartido (no deshacer un corte por cambio de identidad)
        d = _make_match_with_gallery(fps=60)
        _add_provisional(d, 50, 5000, 5060, _team_embedding(3), raw_origin=3)
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        # 7. Galería insuficiente (< 3 confirmadas en el alcance)
        d = _make_match_with_gallery(fps=60)
        d["tracks"] = d["tracks"][:2]
        d["track_samples"] = d["track_samples"][:2]
        _add_provisional(d, 50, 5000, 5060, _team_embedding(1))
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

        # 8. Dos tramos provisionales simultáneos compitiendo por la misma jugadora -> se cancelan
        d = _make_match_with_gallery(fps=60)
        _add_provisional(d, 50, 5000, 5060, _team_embedding(3))
        _add_provisional(d, 51, 5020, 5080, _team_embedding(3))
        self.assertEqual(rebuild(d)["long_absence_suggestions"], [])

    def test_benchmark_audit_validates_long_absence_suggestions(self):
        d = _make_match_with_gallery(fps=60)
        # Mantener frames dentro del clip [0, 1800) que audita benchmark_players.audit()
        _add_provisional(d, 50, 1200, 1260, _team_embedding(3))
        rebuild(d)
        report = benchmark_players.audit(d)
        self.assertEqual(len(report["propuestas_ausencia_larga"]), 1)

        # Corromper margen por debajo del umbral -> audit() rechaza explícitamente
        broken = deepcopy(d)
        broken["player_registry"]["long_absence_suggestions"][0]["margin"] = 0.05
        with self.assertRaises(ValueError):
            benchmark_players.audit(broken)


class TestContactAttributionAndGapPenalty(unittest.TestCase):
    """#7: Atribución de contactos inmune al paralaje aéreo + penalización real por hueco."""

    @staticmethod
    def _mk_ball_with_gap(gap_frames=4):
        """Trayectoria con quiebre fuerte en frame 30; opcionalmente borra
        `gap_frames` detecciones reales centradas en el frame 30 para que
        reconstruct_ball interpole el hueco."""
        segs = [(14.0, 0.0), (0.0, 14.0), (-14.0, 0.0)]
        x, y = 200.0, 200.0
        out = []
        lo_gap = 30 - (gap_frames // 2)
        hi_gap = lo_gap + gap_frames
        for f in range(95):
            if not (gap_frames > 0 and lo_gap <= f < hi_gap):
                out.append({
                    "frame": f,
                    "img_x": round(x, 3), "img_y": round(y, 3),
                    "court_x": round(x / 60.0, 3), "court_y": round(y / 60.0, 3),
                    "conf": 0.9,
                })
            vx, vy = segs[0 if f < 30 else (1 if f < 60 else 2)]
            x += vx
            y += vy
        return out

    def test_interpolated_touch_propagates_gap_frames_and_exponential_penalty(self):
        # Construimos un hueco de 3 cuadros (frames 29, 30, 31) marcados como
        # interpolados de Kalman en el quiebre exacto del frame 30.
        raw = self._mk_ball_with_gap(gap_frames=0)
        for d in raw:
            if 29 <= d["frame"] <= 31:
                d["is_interpolated"] = True
        ball = tm.reconstruct_ball(raw, tm.MAX_GAP_INTERP_FRAMES, smooth_w=1)
        touches, _, _ = tm.detect_touches(ball, fps=60)
        near_30 = [t for t in touches if abs(t["frame"] - 30) <= 1]
        self.assertTrue(near_30, "debe detectar el quiebre en el frame 30")
        t30 = near_30[0]
        self.assertTrue(t30["is_interpolated"])
        self.assertEqual(t30["gap_frames"], 3)

        # Evaluar con touch_gate: ahora aplica 0.85 ** 3 = 0.614 (no el 0.60 fijo muerto)
        bx, by = t30["img_x"], t30["img_y"]
        t30["track_id"] = 1
        rt = {"1": [{"frame": t30["frame"], "bbox": [bx - 20, by - 90, bx + 20, by + 90]}]}
        tg.gate_attributed_touches([t30], rt, fps=60)
        self.assertEqual(t30["gate_verdict"], "real")
        self.assertAlmostEqual(t30["contact_confidence"], round(0.85 ** 3, 3), places=3)

        # Un hueco de 1 cuadro decae a 0.85 (mucho mejor que 0.60); uno de 9 toca el piso 0.30.
        t_short = dict(t30, gap_frames=1, track_id=1)
        t_long = dict(t30, gap_frames=9, track_id=1)
        tg.gate_attributed_touches([t_short, t_long], rt, fps=60)
        self.assertAlmostEqual(t_short["contact_confidence"], 0.85, places=3)
        self.assertAlmostEqual(t_long["contact_confidence"], 0.30, places=3)

    def test_post_gate_pixel_rescue_recovers_wrong_floor_attribution(self):
        """Escenario real de paralaje aéreo:
        - En metros de piso, el balón aéreo proyecta sobre Jugadora 2 (errónea).
        - En píxeles, el balón está encima de la mano de Jugadora 1 (verdadera).
        - `court` atribuye a Jugadora 2 y touch_gate la rechaza -> queda huérfano.
        - `pixel-rescue` ahora rescata POST-GATE a Jugadora 1 y la re-valida como real!
        - `pixel-first` atribuye directamente a Jugadora 1 sin pasar por el error de piso.
        """
        ball_track = self._mk_ball_with_gap(gap_frames=0)
        # En frame 30 el balón está en img=(620, 200), court=(10.33, 3.33).
        # Jugadora 2 está en court=(10.3, 3.3) pero en píxeles lejos (x=1400).
        # Jugadora 1 está en court=(4.0, 3.3) (>3 m en piso) pero en píxeles justo en (620, 200)!
        scouting = {
            "run": {"run_id": "test000000000007"},
            "duration_s": 1.6,
            "fps": 60.0,
            "ball_track": ball_track,
            "track_samples": [
                {"id": 1, "samples": [{"frame": f, "court_x": 4.0, "court_y": 3.3}
                                      for f in range(0, 95, 2)]},
                {"id": 2, "samples": [{"frame": f, "court_x": 10.3, "court_y": 3.3}
                                      for f in range(0, 95, 2)]},
            ],
        }
        raw_tracks = {
            "1": [{"frame": f, "bbox": [590, 160, 650, 340]} for f in range(95)],
            "2": [{"frame": f, "bbox": [1350, 160, 1410, 340]} for f in range(95)],
        }

        with tempfile.TemporaryDirectory() as d:
            inp = Path(d) / "scouting_data.json"
            rt_path = Path(d) / "raw_tracks.json"
            inp.write_text(json.dumps(scouting), encoding="utf-8")
            rt_path.write_text(json.dumps(raw_tracks), encoding="utf-8")

            # 1) Modo default "court": atribuye a #2 por piso, touch_gate rechaza -> None
            out_court = Path(d) / "court.json"
            res_court = tm.run(inp, out_path=out_court, attribution="court")
            t30_court = next(t for t in res_court["touches"] if abs(t["frame"] - 30) <= 2)
            self.assertIsNone(t30_court["track_id"])
            self.assertEqual(t30_court["gate_verdict"], "reject")
            self.assertEqual(t30_court["gate_rejected_track_id"], 2)

            # 2) Modo "pixel-rescue": rescata POST-GATE a Jugadora #1 como "real"
            out_rescue = Path(d) / "rescue.json"
            res_rescue = tm.run(inp, out_path=out_rescue, attribution="pixel-rescue")
            t30_rescue = next(t for t in res_rescue["touches"] if abs(t["frame"] - 30) <= 2)
            self.assertEqual(t30_rescue["track_id"], 1)
            self.assertEqual(t30_rescue["gate_verdict"], "real")
            self.assertEqual(t30_rescue["attribution_mode"], "pixel_rescue_post_gate")
            self.assertEqual(t30_rescue["court_rejected_track_id"], 2)
            self.assertNotIn("gate_rejected_track_id", t30_rescue)

            # 3) Modo "pixel-first": atribuye directamente a Jugadora #1 en píxeles
            out_pf = Path(d) / "pixel_first.json"
            res_pf = tm.run(inp, out_path=out_pf, attribution="pixel-first")
            t30_pf = next(t for t in res_pf["touches"] if abs(t["frame"] - 30) <= 2)
            self.assertEqual(t30_pf["track_id"], 1)
            self.assertEqual(t30_pf["gate_verdict"], "real")
            self.assertEqual(t30_pf["attribution_mode"], "pixel_first")
            self.assertEqual(res_pf["touch_machine_flags"]["attribution"], "pixel-first")
            self.assertIn("--attribution pixel-first", tm._flags_de_enriched(res_pf))

    def test_serve_label_prefers_player_ground_y_over_aerial_ball_y(self):
        # Saque alto: el balón aéreo proyecta en court_y=4.5 m (fuera de SERVE_ZONE_M=2.5),
        # pero los pies de la sacadora (track 7) están en la línea de fondo court_y=0.3 m.
        touches = [
            {"frame": 100, "rally_id": 0, "seq_in_rally": 0, "track_id": 7, "court_y": 4.5},
            {"frame": 150, "rally_id": 0, "seq_in_rally": 1, "track_id": 12, "court_y": 14.0},
        ]
        tracks = {
            7: [{"frame": 100, "court_x": 4.0, "court_y": 0.3}],
            12: [{"frame": 150, "court_x": 4.5, "court_y": 14.0}],
        }
        # Sin tracks (legacy): balón en 4.5 m no se etiqueta como saque
        t_legacy = deepcopy(touches)
        self.assertEqual(tm.label_touches_geometricos(t_legacy, (9.0, 18.0)), 0)
        # Con tracks: usa pies de la sacadora (0.3 m <= 2.5 m) -> etiqueta serve + reception
        n = tm.label_touches_geometricos(touches, (9.0, 18.0), tracks=tracks, fps=60.0)
        self.assertEqual(n, 2)
        self.assertEqual(touches[0]["label"], "serve")
        self.assertEqual(touches[1]["label"], "reception")


class TestFullMatchLauncherContract(unittest.TestCase):
    """#9: Contrato estático del lanzador de partidos completos en L4 Spot."""

    def test_run_full_match_script_has_lf_and_accelerated_spot_profile(self):
        script = ROOT / "scripts" / "gcp" / "run_full_match_l4.sh"
        raw = script.read_bytes()
        self.assertNotIn(b"\r\n", raw, "El script bash debe usar fin de línea LF")
        text = raw.decode("utf-8")
        for token in (
            "MAX_RUN_DURATION=\"${MAX_RUN_DURATION:-4h}\"",
            "SPOT_CHECKPOINT=1",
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
        ):
            self.assertIn(token, text, f"Falta {token} en run_full_match_l4.sh")


if __name__ == "__main__":
    unittest.main()
