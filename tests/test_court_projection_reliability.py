"""Tests de confiabilidad para todo el pipeline de proyección a cancha y calibración.

Cubre cada bug y caso límite endurecido:
  1. Orientación/espejo (`det(J) > 0`) y consistencia de plano focal en `court_constants.validate_geometry`.
  2. Residuales de `marked_points` en el gate (las esquinas extrapoladas no esconden clics erróneos).
  3. Protección contra línea del horizonte (`w <= 0` o signo opuesto) en `clara.project`,
     `clara.project_batch`, `InferencePool.project_fast` y `ball_trajectory._project_to_court`.
     Jamás devuelve `(0.0, 0.0)` dentro de la cancha ni `Inf`/`NaN` silenciosos.
  4. Recorte homogéneo frente a cámara en `court_roi_polygon` (siempre convexo, nunca 'moño').
  5. `refit_homography_from_marks`: mejora error en espacio imagen + sincroniza esquinas
     extrapoladas de `pixel_corners` sin tocar las marcadas a mano.
  6. Anclaje de pies con tobillos COCO-17 (`_player_ground_point`): inmune a brazos extendidos,
     con fallback seguro en planchas y oclusiones.
  7. `CourtTracker`: exclusión de cajas de jugadoras + rechazo de RANSAC corrupto/teletransporte.
  8. `net_y` personalizado coherente en `zone_for_court_pos`, `coach_zones.zones_at`,
     `clara.segment_rallies` y `event_labels`.
  9. `touch_machine._ball_court_at_frame` y `play_gate.extract_player_series` toleran `court_x=None`.
 10. `cal_diagnose` en vistas laterales/rotadas usando `marked_points.court_px`.
 11. `court_geometric_calibration.to_clara_calibration` y `validate_aspect_ratio`.
"""
import copy
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ball_trajectory as bt  # noqa: E402
import cal_diagnose  # noqa: E402
import clara  # noqa: E402
import coach_zones  # noqa: E402
import court_constants as cc  # noqa: E402
import court_geometric_calibration as cgc  # noqa: E402
import court_tracker as ct  # noqa: E402
import event_labels as el  # noqa: E402
import play_gate  # noqa: E402
import contact_events as ce  # noqa: E402


def _oblique_esquina_cal():
    """Homografía oblicua realista (tipo Copa Cuauhtémoc 1080p) con línea del
    horizonte cruzando por la mitad del cuadro (y ≈ 538 px) y 1 esquina extrapolada."""
    H_true = np.array([
        [-0.14371774364199072, -1.0650832171727602, 915.1918166989917],
        [0.10065873345786039, -1.6710547783141214, 1006.0456352925921],
        [-2.709345327698891e-05, -0.0018086388000389194, 1.0],
    ], dtype=np.float64)
    ppm = 40
    Hinv = np.linalg.inv(H_true)
    canon = cc.canonical_corners(18.0) * ppm
    pc = np.round(cc.project(Hinv, canon)).astype(int).tolist()
    return {
        "frame_shape": [1080, 1920],
        "court_size_m": [9, 18],
        "pixels_per_meter": ppm,
        "pixel_corners": pc,
        "homography_matrix": H_true.tolist(),
        "half_court": False,
        "net_y": 9.0,
    }


def test_validate_geometry_rejects_mirrored_calibration():
    """Calibración espejeada (como auto_industrial/cal.json) DEBE fallar el gate."""
    # Mapeo lateral reflejado: det(J) < 0 aunque pixel_corners y H sean consistentes entre sí.
    mirrored_pc = np.array([[381, 324], [383, 971], [1534, 972], [1537, 324]], dtype=np.float32)
    canon_px = (cc.canonical_corners(18.0) * 40.0).astype(np.float32)
    H_mirror = cv2.getPerspectiveTransform(mirrored_pc, canon_px)
    cal = {
        "frame_shape": [1080, 1920],
        "court_size_m": [9, 18],
        "pixels_per_meter": 40,
        "pixel_corners": mirrored_pc.astype(int).tolist(),
        "homography_matrix": H_mirror.tolist(),
        "half_court": False,
        "net_y": 9.0,
    }
    ok, reason, metrics = cc.validate_geometry(cal, max_reproj_px=40.0)
    assert not ok
    assert "reflejada" in reason.lower() or "espej" in reason.lower()
    assert metrics["jacobian_det"] < 0.0


def test_validate_geometry_accepts_negative_detH_when_w_is_negative():
    """Una H válida con w < 0 sobre la cancha tiene det(H) < 0 pero det(J) = det(H)/w³ > 0."""
    cal = _oblique_esquina_cal()
    ok, reason, metrics = cc.validate_geometry(cal, max_reproj_px=40.0)
    assert ok, reason
    assert metrics["det"] < 0.0
    assert metrics["jacobian_det"] > 0.0
    assert metrics["w_sign"] == -1.0


def test_validate_geometry_catches_bad_internal_mark_despite_extrapolated_corners():
    """Aunque una esquina sea extrapolada (0 px de error), un clic malo en marked_points falla."""
    cal = _oblique_esquina_cal()
    Hinv = np.linalg.inv(np.array(cal["homography_matrix"], dtype=np.float64))
    cpx_list = [
        ("cercana_izq", [0.0, 720.0]),
        ("cercana_der", [360.0, 720.0]),
        ("lejana_izq", [0.0, 0.0]),
        ("central_izq", [0.0, 360.0]),
        ("central_der", [360.0, 360.0]),
    ]
    marks = []
    for name, cpx in cpx_list:
        px, py = cc.project(Hinv, [cpx])[0]
        if name == "central_der":
            px += 60.0  # clic gravemente corrido
        marks.append({"name": name, "pixel": [round(float(px), 1), round(float(py), 1)],
                      "court_px": cpx})
    cal["marked_points"] = marks
    ok, reason, metrics = cc.validate_geometry(cal, max_reproj_px=44.0)
    assert not ok
    assert "central_der" in reason
    assert metrics["marked_worst_point"] == "central_der"
    assert metrics["marked_max_residual_px"] > 50.0


def test_project_and_batch_and_pool_horizon_and_singularity_safety():
    """Puntos sobre el horizonte o singulares JAMÁS devuelven (0,0) ni explotan."""
    cal = _oblique_esquina_cal()
    H = np.array(cal["homography_matrix"], dtype=np.float64)
    w_sign = cc.court_w_sign(H, cal["court_size_m"], cal["pixels_per_meter"])
    assert w_sign == -1.0

    # 1. Exactamente sobre la línea de fuga (w = 0) → (None, None), NO (0.0, 0.0)
    y_hor = -(H[2, 0] * 960.0 + H[2, 2]) / H[2, 1]
    assert clara.project(H, 960.0, y_hor) == (None, None)
    assert clara.project(H, 960.0, y_hor, w_sign=w_sign) == (None, None)

    # 2. Balón aéreo por encima del horizonte (y = 300 < 538) → signo w opuesto → (None, None)
    assert clara.project(H, 960.0, 300.0, w_sign=w_sign) == (None, None)

    # 3. Punto real sobre la cancha (centro) → proyecta exacto a (4.5 m, 9.0 m)
    Hinv = np.linalg.inv(H)
    cx_img, cy_img = cc.project(Hinv, [[180.0, 360.0]])[0]
    u, v = clara.project(H, cx_img, cy_img, w_sign=w_sign)
    assert u is not None and v is not None
    assert abs(u / 40.0 - 4.5) < 1e-3
    assert abs(v / 40.0 - 9.0) < 1e-3

    # 4. project_batch e InferencePool.project_fast coinciden y marcan NaN sobre el horizonte
    pts = [[cx_img, cy_img], [960.0, 300.0], [960.0, y_hor]]
    pool = clara.InferencePool(max_detections=8)
    fast_out = pool.project_fast(H, pts, w_sign=w_sign)
    batch_out = clara.project_batch(H, pts, w_sign=w_sign)
    np.testing.assert_allclose(fast_out[0], batch_out[0], atol=1e-6)
    assert np.all(np.isfinite(fast_out[0]))
    assert np.all(np.isnan(fast_out[1]))
    assert np.all(np.isnan(fast_out[2]))
    assert np.all(np.isnan(batch_out[1]))
    assert np.all(np.isnan(batch_out[2]))


def test_ball_trajectory_reconstruct_horizon_returns_none_not_inf():
    """Interpolaciones aéreas de ball_trajectory sobre el horizonte emiten court_x=None."""
    cal = _oblique_esquina_cal()
    H = np.array(cal["homography_matrix"], dtype=np.float64)
    # Arco en imagen completamente por encima del horizonte (y ≈ 250..310 < 538)
    ball_pts = [
        {"frame": 0, "img_x": 800.0, "img_y": 300.0, "court_x": None, "court_y": None},
        {"frame": 1, "img_x": 840.0, "img_y": 270.0, "court_x": None, "court_y": None},
        # frame 2 interpolado sobre el horizonte
        {"frame": 3, "img_x": 920.0, "img_y": 270.0, "court_x": None, "court_y": None},
        {"frame": 4, "img_x": 960.0, "img_y": 300.0, "court_x": None, "court_y": None},
    ]
    dense, summary = bt.reconstruct_trajectory(
        ball_pts, fps=60.0, H=H, ppm=40, min_pts_fit=3, court_size_m=(9.0, 18.0)
    )
    assert summary["interpolated"] == 1
    interp_pt = next(p for p in dense if p["interp"])
    assert interp_pt["court_x"] is None
    assert interp_pt["court_y"] is None


def test_court_roi_polygon_clips_extreme_margin_to_convex_front_polygon():
    """Con un margen tan grande que una esquina cruza detrás de cámara, court_roi_polygon
    recorta en espacio homogéneo y devuelve un polígono convexo válido (sin 'moño')."""
    cal = _oblique_esquina_cal()
    H = np.array(cal["homography_matrix"], dtype=np.float64)
    # En cal_cuauh_300, margin=6.5 m hace que la esquina cercana cruce w_inv = 0.
    Hinv = np.linalg.inv(H)
    m = 6.5
    raw_corners = np.array([[-m, -m], [9 + m, -m], [9 + m, 18 + m], [-m, 18 + m]],
                           dtype=np.float64) * 40.0
    raw_w = Hinv[2, 0] * raw_corners[:, 0] + Hinv[2, 1] * raw_corners[:, 1] + Hinv[2, 2]
    assert raw_w.min() * raw_w.max() < 0.0, "fixture debe cruzar el plano focal"

    roi = clara.court_roi_polygon(H, 9.0, 18.0, 40, margin_m=m)
    assert roi is not None
    assert len(roi) >= 4
    assert cv2.isContourConvex(roi)
    # El centro real de la cancha DEBE seguir dentro del ROI recortado.
    cx_img, cy_img = cc.project(Hinv, [[180.0, 360.0]])[0]
    assert clara.point_in_polygon(cx_img, cy_img, roi)


def test_refit_updates_extrapolated_pixel_corners_only():
    """refit_homography_from_marks actualiza esquinas extrapoladas y respeta las marcadas."""
    cal_true = _oblique_esquina_cal()
    H_true = np.array(cal_true["homography_matrix"], dtype=np.float64)
    Hinv_true = np.linalg.inv(H_true)
    rng = np.random.default_rng(42)

    # 6 marcas reales (3 esquinas + 3 internas); lejana_der ([360, 0]) NO está marcada.
    # Las primeras 4 no son colineales (2 en x=0, 2 en x=360) para construir H_bad.
    marked_specs = [
        ("lejana_izq", [0.0, 0.0]),
        ("cercana_der", [360.0, 720.0]),
        ("cercana_izq", [0.0, 720.0]),
        ("central_der", [360.0, 360.0]),
        ("central_izq", [0.0, 360.0]),
        ("ataque_cerca_der", [360.0, 480.0]),
    ]
    marks = []
    for name, cpx in marked_specs:
        px, py = cc.project(Hinv_true, [cpx])[0]
        noisy = [float(px + rng.normal(0, 1.5)), float(py + rng.normal(0, 1.5))]
        marks.append({"name": name, "pixel": noisy, "court_px": cpx})

    # H inicial sesgada (ajustada solo con 4 puntos) + esquina lejana_der extrapolada vieja.
    src4 = np.array([m["pixel"] for m in marks[:4]], dtype=np.float32)
    dst4 = np.array([m["court_px"] for m in marks[:4]], dtype=np.float32)
    H_bad = cv2.getPerspectiveTransform(src4, dst4)
    Hinv_bad = np.linalg.inv(H_bad)
    extrap_bad = np.round(cc.project(Hinv_bad, [[360.0, 0.0]])[0]).astype(int).tolist()

    cal = copy.deepcopy(cal_true)
    cal["homography_matrix"] = H_bad.tolist()
    cal["marked_points"] = marks
    cal["pixel_corners"] = [
        [int(round(marks[0]["pixel"][0])), int(round(marks[0]["pixel"][1]))],  # TL marcada
        extrap_bad,                                                             # TR extrapolada
        [int(round(marks[1]["pixel"][0])), int(round(marks[1]["pixel"][1]))],  # BR marcada
        [int(round(marks[2]["pixel"][0])), int(round(marks[2]["pixel"][1]))],  # BL marcada
    ]
    orig_tl = list(cal["pixel_corners"][0])
    cal_out = clara.refit_homography_from_marks(cal)
    assert "refit" in cal_out
    assert cal_out["refit"]["rms_despues"] < cal_out["refit"]["rms_antes"]
    assert cal_out["refit"]["img_rms_despues"] <= cal_out["refit"]["img_rms_antes"]
    # La esquina marcada TL no se toca; la extrapolada TR (idx 1) sí se sincroniza con H_new.
    assert cal_out["pixel_corners"][0] == orig_tl
    assert 1 in cal_out["refit"]["esquinas_extrapoladas_actualizadas"]
    ok, reason, _ = cc.validate_geometry(cal_out, max_reproj_px=44.0)
    assert ok, reason


def test_player_ground_point_uses_confident_ankles_and_falls_back_on_dive():
    """Con brazos extendidos a la derecha, los tobillos anclan el centro horizontal real."""
    # Jugadora de pie en x=120..140 pero con brazo extendido hasta x=200 (bbox 100..200, 100..300)
    box = [100.0, 100.0, 200.0, 300.0]
    kp_xy = np.zeros((1, 17, 2), dtype=np.float32)
    kp_conf = np.zeros((1, 17), dtype=np.float32)
    kp_xy[0, 15] = [122.0, 290.0]
    kp_xy[0, 16] = [138.0, 292.0]
    kp_conf[0, 15] = 0.85
    kp_conf[0, 16] = 0.80

    gx, gy = clara._player_ground_point(box, kp_xy, kp_conf, 0)
    assert gx == pytest.approx(130.0)   # centro real de tobillos (no 150.0 de la bbox)
    assert gy == pytest.approx(300.0)   # suela (y2)

    # En plancha horizontal (w > 1.15 * h), cae al centro de bbox sin romper
    dive_box = [100.0, 250.0, 260.0, 320.0]
    dx, dy = clara._player_ground_point(dive_box, kp_xy, kp_conf, 0)
    assert (dx, dy) == pytest.approx((180.0, 320.0))

    # Sin confianza de tobillos -> fallback a centro de bbox
    kp_conf[0, 15] = 0.10
    kp_conf[0, 16] = 0.15
    fx, fy = clara._player_ground_point(box, kp_xy, kp_conf, 0)
    assert (fx, fy) == pytest.approx((150.0, 300.0))


def test_court_tracker_masks_players_and_rejects_corrupt_homography():
    """CourtTracker excluye cajas de jugadoras al sembrar y rechaza saltos/espejos."""
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    for y in range(40, 360, 32):
        for x in range(40, 360, 32):
            cv2.rectangle(frame, (x, y), (x + 12, y + 12), (255, 255, 255), -1)
    H_init = np.eye(3, dtype=np.float64)
    player_box = [120.0, 120.0, 240.0, 240.0]
    tracker = ct.CourtTracker(frame, H_init, max_pts=200, reseed_min_pts=10,
                              exclude_boxes=[player_box])
    pts = tracker.key_pts.reshape(-1, 2)
    assert len(pts) > 0
    inside = (
        (pts[:, 0] >= 120.0) & (pts[:, 0] <= 240.0)
        & (pts[:, 1] >= 120.0) & (pts[:, 1] <= 240.0)
    )
    assert not np.any(inside), "no debe sembrar puntos LK dentro de cajas de jugadoras"

    # Gate de candidato: rechaza reflexión (espejo) y teletransporte absurdo
    H_mirror = np.array([[-1.0, 0.0, 360.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert not tracker._validate_candidate_H(H_mirror, frame.shape[:2])
    H_teleport = np.array([[1.0, 0.0, 300.0], [0.0, 1.0, 300.0], [0.0, 0.0, 1.0]])
    assert not tracker._validate_candidate_H(H_teleport, frame.shape[:2])
    H_small_pan = np.array([[1.0, 0.0, -5.0], [0.0, 1.0, -3.0], [0.0, 0.0, 1.0]])
    assert tracker._validate_candidate_H(H_small_pan, frame.shape[:2])


def test_custom_net_y_consistency_across_zones_and_rallies():
    """Un net_y personalizado (ej. 10.0 en cancha de 18 m) divide A/B de forma consistente."""
    # y=9.5 está por debajo de net_y=10.0 -> Lado A (frente) en todos los módulos
    assert clara.zone_for_court_pos(4.5, 9.5, 9.0, 18.0, half_court=False, net_y=10.0) == "A3"
    assert coach_zones.zones_at(4.5, 9.5, (9.0, 18.0), half_court=False, net_y=10.0)["zone6"] == "A3"
    # y=10.5 -> Lado B (frente)
    assert clara.zone_for_court_pos(4.5, 10.5, 9.0, 18.0, half_court=False, net_y=10.0) == "B3"
    assert coach_zones.zones_at(4.5, 10.5, (9.0, 18.0), half_court=False, net_y=10.0)["zone6"] == "B3"

    # segment_rallies respeta net_y=10.0
    ball_pts = [
        {"frame": f, "img_x": 100.0 + f * 15.0, "img_y": 200.0,
         "court_x": 4.5, "court_y": 9.5}
        for f in range(0, 50, 2)
    ]
    rallies, _ = clara.segment_rallies(ball_pts, fps=30.0, court_h=18.0,
                                       frame_w=1280, net_y=10.0)
    assert len(rallies) == 1
    assert rallies[0]["serve_side"] == "A"

    # event_labels._net_geometry respeta net_y y nombra y < net_y como 'far'
    ng = el._net_geometry({"court_size_m": [9.0, 18.0], "half_court": False, "net_y": 10.0})
    assert ng == (10.0, 18.0)
    assert el._court_side(2.0, 10.0, 18.0)[0] == "far"
    assert el._court_side(16.0, 10.0, 18.0)[0] == "near"


def test_contact_events_and_play_gate_handle_none_court_coords():
    """Balón sobre horizonte (court_x=None) o muestras sin proyección no lanzan TypeError."""
    ball_by_frame = {
        10: {"frame": 10, "img_x": 960.0, "img_y": 250.0, "court_x": None, "court_y": None},
        11: {"frame": 11, "img_x": 960.0, "img_y": 600.0, "court_x": 4.5, "court_y": 9.0},
    }
    assert ce.ball_court_at_frame(10, ball_by_frame) == (4.5, 9.0)
    assert ce.ball_court_at_frame(50, {50: {"frame": 50, "court_x": None, "court_y": None}}) is None

    series = play_gate.extract_player_series({
        "track_samples": [{
            "id": 1,
            "samples": [
                {"frame": 0, "court_x": None, "court_y": None},
                {"frame": 1, "court_x": float("nan"), "court_y": 5.0},
                {"frame": 2, "court_x": 4.0, "court_y": 6.0},
            ],
        }]
    })
    assert series == {1: [(2, 4.0, 6.0)]}


def test_cal_diagnose_supports_lateral_mira_calibration():
    """cal_diagnose usa marked_points.court_px y mide ~0 px en vista lateral rotada."""
    # Cancha completa lateral (rotación 90°): lejana_izq->(0,0), cercana_izq->(360,0),
    # cercana_der->(360,720), lejana_der->(0,720), central_cerca->(360,360).
    marks = [
        {"name": "lejana_izq", "pixel": [100, 100], "court_px": [0, 0]},
        {"name": "cercana_izq", "pixel": [100, 500], "court_px": [360, 0]},
        {"name": "cercana_der", "pixel": [900, 500], "court_px": [360, 720]},
        {"name": "lejana_der", "pixel": [900, 100], "court_px": [0, 720]},
        {"name": "central_cerca", "pixel": [500, 500], "court_px": [360, 360]},
    ]
    src = np.array([m["pixel"] for m in marks], dtype=np.float64)
    dst = np.array([m["court_px"] for m in marks], dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    cal = {
        "frame_shape": [720, 1280],
        "court_size_m": [9, 18],
        "pixels_per_meter": 40,
        "pixel_corners": [[100, 100], [100, 500], [900, 500], [900, 100]],
        "homography_matrix": H.tolist(),
        "half_court": False,
        "net_side": "lateral",
        "net_y": 9.0,
        "marked_points": marks,
    }
    res = cal_diagnose.per_point_residuals(cal)
    assert res is not None and len(res) == 5
    assert max(r[1] for r in res) < 1e-3
    cov = cal_diagnose.coverage(cal)
    assert cov is not None
    assert cov["n"] == 5
    assert math.isclose(cov["t_span"], 1.0, abs_tol=1e-6)
    assert math.isclose(cov["s_span"], 1.0, abs_tol=1e-6)


def test_court_geometric_calibration_to_clara_passes_gate():
    """to_clara_calibration produce cal.json canónico (detJ>0, ppm) tanto para cámara
    mano-derecha z=arriba (flip Y) como para convención OpenCV (y hacia abajo)."""
    W, H_img = 1280, 720
    K = cgc.approx_intrinsics_from_fov((W, H_img), 67.0)

    # Caso A: cámara real mirando cancha (mundo z=arriba, y=18 lejana arriba en imagen).
    R_real = np.array([
        [1.0, 0.0, 0.0],
        [0.0, -0.35, -0.9367497],
        [0.0, 0.9367497, -0.35],
    ], dtype=np.float64)
    cam_pos = np.array([4.5, -6.0, 5.0], dtype=np.float64)
    tvec_real = (-R_real @ cam_pos).reshape(3, 1)
    rvec_real, _ = cv2.Rodrigues(R_real)
    clicked_real = {}
    for n, p in cgc.LANDMARKS.items():
        img, _ = cv2.projectPoints(np.array([(*p, 0.0)], float), rvec_real, tvec_real, K, None)
        clicked_real[n] = tuple(img.reshape(2))
    res_real = cgc.calibrate_from_clicks(clicked_real, (W, H_img), intrinsics=K)
    assert cgc.validate_aspect_ratio(res_real)
    cal_real = cgc.to_clara_calibration(res_real, ppm=40, half_court=False, video_reference="demo.mp4")
    ok, reason, metrics = cc.validate_geometry(cal_real, max_reproj_px=5.0)
    assert ok, reason
    assert metrics["jacobian_det"] > 0.0
    H_clara = np.array(cal_real["homography_matrix"], dtype=np.float64)
    u, v = clara.project(H_clara, clicked_real["corner_far_left"][0], clicked_real["corner_far_left"][1])
    assert u / 40.0 == pytest.approx(0.0, abs=0.05)
    assert v / 40.0 == pytest.approx(0.0, abs=0.05)
    u2, v2 = clara.project(H_clara, clicked_real["corner_near_right"][0], clicked_real["corner_near_right"][1])
    assert u2 / 40.0 == pytest.approx(9.0, abs=0.05)
    assert v2 / 40.0 == pytest.approx(18.0, abs=0.05)

    # Caso B: cámara virtual OpenCV (y hacia abajo, como test_court_geometric_calibration.py).
    rvec_cv = np.array([[1.2], [0.05], [0.02]])
    tvec_cv = np.array([[-4.5], [-2.0], [16.0]])
    clicked_cv = {}
    for n, p in cgc.LANDMARKS.items():
        img, _ = cv2.projectPoints(np.array([(*p, 0.0)], float), rvec_cv, tvec_cv, K, None)
        clicked_cv[n] = tuple(img.reshape(2))
    res_cv = cgc.calibrate_from_clicks(clicked_cv, (W, H_img), intrinsics=K)
    cal_cv = cgc.to_clara_calibration(res_cv, ppm=40, half_court=False)
    ok_cv, reason_cv, metrics_cv = cc.validate_geometry(cal_cv, max_reproj_px=5.0)
    assert ok_cv, reason_cv
    assert metrics_cv["jacobian_det"] > 0.0
