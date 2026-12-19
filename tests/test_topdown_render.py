"""Unit tests for the high-DPI tactical scouting renderer `clara.save_topdown()`."""
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _import_clara_safe(monkeypatch):
    """Importa `src/clara.py` stubbeando solo `ultralytics` si falla en sandbox."""
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    existing = sys.modules.get("clara")
    if existing is not None and hasattr(existing, "save_topdown"):
        return existing
    if existing is not None:
        monkeypatch.delitem(sys.modules, "clara", raising=False)
    try:
        import clara
        return clara
    except (OSError, PermissionError):
        fake_ultra = types.ModuleType("ultralytics")
        fake_ultra.__version__ = "8.4.0-test"
        fake_ultra.YOLO = object
        monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
        monkeypatch.delitem(sys.modules, "clara", raising=False)
        import clara
        return clara


def _sample_full_metrics():
    return {
        "quality_score": 76,
        "quality_breakdown": {
            "tracks": "24/30 (11 de 12)",
            "zonas": "23/25 (11 de 12, min=8)",
            "balon": "14/20 (35.5%)",
            "filtrado": "9/15 (rechazos: 480, ruido: 120, escena: 360)",
            "estabilidad": "6/10 (persist 0.72, consol 0.54)",
        },
        "duration_min": 18.5,
        "filtered_tracks": 11,
        "ball_detections_oncourt": 2450,
        "ball_detection_rate": 0.355,
        "ball_detector": "vballnet",
        "pose_mode": "yolo",
        "pose_model": "yolo26x-pose",
        "half_court": False,
        "play_summary": {
            "n_rallies": 22,
            "n_serves": 22,
            "avg_rally_s": 9.4,
            "longest_rally_s": 28.6,
            "total_play_s": 206.8,
            "serves_by_side": {"A": 10, "B": 12},
        },
        "rallies": [
            {"start_frame": 10, "end_frame": 250, "duration_s": 8.0,
             "serve_side": "A", "serve_pos_m": [1.8, -0.3]},
            {"start_frame": 400, "end_frame": 760, "duration_s": 12.0,
             "serve_side": "B", "serve_pos_m": [7.2, 18.4]},
            # Out-of-bounds serve (must be ignored safely without bleeding)
            {"start_frame": 900, "end_frame": 1100, "duration_s": 6.7,
             "serve_side": "B", "serve_pos_m": [4.5, 22.0]},
        ],
    }


def _make_tracks_two_sides(n_per_track=60, seed=7):
    rng = np.random.default_rng(seed)
    centers_a = [(1.5, 7.3), (4.5, 7.6), (7.5, 7.2), (1.6, 2.5), (4.5, 2.2), (7.4, 2.6)]
    centers_b = [(1.5, 10.6), (4.5, 10.4), (7.5, 10.8), (1.6, 15.4), (4.5, 15.8), (7.4, 15.2)]
    tracks = {}
    tid = 1
    for cx, cy in centers_a + centers_b:
        xs = np.clip(rng.normal(cx, 0.45, n_per_track), 0.1, 8.9)
        ys = np.clip(rng.normal(cy, 0.45, n_per_track),
                     0.1 if cy < 9.0 else 9.1,
                     8.9 if cy < 9.0 else 17.9)
        tracks[tid] = [
            {"frame": f, "court_x": float(x), "court_y": float(y)}
            for f, (x, y) in enumerate(zip(xs, ys))
        ]
        tid += 1
    return tracks


def test_save_topdown_full_court_with_metrics_and_compact_mode(tmp_path, monkeypatch):
    """Full-court con metrics genera PNG high-DPI con heatmap split A/B, red encima
    y sidebar ejecutivo; sin metrics genera ancho compacto."""
    clara = _import_clara_safe(monkeypatch)
    tracks = _make_tracks_two_sides(n_per_track=80)
    rng = np.random.default_rng(11)
    ball = [
        {"frame": i, "court_x": float(rng.uniform(0.5, 8.5)),
         "court_y": float(rng.uniform(0.5, 17.5))}
        for i in range(400)
    ]
    metrics = _sample_full_metrics()

    out_full = tmp_path / "topdown_full.png"
    clara.save_topdown(tracks, ball, 9, 18, 40, out_full,
                       title="Total", metrics=metrics, half_court=False, net_y=0.0)
    assert out_full.exists()
    img_full = cv2.imread(str(out_full))
    assert img_full is not None
    h_full, w_full = img_full.shape[:2]
    # High-DPI (>= 80 px/m => court 720x1440 + free-zone + sidebar)
    assert w_full >= 1100
    assert h_full >= 1560

    # Side A (top half, teal/cyan) debe tener dominancia B > R en zonas calientes;
    # Side B (bottom half, coral/amber) debe tener dominancia R > B en zonas calientes.
    # Free-zone inicia en x=26, y=76; cancha 720x1440 inicia en cx0=90, cy0=140.
    top_half = img_full[180:820, 120:780].astype(np.int32)
    bot_half = img_full[900:1540, 120:780].astype(np.int32)
    assert int((top_half[:, :, 0] - top_half[:, :, 2]).mean()) > 10
    assert int((bot_half[:, :, 2] - bot_half[:, :, 0]).mean()) > 10

    # La red PAL_OXBLOOD debe quedar visible ENCIMA del heatmap a la mitad de la cancha
    net_y_px = 76 + 64 + 720  # header_h + free_px + court_H/2
    net_strip = img_full[net_y_px - 2:net_y_px + 3, 120:780]
    ox = np.array(clara.PAL_OXBLOOD, dtype=np.int32)
    dist_net = np.abs(net_strip.astype(np.int32) - ox[None, None, :]).sum(axis=2)
    assert int((dist_net < 45).sum()) > 500

    # Pose helper sigue intacto
    assert clara._format_topdown_pose_label(metrics) == "yolo (yolo26x-pose)"

    # Modo compacto (metrics=None) para topdown_first_half / topdown_second_half
    out_compact = tmp_path / "topdown_first_half.png"
    clara.save_topdown(tracks, ball, 9, 18, 40, out_compact,
                       title="Primera mitad", metrics=None, half_court=False, net_y=0.0)
    assert out_compact.exists()
    img_compact = cv2.imread(str(out_compact))
    assert img_compact is not None
    assert img_compact.shape[1] < w_full - 350
    assert img_compact.shape[0] >= 1560


def test_save_topdown_half_court_both_net_orientations(tmp_path, monkeypatch):
    """half_court=True con net_y=0.0 (red arriba) y net_y=9.0 (red abajo, rotado 180°)
    ubica la red correctamente y mantiene el mapeo exacto de zone_for_court_pos."""
    clara = _import_clara_safe(monkeypatch)
    rng = np.random.default_rng(23)
    tracks = {
        i: [{"frame": f, "court_x": float(rng.uniform(0.5, 8.5)),
             "court_y": float(rng.uniform(0.5, 8.5))} for f in range(50)]
        for i in range(1, 7)
    }
    ball = [{"frame": f, "court_x": 4.5, "court_y": 4.5} for f in range(40)]
    metrics = _sample_full_metrics()
    metrics["half_court"] = True

    out_top = tmp_path / "half_net_top.png"
    out_bot = tmp_path / "half_net_bot.png"
    clara.save_topdown(tracks, ball, 9, 9, 40, out_top,
                       title="Half Top", metrics=metrics, half_court=True, net_y=0.0)
    clara.save_topdown(tracks, ball, 9, 9, 40, out_bot,
                       title="Half Bot", metrics=metrics, half_court=True, net_y=9.0)

    img_top = cv2.imread(str(out_top))
    img_bot = cv2.imread(str(out_bot))
    assert img_top is not None and img_bot is not None
    assert img_top.shape == img_bot.shape
    assert img_top.shape[1] >= 1100
    assert img_top.shape[0] >= 900

    # Verificar posición de la línea roja de red (PAL_OXBLOOD) en cada orientación
    ox = np.array(clara.PAL_OXBLOOD, dtype=np.int32)
    top_edge_y = 76 + 64           # y = 0 m
    bot_edge_y = 76 + 64 + 720     # y = 9 m

    def _oxblood_count(img, y_px):
        strip = img[y_px - 2:y_px + 3, 120:780].astype(np.int32)
        return int((np.abs(strip - ox[None, None, :]).sum(axis=2) < 45).sum())

    assert _oxblood_count(img_top, top_edge_y) > 500
    assert _oxblood_count(img_top, bot_edge_y) < 50
    assert _oxblood_count(img_bot, bot_edge_y) > 500
    assert _oxblood_count(img_bot, top_edge_y) < 50

    # Verificar equivalencia exacta del conteo vectorizado con zone_for_court_pos()
    test_xs = np.array([1.5, 4.5, 7.5, 1.5, 4.5, 7.5, -0.2, 9.2], dtype=np.float32)
    test_ys = np.array([1.2, 1.2, 1.2, 7.2, 7.2, 7.2, 4.5, 4.5], dtype=np.float32)
    for ny in (0.0, 9.0):
        vec_counts = clara._topdown_zone_counts(
            test_xs, test_ys, 9.0, 9.0, True, ny, ny, margin=0.5
        )
        ref_counts = {f"A{i}": 0 for i in range(1, 7)}
        for x, y in zip(test_xs.tolist(), test_ys.tolist()):
            z = clara.zone_for_court_pos(x, y, 9.0, 9.0, half_court=True,
                                         margin=0.5, net_y=ny)
            if z:
                ref_counts[z] += 1
        assert vec_counts == ref_counts


def test_save_topdown_empty_and_partial_metrics(tmp_path, monkeypatch):
    """Tracks/balón vacíos y métricas parciales (claves faltantes) nunca fallan."""
    clara = _import_clara_safe(monkeypatch)

    out_empty_no_m = tmp_path / "empty_no_metrics.png"
    clara.save_topdown({}, [], 9, 18, 40, out_empty_no_m,
                       title="Vacío", metrics=None, half_court=False, net_y=0.0)
    im1 = cv2.imread(str(out_empty_no_m))
    assert im1 is not None and im1.shape[0] >= 1560

    out_partial_m = tmp_path / "empty_partial_metrics.png"
    partial = {
        "quality_score": 28,
        "quality_breakdown": {"tracks": "0/30 (0 de 12)", "balon": "malformed"},
        "pose_mode": "none",
    }
    clara.save_topdown({}, [], 9, 18, 40, out_partial_m,
                       title="", metrics=partial, half_court=False, net_y=0.0)
    im2 = cv2.imread(str(out_partial_m))
    assert im2 is not None and im2.shape[1] >= 1100


def test_save_topdown_high_volume_50k_samples(tmp_path, monkeypatch):
    """50k muestras de jugadoras + 20k de balón renderizan nítidamente y rápido."""
    clara = _import_clara_safe(monkeypatch)
    rng = np.random.default_rng(99)
    xs = np.clip(rng.normal(4.5, 2.0, 50_000), 0.0, 9.0)
    ys = np.clip(rng.normal(9.0, 4.8, 50_000), 0.0, 18.0)
    tracks = {
        tid: [
            {"frame": j, "court_x": float(xs[tid * 5000 + j]),
             "court_y": float(ys[tid * 5000 + j])}
            for j in range(5000)
        ]
        for tid in range(10)
    }
    ball = [
        {"frame": j, "court_x": float(rng.uniform(-0.6, 9.6)),
         "court_y": float(rng.uniform(-0.6, 18.6))}
        for j in range(20_000)
    ]

    out_big = tmp_path / "topdown_50k.png"
    t0 = time.perf_counter()
    clara.save_topdown(tracks, ball, 9, 18, 40, out_big,
                       title="Partido 90m", metrics=_sample_full_metrics(),
                       half_court=False, net_y=9.0)
    elapsed = time.perf_counter() - t0

    assert out_big.exists()
    img = cv2.imread(str(out_big))
    assert img is not None
    assert img.shape[1] >= 1100 and img.shape[0] >= 1560
    # Margen holgado para CI sin perder el objetivo de velocidad
    assert elapsed < 3.0


def test_save_topdown_oob_ball_does_not_bleed_outside_freezone(tmp_path, monkeypatch):
    """Puntos de balón fuera de la cancha+free-zone (p.ej. court_y=20.0 o borde
    del margen) NO dibujan ni un píxel sobre el header ni la leyenda inferior."""
    clara = _import_clara_safe(monkeypatch)
    tracks = _make_tracks_two_sides(n_per_track=20, seed=3)

    out_base = tmp_path / "clip_base.png"
    out_oob = tmp_path / "clip_oob.png"

    clara.save_topdown(tracks, [], 9, 18, 40, out_base,
                       title="Primera mitad", metrics=None,
                       half_court=False, net_y=0.0)

    oob_balls = [
        {"frame": 1, "court_x": 4.5, "court_y": 20.0},   # muy debajo del fondo
        {"frame": 2, "court_x": 4.5, "court_y": 19.2},   # sobre el área de leyenda
        {"frame": 3, "court_x": 4.5, "court_y": 18.85},  # justo fuera de free_m=0.8
        {"frame": 4, "court_x": 4.5, "court_y": -2.0},   # sobre el header
        {"frame": 5, "court_x": -2.5, "court_y": 9.0},   # izquierda fuera de lienzo
        {"frame": 6, "court_x": 12.0, "court_y": 9.0},   # derecha fuera de lienzo
        {"frame": 7, "court_x": float("nan"), "court_y": 5.0},
        # Punto justo en el borde interno inferior de la free-zone (18.79 <= 18.8):
        # su radio tampoco debe desbordar fuera del rectángulo free-zone.
        {"frame": 8, "court_x": 4.5, "court_y": 18.79},
    ]
    clara.save_topdown(tracks, oob_balls, 9, 18, 40, out_oob,
                       title="Primera mitad", metrics=None,
                       half_court=False, net_y=0.0)

    im_base = cv2.imread(str(out_base))
    im_oob = cv2.imread(str(out_oob))
    assert im_base is not None and im_oob is not None
    assert im_base.shape == im_oob.shape

    # Coordenadas exactas del box cancha + free-zone a render_ppm=80:
    # fz_x0=26, fz_y0=76, fz_W=848, fz_H=1568 -> fz_x1=874, fz_y1=1644
    fz_x0, fz_y0, fz_x1, fz_y1 = 26, 76, 26 + 848, 76 + 1568

    # Área superior (header), inferior (margen + leyenda) y márgenes laterales:
    # deben ser 100% idénticos píxel a píxel.
    assert np.array_equal(im_base[:fz_y0, :], im_oob[:fz_y0, :])
    assert np.array_equal(im_base[fz_y1:, :], im_oob[fz_y1:, :])
    assert np.array_equal(im_base[:, :fz_x0], im_oob[:, :fz_x0])
    assert np.array_equal(im_base[:, fz_x1:], im_oob[:, fz_x1:])


def test_save_topdown_opencv_fallback_without_pil(tmp_path, monkeypatch):
    """Sin fuentes TrueType / Pillow, el fallback antialiased de OpenCV funciona limpio."""
    clara = _import_clara_safe(monkeypatch)
    monkeypatch.setattr(clara, "_TOPDOWN_FONT_PATHS", (None, None))
    out_cv = tmp_path / "topdown_cv2_fallback.png"
    clara.save_topdown(
        _make_tracks_two_sides(n_per_track=25),
        [{"frame": 1, "court_x": 4.5, "court_y": 9.0}],
        9, 18, 40, out_cv,
        title="Total", metrics=_sample_full_metrics(),
        half_court=False, net_y=0.0,
    )
    img = cv2.imread(str(out_cv))
    assert img is not None
    assert img.shape[1] >= 1100 and img.shape[0] >= 1560


def test_topdown_quality_breakdown_parser_defensive(monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    assert clara._topdown_parse_quality_breakdown(None) == []
    assert clara._topdown_parse_quality_breakdown({}) == []
    rows = clara._topdown_parse_quality_breakdown({
        "tracks": "26/30 (14 de 12)",
        "balon": "17/20 (42.8%)",
        "filtrado": "invalid text",
        "estabilidad": 8,
    })
    assert [r[0] for r in rows] == ["tracks", "balon", "estabilidad"]
    assert rows[0][2] == pytest.approx(26.0)
    assert rows[0][3] == pytest.approx(30.0)
    assert rows[0][4] == "14 de 12"
    assert rows[2][2] == pytest.approx(8.0)
    assert rows[2][3] == pytest.approx(10.0)
