"""Tests de los 4 fixes de calidad detectados en la auditoría del smoke test L4."""
import sys
import types
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _import_clara_safe(monkeypatch):
    if "clara" in sys.modules and not hasattr(sys.modules["clara"], "_compute_pose_stats"):
        monkeypatch.delitem(sys.modules, "clara", raising=False)
    try:
        import clara
        return clara
    except OSError:
        fake_ultra = types.ModuleType("ultralytics")
        fake_ultra.__version__ = "8.4.0-test"
        fake_ultra.YOLO = object
        monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
        monkeypatch.delitem(sys.modules, "clara", raising=False)
        import clara
        return clara


# ── 1. Foreground Occluder Filter ────────────────────────────────────────────

def test_classify_detection_blocks_foreground_occluders_and_keeps_players(monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    H, W = 1080, 1920

    # Track #1 real del smoke test: cabeza/hombros de espectador frente al tripié (y2=1075.7)
    status, _ = clara.classify_detection([740, 880, 985, 1076], H, W)
    assert status == "fg_occluder_edge"

    # Niño truncado en borde inferior (aspecto bajo h/w = 1.0 < 1.35)
    status, _ = clara.classify_detection([400, 955, 510, 1065], H, W)
    assert status == "fg_occluder_edge"

    # Persona caminando frente al lente en medio del cuadro (altura > 55% o ancho > 28%)
    status, _ = clara.classify_detection([600, 120, 850, 760], H, W)  # h=640 (59%)
    assert status == "fg_occluder_oversized"
    status, _ = clara.classify_detection([500, 300, 1080, 700], H, W)  # w=580 (30%)
    assert status == "fg_occluder_oversized"

    # Jugadora normal en cancha (cercana y lejana) -> pasa
    assert clara.classify_detection([820, 480, 885, 670], H, W)[0] == "ok"
    assert clara.classify_detection([1100, 360, 1140, 455], H, W)[0] == "ok"
    # Jugadora de cuerpo entero cerca del borde inferior (angosta y alta normal, h/w=2.4) -> pasa
    assert clara.classify_detection([900, 850, 980, 1042], H, W)[0] == "ok"

    # Con fg_filter=False el filtro se puede desactivar
    assert clara.classify_detection([740, 880, 985, 1076], H, W, fg_filter=False)[0] == "ok"


def test_foreground_occluder_blocked_before_pose_in_clara_run(tmp_path, monkeypatch):
    """Un espectador en borde inferior se rechaza ANTES de armar pose/tracks y nunca entra a tracks."""
    clara = _import_clara_safe(monkeypatch)
    if "ultralytics" not in sys.modules:
        fake_u = types.ModuleType("ultralytics")
        fake_u.__version__ = "8.4.0-test"
        monkeypatch.setitem(sys.modules, "ultralytics", fake_u)

    video = tmp_path / "fg.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1920, 1080))
    for _ in range(10):
        w.write(np.full((1080, 1920, 3), 200, dtype=np.uint8))
    w.release()

    fake_pt = tmp_path / "yolo26x-pose.pt"
    fake_pt.write_bytes(b"weights")
    fake_vb = tmp_path / "VballNet.onnx"
    fake_vb.write_bytes(b"vball")

    class _T:
        def __init__(self, a):
            self._a = np.asarray(a)
        def int(self): return _T(self._a.astype(int))
        def cpu(self): return self
        def tolist(self): return self._a.tolist()
        def numpy(self): return self._a

    class _Boxes:
        # Track 1 = espectador en borde inferior; Track 2 = jugadora válida en cancha
        cls = _T([0, 0])
        xyxy = _T([[740.0, 880.0, 985.0, 1076.0], [900.0, 420.0, 965.0, 610.0]])
        conf = _T([0.95, 0.91])
        id = _T([1, 2])

    class _Keypoints:
        xy = _T([[[860.0, 980.0]] * 17, [[930.0, 460.0]] * 17])
        conf = _T([[0.95] * 17, [0.90] * 17])
        def __len__(self): return 2

    class _FakeYOLO:
        task = "pose"
        def __init__(self, p): self.ckpt_path = str(p)
        def to(self, d): return self
        def track(self, f, **kw): return [types.SimpleNamespace(boxes=_Boxes(), keypoints=_Keypoints())]

    class _FakeVball:
        def __init__(self, model_path, threshold=0.5): pass
        def update(self, frame, idx): return None

    fake_vb_mod = types.ModuleType("ball_vballnet")
    fake_vb_mod.VballNetPredictor = _FakeVball
    monkeypatch.setitem(sys.modules, "ball_vballnet", fake_vb_mod)

    pose_seen_kps = []
    fake_pr = types.ModuleType("pose_utils")
    def _rec_lean(kp, sc, min_score=0.5):
        pose_seen_kps.append(kp[0][1])
        return -15.0
    fake_pr.torso_lean_angle = _rec_lean
    fake_pr.stance_width = lambda kp, sc, min_score=0.5: 35.0
    fake_pr.knee_flexion = lambda kp, sc, side="left", min_score=0.5: 150.0
    fake_pr.draw_pose = lambda frame, kp, sc, **kw: frame
    monkeypatch.setitem(sys.modules, "pose_utils", fake_pr)

    monkeypatch.setattr(clara, "YOLO", _FakeYOLO)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda *a, **kw: None)
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda *a, **kw: "cpu")
    monkeypatch.setattr(clara.device_utils, "free_torch_memory", lambda: None)

    out_dir = tmp_path / "out"
    metrics = clara.run(
        str(video), None, output_dir=str(out_dir), stride=1,
        min_track_samples=3, person_model_path=str(fake_pt),
        ball_detector="vballnet", vballnet_model=str(fake_vb), vballnet_cache=False,
        pose_mode="yolo", allow_uncalibrated=True, annotate=False,
    )

    assert metrics["rejected_detections"].get("fg_occluder_edge", 0) == 10
    assert [t["id"] for t in metrics["tracks"]] == [2]
    # La analítica de pose nunca recibió keypoints del espectador (y=980)
    assert len(pose_seen_kps) == 10
    assert all(y < 700 for y in pose_seen_kps)


# ── 2. Pose Stats & draw_pose Hygiene ────────────────────────────────────────

def test_pose_stats_uses_abs_and_rejects_impossible_lean_spikes(monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    import pose_utils as pr

    def _mk_sample(angle_deg, conf=0.85):
        # Construir hombros sobre caderas con ángulo exacto `angle_deg`
        rad = np.radians(angle_deg)
        hip = np.array([100.0, 200.0])
        sh = hip + np.array([60.0 * np.sin(rad), -60.0 * np.cos(rad)])
        kp = [[0.0, 0.0]] * 17
        kp[5] = [sh[0] - 10, sh[1]]
        kp[6] = [sh[0] + 10, sh[1]]
        kp[11] = [hip[0] - 8, hip[1]]
        kp[12] = [hip[0] + 8, hip[1]]
        kp[13], kp[14] = [92.0, 250.0], [108.0, 250.0]
        kp[15], kp[16] = [88.0, 300.0], [112.0, 300.0]
        return {"pose": {"kp": kp, "sc": [conf] * 17, "avg": conf}}

    # Todos ángulos negativos + picos imposibles (133.8°, -111.9°) + muestra de baja confianza
    samples = [
        _mk_sample(-8.0),
        _mk_sample(-18.0),
        _mk_sample(-25.0),
        _mk_sample(133.8),      # pico imposible -> debe descartarse
        _mk_sample(-111.9),     # pico imposible -> debe descartarse
        _mk_sample(-40.0, conf=0.30),  # baja confianza (<0.5) -> ignorada
    ]
    stats = clara._compute_pose_stats(
        samples, pr.torso_lean_angle, pr.stance_width, pr.knee_flexion
    )
    assert stats is not None
    # Antes: max([-8, -18, -25]) devolvía -8.0 o 133.8; ahora abs() da 25.0 y avg = 17.0
    assert stats["torso_lean_deg_max"] == 25.0
    assert stats["torso_lean_deg_avg"] == 17.0

    # Con >=10 muestras, un solo outlier residual (78°) se atenúa vía p95
    many = [_mk_sample(-15.0) for _ in range(19)] + [_mk_sample(78.0)]
    stats_many = clara._compute_pose_stats(
        many, pr.torso_lean_angle, pr.stance_width, pr.knee_flexion
    )
    assert stats_many["torso_lean_deg_max"] < 30.0


def test_draw_pose_respects_min_score_and_scales_with_bbox_height():
    import pose_utils as pr

    kp = [[100.0, 100.0]] * 17
    kp[5], kp[6] = [90.0, 100.0], [110.0, 100.0]
    kp[11], kp[12] = [92.0, 150.0], [108.0, 150.0]

    # Confianza 0.25 (< 0.40) -> no debe dibujar nada
    blank = np.zeros((240, 240, 3), dtype=np.uint8)
    pr.draw_pose(blank, kp, [0.25] * 17, min_score=0.40, bbox_h=120)
    assert int(blank.sum()) == 0

    # Jugadora chica (70px) dibuja trazos más finos que jugadora grande (280px)
    small_img = np.zeros((240, 240, 3), dtype=np.uint8)
    large_img = np.zeros((240, 240, 3), dtype=np.uint8)
    scores = [0.9] * 17
    pr.draw_pose(small_img, kp, scores, min_score=0.40, bbox_h=70)
    pr.draw_pose(large_img, kp, scores, min_score=0.40, bbox_h=280)
    small_px = int((small_img.sum(axis=2) > 0).sum())
    large_px = int((large_img.sum(axis=2) > 0).sum())
    assert 0 < small_px < large_px


# ── 3. Prevent Merged Rallies (dead ball between points) ─────────────────────

def test_segment_rallies_splits_dead_ball_bounce_between_rallies(monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    fps = 60.0
    W = 1920

    # Rally 1: frames 0..240 (4.0s), balón cruzando rápido la cancha (~500 px/s)
    rally1 = [
        {"frame": f, "img_x": 300.0 + (f % 60) * 10.0, "img_y": 300.0 + 40.0 * np.sin(f / 6.0),
         "court_x": None, "court_y": None, "is_interpolated": False}
        for f in range(0, 241, 2)
    ]
    # Balón muerto entre puntos: frames 245..540 (5.0s) rebotando en el lugar
    # (~70px de recorrido vertical, típico bote pre-saque) + un glitch de 1 frame.
    # Sin el filtro de movimiento, el gap máx es 5 frames (0.08s << 2.0s) y fusionaba todo.
    dead_ball = [
        {"frame": f, "img_x": 1500.0 + 4.0 * np.sin(f / 10.0),
         "img_y": 700.0 + 35.0 * np.sin(f / 8.0),
         "court_x": None, "court_y": None, "is_interpolated": False}
        for f in range(245, 541, 4)
    ]
    dead_ball[len(dead_ball) // 2]["img_x"] = 400.0  # glitch de 1 frame
    # Rally 2: frames 545..785 (4.0s), balón de nuevo en vuelo rápido
    rally2 = [
        {"frame": f, "img_x": 1600.0 - ((f - 545) % 60) * 10.0, "img_y": 280.0 + 45.0 * np.sin(f / 6.0),
         "court_x": None, "court_y": None, "is_interpolated": False}
        for f in range(545, 786, 2)
    ]

    rallies, summary = clara.segment_rallies(
        rally1 + dead_ball + rally2, fps=fps, frame_w=W
    )
    assert summary["n_rallies"] == 2
    assert summary["total_play_s"] <= 9.0
    # Transición acotada por la semiventana active_window_s/2 (0.3s = 18 frames)
    assert rallies[0]["end_frame"] <= 240 + 18
    assert rallies[1]["start_frame"] >= 545 - 18

    # Solo balón muerto (sostenido/botando en sitio) → 0 rallies
    rallies_dead, summary_dead = clara.segment_rallies(dead_ball, fps=fps, frame_w=W)
    assert summary_dead["n_rallies"] == 0
    assert rallies_dead == []


# ── 4. Readable Uncalibrated diagnostic.png ──────────────────────────────────

def test_diagnostic_png_uncalibrated_draws_dark_hud_and_overlays(tmp_path, monkeypatch):
    clara = _import_clara_safe(monkeypatch)

    # Video completamente blanco (simula vigas/ventanas brillantes de gimnasio)
    video = tmp_path / "bright.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
    for _ in range(5):
        w.write(np.full((720, 1280, 3), 255, dtype=np.uint8))
    w.release()

    tracks = {
        2: [{"frame": 0, "bbox": [300, 300, 360, 500]},
            {"frame": 2, "bbox": [320, 300, 380, 500]}],
    }
    balls = [
        {"frame": 0, "img_x": 400.0, "img_y": 200.0, "is_interpolated": False},
        {"frame": 2, "img_x": 520.0, "img_y": 180.0, "is_interpolated": False},
    ]
    out_png = tmp_path / "diagnostic.png"
    clara.save_diagnostic_frame(
        str(video), {}, {"fg_occluder_edge": 120}, out_png,
        H=None, ppm=None, roi_poly=None,
        filtered_tracks=tracks, ball_detections=balls, calibrated=False,
    )
    assert out_png.exists()
    img = cv2.imread(str(out_png))
    # El HUD superior izquierdo debe oscurecer significativamente el fondo blanco (255 -> <160)
    hud_patch = img[20:90, 20:260]
    assert float(hud_patch.mean()) < 160.0
    # El balón en (400, 200) debe estar dibujado (no blanco puro)
    assert tuple(int(v) for v in img[200, 400]) != (255, 255, 255)
    # El pie del track #2 en (~340, 500) debe estar dibujado
    assert tuple(int(v) for v in img[500, 340]) != (255, 255, 255)
