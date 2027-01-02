"""Pruebas de regresión de Fase 2: rendimiento/calidad de balón, fugas de memoria,
topdowns claros y persistencia visual de cajas de jugadoras."""
from __future__ import annotations

import gc
import math
import queue
import sys
import threading
import time
import types
import weakref
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import ball_tracker  # noqa: E402
import ball_trajectory  # noqa: E402
import ball_trajectory_physics as btp  # noqa: E402
import ball_vballnet as vb  # noqa: E402
import detections_adapter as da  # noqa: E402
import identity_switch  # noqa: E402
import jersey_id  # noqa: E402
import tracking_continuity as tc  # noqa: E402


def _import_clara_safe(monkeypatch):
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


# ═══════════════════════════════════════════════════════════════════════════════
#  1. Ball physics gate: velocidad, inmunidad multi-outlier y preservación de toques
# ═══════════════════════════════════════════════════════════════════════════════

def test_gate_v4c_points_speed_and_multi_outlier_immunity():
    rng = np.random.default_rng(42)
    n = 18_000
    frames = list(range(n))
    pts = []
    # Trayectoria sintética realista de vuelos parabólicos cada 45 frames
    for f in frames:
        loc = f % 45
        x = 300.0 + 18.0 * loc if (f // 45) % 2 == 0 else 1110.0 - 18.0 * loc
        y = 700.0 - 24.0 * loc + 0.55 * loc * loc
        pts.append((float(x + rng.normal(0.0, 1.2)), float(y + rng.normal(0.0, 1.2))))

    # Inyectar 2 outliers contiguos en una vecindad pequeña
    outlier_idx = {200, 201, 500, 1000, 1002}
    for oi in outlier_idx:
        pts[oi] = (pts[oi][0] + 450.0, pts[oi][1] - 320.0)

    t0 = time.perf_counter()
    detours = []
    keep = btp.gate_v4c_points(pts, frames, fps=60.0, stride=1, frame_width=1920, detours=detours)
    elapsed = time.perf_counter() - t0

    assert len(keep) == n
    assert elapsed < 3.5, f"gate_v4c_points demasiado lento: {elapsed:.2f}s"
    for oi in outlier_idx:
        assert not bool(keep[oi]), f"Outlier en {oi} no descartado"
    # Cobertura de puntos limpios muy alta (>96%)
    clean_kept = sum(1 for i, k in enumerate(keep) if k and i not in outlier_idx)
    assert clean_kept / (n - len(outlier_idx)) > 0.96


def test_gate_v4c_m4_tiebreak_does_not_keep_single_outlier():
    # Exactamente 4 puntos en ventana: 3 colineales + 1 outlier grande en el extremo
    pts = [(100.0, 500.0), (120.0, 480.0), (140.0, 460.0), (700.0, 90.0)]
    frames = [0, 1, 2, 3]
    keep = btp.gate_v4c_points(pts, frames, fps=60.0, stride=1, frame_width=1920)
    assert not bool(keep[3])
    assert bool(keep[0]) and bool(keep[1]) and bool(keep[2])


# ═══════════════════════════════════════════════════════════════════════════════
#  2. Ball tracker: suavizado sin lag, preservación de contacto y puente parabólico
# ═══════════════════════════════════════════════════════════════════════════════

def test_filter_ball_bounded_parabolic_reduces_rmse_preserves_contact_and_bridges_gap():
    rng = np.random.default_rng(7)
    fps = 60.0
    width = 1920
    # Dos arcos parabólicos con rebote agudo en f=30 y un hueco de 6 frames en f=12..17
    truth = {}
    dets = []
    for f in range(61):
        if f <= 30:
            x = 250.0 + 18.0 * f
            y = 400.0 - 16.0 * f + 0.65 * (f * f)
        else:
            u = f - 30
            x = 250.0 + 18.0 * 30 - 16.0 * u
            y = (400.0 - 16.0 * 30 + 0.65 * 900) - 22.0 * u + 0.65 * (u * u)
        truth[f] = (x, y)
        if 12 <= f <= 17:
            continue
        nx = x + float(rng.normal(0.0, 2.2))
        ny = y + float(rng.normal(0.0, 2.2))
        dets.append({"frame": f, "img_x": nx, "img_y": ny, "conf": 0.85})

    raw_errs = [math.hypot(d["img_x"] - truth[d["frame"]][0], d["img_y"] - truth[d["frame"]][1]) for d in dets]
    raw_rmse = math.sqrt(sum(e * e for e in raw_errs) / len(raw_errs))

    out = ball_tracker.filter_ball_detections(dets, fps=fps, frame_width=width)
    by_f = {p["frame"]: p for p in out}

    # Debe puentear los 6 frames faltantes (<= 0.15s = 9f)
    for gf in range(12, 18):
        assert gf in by_f
        assert by_f[gf]["is_interpolated"] is True
        err_g = math.hypot(by_f[gf]["img_x"] - truth[gf][0], by_f[gf]["img_y"] - truth[gf][1])
        assert err_g < 8.0, f"Error de puente parabólico excesivo en f={gf}: {err_g:.2f}px"

    # Suavizado en puntos reales debe mejorar RMSE respecto al ruido crudo
    real_errs = [
        math.hypot(by_f[d["frame"]]["img_x"] - truth[d["frame"]][0],
                   by_f[d["frame"]]["img_y"] - truth[d["frame"]][1])
        for d in dets
    ]
    filt_rmse = math.sqrt(sum(e * e for e in real_errs) / len(real_errs))
    assert filt_rmse < raw_rmse

    # Contacto agudo en f=30 no debe aplastarse
    contact_err = math.hypot(by_f[30]["img_x"] - truth[30][0], by_f[30]["img_y"] - truth[30][1])
    assert contact_err < 5.0


# ═══════════════════════════════════════════════════════════════════════════════
#  3. Ball trajectory: rallies largos (>6 vuelos), perspectiva x(t) y H dinámica
# ═══════════════════════════════════════════════════════════════════════════════

def test_reconstruct_trajectory_long_12_flight_rally_no_depth6_truncation():
    # 12 vuelos seguidos con inversiones de dirección en x (antes depth=6 truncaba >6 vuelos)
    pts = []
    x = 200.0
    for k in range(12):
        vx = 14.0 if (k % 2 == 0) else -14.0
        f0 = k * 14
        for j in range(14):
            f = f0 + j
            if j in (5, 6):
                continue  # hueco corto para verificar interpolación en todos los vuelos
            xi = x + vx * j
            yi = 500.0 - 14.0 * j + 1.0 * j * j
            pts.append({"frame": f, "img_x": xi, "img_y": yi, "court_x": xi, "court_y": yi, "conf": 0.9})
        x = x + vx * 13

    dense, summ = ball_trajectory.reconstruct_trajectory(
        pts, fps=60.0, H=np.eye(3), ppm=1.0, frame_w=1920, max_gap_s=0.6
    )
    assert summ["flights"] >= 10
    assert summ["interpolated"] >= 18
    # Incluso en el vuelo 11 (el penúltimo) debe haberse interpolado
    frames_out = {p["frame"] for p in dense}
    assert (10 * 14 + 5) in frames_out


def test_reconstruct_trajectory_dynamic_H_for_frame_and_monotonic_quad_x():
    # Saque con aceleración monotónica por perspectiva en x(t) y homografía dependiente de frame
    pts = []
    for f in range(0, 24):
        if f in (8, 9, 10):
            continue
        u = f / 23.0
        x = 200.0 + 300.0 * u + 80.0 * u * u  # vx(0)=300, vx(1)=460 -> monotónico
        y = 400.0 - 200.0 * u + 220.0 * u * u
        pts.append({"frame": f, "img_x": x, "img_y": y, "court_x": x / 40.0, "court_y": y / 40.0, "conf": 0.9})

    H_a = np.eye(3, dtype=np.float64)
    H_b = np.array([[1.0, 0.0, 40.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dense, summ = ball_trajectory.reconstruct_trajectory(
        pts, fps=60.0, H=H_a, ppm=40.0, frame_w=1920,
        H_for_frame=lambda f: H_a if f < 10 else H_b,
    )
    assert summ["flights"] == 1
    by_f = {p["frame"]: p for p in dense}
    assert 9 in by_f and 10 in by_f
    # f=9 usa H_a (shift 0), f=10 usa H_b (shift +1.0 m en court_x)
    assert by_f[10]["court_x"] - by_f[9]["court_x"] > 0.9


# ═══════════════════════════════════════════════════════════════════════════════
#  4. Pausas Nivel 2, filtro activo de balón y stitch_tracks determinista
# ═══════════════════════════════════════════════════════════════════════════════

def test_ball_pauses_tier2_localized_bounces_and_active_filter_parity(monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    fps = 60.0
    W = 1920
    # Rally 1 (f=0..90, rápido) -> pausa Nivel 2 con bote lento en mano (f=95..185, 1.5s, span ~60px)
    # -> Rally 2 (f=190..280, rápido)
    pts = []
    for f in range(0, 90, 2):
        pts.append({"frame": f, "img_x": 200.0 + 12.0 * f, "img_y": 500.0 - 4.0 * (f % 20), "court_x": 3.0, "court_y": 5.0})
    for f in range(95, 185, 3):
        # Bote suave/sostenido en zona de saque (span_x=20px, span_y=55px)
        dy = 25.0 * math.sin(f * 0.25)
        pts.append({"frame": f, "img_x": 1500.0 + (f % 6) * 2.0, "img_y": 720.0 + dy, "court_x": 7.5, "court_y": 17.5})
    for f in range(190, 280, 2):
        pts.append({"frame": f, "img_x": 1500.0 - 12.0 * (f - 190), "img_y": 480.0 - 3.0 * ((f - 190) % 20), "court_x": 4.0, "court_y": 9.0})

    pauses = clara._ball_pauses(pts, fps, W)
    assert len(pauses) == 1
    assert pauses[0][0] <= 115 and pauses[0][1] >= 170

    # Verificar que _filter_active_ball_points conserva los puntos rápidos y descarta el tramo lento
    active = clara._filter_active_ball_points(pts, fps, W)
    active_frames = {p["frame"] for p in active}
    assert 40 in active_frames and 230 in active_frames
    assert sum(1 for f in active_frames if 110 <= f <= 170) == 0


def test_stitch_tracks_bisect_matches_expected_merges(monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    # 3 fragmentos consecutivos de una misma jugadora + 1 jugadora separada
    raw = {
        1: [{"frame": f, "court_x": 2.0, "court_y": 3.0, "bbox": [100, 100, 140, 220]} for f in range(0, 30)],
        2: [{"frame": f, "court_x": 2.2, "court_y": 3.1, "bbox": [105, 100, 145, 220]} for f in range(45, 75)],
        3: [{"frame": f, "court_x": 2.3, "court_y": 3.2, "bbox": [108, 100, 148, 220]} for f in range(90, 120)],
        4: [{"frame": f, "court_x": 7.5, "court_y": 14.0, "bbox": [600, 200, 650, 340]} for f in range(0, 120)],
    }
    aliases = {}
    stitched = clara.stitch_tracks(raw, fps=60.0, max_gap_s=2.0, max_jump_m=4.0, aliases=aliases, net_y=9.0)
    assert len(stitched) == 2
    assert len(stitched[1]) == 90
    assert aliases.get(2) == 1 and aliases.get(3) == 1


# ═══════════════════════════════════════════════════════════════════════════════
#  5. Fugas de memoria, liberación de recursos y compatibilidad pose compacta
# ═══════════════════════════════════════════════════════════════════════════════

def test_resource_close_releases_heavy_buffers_and_prevents_leaks(monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    import radio_embedder
    import team_classifier
    import vit_processor
    import yolo_pipeline

    # A) _VballNetTrtSession.close() libera contexto/engine y tensores
    class _Obj:
        pass

    sess = vb._VballNetTrtSession.__new__(vb._VballNetTrtSession)
    ctx_obj, eng_obj, gpu_obj = _Obj(), _Obj(), _Obj()
    ref_ctx, ref_eng, ref_gpu = weakref.ref(ctx_obj), weakref.ref(eng_obj), weakref.ref(gpu_obj)
    sess._stream = types.SimpleNamespace(synchronize=lambda: None)
    sess._context = ctx_obj
    sess._engine = eng_obj
    sess._in_gpu = gpu_obj
    sess._out_gpu = _Obj()
    sess._in_pin = _Obj()
    sess._out_pin = _Obj()
    del ctx_obj, eng_obj, gpu_obj
    sess.close()
    gc.collect()
    assert ref_ctx() is None and ref_eng() is None and ref_gpu() is None

    # B) CudaBatchedYoloPoseAdapter.close() libera backend/buffers
    adp = yolo_pipeline.CudaBatchedYoloPoseAdapter.__new__(yolo_pipeline.CudaBatchedYoloPoseAdapter)
    big_buf = _Obj()
    ref_buf = weakref.ref(big_buf)
    adp._prep_pool = None
    adp._stream = None
    adp._trt_fast = big_buf
    adp._upload_slots = [big_buf]
    adp._free_slots = [0]
    adp._upload = big_buf
    adp._upload_np = None
    adp._bgr_gpu = big_buf
    adp._input_gpu = big_buf
    adp._out_pin = big_buf
    adp.tracker = _Obj()
    adp.predictor = _Obj()
    adp.backend = _Obj()
    del big_buf
    adp.close()
    gc.collect()
    assert ref_buf() is None

    # C) RadioEmbedder / ViTEmbedder / SiglipEmbedder .close() sueltan modelos
    for cls in (radio_embedder.RadioEmbedder, vit_processor.ViTEmbedder, team_classifier.SiglipEmbedder):
        inst = cls.__new__(cls)
        m = _Obj()
        ref_m = weakref.ref(m)
        inst.model = m
        inst.processor = _Obj()
        inst._pool = None
        del m
        inst.close()
        gc.collect()
        assert ref_m() is None

    # D) AsyncFrameReader.stop() drena cola de cuadros pendientes
    reader = clara.AsyncFrameReader.__new__(clara.AsyncFrameReader)
    reader.q = queue.Queue(maxsize=4)
    reader.q.put((0, np.zeros((8, 8, 3), dtype=np.uint8)))
    reader.q.put((1, np.zeros((8, 8, 3), dtype=np.uint8)))
    reader.stopped = threading.Event()
    reader.thread = threading.Thread(target=lambda: None)
    reader.thread.start()
    reader.cap = types.SimpleNamespace(release=lambda: None)
    reader.stop()
    assert reader.q.empty()
    assert reader.cap is None


def test_detect_balls_with_metadata_closes_predictor_on_exception(monkeypatch, tmp_path):
    closed = {"flag": False}

    class _ExplodingPredictor:
        def __init__(self, *a, **kw):
            self.session = None
            self.input_name = "clip"
            self.model_info = {}
            self.trt_active = False

        def update_many(self, *a, **kw):
            raise RuntimeError("boom_test")

        def update(self, *a, **kw):
            raise RuntimeError("boom_test")

        def close(self):
            closed["flag"] = True

    vid = tmp_path / "tiny.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 64))
    for _ in range(3):
        w.write(np.zeros((64, 64, 3), dtype=np.uint8))
    w.release()

    fake_onnx = tmp_path / "fake.onnx"
    fake_onnx.write_bytes(b"onnx-stub")
    monkeypatch.setattr(vb, "VballNetPredictor", _ExplodingPredictor)
    with pytest.raises(RuntimeError, match="boom_test"):
        vb.detect_balls_with_metadata(str(vid), model_path=str(fake_onnx), verbose=False)
    assert closed["flag"] is True


def test_compact_numpy_pose_entry_compatibility(monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    kp = np.full((1, 17, 2), 120.25, dtype=np.float32)
    kp[0, 5] = [100.0, 80.0]
    kp[0, 6] = [140.0, 80.0]
    kp[0, 11] = [105.0, 150.0]
    kp[0, 12] = [135.0, 150.0]
    sc = np.full((1, 17), 0.9, dtype=np.float32)

    entry = clara._build_yolo_pose_entry(kp, sc, 0, compact=True)
    assert isinstance(entry["kp"], np.ndarray) and entry["kp"].dtype == np.float32
    assert isinstance(entry["sc"], np.ndarray) and entry["sc"].dtype == np.float32

    # Serialización compacta a listas JSON-safe sin mutar el dict original
    comp = clara._compact_raw_sample({"frame": 5, "bbox": [90, 50, 150, 210], "pose": entry})
    assert isinstance(comp["pose"]["kp"], list)
    assert isinstance(entry["kp"], np.ndarray)

    # Módulos consumidores de pose con arrays numpy (sin ValueError de truthiness)
    bonus = jersey_id._back_view_orientation_bonus({"pose": entry})
    assert isinstance(bonus, float)
    center = identity_switch.torso_center({"pose": entry, "bbox": [90, 50, 150, 210]})
    assert center is not None and len(center) == 2


# ═══════════════════════════════════════════════════════════════════════════════
#  6. Persistencia visual de cuadros de jugadoras y legibilidad de topdowns
# ═══════════════════════════════════════════════════════════════════════════════

def test_observed_box_smoothing_reduces_jitter_without_mutating_inputs():
    samples = []
    for f in range(0, 11):
        jit = 4.0 if (f % 2 == 0) else -4.0
        samples.append({
            "frame": f, "_fragment": 1,
            "bbox": [400.0 + jit, 300.0, 460.0 + jit, 450.0],
        })
    orig_x5 = samples[5]["bbox"][0]
    smoothed = dict(da._smooth_observed_boxes(samples))
    # En f=5 el valor crudo era 396.0 y sus vecinos 404.0 -> suavizado ~399.5
    assert abs(smoothed[5][0] - 400.0) < 2.0
    # Nunca muta el input original ni inventa frames extra
    assert samples[5]["bbox"][0] == orig_x5
    assert sorted(smoothed) == list(range(11))


def test_visual_gaps_persists_short_verified_intervals_and_respects_camera_cuts():
    a = {"frame": 0, "_fragment": 1, "bbox": [10, 0, 50, 100]}
    b = {"frame": 20, "_fragment": 1, "bbox": [15, 0, 55, 100]}  # 19 frames = 0.317s <= 0.35s
    c = {"frame": 4, "_fragment": 2, "bbox": [12, 0, 52, 100]}
    # Rellena hueco breve verificado del mismo fragmento (<=0.35s)
    assert len(list(tc.visual_gaps([a, b], 60.0))) == 19
    # Nunca cruza cortes de cámara ni fragmentos distintos
    assert list(tc.visual_gaps([a, b], 60.0, camera_cuts=[10])) == []
    assert list(tc.visual_gaps([a, c], 60.0)) == []


def test_topdown_humanize_quality_row_plain_spanish(monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    lbl, det = clara._topdown_humanize_quality_row(
        "estabilidad", "Estabilidad", "persist 0.62, consol 0.44"
    )
    assert lbl == "Estabilidad ID"
    assert "62%" in det and "44%" in det

    lbl2, det2 = clara._topdown_humanize_quality_row(
        "filtrado", "Filtrado", "rechazos: 4800, ruido: 1200, escena: 3600"
    )
    assert lbl2 == "Limpieza"
    assert "4800" in det2
