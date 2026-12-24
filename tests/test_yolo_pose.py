"""Tests unitarios e integración para --pose yolo (single-pass YOLO-pose COCO-17)."""
import hashlib
import io
import json
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lucia_pipeline  # noqa: E402


def _import_clara_safe(monkeypatch):
    if "clara" in sys.modules and not hasattr(sys.modules["clara"], "_extract_frame_yolo_keypoints"):
        monkeypatch.delitem(sys.modules, "clara", raising=False)
    try:
        import clara
        return clara
    except OSError:
        fake_ultra = types.ModuleType("ultralytics")
        fake_ultra.__version__ = "8.4.248-test"
        fake_ultra.YOLO = object
        monkeypatch.setitem(sys.modules, "ultralytics", fake_ultra)
        monkeypatch.delitem(sys.modules, "clara", raising=False)
        import clara
        return clara


def _make_coco17_skeleton(cx, hip_y, lean_deg, stance_px):
    """Construye 17 keypoints COCO en píxeles con ángulo de torso y ancho de tobillos exactos."""
    rad = np.radians(lean_deg)
    hip = np.array([float(cx), float(hip_y)], dtype=np.float32)
    sh = hip + np.array([60.0 * np.sin(rad), -60.0 * np.cos(rad)], dtype=np.float32)
    kp = np.zeros((17, 2), dtype=np.float32)
    # Cabeza / cara
    kp[0] = [sh[0], sh[1] - 20.0]
    kp[1] = [sh[0] - 4.0, sh[1] - 24.0]
    kp[2] = [sh[0] + 4.0, sh[1] - 24.0]
    kp[3] = [sh[0] - 8.0, sh[1] - 20.0]
    kp[4] = [sh[0] + 8.0, sh[1] - 20.0]
    # Hombros, codos, muñecas
    kp[5] = [sh[0] - 12.0, sh[1]]
    kp[6] = [sh[0] + 12.0, sh[1]]
    kp[7] = [sh[0] - 18.0, sh[1] + 25.0]
    kp[8] = [sh[0] + 18.0, sh[1] + 25.0]
    kp[9] = [sh[0] - 20.0, sh[1] + 45.0]
    kp[10] = [sh[0] + 20.0, sh[1] + 45.0]
    # Caderas, rodillas, tobillos
    kp[11] = [hip[0] - 10.0, hip[1]]
    kp[12] = [hip[0] + 10.0, hip[1]]
    kp[13] = [hip[0] - stance_px * 0.4, hip[1] + 45.0]
    kp[14] = [hip[0] + stance_px * 0.4, hip[1] + 45.0]
    kp[15] = [hip[0] - stance_px / 2.0, hip[1] + 90.0]
    kp[16] = [hip[0] + stance_px / 2.0, hip[1] + 90.0]
    return kp


def _make_calibrated_rect_cal(path: Path, frame_w=1920, frame_h=1080):
    """Genera un cal.json válido cuya homografía proyecta [300..1500]x[200..800] -> [0..9]x[0..18]m."""
    ppm = 40.0
    court_w, court_h = 9.0, 18.0
    pixel_corners = [
        [300.0, 200.0],
        [1500.0, 200.0],
        [1500.0, 800.0],
        [300.0, 800.0],
    ]
    dst_corners = [
        [0.0, 0.0],
        [court_w * ppm, 0.0],
        [court_w * ppm, court_h * ppm],
        [0.0, court_h * ppm],
    ]
    H, _ = cv2.findHomography(
        np.array(pixel_corners, dtype=np.float64),
        np.array(dst_corners, dtype=np.float64),
        0,
    )
    cal = {
        "homography_matrix": H.tolist(),
        "court_size_m": [court_w, court_h],
        "pixels_per_meter": ppm,
        "half_court": False,
        "net_y": 9.0,
        "pixel_corners": pixel_corners,
    }
    path.write_text(json.dumps(cal), encoding="utf-8")
    return cal


class _CountingTensor:
    """Stub de torch.Tensor que cuenta cuántas veces se llama .cpu() / .numpy()."""

    def __init__(self, arr, counters=None):
        self._a = np.asarray(arr)
        self._counters = counters if counters is not None else {"cpu": 0, "numpy": 0}

    def int(self):
        return _CountingTensor(self._a.astype(np.int64), self._counters)

    def detach(self):
        return self

    def cpu(self):
        self._counters["cpu"] += 1
        return self

    def numpy(self):
        self._counters["numpy"] += 1
        return self._a

    def tolist(self):
        return self._a.tolist()

    def __len__(self):
        return len(self._a)


class _FakeKeypoints:
    def __init__(self, xy, conf=None, xy_counters=None, conf_counters=None):
        self._n = 0 if xy is None else len(xy)
        self.xy = None if xy is None else _CountingTensor(xy, xy_counters)
        self.conf = None if conf is None else _CountingTensor(conf, conf_counters)

    def __len__(self):
        return self._n


# ── 1. CLI, model auto-defaulting, validation & ball-detector guard ──────────

def test_cli_accepts_pose_yolo_and_person_model_default_is_none(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    parser = lucia_pipeline._build_argparser()

    args = parser.parse_args([
        str(video),
        "--mode", "scouting",
        "--pose", "yolo",
        "--ball-detector", "vballnet",
        "--vballnet-model", "VballNet.onnx",
    ])
    assert args.pose == "yolo"
    assert args.person_model is None

    # --pose rtmlib / rtmpose y --pose-mode fueron retirados del CLI
    for bad_args in (
        [str(video), "--mode", "scouting", "--pose", "rtmlib"],
        [str(video), "--mode", "scouting", "--pose", "rtmpose"],
        [str(video), "--mode", "scouting", "--pose-mode", "balanced"],
        [str(video), "--pose", "invalid_backend"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad_args)


def test_resolve_person_model_and_pose_task_validation(tmp_path, monkeypatch):
    clara = _import_clara_safe(monkeypatch)

    # Sin override y sin env: --pose yolo -> yolo26x-pose.pt; none -> yolo26m.pt
    assert clara._resolve_person_model(None, "yolo", env={}, root_dir=tmp_path) == "yolo26x-pose.pt"
    assert clara._resolve_person_model(None, "none", env={}, root_dir=tmp_path) == "yolo26m.pt"

    # Si CLARA_YOLO_MODEL es un detector no-pose, --pose yolo igual auto-defaultea a yolo26x-pose.pt
    assert clara._resolve_person_model(
        None, "yolo", env={"CLARA_YOLO_MODEL": "yolo26x.pt"}, root_dir=tmp_path
    ) == "yolo26x-pose.pt"
    # Si CLARA_YOLO_MODEL ya es un modelo *-pose.pt, se respeta
    assert clara._resolve_person_model(
        None, "yolo", env={"CLARA_YOLO_MODEL": "yolo26m-pose.pt"}, root_dir=tmp_path
    ) == "yolo26m-pose.pt"

    # Peso pre-horneado en raíz del contenedor (/app/yolo26x-pose.pt) se resuelve directo
    baked = tmp_path / "yolo26x-pose.pt"
    baked.write_bytes(b"baked-pose-weights")
    assert clara._resolve_person_model(None, "yolo", env={}, root_dir=tmp_path) == str(baked)

    # Override explícito siempre se preserva para validación posterior
    assert clara._resolve_person_model("yolo26x.pt", "yolo", env={}, root_dir=tmp_path) == "yolo26x.pt"

    # _validate_yolo_pose_model: task='pose' pasa (incluso con nombre custom best.pt)
    clara._validate_yolo_pose_model(
        types.SimpleNamespace(task="pose", ckpt_path="best.pt"), "best.pt"
    )
    # task='detect' falla aunque el archivo se llame *-pose.pt
    with pytest.raises(ValueError, match="task='pose'"):
        clara._validate_yolo_pose_model(
            types.SimpleNamespace(task="detect", ckpt_path="fake-pose.pt"), "fake-pose.pt"
        )
    # task=None con nombre *-pose.pt pasa; sin -pose falla
    clara._validate_yolo_pose_model(
        types.SimpleNamespace(ckpt_path="yolo26x-pose.pt"), "yolo26x-pose.pt"
    )
    with pytest.raises(ValueError, match="YOLO-pose"):
        clara._validate_yolo_pose_model(
            types.SimpleNamespace(ckpt_path="yolo26x.pt"), "yolo26x.pt"
        )


def test_pose_yolo_ball_detector_yolo_guard_in_clara_and_lucia(tmp_path, monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake")

    # clara.run: --pose yolo + --ball-detector yolo sin --ball-model -> ValueError claro
    with pytest.raises(ValueError, match=r"--ball-detector vballnet.*--ball-model"):
        clara.run(
            str(video), None, output_dir=str(tmp_path / "o1"),
            pose_mode="yolo", ball_detector="yolo", ball_model_path=None,
            allow_uncalibrated=True,
        )

    # lucia_pipeline.ingest_match: falla rápido ANTES de pre-procesar el video
    monkeypatch.setattr(
        lucia_pipeline, "prepare_for_clara",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No debe pre-procesar si el guard falla")),
    )
    with pytest.raises(ValueError, match=r"--ball-detector vballnet.*--ball-model"):
        lucia_pipeline.ingest_match(
            video_path=video, calibration_path=None, output_dir=str(tmp_path / "o2"),
            pose_mode="yolo", ball_detector="yolo", ball_model_path=None,
            mode="scouting",
        )


def test_pose_yolo_rejects_non_pose_person_model_fail_fast(tmp_path, monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    video = tmp_path / "mini.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 360))
    for _ in range(3):
        writer.write(np.zeros((360, 640, 3), dtype=np.uint8))
    writer.release()

    vball_onnx = tmp_path / "VballNet.onnx"
    vball_onnx.write_bytes(b"onnx")
    det_pt = tmp_path / "yolo26x.pt"
    det_pt.write_bytes(b"detect-only")

    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CUDA")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")

    # 1. Archivo inexistente sin "-pose": falla ANTES de invocar YOLO(...) (sin descarga)
    yolo_called = []
    monkeypatch.setattr(clara, "YOLO", lambda w: yolo_called.append(w))
    with pytest.raises(ValueError, match="YOLO-pose"):
        clara.run(
            str(video), None, output_dir=str(tmp_path / "o_missing"),
            person_model_path="yolo26x.pt",
            ball_detector="vballnet", vballnet_model=str(vball_onnx),
            pose_mode="yolo", allow_uncalibrated=True,
        )
    assert yolo_called == []

    # 2. Archivo existente en disco cuyo modelo cargado tiene task='detect': falla tras carga
    class _DetectOnlyYOLO:
        task = "detect"
        def __init__(self, p):
            self.ckpt_path = str(p)

    monkeypatch.setattr(clara, "YOLO", _DetectOnlyYOLO)
    with pytest.raises(ValueError, match="task='pose'"):
        clara.run(
            str(video), None, output_dir=str(tmp_path / "o_det"),
            person_model_path=str(det_pt),
            ball_detector="vballnet", vballnet_model=str(vball_onnx),
            pose_mode="yolo", allow_uncalibrated=True,
        )


# ── 2. Unit tests: keypoint extraction, edge cases & single tensor conversion ─

def test_extract_yolo_keypoints_edge_cases_and_single_cpu_numpy_conversion(monkeypatch):
    clara = _import_clara_safe(monkeypatch)

    # r.keypoints is None
    assert clara._extract_frame_yolo_keypoints(types.SimpleNamespace(keypoints=None)) == (None, None)
    assert clara._extract_frame_yolo_keypoints(types.SimpleNamespace()) == (None, None)

    # len(r.keypoints) == 0
    empty_kp = _FakeKeypoints(np.zeros((0, 17, 2), dtype=np.float32), np.zeros((0, 17), dtype=np.float32))
    assert clara._extract_frame_yolo_keypoints(types.SimpleNamespace(keypoints=empty_kp)) == (None, None)

    # xy con 0 keypoints: shape (1, 0, 2)
    zero_k = _FakeKeypoints(np.zeros((1, 0, 2), dtype=np.float32))
    assert clara._extract_frame_yolo_keypoints(types.SimpleNamespace(keypoints=zero_k)) == (None, None)

    # Conversión .cpu().numpy() UNA sola vez por frame para N=5 detecciones
    xy_cnt = {"cpu": 0, "numpy": 0}
    cf_cnt = {"cpu": 0, "numpy": 0}
    xy_arr = np.ones((5, 17, 2), dtype=np.float32) * 120.0
    cf_arr = np.full((5, 17), 0.85, dtype=np.float32)
    cf_arr[2, :] = 0.15  # índice 2 por debajo del umbral 0.3
    kpts_obj = _FakeKeypoints(xy_arr, cf_arr, xy_counters=xy_cnt, conf_counters=cf_cnt)
    kp_xy, kp_conf = clara._extract_frame_yolo_keypoints(types.SimpleNamespace(keypoints=kpts_obj))

    assert xy_cnt == {"cpu": 1, "numpy": 1}
    assert cf_cnt == {"cpu": 1, "numpy": 1}

    for idx in range(5):
        entry = clara._build_yolo_pose_entry(kp_xy, kp_conf, idx)
        if idx == 2:
            assert entry is None  # avg_sc = 0.15 < 0.3
        else:
            assert set(entry.keys()) == {"kp", "sc", "avg"}
            assert len(entry["kp"]) == 17 and len(entry["sc"]) == 17
            assert entry["avg"] == pytest.approx(0.85, abs=1e-5)

    # No se hicieron más conversiones durante las 5 lecturas
    assert xy_cnt == {"cpu": 1, "numpy": 1}
    assert cf_cnt == {"cpu": 1, "numpy": 1}

    # Índice fuera de rango -> None sin IndexError
    assert clara._build_yolo_pose_entry(kp_xy, kp_conf, 99) is None
    assert clara._build_yolo_pose_entry(kp_xy, kp_conf, -1) is None

    # r.keypoints.conf is None -> fallback por coordenadas xy no-cero
    kps_half_vis = np.zeros((2, 17, 2), dtype=np.float32)
    kps_half_vis[0, :10] = [300.0, 400.0]  # 10/17 = 0.588 >= 0.3 -> válido
    kps_half_vis[1, :3] = [300.0, 400.0]   # 3/17  = 0.176 < 0.3  -> descartado
    kp_xy_nc, kp_conf_nc = clara._extract_frame_yolo_keypoints(
        types.SimpleNamespace(keypoints=_FakeKeypoints(kps_half_vis, conf=None))
    )
    assert kp_conf_nc is None
    e0 = clara._build_yolo_pose_entry(kp_xy_nc, kp_conf_nc, 0)
    assert e0 is not None
    assert e0["sc"][:10] == [1.0] * 10 and e0["sc"][10:] == [0.0] * 7
    assert e0["avg"] == pytest.approx(10.0 / 17.0, abs=1e-5)
    assert clara._build_yolo_pose_entry(kp_xy_nc, kp_conf_nc, 1) is None


# ── 3. End-to-end integration: index alignment, no rtmlib, FP16 quantize=16,
#    pose_stats, pose_sample.png, topdown.png, scouting_data.json & provenance ─

def test_pose_yolo_end_to_end_index_alignment_schema_analytics_and_provenance(tmp_path, monkeypatch):
    clara = _import_clara_safe(monkeypatch)

    # Bloquear el paquete rtmlib para demostrar que --pose yolo tiene CERO
    # dependencia de rtmlib / sesión ORT extra, incluso al calcular pose_stats
    # y dibujar pose_sample.png vía pose_utils.
    monkeypatch.setitem(sys.modules, "rtmlib", None)

    # Video sintético 1920x1080 (6 frames) + cal.json calibrado
    video = tmp_path / "match.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (1920, 1080))
    for _ in range(6):
        writer.write(np.full((1080, 1920, 3), 24, dtype=np.uint8))
    writer.release()

    cal_path = tmp_path / "cal.json"
    _make_calibrated_rect_cal(cal_path)

    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"fake-yolo26x-pose-weights")
    vball_onnx = tmp_path / "VballNet.onnx"
    vball_onnx.write_bytes(b"fake-vballnet-onnx")

    # 7 detecciones crudas por frame en r.boxes (índices 0..6):
    #   i=0: baja conf (0.20 < 0.40)                       -> RECHAZADA (conf)
    #   i=1: tid=None                                      -> RECHAZADA (sin track id)
    #   i=2: oclusor borde inferior [740, 880, 985, 1076]  -> RECHAZADA (fg_occluder_edge)
    #   i=3: espectador fuera del ROI [2, 20, 22, 100]     -> RECHAZADA (fg_outside_roi)
    #   i=4: jugadora válida #40 (lean=10°, stance=30px)   -> ACEPTADA (debe recibir kp[4])
    #   i=5: transeúnte gigante [600, 100, 860, 760]       -> RECHAZADA (fg_occluder_oversized)
    #   i=6: jugadora válida #50 (lean=28°, stance=70px)   -> ACEPTADA (debe recibir kp[6])
    kp_decoy_0 = _make_coco17_skeleton(100.0, 300.0, lean_deg=55.0, stance_px=110.0)
    kp_decoy_1 = _make_coco17_skeleton(200.0, 300.0, lean_deg=60.0, stance_px=120.0)
    kp_decoy_2 = _make_coco17_skeleton(850.0, 920.0, lean_deg=65.0, stance_px=130.0)
    kp_decoy_3 = _make_coco17_skeleton(45.0, 380.0, lean_deg=70.0, stance_px=140.0)
    kp_player_40 = _make_coco17_skeleton(650.0, 450.0, lean_deg=10.0, stance_px=30.0)
    kp_decoy_5 = _make_coco17_skeleton(730.0, 400.0, lean_deg=75.0, stance_px=150.0)
    kp_player_50 = _make_coco17_skeleton(1150.0, 620.0, lean_deg=-28.0, stance_px=70.0)

    all_kps = np.stack([
        kp_decoy_0, kp_decoy_1, kp_decoy_2, kp_decoy_3,
        kp_player_40, kp_decoy_5, kp_player_50,
    ], axis=0)
    all_confs = np.stack([
        np.full(17, 0.71, dtype=np.float32),
        np.full(17, 0.72, dtype=np.float32),
        np.full(17, 0.73, dtype=np.float32),
        np.full(17, 0.74, dtype=np.float32),
        np.full(17, 0.88, dtype=np.float32),
        np.full(17, 0.75, dtype=np.float32),
        np.full(17, 0.94, dtype=np.float32),
    ], axis=0)

    class _BoxesWithNoneId:
        cls = _CountingTensor([0, 0, 0, 0, 0, 0, 0])
        xyxy = _CountingTensor([
            [600.0, 350.0, 660.0, 520.0],     # i=0 baja conf
            [620.0, 360.0, 680.0, 530.0],     # i=1 tid=None
            [740.0, 880.0, 985.0, 1076.0],    # i=2 fg_occluder_edge
            [2.0, 20.0, 22.0, 100.0],         # i=3 fg_outside_roi (cx=12, y2=100 fuera del ROI)
            [610.0, 360.0, 690.0, 545.0],     # i=4 jugadora #40 (pie en 650, 545)
            [600.0, 100.0, 860.0, 760.0],     # i=5 fg_occluder_oversized (h=660 > 55%)
            [1100.0, 520.0, 1200.0, 715.0],   # i=6 jugadora #50 (pie en 1150, 715)
        ])
        conf = _CountingTensor([0.20, 0.95, 0.96, 0.93, 0.92, 0.95, 0.90])

        class _IdWithNone:
            def int(self):
                return self
            def cpu(self):
                return self
            def tolist(self):
                return [10, None, 20, 30, 40, 45, 50]

        id = _IdWithNone()

    kp_xy_counters = {"cpu": 0, "numpy": 0}
    kp_cf_counters = {"cpu": 0, "numpy": 0}
    track_calls = []

    class _FakeYOLOPose:
        task = "pose"

        def __init__(self, weights):
            self.ckpt_path = str(weights)

        def to(self, dev):
            return self

        def track(self, frame, **kw):
            track_calls.append(dict(kw))
            return [types.SimpleNamespace(
                boxes=_BoxesWithNoneId(),
                keypoints=_FakeKeypoints(
                    all_kps, all_confs,
                    xy_counters=kp_xy_counters, conf_counters=kp_cf_counters,
                ),
            )]

    class _FakeVball:
        def __init__(self, model_path, threshold=0.5):
            pass

        def update(self, frame, idx):
            return {"frame": idx, "x": 800.0 + idx * 15.0, "y": 420.0, "confidence": 0.92}

    fake_vb = types.ModuleType("ball_vballnet")
    fake_vb.VballNetPredictor = _FakeVball
    monkeypatch.setitem(sys.modules, "ball_vballnet", fake_vb)

    # Forzar detección de quantize=16 en Ultralytics moderno
    modern_cfg = types.ModuleType("ultralytics.cfg")
    modern_cfg.DEFAULT_CFG_DICT = {"quantize": None, "imgsz": 640}
    monkeypatch.setitem(sys.modules, "ultralytics.cfg", modern_cfg)
    if "ultralytics" in sys.modules:
        monkeypatch.setattr(sys.modules["ultralytics"], "cfg", modern_cfg, raising=False)

    monkeypatch.setenv("CLARA_GIT_SHA", "deadbeef1234")
    monkeypatch.setattr(clara, "YOLO", _FakeYOLOPose)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "NVIDIA L4 CUDA")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(clara.device_utils, "free_torch_memory", lambda: None)

    out_dir = tmp_path / "out_yolo_pose"
    buf = io.StringIO()
    with redirect_stdout(buf):
        metrics = clara.run(
            str(video), str(cal_path), output_dir=str(out_dir),
            stride=1, min_track_samples=3,
            person_model_path=str(pose_pt),
            ball_detector="vballnet", vballnet_model=str(vball_onnx),
            vballnet_cache=False,
            pose_mode="yolo",
            annotate=False, save_diagnostic=True, yolo_half=True,
        )
    stdout_text = buf.getvalue()

    # 1. Conversión de keypoints una sola vez por frame (6 frames -> 6 llamadas, NO 6*7=42)
    assert kp_xy_counters == {"cpu": 6, "numpy": 6}
    assert kp_cf_counters == {"cpu": 6, "numpy": 6}

    # 2. quantize=16 y classes=[0] despachados en cada llamada a .track()
    assert len(track_calls) == 6
    for kw in track_calls:
        assert kw["classes"] == [0]
        assert kw.get("quantize") == 16
        assert "half" not in kw

    # 3. Rechazos contabilizados y solo sobreviven tracks #40 y #50
    assert metrics["rejected_detections"]["fg_occluder_edge"] == 6
    assert metrics["rejected_detections"]["fg_occluder_oversized"] == 6
    assert metrics["rejected_detections"]["fg_outside_roi"] == 6
    assert sorted(t["id"] for t in metrics["tracks"]) == [40, 50]

    # 4. Alineación 100% exacta de keypoints por índice crudo (i=4 -> #40, i=6 -> #50)
    raw_tracks = json.loads((out_dir / "raw_tracks.json").read_text(encoding="utf-8"))
    s40 = raw_tracks["40"][0]["pose"]
    s50 = raw_tracks["50"][0]["pose"]
    assert set(s40.keys()) == {"kp", "sc", "avg"}
    assert set(s50.keys()) == {"kp", "sc", "avg"}
    assert np.allclose(s40["kp"], kp_player_40, atol=1e-4)
    assert np.allclose(s50["kp"], kp_player_50, atol=1e-4)
    assert s40["avg"] == pytest.approx(0.88, abs=1e-5)
    assert s50["avg"] == pytest.approx(0.94, abs=1e-5)

    # 5. pose_stats calculado con las fórmulas reales de pose_utils (sin rtmlib!)
    assert metrics["pose_stats"][40]["samples_with_pose"] == 6
    assert metrics["pose_stats"][40]["torso_lean_deg_avg"] == pytest.approx(10.0, abs=0.2)
    assert metrics["pose_stats"][40]["stance_width_px_avg"] == pytest.approx(30.0, abs=0.2)

    assert metrics["pose_stats"][50]["samples_with_pose"] == 6
    assert metrics["pose_stats"][50]["torso_lean_deg_avg"] == pytest.approx(28.0, abs=0.2)
    assert metrics["pose_stats"][50]["stance_width_px_avg"] == pytest.approx(70.0, abs=0.2)

    # 6. Artefactos visuales (pose_sample.png y topdown.png) y etiquetas
    pose_png = out_dir / "pose_sample.png"
    topdown_png = out_dir / "topdown.png"
    assert pose_png.exists()
    assert topdown_png.exists()
    # Verificar que efectivamente se dibujaron esqueletos sobre el fondo uniforme (24,24,24)
    pose_img = cv2.imread(str(pose_png))
    assert int(np.abs(pose_img.astype(int) - 24).sum()) > 10_000
    assert clara._format_topdown_pose_label(metrics) == "yolo (yolo26x-pose)"
    assert clara._format_topdown_pose_label({"pose_mode": "yolo"}) == "yolo"
    assert clara._format_topdown_pose_label({"pose_mode": "none"}) == "none"

    # 7. Banners, scouting_data.json, progress.json, timing (sin rtmpose, con pose_cpu) y run_provenance
    assert "│ Pose:  yolo (yolo26x-pose)" in stdout_text
    assert "│ Pose: 2 tracks con keypoints (yolo26x-pose)" in stdout_text
    assert "rtmpose" not in stdout_text.lower()
    assert "pose_cpu=" in stdout_text

    saved = json.loads((out_dir / "scouting_data.json").read_text(encoding="utf-8"))
    saved_prog = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))
    assert saved["pose_mode"] == "yolo"
    assert saved["pose_model"] == "yolo26x-pose"
    assert "pose_quality" not in saved
    assert saved["timing"]["calls"] == {"yolo_track": 6, "vballnet": 6}
    assert "rtmpose" not in saved["timing"]["calls"]
    assert "rtmpose" not in saved["timing"]["ms_per_frame"]
    assert "rtmpose" not in saved["timing"]["total_ms"]
    assert "rtmpose" not in saved_prog["timing_ms_per_frame"]
    assert "rtmpose" not in saved_prog["timing"]["calls"]
    assert saved["timing"]["ms_per_frame"]["pose_cpu"] >= 0.0
    assert saved["timing"]["total_ms"]["pose_cpu"] >= 0.0
    assert saved_prog["timing_ms_per_frame"]["pose_cpu"] >= 0.0
    assert saved["run_signature"]["params"]["pose_mode"] == "yolo"
    assert saved["run_signature"]["models"]["pose_yolo"]["path"] == "yolo26x-pose.pt"

    pose_prov = saved["run"]["modelos"]["pose"]
    assert pose_prov["habilitado"] is True
    assert pose_prov["nombre"] == "YOLO-pose (yolo26x-pose)"
    assert pose_prov["checkpoint"] == "yolo26x-pose.pt"
    assert pose_prov["checkpoint_sha256"] == hashlib.sha256(pose_pt.read_bytes()).hexdigest()
    assert pose_prov["precision"] == "fp16"

    # 8. Verificar fallback legacy `half=True` cuando ultralytics.cfg no tiene `quantize`
    legacy_cfg = types.ModuleType("ultralytics.cfg")
    legacy_cfg.DEFAULT_CFG_DICT = {"half": False, "imgsz": 640}
    monkeypatch.setitem(sys.modules, "ultralytics.cfg", legacy_cfg)
    if "ultralytics" in sys.modules:
        monkeypatch.setattr(sys.modules["ultralytics"], "cfg", legacy_cfg, raising=False)
    track_calls.clear()
    out_legacy = tmp_path / "out_yolo_legacy_half"
    with redirect_stdout(io.StringIO()):
        m_none = clara.run(
            str(video), str(cal_path), output_dir=str(out_legacy),
            stride=1, min_track_samples=3,
            person_model_path=str(pose_pt),
            ball_detector="vballnet", vballnet_model=str(vball_onnx),
            vballnet_cache=False,
            pose_mode="none",
            annotate=False, save_diagnostic=False, yolo_half=True,
        )
    assert all(kw.get("half") is True and "quantize" not in kw for kw in track_calls)
    assert m_none["run"]["modelos"]["pose"] == {"habilitado": False}
    assert m_none["run"]["run_id"] != saved["run"]["run_id"]
    assert "pose_model" not in m_none
    assert "pose_mode" not in m_none["run_signature"]["params"]


def test_pose_yolo_handles_none_empty_and_missing_conf_keypoints_in_loop(tmp_path, monkeypatch):
    """En el loop de frames, r.keypoints=None, vacío y conf=None no rompen el pipeline."""
    clara = _import_clara_safe(monkeypatch)
    monkeypatch.setitem(sys.modules, "rtmlib", None)

    video = tmp_path / "edge.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 360))
    for _ in range(5):
        writer.write(np.zeros((360, 640, 3), dtype=np.uint8))
    writer.release()

    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"pose-weights")
    vball_onnx = tmp_path / "VballNet.onnx"
    vball_onnx.write_bytes(b"vball")

    kp_valid = _make_coco17_skeleton(320.0, 180.0, lean_deg=18.0, stance_px=44.0)[None, :, :]

    class _Boxes1:
        cls = _CountingTensor([0])
        xyxy = _CountingTensor([[280.0, 100.0, 360.0, 280.0]])
        conf = _CountingTensor([0.92])
        id = _CountingTensor([7])

    frame_seq = [
        None,                                                          # f=0: r.keypoints is None
        _FakeKeypoints(np.zeros((0, 17, 2), dtype=np.float32)),        # f=1: len(r.keypoints) == 0
        _FakeKeypoints(kp_valid, conf=None),                           # f=2: conf is None (fallback xy)
        _FakeKeypoints(kp_valid, conf=None),                           # f=3: conf is None (fallback xy)
        _FakeKeypoints(kp_valid, conf=np.full((1, 17), 0.1, dtype=np.float32)),  # f=4: avg < 0.3
    ]

    class _FakeYOLOSeq:
        task = "pose"
        def __init__(self, w):
            self.ckpt_path = str(w)
            self._i = 0
        def to(self, d):
            return self
        def track(self, frame, **kw):
            kp = frame_seq[self._i]
            self._i += 1
            return [types.SimpleNamespace(boxes=_Boxes1(), keypoints=kp)]

    class _FakeVball:
        def __init__(self, *a, **kw):
            pass
        def update(self, frame, idx):
            return None

    fake_vb = types.ModuleType("ball_vballnet")
    fake_vb.VballNetPredictor = _FakeVball
    monkeypatch.setitem(sys.modules, "ball_vballnet", fake_vb)

    monkeypatch.setenv("CLARA_GIT_SHA", "cafebabe0000")
    monkeypatch.setattr(clara, "YOLO", _FakeYOLOSeq)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CUDA")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(clara.device_utils, "free_torch_memory", lambda: None)

    out_dir = tmp_path / "out_edges"
    with redirect_stdout(io.StringIO()):
        metrics = clara.run(
            str(video), None, output_dir=str(out_dir),
            stride=1, min_track_samples=2,
            person_model_path=str(pose_pt),
            ball_detector="vballnet", vballnet_model=str(vball_onnx),
            vballnet_cache=False,
            pose_mode="yolo", allow_uncalibrated=True,
            annotate=False, save_diagnostic=True,
        )

    # Frames 2 y 3 producen pose via fallback xy!=0; 0, 1 y 4 quedan sin pose sin crashear
    assert metrics["pose_stats"][7]["samples_with_pose"] == 2
    assert metrics["pose_stats"][7]["torso_lean_deg_avg"] == pytest.approx(18.0, abs=0.2)
    assert metrics["pose_stats"][7]["stance_width_px_avg"] == pytest.approx(44.0, abs=0.2)
    assert (out_dir / "pose_sample.png").exists()


# ── 4. Extra wiring: custom --ball-model, lucia forwarding, schema parity & signature ─

def test_pose_yolo_allows_separate_ball_model_and_lucia_forwarding(tmp_path, monkeypatch):
    clara = _import_clara_safe(monkeypatch)
    video = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 360))
    for _ in range(3):
        writer.write(np.zeros((360, 640, 3), dtype=np.uint8))
    writer.release()

    # 1. lucia_pipeline.ingest_match forwardea pose_mode="yolo" y person_model_path=None
    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", lambda vp, skip_preprocess=False: {
        "processed_path": Path(vp),
        "imgsz": 1280,
        "was_processed": False,
        "original_info": {"width": 640, "height": 360, "duration": 0.1},
    })
    out_fwd = tmp_path / "fwd"
    out_fwd.mkdir()
    captured = {}

    def _fake_clara_run(*a, **kw):
        captured.update(kw)
        (out_fwd / "scouting_data.json").write_text('{"calibrated": false, "tracks": []}', encoding="utf-8")

    fake_clara_mod = types.ModuleType("clara")
    fake_clara_mod.run = _fake_clara_run
    monkeypatch.setitem(sys.modules, "clara", fake_clara_mod)

    lucia_pipeline.ingest_match(
        video_path=video, calibration_path=None, output_dir=str(out_fwd),
        person_model_path=None,
        ball_detector="vballnet", vballnet_model="VballNet.onnx",
        pose_mode="yolo", mode="scouting",
    )
    assert captured["pose_mode"] == "yolo"
    assert captured["person_model_path"] is None

    # 2. --pose yolo + --ball-detector yolo + --ball-model separado SÍ es válido (classes=[0])
    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"pose-weights")
    ball_pt = tmp_path / "clara_balon_v1.pt"
    ball_pt.write_bytes(b"ball-weights")

    classes_seen = []

    class _FakeYOLOCombined:
        def __init__(self, w):
            self.ckpt_path = str(w)
            self.task = "pose" if "pose" in Path(str(w)).name else "detect"
        def to(self, d):
            return self
        def track(self, frame, **kw):
            classes_seen.append(kw["classes"])
            return [types.SimpleNamespace(boxes=None, keypoints=None)]
        def __call__(self, frame, **kw):
            return [types.SimpleNamespace(boxes=None)]

    monkeypatch.setenv("CLARA_GIT_SHA", "1234567890ab")
    monkeypatch.setattr(clara, "YOLO", _FakeYOLOCombined)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CUDA")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(clara.device_utils, "free_torch_memory", lambda: None)

    out_sep = tmp_path / "out_sep_ball"
    with redirect_stdout(io.StringIO()):
        m = clara.run(
            str(video), None, output_dir=str(out_sep),
            stride=1, min_track_samples=2,
            person_model_path=str(pose_pt),
            ball_detector="yolo", ball_model_path=str(ball_pt),
            pose_mode="yolo", allow_uncalibrated=True,
            annotate=False, save_diagnostic=False,
        )
    assert classes_seen == [[0], [0], [0]]
    assert m["pose_mode"] == "yolo"
    assert m["ball_detector"] == "yolo"

    # 3. Paridad exacta de esquema COCO-17 + signature_params
    kp = _make_coco17_skeleton(300.0, 200.0, lean_deg=12.0, stance_px=40.0)
    sc = np.full((17,), 0.85, dtype=np.float32)
    yolo_pose = clara._build_yolo_pose_entry(kp[None, :, :], sc[None, :], 0)
    expected_pose = {
        "kp": kp.tolist(),
        "sc": sc.tolist(),
        "avg": float(sc.mean()),
    }
    assert yolo_pose == expected_pose
    assert isinstance(yolo_pose["avg"], float)
    assert all(isinstance(v, float) for v in yolo_pose["sc"])
    assert all(isinstance(c, float) for pt in yolo_pose["kp"] for c in pt)

    base = dict(ball_detector="vballnet", vballnet_threshold=0.5, stride=5,
                vballnet_stride=1, ball_conf=0.10, person_conf=0.4)
    assert "pose_mode" not in clara.signature_params(**base, pose_mode="none")
    assert clara.signature_params(**base, pose_mode="yolo")["pose_mode"] == "yolo"


def test_rtmlib_rtmpose_rejected_across_cli_parsers_run_and_timing(tmp_path, monkeypatch):
    """Regresión: rtmlib/rtmpose está eliminado de CLIs, clara.run, device_utils y timing."""
    import subprocess
    clara = _import_clara_safe(monkeypatch)

    # 1. Módulo legacy pose_rtmlib eliminado del repositorio
    assert not (ROOT / "src" / "pose_rtmlib.py").exists()
    assert (ROOT / "src" / "pose_utils.py").exists()

    # 2. lucia_pipeline CLI rechaza --pose rtmlib / --pose rtmpose / --pose-mode
    lp_parser = lucia_pipeline._build_argparser()
    for bad in (["clip.mp4", "--pose", "rtmlib"],
                ["clip.mp4", "--pose", "rtmpose"],
                ["clip.mp4", "--pose-mode", "balanced"]):
        with pytest.raises(SystemExit):
            lp_parser.parse_args(bad)

    # 3. src/clara.py CLI rechaza --pose rtmlib / --pose rtmpose / --pose-mode
    for bad in (["--pose", "rtmlib"], ["--pose", "rtmpose"], ["--pose-mode", "balanced"]):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "src" / "clara.py"), "clip.mp4", *bad],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 2
        assert "invalid choice" in proc.stderr or "unrecognized arguments" in proc.stderr

    # 4. clara.run() e ingest_match() rechazan pose_mode='rtmlib' con ValueError
    with pytest.raises(ValueError, match="pose_mode"):
        clara.run("missing.mp4", None, output_dir=str(tmp_path / "out_rtm"), pose_mode="rtmlib")

    # 5. _format_timing_summary() nunca emite 'rtmpose' y expone 'pose_cpu'
    summary = clara._format_timing_summary(
        10, 0.01, 0.12, 0.04, 0.02,
        yolo_calls=10, vball_calls=10, t_pose_cpu_s=0.005, t_id_harvest_s=0.002,
    )
    for bucket in ("ms_per_frame", "total_ms", "calls"):
        assert "rtmpose" not in summary[bucket]
    assert summary["ms_per_frame"]["pose_cpu"] == 0.5
    assert summary["total_ms"]["pose_cpu"] == 5.0
    assert summary["calls"] == {"yolo_track": 10, "vballnet": 10}


# ── 5. Dockerfile.base/gcp & startup_clara.sh pre-cache checks ───────────────

def test_dockerfile_gcp_and_startup_script_prebake_yolo26x_pose():
    dockerfile_base = (ROOT / "Dockerfile.base").read_text(encoding="utf-8")
    dockerfile_gcp = (ROOT / "Dockerfile.gcp").read_text(encoding="utf-8")
    startup = (ROOT / "scripts" / "gcp" / "startup_clara.sh").read_text(encoding="utf-8")

    # Dockerfile.base pre-descarga yolo26x-pose.pt en /app (no en /app/models ni
    # /app/modelos que startup_clara.sh sobre-monta en runtime) y valida task=='pose'.
    assert "/app/yolo26x-pose.pt" in dockerfile_base
    assert "/app/models/yolo26x-pose.pt" not in dockerfile_base
    assert "/app/modelos/yolo26x-pose.pt" not in dockerfile_base
    assert "task == 'pose'" in dockerfile_base

    # Dockerfile.gcp es overlay liviano sobre la base congelada :base-cu13.
    assert "clara:base-cu13" in dockerfile_gcp
    assert "FROM ${BASE_IMAGE}" in dockerfile_gcp

    # startup_clara.sh soporta sobreescritura opcional desde gs://$BUCKET/modelos/
    assert "yolo26x-pose.pt" in startup
