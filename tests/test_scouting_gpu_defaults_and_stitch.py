"""Tests de defaults GPU scouting (--pose yolo + FP16) y mejoras de stitch_tracks()."""
import itertools
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lucia_pipeline  # noqa: E402


def _import_clara_safe(monkeypatch):
    if "clara" in sys.modules and not hasattr(sys.modules["clara"], "_track_net_side"):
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


def _fake_prep(video_path, skip_preprocess=False):
    return {
        "processed_path": Path(video_path),
        "imgsz": 1280,
        "was_processed": False,
        "original_info": {
            "width": 1920,
            "height": 1080,
            "duration": 60.0,
            "fps": 60.0,
            "codec": "h264",
            "size_mb": 20.0,
        },
    }


def _track(frames_xy):
    return [
        {"frame": f, "court_x": float(x), "court_y": float(y), "conf": 0.9}
        for f, x, y in frames_xy
    ]


# ── Part 1: GPU scouting auto-defaults & overrides ───────────────────────────

def test_lucia_cli_pose_and_yolo_half_opt_out_flags(tmp_path):
    video = tmp_path / "match.mp4"
    video.write_bytes(b"fake")
    parser = lucia_pipeline._build_argparser()

    # Omitidos -> None para permitir auto-default en scouting CUDA
    args_omitted = parser.parse_args([str(video), "--mode", "scouting"])
    assert args_omitted.pose is None
    assert args_omitted.person_model is None
    assert args_omitted.yolo_half is None

    # Explícitos
    args_half = parser.parse_args([str(video), "--mode", "scouting", "--yolo-half"])
    assert args_half.yolo_half is True

    args_no_half = parser.parse_args([str(video), "--mode", "scouting", "--no-yolo-half"])
    assert args_no_half.yolo_half is False

    # --pose rtmlib y --pose-mode fueron retirados
    with pytest.raises(SystemExit):
        parser.parse_args([str(video), "--mode", "scouting", "--pose", "rtmlib"])
    with pytest.raises(SystemExit):
        parser.parse_args([str(video), "--mode", "scouting", "--pose-mode", "balanced"])

    args_none = parser.parse_args([str(video), "--mode", "scouting", "--pose", "none"])
    assert args_none.pose == "none"

    # --yolo-half y --no-yolo-half son mutuamente excluyentes
    with pytest.raises(SystemExit):
        parser.parse_args([str(video), "--yolo-half", "--no-yolo-half"])


def test_scouting_cuda_auto_defaults_and_respects_overrides(tmp_path, monkeypatch):
    video = tmp_path / "match.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(lucia_pipeline, "prepare_for_clara", _fake_prep)

    def _run_ingest(out_name, device_str, **kwargs):
        out_dir = tmp_path / out_name
        out_dir.mkdir(exist_ok=True)
        captured = {}

        def _fake_clara_run(*a, **kw):
            captured.update(kw)
            (out_dir / "scouting_data.json").write_text(
                json.dumps({"calibrated": False, "tracks": []}), encoding="utf-8"
            )

        fake_clara = types.ModuleType("clara")
        fake_clara.run = _fake_clara_run
        monkeypatch.setitem(sys.modules, "clara", fake_clara)
        monkeypatch.setattr(lucia_pipeline.device_utils, "pick_torch_device", lambda: device_str)

        lucia_pipeline.ingest_match(
            video_path=video,
            calibration_path=None,
            output_dir=str(out_dir),
            **kwargs,
        )
        return captured

    # 1. Scouting + CUDA + VballNet sin --pose / --person-model / --yolo-half
    #    -> auto-defaultea a pose="yolo", person_model="yolo26x-pose.pt", yolo_half=True
    cap_auto = _run_ingest(
        "o_auto", "cuda",
        mode="scouting",
        ball_detector="vballnet",
        vballnet_model="VballNet.onnx",
    )
    assert cap_auto["pose_mode"] == "yolo"
    assert cap_auto["person_model_path"] == "yolo26x-pose.pt"
    assert cap_auto["yolo_half"] is True

    # 2. Scouting + CUDA + --ball-detector yolo CON --ball-model separado -> también activa default
    cap_sep_ball = _run_ingest(
        "o_sep_ball", "cuda",
        mode="scouting",
        ball_detector="yolo",
        ball_model_path="clara_balon_v1.pt",
    )
    assert cap_sep_ball["pose_mode"] == "yolo"
    assert cap_sep_ball["person_model_path"] == "yolo26x-pose.pt"
    assert cap_sep_ball["yolo_half"] is True

    # 3. Scouting + CUDA + --no-yolo-half (yolo_half=False) -> mantiene yolo26x-pose pero FP32
    cap_no_half = _run_ingest(
        "o_no_half", "cuda",
        mode="scouting",
        ball_detector="vballnet",
        vballnet_model="VballNet.onnx",
        yolo_half=False,
    )
    assert cap_no_half["pose_mode"] == "yolo"
    assert cap_no_half["person_model_path"] == "yolo26x-pose.pt"
    assert cap_no_half["yolo_half"] is False

    # 4. Scouting + CUDA + pose_mode='rtmlib' -> rechazado explícitamente
    with pytest.raises(ValueError, match="pose_mode"):
        _run_ingest(
            "o_rtm", "cuda",
            mode="scouting",
            ball_detector="vballnet",
            vballnet_model="VballNet.onnx",
            pose_mode="rtmlib",
        )

    # 5. Scouting + CUDA + --pose none explícito -> respeta none
    cap_none = _run_ingest(
        "o_none", "cuda",
        mode="scouting",
        ball_detector="vballnet",
        vballnet_model="VballNet.onnx",
        pose_mode="none",
    )
    assert cap_none["pose_mode"] == "none"
    assert cap_none["person_model_path"] is None
    assert cap_none["yolo_half"] is False

    # 6. Scouting + CUDA + --person-model explícito -> respeta el modelo dado y no fuerza --pose yolo
    cap_model = _run_ingest(
        "o_model", "cuda",
        mode="scouting",
        ball_detector="vballnet",
        vballnet_model="VballNet.onnx",
        person_model_path="yolo26x.pt",
    )
    assert cap_model["pose_mode"] == "none"
    assert cap_model["person_model_path"] == "yolo26x.pt"
    assert cap_model["yolo_half"] is False

    # 7. Scouting + CUDA + --ball-detector yolo SIN --ball-model -> NO activa pose=yolo (evita guard)
    cap_ball_yolo = _run_ingest(
        "o_ball_yolo", "cuda",
        mode="scouting",
        ball_detector="yolo",
        ball_model_path=None,
    )
    assert cap_ball_yolo["pose_mode"] == "none"
    assert cap_ball_yolo["person_model_path"] is None
    assert cap_ball_yolo["yolo_half"] is False

    # 8. Scouting en CPU (sin CUDA) -> mantiene defaults offline/CPU históricos
    cap_cpu = _run_ingest(
        "o_cpu", "cpu",
        mode="scouting",
        ball_detector="vballnet",
        vballnet_model="VballNet.onnx",
    )
    assert cap_cpu["pose_mode"] == "none"
    assert cap_cpu["person_model_path"] is None
    assert cap_cpu["yolo_half"] is False

    # 9. Modo normal en CUDA -> mantiene defaults históricos (requiere cal)
    cal = tmp_path / "cal.json"
    cal.write_text("{}", encoding="utf-8")
    out_norm = tmp_path / "o_norm"
    out_norm.mkdir()
    cap_norm = {}
    fake_clara = types.ModuleType("clara")
    fake_clara.run = lambda *a, **kw: cap_norm.update(kw)
    monkeypatch.setitem(sys.modules, "clara", fake_clara)
    monkeypatch.setattr(lucia_pipeline.device_utils, "pick_torch_device", lambda: "cuda")
    lucia_pipeline.ingest_match(
        video_path=video,
        calibration_path=str(cal),
        output_dir=str(out_norm),
        mode="normal",
        ball_detector="vballnet",
        vballnet_model="VballNet.onnx",
    )
    assert cap_norm["pose_mode"] == "none"
    assert cap_norm["person_model_path"] is None
    assert cap_norm["yolo_half"] is False


def test_launch_match_script_defaults_to_scouting_yolo_pose_fp16():
    text = (ROOT / "scripts" / "gcp" / "launch_match.sh").read_text(encoding="utf-8")
    assert "DEFAULT_EXTRA_ARGS=" in text
    assert "--mode scouting --pose yolo --yolo-half --ball-detector vballnet" in text
    assert 'EXTRA_ARGS="${5:-${DEFAULT_EXTRA_ARGS}}"' in text


# ── Part 2: stitch_tracks() upgrades ─────────────────────────────────────────

def test_stitch_net_barrier_blocks_cross_net_even_under_1m_and_allows_same_side(monkeypatch):
    clara = _import_clara_safe(monkeypatch)

    # Cancha completa (red en y=9.0): dos bloqueadoras a 0.90m (< 1m) en lados opuestos
    raw_cross = {
        1: _track([(0, 4.5, 8.55), (1, 4.5, 8.55), (2, 4.5, 8.55)]),
        2: _track([(4, 4.5, 9.45), (5, 4.5, 9.45), (6, 4.5, 9.45)]),
    }
    out_full = clara.stitch_tracks(
        raw_cross, fps=30.0, max_gap_s=5.0, max_jump_m=6.0,
        half_court=False, net_y=9.0,
    )
    assert len(out_full) == 2, "La barrera física de red debe impedir unir lados A y B"

    # Mismo escenario en media cancha (half_court=True): sin barrera de red -> sí une
    out_half = clara.stitch_tracks(
        raw_cross, fps=30.0, max_gap_s=5.0, max_jump_m=6.0,
        half_court=True, net_y=0.0,
    )
    assert len(out_half) == 1

    # Mismos lados (A+A y B+B) cerca de la red -> SÍ se unen en sus respectivos lados
    raw_same_sides = {
        10: _track([(0, 3.0, 8.0), (1, 3.0, 8.2), (2, 3.0, 8.4)]),
        11: _track([(5, 3.1, 8.5), (6, 3.1, 8.3), (7, 3.1, 8.1)]),
        20: _track([(0, 3.0, 10.0), (1, 3.0, 9.8), (2, 3.0, 9.6)]),
        21: _track([(5, 3.1, 9.5), (6, 3.1, 9.7), (7, 3.1, 9.9)]),
    }
    out_same = clara.stitch_tracks(
        raw_same_sides, fps=30.0, max_gap_s=5.0, max_jump_m=6.0,
        half_court=False, net_y=9.0,
    )
    assert len(out_same) == 2
    assert set(out_same.keys()) == {10, 20}

    # Bloqueadora del lado A que se inclina sobre la banda de red (y=8.9 en la cola,
    # pero historial del track en lado A y=7.5): bloqueada vs rival B (y=9.5),
    # permitida vs su propia continuación en lado A (y=8.2).
    raw_blocker = {
        1: _track([(0, 4.5, 7.2), (1, 4.5, 7.4), (2, 4.5, 7.5), (3, 4.5, 7.6),
                   (4, 4.5, 8.85), (5, 4.5, 8.9), (6, 4.5, 8.95), (7, 4.5, 8.9), (8, 4.5, 8.88)]),
        2: _track([(10, 4.5, 9.5), (11, 4.5, 9.6), (12, 4.5, 9.7)]),  # rival lado B (0.62m)
        3: _track([(12, 4.5, 8.2), (13, 4.5, 8.0), (14, 4.5, 7.8)]),  # misma jugadora lado A (0.68m)
    }
    out_blocker = clara.stitch_tracks(
        raw_blocker, fps=30.0, max_gap_s=5.0, max_jump_m=6.0,
        half_court=False, net_y=9.0,
    )
    assert set(out_blocker.keys()) == {1, 2}
    assert [s["frame"] for s in out_blocker[1]][-1] == 14


def test_stitch_velocity_gate_blocks_1frame_teleport_and_allows_1s_sprint(monkeypatch):
    clara = _import_clara_safe(monkeypatch)

    # 1 frame @ 60fps (dt=0.0167s), salto de 2.5m:
    # allowed_m = min(6.0, 1.2 + 4.5 * 0.0167) = 1.275m < 2.5m -> BLOQUEADO
    raw_teleport = {
        1: _track([(0, 2.0, 3.0), (1, 2.0, 3.0)]),
        2: _track([(2, 4.5, 3.0), (3, 4.5, 3.0)]),
    }
    out_tp = clara.stitch_tracks(raw_teleport, fps=60.0, max_gap_s=5.0, max_jump_m=6.0)
    assert len(out_tp) == 2

    # 1.0s @ 60fps (gap=60 frames), carrera de 3.0m:
    # allowed_m = min(6.0, 1.2 + 4.5 * 1.0) = 5.7m >= 3.0m -> PERMITIDO
    raw_sprint = {
        1: _track([(0, 2.0, 3.0), (1, 2.0, 3.0)]),
        2: _track([(61, 5.0, 3.0), (62, 5.0, 3.0)]),
    }
    out_sp = clara.stitch_tracks(raw_sprint, fps=60.0, max_gap_s=5.0, max_jump_m=6.0)
    assert len(out_sp) == 1

    # Techo duro max_jump_m=6.0 sigue activo incluso con dt=3.0s (salto 7.0m -> BLOQUEADO)
    raw_ceiling = {
        1: _track([(0, 1.0, 3.0)]),
        2: _track([(180, 8.0, 3.0)]),
    }
    out_ceil = clara.stitch_tracks(raw_ceiling, fps=60.0, max_gap_s=5.0, max_jump_m=6.0)
    assert len(out_ceil) == 2


def test_stitch_best_first_composite_cost_and_dict_order_invariance(monkeypatch):
    clara = _import_clara_safe(monkeypatch)

    # A termina en f=10 en (2.0, 3.0).
    # B (decoy) empieza 1 frame después (f=11) a 1.15m -> antes ganaba por min(gap).
    # C (verdadera) empieza 5 frames después (f=15) a 0.08m -> mucho menor costo compuesto.
    base_spatial = {
        1: _track([(0, 2.0, 3.0), (10, 2.0, 3.0)]),      # A
        2: _track([(11, 3.15, 3.0), (20, 3.15, 3.0)]),   # decoy 1 frame después, lejos
        3: _track([(15, 2.08, 3.0), (25, 2.08, 3.0)]),   # verdadera 5 frames después, pegada
    }
    aliases_ref = {}
    out_ref = clara.stitch_tracks(
        base_spatial, fps=30.0, max_gap_s=5.0, max_jump_m=6.0, aliases=aliases_ref
    )
    assert set(out_ref.keys()) == {1, 2}
    assert aliases_ref == {3: 1}

    # Invarianza estricta al orden de llaves del dict de entrada (todas las 6 permutaciones)
    for perm in itertools.permutations([1, 2, 3]):
        permuted = {k: base_spatial[k] for k in perm}
        al = {}
        out_p = clara.stitch_tracks(
            permuted, fps=30.0, max_gap_s=5.0, max_jump_m=6.0, aliases=al
        )
        assert set(out_p.keys()) == set(out_ref.keys())
        assert al == aliases_ref
        for tid in out_ref:
            assert out_p[tid] == out_ref[tid]

    # Con embeddings ViT: B (1 frame antes, misma distancia, sim=0.60) vs
    # C (4 frames después, misma distancia, sim=0.99) -> elige C por apariencia.
    base_app = {
        10: _track([(0, 2.0, 3.0), (10, 2.0, 3.0)]),
        20: _track([(11, 2.3, 3.0), (20, 2.3, 3.0)]),
        30: _track([(14, 2.3, 3.0), (25, 2.3, 3.0)]),
    }
    embs = {
        10: np.array([1.0, 0.0], dtype=np.float32),
        20: np.array([0.60, 0.80], dtype=np.float32),     # cos = 0.60 >= 0.55
        30: np.array([0.99, 0.141], dtype=np.float32),    # cos ~ 0.99
    }
    for perm in itertools.permutations([10, 20, 30]):
        al = {}
        out_app = clara.stitch_tracks(
            {k: base_app[k] for k in perm},
            fps=30.0, max_gap_s=5.0, max_jump_m=6.0,
            track_embeddings=embs, min_sim=0.55, aliases=al,
        )
        assert set(out_app.keys()) == {10, 20}
        assert al == {30: 10}


def test_stitch_chained_merges_refresh_embedding_and_compress_aliases(monkeypatch):
    clara = _import_clara_safe(monkeypatch)

    # Cadena A -> B -> C:
    #   - A y B tienen 10 samples cada uno, pegados (gap=1, dist=0.05m -> cost=0.156)
    #     mientras B -> C está a 3.0s / 2.5m (cost > 0.33), así A absorbe B primero.
    #   - cos(A, B) = 0.60 >= 0.55 (pasa).
    #   - cos(A_orig, C) = 0.25 < 0.55 (FALLARÍA si no se refrescara el embedding tras A+B).
    #   - Tras refrescar emb(A+B) = normalize(10*[1,0] + 10*[0.6,0.8]) = [0.8944, 0.4472],
    #     cos(emb(A+B), C=[0.25, 0.9682]) = 0.656 >= 0.55 -> C se cose dentro de A!
    raw_chain = {
        1: _track([(f, 2.0, 3.0) for f in range(0, 10)]),        # A (10 samples, ends f=9)
        2: _track([(f, 2.05, 3.0) for f in range(10, 20)]),      # B (10 samples, gap=1 desde A)
        3: _track([(f, 4.55, 3.0) for f in range(109, 119)]),    # C (10 samples, gap=90=3.0s, dist=2.5m)
    }
    orig_embs = {
        1: np.array([1.0, 0.0], dtype=np.float32),
        2: np.array([0.6, 0.8], dtype=np.float32),
        3: np.array([0.25, float(np.sqrt(1.0 - 0.25 ** 2))], dtype=np.float32),
    }
    orig_snapshot = {k: v.copy() for k, v in orig_embs.items()}

    aliases = {}
    out = clara.stitch_tracks(
        raw_chain, fps=30.0, max_gap_s=5.0, max_jump_m=6.0,
        track_embeddings=orig_embs, min_sim=0.55, aliases=aliases,
    )
    assert len(out) == 1
    assert 1 in out
    assert len(out[1]) == 30
    assert aliases == {2: 1, 3: 1}

    # El dict track_embeddings del caller NO fue mutado
    assert set(orig_embs.keys()) == {1, 2, 3}
    for k, v in orig_snapshot.items():
        assert np.allclose(orig_embs[k], v)

    # Caso recíproco: si B y C están más cerca en costo que A y B, B absorbe C primero,
    # emb(B+C) se mueve hacia C (cos(A, B+C)=0.433 < 0.55) y A NO se fusiona con B+C.
    raw_bc_first = {
        1: _track([(f, 2.0, 3.0) for f in range(0, 10)]),
        2: _track([(f, 2.05, 3.0) for f in range(11, 21)]),
        3: _track([(f, 2.6, 3.0) for f in range(36, 46)]),
    }
    al_bc = {}
    out_bc = clara.stitch_tracks(
        raw_bc_first, fps=30.0, max_gap_s=5.0, max_jump_m=6.0,
        track_embeddings=orig_embs, min_sim=0.55, aliases=al_bc,
    )
    assert set(out_bc.keys()) == {1, 2}
    assert al_bc == {3: 2}

    # Orden inverso de fusión (B absorbe C primero -> aliases[C]=B, luego A absorbe B+C
    # -> aliases[B]=A): verificar path-compression C -> B -> A => {2: 1, 3: 1}
    raw_rev_merge = {
        1: _track([(0, 2.0, 3.0), (5, 2.0, 3.0)]),              # A
        2: _track([(25, 2.4, 3.0), (30, 2.4, 3.0)]),            # B (gap=20 desde A)
        3: _track([(31, 2.42, 3.0), (36, 2.42, 3.0)]),          # C (gap=1 desde B -> B+C primero!)
    }
    aliases_rev = {}
    out_rev = clara.stitch_tracks(
        raw_rev_merge, fps=30.0, max_gap_s=5.0, max_jump_m=6.0, aliases=aliases_rev,
    )
    assert set(out_rev.keys()) == {1}
    assert aliases_rev == {2: 1, 3: 1}

    # Herencia de embedding cuando solo B tenía embedding: A absorbe B -> hereda emb[B]
    # y bloquea a C que tiene embedding ortogonal (cos=0 < 0.55).
    raw_inherit = {
        1: _track([(0, 2.0, 3.0), (5, 2.0, 3.0)]),
        2: _track([(6, 2.05, 3.0), (11, 2.05, 3.0)]),
        3: _track([(13, 2.10, 3.0), (18, 2.10, 3.0)]),
    }
    partial_embs = {
        2: np.array([1.0, 0.0], dtype=np.float32),
        3: np.array([0.0, 1.0], dtype=np.float32),
    }
    al_inh = {}
    out_inh = clara.stitch_tracks(
        raw_inherit, fps=30.0, max_gap_s=5.0, max_jump_m=6.0,
        track_embeddings=partial_embs, min_sim=0.55, aliases=al_inh,
    )
    assert set(out_inh.keys()) == {1, 3}
    assert al_inh == {2: 1}
    assert set(partial_embs.keys()) == {2, 3}


def test_clara_run_forwards_full_court_net_y_to_stitch_tracks(tmp_path, monkeypatch):
    """Verifica que clara.run() pasa half_court=False y net_y=9.0 a stitch_tracks()
    incluso en cal.json legacy de cancha completa que omite la clave `net_y`."""
    import cv2

    clara = _import_clara_safe(monkeypatch)
    video = tmp_path / "court.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
    for _ in range(4):
        writer.write(np.zeros((720, 1280, 3), dtype=np.uint8))
    writer.release()

    # cal.json legacy cancha completa 9x18 SIN campo net_y (cal.get("net_y", 0.0) == 0.0)
    ppm = 40.0
    src_pts = np.array([[200, 100], [1000, 100], [1000, 620], [200, 620]], dtype=np.float64)
    dst_pts = np.array([[0, 0], [9 * ppm, 0], [9 * ppm, 18 * ppm], [0, 18 * ppm]], dtype=np.float64)
    H, _ = cv2.findHomography(src_pts, dst_pts, 0)
    cal_path = tmp_path / "cal_legacy.json"
    cal_path.write_text(json.dumps({
        "homography_matrix": H.tolist(),
        "court_size_m": [9.0, 18.0],
        "pixels_per_meter": ppm,
        "half_court": False,
        "pixel_corners": src_pts.tolist(),
    }), encoding="utf-8")

    pt = tmp_path / "yolo26m.pt"
    pt.write_bytes(b"weights")

    class _FakeYOLO:
        def __init__(self, w):
            self.ckpt_path = str(w)
        def to(self, d):
            return self
        def track(self, frame, **kw):
            return [types.SimpleNamespace(boxes=None)]

    stitch_kwargs_seen = {}
    orig_stitch = clara.stitch_tracks

    def _spy_stitch(*a, **kw):
        stitch_kwargs_seen.update(kw)
        return orig_stitch(*a, **kw)

    monkeypatch.setenv("CLARA_GIT_SHA", "abcdef012345")
    monkeypatch.setattr(clara, "YOLO", _FakeYOLO)
    monkeypatch.setattr(clara, "stitch_tracks", _spy_stitch)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CUDA")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cuda")
    monkeypatch.setattr(clara.device_utils, "free_torch_memory", lambda: None)

    clara.run(
        str(video), str(cal_path), output_dir=str(tmp_path / "out"),
        stride=1, person_model_path=str(pt),
        pose_mode="none", annotate=False, save_diagnostic=False,
    )
    assert stitch_kwargs_seen["half_court"] is False
    assert stitch_kwargs_seen["net_y"] == pytest.approx(9.0)


