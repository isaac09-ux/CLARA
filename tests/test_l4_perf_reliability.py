"""Pruebas exhaustivas de paridad bit-exacta y confiabilidad para las optimizaciones L4 >=50 FPS."""
from __future__ import annotations

from contextlib import nullcontext
import gc
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ball_vballnet as vb  # noqa: E402
import clara  # noqa: E402
import spot_checkpoint  # noqa: E402
import yolo_pipeline as yp  # noqa: E402


# ═══════════════════════════════════════════════════════════════════════════════
#  1. YOLO Direct Zero-Copy LetterBox + Ping-Pong Slots + Zero-Alloc BGR->RGB/255
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize(
    "frame_hw,imgsz,rect",
    [
        ((1080, 1920), 1280, True),
        ((720, 1280), 1280, True),
        ((1920, 1080), 1280, True),   # Vertical: padding izquierdo/derecho no contiguo
        ((1080, 1920), 640, False),   # Cuadrado
        ((360, 640), 640, True),
    ],
)
def test_direct_letterbox_bit_exact_and_partial_slot_reuse(frame_hw, imgsz, rect):
    from ultralytics.data.augment import LetterBox

    class _StubBackend:
        format = "pt"
        fp16 = False
        names = {0: "person"}
        kpt_shape = (17, 3)
        end2end = True
        stride = 32

        def __init__(self, *a, **kw):
            pass

        def __call__(self, x):
            return torch.zeros((x.shape[0], 1, 57), dtype=torch.float32)

    ad = yp.CudaBatchedYoloPoseAdapter(
        "stub.pt", device="cpu", batch_size=4, imgsz=imgsz, rect=rect, fp16=False,
        backend_cls=_StubBackend,
    )
    try:
        rng = np.random.default_rng(7)
        h0, w0 = frame_hw
        frames = [rng.integers(0, 255, size=(h0, w0, 3), dtype=np.uint8) for _ in range(4)]

        # 1) Lote completo: bit-exacto contra Ultralytics LetterBox
        x_full = ad._prepare_batch_tensor(frames).clone()
        assert ad.static_hw is not None
        ref_lb = LetterBox(ad.static_hw, auto=False, stride=32)
        for i, img in enumerate(frames):
            ref_np = ref_lb(image=img)[..., ::-1].copy()
            ref_t = torch.from_numpy(ref_np).permute(2, 0, 1).float() / 255.0
            assert torch.equal(x_full[i], ref_t), f"Deriva en {frame_hw} rect={rect} frame {i}"

        # 2) Lote parcial (n=2): slots 2..3 en cero exacto
        x_part = ad._prepare_batch_tensor(frames[:2]).clone()
        assert torch.equal(x_part[:2], x_full[:2])
        assert torch.all(x_part[2:] == 0.0).item()

        # 3) Reutilizar el MISMO slot después del lote parcial: el padding 114 debe restaurarse
        x_after = ad._prepare_batch_tensor(frames).clone()
        assert torch.equal(x_after, x_full)
    finally:
        ad.close()


def test_direct_letterbox_falls_back_cleanly_if_resolution_changes():
    from ultralytics.data.augment import LetterBox

    class _StubBackend:
        format = "pt"
        fp16 = False
        names = {0: "person"}
        kpt_shape = (17, 3)
        end2end = True
        stride = 32

        def __init__(self, *a, **kw):
            pass

        def __call__(self, x):
            return torch.zeros((x.shape[0], 1, 57), dtype=torch.float32)

    ad = yp.CudaBatchedYoloPoseAdapter(
        "stub.pt", device="cpu", batch_size=2, imgsz=320, rect=True, fp16=False,
        backend_cls=_StubBackend,
    )
    try:
        f_a = np.full((180, 320, 3), (10, 80, 200), dtype=np.uint8)
        f_b = np.full((240, 320, 3), (200, 80, 10), dtype=np.uint8)
        x = ad._prepare_batch_tensor([f_a, f_b]).clone()
        ref_lb = LetterBox(ad.static_hw, auto=False, stride=32)
        for i, img in enumerate((f_a, f_b)):
            ref_np = ref_lb(image=img)[..., ::-1].copy()
            ref_t = torch.from_numpy(ref_np).permute(2, 0, 1).float() / 255.0
            assert torch.equal(x[i], ref_t)

        full = np.full((*ad.static_hw, 3), 255, dtype=np.uint8)
        for _ in range(4):
            ad._prepare_batch_tensor([full, full])
        after = ad._prepare_batch_tensor([f_a, f_a])
        assert torch.equal(after[0], x[0])
    finally:
        ad.close()


@pytest.mark.parametrize("trt10", [True, False])
def test_yolo_trt_fast_path_async_execution_and_fail_loud(monkeypatch, trt10):
    """Verifica ejecución directa TRT `execute_async_v3` / `v2` en stream no-bloqueante y fail-loud."""
    calls = []
    out_tensor = torch.zeros((2, 4, 57), dtype=torch.float32)
    out_tensor[:, 0, :6] = torch.tensor([10.0, 20.0, 60.0, 120.0, 0.9, 0.0])

    class _FakeCtx:
        def __init__(self):
            self.addrs = {}
            self.ok = True

        def set_tensor_address(self, name, ptr):
            self.addrs[name] = ptr

        def execute_async_v3(self, stream_ptr):
            calls.append(("v3", stream_ptr, dict(self.addrs)))
            return self.ok

        def execute_async_v2(self, addrs, stream_ptr):
            calls.append(("v2", stream_ptr, list(addrs)))
            return self.ok

    ctx = _FakeCtx()
    in_dummy = torch.empty((2, 3, 96, 128), dtype=torch.float32)
    bindings = {
        "images": SimpleNamespace(dtype=np.float32, shape=(2, 3, 96, 128), data=in_dummy),
        "output0": SimpleNamespace(dtype=np.float32, shape=(2, 4, 57), data=out_tensor),
    }
    trt_be = SimpleNamespace(
        context=ctx,
        bindings=bindings,
        binding_addrs={"images": in_dummy.data_ptr(), "output0": out_tensor.data_ptr()},
        output_names=["output0"],
        dynamic=False,
        is_trt10=trt10,
        fp16=False,
    )

    ad = yp.CudaBatchedYoloPoseAdapter.__new__(yp.CudaBatchedYoloPoseAdapter)
    ad.backend = SimpleNamespace(backend=trt_be)
    ad.device = SimpleNamespace(type="cuda")
    ad.batch_size = 2
    ad.static_hw = (96, 128)
    ad.fp16 = False
    ad._stream = SimpleNamespace(cuda_stream=777, synchronize=lambda: None)
    ad._trt_fast = None

    monkeypatch.setattr(yp.torch.cuda, "is_available", lambda: True)
    fast = ad._ensure_cuda_fast_path()
    assert fast and fast["is_trt10"] is trt10

    x = torch.zeros((2, 3, 96, 128), dtype=torch.float32)
    res = ad._run_backend_on_input(x)
    assert res is out_tensor
    assert len(calls) == 1
    assert calls[0][0] == ("v3" if trt10 else "v2")
    assert calls[0][1] == 777
    if trt10:
        assert calls[0][2]["images"] == x.data_ptr()
        assert calls[0][2]["output0"] == out_tensor.data_ptr()
    else:
        assert calls[0][2] == [x.data_ptr(), out_tensor.data_ptr()]

    # Retorno False debe fallar explícitamente (fail-loud)
    ctx.ok = False
    with pytest.raises(RuntimeError, match="execute_async"):
        ad._run_backend_on_input(x)


# ═══════════════════════════════════════════════════════════════════════════════
#  2. VBallNet GPU Ring Buffer + GPU Peak Decode + Spot Replay + Valid Mask Parity
# ═══════════════════════════════════════════════════════════════════════════════

def _make_vball_trt_stub(monkeypatch, *, trt10=True, h=8, w=12):
    monkeypatch.setattr(vb, "MODEL_H", h)
    monkeypatch.setattr(vb, "MODEL_W", w)
    s = vb._VballNetTrtSession.__new__(vb._VballNetTrtSession)
    s.max_batch = 4
    s.engine_path = Path("v4c.engine")
    s._dynamic_batch = True
    s._is_trt10 = trt10
    s._in_name, s._out_name = "clip", "heatmaps"
    s._in_shape_meta = ("batch", 9, h, w)
    s._out_shape_meta = ("batch", 18, h, w)
    s._in_gpu = torch.empty(4, 9, h, w, dtype=torch.float32)
    s._out_gpu = torch.empty(4, 18, h, w, dtype=torch.float32)
    s._in_pin = torch.empty_like(s._in_gpu)
    s._out_pin = torch.empty_like(s._out_gpu)
    s.device = "cpu"
    s._torch = SimpleNamespace(
        cuda=SimpleNamespace(device=nullcontext, stream=nullcontext),
        empty_like=torch.empty_like,
    )
    s._stream = SimpleNamespace(cuda_stream=99, synchronize=lambda: None)
    s._engine = SimpleNamespace(get_binding_index=lambda name: 0)
    s._valid_mask_gpu = None
    s._valid_mask_empty = False
    s._u8_gpu = None
    s._ring_tmp = None
    s._peak_gpu = None
    s._peak_pin = None
    s._b_idx = None
    s._neg_inf_gpu = None
    s._nan_gpu = None
    s.received = []

    def shape(name, size):
        s.batch = size[0]
        return True

    def execute(stream):
        batch = s._in_gpu[:s.batch].clone()
        s.received.append(batch)
        s._out_gpu.zero_()
        for i, win in enumerate(batch):
            code = round(win[4, 0, 0].item() * 255)
            # Distractor más brillante fuera del ROI (col 0, fila 0)
            s._out_gpu[i, 4, 0, 0] = 0.96
            if code % 5 == 0:
                # Sin balón real en cancha válida (solo distractor fuera del ROI)
                pass
            elif code % 5 == 1:
                # Pico en esquina interior válida con vecinos asimétricos
                s._out_gpu[i, 4, 3, 5] = 0.88
                s._out_gpu[i, 4, 3, 4] = 0.35
                s._out_gpu[i, 4, 3, 6] = 0.52
                s._out_gpu[i, 4, 2, 5] = 0.40
                s._out_gpu[i, 4, 4, 5] = 0.48
                s._out_gpu[i, 13, 3, 5] = 0.017
            elif code % 5 == 2:
                # Pico en borde derecho (x = w - 1)
                s._out_gpu[i, 4, 4, w - 1] = 0.77
                s._out_gpu[i, 4, 4, w - 2] = 0.41
                s._out_gpu[i, 13, 4, w - 1] = 0.012
            elif code % 5 == 3:
                # NaN en heatmap -> debe descartar igual que CPU
                s._out_gpu[i, 4, 3, 6] = float("nan")
            else:
                # Pico normal
                s._out_gpu[i, 4, 5, 7] = 0.63
                s._out_gpu[i, 13, 5, 7] = 0.021
        return True

    def execute_v2(bindings, stream):
        return execute(stream)

    s._context = SimpleNamespace(
        set_input_shape=shape, set_binding_shape=shape,
        set_tensor_address=lambda *a: None,
        execute_async_v3=execute, execute_async_v2=execute_v2,
    )
    # Stub compartido entre múltiples instancias de VballNetPredictor en el mismo test.
    s.close = lambda: None
    monkeypatch.setattr(vb, "_VballNetTrtSession", lambda *a, **kw: s)
    return s


def test_vballnet_compact_default_on_and_gpu_ring_decode_bit_exact_with_valid_mask_and_replay(monkeypatch):
    """Paridad bit-exacta entre ruta base (CPU postproc) y anillo GPU + GPU peak decode con valid_mask y replay_step1."""
    s = _make_vball_trt_stub(monkeypatch, trt10=True, h=8, w=12)
    frames = [np.full((48, 72, 3), i * 3, dtype=np.uint8) for i in range(30)]
    # ROI excluye x=0..2 (donde vive el distractor 0.96 en x=0, y=0)
    poly = [(18, 0), (72, 0), (72, 48), (18, 48)]

    # 1) Por defecto (sin variable de entorno) compact está ACTIVO
    monkeypatch.delenv("CLARA_VBALLNET_COMPACT", raising=False)
    p_def = vb.VballNetPredictor(
        "v4c.onnx", model_contract=vb.CONTRACT_V4C_PROB9_RADIUS9,
        batch_size=4, use_trt=True, verbose=False,
    )
    assert p_def._compact is True
    p_def.close()

    # 2) Comparar compact=0 (ruta base CPU) vs compact=1 (anillo GPU + GPU peak decode) con valid_mask
    def run_all(compact_val, chunks):
        monkeypatch.setenv("CLARA_VBALLNET_COMPACT", str(compact_val))
        s.received.clear()
        p = vb.VballNetPredictor(
            "v4c.onnx", model_contract=vb.CONTRACT_V4C_PROB9_RADIUS9,
            batch_size=4, use_trt=True, verbose=False,
        )
        p.set_valid_region(poly, 72, 48)
        assert p.warmup()
        dets = []
        pos = 0
        for sz in chunks:
            per = p.update_batch(frames[pos:pos + sz], list(range(pos, pos + sz)))
            for lst in per:
                dets.extend(lst)
            pos += sz
        p.close()
        return dets, torch.cat(s.received), p

    chunks = (4, 4, 4, 3, 2, 4, 4, 1, 4)
    ref_dets, ref_in, _ = run_all(0, chunks)
    gpu_dets, gpu_in, p_gpu = run_all(1, chunks)
    assert torch.equal(ref_in, gpu_in)
    assert ref_dets == gpu_dets
    assert len(gpu_dets) > 0
    # Nunca debe aceptar el distractor x=0 fuera del ROI
    assert all(d["x"] >= 18.0 for d in gpu_dets)

    # 3) Verificar reanudación tras Spot checkpoint (`replay_step1` -> `update_batch` compacto)
    monkeypatch.setenv("CLARA_VBALLNET_COMPACT", "1")
    s.received.clear()
    p_res = vb.VballNetPredictor(
        "v4c.onnx", model_contract=vb.CONTRACT_V4C_PROB9_RADIUS9,
        batch_size=4, use_trt=True, verbose=False,
    )
    p_res.set_valid_region(poly, 72, 48)
    assert p_res.warmup()
    resume_at = 14
    dets_by_admitted = {}
    for d in ref_dets:
        dets_by_admitted[d["frame"] + 4] = [d]
    for i in range(resume_at):
        p_res.replay_step1(
            frames[i], i, dets_by_admitted.get(i, []),
            materialize_pixels=(i >= resume_at - 9),
        )
    resumed_dets = [d for d in ref_dets if d["frame"] + 4 < resume_at]
    for start in range(resume_at, len(frames), 4):
        end = min(start + 4, len(frames))
        per = p_res.update_batch(frames[start:end], list(range(start, end)))
        for lst in per:
            resumed_dets.extend(lst)
    p_res.close()
    assert resumed_dets == ref_dets


def test_vballnet_empty_valid_mask_returns_no_detections(monkeypatch):
    _make_vball_trt_stub(monkeypatch, trt10=True, h=8, w=12)
    monkeypatch.setenv("CLARA_VBALLNET_COMPACT", "1")
    p = vb.VballNetPredictor(
        "v4c.onnx", model_contract=vb.CONTRACT_V4C_PROB9_RADIUS9,
        batch_size=4, use_trt=True, verbose=False,
    )
    # Polígono totalmente fuera de la imagen -> máscara vacía
    p.set_valid_region([(-100, -100), (-50, -100), (-50, -50), (-100, -50)], 72, 48)
    frames = [np.full((48, 72, 3), i * 3 + 1, dtype=np.uint8) for i in range(12)]
    out = []
    for start in range(0, 12, 4):
        for lst in p.update_batch(frames[start:start + 4], list(range(start, start + 4))):
            out.extend(lst)
    p.close()
    assert out == []


# ═══════════════════════════════════════════════════════════════════════════════
#  3. Doble-Buffer `yprep`/`bprep` en `_ordered_inference` (paridad y cero deadlocks)
# ═══════════════════════════════════════════════════════════════════════════════

def test_ordered_inference_async_prep_parity_and_no_deadlock_on_errors():
    frames = [np.full((32, 48, 3), i, dtype=np.uint8) for i in range(14)]
    slots_in_use = {"y": 0, "b": 0}
    lock = threading.Lock()
    threads = {"yprep": set(), "yolo": set(), "assoc": set(), "bprep": set(), "ball": set()}

    def y_prep(batch, abort_ev):
        threads["yprep"].add(threading.get_ident())
        with lock:
            slots_in_use["y"] += 1
        return SimpleNamespace(batch=batch, released=False)

    def y_rel(prep):
        if not prep.released:
            prep.released = True
            with lock:
                slots_in_use["y"] -= 1

    def y_fwd(prep):
        threads["yolo"].add(threading.get_ident())
        try:
            return [int(f[0, 0, 0]) for f in prep.batch], 0.002
        finally:
            y_rel(prep)

    def y_assoc(preds, batch):
        threads["assoc"].add(threading.get_ident())
        return [SimpleNamespace(orig_img=img, pred=p) for img, p in zip(batch, preds)], 0.001

    def b_prep(batch, abort_ev):
        threads["bprep"].add(threading.get_ident())
        if int(batch[0][0, 0, 0]) == 12:
            time.sleep(.03)  # El generador puede terminar antes que el último lote de balón.
        with lock:
            slots_in_use["b"] += 1
        return SimpleNamespace(batch=batch, n=len(batch), released=False)

    def b_rel(prep):
        if not prep.released:
            prep.released = True
            with lock:
                slots_in_use["b"] -= 1

    def b_run(prep, start_idx):
        threads["ball"].add(threading.get_ident())
        try:
            return [[start_idx + j] for j in range(prep.n)], 0.002
        finally:
            b_rel(prep)

    it = iter(frames)
    rows = list(
        clara._ordered_inference(
            SimpleNamespace(get=it.__next__),
            len(frames),
            4,
            y_fwd,
            lambda img, i: ([i], 0.001),
            1,
            finish_track=y_assoc,
            detect_ball_batch=b_run,
            prepare_track=y_prep,
            release_track=y_rel,
            prepare_ball_batch=b_prep,
            release_ball_batch=b_rel,
        )
    )
    assert len(rows) == len(frames)
    assert slots_in_use == {"y": 0, "b": 0}
    assert len(set().union(*threads.values())) == 5
    for i, (idx, img, res, fut, _, _, _) in enumerate(rows):
        assert idx == i and img is frames[i] and res.pred == i
        assert fut.result()[0] == [i]

    # Fallo en cada etapa debe propagar rápido (<3s) sin deadlock ni fuga de slots
    for stage in ("yprep", "yolo", "assoc", "bprep", "ball"):
        slots_in_use["y"] = 0
        slots_in_use["b"] = 0
        it_err = iter(frames)

        def _yp(batch, abort_ev, st=stage):
            if st == "yprep":
                raise RuntimeError("boom yprep")
            return y_prep(batch, abort_ev)

        def _yf(prep, st=stage):
            if st == "yolo":
                y_rel(prep)
                raise RuntimeError("boom yolo")
            return y_fwd(prep)

        def _ya(preds, batch, st=stage):
            if st == "assoc":
                raise RuntimeError("boom assoc")
            return y_assoc(preds, batch)

        def _bp(batch, abort_ev, st=stage):
            if st == "bprep":
                raise RuntimeError("boom bprep")
            return b_prep(batch, abort_ev)

        def _br(prep, start_idx, st=stage):
            if st == "ball":
                b_rel(prep)
                raise RuntimeError("boom ball")
            return b_run(prep, start_idx)

        t0 = time.perf_counter()
        with pytest.raises(RuntimeError, match=f"boom {stage}"):
            for _, _, _, fut, _, _, _ in clara._ordered_inference(
                SimpleNamespace(get=it_err.__next__),
                len(frames),
                4,
                _yf,
                lambda img, i: ([i], 0.001),
                1,
                finish_track=_ya,
                detect_ball_batch=_br,
                prepare_track=_yp,
                release_track=y_rel,
                prepare_ball_batch=_bp,
                release_ball_batch=b_rel,
            ):
                if fut is not None:
                    fut.result()
        assert time.perf_counter() - t0 < 3.0
        assert slots_in_use == {"y": 0, "b": 0}, f"Fuga de slots tras error en {stage}: {slots_in_use}"


# ═══════════════════════════════════════════════════════════════════════════════
#  4. IndexedByteTracker Vectorized Kalman Parity + Checkpoint + Main-Loop Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def test_indexed_bytetrack_vectorized_kalman_exact_parity_and_checkpoint():
    from ultralytics.trackers.byte_tracker import BYTETracker

    cfg = {
        "tracker_type": "bytetrack",
        "track_high_thresh": 0.30,
        "track_low_thresh": 0.15,
        "new_track_thresh": 0.50,
        "track_buffer": 45,
        "match_thresh": 0.80,
        "fuse_score": True,
    }
    rng = np.random.default_rng(101)
    n_det = 24
    frames_arr = []
    for f in range(120):
        arr = np.zeros((n_det, 6), dtype=np.float32)
        for j in range(n_det):
            # Simular movimiento, oclusión breve y detecciones de baja confianza
            if f in (30, 31, 32) and j in (2, 7):
                conf = 0.05
            elif f in (55, 56) and j == 4:
                conf = 0.22  # segunda asociación (low thresh)
            else:
                conf = 0.82 + float(rng.uniform(-0.08, 0.12))
            x = 60.0 + j * 70.0 + f * 1.4 + float(rng.normal(0.0, 1.2))
            y = 280.0 + (j % 3) * 110.0 + float(rng.normal(0.0, 1.0))
            arr[j] = [x, y, x + 54.0, y + 165.0, conf, 0.0]
        frames_arr.append(arr)

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # Referencia: BYTETracker puro de Ultralytics
    ref_trk = BYTETracker(args=SimpleNamespace(**cfg))
    ref_outs = [ref_trk.update(yp._IndexedBoxes(a, (1080, 1920)), img) for a in frames_arr]

    # Candidato: IndexedByteTracker con actualización Kalman vectorizada por bloques
    fast_trk = yp._build_indexed_tracker(cfg)
    fast_outs = [fast_trk.update(yp._IndexedBoxes(a, (1080, 1920)), img) for a in frames_arr]

    for f, (r, c) in enumerate(zip(ref_outs, fast_outs)):
        assert r.shape == c.shape, f"Forma distinta en frame {f}"
        if len(r):
            # Mismos IDs exactos (col 4) y coordenadas idénticas (<1e-5 en float32)
            assert np.array_equal(r[:, 4], c[:, 4]), f"IDs distintos en frame {f}"
            assert np.allclose(r[:, :4], c[:, :4], atol=1e-4), f"Cajas distintas en frame {f}"

    # Verificar snapshot + restore de spot_checkpoint sobre IndexedByteTracker
    snap = spot_checkpoint.snapshot(fast_trk, len(frames_arr), False)
    restored = yp._build_indexed_tracker(cfg)
    spot_checkpoint.restore(restored, snap)
    next_arr = frames_arr[-1].copy()
    next_arr[:, 0] += 1.4
    next_arr[:, 2] += 1.4
    out_orig = fast_trk.update(yp._IndexedBoxes(next_arr, (1080, 1920)), img)
    out_rest = restored.update(yp._IndexedBoxes(next_arr, (1080, 1920)), img)
    assert np.array_equal(out_orig, out_rest)


def test_main_loop_helpers_polygon_cache_unpack_boxes_and_gcp_compact_scripts():
    poly_int = np.array([[100, 100], [1800, 100], [1850, 1000], [50, 1000]], dtype=np.int32)
    poly_f32 = clara._prepare_polygon_f32(poly_int)
    assert poly_f32.dtype == np.float32 and poly_f32.shape == (4, 1, 2)
    assert clara._prepare_polygon_f32(poly_f32) is poly_f32
    for pt in ((500, 500), (10, 10), (1820, 990), (100, 100)):
        assert clara.point_in_polygon(pt[0], pt[1], poly_int) is clara.point_in_polygon(pt[0], pt[1], poly_f32)

    # _unpack_result_boxes con Boxes de Ultralytics (6 cols sin track y 7 cols con track)
    from ultralytics.engine.results import Boxes
    b6 = Boxes(torch.tensor([[10., 20., 30., 80., 0.9, 0.]]), (1080, 1920))
    cls6, xyxy6, confs6, ids6 = clara._unpack_result_boxes(b6)
    assert cls6 == [0] and ids6 == [None] and confs6 == pytest.approx([0.9])
    assert np.allclose(xyxy6, [[10., 20., 30., 80.]])

    b7 = Boxes(torch.tensor([[10., 20., 30., 80., 12., 0.85, 0.]]), (1080, 1920))
    cls7, xyxy7, confs7, ids7 = clara._unpack_result_boxes(b7)
    assert cls7 == [0] and ids7 == [12] and confs7 == pytest.approx([0.85])
    assert np.allclose(xyxy7, [[10., 20., 30., 80.]])

    # Scripts GCP exportan CLARA_VBALLNET_COMPACT=1 por defecto
    for rel in ("scripts/gcp/launch_match_l4_max.sh", "scripts/gcp/launch_match_g2_24.sh"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert 'CLARA_VBALLNET_COMPACT="${CLARA_VBALLNET_COMPACT:-1}"' in text

    # GC debe seguir habilitado en el entorno normal
    assert gc.isenabled()


def test_spot_replay_compact_then_single_preserves_fp32_history(monkeypatch):
    session = _make_vball_trt_stub(monkeypatch)
    monkeypatch.setenv("CLARA_VBALLNET_COMPACT", "1")
    p = vb.VballNetPredictor("v4c.onnx", model_contract=vb.CONTRACT_V4C_PROB9_RADIUS9,
                             batch_size=4, use_trt=True, verbose=False)
    try:
        frames = [np.full((48, 72, 3), i, np.uint8) for i in range(17)]
        p._planes_u8.fill(0)
        for i in range(12):
            p.replay_step1(frames[i], i, [], materialize_pixels=i >= 3)
        p.update_batch(frames[12:16], list(range(12, 16)))
        p.update(frames[16], 16)
        assert (session.received[-1][0, :, 0, 0] * 255).round().tolist() == list(range(8, 17))
        p._supports_dynamic_batch = False
        with pytest.raises(ValueError, match="lote fijo"):
            p.update_prepared_batch(p.prepare_batch(frames[:4]), list(range(4)))
    finally:
        p.close()
