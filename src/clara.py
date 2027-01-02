"""
CLARA v0.8 — Multimodal scouting + auto-calibracion
Tentáculo de visión por computadora de LUCIA · Las Chispas.

Fusión v0.8 (ROI de jugadoras + parche del balón + reconstrucción):
  - ROI de jugadoras: el punto de pie se valida en PÍXELES contra el polígono
    de cancha proyectado por la homografía (court_roi_polygon). Descarta
    público/banca que is_in_court() deja pasar porque la homografía extiende
    el plano del piso.
  - Parche del balón: el balón vuela ENCIMA del piso, así que NO se filtra por
    su proyección a cancha (un balón aéreo "aterriza" fuera de línea y el
    filtro viejo mataba ~96% de lo detectado). Se filtra en PÍXELES contra la
    cancha-en-imagen estirada hacia arriba (ball_valid_region). Cada detección
    conserva img_x/img_y; filter_ball_tracks agrupa por píxeles.
  - UNIFICADO: un solo point_in_polygon (cv2) sirve a jugadoras y balón.
    Antes había point_in_roi (cv2) y point_in_polygon (ray-casting) duplicados.
  - ball_detection_rate con denominador honesto (frames realmente evaluados).
  - JSON: ball_track (detecciones reales) + ball_track_reconstructed
    (trayectoria densa por vuelo; ver ball_trajectory.py). Reconstrucción NO
    infla el score — recall y calidad se miden sobre detecciones reales.

Cambios v0.5.1 → v0.6:
  - INTEGRACIÓN: VballNet (TrackNetV4) como detector de balón opcional
    Motion-based, ~70% recall sin entrenamiento en gyms nuevos
  - INTEGRACIÓN: single-pass YOLO26x-pose para keypoints COCO-17 de jugadoras
    17 puntos COCO, análisis biomecánico básico
  - Mantiene compatibilidad con clara_balon_v1.pt (YOLO custom)

Selectores de detector de balón:
  --ball-detector yolo       (default — usa YOLO26 base, clase 32, o --ball-model)
  --ball-detector vballnet   (usa modelo VballNet ONNX, requiere --vballnet-model)
  --ball-detector rfdetr     (requiere --ball-model .pth de una clase de balón)

Selectores de pose:
  --pose yolo      (YOLO26x-pose single-pass GPU + CPU post-processing, 17 pts COCO)
  --pose rfdetr    (opt-in RF-DETR Keypoint Preview en PyTorch FP32, 17 pts COCO)
  --pose none      (solo bounding boxes)
"""
import cv2
import gc
import numpy as np
import bisect
import hashlib
import inspect
import json
import os
import re
import shutil
import tempfile
import argparse
import heapq
import sys
import time
import queue
import threading
import yaml
from concurrent.futures import ThreadPoolExecutor
from numbers import Real
from pathlib import Path
from collections import defaultdict, Counter, deque
from ultralytics import YOLO

import device_utils
import player_tracking
from radio_embedder import RADIO_MODEL, make_embedder
from spot_checkpoint import Bucket, CheckpointError, Journal, image_identity
import court_constants
from court_refinement import compatible_frame, refine_calibration, refit_homography_from_marks

# Reconstrucción de trayectoria del balón (rellena los huecos de VballNet por
# vuelo, en espacio de imagen). Módulo propio, sólo depende de numpy.
from ball_trajectory import reconstruct_trajectory

# En consolas Windows (cp1252) los caracteres de caja (┌─│), ✓, ⏳, ★ del banner
# revientan stdout con UnicodeEncodeError. Forzar utf-8 hace que CLARA corra
# igual en una PowerShell normal, no solo redirigida a archivo.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ============================================================
#  CONSTANTES
# ============================================================
PAL_BONE = (208, 224, 232)
PAL_OXBLOOD = (40, 40, 165)
PAL_OK = (122, 156, 90)
PAL_DARK = (84, 79, 68)
PAL_WARN = (60, 156, 220)
PAL_BALL = (60, 220, 230)
PAL_REJECT = (60, 60, 165)


# ── Región de validez del balón en píxeles ──────────────────
# La homografía describe el piso. Para el balón en vuelo usamos la posición
# en la imagen y admitimos toda la altura visible sobre la cancha.
BALL_SIDE_MARGIN_FRAC = 0.03   # margen lateral e inferior relativo al ancho y alto
BALL_MAX_JUMP_PX_PER_FRAME = 0.09  # salto máximo del balón entre frames,
                                   # fracción del ancho. Escala con el gap
                                   # temporal dentro de filter_ball_tracks.


# ── Clasificación de rechazos y zonas válidas para compute_quality_score ──
# `filtrado` (15 pts) mide la limpieza de las detecciones en cancha/candidatas,
# no qué tan lleno está el gimnasio. Por eso separamos explícitamente:
#   - SCENE_REJECTION_KEYS (exclusiones esperadas de escena/entorno):
#       * fg_outside_roi        : personas fuera del polígono de cancha (gradas,
#                                 banca, entrenadores, árbitros, otra cancha).
#       * fg_occluder_edge      : oclusores recortados en el borde inferior
#                                 frente al tripié (espectadores/niños).
#       * fg_occluder_oversized : transeúntes sobredimensionados frente al lente.
#       * fg_at_edge, fg_too_large, fg_below_horizon : alias históricos
#                                 presentes en scouting_data.json previos.
#   - Rechazos de calidad/artefacto (cualquier otra clave, p.ej.
#     `ball_physics_outlier`, `ball_isolated`, o futuros rechazos de baja
#     confianza / cajas inválidas / tracks cortos): SÍ penalizan `filtrado`.
SCENE_REJECTION_KEYS = frozenset({
    "fg_outside_roi",
    "fg_occluder_edge",
    "fg_occluder_oversized",
    # Alias históricos de classify_detection (retrocompat con JSONs previos)
    "fg_at_edge",
    "fg_too_large",
    "fg_below_horizon",
})

# Zonas FIVB válidas emitidas por zone_for_court_pos(). Evita que claves
# desconocidas o fuera de cancha inflen la cobertura en la submetrica `zonas`.
VALID_HALF_COURT_ZONES = frozenset(f"A{i}" for i in range(1, 7))
VALID_FULL_COURT_ZONES = frozenset(
    f"{side}{i}" for side in ("A", "B") for i in range(1, 7)
)


# ============================================================
#  GEOMETRÍA
# ============================================================
def validate_calibration(cal, source="cal.json", frame=None, max_reproj_px=None):
    """Valida que el dict de calibración traiga lo que clara necesita.

    Lo escriben 6 generadores distintos (setup_calibration, calibrate_assisted,
    court_segmentation, court_keypoints, court_motion_calibration, SAM); un
    cal.json editado a mano con un typo moría más abajo con un KeyError
    críptico. Aquí falla con un RuntimeError accionable ANTES de tocar el video.
    """
    required = ("homography_matrix", "court_size_m", "pixels_per_meter")
    missing = [k for k in required if k not in cal]
    if missing:
        raise RuntimeError(
            f"Calibración inválida ({source}): faltan las claves {missing}. "
            "Regenera el cal.json (setup_calibration.py / calibrate_assisted.py "
            "/ auto-cal) o corrige el typo.")
    if frame is not None and not compatible_frame(cal, frame):
        raise RuntimeError(
            f"Calibración incompatible con los {frame.shape[1]}x{frame.shape[0]} píxeles del video "
            f"({source}). Usa las marcas de la resolución procesada.")
    hm = cal["homography_matrix"]
    if not (isinstance(hm, (list, tuple)) and len(hm) == 3
            and all(isinstance(r, (list, tuple)) and len(r) == 3 for r in hm)):
        raise RuntimeError(
            f"Calibración inválida ({source}): homography_matrix debe ser 3x3.")
    if not all(isinstance(v, (int, float)) and np.isfinite(v)
               for r in hm for v in r):
        # NaN/Inf pasan el chequeo de forma pero envenenan TODAS las
        # proyecciones aguas abajo en silencio (is_in_court los filtra sin
        # avisar y la corrida sale "vacía" sin explicación).
        raise RuntimeError(
            f"Calibración inválida ({source}): homography_matrix contiene "
            "valores no finitos (NaN/Inf). Regenera el cal.json.")
    cs = cal["court_size_m"]
    if not (isinstance(cs, (list, tuple)) and len(cs) == 2):
        raise RuntimeError(
            f"Calibración inválida ({source}): court_size_m debe ser "
            "[ancho, largo] en metros (p.ej. [9, 18]).")
    if not all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
               and np.isfinite(v) and v > 0 for v in cs):
        raise RuntimeError(f"Calibración inválida ({source}): court_size_m requiere medidas finitas positivas.")
    ppm = cal["pixels_per_meter"]
    if (not isinstance(ppm, (int, float, np.integer, np.floating)) or isinstance(ppm, bool)
            or not np.isfinite(ppm) or ppm <= 0):
        raise RuntimeError(
            f"Calibración inválida ({source}): pixels_per_meter debe ser > 0.")

    # Gate GEOMÉTRICO (no solo la forma del JSON): homografía invertible y bien
    # condicionada, court_size_m consistente con half_court, net_y en rango y
    # —si hay pixel_corners— error de reproyección bajo. Con `frame` además mide
    # la alineación de líneas interiores (A3: en media cancha una cal rotada 90°
    # proyecta la línea de ataque sobre una banda equivocada → interior baja).
    ok, reason, m = court_constants.validate_geometry(
        cal, frame=frame, max_reproj_px=max_reproj_px)
    if not ok:
        raise RuntimeError(
            f"Calibración inválida ({source}): {reason}. Regenera la cal "
            "(auto-cal / MIRA) o corrige el cal.json.")
    if m.get("reprojection_error_px") is not None:
        extra = f", interior={m['interior']}" if "interior" in m else ""
        if m.get("marked_max_residual_px") is not None:
            extra += f", marcas_max={m['marked_max_residual_px']}px"
        print(f"[cal] gate geométrico OK — reproyección "
              f"{m['reprojection_error_px']}px{extra}")
    if m.get("marked_residual_warn"):
        print(
            f"⚠ [cal] residual elevado en marca '{m.get('marked_worst_point')}' "
            f"({m.get('marked_max_residual_px')}px, RMS={m.get('marked_rms_px')}px) "
            "— corre `python src/cal_diagnose.py` para revisar ese clic."
        )
    if m.get("interior_warn"):
        if cal.get("half_court", False):
            print("⚠ [cal] alineación de líneas interiores BAJA en MEDIA cancha — "
                  "posible orientación/rotación 90° equivocada. Verifica el QC o "
                  "pasa --net-side {far,near}.")
        else:
            print("⚠ [cal] alineación de líneas interiores BAJA — verifica el QC "
                  "(la cancha proyectada debe pegar con las líneas reales).")
    return m


def prepare_calibration(cal, source, frame, max_reproj, *, track_court):
    """Valida el ancla una sola vez. La cámara fija conserva su H durante todo el video."""
    cal = refit_homography_from_marks(dict(cal))
    gate = validate_calibration(cal, source=source, frame=frame, max_reproj_px=max_reproj)
    if track_court and cal.get("marked_points"):
        cal, gate = refine_calibration(cal, frame, gate, max_reproj)
        audit = gate["points_lines"]
        print(f"[cal] Puntos y líneas · {audit['decision']} · "
              f"revisar {audit.get('review') or 'sin sugerencia'}", flush=True)
    gate.update(track_court=bool(track_court), homography_matrix=cal["homography_matrix"])
    if track_court:
        gate["reference_frame"] = 0
    print(f"[cal] Cámara {'dinámica' if track_court else 'fija'} · "
          f"{len(cal.get('marked_points') or [])} marcas · "
          f"RMS imagen {gate.get('marked_rms_px', 'N/D')} px", flush=True)
    return cal, gate



def project(H, x, y, *, w_sign=None):
    """Proyecta un solo punto usando la homografía H (numpy 3x3).
    Valida denominador proyectivo (singularidad, NaN/Inf y signo opuesto al
    plano de cancha ⇒ punto sobre el horizonte / detrás de la cámara).
    Devuelve (None, None) si el punto no es proyectable — nunca (0.0, 0.0)."""
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    if w != w or abs(w) < 1e-9 or not np.isfinite(w):
        return (None, None)
    if w_sign is not None and (w * w_sign) <= 0.0:
        return (None, None)
    u = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w
    v = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w
    if not (np.isfinite(u) and np.isfinite(v)):
        return (None, None)
    return (float(u), float(v))


def project_batch(H, pts, *, w_sign=None):
    """Proyecta múltiples puntos (N, 2) usando la homografía H en float64.
    Puntos sobre el horizonte (w * w_sign <= 0) o singulares (|w| < 1e-9)
    devuelven (NaN, NaN) en lugar de explotar o envolver detrás de cámara."""
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    Hm = np.asarray(H, dtype=np.float64)
    x = arr[:, 0]
    y = arr[:, 1]
    w = Hm[2, 0] * x + Hm[2, 1] * y + Hm[2, 2]
    bad = (~np.isfinite(w)) | (np.abs(w) < 1e-9)
    if w_sign is not None:
        bad |= (w * float(w_sign)) <= 0.0
    safe_w = np.where(bad, 1.0, w)
    u = (Hm[0, 0] * x + Hm[0, 1] * y + Hm[0, 2]) / safe_w
    v = (Hm[1, 0] * x + Hm[1, 1] * y + Hm[1, 2]) / safe_w
    out = np.column_stack((u, v))
    out[bad] = np.nan
    return out


def _player_ground_point(box, kp_xy=None, kp_conf=None, idx=0,
                         min_ankle_conf=0.45):
    """Estima el punto de contacto con el piso (px) de una jugadora.

    Cuando la pose COCO-17 trae tobillos confiables (15/16) en el tercio
    inferior de una postura de pie, usa el centro horizontal de los tobillos
    (inmune a brazos extendidos lateralmente) combinado con el borde inferior
    de la pisada (`y2`). Si los tobillos faltan, están ocluidos o la caja es
    una plancha horizontal (`w > 1.15 * h`), cae limpiamente a `((x1+x2)/2, y2)`.
    """
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    default_pt = ((x1 + x2) * 0.5, y2)
    if (kp_xy is None or kp_conf is None or bh <= 1.0 or bw <= 1.0
            or bw > 1.15 * bh or idx < 0
            or idx >= min(len(kp_xy), len(kp_conf))):
        return default_pt
    pts = kp_xy[idx]
    confs = kp_conf[idx]
    if min(len(pts), len(confs)) <= 16:
        return default_pt
    y_floor_band = y1 + 0.65 * bh
    x_pad = 0.10 * bw
    ankles = []
    for k in (15, 16):
        c = float(confs[k])
        ax, ay = float(pts[k][0]), float(pts[k][1])
        if (c >= min_ankle_conf
                and np.isfinite(ax) and np.isfinite(ay)
                and (x1 - x_pad) <= ax <= (x2 + x_pad)
                and y_floor_band <= ay <= (y2 + 0.05 * bh)):
            ankles.append((ax, ay))
    if not ankles:
        return default_pt
    foot_x = float(sum(a[0] for a in ankles) / len(ankles))
    # Conserva y2 (suela) si está cerca del tobillo más bajo; si los tobillos
    # están bien resueltos, mantiene anclaje vertical exacto sin inventar altura.
    return (foot_x, y2)


class HomographyHistory:
    """Historial compacto e inmutable de la homografía efectiva por frame.

    Solo almacena instantáneas 3x3 float64 de solo lectura cuando H cambia
    (jamás retiene frames de video). Permite proyectar detecciones tardías de
    VballNet, replay de caché y puntos post-Kalman/interpolados con la H real
    del frame fuente correspondiente cuando `--track-court` está activo.
    """
    def __init__(self, base_H):
        base = np.array(base_H, dtype=np.float64, copy=True)
        base.flags.writeable = False
        self._base = base
        self._frames = []
        self._matrices = []

    def record(self, frame_idx, H_mat):
        fidx = int(frame_idx)
        arr = np.asarray(H_mat, dtype=np.float64)
        if self._matrices and np.array_equal(self._matrices[-1], arr):
            return
        if self._frames and fidx < self._frames[-1]:
            raise ValueError(
                f"HomographyHistory requiere frames no decrecientes ({fidx} < {self._frames[-1]})"
            )
        snap = arr.copy()
        snap.flags.writeable = False
        if self._frames and fidx == self._frames[-1]:
            self._matrices[-1] = snap
        else:
            self._frames.append(fidx)
            self._matrices.append(snap)

    def get(self, frame_idx):
        if not self._frames:
            return self._base
        idx = bisect.bisect_right(self._frames, int(frame_idx)) - 1
        if idx < 0:
            return self._matrices[0]
        return self._matrices[idx]

    @property
    def snapshot_count(self):
        return len(self._matrices) if self._matrices else 1


class AsyncFrameReader:
    def __init__(self, video_path, queue_size=64):
        """Hilo productor industrial con Backpressure para evitar desborde de RAM."""
        self.cap = cv2.VideoCapture(str(video_path))
        self.q = queue.Queue(maxsize=queue_size)
        self.stopped = threading.Event()
        self.error = None
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.thread = threading.Thread(target=self._produce, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _put(self, frame):
        while not self.stopped.is_set():
            try:
                self.q.put(frame, timeout=0.1)
                return
            except queue.Full:
                pass

    def _produce(self):
        # No mantener un cerrojo del consumidor durante la decodificación.
        try:
            while not self.stopped.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    break
                self._put(frame)
        except Exception as exc:
            self.error = exc
        finally:
            self._put(None)

    def get(self):
        frame = self.q.get()
        if frame is None and self.error is not None:
            raise self.error
        return frame

    def _drain_queue(self):
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def stop(self):
        self.stopped.set()
        self._drain_queue()
        if self.thread.is_alive():
            self.thread.join()
        self._drain_queue()
        cap = getattr(self, "cap", None)
        self.cap = None
        if cap is not None:
            cap.release()


class _BatchBallSlice:
    """Vista por cuadro de un futuro de VBallNet batched (1 forward por lote, sin saltar frames)."""

    __slots__ = ("_fut", "_idx", "_n")

    def __init__(self, fut, idx: int, n: int):
        self._fut = fut
        self._idx = idx
        self._n = max(1, int(n))

    def result(self):
        per_frame, total_dt = self._fut.result()
        return per_frame[self._idx], (total_dt / self._n)


def _ordered_inference(reader, total_frames, group_size, track, detect_ball, ball_stride,
                       *, prepare=None, flush_ball=None, replay=None, finish_track=None,
                       detect_ball_batch=None, prepare_track=None, release_track=None,
                       prepare_ball_batch=None, release_ball_batch=None):
    """Un hilo por modelo con estado y hasta tres grupos en vuelo.

    El consumidor recibe cuadros en orden estricto 0, 1, ..., N-1.
    Cuando `finish_track` se provee (p.ej. `CudaBatchedYoloPoseAdapter`), un 3er
    worker dedicado (`assoc`) ejecuta postprocesado + ByteTrack/Deep OC-SORT en CPU
    (con ReID en GPU 1 en multi-GPU) solapado tanto con el forward GPU 0 del lote
    siguiente (`yolo`) como con VBallNet (`ball`).
    Cuando `prepare_track` / `prepare_ball_batch` se proveen, hilos CPU dedicados
    (`yprep` / `bprep`) preparan el lote `k+1` en slots pinned ping-pong mientras
    la GPU ejecuta el lote `k` (0 ms de espera CPU antes del lanzamiento GPU).
    Cuando `detect_ball_batch` se provee y `ball_stride == 1`, VBallNet procesa el
    lote completo de ventanas deslizantes en una sola llamada GPU sin omitir frames.
    Si `flush_ball` se provee, se ejecuta en el MISMO worker de balón solo tras
    completar todos los cuadros sin error (nunca en corridas parciales/fallidas).
    """
    from contextlib import nullcontext

    pending = deque()
    max_inflight = 3 if (group_size > 1 or finish_track is not None) else 1
    abort_event = threading.Event()
    assoc_ctx = (
        ThreadPoolExecutor(1, thread_name_prefix="clara-assoc")
        if finish_track is not None else nullcontext(None)
    )
    yprep_ctx = (
        ThreadPoolExecutor(1, thread_name_prefix="clara-yprep")
        if (prepare_track is not None and finish_track is not None) else nullcontext(None)
    )
    bprep_ctx = (
        ThreadPoolExecutor(1, thread_name_prefix="clara-bprep")
        if (prepare_ball_batch is not None and detect_ball_batch is not None and ball_stride == 1)
        else nullcontext(None)
    )
    with (
        ThreadPoolExecutor(1, thread_name_prefix="clara-yolo") as yolo,
        ThreadPoolExecutor(1, thread_name_prefix="clara-ball") as ball,
        assoc_ctx as assoc,
        yprep_ctx as yprep,
        bprep_ctx as bprep,
    ):
        try:
            if prepare is not None:
                prepare(yolo, ball)
            start = 0
            if replay is not None:
                start = yield from replay()
            while start < total_frames or pending:
                while start < total_frames and len(pending) < max_inflight:
                    t0 = time.perf_counter()
                    frames = []
                    for i in range(start, min(start + group_size, total_frames)):
                        frame = reader.get()
                        if frame is None:
                            raise RuntimeError(f"Video incompleto: decodificados {i}/{total_frames} frames")
                        frames.append(frame)
                    decode_s = time.perf_counter() - t0
                    if finish_track is not None:
                        if yprep is not None:
                            prep_fut = yprep.submit(prepare_track, frames, abort_event)

                            def _run_prepared_yolo(pf):
                                prep_obj = pf.result()
                                if abort_event.is_set():
                                    if release_track is not None:
                                        release_track(prep_obj)
                                    raise RuntimeError("Inferencia YOLO abortada")
                                return track(prep_obj)

                            fwd_fut = yolo.submit(_run_prepared_yolo, prep_fut)
                        else:
                            fwd_fut = yolo.submit(track, frames)

                        def _chain_assoc(fwd_future, batch_frames):
                            preds, fwd_s = fwd_future.result()
                            results, assoc_s = finish_track(preds, batch_frames)
                            return results, (fwd_s + assoc_s)

                        tracked = assoc.submit(_chain_assoc, fwd_fut, frames)
                    else:
                        tracked = yolo.submit(track, frames)
                        if start == 0 and group_size > 1:
                            # Durante la captura CUDA no se permite otra inferencia en paralelo.
                            tracked.result()
                    if detect_ball_batch is not None and ball_stride == 1 and len(frames) > 1:
                        if bprep is not None:
                            bprep_fut = bprep.submit(prepare_ball_batch, frames, abort_event)

                            def _run_prepared_ball(bpf, batch_start):
                                prep_obj = bpf.result()
                                if abort_event.is_set():
                                    if release_ball_batch is not None:
                                        release_ball_batch(prep_obj)
                                    raise RuntimeError("Inferencia VBallNet abortada")
                                return detect_ball_batch(prep_obj, batch_start)

                            batch_ball_fut = ball.submit(_run_prepared_ball, bprep_fut, start)
                        else:
                            batch_ball_fut = ball.submit(detect_ball_batch, frames, start)
                        balls = [
                            _BatchBallSlice(batch_ball_fut, idx, len(frames))
                            for idx in range(len(frames))
                        ]
                    else:
                        balls = [
                            ball.submit(detect_ball, img, i)
                            if detect_ball is not None and i % ball_stride == 0 else None
                            for i, img in enumerate(frames, start)
                        ]
                    pending.append((start, frames, decode_s, tracked, balls))
                    start += len(frames)

                first, images, decode_s, tracked, balls = pending.popleft()
                results, track_s = tracked.result()
                if len(results) != len(images):
                    raise RuntimeError(f"YOLO devolvió {len(results)} resultados para {len(images)} frames")
                for offset, (img, result, future) in enumerate(zip(images, results, balls)):
                    if (group_size > 1 or finish_track is not None) and getattr(result, "orig_img", img) is not img:
                        raise RuntimeError("YOLO alteró el orden de los frames")
                    yield (first + offset, img, result, future, decode_s / len(images),
                           track_s / len(images), offset == 0)
            if flush_ball is not None:
                ball.submit(flush_ball).result()
        except BaseException:
            abort_event.set()
            raise
        # Al agotar el generador se drenan los trabajos pendientes sin cancelarlos.


class InferenceWorker:
    """Aisla fallos de modelos locales (YOLO, VballNet, Pose) para evitar crashes globales."""
    def __init__(self, executor):
        self.executor = executor

    def safe_submit(self, fn, *args, **kwargs):
        return self.executor.submit(self._wrap_safe, fn, *args, **kwargs)

    @staticmethod
    def _wrap_safe(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            # Registro industrial de errores sin detener el pipeline
            print(f"⚠ [WORKER ERROR] {type(e).__name__}: {e}")
            return None


class InferencePool:
    def __init__(self, max_detections=64):
        """Pre-asignación de buffers float64 para proyección sin asignación por cuadro."""
        self.pts_buffer = np.zeros((max_detections, 2), dtype=np.float64)
        self.out_buffer = np.zeros((max_detections, 2), dtype=np.float64)

    def project_fast(self, H, pts, *, w_sign=None):
        """Versión zero-copy y horizon-safe de project_batch en float64."""
        n = len(pts)
        if n == 0:
            return np.empty((0, 2), dtype=np.float64)
        if n > len(self.pts_buffer):
            return project_batch(H, pts, w_sign=w_sign)

        self.pts_buffer[:n, :] = pts
        x = self.pts_buffer[:n, 0]
        y = self.pts_buffer[:n, 1]
        w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
        bad = (~np.isfinite(w)) | (np.abs(w) < 1e-9)
        if w_sign is not None:
            bad |= (w * float(w_sign)) <= 0.0
        safe_w = np.where(bad, 1.0, w)
        self.out_buffer[:n, 0] = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / safe_w
        self.out_buffer[:n, 1] = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / safe_w
        if np.any(bad):
            self.out_buffer[:n][bad] = np.nan
        return self.out_buffer[:n]


def zone_for_court_pos(x_m, y_m, court_w, court_h, half_court=False, margin=0.0,
                       net_y=0.0):
    if (x_m is None or y_m is None
            or x_m != x_m or y_m != y_m
            or x_m < -margin or x_m > court_w + margin
            or y_m < -margin or y_m > court_h + margin):
        return None
    x_m = max(0, min(court_w, x_m))
    y_m = max(0, min(court_h, y_m))

    if half_court:
        # net_y indica en qué borde está la red (0 o court_h); lo fija la
        # calibración porque no siempre se graba desde el mismo lado. El caso
        # canónico es red en y=0 (jugadora mira hacia -y). Si la red está en
        # y=court_h, rotamos 180° (x e y) para reusar EXACTAMENTE el mismo
        # mapeo: la rotación también espeja izq/der, que es justo lo que cambia
        # cuando se invierte la dirección de ataque.
        if net_y > court_h / 2:
            x_m, y_m = court_w - x_m, court_h - y_m
        front = y_m < court_h / 3
        col = "L" if x_m < court_w / 3 else ("M" if x_m < 2 * court_w / 3 else "R")
        zmap = {("L", True): 4, ("M", True): 3, ("R", True): 2,
                ("L", False): 5, ("M", False): 6, ("R", False): 1}
        return f"A{zmap[(col, front)]}"

    # Cancha completa: respeta net_y explícito si cae estrictamente dentro de
    # (0, court_h); si es 0/None (calibraciones viejas) cae al centro court_h/2.
    split_y = (
        float(net_y)
        if (net_y is not None and net_y == net_y and 0.0 < float(net_y) < float(court_h))
        else float(court_h) / 2.0
    )
    attack_dist = float(court_h) / 6.0  # 3 m desde la red en cancha de 18 m
    if y_m <= split_y:
        side = "A"
        front = (
            y_m > court_h / 3
            if abs(split_y - court_h / 2.0) < 1e-9
            else (split_y - y_m) < attack_dist
        )
    else:
        side = "B"
        front = (
            (court_h - y_m) > court_h / 3
            if abs(split_y - court_h / 2.0) < 1e-9
            else (y_m - split_y) < attack_dist
        )
    col = "L" if x_m < court_w / 3 else ("M" if x_m < 2 * court_w / 3 else "R")
    if side == "A":
        zmap = {("L", True): 4, ("M", True): 3, ("R", True): 2,
                ("L", False): 5, ("M", False): 6, ("R", False): 1}
    else:
        zmap = {("R", True): 4, ("M", True): 3, ("L", True): 2,
                ("R", False): 5, ("M", False): 6, ("L", False): 1}
    return f"{side}{zmap[(col, front)]}"


def is_in_court(cx, cy, cw, ch, margin=0.5):
    return (cx is not None and cy is not None
            and cx == cx and cy == cy
            and -margin <= cx <= cw + margin and -margin <= cy <= ch + margin)


def court_roi_polygon(H, court_w, court_h, ppm, margin_m=2.0):
    """Polígono de la zona de juego en PÍXELES DE IMAGEN (no en cancha).

    Recorta el rectángulo expandido contra el semiplano frente a la cámara
    (`w_inv * sign(w_center) >= eps`) antes de proyectar con H⁻¹, evitando que
    en cámaras bajas/oblicuas una esquina expandida detrás de la cámara produzca
    un polígono retorcido ('moño') que rompa cv2.pointPolygonTest.
    """
    try:
        Hinv = np.linalg.inv(np.array(H, dtype=np.float64))
    except np.linalg.LinAlgError:
        return None
    m = float(margin_m)
    # esquinas de cancha expandidas, en topdown(px)
    corners_px = np.array([
        [-m,            -m],
        [court_w + m,   -m],
        [court_w + m,    court_h + m],
        [-m,             court_h + m],
    ], dtype=np.float64) * float(ppm)
    center_px = np.array([0.5 * court_w * float(ppm), 0.5 * court_h * float(ppm)],
                         dtype=np.float64)
    img_pts = court_constants.clip_court_polygon_to_front_of_camera(
        Hinv, corners_px, center_px
    )
    if img_pts is None or len(img_pts) < 3:
        return None
    return np.round(img_pts).astype(np.int32)


def _prepare_polygon_f32(polygon):
    """Convierte un polígono una sola vez al formato `(N, 1, 2) float32` esperado por OpenCV."""
    if polygon is None:
        return None
    if (
        isinstance(polygon, np.ndarray)
        and polygon.dtype == np.float32
        and polygon.ndim == 3
        and polygon.shape[1:] == (1, 2)
    ):
        return polygon
    return np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)


def _unpack_result_boxes(boxes):
    """Desempaca `(cls, xyxy, confs, ids)` con un solo acceso a `boxes.data` cuando está disponible."""
    data = getattr(boxes, "data", None)
    if data is not None:
        arr = data.detach().cpu().numpy() if hasattr(data, "detach") else np.asarray(data)
        if arr.ndim == 2:
            if arr.shape[1] == 7 and getattr(boxes, "is_track", False):
                return (
                    arr[:, 6].astype(np.int64).tolist(),
                    arr[:, :4],
                    arr[:, 5].tolist(),
                    arr[:, 4].astype(np.int64).tolist(),
                )
            if arr.shape[1] == 6:
                return (
                    arr[:, 5].astype(np.int64).tolist(),
                    arr[:, :4],
                    arr[:, 4].tolist(),
                    [None] * len(arr),
                )
    cls = boxes.cls.int().cpu().tolist()
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().tolist()
    ids = (boxes.id.int().cpu().tolist()
           if getattr(boxes, "id", None) is not None else [None] * len(cls))
    return cls, xyxy, confs, ids


def point_in_polygon(px, py, polygon):
    """True si (px,py) cae dentro del polígono (o si no hay polígono).

    UNIFICADO: única prueba punto-en-polígono de CLARA. La usan tanto el ROI
    de jugadoras (court_roi_polygon — trapecio en perspectiva) como el filtro
    del balón (ball_valid_region — rectángulo). Acepta el polígono
    como np.array (N,2) o lista de (x,y), en float o int. polygon None => sin
    filtro => todo pasa.
    """
    if polygon is None:
        return True
    poly = _prepare_polygon_f32(polygon)
    return cv2.pointPolygonTest(poly, (float(px), float(py)), False) >= 0


def ball_valid_region(cal, frame_h, frame_w):
    """Región del balón desde la cancha hasta el borde superior de la imagen.

    Las esquinas del piso delimitan el ancho de la cancha y el fondo cercano.
    Una defensa alta puede alcanzar el borde superior aunque la cancha ocupe
    solo la parte baja del cuadro. Usamos un rectángulo porque las bandas
    prolongadas se cruzarían en el punto de fuga.

    Parte de pixel_corners de MIRA (las 4 esquinas de la cancha en píxeles).
    Devuelve 4 vértices [(x,y)...] o None si no hay pixel_corners utilizables
    (calibración vieja) — el llamador cae entonces al filtro por proyección.
    """
    pc = cal.get("pixel_corners")
    if not pc or len(pc) != 4:
        return None
    try:
        corners = [(float(x), float(y)) for x, y in pc]
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(v) for c in corners for v in c):
        return None

    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    side = BALL_SIDE_MARGIN_FRAC * frame_w
    bottom_m = BALL_SIDE_MARGIN_FRAC * frame_h

    left = min(xs) - side
    right = max(xs) + side
    y_bottom = max(ys) + bottom_m
    y_top = 0.0

    return [
        (left, y_bottom),    # inferior izq (bajo la línea cercana)
        (right, y_bottom),   # inferior der
        (right, y_top),      # superior der (techo)
        (left, y_top),       # superior izq
    ]


def ball_valid_region_for_homography(cal, frame_h, frame_w, H_base, H_frame):
    """Polígono de validez del balón en píxeles ajustado a la homografía del frame.

    Cuando la cámara es estática (`H_frame is None` o `H_frame == H_base`) delega
    exactamente en `ball_valid_region(cal, frame_h, frame_w)`. En paneo de cámara
    (`--track-court`), remapea `pixel_corners` desde el frame base al frame actual
    vía `inv(H_frame) @ H_base` para que un balón válido sobre la cancha paneada
    no sea descartado por cruzar el borde original del frame 0.
    """
    if (H_frame is None or H_base is None
            or np.array_equal(H_frame, H_base)):
        return ball_valid_region(cal, frame_h, frame_w)
    pc = cal.get("pixel_corners")
    if not pc or len(pc) != 4:
        return None
    try:
        corners = np.asarray([[float(x), float(y)] for x, y in pc], dtype=np.float64)
        if not np.isfinite(corners).all():
            return None
        H_f = np.asarray(H_frame, dtype=np.float64)
        H_0 = np.asarray(H_base, dtype=np.float64)
        M_0_to_f = np.linalg.inv(H_f) @ H_0
        if not np.isfinite(M_0_to_f).all():
            return ball_valid_region(cal, frame_h, frame_w)
        warped = cv2.perspectiveTransform(
            corners.reshape(-1, 1, 2).astype(np.float32),
            M_0_to_f.astype(np.float64),
        ).reshape(-1, 2)
        if not np.isfinite(warped).all():
            return ball_valid_region(cal, frame_h, frame_w)
    except (TypeError, ValueError, np.linalg.LinAlgError, cv2.error):
        return ball_valid_region(cal, frame_h, frame_w)
    return ball_valid_region({"pixel_corners": warped.tolist()}, frame_h, frame_w)


def filter_ball_tracks(detections, stride, frame_w, max_gap=None,
                       max_jump_px_per_frame=None, min_track_len=2):
    """Agrupa detecciones de balón en tracks por cercanía temporal y espacial,
    descarta tracks cortos (FPs aislados: luces, banderines, balones del público).

    Una detección sólo sobrevive si tiene al menos otra dentro de max_gap
    frames Y de un salto en PÍXELES coherente con la velocidad del balón.

    La cercanía espacial se mide en píxeles, NO en metros de cancha: las
    coords de cancha de un balón aéreo son basura (la homografía mapea el
    piso). En píxeles el balón traza un arco suave cuadro a cuadro; un foco
    parpadeando no. El umbral escala con el gap temporal — un balón rápido
    puede saltar mucho entre dos detecciones separadas.
    """
    if len(detections) < min_track_len:
        return []
    if max_gap is None:
        # Un par de strides cubre saltos breves sin pegar tracks no relacionados.
        max_gap = max(stride * 3, 6)
    if max_jump_px_per_frame is None:
        max_jump_px_per_frame = BALL_MAX_JUMP_PX_PER_FRAME * frame_w

    dets = sorted(detections, key=lambda d: d["frame"])
    tracks = []
    current = [dets[0]]
    for d in dets[1:]:
        prev = current[-1]
        gap = d["frame"] - prev["frame"]
        dx = d["img_x"] - prev["img_x"]
        dy = d["img_y"] - prev["img_y"]
        max_jump = max_jump_px_per_frame * max(gap, 1)
        if gap <= max_gap and (dx * dx + dy * dy) ** 0.5 <= max_jump:
            current.append(d)
        else:
            tracks.append(current)
            current = [d]
    tracks.append(current)
    return [d for t in tracks if len(t) >= min_track_len for d in t]


def classify_detection(bbox, frame_h, frame_w, court_horizon_y=None,
                       max_height_ratio=0.55, max_width_ratio=0.28,
                       is_ball=False, edge_reject_height_ratio=0.35,
                       edge_margin_frac=0.04, edge_reject_width_ratio=0.12,
                       edge_min_aspect_ratio=1.35, fg_filter=True):
    """Filtro pre-homografía (funciona calibrado Y sin calibración): descarta
    oclusores en primer plano (espectadores frente al tripié, niños en el borde
    inferior, gente cruzando frente al lente) ANTES del tracking/pose en CPU.

    Reglas para personas (`not is_ball` y `fg_filter=True`):
      a) Oversized foreground passerby: altura > 55% del frame o ancho > 28%
         del frame (imposible para una jugadora en cancha fija).
      b) Bottom-edge foreground crop: `y2 >= (1 - edge_margin_frac) * frame_h`
         (>= 96% del alto) Y cualquiera de:
           - caja ancha o alta (`bbox_w >= 12%` del ancho o `bbox_h >= 35%` del alto),
           - o cabeza/hombros truncados (`bbox_h / max(bbox_w, 1) < 1.35`).
    """
    if is_ball or not fg_filter or frame_h <= 0 or frame_w <= 0:
        return "ok", None

    x1, y1, x2, y2 = bbox
    bbox_h = max(0.0, float(y2) - float(y1))
    bbox_w = max(0.0, float(x2) - float(x1))

    # (b) Persona sobredimensionada pasando frente a la cámara (incluso a media toma)
    if bbox_h / frame_h > max_height_ratio:
        return "fg_occluder_oversized", f"altura {bbox_h/frame_h:.0%}"
    if bbox_w / frame_w > max_width_ratio:
        return "fg_occluder_oversized", f"ancho {bbox_w/frame_w:.0%}"

    # (a) Oclusor recortado en la franja inferior (espectador sentado/niño en borde)
    if float(y2) >= (1.0 - edge_margin_frac) * frame_h:
        if (bbox_w >= edge_reject_width_ratio * frame_w
                or bbox_h >= edge_reject_height_ratio * frame_h):
            return "fg_occluder_edge", (
                f"borde + grande ({bbox_w/frame_w:.0%}w, {bbox_h/frame_h:.0%}h)")
        aspect = bbox_h / max(bbox_w, 1.0)
        if aspect < edge_min_aspect_ratio:
            return "fg_occluder_edge", f"borde + truncado (aspect {aspect:.2f})"

    return "ok", None


# ============================================================
#  DETECCIÓN DE BALÓN VIA VBALLNET
# ============================================================
# ── Cache versionado de la pasada de VballNet ──────────────────
# Se cachea su salida CRUDA (coords en píxeles) a disco junto al video.
# Clave v2: incluye identidad estable del video (nombre, tamaño y SHA-256
# completo), identidad estable del modelo (nombre, tamaño y SHA-256 completo),
# umbral exacto, stride de entrada, paso de predicción (1 o 3) y versión de
# preprocesamiento/decodificador. La calibración queda FUERA de la clave: la
# proyección a cancha y el filtro de polígono se rehacen al cargar. Cualquier
# entrada vieja, corrupta o ambigua se invalida limpiamente.

VBALLNET_CACHE_VERSION = 2
_DEFAULT_VBALLNET_PREPROC_VER = "vballnet_gray_area_fp32_subpix_v2"


def _get_vballnet_preproc_version():
    vb_mod = sys.modules.get("ball_vballnet")
    if vb_mod is not None:
        ver = getattr(vb_mod, "PREPROC_DECODER_VERSION", None)
        if ver:
            return str(ver)
    try:
        import ball_vballnet as _vb
        ver = getattr(_vb, "PREPROC_DECODER_VERSION", None)
        if ver:
            return str(ver)
    except Exception:
        pass
    return _DEFAULT_VBALLNET_PREPROC_VER


def _hash_file_sha256_and_size(path):
    """Devuelve `(sha256_hex, size_bytes)` si `path` es archivo regular, o `(None, None)`."""
    if not path:
        return None, None
    p = Path(path)
    try:
        if not p.is_file():
            return None, None
        h = hashlib.sha256()
        size = 0
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                size += len(chunk)
                h.update(chunk)
        return h.hexdigest(), int(size)
    except OSError:
        return None, None


def _is_valid_sha256_hex(val):
    return (isinstance(val, str) and len(val) == 64
            and all(c in "0123456789abcdef" for c in val.lower()))


def _vballnet_cache_key(video_path, model_path, threshold, stride, pred_step=1,
                        *, video_sha256=None, video_bytes=None,
                        model_sha256=None, model_bytes=None,
                        preproc_decoder_version=None):
    if isinstance(pred_step, bool) or int(pred_step) not in (1, 3):
        raise ValueError(
            f"vballnet_pred_step inválido: {pred_step!r} (valores soportados: 1 o 3)."
        )
    eff_stride = int(stride)
    if eff_stride < 1:
        raise ValueError(f"vballnet_stride inválido: {stride!r}")
    eff_thr = float(threshold)
    if not np.isfinite(eff_thr):
        raise ValueError(f"vballnet_threshold inválido: {threshold!r}")

    vp = Path(video_path)
    mp = Path(model_path)
    if video_sha256 is None or video_bytes is None:
        d_sha, d_sz = _hash_file_sha256_and_size(vp)
        if video_sha256 is None:
            video_sha256 = d_sha
        if video_bytes is None:
            video_bytes = d_sz
    if model_sha256 is None or model_bytes is None:
        m_sha, m_sz = _hash_file_sha256_and_size(mp)
        if model_sha256 is None:
            model_sha256 = m_sha
        if model_bytes is None:
            model_bytes = m_sz

    if (not _is_valid_sha256_hex(video_sha256) or video_bytes is None
            or int(video_bytes) < 0
            or not _is_valid_sha256_hex(model_sha256) or model_bytes is None
            or int(model_bytes) < 0):
        return None

    pp_ver = (
        str(preproc_decoder_version)
        if preproc_decoder_version is not None
        else _get_vballnet_preproc_version()
    )
    return {
        "cache_version": VBALLNET_CACHE_VERSION,
        "video": vp.name,
        "video_bytes": int(video_bytes),
        "video_sha256": str(video_sha256).lower(),
        "model": mp.name,
        "model_bytes": int(model_bytes),
        "model_sha256": str(model_sha256).lower(),
        "threshold": eff_thr,
        "stride": eff_stride,
        "pred_step": int(pred_step),
        "preproc_decoder_version": pp_ver,
    }


def _validate_cached_vballnet_detections(dets):
    """Valida que la lista de detecciones crudas del caché no esté corrupta ni malformada."""
    if not isinstance(dets, list):
        return False
    for d in dets:
        if not isinstance(d, dict):
            return False
        fr = d.get("frame")
        if not isinstance(fr, int) or isinstance(fr, bool) or fr < 0:
            return False
        for k in ("x", "y", "confidence"):
            v = d.get(k)
            if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(float(v)):
                return False
        for opt_k in ("radius", "peak", "v4c_radius_px"):
            if opt_k in d and d[opt_k] is not None:
                v = d[opt_k]
                if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(float(v)):
                    return False
        if "area" in d and d["area"] is not None:
            a = d["area"]
            if isinstance(a, bool) or not isinstance(a, int) or a < 0:
                return False
    return True


def _is_nonneg_int_or_none(val):
    if val is None:
        return True
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _validate_vballnet_cache_consistency(
    dets,
    *,
    stride,
    admitted_frames=None,
    eligible_frames=None,
    decoded_frames=None,
    expected_frames=None,
):
    """Valida invariantes estructurales y temporales de un caché VballNet.

    Rechaza:
      - conteos imposibles de `decoded_frames` vs `expected_frames` (decodificador truncado),
      - `admitted_frames` incompatible con `(decoded_frames, stride)`,
      - `eligible_frames` incompatible con `max(0, admitted_frames - 8)`,
      - timestamps duplicados,
      - puntos fuera del `stride` o fuera de la ventana elegible `[4, admitted - 5]`.
    Preserva corridas válidas sin detecciones (`dets == []`).
    """
    if not _validate_cached_vballnet_detections(dets):
        return False
    eff_stride = int(stride)
    if eff_stride < 1:
        return False
    for val in (admitted_frames, eligible_frames, decoded_frames, expected_frames):
        if not _is_nonneg_int_or_none(val):
            return False
    if decoded_frames is not None and expected_frames is not None:
        if decoded_frames <= 0 or decoded_frames != expected_frames:
            return False

    eff_admitted = admitted_frames
    if decoded_frames is not None:
        exp_admitted = ((decoded_frames + eff_stride - 1) // eff_stride) if decoded_frames > 0 else 0
        if eff_admitted is not None and eff_admitted != exp_admitted:
            return False
        eff_admitted = exp_admitted

    if eff_admitted is not None:
        exp_eligible = max(0, eff_admitted - 8)
        if eligible_frames is not None and eligible_frames != exp_eligible:
            return False

    seen_frames = set()
    for d in dets:
        fr = int(d["frame"])
        if fr in seen_frames:
            return False
        seen_frames.add(fr)
        if fr % eff_stride != 0:
            return False
        adm_idx = fr // eff_stride
        if adm_idx < 4:
            return False
        if eff_admitted is not None:
            if eff_admitted < 9 or adm_idx > eff_admitted - 5:
                return False

    if eff_admitted is not None and len(seen_frames) > max(0, eff_admitted - 8):
        return False
    if eligible_frames is not None and len(seen_frames) > eligible_frames:
        return False
    return True


def _load_vballnet_cache_entry(video_path, model_path, threshold, stride,
                               cache_path=None, *, pred_step=1,
                               expected_frames=None,
                               video_sha256=None, video_bytes=None,
                               model_sha256=None, model_bytes=None,
                               preproc_decoder_version=None):
    if cache_path is None:
        cache_path = Path(video_path).with_suffix(".vballnet_cache.json")
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return None
    key = _vballnet_cache_key(
        video_path, model_path, threshold, stride, pred_step=pred_step,
        video_sha256=video_sha256, video_bytes=video_bytes,
        model_sha256=model_sha256, model_bytes=model_bytes,
        preproc_decoder_version=preproc_decoder_version,
    )
    if key is None:
        return None
    try:
        with open(cache_path, encoding="utf-8") as f:
            cached = json.load(f)
        if not isinstance(cached, dict):
            return None
        if cached.get("cache_version") != VBALLNET_CACHE_VERSION:
            return None
        cached_key = cached.get("key")
        if not isinstance(cached_key, dict) or cached_key != key:
            return None
        # Rechazar equivalencias ambiguas de tipo (p.ej. bool vs int en Python)
        for k_name, expected_val in key.items():
            actual_val = cached_key.get(k_name)
            if isinstance(actual_val, bool):
                return None
            if k_name == "threshold":
                if not isinstance(actual_val, Real) or float(actual_val) != float(expected_val):
                    return None
        dets = cached.get("detections")
        elig = cached.get("eligible_frames")
        adm = cached.get("admitted_frames")
        dec = cached.get("decoded_frames")
        exp = cached.get("expected_frames")
        if expected_frames is not None:
            exp_req = int(expected_frames)
            if dec is not None and dec != exp_req:
                return None
            if exp is not None and exp != exp_req:
                return None
        if not _validate_vballnet_cache_consistency(
            dets,
            stride=key["stride"],
            admitted_frames=adm,
            eligible_frames=elig,
            decoded_frames=dec,
            expected_frames=exp,
        ):
            return None
        meta = cached.get("model_meta")
        if meta is not None:
            if not isinstance(meta, dict):
                return None
            if meta.get("sha256") is not None and str(meta.get("sha256")).lower() != key["model_sha256"]:
                return None
            if meta.get("pred_step") is not None and int(meta.get("pred_step")) != key["pred_step"]:
                return None
            if meta.get("input_stride") is not None and int(meta.get("input_stride")) != key["stride"]:
                return None
        return {
            "key": key,
            "detections": sorted(dets, key=lambda d: int(d["frame"])),
            "model_meta": meta,
            "eligible_frames": elig,
            "admitted_frames": adm,
            "decoded_frames": dec,
            "expected_frames": exp,
        }
    except Exception as e:
        print(f"⚠ [vballnet-cache] Error leyendo cache ({cache_path}): {e}")
    return None


def _load_vballnet_cache(video_path, model_path, threshold, stride,
                         cache_path=None, *, pred_step=1, return_meta=False,
                         expected_frames=None,
                         video_sha256=None, video_bytes=None,
                         model_sha256=None, model_bytes=None,
                         preproc_decoder_version=None):
    entry = _load_vballnet_cache_entry(
        video_path, model_path, threshold, stride, cache_path=cache_path,
        pred_step=pred_step, expected_frames=expected_frames,
        video_sha256=video_sha256, video_bytes=video_bytes,
        model_sha256=model_sha256, model_bytes=model_bytes,
        preproc_decoder_version=preproc_decoder_version,
    )
    if entry is None:
        return None
    return entry if return_meta else entry["detections"]


def _save_vballnet_cache(video_path, model_path, threshold, stride, raw,
                         cache_path=None, *, pred_step=1,
                         model_meta=None, eligible_frames=None,
                         admitted_frames=None,
                         decoded_frames=None, expected_frames=None,
                         video_sha256=None, video_bytes=None,
                         model_sha256=None, model_bytes=None,
                         preproc_decoder_version=None):
    if cache_path is None:
        cache_path = Path(video_path).with_suffix(".vballnet_cache.json")
    cache_path = Path(cache_path)
    key = _vballnet_cache_key(
        video_path, model_path, threshold, stride, pred_step=pred_step,
        video_sha256=video_sha256, video_bytes=video_bytes,
        model_sha256=model_sha256, model_bytes=model_bytes,
        preproc_decoder_version=preproc_decoder_version,
    )
    if key is None or not _validate_vballnet_cache_consistency(
        raw,
        stride=key["stride"],
        admitted_frames=admitted_frames,
        eligible_frames=eligible_frames,
        decoded_frames=decoded_frames,
        expected_frames=expected_frames,
    ):
        return False
    payload = {
        "cache_version": VBALLNET_CACHE_VERSION,
        "key": key,
        "model_meta": dict(model_meta) if isinstance(model_meta, dict) else None,
        "decoded_frames": (int(decoded_frames) if decoded_frames is not None else None),
        "expected_frames": (int(expected_frames) if expected_frames is not None else None),
        "eligible_frames": (int(eligible_frames) if eligible_frames is not None else None),
        "admitted_frames": (int(admitted_frames) if admitted_frames is not None else None),
        "detections": raw,
    }
    tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, allow_nan=False)
            f.flush()
        tmp.replace(cache_path)
        return True
    except Exception as e:
        print(f"⚠ [vballnet-cache] Error guardando cache ({cache_path}): {e}")
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _probe_video_expected_frames(video_path):
    """Consulta el conteo de frames reportado por el contenedor (>0) o None si es incierto."""
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        return n if n > 0 else None
    except Exception:
        return None


def _vballnet_detect_cached(video_path, model_path, threshold, stride, verbose,
                            use_cache=True, cache_path=None, device=None,
                            pred_step=1):
    """detect_balls envuelto en cache versionado en disco. Devuelve la lista cruda
    de detecciones (frame, x, y, radius, confidence, ...). Nunca abre sesión ONNX en HIT.
    Rehúsa publicar caché si el decodificador se truncó o si la completitud es incierta."""
    v_sha, v_bytes = _hash_file_sha256_and_size(video_path)
    m_sha, m_bytes = _hash_file_sha256_and_size(model_path)
    probed_expected = _probe_video_expected_frames(video_path) if use_cache else None

    if use_cache:
        entry = _load_vballnet_cache(
            video_path, model_path, threshold, stride,
            cache_path=cache_path, pred_step=pred_step, return_meta=True,
            expected_frames=probed_expected,
            video_sha256=v_sha, video_bytes=v_bytes,
            model_sha256=m_sha, model_bytes=m_bytes,
        )
        if entry is not None:
            dets = entry["detections"] if isinstance(entry, dict) else entry
            elig = entry.get("eligible_frames") if isinstance(entry, dict) else None
            print(
                f"[VballNet] cache HIT: {len(dets)} detecciones "
                f"(stride={stride}, pred_step={pred_step}, eligible={elig}) — "
                f"saltando la pasada (0 forwards)"
            )
            return dets

    import ball_vballnet as _vb
    model_meta = None
    eligible_frames = None
    admitted_frames = None
    decoded_frames = None
    expected_frames = None
    can_publish_cache = True
    if hasattr(_vb, "detect_balls_with_metadata"):
        raw, meta = _vb.detect_balls_with_metadata(
            video_path, model_path,
            threshold=threshold, stride=stride, verbose=verbose,
            device=device, pred_step=pred_step,
            file_sha256=m_sha, file_bytes=m_bytes,
        )
        model_meta = meta.get("model_meta")
        eligible_frames = meta.get("eligible_frames")
        admitted_frames = meta.get("admitted_frames")
        decoded_frames = meta.get("decoded_frames")
        expected_frames = meta.get("expected_frames")
        decode_complete = meta.get("decode_complete")
        if decode_complete is False:
            can_publish_cache = False
            print(
                f"⚠ [vballnet-cache] Decodificación truncada/incompleta "
                f"(decoded={decoded_frames} != expected={expected_frames}); "
                f"no se publica caché."
            )
        elif decode_complete is None:
            can_publish_cache = False
            print(
                f"⚠ [vballnet-cache] Conteo esperado de frames desconocido/incierto "
                f"(decoded={decoded_frames}); procesado sin publicar caché."
            )
    else:
        sig = inspect.signature(_vb.detect_balls)
        extra_kw = {"pred_step": pred_step} if "pred_step" in sig.parameters else {}
        raw = _vb.detect_balls(
            video_path, model_path,
            threshold=threshold, stride=stride, verbose=verbose,
            device=device, **extra_kw,
        )

    if use_cache and can_publish_cache:
        if _save_vballnet_cache(
            video_path, model_path, threshold, stride, raw,
            cache_path=cache_path, pred_step=pred_step,
            model_meta=model_meta, eligible_frames=eligible_frames,
            admitted_frames=admitted_frames,
            decoded_frames=decoded_frames, expected_frames=expected_frames,
            video_sha256=v_sha, video_bytes=v_bytes,
            model_sha256=m_sha, model_bytes=m_bytes,
        ):
            print(f"[VballNet] cache guardado ({len(raw)} detecciones)")

    return raw


def detect_balls_vballnet(video_path, model_path, H, ppm,
                          court_w, court_h,
                          frame_h, frame_w, court_horizon_y=None,
                          max_h_ratio=0.55, max_w_ratio=0.40,
                          rejected_counts=None,
                          threshold=0.5, stride=1, verbose=True,
                          use_cache=True, cache_path=None, device=None,
                          pred_step=1):
    """VballNet adapter. Returns CLARA-compatible ball detection list.

    Applies the same foreground filter (bottom-edge guard) used for YOLO
    ball detections so detecciones de tribuna/banca se descartan.

    stride > 1 alimenta el buffer de 9 frames sólo cada N frames del video.
    pred_step (1 o 3) controla el avance entre ventanas completas.
    """
    raw = _vballnet_detect_cached(video_path, model_path, threshold, stride,
                                  verbose, use_cache=use_cache,
                                  cache_path=cache_path, device=device,
                                  pred_step=pred_step)
    _vb_w_sign = court_constants.court_w_sign(H, (court_w, court_h), ppm)
    out = []
    n_malformed = 0
    for d in raw:
        # Defensa contra entradas malformadas: `raw` puede venir del cache de
        # disco (.vballnet_cache.json), que pudo quedar truncado/corrupto o
        # generado por una versión vieja. Saltarlas en vez de KeyError.
        if not isinstance(d, dict) or any(
                k not in d for k in ("frame", "x", "y", "confidence")):
            n_malformed += 1
            continue
        # bbox sintético desde (x, y, radius) para reusar classify_detection.
        # Sólo importa el borde inferior (y2) para el filtro de balón —
        # is_ball=True salta los checks de altura/ancho relativos al frame.
        r = max(d.get("radius", 5.0), 5.0)
        bbox = [d["x"] - r, d["y"] - r, d["x"] + r, d["y"] + r]
        status, _ = classify_detection(
            bbox, frame_h, frame_w, court_horizon_y,
            max_h_ratio, max_w_ratio, is_ball=True,
        )
        if status != "ok":
            if rejected_counts is not None:
                rejected_counts[f"ball_{status}"] += 1
            continue
        cx_m, cy_m = project(H, d["x"], d["y"], w_sign=_vb_w_sign)
        out.append({
            "frame": d["frame"],
            # Posición en PÍXELES — la verdad principal del balón (la
            # proyección a cancha sólo es fiable cerca del piso).
            "img_x": float(d["x"]),
            "img_y": float(d["y"]),
            "court_x": float(cx_m) / ppm if cx_m is not None else None,
            "court_y": float(cy_m) / ppm if cy_m is not None else None,
            "conf": d["confidence"],
            # area/peak del heatmap (señal de deformación; None en cache viejo).
            "area": d.get("area"),
            "peak": d.get("peak"),
        })
    if n_malformed:
        print(f"⚠ VballNet: {n_malformed} detecciones malformadas ignoradas "
              "(cache viejo/corrupto — borra el .vballnet_cache.json si persiste).")
    return out


# ============================================================
#  CONFIGURACIÓN DE BYTETRACK
# ============================================================
def _valid_fps(fps):
    return isinstance(fps, Real) and 0 < fps < np.inf


def build_runtime_tracker_cfg(base_cfg_path: Path, out_dir: Path, fps: float,
                              buffer_s: float = 1.5, min_buffer: int = 15,
                              max_buffer: int = 180,
                              match_thresh=None) -> str:
    """Convierte la tolerancia a oclusiones en frames del video para ByteTrack."""
    if not base_cfg_path.is_file():
        return "bytetrack.yaml"

    cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    # Ultralytics cuenta frames consecutivos, sin ajustar al FPS real ni al stride.
    eff_fps = fps if _valid_fps(fps) else 30.0
    scaled_buffer = int(round(buffer_s * eff_fps))
    cfg["track_buffer"] = max(min_buffer, min(scaled_buffer, max_buffer))
    if match_thresh is not None:
        cfg["match_thresh"] = float(match_thresh)

    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_path = out_dir / "bytetrack_runtime.yaml"
    with runtime_path.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return str(runtime_path)


def _effective_net_y(court_h, net_y, half_court):
    """Devuelve la coordenada Y efectiva de la red para dividir Lado A vs Lado B."""
    if half_court or not court_h or float(court_h) <= 0.0:
        return None
    if net_y is not None and np.isfinite(net_y) and 0.0 < float(net_y) < float(court_h):
        return float(net_y)
    return float(court_h) / 2.0


# ============================================================
#  TRACK STITCHING
# ============================================================
def _track_net_side(samples, from_tail, net_y, margin_m, window=5):
    """Determina el lado de cancha ('A' o 'B') de un track respecto a `net_y`.

    Evalúa la mediana de los últimos/primeros `window` samples calibrados para
    no dejarse engañar por 1 frame ruidoso; si esa ventana cae dentro de la
    banda neutra de red (`±margin_m`, p.ej. bloqueadora pegada a la red), usa
    la mediana global del track. Devuelve `'A'`, `'B'` o `None` (incierto).
    """
    if net_y is None or not np.isfinite(net_y):
        return None
    ys = [float(s["court_y"]) for s in samples
          if s.get("court_y") is not None and np.isfinite(s["court_y"])]
    if not ys:
        return None
    edge = ys[-window:] if from_tail else ys[:window]
    edge_med = float(np.median(edge))
    if edge_med < net_y - margin_m:
        return "A"
    if edge_med > net_y + margin_m:
        return "B"
    full_med = float(np.median(ys))
    if full_med < net_y - margin_m:
        return "A"
    if full_med > net_y + margin_m:
        return "B"
    return None


def _compact_raw_sample(s):
    """Compacta precisión numérica de una muestra de raw_tracks.json (~55% menos disco/RAM).

    0.1 px en bbox/kp es 10x más fino que el ruido del detector; 0.001 m = 1 mm en cancha.
    Nunca muta el dict original en RAM. Acepta tanto listas Python como arrays numpy compactos.
    """
    out = {}
    for k, v in s.items():
        if k == "vit_emb":
            continue
        if k == "bbox" and isinstance(v, (list, tuple, np.ndarray)) and len(v) == 4:
            out[k] = [round(float(x), 1) for x in v]
        elif k in ("court_x", "court_y", "conf") and isinstance(v, (int, float, np.floating, np.integer)):
            out[k] = round(float(v), 3)
        elif k == "pose" and isinstance(v, dict):
            p_out = {}
            kp = v.get("kp")
            if isinstance(kp, np.ndarray):
                p_out["kp"] = np.round(kp.astype(np.float64, copy=False), 1).tolist()
            elif isinstance(kp, (list, tuple)):
                p_out["kp"] = [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in kp]
            sc = v.get("sc")
            if isinstance(sc, np.ndarray):
                p_out["sc"] = np.round(sc.astype(np.float64, copy=False), 3).tolist()
            elif isinstance(sc, (list, tuple)):
                p_out["sc"] = [round(float(c), 3) for c in sc]
            if "avg" in v and isinstance(v["avg"], (int, float, np.floating, np.integer)):
                p_out["avg"] = round(float(v["avg"]), 3)
            out[k] = p_out
        else:
            out[k] = v
    return out


def _write_raw_tracks(path, tracks):
    """Conserva el JSON pre-cosido. Codifica compacto en C por bloques para acotar RAM y latencia."""
    with open(path, "w", encoding="utf-8") as f:
        # dumps usa el codificador C. dump(indent=2) recorre en Python cada
        # coordenada de las 17 articulaciones (~7x más lento incluso en clips de 30s).
        f.write("{")
        for i, (tid, samples) in enumerate(tracks.items()):
            if i:
                f.write(",")
            f.write(json.dumps(str(tid)) + ":[")
            for j in range(0, len(samples), 1024):
                if j:
                    f.write(",")
                chunk = [_compact_raw_sample(s) for s in samples[j:j + 1024]]
                f.write(json.dumps(chunk, separators=(",", ":"))[1:-1])
            f.write("]")
        f.write("}")


def stitch_tracks(raw_tracks, fps, max_gap_s=1.5, max_jump_m=2.5,
                  track_embeddings=None, min_sim=0.55, aliases=None,
                  max_jump_px=None,
                  half_court=False, net_y=9.0, net_margin_m=0.35,
                  base_jump_m=1.2, max_speed_mps=4.5,
                  color_descriptor_fn=None, min_color_sim=0.68,
                  stitch_stats=None, protected_starts=None, protected_ends=None):
    """
    Cose tracks fragmentados. ByteTrack parte una jugadora en varios IDs
    cuando se ocluye; esta funcion une los pedazos con ranking global
    best-first (independiente del orden del dict).

    Dos tracks A y B pueden unirse si:
      - B empieza DESPUES de que A termina (sin solaparse) y gap <= max_gap_s
      - En cancha completa calibrada (`half_court=False` y `net_y` válido),
        la cola de A y la cabeza de B NO están firmemente en lados opuestos
        de la red (`net_y ± net_margin_m`)
      - La distancia espacial cumple el límite cinemático por velocidad:
        `allowed_m = min(max_jump_m, base_jump_m + max_speed_mps * dt)`
        (o `dist_px <= max_jump_px` en modo sin calibración)
      - Si ambos tienen embedding ViT, `cosine(ea, eb) >= min_sim`
      - Si `color_descriptor_fn` está activo, los descriptores CIE Lab de
        extremos (incluyendo luminancia L*) son compatibles (`sim >= min_color_sim`);
        si el color es faltante/no confiable (unknown) se conservan los demás gates.
        La coincidencia de color por sí sola nunca autoriza una unión.

    Entre todos los pares válidos se fusiona iterativamente el de menor costo
    compuesto normalizado (espacio + tiempo + disimilitud de apariencia),
    actualizando el embedding del superviviente con promedio ponderado por
    número de muestras y re-evaluando solo los pares afectados.

    Args:
        raw_tracks: dict {tid: [samples]} — cada sample tiene 'frame',
                    'court_x', 'court_y'
        fps: frames por segundo del video
        max_gap_s: hueco temporal maximo para considerar union
        max_jump_m: techo duro de salto espacial permitido (metros)
        track_embeddings: dict opcional {tid: embedding} (no se muta in-place)
        min_sim: similitud coseno minima para permitir union cuando hay ViT
        aliases: dict OPCIONAL que se RELLENA in-place con el mapa
                 {tid_fusionado: tid_superviviente} (ya path-compressed para
                 cadenas B->A->C).
        max_jump_px: salto maximo en pixeles (fallback sin calibracion)
        half_court: True en media cancha (desactiva la barrera física de red)
        net_y: coordenada Y (metros) de la red en cancha completa (default 9.0)
        net_margin_m: semiancho de banda neutra alrededor de la red (default 0.35m)
        base_jump_m: tolerancia espacial base para gaps cortos (default 1.2m)
        max_speed_mps: velocidad maxima fisica para el limite cinematico (4.5 m/s)
        color_descriptor_fn: callable opcional `(raw_tid, end) -> (L*, a*, b*) | None`
        min_color_sim: umbral provisional de similitud CIE Lab (default 0.68)
        stitch_stats: dict opcional para registrar contadores del gate de color

    Returns:
        dict {tid: [samples]} con los tracks cosidos.
    """
    if stitch_stats is not None:
        stitch_stats.setdefault("color_accepted", 0)
        stitch_stats.setdefault("color_rejected", 0)
        stitch_stats.setdefault("color_unknown", 0)

    if len(raw_tracks) < 2:
        return raw_tracks

    eff_fps = float(fps) if _valid_fps(fps) else 30.0
    max_gap_s_f = max(float(max_gap_s), 1e-6)
    max_gap_frames = max_gap_s_f * eff_fps
    apply_net_barrier = (
        not half_court and net_y is not None and np.isfinite(net_y)
    )
    net_y_f = float(net_y) if apply_net_barrier else None

    # Ordenar samples de cada track por frame (copias independientes)
    tracks = {
        tid: sorted(samples, key=lambda s: s["frame"])
        for tid, samples in raw_tracks.items()
    }
    # Cadena ordenada de fragmentos crudos por track cosido para consultar el
    # extremo real saliente (tail) y entrante (head) tras uniones encadenadas.
    frag_chain = {tid: [tid] for tid in tracks}
    # Un mismo fragmento participa en muchos pares. Su mediana solo cambia
    # cuando se fusiona. Invalidar ambos extremos en cada unión.
    sides = {}

    def _side(tid, tail):
        key = (tid, tail)
        if key not in sides:
            sides[key] = _track_net_side(tracks[tid], tail, net_y_f, net_margin_m)
        return sides[key]

    # Gate de color CPU Lab opcional (perezoso + cacheado por (raw_frag_id, end)).
    torso_lab_sim = None
    color_cache = {}
    if color_descriptor_fn is not None:
        from jersey_id import torso_lab_similarity as torso_lab_sim

    def _endpoint_color(tid, end):
        chain = frag_chain.get(tid, (tid,))
        iter_frags = reversed(chain) if end == "tail" else chain
        for raw_fid in iter_frags:
            ckey = (raw_fid, end)
            if ckey not in color_cache:
                try:
                    color_cache[ckey] = color_descriptor_fn(raw_fid, end)
                except Exception:
                    color_cache[ckey] = None
            desc = color_cache[ckey]
            if desc is not None:
                return desc
        return None

    # Gate de apariencia opcional (ViT): copia superficial L2-normalizada para
    # refrescar embeddings en uniones encadenadas sin mutar el dict del caller.
    cos = None
    embs = None
    emb_weights = {}
    if track_embeddings:
        from vit_processor import cosine as cos
        embs = {}
        for tid, vec in track_embeddings.items():
            if vec is None:
                continue
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm >= 1e-6:
                embs[tid] = (arr / norm).astype(np.float32)
                emb_weights[tid] = max(1, len(tracks.get(tid, ())))
        if not embs:
            embs = None

    def _pair_sort_key(tid_a, tid_b):
        a = tracks[tid_a]
        b = tracks[tid_b]
        if not a or not b:
            return None

        # Una oclusión ambigua sólo se puede resolver con evidencia OCR.
        if ((protected_ends and frag_chain[tid_a][-1] in protected_ends)
                or (protected_starts and frag_chain[tid_b][0] in protected_starts)):
            return None
        a_end_frame = a[-1]["frame"]
        b_start_frame = b[0]["frame"]
        gap = b_start_frame - a_end_frame
        if gap <= 0 or gap > max_gap_frames:
            return None

        dt = float(gap) / eff_fps

        # 1. Barrera física de red (cancha completa calibrada)
        if apply_net_barrier:
            side_a = _side(tid_a, True)
            side_b = _side(tid_b, False)
            if side_a is not None and side_b is not None and side_a != side_b:
                return None

        # 2. Límite espacial cinemático por velocidad (metros) o fallback píxeles
        a_end_pos = (a[-1].get("court_x"), a[-1].get("court_y"))
        b_start_pos = (b[0].get("court_x"), b[0].get("court_y"))
        if (a_end_pos[0] is not None and a_end_pos[1] is not None
                and b_start_pos[0] is not None and b_start_pos[1] is not None
                and np.isfinite(a_end_pos[0]) and np.isfinite(a_end_pos[1])
                and np.isfinite(b_start_pos[0]) and np.isfinite(b_start_pos[1])):
            dist = float(np.hypot(
                float(a_end_pos[0]) - float(b_start_pos[0]),
                float(a_end_pos[1]) - float(b_start_pos[1]),
            ))
            allowed_m = min(
                float(max_jump_m),
                float(base_jump_m) + float(max_speed_mps) * dt,
            )
            if allowed_m <= 0.0 or dist > allowed_m:
                return None
            spatial_norm = dist / allowed_m
        elif max_jump_px is not None and a[-1].get("bbox") and b[0].get("bbox"):
            a_end_bb = a[-1]["bbox"]
            b_start_bb = b[0]["bbox"]
            ax = (a_end_bb[0] + a_end_bb[2]) / 2.0
            ay = a_end_bb[3]
            bx = (b_start_bb[0] + b_start_bb[2]) / 2.0
            by = b_start_bb[3]
            dist_px = float(np.hypot(ax - bx, ay - by))
            if max_jump_px <= 0.0 or dist_px > float(max_jump_px):
                return None
            spatial_norm = dist_px / float(max_jump_px)
        else:
            return None

        temporal_norm = dt / max_gap_s_f

        # 3. Gate de apariencia (ViT) + costo compuesto normalizado
        if embs is not None:
            ea = embs.get(tid_a)
            eb = embs.get(tid_b)
        else:
            ea = eb = None

        if ea is not None and eb is not None:
            sim = float(cos(ea, eb))
            if sim < min_sim:
                return None
            app_dissim = max(0.0, 1.0 - sim)
            cost = 0.45 * spatial_norm + 0.20 * temporal_norm + 0.35 * app_dissim
        else:
            cost = 0.65 * spatial_norm + 0.35 * temporal_norm

        # 4. Gate perezoso de color Lab en torso (solo tras pasar gates baratos)
        if color_descriptor_fn is not None and torso_lab_sim is not None:
            ca = _endpoint_color(tid_a, "tail")
            cb = _endpoint_color(tid_b, "head")
            if ca is None or cb is None:
                if stitch_stats is not None:
                    stitch_stats["color_unknown"] += 1
            else:
                csim = float(torso_lab_sim(ca, cb))
                if csim < float(min_color_sim):
                    if stitch_stats is not None:
                        stitch_stats["color_rejected"] += 1
                    return None
                if stitch_stats is not None:
                    stitch_stats["color_accepted"] += 1

        # Clave determinista e invariante al orden del dict de entrada
        return (
            round(cost, 9),
            int(gap),
            int(a[0]["frame"]),
            int(b[0]["frame"]),
            str(tid_a),
            str(tid_b),
        )

    # Best-first global con min-heap + invalidación perezosa por versión
    version = {tid: 0 for tid in tracks}
    heap = []
    push_seq = 0

    def _push_if_valid(tid_a, tid_b):
        nonlocal push_seq
        skey = _pair_sort_key(tid_a, tid_b)
        if skey is not None:
            push_seq += 1
            heapq.heappush(
                heap,
                (skey, version[tid_a], version[tid_b], push_seq, tid_a, tid_b),
            )

    try:
        # Indexar por start_frame para evaluar únicamente pares temporalmente
        # posibles (0 < b_start - a_end <= max_gap_frames): O(K log K + E) vs O(K^2).
        non_empty = [(tracks[tid][0]["frame"], tid) for tid in tracks if tracks[tid]]
        non_empty.sort(key=lambda pair: (pair[0], str(pair[1])))
        sorted_starts = [pair[0] for pair in non_empty]
        sorted_tids = [pair[1] for pair in non_empty]
        for tid_a in sorted_tids:
            a_end = tracks[tid_a][-1]["frame"]
            lo = bisect.bisect_right(sorted_starts, a_end)
            hi = bisect.bisect_right(sorted_starts, a_end + max_gap_frames)
            for idx_b in range(lo, hi):
                tid_b = sorted_tids[idx_b]
                if tid_a != tid_b:
                    _push_if_valid(tid_a, tid_b)

        while heap:
            _, ver_a, ver_b, _, tid_a, tid_b = heapq.heappop(heap)
            if tid_a not in tracks or tid_b not in tracks:
                continue
            if version[tid_a] != ver_a or version[tid_b] != ver_b:
                continue

            # Coser B dentro de A (in-place para evitar copias cuadráticas en tracks largos)
            n_a = len(tracks[tid_a])
            n_b = len(tracks[tid_b])
            tracks[tid_a].extend(tracks[tid_b])
            del tracks[tid_b]
            frag_chain[tid_a].extend(frag_chain.pop(tid_b, [tid_b]))
            sides.pop((tid_a, True), None)
            sides.pop((tid_a, False), None)
            if aliases is not None:
                aliases[tid_b] = tid_a

            # Refrescar embedding del superviviente (promedio ponderado por samples, L2-norm)
            if embs is not None:
                has_a = tid_a in embs
                has_b = tid_b in embs
                if has_a and has_b:
                    wa = emb_weights.get(tid_a, max(1, n_a))
                    wb = emb_weights.get(tid_b, max(1, n_b))
                    merged_v = embs[tid_a] * float(wa) + embs[tid_b] * float(wb)
                    norm = float(np.linalg.norm(merged_v))
                    if norm >= 1e-6:
                        embs[tid_a] = (merged_v / norm).astype(np.float32)
                        emb_weights[tid_a] = wa + wb
                    del embs[tid_b]
                    emb_weights.pop(tid_b, None)
                elif has_b:
                    embs[tid_a] = embs.pop(tid_b)
                    emb_weights[tid_a] = emb_weights.pop(tid_b, max(1, n_b))

            # Invalidar entradas obsoletas de tid_a y re-evaluar solo pares afectados
            version[tid_a] += 1
            for other in tracks:
                if other != tid_a:
                    _push_if_valid(tid_a, other)
                    _push_if_valid(other, tid_a)
    finally:
        color_cache.clear()

    # Path-compression: una cadena B->A->C debe dejar B->C y A->C, para que el
    # consumidor mapee cualquier tid fusionado directo a su superviviente final.
    if aliases:
        def _final(t):
            seen = set()
            while t in aliases and t not in seen:
                seen.add(t)
                t = aliases[t]
            return t
        for k in list(aliases):
            aliases[k] = _final(k)

    return tracks


def stitch_tracks_by_identity(filtered_tracks, identities, tracks_meta=None,
                              *, min_confidence=0.85,
                              min_confirmed_frames=2):
    """Une de forma determinista tracks no solapados con la misma identidad OCR
    confirmada dentro de un mismo alcance confiable, preservando segmentos
    físicos y procedencia de evidencia sin inventar movimiento."""
    from jersey_id import stitch_tracks_by_identity as _merge_by_id
    return _merge_by_id(
        filtered_tracks,
        identities,
        tracks_meta=tracks_meta,
        min_confidence=min_confidence,
        min_confirmed_frames=min_confirmed_frames,
    )


# ============================================================
#  SEGMENTACION DE RALLIES (heuristica sobre el balon)
# ============================================================
def _filter_active_ball_points(pts, fps, frame_w,
                               min_speed_frac_per_s=0.09,
                               min_window_span_frac=0.055,
                               active_window_s=0.6):
    """Filtra detecciones de balón muerto (sostenido, rebotado en el lugar o
    rodando lento entre puntos) conservando solo puntos con movimiento activo
    de juego dentro de una ventana temporal local (±active_window_s/2).

    Requiere img_x/img_y y frame_w > 0; independiente de calibración y de fps.
    """
    n = len(pts)
    if n < 2 or not frame_w or frame_w <= 0 or not fps or fps <= 0:
        return pts

    half_win_f = max(2.0, 0.5 * active_window_s * float(fps))
    max_pair_dt_f = max(2.0, 0.5 * float(fps))
    min_speed_px_s = float(min_speed_frac_per_s) * float(frame_w)
    min_span_px = float(min_window_span_frac) * float(frame_w)
    min_span2 = min_span_px * min_span_px

    frames = np.fromiter((p["frame"] for p in pts), dtype=np.float64, count=n)
    xs = np.fromiter((p["img_x"] for p in pts), dtype=np.float64, count=n)
    ys = np.fromiter((p["img_y"] for p in pts), dtype=np.float64, count=n)

    # Velocidad instantánea entre detecciones reales consecutivas (px/s),
    # descartando saltos no físicos (glitches de 1 frame > 3.5 * frame_w / s).
    df = np.diff(frames)
    dist = np.hypot(np.diff(xs), np.diff(ys))
    raw_speed = dist / np.maximum(df, 1e-6) * float(fps)
    max_phys_speed_px_s = 3.5 * float(frame_w)
    valid_seg = (df > 0) & (df <= max_pair_dt_f) & (raw_speed <= max_phys_speed_px_s)
    # Centinela -1.0 evita despachos np.isfinite/np.median en el bucle por punto.
    seg_speed = np.where(valid_seg, raw_speed, -1.0)

    starts = np.searchsorted(frames, frames - half_win_f, side="left").tolist()
    stops = np.searchsorted(frames, frames + half_win_f, side="right").tolist()
    xs_l = xs.tolist()
    ys_l = ys.tolist()
    sp_l = seg_speed.tolist()

    active = []
    for i, (lo, hi) in enumerate(zip(starts, stops)):
        win_len = hi - lo
        if win_len < 2:
            continue
        wx = xs_l[lo:hi]
        wy = ys_l[lo:hi]
        if win_len >= 5:
            # Recorte simétrico (drop k extremos) para que un glitch de 1-2
            # frames en medio de balón muerto no infle el desplazamiento.
            k = max(1, win_len // 10)
            wx.sort()
            wy.sort()
            span_x = wx[win_len - 1 - k] - wx[k]
            span_y = wy[win_len - 1 - k] - wy[k]
        else:
            span_x = max(wx) - min(wx)
            span_y = max(wy) - min(wy)
        if span_x * span_x + span_y * span_y < min_span2:
            continue
        ws = [v for v in sp_l[lo:hi - 1] if v >= 0.0]
        if not ws:
            continue
        ws.sort()
        m_s = len(ws)
        mid = m_s >> 1
        med_s = ws[mid] if (m_s & 1) else 0.5 * (ws[mid - 1] + ws[mid])
        if med_s >= min_speed_px_s:
            active.append(pts[i])
    return active


def _ball_pauses(pts, fps, frame_w):
    """Sustained dead-ball intervals evidenced by dense localized observations.

    Two tiers:
      1. Strict stillness (held/resting ball): >=5 obs, >=0.65s, radius 2.5% W,
         max inter-obs gap <= 0.20s.
      2. Localized dead-ball activity (pre-serve bounce / slow walk while holding):
         non-active observations only, >=8 obs, >=0.85s, max gap <= 0.40s,
         bounded spatial box (span_x <= 8% W, span_y <= 10% W).

    A gap in detections alone is never evidence of a pause, and brief flight
    apices (<0.4s) never satisfy either tier.
    """
    if not pts or not frame_w or not fps or frame_w <= 0 or fps <= 0:
        return []
    fps_f = float(fps)
    fw = float(frame_w)

    # Tier 1: strict stillness around anchor
    raw_pauses = []
    start = 0
    radius2 = (0.025 * fw) ** 2
    max_gap_t1 = max(2.0, 0.20 * fps_f)
    min_dur_t1 = 0.65 * fps_f
    for i in range(1, len(pts) + 1):
        anchor = pts[start]
        last = pts[i - 1]["frame"]
        if i < len(pts):
            p = pts[i]
            if (p["frame"] - last <= max_gap_t1
                    and (p["img_x"] - anchor["img_x"]) ** 2
                    + (p["img_y"] - anchor["img_y"]) ** 2 <= radius2):
                continue
        if i - start >= 5 and last - anchor["frame"] >= min_dur_t1:
            raw_pauses.append((int(anchor["frame"]), int(last)))
        start = i

    # Tier 2: localized dead-ball clusters (e.g. pre-serve bounces / slow hold)
    # Exclude active play points so live flights / high apices are never touched.
    active_pts = _filter_active_ball_points(pts, fps_f, fw)
    active_frames = {int(p["frame"]) for p in active_pts}
    inactive_pts = [p for p in pts if int(p["frame"]) not in active_frames]

    if len(inactive_pts) >= 8:
        max_gap_t2 = max(3.0, 0.40 * fps_f)
        min_dur_t2 = 0.85 * fps_f
        max_span_x = 0.08 * fw
        max_span_y = 0.10 * fw

        r_start = 0
        min_x = max_x = float(inactive_pts[0]["img_x"])
        min_y = max_y = float(inactive_pts[0]["img_y"])
        for i in range(1, len(inactive_pts) + 1):
            last_f = int(inactive_pts[i - 1]["frame"])
            extend = False
            if i < len(inactive_pts):
                p = inactive_pts[i]
                pf = int(p["frame"])
                px = float(p["img_x"])
                py = float(p["img_y"])
                if pf - last_f <= max_gap_t2:
                    n_min_x = px if px < min_x else min_x
                    n_max_x = px if px > max_x else max_x
                    n_min_y = py if py < min_y else min_y
                    n_max_y = py if py > max_y else max_y
                    if (n_max_x - n_min_x) <= max_span_x and (n_max_y - n_min_y) <= max_span_y:
                        min_x, max_x, min_y, max_y = n_min_x, n_max_x, n_min_y, n_max_y
                        extend = True
            if not extend:
                f0 = int(inactive_pts[r_start]["frame"])
                if (i - r_start) >= 8 and (last_f - f0) >= min_dur_t2:
                    raw_pauses.append((f0, last_f))
                if i < len(inactive_pts):
                    r_start = i
                    min_x = max_x = float(inactive_pts[i]["img_x"])
                    min_y = max_y = float(inactive_pts[i]["img_y"])

    if not raw_pauses:
        return []

    raw_pauses.sort()
    active_sorted = sorted(active_frames)
    merge_gap = 0.35 * fps_f
    merged = [raw_pauses[0]]
    for lo, hi in raw_pauses[1:]:
        p_lo, p_hi = merged[-1]
        if lo <= p_hi:
            merged[-1] = (p_lo, max(p_hi, hi))
        elif (lo - p_hi) <= merge_gap:
            # Unir pausas adyacentes solo si NO hay cuadros activos de rally entre ellas.
            idx_act = bisect.bisect_right(active_sorted, p_hi)
            has_active_between = (
                idx_act < len(active_sorted) and active_sorted[idx_act] < lo
            )
            if not has_active_between:
                merged[-1] = (p_lo, max(p_hi, hi))
            else:
                merged.append((lo, hi))
        else:
            merged.append((lo, hi))
    return merged


def _mark_ball_play(points, rallies, pauses):
    """Keep detector coverage independent of play status, including unknowns."""
    counts = Counter()
    r = p = 0
    for b in points:  # sorted by source frame
        f = b["frame"]
        while r < len(rallies) and rallies[r]["end_frame"] < f:
            r += 1
        while p < len(pauses) and pauses[p][1] < f:
            p += 1
        if p < len(pauses) and pauses[p][0] <= f:
            state = "pause"
        elif r < len(rallies) and rallies[r]["start_frame"] <= f:
            state = "rally"
        else:
            state = "unknown"
        b["play_state"] = state
        if not b.get("is_interpolated"):
            counts[state] += 1
    return dict(counts)


def segment_rallies(ball_pts, fps, max_gap_s=2.0, min_rally_s=1.0,
                    min_points=3, court_h=18.0, half_court=False,
                    frame_w=None, min_speed_frac_per_s=0.09,
                    min_window_span_frac=0.055, active_window_s=0.6,
                    pause_intervals=None, net_y=None, frame_h=None,
                    lob_max_gap_s=4.0):
    """Agrupa las detecciones de balon en rallies (periodos de juego continuo).

    Idea: entre rallies el balon esta quieto/sostenido o rebotando lento. Cuando
    hay coordenadas de imagen (`img_x`/`img_y`) y `frame_w`, descartamos primero
    frames interpolados por Kalman y detecciones de balón muerto (velocidad
    local < `min_speed_frac_per_s * frame_w` o desplazamiento < `min_window_span_frac * frame_w`)
    para que el rebote entre puntos no fusione rallies consecutivos. Un hueco
    > `max_gap_s` corta el rally.

    ball_pts: lista de {'frame','court_x','court_y', ...} (cualquier orden).
    Devuelve (rallies, summary).
    """
    empty_summary = {"n_rallies": 0, "n_serves": 0, "avg_rally_s": 0,
                     "longest_rally_s": 0, "total_play_s": 0, "serves_by_side": {}}
    if not ball_pts:
        return [], empty_summary

    # Ignorar puntos interpolados por Kalman al delimitar rallies (no deben
    # puentear balón muerto). Si todos carecen del flag, todos son reales.
    real_pts = [p for p in ball_pts if not p.get("is_interpolated", False)]
    if not real_pts:
        return [], empty_summary

    pts = sorted(real_pts, key=lambda b: b["frame"])
    has_img = all("img_x" in p and "img_y" in p for p in pts)
    pauses = []
    if has_img and frame_w and min_speed_frac_per_s > 0:
        pauses = (_ball_pauses(pts, fps, frame_w)
                  if pause_intervals is None else pause_intervals)
        pts = _filter_active_ball_points(
            pts, fps, frame_w,
            min_speed_frac_per_s=min_speed_frac_per_s,
            min_window_span_frac=min_window_span_frac,
            active_window_s=active_window_s,
        )
        if not pts:
            return [], empty_summary

    max_gap_f = max_gap_s * fps
    lob_max_gap_f = max(max_gap_f, float(lob_max_gap_s) * fps)
    top_band_px = (0.16 * float(frame_h)) if frame_h else None
    groups = []
    k = 0
    for idx_p, p in enumerate(pts):
        while k < len(pauses) and pauses[k][1] < p["frame"]:
            k += 1
        if k < len(pauses) and pauses[k][0] <= p["frame"]:
            continue
        start_new = False
        if not groups:
            start_new = True
        elif k and groups[-1][-1]["frame"] < pauses[k - 1][0]:
            start_new = True
        else:
            dt_f = p["frame"] - groups[-1][-1]["frame"]
            if dt_f > max_gap_f:
                # Continuidad de globo alto: si el balón salió por el borde superior
                # del encuadre (img_y en el 16 % superior) subiendo y volvió a entrar
                # por arriba bajando en <= lob_max_gap_s sin pausa, NO partir el rally.
                is_high_lob = False
                if (top_band_px is not None and dt_f <= lob_max_gap_f
                        and has_img and len(groups[-1]) >= 2
                        and idx_p + 1 < len(pts)):
                    g_last = groups[-1][-1]
                    g_prev = groups[-1][-2]
                    p_next = pts[idx_p + 1]
                    exit_up = float(g_last["img_y"]) < float(g_prev["img_y"])
                    enter_down = float(p_next["img_y"]) > float(p["img_y"])
                    if (float(g_last["img_y"]) <= top_band_px
                            and float(p["img_y"]) <= top_band_px
                            and exit_up and enter_down):
                        is_high_lob = True
                if not is_high_lob:
                    start_new = True
        if start_new:
            groups.append([])
        groups[-1].append(p)

    rallies = []
    for g in groups:
        dur = (g[-1]["frame"] - g[0]["frame"]) / fps
        if len(g) < min_points or dur < min_rally_s:
            continue
        # Posición de saque: el PRIMER punto del rally con coords de cancha
        # PLAUSIBLES. Un balón aéreo cerca del horizonte proyecta a coords
        # absurdas (se midió serve_pos_m=[25, 115] en una cancha de 18 m);
        # antes se tomaba g[0] a ciegas y el JSON coach-facing traía basura.
        first_ok = next((p for p in g
                         if is_in_court(p["court_x"], p["court_y"],
                                        9.0, court_h, margin=2.0)), None)
        if first_ok is not None:
            sx, sy = first_ok["court_x"], first_ok["court_y"]
            # El saque nace detras de una linea de fondo. En cancha completa la
            # y de inicio dice quien saco; en media cancha solo vemos un lado.
            split_net = _effective_net_y(court_h, net_y, half_court)
            side = ("A" if (half_court or split_net is None) else
                    "A" if sy <= split_net else "B")
            serve_pos = [round(sx, 2), round(sy, 2)]
        else:
            side, serve_pos = None, None
        rallies.append({
            "start_frame": g[0]["frame"],
            "end_frame": g[-1]["frame"],
            "duration_s": round(dur, 1),
            "n_points": len(g),
            "serve_side": side,
            "serve_pos_m": serve_pos,
        })

    durs = [r["duration_s"] for r in rallies]
    by_side = {}
    for r in rallies:
        if r["serve_side"] is not None:
            by_side[r["serve_side"]] = by_side.get(r["serve_side"], 0) + 1
    summary = {
        "n_rallies": len(rallies),
        "n_serves": len(rallies),          # ~1 saque por rally
        "avg_rally_s": round(sum(durs) / len(durs), 1) if durs else 0,
        "longest_rally_s": max(durs) if durs else 0,
        "total_play_s": round(sum(durs), 1),
        "serves_by_side": by_side,
    }
    return rallies, summary


# ============================================================
#  RÉGIMEN DE ESCALA (R1 2026-07-22)
# ============================================================
def regime_metrics(fragment_lens, sample_heights_px, person_confs_prefilter,
                   n_person_prefilter, n_person_postconf, samples_processed,
                   eff_imgsz, frame_max_side):
    """Bloque `regime`: bajo qué régimen de ESCALA corrió el tracking.

    La métrica rectora es el bbox en píxeles DE ENTRADA AL DETECTOR (YOLO
    letterboxea por el lado mayor): bracket medido en León 2026-07 —
    input ~55-73px → 0 tracks limpios; ~101px → 73 tracks. El régimen
    FÍSICO (fullframe) y la dificultad de DETECCIÓN (detector_input) se
    reportan por separado: con un crop/imgsz distinto divergen.

    Función pura sobre listas planas — testeable sin video
    (tests/test_regime_metrics.py). Informativa: NO entra en run_signature.
    """
    escala = eff_imgsz / frame_max_side if frame_max_side else None
    if not sample_heights_px:
        return {"classification": "no_data",
                "median_bbox_px_fullframe": None,
                "median_bbox_px_detector_input": None,
                "eff_imgsz": eff_imgsz, "frame_max_side": frame_max_side,
                "dets_per_sample": 0.0,
                "n_fragments": len(fragment_lens),
                "median_fragment_samples": (
                    float(np.median(fragment_lens)) if fragment_lens else None),
                "person_conf_p10": None, "person_conf_p50": None,
                "samples_before_person_conf_filter": n_person_prefilter,
                "samples_after_person_conf_filter": n_person_postconf}
    med_full = float(np.median(sample_heights_px))
    med_input = med_full * escala if escala else None
    dets = len(sample_heights_px) / max(1, samples_processed)
    chico = (med_input is not None and med_input < 90) or dets < 3
    return {
        "classification": "small" if chico else "ok",
        "median_bbox_px_fullframe": round(med_full, 1),
        "median_bbox_px_detector_input": (
            round(med_input, 1) if med_input is not None else None),
        "eff_imgsz": eff_imgsz, "frame_max_side": frame_max_side,
        "dets_per_sample": round(dets, 2),
        "n_fragments": len(fragment_lens),
        "median_fragment_samples": (
            float(np.median(fragment_lens)) if fragment_lens else None),
        "person_conf_p10": (
            round(float(np.percentile(person_confs_prefilter, 10)), 3)
            if person_confs_prefilter else None),
        "person_conf_p50": (
            round(float(np.percentile(person_confs_prefilter, 50)), 3)
            if person_confs_prefilter else None),
        "samples_before_person_conf_filter": n_person_prefilter,
        "samples_after_person_conf_filter": n_person_postconf,
    }


def signature_params(ball_detector, vballnet_threshold, stride,
                     vballnet_stride, ball_conf, person_conf,
                     min_track_samples=15, yolo_half=False,
                     pose_stride=1, pose_mode=None, yolo_group_size=1,
                     yolo_trt=False, vballnet_pred_step=1,
                     rfdetr_imgsz=None,
                     ball_imgsz=None, ball_classes=None, player_tracker="bytetrack",
                     human_review=False, yolo_trt_rect=False, yolo_trt_batch=1,
                     vballnet_trt=False, vballnet_batch=1, yolo_input_dtype=None, appearance=None,
                     track_court=False):
    """Params que entran a run_signature. Los campos NUEVOS solo aparecen
    cuando difieren de su default — así una corrida con defaults produce
    una firma byte-idéntica a la de versiones previas (contrato de
    equivalencia, plan R1)."""
    p = {"ball_detector": ball_detector,
         "vballnet_threshold": vballnet_threshold,
         "stride": stride, "vballnet_stride": vballnet_stride,
         "ball_conf": ball_conf, "person_conf": person_conf}
    if track_court:
        p["track_court"] = True
    if appearance:
        p["appearance"] = dict(appearance)
    if human_review:
        p["human_review"] = 1
    if player_tracker != "bytetrack":
        p["player_tracker"] = player_tracker
    if min_track_samples != 15:
        p["min_track_samples"] = min_track_samples
    if yolo_half:
        p["yolo_half"] = True
    if yolo_trt:
        p["yolo_trt"] = True
        if yolo_input_dtype is not None:
            p["yolo_input_dtype"] = yolo_input_dtype
    if yolo_trt_rect:
        p["yolo_trt_rect"] = True
    if int(yolo_trt_batch) != 1:
        p["yolo_trt_batch"] = int(yolo_trt_batch)
    if vballnet_trt:
        p["vballnet_trt"] = True
    if int(vballnet_batch) != 1:
        p["vballnet_batch"] = int(vballnet_batch)
    if yolo_group_size != 1:
        p["yolo_group_size"] = yolo_group_size
    if pose_stride != 1:
        p["pose_stride"] = pose_stride
    if pose_mode in ("yolo", "rfdetr"):
        p["pose_mode"] = pose_mode
    if pose_mode == "rfdetr":
        p["rfdetr_imgsz"] = rfdetr_imgsz or 576
    if int(vballnet_pred_step) != 1:
        p["vballnet_pred_step"] = int(vballnet_pred_step)
    if ball_imgsz is not None:
        p["ball_imgsz"] = int(ball_imgsz)
    if ball_classes is not None:
        p["ball_classes"] = str(ball_classes)
    return p


def _compute_pose_stats(samples, torso_lean_fn, stance_fn, knee_fn,
                        min_score=0.5, max_lean_deg=85.0):
    """Calcula métricas biomecánicas agregadas para los samples de un track.

    - Exige confianza mínima (`min_score`, default 0.5 >= 0.45) por keypoint.
    - Descarta picos físicamente imposibles de inclinación de torso (> `max_lean_deg`).
    - Reporta `torso_lean_deg_avg` y `torso_lean_deg_max` en magnitud (`abs()`),
      usando p95 cuando hay >=10 muestras para suprimir outliers aislados.
    """
    abs_leans, stance_vals, knee_vals = [], [], []
    n_pose = 0
    for s in samples:
        p = s.get("pose")
        if not p:
            continue
        n_pose += 1
        kp, sc = p["kp"], p["sc"]
        try:
            lean = torso_lean_fn(kp, sc, min_score=min_score)
        except TypeError:
            lean = torso_lean_fn(kp, sc)
        if lean is not None and abs(float(lean)) <= max_lean_deg:
            abs_leans.append(abs(float(lean)))
        try:
            sw = stance_fn(kp, sc, min_score=min_score)
        except TypeError:
            sw = stance_fn(kp, sc)
        if sw is not None:
            stance_vals.append(float(sw))
        kf_sides = []
        for side in ("left", "right"):
            try:
                kv = knee_fn(kp, sc, side=side, min_score=min_score)
            except TypeError:
                kv = knee_fn(kp, sc, side=side)
            if kv is not None:
                kf_sides.append(float(kv))
        if kf_sides:
            knee_vals.append(float(np.mean(kf_sides)))

    if not (abs_leans or stance_vals or knee_vals):
        return None
    if abs_leans:
        lean_avg = round(float(np.mean(abs_leans)), 1)
        lean_max = round(
            float(np.percentile(abs_leans, 95) if len(abs_leans) >= 10
                  else np.max(abs_leans)),
            1,
        )
    else:
        lean_avg = None
        lean_max = None
    return {
        "samples_with_pose": n_pose,
        "torso_lean_deg_avg": lean_avg,
        "torso_lean_deg_max": lean_max,
        "stance_width_px_avg": (round(float(np.mean(stance_vals)), 1)
                                if stance_vals else None),
        "knee_flexion_deg_avg": (round(float(np.mean(knee_vals)), 1)
                                 if knee_vals else None),
    }


def _track_reliability(n_samples, t_span, fps, stride):
    """Fiabilidad del track normalizada por duración y tasa de muestreo.

    En el régimen histórico (stride=5 @ 30fps = 6 samples/s), 50 samples ≈ 8.3s
    ('alta') y 25 samples ≈ 4.2s ('media'). Con stride=1 @ 60fps (60 samples/s)
    exigimos tanto el mínimo de samples escalado como la duración real para no
    inflar fragmentos sub-segundo a 'alta'.
    """
    eff_rate = (float(fps) / max(int(stride), 1)) if fps and fps > 0 else 6.0
    dur_s = float(t_span) + (1.0 / eff_rate)
    min_alta = max(50, int(round(8.0 * eff_rate)))
    min_media = max(25, int(round(4.0 * eff_rate)))
    if n_samples >= min_alta and dur_s >= 8.0:
        return "alta"
    if n_samples >= min_media and dur_s >= 4.0:
        return "media"
    return "baja"


def _apply_cuda_thread_caps(yolo_device, cv2_mod=None, torch_mod=None):
    """Acota hilos de OpenCV (2 en <=12 vCPU, 4 en >=16 vCPU como g2-standard-24)
    y PyTorch CPU (4) cuando CUDA está activo para evitar contención de kernel (%sy)
    con ThreadPoolExecutor + sesiones ORT."""
    if not str(yolo_device).startswith("cuda"):
        return False
    _cv2 = cv2 if cv2_mod is None else cv2_mod
    if hasattr(_cv2, "setNumThreads"):
        try:
            ncpu = os.cpu_count() or 8
            _cv2.setNumThreads(4 if ncpu >= 16 else 2)
        except Exception:
            pass
    _torch = device_utils._torch() if torch_mod is None else torch_mod
    if _torch is not None and hasattr(_torch, "set_num_threads"):
        try:
            _torch.set_num_threads(4)
        except Exception:
            pass
    return True


DEFAULT_PERSON_MODEL = "yolo26m.pt"
DEFAULT_POSE_MODEL = "yolo26x-pose.pt"
_CLARA_ROOT = Path(__file__).resolve().parent.parent


def _is_pose_model_name(model_path):
    """True si el nombre del archivo de pesos parece ser un modelo *-pose."""
    if not model_path:
        return False
    return "-pose" in Path(str(model_path)).stem.lower()


def _resolve_person_model(person_model_path, pose_mode, env=None, root_dir=None):
    """Resuelve los pesos YOLO de personas según `--person-model` y `--pose`.

    - Si `person_model_path` se pasó explícitamente, se respeta (la validación
      posterior garantiza que sea pose cuando `pose_mode == 'yolo'`).
    - Si no se pasó:
        * `pose_mode == 'yolo'`: usa `$CLARA_YOLO_MODEL` si es un modelo
          `*-pose*`; en caso contrario auto-defaultea a `yolo26x-pose.pt`.
        * otros modos: `$CLARA_YOLO_MODEL` o `yolo26m.pt` (comportamiento histórico).
    - Para nombres de archivo bare (sin directorio) que no existen en el CWD,
      resuelve contra la raíz del proyecto (`/app` en Docker) si el peso está
      pre-horneado allí.
    """
    env_map = os.environ if env is None else env
    if person_model_path:
        chosen = str(person_model_path)
    else:
        env_model = (env_map.get("CLARA_YOLO_MODEL") or "").strip()
        if pose_mode == "yolo":
            chosen = env_model if (env_model and _is_pose_model_name(env_model)) else DEFAULT_POSE_MODEL
        else:
            chosen = env_model or DEFAULT_PERSON_MODEL

    p = Path(chosen)
    if p.parent == Path(".") and not p.is_file():
        base = _CLARA_ROOT if root_dir is None else Path(root_dir)
        cand = base / chosen
        if cand.is_file():
            return str(cand)
    return chosen


def _validate_yolo_pose_model(person_model, weights_path):
    """Falla rápido si `--pose yolo` recibe un modelo que no es de tarea pose."""
    task = getattr(person_model, "task", None)
    ckpt = getattr(person_model, "ckpt_path", None) or weights_path
    if task is not None:
        if str(task).lower() != "pose":
            raise ValueError(
                f"--pose yolo requiere un modelo YOLO-pose (task='pose'), pero "
                f"'{weights_path}' tiene task={task!r}. Pasa un checkpoint "
                f"*-pose.pt (ej. {DEFAULT_POSE_MODEL}) u omite --person-model."
            )
        return
    if not _is_pose_model_name(ckpt) and not _is_pose_model_name(weights_path):
        raise ValueError(
            f"--pose yolo requiere un modelo YOLO-pose (task='pose' o nombre '*-pose.pt'), "
            f"pero '{weights_path}' no parece ser un modelo de pose. Usa "
            f"{DEFAULT_POSE_MODEL} u otro checkpoint *-pose.pt."
        )


_YOLO_BALL_CLASS_NAMES = frozenset({
    "ball", "volleyball", "sports ball", "sports_ball",
    "balon", "balón", "vball", "volley_ball", "volley-ball",
})
_YOLO_PERSON_CLASS_NAMES = frozenset({
    "person", "people", "player", "players",
    "human", "jugadora", "jugador",
})


def _normalize_yolo_names(model):
    """Extrae `{int_class_id: class_name}` desde un modelo YOLO (dict o lista)."""
    raw = getattr(model, "names", None)
    if raw is None:
        inner = getattr(model, "model", None)
        raw = getattr(inner, "names", None) if inner is not None else None
    if isinstance(raw, dict):
        out = {}
        for k, v in raw.items():
            try:
                out[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
        return out
    if isinstance(raw, (list, tuple)):
        return {i: str(v) for i, v in enumerate(raw)}
    return {}


def _resolve_ball_yolo_imgsz(ball_model, ball_imgsz=None, default=640):
    """Resuelve el imgsz efectivo del detector dedicado de balón YOLO."""
    if ball_imgsz is not None:
        if isinstance(ball_imgsz, bool) or int(ball_imgsz) <= 0:
            raise ValueError(f"--ball-imgsz inválido: {ball_imgsz!r} (debe ser entero > 0)")
        return int(ball_imgsz)
    for src in (
        getattr(ball_model, "overrides", None),
        getattr(getattr(ball_model, "model", None), "args", None),
    ):
        if isinstance(src, dict) and src.get("imgsz") is not None:
            val = src["imgsz"]
            if isinstance(val, (list, tuple)) and val:
                nums = [int(x) for x in val if isinstance(x, (int, np.integer)) and int(x) > 0]
                if nums:
                    return max(nums)
            elif isinstance(val, (int, np.integer)) and not isinstance(val, bool) and int(val) > 0:
                return int(val)
    return int(default)


def _validate_and_resolve_ball_yolo_model(ball_model, weights_path, *, ball_classes=None):
    """Valida que `--ball-model` sea un detector (`task='detect'`) y resuelve
    sus clases de balón de forma explícita y segura.

    Reglas:
      - Rechaza tareas distintas de `detect` (p.ej. `pose`, `segment`, `classify`).
      - Jamás trata una clase de persona (`person`/`player`/...) como balón.
      - Para modelos single-class exige que la única clase sea una clase de balón
        reconocida (p.ej. `volleyball`/`ball`/`sports ball`), salvo mapeo explícito
        no-persona vía `--ball-class`.
      - Para modelos multi-clase (p.ej. COCO con clase 32 `sports ball` o modelos
        mixtos) selecciona la única clase de balón inequívoca o exige `--ball-class`.
    """
    task = getattr(ball_model, "task", None)
    ckpt = getattr(ball_model, "ckpt_path", None) or weights_path
    if task is not None:
        if str(task).lower() != "detect":
            raise ValueError(
                f"--ball-model requiere un modelo YOLO de detección (task='detect'), "
                f"pero '{weights_path}' tiene task={task!r}."
            )
        eff_task = "detect"
    else:
        if _is_pose_model_name(ckpt) or _is_pose_model_name(weights_path):
            raise ValueError(
                f"--ball-model requiere un modelo YOLO de detección (task='detect'), "
                f"pero '{weights_path}' parece ser un modelo de pose."
            )
        eff_task = "detect"

    names = _normalize_yolo_names(ball_model)

    # 1. Mapeo explícito de clase(s) vía --ball-class / ball_classes
    if ball_classes is not None:
        if isinstance(ball_classes, (list, tuple, set)):
            tokens = [str(t).strip() for t in ball_classes if str(t).strip()]
        else:
            tokens = [t.strip() for t in str(ball_classes).split(",") if t.strip()]
        if not tokens:
            raise ValueError(
                f"--ball-class vacío/inválido para '{weights_path}': {ball_classes!r}."
            )
        resolved = []
        lower_to_ids = defaultdict(list)
        for cid, cname in names.items():
            lower_to_ids[cname.strip().lower()].append(cid)
        for tok in tokens:
            cid_match = None
            if re.fullmatch(r"\d+", tok):
                cid = int(tok)
                if names and cid not in names:
                    raise ValueError(
                        f"--ball-class={tok!r} no existe en '{weights_path}' "
                        f"(clases disponibles: {names})."
                    )
                cid_match = cid
            else:
                low = tok.lower()
                ids_for_name = lower_to_ids.get(low, [])
                if len(ids_for_name) != 1:
                    raise ValueError(
                        f"--ball-class={tok!r} no coincide de forma única en "
                        f"'{weights_path}' (clases disponibles: {names})."
                    )
                cid_match = ids_for_name[0]
            cname_norm = names.get(cid_match, "").strip().lower()
            if cname_norm in _YOLO_PERSON_CLASS_NAMES:
                raise ValueError(
                    f"--ball-class={tok!r} apunta a clase {cid_match} ({names[cid_match]!r}) "
                    f"en '{weights_path}': nunca se trata una clase de persona como balón."
                )
            resolved.append(cid_match)
        class_ids = sorted(set(resolved))
        return {
            "task": eff_task,
            "class_ids": class_ids,
            "class_names": {cid: names.get(cid) for cid in class_ids},
            "all_names": dict(names),
            "mapping_source": "explicit",
        }

    # 2. Resolución automática segura desde `model.names`
    if names:
        if len(names) == 1:
            cid, cname = next(iter(names.items()))
            low = cname.strip().lower()
            if low in _YOLO_PERSON_CLASS_NAMES:
                raise ValueError(
                    f"--ball-model '{weights_path}' solo declara clase {cid}={cname!r}; "
                    f"nunca se trata una clase de persona (clase 0) como balón."
                )
            if (low in _YOLO_BALL_CLASS_NAMES
                    or "ball" in low or "balon" in low or "balón" in low):
                return {
                    "task": eff_task,
                    "class_ids": [cid],
                    "class_names": {cid: cname},
                    "all_names": dict(names),
                    "mapping_source": "single_class_verified",
                }
            raise ValueError(
                f"--ball-model single-class '{weights_path}' declara clase "
                f"{cid}={cname!r} (no reconocida como balón/volleyball). "
                f"Pasa --ball-class {cid} explícitamente si este peso realmente detecta balón."
            )

        # Multi-clase: buscar coincidencia exacta e inequívoca de clase de balón
        exact_matches = [
            cid for cid, cname in sorted(names.items())
            if cname.strip().lower() in _YOLO_BALL_CLASS_NAMES
            and cname.strip().lower() not in _YOLO_PERSON_CLASS_NAMES
        ]
        if len(exact_matches) == 1:
            cid = exact_matches[0]
            return {
                "task": eff_task,
                "class_ids": [cid],
                "class_names": {cid: names[cid]},
                "all_names": dict(names),
                "mapping_source": "multiclass_name_match",
            }
        raise ValueError(
            f"--ball-model multi-clase '{weights_path}' tiene clases ambiguas o sin "
            f"clase de balón inequívoca (coincidencias={exact_matches}, clases={names}). "
            f"Pasa --ball-class <id|nombre> explícitamente."
        )

    # Stub sintético sin `.names` (nunca ocurre en checkpoints reales de Ultralytics)
    return {
        "task": eff_task,
        "class_ids": None,
        "class_names": {},
        "all_names": {},
        "mapping_source": "unverified_stub_no_names",
    }


def _to_numpy_array(x):
    """Convierte un tensor torch o array-like a ndarray en CPU una sola vez."""
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    arr = np.asarray(x)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)
    return arr


def _extract_frame_yolo_keypoints(result):
    """Convierte `r.keypoints` UNA sola vez por frame a numpy `(N, K, 2)` y `(N, K)`.

    Maneja de forma segura `r.keypoints is None`, `len(r.keypoints) == 0`,
    tensores vacíos, formas 2D de una sola detección y `r.keypoints.conf is None`.
    """
    kpts = getattr(result, "keypoints", None)
    if kpts is None:
        return None, None
    try:
        if len(kpts) == 0:
            return None, None
    except TypeError:
        pass
    xy_raw = getattr(kpts, "xy", None)
    if xy_raw is None:
        return None, None
    kp_xy = _to_numpy_array(xy_raw)
    if kp_xy is None or kp_xy.size == 0:
        return None, None
    if kp_xy.ndim == 2 and kp_xy.shape[-1] == 2:
        kp_xy = kp_xy[None, :, :]
    if (kp_xy.ndim != 3 or kp_xy.shape[0] == 0
            or kp_xy.shape[1] == 0 or kp_xy.shape[2] != 2):
        return None, None

    conf_raw = getattr(kpts, "conf", None)
    kp_conf = None
    if conf_raw is not None:
        kp_conf = _to_numpy_array(conf_raw)
        if kp_conf is None or kp_conf.size == 0:
            kp_conf = None
        else:
            if kp_conf.ndim == 1:
                kp_conf = kp_conf[None, :]
            if kp_conf.ndim != 2 or kp_conf.shape[:2] != kp_xy.shape[:2]:
                kp_conf = None
    return kp_xy, kp_conf


def _build_yolo_pose_entry(kp_xy, kp_conf, det_idx, min_avg_score=0.3, *, compact=False):
    """Construye `sample['pose']` COCO-17 usando el índice crudo `det_idx` de `r.boxes`.

    Indexa directamente `kp_xy[det_idx]` y `kp_conf[det_idx]` (antes de cualquier
    filtrado ROI/occluder/conf) para mantener alineación exacta 1:1. Si `kp_conf`
    es None, usa confianza binaria por coordenadas `(x, y)` finitas no-cero.
    Con `compact=True` (usado internamente por `clara.run`) guarda arrays
    `np.float32` (~2.9x menos RAM y 36M menos objetos GC en sets de 15 min).
    """
    if kp_xy is None or det_idx < 0 or det_idx >= kp_xy.shape[0]:
        return None
    kps = kp_xy[det_idx]
    if len(kps) == 0:
        return None
    if kp_conf is not None and det_idx < kp_conf.shape[0]:
        scs = kp_conf[det_idx]
    else:
        valid_xy = (
            np.isfinite(kps).all(axis=-1)
            & ((kps[:, 0] != 0.0) | (kps[:, 1] != 0.0))
        )
        scs = valid_xy.astype(np.float32)
    avg_sc = float(scs.mean()) if len(scs) else 0.0
    if avg_sc >= min_avg_score:
        if compact:
            return {
                "kp": np.array(kps, dtype=np.float32, copy=True),
                "sc": np.array(scs, dtype=np.float32, copy=True),
                "avg": avg_sc,
            }
        return {
            "kp": kps.tolist(),
            "sc": scs.tolist(),
            "avg": avg_sc,
        }
    return None


def _format_topdown_pose_label(metrics):
    """Etiqueta de pose para el panel lateral de topdown.png."""
    pmode = metrics.get("pose_mode", "none")
    if pmode in ("yolo", "rfdetr"):
        pmodel = metrics.get("pose_model")
        return f"{pmode} ({pmodel})" if pmodel else pmode
    return pmode


def _yolo_fp16_kwargs(enabled, cfg_mod=None):
    """Devuelve kwargs FP16 para Ultralytics .track() sin warning de deprecación.

    Ultralytics >= 8.4 deprecó `half=True` en favor de `quantize=16` (emitiendo
    un WARNING en cada `.track()`). Detecta una sola vez si `ultralytics.cfg`
    declara `quantize` y cae a `half=True` en versiones anteriores.
    """
    if not enabled:
        return {}
    if cfg_mod is None:
        try:
            import ultralytics.cfg as cfg_mod
        except Exception:
            cfg_mod = None
    if cfg_mod is not None:
        default_cfg = getattr(cfg_mod, "DEFAULT_CFG_DICT", None)
        cfg_keys = getattr(cfg_mod, "CFG_KEYS", None)
        if (isinstance(default_cfg, dict) and "quantize" in default_cfg) or (
            cfg_keys is not None and "quantize" in cfg_keys
        ):
            return {"quantize": 16}
    return {"half": True}


def _yolo_track_extra_kwargs(enabled, is_trt_engine=False, cfg_mod=None):
    """Kwargs extra de precisión para `person_model.track(...)`.
    En TensorRT el motor define el tipo de entrada. No pasar half ni quantize."""
    if is_trt_engine:
        return {}
    return _yolo_fp16_kwargs(enabled, cfg_mod=cfg_mod)


def _yolo_trt_input(model, batched):
    """El adaptador directo ya conoce el tipo. YOLO.track crea el backend al primer uso."""
    if batched:
        return ("fp16" if model.fp16 else "fp32"), model.input_source
    from yolo_pipeline import trt_input_precision
    return trt_input_precision(getattr(getattr(model, "predictor", None), "model", None))


def _warmup_gpu(yolo_worker, ball_worker, person_model, vballnet, frame_shape,
                yolo_kwargs, is_trt):
    """Prepara ambos modelos en sus hilos de inferencia, sin solapar la captura CUDA."""
    start = time.perf_counter()
    ready = []
    errors = []
    if str(yolo_kwargs["device"]).startswith("cuda") and hasattr(person_model, "warmup") and not hasattr(person_model, "predict"):
        try:
            if yolo_worker.submit(person_model.warmup, frame_shape).result():
                hw = getattr(person_model, "static_hw", None)
                bsz = getattr(person_model, "batch_size", 1)
                hw_txt = f" {hw[0]}x{hw[1]}" if hw else ""
                b_txt = f" B={bsz}" if bsz > 1 else ""
                kind = "YOLO TRT" if is_trt else "YOLO CUDA"
                ready.append(f"{kind}{hw_txt}{b_txt}")
        except Exception as exc:
            errors.append(f"YOLO: {exc}")
    elif str(yolo_kwargs["device"]).startswith("cuda") and hasattr(person_model, "predict"):
        try:
            from yolo_pipeline import warmup_yolo
            if yolo_worker.submit(warmup_yolo, person_model, frame_shape,
                                  is_trt=is_trt, **yolo_kwargs).result():
                ready.append("YOLO TRT" if is_trt else "YOLO CUDA")
        except Exception as exc:
            errors.append(f"YOLO: {exc}")
    if hasattr(vballnet, "warmup"):
        try:
            if ball_worker.submit(vballnet.warmup).result():
                vb_dev = getattr(vballnet, "ort_device_id", None)
                vb_trt = bool(getattr(vballnet, "trt_active", False))
                vb_b = int(getattr(vballnet, "batch_size", 1) or 1)
                if vb_trt:
                    b_tag = f" B={vb_b}" if vb_b > 1 else ""
                    g_tag = f" GPU {vb_dev}" if vb_dev is not None else ""
                    ready.append(f"VballNet TRT FP32{b_tag}{g_tag}")
                else:
                    ready.append(f"VballNet CUDA (GPU {vb_dev})" if vb_dev is not None else "VballNet CUDA")
        except Exception as exc:
            errors.append(f"VballNet: {exc}")
    if ready or errors:
        status = "⚠ preparación incompleta" if errors else "GPU listo"
        details = " + ".join(ready + errors)
        print(f"[warmup] {status} en {time.perf_counter() - start:.1f}s ({details})", flush=True)


def _tensorrt_importable() -> bool:
    """True si `tensorrt` es importable en este proceso Python."""
    try:
        import tensorrt as trt
        return bool(trt is not None and getattr(trt, "__version__", None))
    except Exception:
        return False


def _slugify_gpu_name(gpu_name) -> str:
    """Normaliza el nombre de GPU a un slug determinista para claves de caché."""
    slug = re.sub(r"[^a-z0-9]+", "-", str(gpu_name or "").strip().lower()).strip("-")
    return slug or "gpu"


def _format_trt_major_minor(trt_version) -> str:
    """Extrae 'major.minor' de `tensorrt.__version__` (ej. '10.9.0.34' -> '10.9')."""
    nums = re.findall(r"\d+", str(trt_version or ""))
    if len(nums) >= 2:
        return f"{int(nums[0])}.{int(nums[1])}"
    if len(nums) == 1:
        return f"{int(nums[0])}.0"
    return "unknown"


def _build_trt_engine_filename(weights_path, gpu_name, imgsz, trt_version,
                               precision="fp16", *, batch=1) -> str:
    """Nombre determinista del `.engine`:
    - Cuadrado batch=1: `{stem}_{gpu_slug}_imgsz{imgsz}_{precision}_trt{major.minor}.engine`
    - Rectangular y/o batched: `{stem}_{gpu_slug}_imgsz{H}x{W}[_b{B}]_{precision}_trt{major.minor}.engine`."""
    stem = Path(str(weights_path)).stem
    gpu_slug = _slugify_gpu_name(gpu_name)
    trt_ver = _format_trt_major_minor(trt_version)
    prec = str(precision or "fp16").strip().lower() or "fp16"
    if isinstance(imgsz, (tuple, list)) and len(imgsz) == 2:
        h_i, w_i = int(imgsz[0]), int(imgsz[1])
        size_tag = f"{h_i}x{w_i}" if h_i != w_i else str(h_i)
    else:
        size_tag = str(int(imgsz))
    batch_i = max(1, int(batch))
    batch_tag = f"_b{batch_i}" if batch_i > 1 else ""
    return f"{stem}_{gpu_slug}_imgsz{size_tag}{batch_tag}_{prec}_trt{trt_ver}.engine"


def _resolve_trt_cache_dir(trt_cache_dir=None, weights_path=None, env=None) -> Path:
    """Resuelve directorio de caché TensorRT: flag > $CLARA_TRT_CACHE_DIR > junto al .pt."""
    env_map = os.environ if env is None else env
    if trt_cache_dir is not None and str(trt_cache_dir).strip():
        return Path(str(trt_cache_dir).strip())
    env_dir = (env_map.get("CLARA_TRT_CACHE_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    if weights_path:
        p = Path(str(weights_path))
        parent = p.resolve().parent if p.exists() else p.parent
        if str(parent) and str(parent) != ".":
            return parent
    return Path.cwd()


def _infer_yolo_task(weights_path, pose_mode="none") -> str:
    """Infiere el `task` explícito al cargar `.engine` (evita que Ultralytics caiga a 'detect')."""
    if pose_mode == "yolo" or _is_pose_model_name(weights_path):
        return "pose"
    stem = Path(str(weights_path)).stem.lower()
    if "-seg" in stem or stem.endswith("seg"):
        return "segment"
    return "detect"


def _parse_cuda_device_index(yolo_device) -> int:
    s = str(yolo_device or "cuda").strip().lower()
    if ":" in s:
        try:
            return int(s.split(":", 1)[1])
        except ValueError:
            return 0
    return 0


def _probe_trt_runtime(yolo_device):
    """Devuelve `(trt_version, gpu_name, dev_idx)` si CUDA + TensorRT están activos, o None."""
    if not str(yolo_device).startswith("cuda"):
        return None
    try:
        import tensorrt as trt
        trt_ver = getattr(trt, "__version__", None)
        if not trt_ver:
            return None
    except Exception:
        return None
    dev_idx = _parse_cuda_device_index(yolo_device)
    gpu_name = "cuda"
    try:
        import torch
        name = torch.cuda.get_device_name(dev_idx)
        if name:
            gpu_name = str(name)
    except Exception:
        pass
    return (str(trt_ver), gpu_name, dev_idx)


def _load_person_model_with_optional_trt(
    weights_path,
    *,
    pose_mode,
    yolo_device,
    yolo_half,
    yolo_trt,
    imgsz,
    trt_cache_dir=None,
    yolo_cls=None,
    trt_imgsz_hw=None,
    trt_batch=1,
):
    """Carga el modelo de personas (`.pt` o `.engine` TensorRT FP16 cacheado).

    Nunca tumba la corrida por falta de TensorRT o fallo de exportación: si el
    engine no se puede usar/exportar, cae limpiamente a `.pt` FP16 en CUDA.
    Soporta forma rectangular fija `trt_imgsz_hw=(H, W)` y batch estático `trt_batch>=1`
    con claves de caché separadas para no colisionar con engines cuadrados batch=1.

    Returns:
        `(person_model, effective_device, is_trt_engine, active_engine_path)`
    """
    yolo_ctor = YOLO if yolo_cls is None else yolo_cls
    inferred_task = _infer_yolo_task(weights_path, pose_mode=pose_mode)
    eff_trt_batch = max(1, int(trt_batch))
    eff_trt_hw = (
        (int(trt_imgsz_hw[0]), int(trt_imgsz_hw[1]))
        if trt_imgsz_hw is not None else None
    )

    # Si el usuario pasó directamente un archivo .engine en --person-model
    if str(weights_path).lower().endswith(".engine"):
        eng_model = yolo_ctor(str(weights_path), task=inferred_task)
        if pose_mode == "yolo":
            _validate_yolo_pose_model(eng_model, weights_path)
        return eng_model, yolo_device, True, Path(str(weights_path))

    want_trt = bool(yolo_trt and yolo_half and str(yolo_device).startswith("cuda"))
    if yolo_trt and not str(yolo_device).startswith("cuda"):
        print(f"⚠ [TRT] --yolo-trt ignorado: device activo es '{yolo_device}' (requiere CUDA).")
    elif yolo_trt and not yolo_half:
        print("⚠ [TRT] --yolo-trt requiere FP16 (yolo_half=True); usando PyTorch (.pt).")

    if want_trt:
        rt = _probe_trt_runtime(yolo_device)
        if rt is None:
            print("⚠ [TRT] TensorRT no disponible; cayendo a PyTorch (.pt) FP16.")
        else:
            trt_ver, gpu_name, dev_idx = rt
            cache_dir = _resolve_trt_cache_dir(trt_cache_dir, weights_path)
            key_imgsz = eff_trt_hw if eff_trt_hw is not None else int(imgsz)
            engine_name = _build_trt_engine_filename(
                weights_path, gpu_name, key_imgsz, trt_ver,
                precision="fp16", batch=eff_trt_batch,
            )
            engine_path = cache_dir / engine_name

            # 1. Cache HIT
            if engine_path.is_file() and engine_path.stat().st_size > 0:
                try:
                    eng_model = yolo_ctor(str(engine_path), task=inferred_task)
                    if pose_mode == "yolo":
                        _validate_yolo_pose_model(eng_model, weights_path)
                    print(f"[TRT] Cache HIT: {engine_path} "
                          f"(task={inferred_task}, imgsz={key_imgsz}, batch={eff_trt_batch})")
                    return eng_model, yolo_device, True, engine_path
                except Exception as load_err:
                    print(f"⚠ [TRT] Falló carga de engine cacheado {engine_path.name} "
                          f"({load_err}); re-exportando o cayendo a .pt...")

            # 2. Cache MISS: cargar .pt primero (sirve también como fallback inmediato)
            pt_model = yolo_ctor(weights_path)
            if pose_mode == "yolo":
                _validate_yolo_pose_model(pt_model, weights_path)
            try:
                pt_model.to(yolo_device)
            except Exception as e:
                print(f"⚠ YOLO no pudo usar '{yolo_device}' ({e}); usando CPU.")
                return pt_model, "cpu", False, None

            tmp_dest = None
            staging_dir = None
            onnx_preexisted = True
            onnx_candidate = None
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                src_p = Path(str(weights_path))
                src_parent = src_p.resolve().parent if src_p.exists() else src_p.parent
                parent_writable = (not str(src_parent)) or os.access(src_parent, os.W_OK)

                if src_p.is_file() and not parent_writable:
                    # /app/modelos montado :ro en Docker -> exportar en staging escribible
                    staging_dir = Path(
                        tempfile.mkdtemp(prefix=f".trt_stage_{os.getpid()}_",
                                         dir=str(cache_dir))
                    )
                    staged_pt = staging_dir / src_p.name
                    try:
                        os.symlink(src_p.resolve(), staged_pt)
                    except OSError:
                        shutil.copy2(src_p, staged_pt)
                    export_target = yolo_ctor(str(staged_pt))
                else:
                    export_target = pt_model
                    if src_p.suffix:
                        onnx_candidate = src_p.with_suffix(".onnx")
                        onnx_preexisted = onnx_candidate.exists()

                print(f"[TRT] Cache MISS: exportando {engine_name} "
                      f"(GPU={gpu_name}, imgsz={key_imgsz}, batch={eff_trt_batch}, TRT={trt_ver})...")
                export_kw = {
                    "format": "engine",
                    "imgsz": (
                        [eff_trt_hw[0], eff_trt_hw[1]]
                        if eff_trt_hw is not None else int(imgsz)
                    ),
                    "half": True,
                    "device": dev_idx,
                    "dynamic": False,
                }
                if eff_trt_batch > 1:
                    export_kw["batch"] = eff_trt_batch
                if eff_trt_hw is not None or eff_trt_batch > 1:
                    # Acota el espacio de tácticas a 4 GiB para evitar builds >15 min en L4 Spot
                    export_kw["workspace"] = 4
                exported_raw = export_target.export(**export_kw)
                exp_str = (exported_raw[0]
                           if isinstance(exported_raw, (tuple, list))
                           else exported_raw)
                exported_path = Path(str(exp_str))
                if not exported_path.is_file() or exported_path.stat().st_size == 0:
                    raise RuntimeError(f"export no produjo un .engine válido: {exported_path}")

                # Publicación atómica en cache_dir (evita builds parciales y soporta EXDEV)
                if exported_path.resolve() != engine_path.resolve():
                    tmp_dest = cache_dir / f".{engine_name}.{os.getpid()}.tmp"
                    shutil.move(str(exported_path), str(tmp_dest))
                    os.replace(str(tmp_dest), str(engine_path))
                    tmp_dest = None

                eng_model = yolo_ctor(str(engine_path), task=inferred_task)
                if pose_mode == "yolo":
                    _validate_yolo_pose_model(eng_model, weights_path)
                print(f"[TRT] Engine listo: {engine_path} (task={inferred_task})")
                del pt_model
                device_utils.free_torch_memory()
                return eng_model, yolo_device, True, engine_path
            except Exception as exp_err:
                print(f"⚠ [TRT] Exportación TensorRT falló ({exp_err}); "
                      "continuando con PyTorch (.pt) FP16.")
                return pt_model, yolo_device, False, None
            finally:
                if tmp_dest is not None:
                    try:
                        Path(tmp_dest).unlink(missing_ok=True)
                    except OSError:
                        pass
                if onnx_candidate is not None and not onnx_preexisted:
                    try:
                        onnx_candidate.unlink(missing_ok=True)
                    except OSError:
                        pass
                if staging_dir is not None:
                    shutil.rmtree(staging_dir, ignore_errors=True)

    # Ruta estándar PyTorch (.pt)
    person_model = yolo_ctor(weights_path)
    if pose_mode == "yolo":
        _validate_yolo_pose_model(person_model, weights_path)
    if yolo_device != "cpu":
        try:
            person_model.to(yolo_device)
        except Exception as e:
            print(f"⚠ YOLO no pudo usar '{yolo_device}' ({e}); usando CPU.")
            yolo_device = "cpu"
    return person_model, yolo_device, False, None


def _format_timing_summary(frames_read, t_decode_s, t_yolo_s, t_vball_s,
                           t_post_s, yolo_calls=0,
                           vball_calls=0,
                           t_pose_cpu_s=0.0,
                           t_id_harvest_s=0.0,
                           loop_wall_s=None,
                           vballnet_counters=None,
                           track_stage="yolo_track",
                           rf_ball_timing=None,
                           ball_yolo_timing=None,
                           post_loop_breakdown_s=None):
    """Construye el desglose ligero de tiempos por etapa (total_ms y ms_per_frame).

    Reparto GPU/CPU para esqueletos y jugadoras (`--pose yolo`):
      - `yolo_track`: forward pass único en GPU (`yolo26x-pose`, TensorRT FP16 / half)
        + asociación del tracker en el hilo de inferencia.
      - `pose_cpu`: desempacado y normalización de keypoints COCO-17 en CPU fuera del
        hot path de GPU.
      - `id_harvest`: cosecha CPU de recortes de torso guiada por pose (cero GPU).
    """
    denom = max(1, int(frames_read))
    stages_ms = {
        "decode": float(t_decode_s) * 1000.0,
        track_stage: float(t_yolo_s) * 1000.0,
        "pose_cpu": float(t_pose_cpu_s) * 1000.0,
        "vballnet": float(t_vball_s) * 1000.0,
        "id_harvest": float(t_id_harvest_s) * 1000.0,
        "post_loop": float(t_post_s) * 1000.0,
    }
    if rf_ball_timing is not None:
        stages_ms["rfdetr_ball"] = rf_ball_timing[0] * 1000.0
    summary = {
        "frames": int(frames_read),
        "ms_per_frame": {k: round(v / denom, 2) for k, v in stages_ms.items()},
        "total_ms": {k: round(v, 1) for k, v in stages_ms.items()},
        "calls": {
            track_stage: int(yolo_calls),
            "vballnet": int(vball_calls),
        },
    }
    if rf_ball_timing is not None:
        summary["calls"]["rfdetr_ball"] = rf_ball_timing[1]
    if loop_wall_s is not None:
        summary["loop_wall_s"] = round(float(loop_wall_s), 3)
        summary["loop_fps"] = round(int(frames_read) / max(float(loop_wall_s), 1e-6), 2)
    if vballnet_counters is not None:
        summary["vballnet_counters"] = dict(vballnet_counters)
    if ball_yolo_timing is not None:
        summary["ball_yolo"] = dict(ball_yolo_timing)
    if post_loop_breakdown_s:
        summary["post_loop_breakdown_s"] = {
            str(k): round(float(v), 4) for k, v in post_loop_breakdown_s.items()
        }
    return summary


# ============================================================
#  PIPELINE PRINCIPAL
# ============================================================
def run(video_path, calibration_path, output_dir="out", stride=5,
        person_conf=0.4, ball_conf=0.10,
        min_track_samples=15,
        person_model_path=None,
        ball_detector="yolo", ball_model_path=None, vballnet_model=None,
        vballnet_stride=1,
        vballnet_threshold=0.5,
        vballnet_cache=True,
        pose_mode="none",
        pose_stride=1,
        court_model=None,
        court_seg_model=None,
        court_sam=None,
        vit=False,
        vit_model=RADIO_MODEL,
        identify=False,
        roster_path=None,
        id_model="gemini-helium",
        gcp_project=None,
        gcp_location="global",
        save_ocr_crops=False,
        id_max_workers=12,
        id_stride=None,
        id_engine=None,
        roi_margin_m=2.0,
        use_roi=True,
        track_court=False,
        person_imgsz=None,
        players_per_side=6,
        sides_in_frame=2,
        court_size="auto",
        net_side="auto",
        category=None,
        ball_physics_gate=True,
        save_diagnostic=True,
        birdseye=False,
        audio=False,
        visual_qc=None,
        allow_uncalibrated=False,
        annotate=True,
        fg_filter=True,
        yolo_half=False, yolo_group_size=1,
        yolo_trt=False, trt_cache_dir=None,
        yolo_trt_rect=False, yolo_trt_batch=1,
        vballnet_pred_step=1,
        vballnet_trt=False, vballnet_batch=1,
        ball_imgsz=None,
        ball_classes=None,
        player_tracker="bytetrack", reid_model=None, human_review=False,
        set_boundaries=None):

    if human_review and not identify:
        raise ValueError("--human-review requiere --identify")
    if isinstance(yolo_trt_batch, bool) or not (1 <= int(yolo_trt_batch) <= 16):
        raise ValueError("yolo_trt_batch debe estar entre 1 y 16")
    yolo_trt_batch = int(yolo_trt_batch)
    yolo_trt_rect = bool(yolo_trt_rect)
    if isinstance(vballnet_batch, bool) or not (1 <= int(vballnet_batch) <= 16):
        raise ValueError("vballnet_batch debe estar entre 1 y 16")
    vballnet_batch = int(vballnet_batch)
    vballnet_trt = bool(vballnet_trt)
    player_tracking.validate_tracker(player_tracker, pose_mode, reid_model)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if isinstance(vballnet_pred_step, bool) or int(vballnet_pred_step) not in (1, 3):
        raise ValueError(
            f"vballnet_pred_step inválido: {vballnet_pred_step!r} (válidos: 1 o 3)"
        )
    vballnet_pred_step = int(vballnet_pred_step)
    pose_stride = int(pose_stride)
    if pose_stride < 1:
        raise ValueError(f"pose_stride debe ser >= 1 (recibido: {pose_stride})")
    if pose_mode is None:
        pose_mode = "none"
    yolo_trt = bool(yolo_trt)
    yolo_half = bool(yolo_half or yolo_trt)
    if not isinstance(yolo_group_size, int) or not 1 <= yolo_group_size <= 16:
        raise ValueError("yolo_group_size debe estar entre 1 y 16")
    if yolo_group_size > 1 and pose_mode != "yolo":
        raise ValueError("--yolo-group-size > 1 requiere --pose yolo")
    if (yolo_trt_rect or yolo_trt_batch > 1) and pose_mode != "yolo":
        raise ValueError("--yolo-trt-rect / --yolo-trt-batch requieren --pose yolo")
    if pose_mode not in ("none", "yolo", "rfdetr"):
        raise ValueError(
            f"pose_mode inválido: {pose_mode!r} (válidos: 'none', 'yolo', 'rfdetr')"
        )
    if pose_mode == "rfdetr" or ball_detector == "rfdetr":
        from rfdetr_backend import validate_options
        validate_options(pose_mode, person_model_path, person_imgsz,
                         yolo_half, yolo_trt, ball_detector, ball_model_path)
    if pose_mode == "yolo" and ball_detector == "yolo" and not ball_model_path:
        raise ValueError(
            "--pose yolo usa un modelo YOLO-pose (solo clase 0 'person', sin clase 32 "
            "'sports ball'). Usa --ball-detector vballnet (con --vballnet-model) o pasa "
            "un detector de balón separado con --ball-model <ruta .pt>."
        )

    # Auto-calibracion: si se pasa court_model (keypoints) y/o court_seg_model
    # (segmentacion pre-entrenada, sin entrenar), intentar calibrar solo.
    # Si funciona, se usa esa calibracion. Si falla, cae al cal.json manual
    # (si existe) o aborta pidiendo MIRA.
    calibrated = True
    cal = None
    cal_src = None
    cal_artefacto = None
    if (court_model is not None or court_seg_model is not None
            or court_sam is not None):
        auto_cal = None

        if court_model is not None:
            from court_keypoints import auto_calibrate
            print("[•] Intentando auto-calibracion con modelo de cancha (keypoints)...")
            auto_cal = auto_calibrate(video_path, court_model,
                                      court_size=court_size, net_side=net_side)

        # Fallback sin entrenar: segmentacion de cancha pre-entrenada. Produce
        # el mismo cal.json y la misma convencion de coordenadas que
        # court_keypoints, asi que zone_for_court_pos sigue siendo valido.
        if auto_cal is None and court_seg_model is not None:
            from court_segmentation import auto_calibrate_seg
            print("[•] Intentando auto-calibracion por segmentacion (sin entrenar)...")
            auto_cal = auto_calibrate_seg(video_path, court_seg_model,
                                          qc_path=str(out / "cal_check.jpg"),
                                          court_size=court_size, net_side=net_side)

        # Fallback por SAM3 SOLO: segmenta el PISO con prompt de texto (ignora
        # las lineas de basket que envenenan a los otros metodos). Lento en
        # CPU. Mismo cal.json y convencion.
        if auto_cal is None and court_sam is not None:
            from sam_court_calibration import auto_calibrate_sam
            print("[•] Intentando auto-calibracion por SAM3 (sin entrenar)...")
            auto_cal = auto_calibrate_sam(video_path, weights=court_sam,
                                          device=device_utils.pick_torch_device(),
                                          qc_path=str(out / "cal_check.jpg"),
                                          court_size=court_size, net_side=net_side)

        if auto_cal is not None:
            cal = auto_cal
            cal_src = "auto-calibración"
            (out / "cal_auto.json").write_text(json.dumps(cal, indent=2))
            cal_artefacto = out / "cal_auto.json"
            print(f"[•] Auto-calibracion OK — guardada en {out/'cal_auto.json'}")
            if not auto_cal.get("pixel_corners"):
                # court_keypoints puede omitir pixel_corners con esquinas
                # parciales → el filtro del balón degradará a proyección y
                # perderá la mayoría de las detecciones aéreas. Avisar AQUÍ,
                # fuerte, no solo con el print chico de más abajo.
                print("⚠⚠ La auto-calibración NO trae pixel_corners: el filtro "
                      "del balón correrá DEGRADADO (modo proyección). Para el "
                      "filtro completo recalibra con otro backend "
                      "(--court-sam / --court-motion) o calibrate_assisted.")
        elif calibration_path is not None:
            print("[•] Auto-calibracion fallo — usando cal.json manual.")
            cal = json.loads(Path(calibration_path).read_text())
            cal_src = str(calibration_path)
            cal_artefacto = Path(calibration_path)
        elif allow_uncalibrated:
            print("⚠ Auto-calibracion fallo — continuando SIN calibración "
                  "(solo coords de imagen; analíticas espaciales desactivadas).")
            calibrated = False
        else:
            raise RuntimeError(
                "Auto-calibracion fallo y no se dio --calibration manual. "
                "Calibra con MIRA y pasa el cal.json."
            )
    else:
        if calibration_path is None:
            if allow_uncalibrated:
                calibrated = False
            else:
                raise RuntimeError(
                    "Falta calibracion: pasa --calibration cal.json o "
                    "--court-model modelo.pt"
                )
        else:
            cal = json.loads(Path(calibration_path).read_text())
            cal_src = str(calibration_path)
            cal_artefacto = Path(calibration_path)

    if calibrated:
        # Frame representativo para el gate geométrico (alineación de líneas + umbral
        # de reproyección escalado al frame). Si no se puede leer, el gate corre en
        # modo shape+reproyección, sin alineación de líneas.
        gate_frame, max_reproj = None, None
        try:
            _gc = cv2.VideoCapture(video_path)
            # En modo dinámico el ancla de la H inicial es el primer cuadro del clip.
            if not track_court:
                _gc.set(cv2.CAP_PROP_POS_FRAMES,
                        max(0, int(_gc.get(cv2.CAP_PROP_FRAME_COUNT)) // 2))
            _ok, gate_frame = _gc.read()
            _gc.release()
            if not _ok:
                gate_frame = None
            else:
                max_reproj = court_constants.reproj_threshold_px(gate_frame.shape)
        except Exception:
            gate_frame = None
        cal, cal_gate = prepare_calibration(
            cal, cal_src, gate_frame, max_reproj, track_court=track_court)
        # Fin de la fase de calibración. Suelta la VRAM que reservaron SAM3 /
        # LocateAnything (el caching allocator de torch la retiene aunque el modelo
        # ya salió de scope) para que el tracking arranque con la GPU limpia — clave
        # en GPUs de 8 GB, donde calibración + tracking no deben sumar.
        device_utils.free_torch_memory()
        H = np.array(cal["homography_matrix"], dtype=np.float64)
        # Calibración ADAPTABLE (--track-court): la cancha es un plano; si la cámara
        # se mueve, seguimos puntos del piso por flujo óptico y actualizamos H frame
        # a frame (court_tracker.CourtTracker). Así la cal SIGUE a la cámara sin
        # re-calibrar. _court_tracker se crea perezosamente con el 1er frame.
        H_base = H.copy()
        _court_tracker = None
        court_w, court_h = cal["court_size_m"]
        ppm = cal["pixels_per_meter"]
        H_w_sign = court_constants.court_w_sign(H, (court_w, court_h), ppm)
        half_court = cal.get("half_court", False)
        court_horizon_y = cal.get("court_horizon_y", None)
        # Borde donde está la red (metros). En media cancha define qué extremo es
        # frente vs zaga; lo fija la calibración (ver detect_net_side). Default 0.0
        # = red en y=0 (compatibilidad con cal.json viejos).
        net_y = cal.get("net_y", 0.0)

        # ROI de zona de juego en píxeles de imagen. Descarta público/banca/equipo
        # lejano que se proyecta dentro del rango de cancha pero está fuera de la
        # cancha EN LA IMAGEN. Ver court_roi_polygon() para el porqué.
        roi_poly = court_roi_polygon(H, court_w, court_h, ppm, roi_margin_m) if use_roi else None
        if use_roi and roi_poly is None:
            print("⚠ ROI desactivado: homografía no invertible.")
        max_h_ratio = cal.get("max_person_height_ratio", 0.55)
        max_w_ratio = cal.get("max_person_width_ratio", 0.28)
    else:
        device_utils.free_torch_memory()
        cal = {}
        cal_gate = None
        H = None
        H_base = None
        _court_tracker = None
        court_w, court_h = None, None
        ppm = None
        H_w_sign = None
        half_court = False
        court_horizon_y = None
        net_y = None
        roi_poly = None
        use_roi = False
        if track_court:
            print("⚠ --track-court desactivado: requiere calibración de cancha.")
            track_court = False
        if birdseye:
            print("⚠ --birdseye desactivado: requiere calibración de cancha.")
            birdseye = False
        max_h_ratio = 0.55
        max_w_ratio = 0.28

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"No pude abrir video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    Hf = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if total_frames <= 0:
        # Algunos contenedores mp4 MIENTEN sobre el nº de frames (memoria CLARA);
        # 0/negativo rompe `for i in range(total_frames)` y divide por cero en
        # duración (total_frames/fps) y en el % de progreso (frame/total_frames).
        raise ValueError(
            f"El video reporta {total_frames} frames (contenedor corrupto/streaming). "
            f"Re-codifica: ffmpeg -i in.mp4 -c:v libx264 out.mp4")
    if W <= 0 or Hf <= 0:
        raise ValueError(f"Resolución de video inválida: {W}x{Hf}")
    if not _valid_fps(fps):
        # Algunos codecs/containers reportan FPS 0 — sin este guard, todo lo
        # que divide por fps (duración, stitching, rallies) muere con
        # ZeroDivisionError. 30 es el fallback menos malo para video de celular.
        print(f"⚠ El video reporta FPS inválido ({fps}); asumiendo 30. "
              "Las duraciones pueden quedar desfasadas.")
        fps = 30.0

    tracker_check = None
    tracker_label = "ByteTrack"
    if player_tracker == "deepocsort":
        tracker_label = "Deep OC-SORT"
        tracker_arg, deep_cfg = player_tracking.deepocsort_config(out, fps, reid_model)
        tracker_check = player_tracking.DeepOCSortCheck(deep_cfg)
        print(f"[Deep OC-SORT] track_buffer={deep_cfg['track_buffer']} (0.50s @ {fps:.1f}fps) "
              f"delta_t={deep_cfg['delta_t']} match_thresh={deep_cfg['match_thresh']} "
              f"ReID={Path(deep_cfg['model']).name} GMC={deep_cfg['gmc_method']}")

    rf_pose = pose_mode == "rfdetr"
    _person_weights = person_model_path if rf_pose else _resolve_person_model(person_model_path, pose_mode)
    _person_model_label = "RF-DETR Keypoint Preview" if rf_pose else Path(str(_person_weights)).stem

    print("\n┌─ CLARA v0.8 ─────────────────────────────")
    print(f"│ Video: {Path(video_path).name}")
    print(f"│ {W}x{Hf} @ {fps:.1f}fps | {total_frames/fps/60:.2f} min")
    if calibrated:
        print(f"│ Cancha: {court_w}x{court_h}m {'[HALF]' if half_court else '[FULL]'}")
    else:
        print("│ Cancha: SIN CALIBRACIÓN (solo coords de imagen)")
    print(f"│ Balón: {ball_detector}")
    _pose_banner = pose_mode
    if pose_mode in ("yolo", "rfdetr"):
        _pose_banner += (
            f" ({_person_model_label}, pose_stride={pose_stride})"
            if pose_stride > 1 else f" ({_person_model_label})"
        )
    print(f"│ Pose:  {_pose_banner}")
    print(f"│ Stride: {stride}")
    print("└──────────────────────────────────────────\n")

    # Reparto iGPU+CPU (fijo): si no hay acelerador utilizable (salvo CPU AMD),
    # aborta con qué instalar en vez de correr en CPU en silencio.
    print(device_utils.describe() + "\n")
    device_utils.require_acceleration()
    yolo_device = device_utils.pick_torch_device()
    device_utils.setup_runtime_env()

    # Plan multi-GPU local (ej. g2-standard-24 con 2x NVIDIA L4):
    # GPU 0 dedicada a YOLO26x-Pose TRT FP16; GPU 1 a VBallNet, ReID/aux y NVENC.
    gpu_plan = device_utils.resolve_cuda_gpu_plan(yolo_device)
    yolo_device = gpu_plan["yolo_device"]
    aux_device = gpu_plan["aux_device"]
    _vballnet_ort_device_id = gpu_plan["vballnet_device_id"]
    _nvenc_gpu_index = gpu_plan["nvenc_gpu"]
    if gpu_plan["multi_gpu"]:
        gnames = gpu_plan["gpu_names"]
        g0 = gnames[gpu_plan["yolo_gpu"]] if gpu_plan["yolo_gpu"] < len(gnames) else "NVIDIA GPU"
        g1 = gnames[gpu_plan["aux_gpu"]] if gpu_plan["aux_gpu"] < len(gnames) else "NVIDIA GPU"
        print(
            f"[Multi-GPU] {gpu_plan['gpu_count']} GPUs CUDA detectadas en la misma máquina:\n"
            f"  • GPU {gpu_plan['yolo_gpu']} ({yolo_device} · {g0}): YOLO26x-Pose\n"
            f"  • GPU {gpu_plan['aux_gpu']} ({aux_device} · {g1}): VBallNet CUDA + ReID/Aux + NVENC (-gpu {_nvenc_gpu_index})\n"
            f"  • CPU ({os.cpu_count() or '?'} vCPUs): Decode + {tracker_label} asociación + Analítica frame a frame"
        )

    # RESOLUCIÓN de detección. El default de YOLO (640) downscalea frames anchos
    # y PIERDE a las jugadoras chicas del fondo (vista frontal/lejana): a 640 se
    # detectan ~la mitad de las lejanas que a tamaño nativo. Auto = lado mayor
    # del frame, cap 1280 (sweet spot recall/velocidad en CPU). --imgsz lo fija.
    # Se calcula ANTES de cargar/exportar TensorRT para fijar la clave del .engine.
    eff_imgsz = person_imgsz if person_imgsz else min(max(int(W), int(Hf)), 1280)

    # Detector de personas: yolo26m (medium) por defecto; en GPU se puede subir
    # a yolo26x, o con --pose yolo a yolo26x-pose (detección + tracking + pose
    # COCO-17 en una sola pasada CUDA, sin sesión ORT extra).
    if (pose_mode == "yolo"
            and not _is_pose_model_name(_person_weights)
            and not Path(str(_person_weights)).is_file()):
        raise ValueError(
            f"--pose yolo requiere un modelo YOLO-pose (ej. {DEFAULT_POSE_MODEL}), "
            f"pero se recibió '{_person_weights}' (no existe localmente ni incluye '-pose')."
        )
    cuda_batched_pose = (
        not rf_pose
        and pose_mode == "yolo"
        and str(yolo_device).startswith("cuda")
        and (yolo_trt_rect or yolo_trt_batch > 1)
    )
    _trt_imgsz_hw = None
    if cuda_batched_pose and yolo_trt_rect:
        from yolo_pipeline import compute_static_letterbox_hw
        _trt_imgsz_hw = compute_static_letterbox_hw((Hf, W), eff_imgsz, stride=32)

    if rf_pose:
        from rfdetr_backend import RFDetrPose
        eff_imgsz = person_imgsz or 576
        person_model = RFDetrPose(_person_weights, eff_imgsz, yolo_device)
        _eff_yolo_trt, _active_engine_path = False, None
    else:
        _load_trt_kw = {}
        if _trt_imgsz_hw is not None:
            _load_trt_kw["trt_imgsz_hw"] = _trt_imgsz_hw
        if cuda_batched_pose and yolo_trt_batch > 1:
            _load_trt_kw["trt_batch"] = yolo_trt_batch
        person_model, yolo_device, _eff_yolo_trt, _active_engine_path = (
            _load_person_model_with_optional_trt(
                _person_weights,
                pose_mode=pose_mode,
                yolo_device=yolo_device,
                yolo_half=yolo_half,
                yolo_trt=yolo_trt,
                imgsz=eff_imgsz,
                trt_cache_dir=trt_cache_dir,
                **_load_trt_kw,
            )
        )
        if cuda_batched_pose and not str(yolo_device).startswith("cuda"):
            cuda_batched_pose = False
        if cuda_batched_pose:
            from yolo_pipeline import CudaBatchedYoloPoseAdapter
            _adapter_src = (
                str(_active_engine_path)
                if (_eff_yolo_trt and _active_engine_path is not None)
                else person_model
            )
            person_model = CudaBatchedYoloPoseAdapter(
                _adapter_src,
                device=yolo_device,
                batch_size=yolo_trt_batch,
                imgsz=eff_imgsz,
                static_hw=_trt_imgsz_hw,
                rect=yolo_trt_rect,
                fp16=bool(yolo_half or _eff_yolo_trt),
                classes=[0],
                reid_device=(aux_device if gpu_plan["multi_gpu"] else None),
            )
            _hw_lbl = (
                f"{person_model.static_hw[0]}x{person_model.static_hw[1]}"
                if person_model.static_hw else f"{eff_imgsz}x{eff_imgsz}"
            )
            print(
                f"[YOLO Directo] {Path(str(_person_weights)).name} en {yolo_device} "
                f"(format={person_model.format}, shape={_hw_lbl}, batch={person_model.batch_size}, "
                f"entrada={'FP16' if person_model.fp16 else 'FP32'}, tracker_desacoplado=True)"
            )
        elif (not rf_pose and player_tracker == "deepocsort"
              and gpu_plan["multi_gpu"]):
            from yolo_pipeline import route_ultralytics_tracker_reid_device
            route_ultralytics_tracker_reid_device(person_model, aux_device)

    _apply_cuda_thread_caps(yolo_device)
    _yolo_half_cuda = bool((yolo_half or _eff_yolo_trt) and str(yolo_device).startswith("cuda"))
    _eff_yolo_half = _yolo_half_cuda
    _yolo_input = _yolo_source = None
    if _eff_yolo_trt:
        _yolo_input, _yolo_source = _yolo_trt_input(person_model, cuda_batched_pose)
        _eff_yolo_half = None if _yolo_input is None else _yolo_input == "fp16"
        print(f"[YOLO] TensorRT activo en {yolo_device} ({Path(str(_active_engine_path)).name}) · "
              f"FP16 solicitado={yolo_half} · entrada={(_yolo_input or 'pendiente').upper()} · "
              "precisión interna sin verificar")
    elif cuda_batched_pose:
        _eff_yolo_half = person_model.fp16
    elif yolo_half and not _eff_yolo_half:
        print(f"⚠ --yolo-half ignorado: device activo es '{yolo_device}' (requiere CUDA).")
    elif _eff_yolo_half:
        _fp16_note = (
            "(single-pass YOLO-pose FP16; VballNet permanece en FP32)"
            if pose_mode == "yolo"
            else "(VballNet permanece en FP32)"
        )
        print(f"[YOLO] FP16 habilitado (--yolo-half) en {yolo_device} {_fp16_note}")

    pose_enabled = (pose_mode in ("yolo", "rfdetr"))

    # Embeddings de apariencia (ViT / C-RADIOv4) para re-ID/cosido y equipo.
    # Durante el bucle solo se capturan recortes espaciados (cero contención GPU);
    # la inferencia corre en lotes grandes tras crossings.partition() sobre la GPU libre.
    vit_embedder = None
    appearance = None
    appearance_buf = None
    vit_seconds = 0.0
    vit_valid_crops = 0
    if vit:
        vit_dev = aux_device if gpu_plan["multi_gpu"] else device_utils.pick_torch_device()
        try:
            vit_embedder = make_embedder(vit_model, vit_dev)
        except ImportError as e:
            if vit_model == RADIO_MODEL:
                raise RuntimeError(f"Faltan dependencias para {RADIO_MODEL}: {e}") from e
            print(f"⚠ ViT no disponible ({e}). pip install transformers")
            vit = False
        if vit_embedder is not None:
            appearance = (vit_embedder.identity() if vit_model == RADIO_MODEL else
                          dict(nombre=vit_model, descriptor=type(vit_embedder).__name__))
            from appearance_buffer import AppearanceBuffer
            from radio_embedder import prepare_crop as _radio_prepare_crop
            appearance_buf = AppearanceBuffer(
                fps=float(fps),
                pre_resize_fn=(_radio_prepare_crop if vit_model == RADIO_MODEL else None),
                max_crops_per_track=80,
            )
    VIT_MAX_OBS = 20

    # Identificación por número de jersey (Vertex AI Gemini Helium post-stitch).
    # Durante el loop NO corre ningún OCR ni llamada de red: solo cosecha recortes
    # de torso guiados por pose (cero impacto GPU). La inferencia multimodal y la
    # resolución de conflictos por lado corren después de stitch_tracks + filtrado.
    identifier = None
    if identify:
        if (id_engine is not None
                and str(id_engine).strip().lower() not in (
                    "", "vertex", "helium", "gemini-helium", str(id_model).strip().lower())):
            print(f"⚠ --id-engine={id_engine!r} está deprecado (PARSeq/GLM retirados); "
                  f"usando Vertex AI ({id_model}).")
        if id_stride is not None and id_stride != 1:
            print(f"⚠ --id-stride={id_stride} está deprecado: la cosecha en el loop "
                  "es solo CPU y espaciada temporalmente.")
        try:
            from jersey_id import JerseyIdentifier
            identifier = JerseyIdentifier(
                roster_path=roster_path,
                model=id_model,
                gcp_project=gcp_project,
                gcp_location=gcp_location,
                max_workers=id_max_workers,
                fps=float(fps),
                pass1_wide_count=2,
                initial_burst=4,
                enable_fallback_harvest=True,
                async_harvest=True,
            )
            print(f"[•] Identificación de jersey: Vertex AI {identifier.model} "
                  f"(location={identifier.gcp_location} · "
                  f"{'roster contexto' if roster_path else 'open-set 1-99'} · "
                  f"workers={identifier.max_workers})")
        except Exception as e:
            if human_review:
                raise
            print(f"⚠ Identificación no disponible ({e}). Continúo sin nombres.")
            identifier = None
    # Mapa de cosido {tid_fusionado: superviviente} para plegar los votos de
    # OCR de tracks partidos por ByteTrack tras stitch_tracks (ver resolve()).
    stitch_aliases = {}

    from tracking_continuity import (
        CrossingGuard,
        detect_camera_cuts,
        detect_side_change_epochs,
        dive_continuation,
        filter_sideline_staff_outliers,
        raw_spans,
    )
    crossings = CrossingGuard(fps, stride) if identifier is not None else None
    dive_boxes = 0
    raw_tracks = defaultdict(list)
    rejected_counts = defaultdict(int)
    ball_detections = []
    samples_processed = 0
    # Acumuladores del bloque `regime` (R1): población de personas con track
    # ANTES del re-filtro person_conf, para medir cuánto mata ese filtro y
    # dónde vive la confianza en este régimen de escala.
    regime_confs = []
    regime_n_prefilter = 0
    regime_n_postconf = 0

    # Validar los modelos de balón ANTES del tracking (la parte cara): un
    # --ball-model con typo se saltaba EN SILENCIO (y classes_to_track ya
    # había excluido la clase 32) → corrida entera sin un solo balón.
    if ball_detector == "yolo" and ball_model_path \
            and not Path(ball_model_path).exists():
        raise FileNotFoundError(
            f"--ball-model no encontrado: {ball_model_path}. "
            "Revisa la ruta o quita el flag para usar el YOLO base (clase 32).")
    if ball_detector == "vballnet" and (
            vballnet_model is None or not Path(vballnet_model).exists()):
        raise FileNotFoundError(
            "Para --ball-detector vballnet necesitas --vballnet-model <ruta .onnx>"
        )

    classes_to_track = [0] if (ball_detector != "yolo" or ball_model_path) else [0, 32]

    if player_tracker == "bytetrack":
        tracker_cfg = Path(__file__).parent / "bytetrack_clara.yaml"
        if identifier is not None:
            _tracker_buffer_s = 0.75
            _tracker_match_thresh = 0.75
        else:
            _tracker_buffer_s = 1.5
            _tracker_match_thresh = None
        tracker_arg = build_runtime_tracker_cfg(
            tracker_cfg, out, fps,
            buffer_s=_tracker_buffer_s,
            match_thresh=_tracker_match_thresh,
        )
        try:
            _eff_bt = (
                yaml.safe_load(Path(tracker_arg).read_text(encoding="utf-8"))
                if Path(tracker_arg).is_file() else {}
            )
        except Exception:
            _eff_bt = {}
        print(f"[ByteTrack] track_buffer={_eff_bt.get('track_buffer')} "
              f"(buffer_s={_tracker_buffer_s} @ {fps:.1f}fps) · "
              f"match_thresh={_eff_bt.get('match_thresh')} · "
              f"mode={'ocr' if identifier is not None else 'default'}")

        if rf_pose or cuda_batched_pose:
            person_model.start_tracker(_eff_bt)
    elif cuda_batched_pose and player_tracker == "deepocsort":
        person_model.start_tracker(deep_cfg)

    # Optimización Fase 2: Cargar y validar modelo dedicado de balón antes del loop.
    ball_model = None
    rf_ball = None
    _ball_yolo_info = None
    _ball_yolo_sha256, _ball_yolo_bytes = (None, None)
    _ball_yolo_device = None
    _eff_ball_imgsz = None
    _is_ball_yolo_trt = False
    _eff_ball_yolo_half = False
    _ball_yolo_precision = None
    _ball_yolo_backend = None
    if ball_detector == "rfdetr":
        from rfdetr_backend import RFDetrBall
        rf_ball = RFDetrBall(ball_model_path, aux_device)
    elif ball_detector == "yolo" and ball_model_path:
        _is_ball_yolo_trt = str(ball_model_path).lower().endswith(".engine")
        ball_model = (
            YOLO(ball_model_path, task="detect")
            if _is_ball_yolo_trt else YOLO(ball_model_path)
        )
        _ball_yolo_info = _validate_and_resolve_ball_yolo_model(
            ball_model, ball_model_path, ball_classes=ball_classes,
        )
        _ball_yolo_sha256, _ball_yolo_bytes = _hash_file_sha256_and_size(ball_model_path)
        _eff_ball_imgsz = _resolve_ball_yolo_imgsz(ball_model, ball_imgsz=ball_imgsz, default=640)
        _ball_yolo_device = aux_device
        if not _is_ball_yolo_trt and _ball_yolo_device != "cpu":
            try:
                ball_model.to(_ball_yolo_device)
            except Exception as e:
                print(f"⚠ Ball model no pudo usar '{_ball_yolo_device}' ({e}); usando CPU.")
                _ball_yolo_device = "cpu"
        _eff_ball_yolo_half = bool(
            (_is_ball_yolo_trt or _yolo_half_cuda)
            and str(_ball_yolo_device).startswith("cuda")
        )
        _ball_yolo_precision = None if _is_ball_yolo_trt else ("fp16" if _eff_ball_yolo_half else "fp32")
        _ball_yolo_backend = "tensorrt" if _is_ball_yolo_trt else "pytorch"
        print(
            f"[Ball YOLO] model={Path(str(ball_model_path)).name} "
            f"task={_ball_yolo_info['task']} classes={_ball_yolo_info['class_ids']} "
            f"({_ball_yolo_info['mapping_source']}) imgsz={_eff_ball_imgsz} "
            f"device={_ball_yolo_device} precision={_ball_yolo_precision or 'pendiente'} "
            f"conf={ball_conf}"
        )

    # Fusión Fase 2: VballNet en tiempo real si no hay cache.
    # Reusar SHA-256 de video y modelo dentro de la corrida (cache + proveniencia + predictor).
    _video_sha256, _video_bytes = _hash_file_sha256_and_size(video_path)
    _vball_model_sha256, _vball_model_bytes = (
        _hash_file_sha256_and_size(vballnet_model)
        if ball_detector == "vballnet" and vballnet_model is not None
        else (None, None)
    )
    vballnet_predictor = None
    vballnet_new_raw_dets = []
    _vball_replayed_raw_dets = []
    vballnet_cached_dets = None
    _vball_cache_hit = False
    _vball_cache_model_meta = None
    _vball_cache_eligible = None
    _vball_cache_admitted = None
    if ball_detector == "vballnet":
        _cached_entry = None
        if vballnet_cache:
            _cached_entry = _load_vballnet_cache(
                video_path, vballnet_model,
                vballnet_threshold, vballnet_stride,
                pred_step=vballnet_pred_step,
                return_meta=True,
                expected_frames=total_frames,
                video_sha256=_video_sha256, video_bytes=_video_bytes,
                model_sha256=_vball_model_sha256, model_bytes=_vball_model_bytes,
            )
        if _cached_entry is not None:
            _vball_cache_hit = True
            if isinstance(_cached_entry, dict):
                _raw_cached_list = _cached_entry.get("detections") or []
                _vball_cache_model_meta = _cached_entry.get("model_meta")
                _vball_cache_eligible = _cached_entry.get("eligible_frames")
                _vball_cache_admitted = _cached_entry.get("admitted_frames")
            else:
                _raw_cached_list = list(_cached_entry)
            vballnet_cached_dets = deque(sorted(_raw_cached_list, key=lambda d: int(d["frame"])))
            print(
                f"[VballNet] cache HIT: {len(vballnet_cached_dets)} detecciones "
                f"(stride={vballnet_stride}, pred_step={vballnet_pred_step}, "
                f"eligible={_vball_cache_eligible}) — proyectando en el loop (0 forwards)"
            )
        else:
            from ball_vballnet import VballNetPredictor
            _vb_params = inspect.signature(VballNetPredictor.__init__).parameters
            _vb_has_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in _vb_params.values()
            )
            _vb_kw = {"threshold": vballnet_threshold}
            if _vb_has_kw or "pred_step" in _vb_params:
                _vb_kw["pred_step"] = vballnet_pred_step
            if _vb_has_kw or "input_stride" in _vb_params:
                _vb_kw["input_stride"] = vballnet_stride
            if _vb_has_kw or "file_sha256" in _vb_params:
                _vb_kw["file_sha256"] = _vball_model_sha256
            if _vb_has_kw or "file_bytes" in _vb_params:
                _vb_kw["file_bytes"] = _vball_model_bytes
            if _vballnet_ort_device_id is not None and (
                _vb_has_kw or "ort_device_id" in _vb_params
            ):
                _vb_kw["ort_device_id"] = _vballnet_ort_device_id
            if vballnet_trt and str(aux_device).startswith("cuda") and (
                _vb_has_kw or "use_trt" in _vb_params
            ):
                _vb_kw["use_trt"] = True
                if _vb_has_kw or "trt_cache_dir" in _vb_params:
                    _vb_kw["trt_cache_dir"] = trt_cache_dir
            if vballnet_batch > 1 and (_vb_has_kw or "batch_size" in _vb_params):
                _vb_kw["batch_size"] = vballnet_batch
            vballnet_predictor = VballNetPredictor(vballnet_model, **_vb_kw)
            if calibrated and not track_court:
                _vb_poly = ball_valid_region(cal, Hf, W)
                if _vb_poly is not None and hasattr(vballnet_predictor, "set_valid_region"):
                    vballnet_predictor.set_valid_region(_vb_poly, W, Hf)
            print(
                f"[VballNet] Iniciando predictor para fusión en tiempo real "
                f"(stride={vballnet_stride}, pred_step={vballnet_pred_step})..."
            )

    # ── Bloque `run`: RÉGIMEN DE PERCEPCIÓN (Isaac, 2026-07-12) ─────────────
    # Se construye AQUÍ, con todos los modelos ya cargados y ANTES del loop:
    # si el régimen no se puede determinar completo, el run muere AHORA con
    # exit≠0 (regla dura) y no después de horas de cómputo. Un enriched sin
    # run completo no debe existir.
    from run_provenance import (RegistroRun, RunProvenanceError,
                                sha256_archivo)
    try:
        registro = RegistroRun()
        _vp = Path(video_path)
        # CLARA hashea el archivo que REALMENTE lee; si es proxy SDR y el
        # original convive en disco, se registran ambos.
        _orig = (_vp.with_name(_vp.name.replace("_sdr", ""))
                 if "_sdr" in _vp.stem else None)
        registro.fuente(
            _vp,
            video_original=(_orig if (_orig is not None and _orig.exists()) else None),
            source_sha256=_video_sha256,
        )
        registro.resolucion(eff_imgsz)

        if _eff_yolo_trt:
            _yolo_ckpt = (
                _person_weights
                if Path(str(_person_weights)).is_file()
                else (_active_engine_path or getattr(person_model, "ckpt_path", None) or _person_weights)
            )
            _raw_stem = Path(str(_person_weights)).stem
            _yolo_name = (
                _raw_stem.split("_")[0]
                if str(_person_weights).lower().endswith(".engine") and "_imgsz" in _raw_stem
                else _raw_stem
            )
        else:
            _yolo_ckpt = getattr(person_model, "ckpt_path", None) or _person_weights
            _yolo_name = Path(str(_yolo_ckpt)).stem
        # En TensorRT solo se conoce la entrada, nunca inferir la aritmética de las capas.
        _yolo_identity = (
            {"input_dtype": _yolo_input, "fp16_requested": yolo_half}
            if _eff_yolo_trt else {"precision": "fp16" if _eff_yolo_half else None}
        )
        if rf_pose:
            rf_identity = person_model.identity()
            registro.modelo("deteccion", **rf_identity, threshold=min(person_conf, ball_conf))
        else:
            registro.modelo("deteccion", nombre=_yolo_name,
                            checkpoint=Path(str(_yolo_ckpt)).name,
                            checkpoint_sha256=sha256_archivo(_yolo_ckpt),
                            group_size=yolo_group_size if yolo_group_size > 1 else None,
                            **_yolo_identity,
                            backend=("tensorrt" if _eff_yolo_trt else None),
                            engine=(Path(str(_active_engine_path)).name if _eff_yolo_trt and _active_engine_path else None))
        import ultralytics
        registro.modelo(
            "tracking", nombre=f"{tracker_label} (ultralytics)",
            version=getattr(ultralytics, "__version__", None),
            config=Path(tracker_arg).name,
            config_sha256=(sha256_archivo(tracker_arg)
                           if Path(tracker_arg).is_file() else None),
            **({"reid_model": Path(deep_cfg["model"]).name,
                "reid_sha256": sha256_archivo(deep_cfg["model"]),
                "track_buffer": deep_cfg["track_buffer"], "delta_t": deep_cfg["delta_t"]}
               if tracker_check else {}))

        if ball_detector == "vballnet":
            registro.modelo(
                "ball", nombre="VballNet",
                checkpoint=Path(str(vballnet_model)).name,
                checkpoint_sha256=(
                    _vball_model_sha256
                    if _vball_model_sha256 is not None
                    else sha256_archivo(vballnet_model)
                ),
                pred_step=int(vballnet_pred_step),
            )
        elif rf_ball is not None:
            registro.modelo("ball", **rf_ball.identity(), threshold=ball_conf, stride=stride)
        elif ball_detector == "yolo" and ball_model_path:
            registro.modelo(
                "ball", nombre="YOLO (ball)",
                checkpoint=Path(str(ball_model_path)).name,
                checkpoint_sha256=(
                    _ball_yolo_sha256
                    if _ball_yolo_sha256 is not None
                    else sha256_archivo(ball_model_path)
                ),
                task=(_ball_yolo_info["task"] if _ball_yolo_info else "detect"),
                classes=(_ball_yolo_info["class_ids"] if _ball_yolo_info else None),
                imgsz=_eff_ball_imgsz,
                precision=_ball_yolo_precision,
            )
        elif ball_detector == "yolo":
            registro.modelo("ball",
                            nombre=f"{_yolo_name} clase sports-ball (checkpoint de "
                                   "deteccion)",
                            checkpoint_sha256=sha256_archivo(_yolo_ckpt))
        else:
            registro.modelo("ball", habilitado=False)

        if rf_pose:
            registro.modelo("pose", **rf_identity, stride=pose_stride, schema="COCO-17")
        elif pose_mode == "yolo":
            registro.modelo("pose", nombre=f"YOLO-pose ({_yolo_name})",
                            checkpoint=Path(str(_yolo_ckpt)).name,
                            checkpoint_sha256=sha256_archivo(_yolo_ckpt),
                            version=getattr(ultralytics, "__version__", None),
                            **_yolo_identity,
                            backend=("tensorrt" if _eff_yolo_trt else None),
                            engine=(Path(str(_active_engine_path)).name if _eff_yolo_trt and _active_engine_path else None),
                            stride=(pose_stride if pose_stride > 1 else None))
        else:
            registro.modelo("pose", habilitado=False)

        if appearance:
            registro.modelo("apariencia", **appearance)
        if identifier is not None:
            registro.modelo(
                "ocr", nombre=f"vertex_ai({identifier.model})",
                **identifier.identidades())
        else:
            registro.modelo("ocr", habilitado=False)

        if calibrated:
            registro.calibracion(
                cal_artefacto,
                gate_score=json.loads(json.dumps(cal_gate, default=str)),
                visual_qc=visual_qc)
        else:
            registro.calibracion(habilitado=False)
        run_block = registro.bloque()
        _half_tag = (f", entrada_yolo={_yolo_input}" if _yolo_input else
                     ", yolo_fp16" if _eff_yolo_half else "")
        _pstride_tag = (
            f", pose_stride={pose_stride}"
            if (pose_enabled and pose_stride > 1) else ""
        )
        print(f"[run] régimen completo — run_id={run_block['run_id']} "
              f"(commit {run_block['clara_commit']}, imgsz {eff_imgsz}{_half_tag}{_pstride_tag}, "
              f"visual_qc={run_block['calibracion']['visual_qc']})")
    except RunProvenanceError as e:
        print(f"✗ {e}")
        raise SystemExit(2)

    journal = None
    checkpoint_uri = os.environ.get("CLARA_CHECKPOINT_URI")
    if checkpoint_uri:
        if (pose_mode != "yolo" or ball_detector != "vballnet" or vballnet_predictor is None
                or yolo_group_size != 1
                or (yolo_trt_batch > 1 and not cuda_batched_pose)
                or stride != 1 or vballnet_pred_step != 1
                or vballnet_stride != 1 or (identify and identifier is None)):
            raise CheckpointError(
                "El checkpoint durable requiere YOLO-pose + VballNet sin caché, "
                "stride/vballnet-stride/pred-step iguales a 1 y yolo_group_size=1 "
                "(los modos acelerados TRT rect/batch y ViT/C-RADIOv4 sí están soportados)"
            )
        contract = dict(
            **image_identity(os.environ), run=run_block, tracker=player_tracker,
            ultralytics_version=getattr(ultralytics, "__version__", None),
            yolo_trt_rect=bool(yolo_trt_rect),
            yolo_trt_batch=int(yolo_trt_batch),
            cuda_batched_pose=bool(cuda_batched_pose),
            vballnet_trt=bool(vballnet_trt),
            vballnet_batch=int(vballnet_batch),
            vit=bool(vit),
            vit_model=(vit_model if vit else None),
            engine=sha256_archivo(_active_engine_path) if _active_engine_path else None,
            resolution=[W, Hf], fps=fps, min_track_samples=min_track_samples,
            pose_stride=pose_stride, person_conf=person_conf, ball_conf=ball_conf,
            vballnet_threshold=vballnet_threshold, track_court=track_court,
            fg_filter=fg_filter, use_roi=use_roi, roi_margin=roi_margin_m,
            physics=ball_physics_gate, roster=sha256_archivo(roster_path) if roster_path else None,
            project=gcp_project, location=gcp_location, human_review=human_review,
            args_sha256=hashlib.sha256(json.dumps(sys.argv[1:]).encode()).hexdigest(),
        )
        journal = Journal(Bucket(checkpoint_uri), contract, total_frames,
                          int(os.getenv("CLARA_CHECKPOINT_FRAMES", "300")))
        if identifier is not None:
            identifier.checkpoint = journal

    # Inicialización del pipeline asíncrono y paralelo
    pool = InferencePool()

    # Acumuladores ligeros de tiempo por etapa (perf_counter, <0.01 ms/frame)
    _t_decode_s = 0.0
    _t_yolo_s = 0.0
    _t_vball_s = 0.0
    _t_pose_cpu_s = 0.0
    _t_id_harvest_s = 0.0
    _t_ball_yolo_s = 0.0
    _frames_read = 0
    _track_stage = "rfdetr_track" if rf_pose else "yolo_track"
    _t_rf_ball_s = 0.0
    _rf_ball_calls = 0
    _yolo_calls = 0
    _vball_calls = 0
    _ball_yolo_calls = 0
    _ball_yolo_candidates = 0
    _ball_yolo_accepted_candidates = 0
    _ball_yolo_accepted_frames = set()
    _ball_yolo_call_kw = None
    if ball_model is not None:
        _ball_yolo_call_kw = {
            "verbose": False,
            "conf": ball_conf,
            "imgsz": _eff_ball_imgsz,
            "device": _ball_yolo_device,
            **_yolo_track_extra_kwargs(
                _eff_ball_yolo_half, is_trt_engine=_is_ball_yolo_trt
            ),
        }
        if _ball_yolo_info and _ball_yolo_info["class_ids"] is not None:
            _ball_yolo_call_kw["classes"] = list(_ball_yolo_info["class_ids"])
    _yolo_kw = dict(
        classes=classes_to_track, conf=min(person_conf, ball_conf),
        device=yolo_device, imgsz=eff_imgsz, verbose=False,
        **_yolo_track_extra_kwargs(_eff_yolo_half, is_trt_engine=_eff_yolo_trt),
    )
    _eff_loop_batch_size = (
        person_model.batch_size if cuda_batched_pose else yolo_group_size
    )
    if yolo_group_size > 1 and not cuda_batched_pose:
        from yolo_pipeline import SequentialPosePredictor
        _yolo_kw["predictor"] = SequentialPosePredictor
        print(f"[YOLO] Grupos de {yolo_group_size} frames consecutivos, batch de red = 1")

    # Cada contador pertenece a un único worker. Se leen al terminar el bucle.
    _forward_s = _assoc_s = 0.0
    _checkpoint_snap_fn = (
        journal.make_snapshot_hook(tracker_check)
        if (journal is not None and cuda_batched_pose) else None
    )

    _yolo_async_prep = bool(
        cuda_batched_pose
        and hasattr(person_model, "prepare_chunk")
        and hasattr(person_model, "forward_prepared")
    )

    def _prepare_yolo_batch(images, abort_event):
        return person_model.prepare_chunk(images, abort_event=abort_event)

    def _run_yolo_forward_timed(images_or_prepared):
        nonlocal _forward_s
        _t0 = time.perf_counter()
        if _yolo_async_prep:
            _preds = person_model.forward_prepared(images_or_prepared)
        else:
            _preds = person_model.forward_chunk(images_or_prepared)
        dt = time.perf_counter() - _t0
        _forward_s += dt
        return _preds, dt

    def _run_yolo_assoc_timed(preds_cpu, images):
        nonlocal _assoc_s
        _t0 = time.perf_counter()
        _res = person_model.finish_track_chunk(
            preds_cpu, images, _yolo_kw["conf"],
            checkpoint_snapshot_fn=_checkpoint_snap_fn,
        )
        if tracker_check:
            tracker_check.observe(person_model.predictor, len(images))
        dt = time.perf_counter() - _t0
        _assoc_s += dt
        return _res, dt

    def _run_yolo_timed(images):
        _t0 = time.perf_counter()
        if rf_pose:
            _res = [person_model.track_frame(images[0], _yolo_kw["conf"])]
        else:
            _res = person_model.track(
                images if yolo_group_size > 1 else images[0],
                persist=True, tracker=tracker_arg, **_yolo_kw,
            )
            if tracker_check:
                tracker_check.observe(person_model.predictor, len(images))
        return _res, (time.perf_counter() - _t0)

    def _run_rf_ball_timed(img, fidx):
        t0 = time.perf_counter()
        detections = rf_ball.detect(img, ball_conf)
        return detections, time.perf_counter() - t0

    def _run_vball_timed(img, fidx):
        _t0 = time.perf_counter()
        _det = vballnet_predictor.update(img, fidx)
        _dt = time.perf_counter() - _t0
        if _det is None:
            _dets = []
        elif isinstance(_det, list):
            _dets = _det
        else:
            _dets = [_det]
        return _dets, _dt

    _vball_async_prep = bool(
        vballnet_predictor is not None
        and rf_ball is None
        and vballnet_batch > 1
        and vballnet_stride == 1
        and vballnet_pred_step == 1
        and getattr(vballnet_predictor, "_supports_dynamic_batch", False)
        and hasattr(vballnet_predictor, "prepare_batch")
        and hasattr(vballnet_predictor, "update_prepared_batch")
    )

    def _prepare_vball_batch(images, abort_event):
        return vballnet_predictor.prepare_batch(images, abort_event=abort_event)

    def _run_vball_batch_timed(images_or_prepared, start_idx):
        _t0 = time.perf_counter()
        if _vball_async_prep:
            _indices = list(range(start_idx, start_idx + images_or_prepared.n))
            _per_frame = vballnet_predictor.update_prepared_batch(images_or_prepared, _indices)
        else:
            _indices = list(range(start_idx, start_idx + len(images_or_prepared)))
            _per_frame = vballnet_predictor.update_batch(images_or_prepared, _indices)
        return _per_frame, (time.perf_counter() - _t0)

    _vball_flushed_holder = []

    def _run_vball_flush_timed():
        _t0 = time.perf_counter()
        _flushed = vballnet_predictor.flush()
        _vball_flushed_holder.append((list(_flushed or ()), time.perf_counter() - _t0))

    _court_seconds = 0.0
    homography_history = HomographyHistory(H_base) if (calibrated and track_court) else None
    _w_sign_cache = {}

    def _w_sign_for_H(H_mat):
        if H_mat is H_base or H_mat is H:
            return court_constants.court_w_sign(H_mat, (court_w, court_h), ppm) if track_court else H_w_sign
        arr = np.asarray(H_mat, dtype=np.float64)
        key = arr.tobytes()
        if key not in _w_sign_cache:
            _w_sign_cache[key] = court_constants.court_w_sign(arr, (court_w, court_h), ppm)
        return _w_sign_cache[key]

    def _append_vball_detection(det, *, record_raw=True):
        if record_raw:
            vballnet_new_raw_dets.append(det)
        else:
            _vball_replayed_raw_dets.append(det)
        if calibrated:
            _h_det = (
                homography_history.get(det["frame"])
                if homography_history is not None else H
            )
            cx_m, cy_m = project(_h_det, det["x"], det["y"], w_sign=_w_sign_for_H(_h_det))
            if cx_m is not None and cy_m is not None:
                bx_m, by_m = float(cx_m) / ppm, float(cy_m) / ppm
            else:
                bx_m, by_m = None, None
        else:
            bx_m, by_m = None, None
        ball_detections.append({
            "frame": int(det["frame"]),
            "img_x": float(det["x"]), "img_y": float(det["y"]),
            "court_x": bx_m,
            "court_y": by_m,
            "conf": det["confidence"],
            "area": det.get("area"), "peak": det.get("peak"),
        })

    # ── Invariante del tracker: frames CONSECUTIVOS ──────────────────────
    # El Kalman del tracker asocia detecciones por IoU asumiendo que ve
    # TODOS los frames del video, en orden. Si alguien reintroduce un salto
    # (vid_stride, o un `continue` que decime frames ANTES de person_model.track),
    # la jugadora se desplaza ~stride veces más en píxeles entre dos frames vistos,
    # el costo puede superar match_thresh y el tracker le asigna un ID nuevo →
    # tracks fragmentados. Lo peor: ocurre EN SILENCIO. Este contador convierte
    # cualquier salto futuro en un fallo ruidoso al consumir los resultados.
    _prev_tracked_idx = -1

    # ── Marcador de PROGRESO ────────────────────────────────────────────────
    # En runs en background stdout va bufferizado (no-TTY): sin flush el
    # avance es INVISIBLE desde fuera (aprendido en el scouting 2026-07-05:
    # 1h de run sin poder saber si iba a la mitad o al 90%). Dos canales:
    #   - línea flusheada cada ~10 s (legible en el log en vivo), y
    #   - out/progress.json cada ~2 s (parseable por UI/agente/monitor).
    _prog_t0 = None
    _prog_last_json = _prog_last_print = float("-inf")
    _prog_prev_print_done = 0
    _prog_prev_print_t = None

    def _prepare_inference(yolo_worker, ball_worker):
        nonlocal _prog_t0, _prog_prev_print_t
        if rf_pose:
            yolo_worker.submit(person_model.warmup, (Hf, W, 3)).result()
        if rf_ball is not None:
            ball_worker.submit(rf_ball.warmup, (Hf, W, 3)).result()
        _warmup_gpu(yolo_worker, ball_worker, person_model, vballnet_predictor,
                    (Hf, W, 3), _yolo_kw, _eff_yolo_trt)
        _prog_t0 = time.perf_counter()
        _prog_prev_print_t = _prog_t0

    def _replay():
        nonlocal _prog_t0, _prog_prev_print_done, _prog_prev_print_t, _t_yolo_s, _t_vball_s, _t_decode_s
        yield from journal.replay(reader, person_model, vballnet_predictor, tracker_check)
        if journal.resume_at:
            _prog_t0 -= journal.previous_s
            _prog_prev_print_done = journal.resume_at
            _prog_prev_print_t = time.perf_counter()
            _t_yolo_s = journal.prior_timing["yolo"]
            _t_vball_s = journal.prior_timing["vball"]
            _t_decode_s = journal.prior_timing["decode"]
        return journal.resume_at

    def _publish_progress(_done):
        if journal and _done <= journal.resume_at:
            return
        nonlocal _prog_last_json, _prog_last_print, _prog_prev_print_done, _prog_prev_print_t
        # El coste del primer grupo ya se pagó entero al recibir su primer cuadro.
        if _done < min(_eff_loop_batch_size, total_frames):
            return
        _now = time.perf_counter()
        if (_now - _prog_last_json >= 2.0) or _done == total_frames:
            _prog_last_json = _now
            _fps_ef = _done / max(_now - _prog_t0, 1e-6)
            _eta_s = int((total_frames - _done) / max(_fps_ef, 1e-6))
            _live_timing = _format_timing_summary(
                _frames_read, _t_decode_s, _t_yolo_s, _t_vball_s,
                0.0, _yolo_calls, _vball_calls,
                t_pose_cpu_s=_t_pose_cpu_s,
                t_id_harvest_s=_t_id_harvest_s,
                track_stage=_track_stage,
                rf_ball_timing=(_t_rf_ball_s, _rf_ball_calls) if rf_ball is not None else None,
            )
            try:
                (out / "progress.json").write_text(json.dumps({
                    "frame": _done, "total": total_frames,
                    "phase": "post_loop" if _done == total_frames else "inference",
                    "pct": round(100.0 * _done / total_frames, 1),
                    "fps_efectivo": round(_fps_ef, 2),
                    "eta_s": _eta_s,
                    "elapsed_s": int(_now - _prog_t0),
                    "timing_ms_per_frame": _live_timing["ms_per_frame"]}))
            except OSError:
                pass  # el progreso nunca debe tumbar el análisis
            if _now - _prog_last_print >= 10.0 or _done == total_frames:
                _inst_dt = max(_now - (_prog_prev_print_t or _prog_t0), 1e-6)
                _inst_fps = (_done - _prog_prev_print_done) / _inst_dt
                _prog_prev_print_done = _done
                _prog_prev_print_t = _now
                _prog_last_print = _now
                _ms = _live_timing["ms_per_frame"]
                print(f"[progreso] {_done}/{total_frames} "
                      f"({100.0 * _done / total_frames:.1f}%) · "
                      f"{_fps_ef:.1f} fps efectivos · "
                      f"ETA {_eta_s // 60}m{_eta_s % 60:02d}s"
                      f" | inst {_inst_fps:.1f} fps · "
                      f"yolo {_ms.get(_track_stage, 0.0):.1f}ms · "
                      f"vball {_ms.get('vballnet', 0.0):.1f}ms · "
                      f"dec {_ms.get('decode', 0.0):.1f}ms",
                      flush=True)

    reader = AsyncFrameReader(video_path).start()
    _flush_cb = (
        _run_vball_flush_timed
        if (vballnet_predictor is not None and hasattr(vballnet_predictor, "flush"))
        else None
    )
    ball_step = _run_vball_timed if vballnet_predictor is not None else None
    ball_batch_step = (
        _run_vball_batch_timed
        if (
            vballnet_predictor is not None
            and rf_ball is None
            and vballnet_batch > 1
            and vballnet_stride == 1
            and vballnet_pred_step == 1
            and hasattr(vballnet_predictor, "update_batch")
        )
        else None
    )
    if rf_ball is not None:
        ball_step = _run_rf_ball_timed
    inference = _ordered_inference(
        reader, total_frames, _eff_loop_batch_size,
        (_run_yolo_forward_timed if cuda_batched_pose else _run_yolo_timed),
        ball_step, stride if rf_ball is not None else vballnet_stride,
        prepare=_prepare_inference,
        flush_ball=_flush_cb, replay=_replay if journal else None,
        finish_track=(_run_yolo_assoc_timed if cuda_batched_pose else None),
        detect_ball_batch=ball_batch_step,
        prepare_track=(_prepare_yolo_batch if _yolo_async_prep else None),
        release_track=(getattr(person_model, "release_prepared", None) if _yolo_async_prep else None),
        prepare_ball_batch=(_prepare_vball_batch if _vball_async_prep else None),
        release_ball_batch=(getattr(vballnet_predictor, "release_prepared", None) if _vball_async_prep else None),
    )
    _diag_mid_idx = (total_frames // 2) if (save_diagnostic and total_frames > 0) else -1
    _diag_mid_frame = None
    roi_poly_f32 = _prepare_polygon_f32(roi_poly)
    # Pausar el GC cíclico durante el bucle caliente evita pausas stop-the-world
    # de varios segundos al crecer `raw_tracks` en partidos de 15-120 min (el
    # refcounting sigue liberando cada frame/tensor temporal al instante).
    _gc_was_enabled = gc.isenabled()
    if _gc_was_enabled:
        gc.collect()
        gc.disable()
    _yolo_snap = {}
    _vball_snap = {}
    _ball_yolo_snap = {}
    _had_vball_predictor = False
    _had_ball_model = False
    _had_rf_ball = (rf_ball is not None)
    try:
        for frame_idx, frame_img, r, future_vball, dt_dec, dt_yolo, group_start in inference:
            if frame_idx != _prev_tracked_idx + 1:
                raise RuntimeError(
                    f"{tracker_label} recibió frames NO consecutivos ({_prev_tracked_idx} → {frame_idx})"
                )
            _prev_tracked_idx = frame_idx
            _frames_read += 1
            _t_decode_s += dt_dec
            _t_yolo_s += dt_yolo
            _replayed = journal is not None and frame_idx < journal.resume_at
            _yolo_calls += int(group_start or _replayed)
            if frame_idx == _diag_mid_idx and frame_img is not None:
                _diag_mid_frame = frame_img.copy()

            # 1. Cal adaptable: actualizar H con flujo óptico. A 60fps la cámara
            # se desplaza poco entre frames — trackear cada 2do frame (reusando
            # la H del anterior) recorta ~10-15% del costo del run sin pérdida
            # medible de geometría (OPTIMIZACIONES.md #8, cazada en hardware
            # chico). El tracker sigue anclado a keyframes, así que saltarse
            # frames intermedios no acumula deriva extra.
            _court_boxes = None
            if track_court and frame_idx % 2 == 0:
                _court_start = time.perf_counter()
                _exclude_boxes = None
                if r.boxes is not None:
                    _r_cls = r.boxes.cls.int().cpu().tolist()
                    _r_xyxy = r.boxes.xyxy.cpu().numpy()
                    _court_boxes = (_r_cls, _r_xyxy)
                    _exclude_boxes = [box for c, box in zip(_r_cls, _r_xyxy) if c == 0]
                if _court_tracker is None:
                    from court_tracker import CourtTracker
                    _ct_init_params = inspect.signature(CourtTracker.__init__).parameters
                    _ct_kw = (
                        {"exclude_boxes": _exclude_boxes}
                        if "exclude_boxes" in _ct_init_params else {}
                    )
                    _court_tracker = CourtTracker(frame_img, H_base, court_w,
                                                  court_h, ppm, **_ct_kw)
                    _ct_upd_params = inspect.signature(_court_tracker.update).parameters
                    print("[cal] Seguimiento dinámico · ancla 0 · actualización cada 2 cuadros", flush=True)
                # Incluye el cuadro 0 para mantener la cadencia del historial de
                # proyección que consumen las detecciones tardías y la caché.
                if "exclude_boxes" in _ct_upd_params:
                    H = _court_tracker.update(frame_img, exclude_boxes=_exclude_boxes)
                else:
                    H = _court_tracker.update(frame_img)
                H_w_sign = court_constants.court_w_sign(H, (court_w, court_h), ppm)
                homography_history.record(frame_idx, H)
                _court_seconds += time.perf_counter() - _court_start

            # 2. Fusión Fase 2: VballNet (si no hay cache) — soporta 0, 1 o múltiples resultados
            ball_boxes = None
            if future_vball and rf_ball is not None:
                ball_boxes, dt_ball = future_vball.result()
                _t_rf_ball_s += dt_ball
                _rf_ball_calls += 1
            elif future_vball:
                dets_out, _dt_vball = future_vball.result()
                _t_vball_s += _dt_vball
                _vball_calls += 1
                for det in dets_out:
                    _append_vball_detection(det, record_raw=True)

            # 3. Inyectar VballNet desde cache si existe (proyectando con la H de ese frame)
            if vballnet_cached_dets:
                while vballnet_cached_dets and vballnet_cached_dets[0]["frame"] <= frame_idx:
                    d = vballnet_cached_dets.popleft()
                    if d["frame"] == frame_idx:
                        _append_vball_detection(d, record_raw=False)

            # Solo recolectamos un sample para analitica cada `stride` frames
            if frame_idx % stride != 0:
                _publish_progress(_frames_read)
                continue
            actual_frame = frame_idx

            if track_court and use_roi:
                roi_poly = court_roi_polygon(H, court_w, court_h, ppm, roi_margin_m)
                roi_poly_f32 = _prepare_polygon_f32(roi_poly)

            # Detector dedicado de balón YOLO: corre en TODOS los frames muestreados,
            # independientemente de si el detector de personas/pose devolvió cajas.
            if ball_model is not None:
                _t0_by = time.perf_counter()
                ball_res = ball_model(frame_img, **_ball_yolo_call_kw)[0]
                _t_ball_yolo_s += time.perf_counter() - _t0_by
                _ball_yolo_calls += 1
                _allowed_bcls = (
                    set(_ball_yolo_info["class_ids"])
                    if (_ball_yolo_info and _ball_yolo_info["class_ids"] is not None)
                    else None
                )
                _b_boxes = ball_res.boxes
                _b_xyxy_raw = getattr(_b_boxes, "xyxy", None) if _b_boxes is not None else None
                if _b_xyxy_raw is not None and len(_b_xyxy_raw) > 0:
                    _b_xyxy = _b_xyxy_raw.cpu().numpy()
                    _b_conf = _b_boxes.conf.cpu().tolist()
                    _b_cls_raw = getattr(_b_boxes, "cls", None)
                    _b_cls = (
                        _b_cls_raw.int().cpu().tolist()
                        if _b_cls_raw is not None else [None] * len(_b_conf)
                    )
                    _h_ball = (
                        homography_history.get(actual_frame)
                        if homography_history is not None else H
                    )
                    for b_cls, box, conf in zip(_b_cls, _b_xyxy, _b_conf):
                        if _allowed_bcls is not None and b_cls is not None and int(b_cls) not in _allowed_bcls:
                            continue
                        if conf < ball_conf:
                            continue
                        _ball_yolo_candidates += 1
                        x1, y1, x2, y2 = box
                        status, _ = classify_detection(
                            box, Hf, W, court_horizon_y,
                            max_h_ratio, max_w_ratio, is_ball=True,
                        )
                        if status != "ok":
                            rejected_counts[f"ball_{status}"] += 1
                            continue
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0
                        if calibrated:
                            cx_m, cy_m = project(
                                _h_ball, cx, cy, w_sign=_w_sign_for_H(_h_ball)
                            )
                            if cx_m is not None and cy_m is not None:
                                bx_m, by_m = float(cx_m) / ppm, float(cy_m) / ppm
                            else:
                                bx_m, by_m = None, None
                        else:
                            bx_m, by_m = None, None
                        _ball_yolo_accepted_candidates += 1
                        _ball_yolo_accepted_frames.add(int(actual_frame))
                        ball_detections.append({
                            "frame": actual_frame,
                            "img_x": float(cx), "img_y": float(cy),
                            "court_x": bx_m,
                            "court_y": by_m,
                            "conf": conf,
                        })

            if ball_boxes is not None:
                _h_ball_rf = (
                    homography_history.get(actual_frame)
                    if homography_history is not None else H
                )
                for box, conf in zip(*ball_boxes):
                    x1, y1, x2, y2 = box
                    status, _ = classify_detection(
                        box, Hf, W, court_horizon_y,
                        max_h_ratio, max_w_ratio, is_ball=True,
                    )
                    if status != "ok":
                        rejected_counts[f"ball_{status}"] += 1
                        continue
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    if calibrated:
                        cx_m, cy_m = project(
                            _h_ball_rf, cx, cy, w_sign=_w_sign_for_H(_h_ball_rf)
                        )
                        if cx_m is not None and cy_m is not None:
                            bx_m, by_m = float(cx_m) / ppm, float(cy_m) / ppm
                        else:
                            bx_m, by_m = None, None
                    else:
                        bx_m, by_m = None, None
                    ball_detections.append({
                        "frame": actual_frame,
                        "img_x": float(cx), "img_y": float(cy),
                        "court_x": bx_m,
                        "court_y": by_m,
                        "conf": conf,
                    })

            valid_persons = []
            if r.boxes is not None:
                if _court_boxes is not None:
                    cls, xyxy = _court_boxes
                    confs = r.boxes.conf.cpu().tolist()
                    ids = (r.boxes.id.int().cpu().tolist()
                           if r.boxes.id is not None else [None] * len(cls))
                else:
                    cls, xyxy, confs, ids = _unpack_result_boxes(r.boxes)

                # Pose de una pasada (YOLO26x-pose GPU o RF-DETR): desempacado CPU
                # UNA sola vez por frame e indexado con el índice crudo `i` de `r.boxes`.
                # Se extrae ANTES de proyectar para poder anclar el punto de pie con
                # tobillos confiables (inmune a brazos extendidos lateralmente).
                if pose_mode in ("yolo", "rfdetr") and samples_processed % pose_stride == 0:
                    _t0_pose_cpu = time.perf_counter()
                    yolo_kp_xy, yolo_kp_conf = _extract_frame_yolo_keypoints(r)
                    _t_pose_cpu_s += time.perf_counter() - _t0_pose_cpu
                else:
                    yolo_kp_xy, yolo_kp_conf = (None, None)

                # Optimización Fase 3: Proyección fast horizon-safe (Memory Pooling)
                projected = None
                ground_pts = None
                if calibrated:
                    ground_pts = []
                    for i_p, (c, box) in enumerate(zip(cls, xyxy)):
                        if c == 0:
                            gx, gy = _player_ground_point(
                                box, yolo_kp_xy, yolo_kp_conf, i_p
                            )
                        else:
                            x1, y1, x2, y2 = box
                            gx, gy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                        ground_pts.append([gx, gy])

                    projected = pool.project_fast(H, ground_pts, w_sign=H_w_sign)

                for i, (c, box, conf, tid) in enumerate(zip(cls, xyxy, confs, ids)):
                    x1, y1, x2, y2 = box
                    if calibrated:
                        cx_m, cy_m = projected[i]
                        if np.isfinite(cx_m) and np.isfinite(cy_m):
                            court_x = float(cx_m) / ppm
                            court_y = float(cy_m) / ppm
                        else:
                            court_x, court_y = None, None
                    else:
                        court_x, court_y = None, None

                    if c == 0:
                        if tid is not None:
                            regime_n_prefilter += 1
                            regime_confs.append(float(conf))
                            if conf >= person_conf:
                                regime_n_postconf += 1
                        if tid is None:
                            continue
                        dive = conf < person_conf
                        floor_conf = max(.20, person_conf * .5)
                        if dive and human_review and conf < floor_conf and conf >= .12:
                            from tracking_continuity import supported_floor_pose
                            if supported_floor_pose(yolo_kp_xy, yolo_kp_conf, i, box):
                                floor_conf = .12
                        if dive and not (crossings and conf >= floor_conf
                                         and dive_continuation(raw_tracks.get(tid), box,
                                                               actual_frame, fps, stride)):
                            continue
                        status, _ = classify_detection(
                            box, Hf, W, court_horizon_y,
                            max_h_ratio, max_w_ratio, is_ball=False,
                            fg_filter=fg_filter,
                        )
                        if status != "ok":
                            rejected_counts[status] += 1
                            continue
                        if ground_pts is not None:
                            foot_x, foot_y = ground_pts[i]
                        else:
                            foot_x, foot_y = (x1 + x2) / 2.0, y2
                        if not point_in_polygon(foot_x, foot_y, roi_poly_f32):
                            rejected_counts["fg_outside_roi"] += 1
                            continue
                        sample = {
                            "frame": actual_frame,
                            "court_x": court_x, "court_y": court_y,
                            "conf": conf,
                            "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        }
                        if yolo_kp_xy is not None:
                            _t0_pose_entry = time.perf_counter()
                            _pose_entry = _build_yolo_pose_entry(
                                yolo_kp_xy, yolo_kp_conf, i, compact=True
                            )
                            _t_pose_cpu_s += time.perf_counter() - _t0_pose_entry
                            if _pose_entry is not None:
                                sample["pose"] = _pose_entry
                        if dive:
                            prev = raw_tracks[tid][-1]
                            sample["_dive_anchor"] = prev.get("_dive_anchor", prev["frame"])
                            dive_boxes += 1
                        raw_tracks[tid].append(sample)
                        # OJO: el identificador de jersey y CrossingGuard consumen esta
                        # lista. Condicionarla solo a ViT haría que --identify sin --vit
                        # diera 0 dorsales en silencio.
                        if vit_embedder or identifier:
                            valid_persons.append((tid, sample,
                                                  [float(x1), float(y1),
                                                   float(x2), float(y2)]))
                    elif c == 32 and ball_detector == "yolo" and ball_model is None and conf >= ball_conf:
                        _ball_yolo_candidates += 1
                        status, _ = classify_detection(
                            box, Hf, W, court_horizon_y,
                            max_h_ratio, max_w_ratio, is_ball=True,
                        )
                        if status != "ok":
                            rejected_counts[f"ball_{status}"] += 1
                            continue
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0
                        _ball_yolo_accepted_candidates += 1
                        _ball_yolo_accepted_frames.add(int(actual_frame))
                        ball_detections.append({
                            "frame": actual_frame,
                            "img_x": float(cx), "img_y": float(cy),
                            "court_x": court_x, "court_y": court_y,
                            "conf": conf,
                        })

                # ─── Captura ligera de recortes de apariencia (diferida post-bucle, cero contención GPU) ───
                if appearance_buf is not None and valid_persons:
                    for tid, _s, bb in valid_persons:
                        appearance_buf.observe(tid, actual_frame, frame_img, bb)

                # ─── Cosecha de recortes de torso (cero OCR / cero impacto GPU) ───
                if identifier and valid_persons:
                    _t0_id_harvest = time.perf_counter()
                    try:
                        for tid, sample, bb in valid_persons:
                            if "_dive_anchor" in sample:
                                continue
                            try:
                                identifier.observe(
                                    tid, frame_img, bb,
                                    pose=sample.get("pose"),
                                    frame_idx=actual_frame,
                                )
                            except Exception as e:
                                if samples_processed % 50 == 0:
                                    print(f"⚠ ID harvest error frame {actual_frame}: {e}")
                    finally:
                        _t_id_harvest_s += time.perf_counter() - _t0_id_harvest

            if crossings is not None:
                crossings.observe(actual_frame, valid_persons)
            samples_processed += 1
            if journal is not None and not _replayed:
                journal.record(
                    frame_idx, r, dets_out, person_model.predictor.trackers[0],
                    tracker_check, dict(elapsed=time.perf_counter() - _prog_t0,
                                        yolo=_t_yolo_s, vball=_t_vball_s, decode=_t_decode_s),
                    precomputed_state=getattr(r, "_checkpoint_state", None),
                    batched=bool(cuda_batched_pose),
                )
            _publish_progress(_frames_read)
            if samples_processed % 200 == 0:
                pct = actual_frame / total_frames * 100
                print(f"  ⏳ {samples_processed} muestras ({pct:.0f}%)")
        # Surface async errors before exporting incomplete OCR evidence.
        if identifier is not None:
            identifier.flush_harvest()
        # Drenar cualquier resultado emitido por flush() en el mismo worker de balón
        # ANTES de cerrar el timer del bucle, calcular el raw hash o persistir caché.
        for _flushed_dets, _dt_flush in _vball_flushed_holder:
            _t_vball_s += _dt_flush
            for det in _flushed_dets:
                _append_vball_detection(det, record_raw=True)
    except BaseException:
        if appearance_buf is not None:
            appearance_buf.close()
        if vit_embedder is not None and hasattr(vit_embedder, "close"):
            vit_embedder.close()
        if identifier is not None:
            identifier.close()
        raise
    finally:
        # Capturar metadatos escalares ANTES de cerrar y soltar los modelos GPU/TRT
        # para poder liberar VRAM y RAM pinned de inmediato al salir del bucle.
        try:
            _pm_pred_snap = getattr(person_model, "predictor", None)
            _yolo_snap = {
                "cuda_graph": (getattr(_pm_pred_snap, "graph", None) is not None),
                "device": str(getattr(_pm_pred_snap, "device", yolo_device)),
                "fp16_attr": getattr(getattr(_pm_pred_snap, "model", None), "fp16", None),
                "rfdetr_device": getattr(person_model, "device", None),
                "ckpt_path": getattr(person_model, "ckpt_path", None),
                "name": getattr(person_model, "name", None),
                "task": getattr(person_model, "task", None),
                "names": _normalize_yolo_names(person_model),
                "batch_size": (int(person_model.batch_size) if cuda_batched_pose else 1),
                "static_hw": (
                    list(person_model.static_hw)
                    if (cuda_batched_pose and getattr(person_model, "static_hw", None))
                    else None
                ),
            }
            if _eff_yolo_trt and not cuda_batched_pose:
                _yolo_snap["trt_input"] = _yolo_trt_input(person_model, False)
        except Exception:
            pass

        _had_vball_predictor = (vballnet_predictor is not None)
        if vballnet_predictor is not None:
            try:
                _vb_sess_snap = getattr(vballnet_predictor, "session", None)
                _vb_meta_snap = (
                    dict(vballnet_predictor.model_metadata())
                    if hasattr(vballnet_predictor, "model_metadata")
                    else None
                )
                _vb_provs_snap = (
                    list(_vb_sess_snap.get_providers())
                    if (_vb_sess_snap is not None and hasattr(_vb_sess_snap, "get_providers"))
                    else []
                )
                _vb_in_name = _vb_in_shape = _vb_in_dtype = None
                _vb_out_name = _vb_out_shape = _vb_out_dtype = None
                if _vb_sess_snap is not None:
                    if hasattr(_vb_sess_snap, "get_inputs"):
                        _ins = list(_vb_sess_snap.get_inputs() or ())
                        if _ins:
                            _vb_in_name = getattr(_ins[0], "name", None)
                            _vb_in_shape = list(getattr(_ins[0], "shape", ()) or ()) or None
                            _vb_in_dtype = getattr(_ins[0], "type", None)
                    if hasattr(_vb_sess_snap, "get_outputs"):
                        _outs = list(_vb_sess_snap.get_outputs() or ())
                        if _outs:
                            _vb_out_name = getattr(_outs[0], "name", None)
                            _vb_out_shape = list(getattr(_outs[0], "shape", ()) or ()) or None
                            _vb_out_dtype = getattr(_outs[0], "type", None)
                _vball_snap = {
                    "admitted_frames": getattr(vballnet_predictor, "admitted_frames", None),
                    "forward_calls": getattr(vballnet_predictor, "forward_calls", None),
                    "eligible_frames": getattr(vballnet_predictor, "eligible_frames", None),
                    "distinct_detections": getattr(vballnet_predictor, "distinct_detections", None),
                    "model_metadata": _vb_meta_snap,
                    "providers": _vb_provs_snap,
                    "input_name": _vb_in_name,
                    "input_shape": _vb_in_shape,
                    "input_dtype": _vb_in_dtype,
                    "output_name": _vb_out_name,
                    "output_shape": _vb_out_shape,
                    "output_dtype": _vb_out_dtype,
                    "compact_windows": int(getattr(vballnet_predictor, "compact_windows", 0)),
                    "compact_batches": int(getattr(vballnet_predictor, "compact_batches", 0)),
                    "trt_active": bool(getattr(vballnet_predictor, "trt_active", False)),
                }
            except Exception:
                pass

        _had_ball_model = (ball_model is not None)
        if ball_model is not None:
            try:
                _b_pred_snap = getattr(ball_model, "predictor", None)
                _ball_yolo_snap = {
                    "device": str(getattr(_b_pred_snap, "device", _ball_yolo_device)),
                    "fp16_attr": getattr(getattr(_b_pred_snap, "model", None), "fp16", None),
                }
                if _is_ball_yolo_trt:
                    _ball_yolo_snap["trt_input"] = _yolo_trt_input(ball_model, False)
            except Exception:
                pass

        inference.close()
        reader.stop()
        if hasattr(person_model, "close"):
            person_model.close()
        if vballnet_predictor is not None and hasattr(vballnet_predictor, "close"):
            vballnet_predictor.close()
        if ball_model is not None and hasattr(ball_model, "close"):
            ball_model.close()
        if rf_ball is not None and hasattr(rf_ball, "close"):
            rf_ball.close()
        if journal is not None:
            journal.close()
        # Soltar referencias locales de decodificador y modelos GPU/TRT antes del
        # post-bucle para devolver ~850 MiB VRAM + ~110 MiB pinned RAM a C-RADIOv4/NVENC.
        inference = None
        reader = None
        person_model = None
        vballnet_predictor = None
        ball_model = None
        rf_ball = None
        if _gc_was_enabled:
            gc.enable()
        device_utils.free_torch_memory()

    _t0_post = time.perf_counter()
    _loop_s = _t0_post - _prog_t0
    _post_breakdown = {}

    _trt_precision = {}
    if _eff_yolo_trt:
        if not cuda_batched_pose:
            _yolo_input, _yolo_source = _yolo_snap.get("trt_input", (None, None))
            _eff_yolo_half = None if _yolo_input is None else _yolo_input == "fp16"
            print(f"[YOLO] TensorRT · entrada={(_yolo_input or 'desconocida').upper()}")
        _trt_precision = {
            "yolo_fp16_requested": yolo_half,
            "yolo_input_dtype": _yolo_input,
            "yolo_input_source": _yolo_source,
            "yolo_compute_precision": None,  # No se inspeccionaron las capas del motor.
        }

    # Contadores exactos de VballNet (separados de timing["calls"] por compatibilidad)
    if ball_detector == "vballnet":
        _vball_admitted_frames = (
            int(_vball_snap["admitted_frames"] if _vball_snap.get("admitted_frames") is not None else _vball_calls)
            if _had_vball_predictor
            else (
                int(_vball_cache_admitted)
                if _vball_cache_admitted is not None
                else len(range(0, _frames_read, max(1, int(vballnet_stride))))
            )
        )
        _vball_executed_forwards = (
            0
            if _vball_cache_hit
            else int(_vball_snap["forward_calls"] if _vball_snap.get("forward_calls") is not None else _vball_calls)
        )
        _vball_eligible_frames = (
            int(_vball_snap["eligible_frames"] if _vball_snap.get("eligible_frames") is not None else max(0, _vball_admitted_frames - 8))
            if _had_vball_predictor
            else (
                int(_vball_cache_eligible)
                if _vball_cache_eligible is not None
                else max(0, _vball_admitted_frames - 8)
            )
        )
        _vball_raw_for_hash = (
            _vball_replayed_raw_dets if _vball_cache_hit else vballnet_new_raw_dets
        )
        _vball_distinct_real_dets = (
            int(
                _vball_snap["distinct_detections"]
                if _vball_snap.get("distinct_detections") is not None
                else len({int(d["frame"]) for d in vballnet_new_raw_dets})
            )
            if _had_vball_predictor
            else len({int(d["frame"]) for d in _vball_replayed_raw_dets})
        )
        _vball_hash = hashlib.sha256(json.dumps(
            _vball_raw_for_hash, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
    else:
        _vball_admitted_frames = 0
        _vball_executed_forwards = 0
        _vball_eligible_frames = None
        _vball_distinct_real_dets = 0
        _vball_hash = None

    # Metadatos estructurados del modelo VballNet (sin abrir sesión extra en cache HIT)
    _vball_meta_block = None
    if ball_detector == "vballnet":
        _vb_raw_meta = {}
        _vb_providers = []
        if _had_vball_predictor:
            if _vball_snap.get("model_metadata") is not None:
                _vb_raw_meta = dict(_vball_snap["model_metadata"])
                _vb_providers = list(_vb_raw_meta.get("providers") or [])
            else:
                _vb_providers = list(_vball_snap.get("providers") or [])
                if _vball_snap.get("input_name") is not None or _vball_snap.get("input_dtype") is not None:
                    _vb_raw_meta["input_name"] = _vball_snap.get("input_name")
                    _vb_raw_meta["input_shape"] = _vball_snap.get("input_shape")
                    _vb_raw_meta["input_dtype"] = _vball_snap.get("input_dtype")
                if _vball_snap.get("output_name") is not None or _vball_snap.get("output_dtype") is not None:
                    _vb_raw_meta["output_name"] = _vball_snap.get("output_name")
                    _vb_raw_meta["output_shape"] = _vball_snap.get("output_shape")
                    _vb_raw_meta["output_dtype"] = _vball_snap.get("output_dtype")
        elif _vball_cache_hit and isinstance(_vball_cache_model_meta, dict):
            _vb_raw_meta = dict(_vball_cache_model_meta)
            _vb_providers = []
        _vball_meta_block = {
            "model_name": Path(str(vballnet_model)).name,
            "model_sha256": _vball_model_sha256,
            "model_bytes": _vball_model_bytes,
            "contract": _vb_raw_meta.get("contract"),
            "contract_verified_by": _vb_raw_meta.get("verified_by"),
            "input_name": _vb_raw_meta.get("input_name"),
            "input_shape": _vb_raw_meta.get("input_shape"),
            "input_dtype": _vb_raw_meta.get("input_dtype"),
            "output_name": _vb_raw_meta.get("output_name"),
            "output_shape": _vb_raw_meta.get("output_shape"),
            "output_dtype": _vb_raw_meta.get("output_dtype"),
            "has_radius_maps": _vb_raw_meta.get("has_radius_maps"),
            "pred_step": int(vballnet_pred_step),
            "input_stride": int(vballnet_stride),
            "threshold": float(vballnet_threshold),
            "preproc_decoder_version": (
                _vb_raw_meta.get("preproc_decoder_version")
                or _get_vballnet_preproc_version()
            ),
            "cache_enabled": bool(vballnet_cache),
            "cache_hit": bool(_vball_cache_hit),
            "providers": _vb_providers,
            "raw_sha256": _vball_hash,
        }

    # Una corrida interrumpida nunca debe dejar un caché parcial para la siguiente.
    if (_had_vball_predictor and vballnet_cache
            and _frames_read == total_frames and total_frames > 0):
        _cache_meta_to_save = (
            _vball_snap["model_metadata"]
            if _vball_snap.get("model_metadata") is not None
            else _vball_meta_block
        )
        if _save_vballnet_cache(
            video_path, vballnet_model,
            vballnet_threshold, vballnet_stride,
            vballnet_new_raw_dets,
            pred_step=vballnet_pred_step,
            model_meta=_cache_meta_to_save,
            eligible_frames=_vball_eligible_frames,
            admitted_frames=_vball_admitted_frames,
            decoded_frames=_frames_read,
            expected_frames=total_frames,
            video_sha256=_video_sha256, video_bytes=_video_bytes,
            model_sha256=_vball_model_sha256, model_bytes=_vball_model_bytes,
        ):
            print(f"[VballNet] cache guardado ({len(vballnet_new_raw_dets)} detecciones)")
    # Liberar listas crudas de VBallNet en cuanto termina hash + caché
    vballnet_new_raw_dets.clear()
    _vball_replayed_raw_dets.clear()
    vballnet_cached_dets = None

    # ─── Filtro local de residuales polinomiales en espacio de imagen ANTES del Kalman ───
    # Los detectores de cajas pueden emitir varios candidatos por instante.
    # V1 conserva el filtro histórico. V4c usa el tiempo de video real.
    _ball_detours = []
    _ball_raw_count = len(ball_detections)
    _ball_raw_unique_frames = len({int(d["frame"]) for d in ball_detections})
    _ball_gate_enabled = bool(ball_physics_gate)
    _box_gate = _ball_gate_enabled and ball_detector in ("yolo", "rfdetr")
    _ball_gate_method = "local_poly2_image_index_mad" if _ball_gate_enabled else "disabled"
    _is_v4c = str((_vball_meta_block or {}).get("contract") or "").lower().startswith("v4c")
    if _is_v4c and _ball_gate_enabled:
        _ball_gate_method = "v4c_poly2_image_time_mad_detour_v2"
    _ball_gate_rejections = {}
    if _box_gate:
        from ball_trajectory_physics import gate_box_candidates
        _ball_gate_method = "box_per_frame_poly2_image_time_mad"
        ball_detections, _ball_gate_rejections = gate_box_candidates(
            ball_detections, fps=fps, stride=stride, frame_width=W,
            evaluated_frames=samples_processed, fixed_camera=not track_court,
        )
        print(f"[Ball gate] {ball_detector} {_ball_raw_count} → {len(ball_detections)} "
              f"antes de Kalman · fondo fijo={_ball_gate_rejections['ball_static_background']} "
              f"· mismo frame={_ball_gate_rejections['ball_same_frame']} "
              f"· saltos={_ball_gate_rejections['ball_physics_outlier']} "
              f"· inválidos={_ball_gate_rejections['ball_invalid']}")
    elif ball_detections and _ball_gate_enabled:
        from ball_trajectory_physics import gate_outliers
        ball_detections.sort(key=lambda d: d["frame"])
        _pts = np.array([[d["img_x"], d["img_y"]] for d in ball_detections], float)
        if _is_v4c:
            from ball_trajectory_physics import gate_v4c_points
            _keep = gate_v4c_points(
                _pts, [d["frame"] for d in ball_detections],
                fps=fps, stride=vballnet_stride, frame_width=W, detours=_ball_detours)
        else:
            _keep = gate_outliers(_pts)
        _ndrop = int((~_keep).sum())
        _ball_gate_rejections["ball_physics_outlier"] = _ndrop
        if _ndrop:
            ball_detections = [d for d, k in zip(ball_detections, _keep) if k]
            print(f"[•] Filtro polinomial local de balón (imagen, grado 2, MAD): "
                  f"{_ndrop} outliers descartados.")
    _ball_after_gate_count = len(ball_detections)
    _ball_gate_discarded = _ball_raw_count - _ball_after_gate_count
    for _reason, _count in _ball_gate_rejections.items():
        if _count:
            rejected_counts[_reason] += _count

    # ─── Filtrado de tracks del balón (suavizado sin lag + puentes parabólicos) ───
    if ball_detections:
        from ball_tracker import filter_ball_detections
        print(f"[•] Optimizando trayectoria del balón ({len(ball_detections)} pts crudos)...")
        ball_detections = filter_ball_detections(
            ball_detections, fps=fps, frame_width=W)

        # Proyección vectorizada usando la H de CADA frame cuando --track-court
        # está activo (una sola llamada `project_batch` en cámara estática).
        if calibrated:
            if homography_history is None:
                _b_xy = np.array(
                    [[d["img_x"], d["img_y"]] for d in ball_detections],
                    dtype=np.float64,
                )
                _b_proj = project_batch(H, _b_xy, w_sign=_w_sign_for_H(H)) / float(ppm)
                for d, (cx_m, cy_m) in zip(ball_detections, _b_proj.tolist()):
                    if cx_m == cx_m and cy_m == cy_m:
                        d["court_x"] = cx_m
                        d["court_y"] = cy_m
                    else:
                        d["court_x"] = None
                        d["court_y"] = None
            else:
                _h_groups = {}
                _h_mats = {}
                for _bi, d in enumerate(ball_detections):
                    _h_f = homography_history.get(d["frame"])
                    _hk = np.asarray(_h_f, dtype=np.float64).tobytes()
                    if _hk not in _h_mats:
                        _h_mats[_hk] = _h_f
                    _h_groups.setdefault(_hk, []).append(_bi)
                for _hk, _idxs in _h_groups.items():
                    _h_f = _h_mats[_hk]
                    _b_xy = np.array(
                        [[ball_detections[k]["img_x"], ball_detections[k]["img_y"]] for k in _idxs],
                        dtype=np.float64,
                    )
                    _b_proj = project_batch(_h_f, _b_xy, w_sign=_w_sign_for_H(_h_f)) / float(ppm)
                    for k, (cx_m, cy_m) in zip(_idxs, _b_proj.tolist()):
                        d = ball_detections[k]
                        if cx_m == cx_m and cy_m == cy_m:
                            d["court_x"] = cx_m
                            d["court_y"] = cy_m
                        else:
                            d["court_x"] = None
                            d["court_y"] = None
        else:
            for d in ball_detections:
                d["court_x"] = None
                d["court_y"] = None
    _ball_post_kalman_real_frames = len({
        int(d["frame"]) for d in ball_detections
        if not d.get("is_interpolated", False)
    })
    _ball_post_kalman_interp_frames = len({
        int(d["frame"]) for d in ball_detections
        if d.get("is_interpolated", False)
    })

    # ─── Track stitching: cose tracks fragmentados ───
    # ByteTrack parte una jugadora en varios IDs cuando hay oclusion.
    # Si un track termina donde/cuando otro empieza, y la posicion es
    # coherente, son la misma jugadora -> se unen.
    n_tracks_before_stitch = len(raw_tracks)
    # Medir antes del cosido. Las oclusiones también fragmentan los tracks,
    # así que estos largos solo se reportan y no determinan el régimen.
    regime_fragment_lens = [len(s) for s in raw_tracks.values()]
    # Volcar los tracks crudos (pre-cosido) para poder iterar los parametros
    # de stitch offline sin re-trackear, que es la parte cara del pipeline.
    _t_p0 = time.perf_counter()
    _post_breakdown["ball_kalman_s"] = _t_p0 - _t0_post
    _write_raw_tracks(out / "raw_tracks.json", raw_tracks)
    _t_p1 = time.perf_counter()
    _post_breakdown["raw_tracks_s"] = _t_p1 - _t_p0
    origins = {tid: tid for tid in raw_tracks}
    partitions = {}
    disputed = 0
    if crossings is not None:
        before = sum(regime_fragment_lens)
        raw_tracks, stops_in, stops_out, partitions = crossings.partition(raw_tracks)
        disputed = before - sum(map(len, raw_tracks.values()))
        if partitions:
            identifier.partition_candidates(partitions)
            for raw_id, windows in partitions.items():
                for _, _, frag in windows:
                    origins[frag] = raw_id
        print(f"[ID] IDs con cruces={len(partitions)} · muestras ambiguas={disputed} "
              f"· cajas de defensa recuperadas={dive_boxes}")
    fragments_before_stitch = len(raw_tracks)
    for frag, ss in raw_tracks.items():
        for sample in ss:
            sample["_fragment"] = frag
    _t_p2 = time.perf_counter()
    _post_breakdown["crossings_s"] = _t_p2 - _t_p1
    # En cancha completa calibrada, la barrera de red evita unir lados opuestos
    # y el límite de velocidad descarta saltos imposibles en huecos cortos.
    # En raw_tracks.json de v4, pasar de 5 a 8 s con un tope de 6 m redujo
    # los tracks de 31 a 21 sin bajar peak95 (9). Con 10 s y 7.5 m bajó a 8.
    # Extracción de apariencia diferida en lotes grandes sobre GPU dedicada
    # (tras crossings.partition: cubre 100% de los fragmentos, incluidos los
    # nacidos tras un cruce, y omite cuadros ambiguos descartados).
    if vit_embedder is not None and appearance_buf is not None:
        try:
            vit_valid_crops, vit_seconds = appearance_buf.flush(
                vit_embedder,
                raw_tracks,
                origins=origins,
                max_obs_per_track=VIT_MAX_OBS,
                strict=(vit_model == RADIO_MODEL),
            )
            print(f"[•] Apariencia ({vit_model}): {vit_valid_crops} recortes en "
                  f"{vit_seconds:.2f}s (post-bucle)")
        except BaseException:
            if hasattr(vit_embedder, "close"):
                vit_embedder.close()
            raise
        finally:
            appearance_buf.close()

    # Embeddings de apariencia por track (mediana) para el gate de cosido.
    track_emb_pre = {}
    if vit_embedder:
        from vit_processor import aggregate_track_embeddings
        track_emb_pre = aggregate_track_embeddings(raw_tracks)
    _t_p3 = time.perf_counter()
    _post_breakdown["appearance_s"] = _t_p3 - _t_p2
    _stitch_net_y = _effective_net_y(court_h, net_y, half_court) if calibrated else None
    _pre_ocr_stitch_stats = None
    if identifier is not None:
        from jersey_id import DEFAULT_STITCH_MIN_COLOR_SIM
        _pre_ocr_stitch_stats = {}
        raw_tracks = stitch_tracks(
            raw_tracks, fps,
            max_gap_s=0.8, max_jump_m=6.0,
            base_jump_m=0.6, max_speed_mps=4.0,
            track_embeddings=track_emb_pre or None,
            aliases=stitch_aliases,
            max_jump_px=(0.25 * W if not calibrated else None),
            half_court=half_court,
            net_y=_stitch_net_y,
            color_descriptor_fn=identifier.compute_fragment_endpoint_color,
            min_color_sim=DEFAULT_STITCH_MIN_COLOR_SIM,
            stitch_stats=_pre_ocr_stitch_stats,
            protected_starts=stops_in, protected_ends=stops_out,
        )
        print(f"[•] Stitch pre-OCR conservador: max_gap_s=0.8 · base_jump_m=0.6 · "
              f"max_speed_mps=4.0 · color_gate(ok={_pre_ocr_stitch_stats.get('color_accepted', 0)}, "
              f"rej={_pre_ocr_stitch_stats.get('color_rejected', 0)}, "
              f"unk={_pre_ocr_stitch_stats.get('color_unknown', 0)})")
    else:
        raw_tracks = stitch_tracks(raw_tracks, fps,
                                   max_gap_s=8.0, max_jump_m=6.0,
                                   track_embeddings=track_emb_pre or None,
                                   aliases=stitch_aliases,
                                   max_jump_px=(0.25 * W if not calibrated else None),
                                   half_court=half_court,
                                   net_y=_stitch_net_y)
    n_stitched = fragments_before_stitch - len(raw_tracks)
    _t_p4 = time.perf_counter()
    _post_breakdown["stitch_s"] = _t_p4 - _t_p3

    # Equipo por apariencia. Los descriptores de los recortes se agrupan en CPU
    # (PCA + 2-means en NumPy puro por defecto; UMAP+KMeans opt-in) y caen al
    # 2-means esférico si hay pocas muestras. El GATE no cambia: team_sep decide
    # más abajo si confiar en el color o usar `side` (geometría).
    track_emb, teams, team_sep = {}, {}, 0.0
    if vit_embedder:
        from vit_processor import aggregate_track_embeddings
        from team_classifier import cluster_teams
        track_emb = aggregate_track_embeddings(raw_tracks)
        if len(track_emb) >= 2:
            samples_by_track = {
                tid: [s["vit_emb"] for s in samples
                      if s.get("vit_emb") is not None and np.any(s["vit_emb"])]
                for tid, samples in raw_tracks.items()}
            teams, team_sep, team_method = cluster_teams(track_emb,
                                                         samples_by_track)
            gate = "color" if team_sep >= 0.15 else "→ side (geometría)"
            print(f"[•] Equipos por apariencia: {vit_model} · {team_method} · "
                  f"separación={team_sep:.2f} · gate={gate}")
    _t_p5 = time.perf_counter()
    _post_breakdown["team_cluster_s"] = _t_p5 - _t_p4

    # ─── Filtrado de tracks ───
    # Configurable vía --min-track-samples (R1); default 15 = comportamiento
    # histórico. Bajarlo es la palanca de R3 para régimen chico — con A/B,
    # no a ciegas.
    min_samples = min_track_samples
    filtered = {}
    zone_visits = defaultdict(int)
    zone_first = defaultdict(int)
    zone_second = defaultdict(int)
    half_frame = total_frames // 2

    for tid, samples in raw_tracks.items():
        if len(samples) < min_samples:
            continue
        if not calibrated:
            filtered[tid] = samples
            continue
        in_court = [s for s in samples
                    if is_in_court(s["court_x"], s["court_y"], court_w, court_h)]
        if not in_court:
            continue
        if (len(in_court) / len(samples) < 0.5 or
            len(in_court) < min_samples // 2):
            continue
        filtered[tid] = in_court

    # Excluir staff / no-jugadoras paradas fuera de las líneas laterales solo
    # cuando coinciden AMBAS señales: posición fuera de banda y fuerte outlier
    # de apariencia C-RADIO (< 0.82 frente a las jugadoras en cancha).
    sideline_staff_excluded = {}
    if calibrated and track_emb and filtered:
        sideline_staff_excluded = filter_sideline_staff_outliers(
            filtered, track_emb, court_w, court_h
        )
        if sideline_staff_excluded:
            for staff_tid in sorted(sideline_staff_excluded):
                dropped = filtered.pop(staff_tid, [])
                rejected_counts["sideline_staff"] += len(dropped)
            print(f"[•] Filtro staff fuera de línea: excluidos {sorted(sideline_staff_excluded)}")

    if calibrated:
        for tid, in_court in filtered.items():
            for s in in_court:
                z = zone_for_court_pos(s["court_x"], s["court_y"],
                                        court_w, court_h, half_court, margin=0.5,
                                        net_y=net_y)
                if z:
                    zone_visits[z] += 1
                    if s["frame"] < half_frame:
                        zone_first[z] += 1
                    else:
                        zone_second[z] += 1

    # Detección de cambios de cancha / épocas de orientación (sets) y cortes de cámara.
    _parsed_set_boundaries = []
    if set_boundaries is not None:
        if isinstance(set_boundaries, str):
            _parsed_set_boundaries = [
                int(tok.strip()) for tok in set_boundaries.split(",") if tok.strip()
            ]
        else:
            _parsed_set_boundaries = [int(v) for v in set_boundaries]
    camera_cuts = detect_camera_cuts(filtered, fps)
    if camera_cuts:
        print(f"[•] Cortes de cámara/edición detectados en cuadros: {camera_cuts}")

    epoch_boundaries, track_epochs = detect_side_change_epochs(
        filtered,
        teams,
        team_sep,
        _stitch_net_y,
        fps,
        half_court=half_court,
        set_boundaries=_parsed_set_boundaries,
    )
    if epoch_boundaries:
        print(f"[•] Cambios de cancha/set detectados en cuadros: {epoch_boundaries}")

    # Anclar equipo al lado de cancha POR ÉPOCA y detectar líberos por contraste de uniforme
    # (se corre DESPUÉS de `detect_side_change_epochs` para no borrar la señal de cambio de lado).
    libero_flags = {}
    if calibrated and filtered and teams and team_sep >= 0.15:
        from team_classifier import resolve_liberos_and_teams
        by_epoch_sides = defaultdict(dict)
        for tid, ss in filtered.items():
            if not ss:
                continue
            ep_key = (track_epochs.get(tid) or {}).get("orientation_epoch")
            side_t = (
                "A"
                if (half_court or _stitch_net_y is None
                    or float(np.median([s["court_y"] for s in ss])) <= _stitch_net_y)
                else "B"
            )
            by_epoch_sides[ep_key][tid] = side_t
        for _ep_k, sides_subset in by_epoch_sides.items():
            res_t, res_lib = resolve_liberos_and_teams(track_emb, teams, sides_subset)
            for tid_k in sides_subset:
                if tid_k in res_t:
                    teams[tid_k] = res_t[tid_k]
                libero_flags[tid_k] = bool(res_lib.get(tid_k, False))
        _n_lib = sum(1 for v in libero_flags.values() if v)
        if _n_lib:
            print(f"[•] Líberos detectadas por contraste de uniforme: {_n_lib} tramo(s)")

    # ─── Identidades por jersey (post-stitch + filtrado, Vertex AI Helium) ───
    # Fusiona los candidatos cosechados de todos los fragmentos cosidos vía
    # stitch_aliases, intersecta con frames retenidos, resuelve conflictos por
    # alcance confiable y une fragmentos no solapados con identidad confirmada
    # sin inventar movimiento entre segmentos.
    physical_filtered = dict(filtered)
    segments_by_tid = {
        tid: [sorted(ss, key=lambda s: s["frame"])]
        for tid, ss in filtered.items()
    }
    segment_ranges_by_tid = {
        tid: [[int(segs[0][0]["frame"]), int(segs[0][-1]["frame"])]]
        for tid, segs in segments_by_tid.items()
        if segs and segs[0]
    }
    source_tids_by_tid = {tid: [tid] for tid in filtered}
    identity_merge_aliases = {}
    switch_events = {}
    _review_sources = {}
    recovery_stats = None
    switch_seconds = 0.
    identities = {}
    ocr_stitch_candidates = []
    _ocr_pool = None
    _ocr_future = None
    _tracks_meta = {}
    if identifier is not None:
        for tid, samples in filtered.items():
            ep_info = track_epochs.get(tid) or {}
            _ep = ep_info.get("orientation_epoch")
            _side_changed = bool(ep_info.get("side_change_detected", False))
            if calibrated:
                _ys = np.array([s["court_y"] for s in samples])
                _side = (
                    "A"
                    if (half_court or _stitch_net_y is None or float(np.median(_ys)) <= _stitch_net_y)
                    else "B"
                )
                if _side_changed:
                    _scope = None
                    _scope_stable = False
                else:
                    _scope = f"side:{_side}:epoch:{_ep}" if _ep is not None else f"side:{_side}"
                    _scope_stable = True
                _team_lbl = teams.get(tid) if team_sep >= 0.15 else None
            else:
                _side = None
                _team_lbl = teams.get(tid) if team_sep >= 0.15 else None
                if _team_lbl is not None and str(_team_lbl).strip() and not _side_changed:
                    _scope = f"team:{str(_team_lbl).strip()}"
                    _scope_stable = True
                else:
                    _scope = None
                    _scope_stable = False
            _tracks_meta[tid] = {
                "side": _side,
                "team": _team_lbl,
                "team_sep": float(team_sep),
                "orientation_epoch": _ep,
                "side_change_detected": _side_changed,
                "identity_scope": _scope,
                "scope_stable": _scope_stable,
                "frames": {int(s["frame"]) for s in samples},
            }
        # Lanzar Vertex AI OCR en segundo plano para solapar su espera de red
        # con el filtrado/reconstrucción/rallies del balón (100% independientes).
        _ocr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clara-ocr-resolve")
        _ocr_future = _ocr_pool.submit(
            identifier.resolve,
            aliases=stitch_aliases,
            tracks_meta=_tracks_meta,
            crops_out_dir=(out / "ocr_crops" if save_ocr_crops else None),
            out_root=out,
            fps=float(fps),
            close_harvest=False,
        )

    # ─── Filtrado de balón: en PÍXELES contra el polígono de cancha ───
    # El balón vuela encima del piso; proyectarlo por la homografía del piso
    # da coords de cancha falsas (un balón aéreo "aterriza" fuera de las
    # líneas, e is_in_court lo mataba — se perdía ~96% de lo detectado).
    # Se filtra con el píxel del balón contra la cancha-en-imagen estirada
    # hacia arriba. court_x/court_y se conservan: son fiables cuando el balón
    # está cerca del piso (para saber en qué zona cayó la jugada).
    _t_ball_post0 = time.perf_counter()
    try:
        _ball_region_per_frame = False
        if not calibrated:
            ball_clean = list(ball_detections)
            ball_filter_mode = "uncalibrated_image_only"
        else:
            ball_region = ball_valid_region(cal, Hf, W)
            if ball_region is not None:
                if homography_history is not None:
                    _region_cache = {}
                    ball_clean = []
                    for b in ball_detections:
                        _h_b = homography_history.get(b["frame"])
                        _hk = np.asarray(_h_b, dtype=np.float64).tobytes()
                        if _hk not in _region_cache:
                            _reg = ball_valid_region_for_homography(
                                cal, Hf, W, H_base, _h_b
                            )
                            _region_cache[_hk] = (
                                (_reg[0][0], _reg[1][0], _reg[2][1], _reg[0][1])
                                if (_reg is not None and len(_reg) == 4
                                    and _reg[0][0] == _reg[3][0] and _reg[1][0] == _reg[2][0]
                                    and _reg[0][1] == _reg[1][1] and _reg[2][1] == _reg[3][1])
                                else _reg
                            )
                        _rc = _region_cache[_hk]
                        if isinstance(_rc, tuple) and len(_rc) == 4 and isinstance(_rc[0], (int, float)):
                            bx, by = b["img_x"], b["img_y"]
                            if _rc[0] <= bx <= _rc[1] and _rc[2] <= by <= _rc[3]:
                                ball_clean.append(b)
                        elif point_in_polygon(b["img_x"], b["img_y"], _rc):
                            ball_clean.append(b)
                    _ball_region_per_frame = True
                elif (len(ball_region) == 4
                      and ball_region[0][0] == ball_region[3][0]
                      and ball_region[1][0] == ball_region[2][0]
                      and ball_region[0][1] == ball_region[1][1]
                      and ball_region[2][1] == ball_region[3][1]):
                    _rx0, _rx1 = ball_region[0][0], ball_region[1][0]
                    _ry0, _ry1 = ball_region[2][1], ball_region[0][1]
                    ball_clean = [
                        b for b in ball_detections
                        if _rx0 <= b["img_x"] <= _rx1 and _ry0 <= b["img_y"] <= _ry1
                    ]
                else:
                    ball_clean = [b for b in ball_detections
                                  if point_in_polygon(b["img_x"], b["img_y"], ball_region)]
                ball_filter_mode = "pixel_polygon"
            else:
                # Calibración sin pixel_corners (cal viejo): cae al filtro anterior.
                print("⚠ cal.json sin pixel_corners — balón filtrado por proyección "
                      "(modo previo). Recalibra con MIRA para el filtro en píxeles.")
                ball_clean = [b for b in ball_detections
                              if is_in_court(b["court_x"], b["court_y"],
                                             court_w, court_h, margin=2)]
                ball_filter_mode = "court_projection_fallback"
        ball_detections = None
        ball_before_tracking = len(ball_clean)
        # max_gap escala con el stride del DETECTOR DE BALÓN activo: vballnet corre
        # a vballnet_stride (típicamente 1), no al stride de personas — usar el de
        # personas inflaba la tolerancia de hueco y podía pegar tracks ajenos.
        ball_stride = vballnet_stride if ball_detector == "vballnet" else stride
        ball_clean = filter_ball_tracks(ball_clean, stride=ball_stride, frame_w=W)
        ball_isolated_dropped = ball_before_tracking - len(ball_clean)
        if ball_isolated_dropped > 0:
            rejected_counts["ball_isolated"] = ball_isolated_dropped

        # Frames únicos con detección de balón limpia. ball_frames_oncourt cuenta
        # SOLO detecciones REALES (no interpoladas por Kalman): el recall y el score
        # se miden sobre lo REALMENTE detectado, no sobre la trayectoria rellenada.
        # Los frames interpolados van aparte (ball_interpolated_frames) para explicar
        # la densidad de la trayectoria sin inflar la tasa.
        _ball_real_final_frames = {int(b["frame"]) for b in ball_clean
                                   if not b.get("is_interpolated", False)}
        ball_frames_oncourt = len(_ball_real_final_frames)
        ball_interpolated_frames = len({int(b["frame"]) for b in ball_clean
                                        if b.get("is_interpolated", False)})
        # Denominador honesto: frames que el detector de balón REALMENTE evaluó.
        # Se conserva exactamente igual para mantener el significado histórico de
        # ball_detection_rate y compute_quality_score.
        if ball_detector == "vballnet":
            ball_frames_evaluated = max(1, total_frames // max(vballnet_stride, 1))
            _admitted_seq = list(range(0, total_frames, max(1, int(vballnet_stride))))
            _eligible_frame_set = (
                set(_admitted_seq[4:-4]) if len(_admitted_seq) >= 9 else set()
            )
            _ball_eligible_frames_count = (
                _vball_eligible_frames
                if _vball_eligible_frames is not None
                else len(_eligible_frame_set)
            )
        else:
            ball_frames_evaluated = max(1, samples_processed)
            _eligible_frame_set = set(range(0, total_frames, max(1, int(stride))))
            _ball_eligible_frames_count = int(samples_processed)
        _ball_eligible_real_unique = len(_ball_real_final_frames & _eligible_frame_set)
        _whole_video_real_cov = (
            round(ball_frames_oncourt / total_frames, 4) if total_frames > 0 else None
        )
        _eligible_real_cov = (
            round(_ball_eligible_real_unique / _ball_eligible_frames_count, 4)
            if (_ball_eligible_frames_count is not None and _ball_eligible_frames_count > 0)
            else None
        )

        # Telemetría estructurada del detector YOLO de balón (dedicado o clase 32 compartida)
        _ball_yolo_meta_block = None
        _ball_yolo_timing = None
        if ball_detector == "yolo":
            if _had_ball_model:
                _by_calls = int(_ball_yolo_calls)
                _by_acc_frames = len(_ball_yolo_accepted_frames)
                _by_misses = max(0, _by_calls - _by_acc_frames)
                _b_dev_eff = str(_ball_yolo_snap.get("device", _ball_yolo_device))
                _b_fp16_attr = _ball_yolo_snap.get("fp16_attr")
                if _is_ball_yolo_trt:
                    _b_prec_eff, _ = _ball_yolo_snap.get("trt_input", (None, None))
                elif isinstance(_b_fp16_attr, bool):
                    _b_prec_eff = "fp16" if _b_fp16_attr else "fp32"
                else:
                    _b_prec_eff = _ball_yolo_precision
                _ball_yolo_meta_block = {
                    "mode": "dedicated_model",
                    "model_name": Path(str(ball_model_path)).name,
                    "model_sha256": _ball_yolo_sha256,
                    "model_bytes": _ball_yolo_bytes,
                    "task": (_ball_yolo_info["task"] if _ball_yolo_info else "detect"),
                    "class_ids": (_ball_yolo_info["class_ids"] if _ball_yolo_info else None),
                    "class_names": (
                        {str(k): v for k, v in _ball_yolo_info["class_names"].items()}
                        if _ball_yolo_info else {}
                    ),
                    "class_mapping_source": (
                        _ball_yolo_info["mapping_source"] if _ball_yolo_info else None
                    ),
                    "imgsz": int(_eff_ball_imgsz),
                    "device": _b_dev_eff,
                    "precision": _b_prec_eff,
                    "backend": _ball_yolo_backend,
                    "conf_threshold": float(ball_conf),
                    "stride": int(stride),
                    "calls": _by_calls,
                    "candidate_count": int(_ball_yolo_candidates),
                    "accepted_candidates": int(_ball_yolo_accepted_candidates),
                    "accepted_real_frame_count": int(_by_acc_frames),
                    "miss_frames": int(_by_misses),
                }
                _by_total_ms = float(_t_ball_yolo_s) * 1000.0
                _ball_yolo_timing = {
                    "calls": _by_calls,
                    "total_ms": round(_by_total_ms, 1),
                    "ms_per_frame": round(_by_total_ms / max(1, int(_frames_read)), 2),
                    "ms_per_call": round(_by_total_ms / max(1, _by_calls), 2),
                }
            else:
                _by_calls = int(samples_processed)
                _by_acc_frames = len(_ball_yolo_accepted_frames)
                _by_misses = max(0, _by_calls - _by_acc_frames)
                _shared_sha, _shared_bytes = _hash_file_sha256_and_size(_yolo_ckpt)
                _pm_dev_eff = str(_yolo_snap.get("device", yolo_device))
                _pm_task = str(
                    _yolo_snap.get("task")
                    or ("pose" if pose_mode == "yolo" else "detect")
                ).lower()
                _pm_names = dict(_yolo_snap.get("names") or {})
                _pm_has_ball32 = (32 in _pm_names) or (_pm_task == "detect" and not _pm_names)
                _ball_yolo_meta_block = {
                    "mode": "shared_person_model",
                    "model_name": Path(str(_yolo_ckpt)).name,
                    "model_sha256": _shared_sha,
                    "model_bytes": _shared_bytes,
                    "task": _pm_task,
                    "class_ids": ([32] if _pm_has_ball32 else []),
                    "class_names": ({"32": _pm_names[32]} if 32 in _pm_names else {}),
                    "class_mapping_source": (
                        "coco_sports_ball_class32"
                        if _pm_has_ball32 else "shared_model_lacks_ball_class"
                    ),
                    "imgsz": int(eff_imgsz),
                    "device": _pm_dev_eff,
                    "precision": _yolo_input if _eff_yolo_trt else ("fp16" if _eff_yolo_half else "fp32"),
                    "backend": ("tensorrt" if _eff_yolo_trt else "pytorch"),
                    "conf_threshold": float(ball_conf),
                    "stride": int(stride),
                    "calls": _by_calls,
                    "candidate_count": int(_ball_yolo_candidates),
                    "accepted_candidates": int(_ball_yolo_accepted_candidates),
                    "accepted_real_frame_count": int(_by_acc_frames),
                    "miss_frames": int(_by_misses),
                }

        # ─── Reconstrucción de trayectoria del balón (rellena huecos) ───
        # VballNet detecta ~1 de cada 3 frames; entre dos contactos el balón vuela
        # en arco, así que los frames perdidos se reconstruyen ajustando el vuelo
        # en espacio de imagen (img_x/img_y) y reproyectando a cancha. Los puntos
        # interpolados van marcados (interp=True) y NO cuentan para el recall ni el
        # score — esto sólo densifica la trayectoria para zonas/tempo/visualización.
        ball_trajectory_dense, recon_summary = reconstruct_trajectory(
            ball_clean, fps, H, ppm, frame_w=W,
            H_for_frame=(homography_history.get if homography_history is not None else None),
            court_size_m=((court_w, court_h) if calibrated else None),
        )

        # ─── Segmentación de rallies / saques (heurística sobre el balón) ───
        pause_intervals = _ball_pauses(
            [p for p in ball_clean if not p.get("is_interpolated")], fps, W)
        rallies, play_summary = segment_rallies(
            ball_clean, fps, court_h=court_h or 18.0, half_court=half_court,
            frame_w=W, pause_intervals=pause_intervals, net_y=net_y, frame_h=Hf)
        play_counts = _mark_ball_play(ball_clean, rallies, pause_intervals)
        print(f"[Ball play] frames medidos={play_counts} · pausas={len(pause_intervals)}")
        _post_breakdown["ball_post_s"] = time.perf_counter() - _t_ball_post0
    except BaseException:
        if _ocr_future is not None:
            _ocr_future.cancel()
        if _ocr_pool is not None:
            _ocr_pool.shutdown(wait=False)
        if identifier is not None:
            identifier.close()
        raise

    if identifier is not None:
        _t_ocr_wait0 = time.perf_counter()
        try:
            try:
                assert _ocr_future is not None
                identities, ocr_stitch_candidates = _ocr_future.result()
                _n_named = sum(1 for v in identities.values() if v.get("number") is not None)
                _n_mixed = sum(1 for v in identities.values() if v.get("mixed_identities"))
                print(f"[•] OCR Vertex AI ({identifier.model}, workers={identifier.max_workers}): "
                      f"{_n_named}/{len(identities)} tracks identificados, {_n_mixed} mezclados, "
                      f"{len(ocr_stitch_candidates)} stitch candidates pre-merge")
            except CheckpointError:
                raise
            except Exception as e:
                print(f"⚠ OCR Vertex AI falló ({e}). Continúo sin identidades.")
                identities = {}
                ocr_stitch_candidates = []
            finally:
                if _ocr_pool is not None:
                    _ocr_pool.shutdown(wait=True)
            _post_breakdown["ocr_wait_s"] = time.perf_counter() - _t_ocr_wait0

            # Resolve conflicting jersey histories outside the inference loop.
            # Keep all measured observations. Never infer the incoming number.
            import identity_switch
            _switch_start = time.perf_counter()
            switch_events = identity_switch.detect(filtered, identities, fps, stride, video_path)
            if human_review or switch_events:
                import fragment_review
                from jersey_id import confirmed_dorsal
                _original_ocr = identities
                filtered, identities, _tracks_meta, _review_sources = fragment_review.partition(
                    filtered, identities, _tracks_meta, origins, fps, stride,
                    court_w if calibrated else None, _stitch_net_y, confirmed_dorsal,
                    switches=switch_events, switches_only=not human_review)
                for parent, event in switch_events.items():
                    event["segments"] = [i for i, original in _review_sources.items() if parent == original]
                physical_filtered = dict(filtered)
                teams = {i: teams[t] for i, t in _review_sources.items()
                         if t in teams and t not in switch_events}
                track_emb = {i: track_emb[t] for i, t in _review_sources.items()
                             if t in track_emb and t not in switch_events}
                track_epochs = {
                    i: track_epochs.get(t, {"orientation_epoch": None, "side_change_detected": False})
                    for i, t in _review_sources.items()
                }
            switch_seconds = time.perf_counter() - _switch_start
            _post_breakdown["identity_switch_s"] = switch_seconds
            if switch_events:
                split_count = sum(
                    bool(e.get("cuts")) or e.get("cut") is not None
                    for e in switch_events.values()
                )
                print(f"[ID] {split_count} cortes y {len(switch_events)-split_count} intervalos "
                      f"pendientes en {switch_seconds:.3f} s")

            # Re-evaluación OCR independiente sobre piezas limpias tras cortes físicos
            # (sin heredar la confianza del padre mezclado) y re-chequeo de conflictos.
            if switch_events and not human_review and identities:
                split_piece_ids = [
                    piece_id
                    for piece_id, orig_parent in _review_sources.items()
                    if orig_parent in switch_events
                    and (bool(switch_events[orig_parent].get("cuts"))
                         or switch_events[orig_parent].get("cut") is not None)
                ]
                if split_piece_ids:
                    _t_reresolve0 = time.perf_counter()
                    identities, ocr_stitch_candidates = identifier.re_resolve_tracks(
                        split_piece_ids,
                        identities=identities,
                        parent_by_piece=_review_sources,
                        aliases=stitch_aliases,
                        tracks_meta=_tracks_meta,
                        crops_out_dir=(out / "ocr_crops" if save_ocr_crops else None),
                        out_root=out,
                        fps=float(fps),
                    )
                    _n_reok = sum(
                        1 for pid in split_piece_ids
                        if (identities.get(pid) or {}).get("re_resolved_after_switch")
                    )
                    _post_breakdown["switch_reresolve_s"] = time.perf_counter() - _t_reresolve0
                    print(f"[ID] Re-evaluación post-corte: {_n_reok}/{len(split_piece_ids)} "
                          f"piezas confirmadas independientemente")
        finally:
            identifier.close()

        # Resolve missing visual evidence on the actual pieces. Do not send
        # new crops to OCR or change the per-ID sampling inside the loop.
        try:
            if vit_embedder is not None and vit_model == RADIO_MODEL and filtered:
                from appearance_recovery import recover
                track_emb, recovery_stats = recover(
                    video_path, filtered, raw_tracks, identities, track_emb,
                    vit_embedder, fps, stride, switch_events, _review_sources)
                _post_breakdown["appearance_recovery_s"] = recovery_stats["wall_s"]
                print(f"[C-RADIO] Recuperación de tramos: {recovery_stats['recovered']}/"
                      f"{recovery_stats['requested']} · {recovery_stats['wall_s']:.3f} s")
        finally:
            if vit_embedder is not None:
                if hasattr(vit_embedder, "close"):
                    vit_embedder.close()
                vit_embedder = None
                device_utils.free_torch_memory()

        # Post-OCR identity merging (determinista, sin inventar movimiento).
        _t_id_merge0 = time.perf_counter()
        if identities and filtered:
            from jersey_id import find_stitch_candidates as _find_ocr_stitch_cands
            id_merge = stitch_tracks_by_identity(
                filtered, identities, tracks_meta=_tracks_meta
            )
            filtered = id_merge["tracks"]
            segments_by_tid = id_merge["segments"]
            segment_ranges_by_tid = id_merge["segment_ranges"]
            identities = id_merge["identities"]
            identity_merge_aliases = id_merge["aliases"]
            source_tids_by_tid = id_merge["source_tids"]

            # Recomputar embeddings y equipos para IDs canónicos tras fusión.
            if identity_merge_aliases:
                if track_emb:
                    _new_track_emb = {}
                    for canon_tid, src_ids in source_tids_by_tid.items():
                        vecs = []
                        ws = []
                        for st in src_ids:
                            v = track_emb.get(st)
                            if v is not None:
                                vecs.append(np.asarray(v, dtype=np.float32))
                                ws.append(float(max(1, len(physical_filtered.get(st, ())))))
                        if vecs:
                            comb = sum(v * w for v, w in zip(vecs, ws))
                            norm = float(np.linalg.norm(comb))
                            if norm >= 1e-6:
                                _new_track_emb[canon_tid] = (comb / norm).astype(np.float32)
                    track_emb = _new_track_emb
                if teams:
                    _new_teams = {}
                    for canon_tid, src_ids in source_tids_by_tid.items():
                        for st in src_ids:
                            if st in teams:
                                _new_teams[canon_tid] = teams[st]
                                break
                    teams = _new_teams

            # Recomputar sugerencias solo sobre pares no fusionados usando IDs finales.
            _post_merge_meta = {}
            for canon_tid, samples in filtered.items():
                id_d = identities.get(canon_tid) or {}
                if calibrated:
                    _ys = np.array([s["court_y"] for s in samples])
                    _side = (
                        "A"
                        if (half_court or _stitch_net_y is None or float(np.median(_ys)) <= _stitch_net_y)
                        else "B"
                    )
                else:
                    _side = None
                _post_merge_meta[canon_tid] = {
                    "side": _side,
                    "team": (teams.get(canon_tid) if team_sep >= 0.15 else None),
                    "team_sep": float(team_sep),
                    "identity_scope": id_d.get("identity_scope"),
                    "scope_stable": bool(id_d.get("scope_stable", False)),
                    "frames": {int(s["frame"]) for s in samples},
                }
            ocr_stitch_candidates = _find_ocr_stitch_cands(
                identities, _post_merge_meta, fps=float(fps)
            )
            if identity_merge_aliases:
                print(f"[•] Stitch por identidad OCR: {len(physical_filtered)} → {len(filtered)} "
                      f"tracks ({len(identity_merge_aliases)} fragmentos unidos, "
                      f"{len(ocr_stitch_candidates)} sugerencias restantes)")
        _post_breakdown["id_merge_s"] = time.perf_counter() - _t_id_merge0
    elif vit_embedder is not None:
        if hasattr(vit_embedder, "close"):
            vit_embedder.close()
        vit_embedder = None
        device_utils.free_torch_memory()

    _court_stats = None
    if _court_tracker is not None and hasattr(_court_tracker, "stats"):
        _court_stats = dict(_court_tracker.stats(), wall_s=round(_court_seconds, 6))
        print(f"[cal] Seguimiento de cancha · {_court_stats}", flush=True)

    # Cobertura de identidad (cuando --identify estuvo activo) para quality_score v2 honesto
    _id_cov = None
    if identifier is not None and filtered:
        _obs_tot = sum(len(ss) for ss in filtered.values())
        _obs_named = sum(
            len(ss) for tid, ss in filtered.items()
            if (identities.get(tid) or {}).get("number") is not None
            and not (identities.get(tid) or {}).get("needs_review")
            and not (identities.get(tid) or {}).get("mixed_identities")
        )
        _id_cov = (_obs_named / _obs_tot) if _obs_tot > 0 else 0.0

    # Tasa de balón separando juego vivo de pausas/tiempo muerto
    _live_rally_frames = sum(
        max(0, int(r["end_frame"]) - int(r["start_frame"]) + 1)
        for r in rallies
    ) if rallies else 0
    _live_ball_rate = (
        play_counts.get("rally", 0) / max(_live_rally_frames, 1)
        if _live_rally_frames >= int(2 * fps) else None
    )

    # ─── Score de calidad v2 (honesto con cámara, identidad y juego vivo) ───
    _t_metrics_prep0 = time.perf_counter()
    # Conteo esperado de jugadoras = lados en cuadro × jugadoras por lado
    # (RULESET, no geometría). NO sale de half_court: un 3v3 en media cancha con
    # ambas triadas en cuadro espera 6, no 3. Default (2 × 6) = 12 (retrocompat).
    expected_tracks = max(1, int(sides_in_frame) * int(players_per_side))
    physical_score, physical_score_breakdown = compute_quality_score(
        physical_filtered, zone_visits, ball_frames_oncourt, rejected_counts,
        samples_processed, expected_tracks, half_court,
        ball_frames_evaluated=ball_frames_evaluated,
        court_tracker_stats=_court_stats,
        identify_enabled=bool(identifier is not None),
        confirmed_id_coverage=_id_cov,
        live_ball_rate=_live_ball_rate,
    )
    score, score_breakdown = compute_quality_score(
        filtered, zone_visits, ball_frames_oncourt, rejected_counts,
        samples_processed, expected_tracks, half_court,
        ball_frames_evaluated=ball_frames_evaluated,
        court_tracker_stats=_court_stats,
        identify_enabled=bool(identifier is not None),
        confirmed_id_coverage=_id_cov,
        live_ball_rate=_live_ball_rate,
    )

    # ─── Pose analytics + snapshot ligero del cuadro de muestra para liberar pose RAM ───
    pose_stats = {}
    _pose_sample_tracks = None
    if pose_enabled:
        try:
            from pose_utils import torso_lean_angle, stance_width, knee_flexion
            for tid, samples in filtered.items():
                stats = _compute_pose_stats(
                    samples, torso_lean_angle, stance_width, knee_flexion,
                    min_score=0.5, max_lean_deg=85.0,
                )
                if stats is not None:
                    pose_stats[tid] = stats
        except ImportError:
            pass
        if save_diagnostic:
            _pf_counts = Counter(
                s["frame"]
                for samples in filtered.values()
                for s in samples
                if s.get("pose") and s["pose"].get("kp") is not None and len(s["pose"]["kp"]) > 0
            )
            if _pf_counts:
                _best_pf = _pf_counts.most_common(1)[0][0]
                _pose_sample_tracks = {
                    tid: [
                        {
                            "frame": s["frame"],
                            "bbox": s.get("bbox"),
                            "pose": s["pose"],
                        }
                        for s in samples
                        if s["frame"] == _best_pf
                        and s.get("pose") and s["pose"].get("kp") is not None and len(s["pose"]["kp"]) > 0
                    ]
                    for tid, samples in filtered.items()
                }
                _pose_sample_tracks = {k: v for k, v in _pose_sample_tracks.items() if v}

    _tracks_after_stitch_count = len(raw_tracks)
    _regime_block = regime_metrics(
        fragment_lens=regime_fragment_lens,
        sample_heights_px=[s["bbox"][3] - s["bbox"][1]
                           for ss in raw_tracks.values() for s in ss
                           if s.get("bbox")],
        person_confs_prefilter=regime_confs,
        n_person_prefilter=regime_n_prefilter,
        n_person_postconf=regime_n_postconf,
        samples_processed=samples_processed,
        eff_imgsz=eff_imgsz,
        frame_max_side=max(int(W), int(Hf)),
    )
    # Liberar raw_tracks, regime_confs y poses por-cuadro en RAM antes de construir/serializar JSON
    raw_tracks.clear()
    regime_confs.clear()
    for _ss in filtered.values():
        for _s in _ss:
            _s.pop("pose", None)
            _s.pop("vit_emb", None)
    physical_filtered.clear()

    # Trayectoria del balón para la máquina de toques: detecciones reales +
    # frames interpolados por Kalman, MARCADOS con is_interpolated. touch_machine
    # usa ese flag para NO atribuir toques sobre frames interpolados (toques
    # fantasma). img_x/img_y es la verdad principal; court_x/court_y es fiable
    # sólo con el balón cerca del piso.
    ball_track = sorted(
        ({"frame": b["frame"],
          "img_x": round(b["img_x"], 1), "img_y": round(b["img_y"], 1),
          "court_x": round(b["court_x"], 2) if b["court_x"] is not None else None,
          "court_y": round(b["court_y"], 2) if b["court_y"] is not None else None,
          "conf": round(float(b["conf"]), 3),
          # Señal de deformación del balón (VballNet): area=píxeles del blob,
          # peak=máx del heatmap. None en frames interpolados / detector YOLO.
          "area": b.get("area"),
          "peak": (round(float(b["peak"]), 3) if b.get("peak") is not None else None),
          "play_state": b["play_state"],
          "is_interpolated": bool(b.get("is_interpolated", False))}
         for b in ball_clean),
        key=lambda b: b["frame"])

    import run_signature
    _sig_models = {
        "vballnet": vballnet_model,
        ("ball_rfdetr" if _had_rf_ball else "ball_yolo"): ball_model_path,
        "calibration": calibration_path,
    }
    if tracker_check:
        _sig_models["player_reid"] = deep_cfg["model"]
        _sig_models["player_tracker_config"] = tracker_arg
    if rf_pose:
        _sig_models["pose_rfdetr"] = _yolo_snap.get("ckpt_path")
    elif pose_mode == "yolo":
        _sig_models["pose_yolo"] = str(_yolo_ckpt)
    metrics = {
        "clara_version": "0.8",
        # Bloque `run` (2026-07-12): el RÉGIMEN bajo el que se produjo esta
        # salida — fuente hasheada, commit, cada modelo con checkpoint, imgsz,
        # calibración con gate y visual_qc, y run_id determinista. Construido
        # ANTES del loop con regla dura (sin régimen completo no hay salida);
        # touch_machine se NIEGA a escribir un enriched sin él.
        "run": run_block,
        # Firma reproducible de la corrida: commit de git, modelos (ruta+hash+tamaño),
        # parámetros que mandan y versiones de libs. Reproducibilidad + cazar
        # train-serve skew (¿el ONNX servido es el que entrenaste?). build_run_signature
        # es DEFENSIVA — nunca lanza, así que no puede tumbar un run de horas.
        "run_signature": run_signature.build_run_signature(
            models=_sig_models,
            params=signature_params(
                ball_detector, vballnet_threshold, stride, vballnet_stride,
                ball_conf, person_conf,
                min_track_samples=min_track_samples,
                yolo_half=_eff_yolo_half,
                yolo_group_size=yolo_group_size,
                pose_stride=(pose_stride if pose_enabled else 1),
                pose_mode=pose_mode,
                yolo_trt=_eff_yolo_trt,
                yolo_input_dtype=_yolo_input,
                yolo_trt_rect=bool(yolo_trt_rect and cuda_batched_pose),
                yolo_trt_batch=int(_yolo_snap.get("batch_size", 1)),
                vballnet_trt=bool(_vball_snap.get("trt_active", False)),
                vballnet_batch=(int(vballnet_batch) if ball_batch_step is not None else 1),
                rfdetr_imgsz=eff_imgsz if rf_pose else None,
                vballnet_pred_step=vballnet_pred_step,
                ball_imgsz=ball_imgsz,
                ball_classes=ball_classes, player_tracker=player_tracker,
                human_review=human_review, appearance=appearance, track_court=track_court)),
        **({"appearance_stats": {"valid_crops": int(vit_valid_crops),
                                 "embedding_s": round(vit_seconds, 6),
                                 "device": str(vit_dev),
                                 "phase": "post_loop"}} if appearance else {}),
        "video": Path(video_path).name,
        "total_frames": int(total_frames),
        "duration_s": round(total_frames / fps, 1),
        "duration_min": round(total_frames / fps / 60, 2),
        # fps y ppm explícitos: los post-procesadores (touch_machine) los
        # necesitan — antes touch_machine INFERÍA el fps del último frame con
        # balón (mal si el balón no llega al final del clip).
        "fps": round(float(fps), 3),
        "frame_size_px": [int(W), int(Hf)],
        "calibrated": calibrated,
        "track_court": bool(track_court),
        **({"court_tracking": _court_stats} if _court_stats is not None else {}),
        "annotate": bool(annotate),
        "pixels_per_meter": ppm,
        "stride": stride,
        "samples_processed": samples_processed,
        "court_size_m": [court_w, court_h] if calibrated else None,
        "half_court": half_court,
        # net_y de la calibración: los post-procesadores lo necesitan para
        # geometría de saque (touch_machine C1 — sin él, en media cancha no
        # se sabe qué extremo es la RED y no se etiqueta nada, a propósito)
        "net_y": net_y,
        # 3 ejes ortogonales (ruleset/encuadre, NO geometría) — auto-descriptivo
        # para reportes y trazabilidad: qué categoría/conteo se usó.
        "category": category,
        "players_per_side": players_per_side,
        "sides_in_frame": sides_in_frame,
        "expected_tracks": expected_tracks,
        "ball_detector": ball_detector,
        "vballnet": _vball_meta_block,
        "ball_yolo": _ball_yolo_meta_block,
        "ball_metrics": {
            "detour_frames": _ball_detours,
            "raw_detections": int(_ball_raw_count),
            "raw_unique_frames": int(_ball_raw_unique_frames),
            "physics_gate_enabled": bool(_ball_gate_enabled),
            "physics_gate_method": _ball_gate_method,
            "static_background_filter_enabled": bool(_box_gate and not track_court),
            "physics_gate_rejections": _ball_gate_rejections,
            "after_physics_gate": int(_ball_after_gate_count),
            "physics_gate_discarded": int(_ball_gate_discarded),
            "post_kalman_real_frames": int(_ball_post_kalman_real_frames),
            "post_kalman_interpolated_frames": int(_ball_post_kalman_interp_frames),
            "final_real_unique_frames": int(ball_frames_oncourt),
            "final_interpolated_unique_frames": int(ball_interpolated_frames),
            "whole_video_frames": int(total_frames),
            "whole_video_real_coverage": _whole_video_real_cov,
            "evaluated_frames": int(ball_frames_evaluated),
            "eligible_frames": _ball_eligible_frames_count,
            "eligible_real_unique_frames": int(_ball_eligible_real_unique),
            "eligible_real_coverage": _eligible_real_cov,
            "vballnet_input_updates": (int(_vball_calls) if ball_detector == "vballnet" else 0),
            "vballnet_executed_forwards": int(_vball_executed_forwards),
            "vballnet_eligible_frames": _vball_eligible_frames,
            "vballnet_distinct_real_detections": int(_vball_distinct_real_dets),
            "vballnet_cache_hit": bool(_vball_cache_hit),
            "moving_camera_homography_corrected": bool(
                calibrated and track_court and (_court_stats is None or
                                                (_court_stats["accepted"] and not _court_stats["held"]))),
            "ball_region_per_frame": bool(_ball_region_per_frame),
            "homography_snapshots": (
                homography_history.snapshot_count
                if homography_history is not None
                else (1 if calibrated else 0)
            ),
        },
        "yolo_half": _eff_yolo_half,
        "yolo_trt": _eff_yolo_trt,
        **_trt_precision,
        "pose_mode": pose_mode,
        "identify": bool(identifier),
        "id_model": (identifier.model if identifier else None),
        "id_engine": (identifier.model if identifier else None),
        "id_engines_active": (identifier.engines if identifier else None),
        "id_max_workers": (identifier.max_workers if identifier else None),
        "ocr_resolve_stats": (dict(identifier.last_resolve_stats) if identifier else None),
        "ocr_stitch_candidates": ocr_stitch_candidates,
        "raw_tracks": n_tracks_before_stitch,
        "player_tracker": player_tracker,
        "reid_verified": tracker_check.verified if tracker_check else None,
        "tracking_continuity": {
            "enabled": crossings is not None,
            "fragments_before_stitch": fragments_before_stitch,
            "identity_switches": switch_events,
            "identity_switch_s": round(switch_seconds, 4),
            "appearance_recovery": recovery_stats,
            "orientation_epoch_boundaries": epoch_boundaries,
            "camera_cuts": camera_cuts,
            "sideline_staff_excluded": {str(k): v for k, v in sideline_staff_excluded.items()},
            "ambiguous_samples_excluded": disputed,
            "raw_partitions": partitions,
            "low_conf_dive_boxes": dive_boxes,
        },
        "tracks_after_stitch": _tracks_after_stitch_count,
        "tracks_stitched": n_stitched,
        "tracks_before_identity_merge": len(filtered) + len(identity_merge_aliases),
        "identity_merges": len(identity_merge_aliases),
        "identity_merge_aliases": {str(k): int(v) for k, v in identity_merge_aliases.items()},
        "pre_ocr_stitch_color_stats": _pre_ocr_stitch_stats,
        "filtered_tracks": len(filtered),
        "min_track_samples": min_track_samples,
        # Bloque `regime` (R1): escala efectiva del tracking en ESTA corrida.
        # Alturas post-cosido (idénticas a las pre-cosido: stitch no toca
        # bboxes); fragmentos medidos ANTES del cosido.
        "regime": _regime_block,
        "rejected_detections": dict(rejected_counts),
        "ball_detections_oncourt": len(ball_clean),
        "ball_frames_oncourt": ball_frames_oncourt,
        "ball_interpolated_frames": ball_interpolated_frames,
        "ball_frames_evaluated": ball_frames_evaluated,
        "ball_detection_rate": round(
            ball_frames_oncourt / max(ball_frames_evaluated, 1), 3),
        "ball_filter": ball_filter_mode,
        "quality_score": score,
        "quality_breakdown": score_breakdown,
        "physical_quality_score": physical_score,
        "physical_quality_breakdown": physical_score_breakdown,
        "play_summary": play_summary,
        "rallies": rallies,
        "ball_pause_intervals": pause_intervals,
        "ball_play_real_frames": play_counts,
        # Legacy: trayectoria en coords de cancha de las detecciones reales.
        # Se conserva por compatibilidad con clara_report; para análisis usa
        # ball_track (real) y ball_track_reconstructed (densa).
        "ball_trajectory": [[b["frame"], round(b["court_x"], 2),
                             round(b["court_y"], 2)]
                            for b in sorted(ball_clean, key=lambda b: b["frame"])
                            if b["court_x"] is not None and b["court_y"] is not None],
        "ball_track": ball_track,
        # Trayectoria densa: detecciones reales + frames interpolados por vuelo
        # (interp=True). NO afecta recall ni score; densifica para zonas/tempo.
        "ball_track_reconstructed": ball_trajectory_dense,
        "ball_reconstruction": recon_summary,
        "zone_visits_total": dict(zone_visits),
        "zone_visits_first_half": dict(zone_first),
        "zone_visits_second_half": dict(zone_second),
        "tracks": [],
        # Serie temporal cruda por jugadora (court coords) para post-procesadores
        # como touch_machine.py. Va aparte de `tracks` (resumen coach-facing) para
        # NO pisar ese esquema: aquí están las muestras frame a frame.
        "track_samples": [],
        "pose_stats": pose_stats,
    }
    if rf_pose:
        metrics["pose_model"] = _yolo_snap.get("name")
        metrics["rfdetr_imgsz"] = eff_imgsz
    elif pose_mode == "yolo":
        metrics["pose_model"] = _yolo_name
    if _eff_yolo_trt and _active_engine_path is not None:
        metrics["yolo_engine"] = Path(str(_active_engine_path)).name
    if pose_enabled and pose_stride > 1:
        metrics["pose_stride"] = pose_stride

    for tid, samples in filtered.items():
        segs = segments_by_tid.get(tid) or [samples]
        observed_dur_s = sum(
            (seg[-1]["frame"] - seg[0]["frame"]) / fps
            for seg in segs if seg
        )
        overall_span_s = (samples[-1]["frame"] - samples[0]["frame"]) / fps
        seg_ranges = segment_ranges_by_tid.get(
            tid, [[int(samples[0]["frame"]), int(samples[-1]["frame"])]]
        )
        src_tids = source_tids_by_tid.get(tid, [tid])
        img_pts = [((s["bbox"][0] + s["bbox"][2]) / 2.0, s["bbox"][3])
                   for s in samples if s.get("bbox")]
        avg_img_pos = ([round(float(np.mean([p[0] for p in img_pts])), 1),
                        round(float(np.mean([p[1] for p in img_pts])), 1)]
                       if img_pts else None)
        if calibrated:
            xs = np.array([s["court_x"] for s in samples])
            ys = np.array([s["court_y"] for s in samples])
            # Sumar distancia estrictamente dentro de cada segmento físico
            # (nunca añadir saltos rectos a través de huecos entre segmentos).
            _raw_dist = 0.0
            for seg in segs:
                if len(seg) >= 2:
                    _sxs = np.array([s["court_x"] for s in seg], dtype=np.float64)
                    _sys = np.array([s["court_y"] for s in seg], dtype=np.float64)
                    _raw_dist += float(np.sum(np.hypot(np.diff(_sxs), np.diff(_sys))))
            dist_m = round(_raw_dist, 1)
            speed = round(_raw_dist / observed_dur_s, 2) if observed_dur_s > 0 else None
            zones = defaultdict(int)
            for s in samples:
                z = zone_for_court_pos(s["court_x"], s["court_y"],
                                        court_w, court_h, half_court, margin=0.5,
                                        net_y=net_y)
                if z:
                    zones[z] += 1
            dom = max(zones.items(), key=lambda x: x[1])[0] if zones else None
            # Perfil de zonas (% del tiempo en cada zona): el coach lee la
            # tendencia posicional de la jugadora, no solo su zona dominante.
            ztot = sum(zones.values())
            zone_profile = ({z: round(c / ztot * 100) for z, c in
                             sorted(zones.items(), key=lambda x: -x[1])}
                            if ztot else {})
            side = (
                "A"
                if (half_court or _stitch_net_y is None or float(np.median(ys)) <= _stitch_net_y)
                else "B"
            )
            avg_court_pos = [round(float(xs.mean()), 2),
                             round(float(ys.mean()), 2)]
        else:
            dist_m = None
            speed = None
            dom = None
            zone_profile = {}
            side = None
            avg_court_pos = None
        # Equipo por APARIENCIA (ViT) si el clustering separó bien (team_sep);
        # si los uniformes NO separan (team_sep bajo: práctica/scrimmage con un
        # solo kit, o ambos equipos de color parecido) cae a la GEOMETRÍA del
        # lado de cancha. En un set el equipo ES el lado de la red, así que `side`
        # es una señal de equipo confiable cuando la apariencia no alcanza —
        # mejor eso que dejar `team` vacío (es lo que documenta assign_teams).
        # `or side`: si el clustering pasó el gate pero este track quedó fuera
        # del dict (falla parcial), cae a la geometría en vez de team=None.
        team = (teams.get(tid) or side) if team_sep >= 0.15 else side
        emb = track_emb.get(tid)
        # Fiabilidad del track: usa duración observada (no overall_span_s con huecos).
        reliability = _track_reliability(len(samples), observed_dur_s, fps, stride)
        _ep_row = track_epochs.get(tid) or {}
        metrics["tracks"].append({
            "id": tid, "samples": len(samples),
            "seconds_tracked": round(observed_dur_s, 1),
            "overall_span_s": round(overall_span_s, 1),
            "segments": seg_ranges,
            "source_track_ids": src_tids,
            "raw_spans": raw_spans(samples, origins, stride),
            "reliability": reliability,
            "distance_m": dist_m,
            "avg_speed_m_per_s": speed,
            "side": side, "team": team, "dominant_zone": dom,
            "is_libero": bool(libero_flags.get(tid, False)),
            **({"camera_cut": True}
               if camera_cuts and samples and any(
                   int(samples[0]["frame"]) < cf <= int(samples[-1]["frame"])
                   for cf in camera_cuts
               ) else {}),
            **({"orientation_epoch": _ep_row.get("orientation_epoch"),
                "side_change_detected": bool(_ep_row.get("side_change_detected", False))}
               if epoch_boundaries else {}),
            "zone_profile_pct": zone_profile,
            "avg_court_pos_m": avg_court_pos,
            "avg_img_pos_px": avg_img_pos,
            "pose_stats": pose_stats.get(tid),
            # Identidad por número de jersey (cascade OCR + votación + roster).
            # None sin --identify; {number,name,confidence,votes,weight} con él.
            # number=None => 'desconocida' (rival o lectura insuficiente).
            "identity": identities.get(tid),
            # Embedding de apariencia (re-ID / acción downstream). None sin --vit.
            "appearance_embedding": ([round(float(v), 4) for v in emb]
                                     if emb is not None else None),
        })
    metrics["tracks"].sort(key=lambda t: -t["samples"])

    # Roster detectado: colapsa las identidades por-track en una fila por número
    # (agrega los tracks que resolvieron al mismo dorsal). Sólo cuenta tracks
    # que SOBREVIVIERON el filtrado, para no listar números de fragmentos.
    if identifier:
        from jersey_id import build_roster
        metrics["roster_detected"] = build_roster(
            {t["id"]: t["identity"] for t in metrics["tracks"]
             if t.get("identity")},
            sides_by_tid={t["id"]: t.get("side") for t in metrics["tracks"]},
        )

    previews = None
    if human_review:
        cases = fragment_review.review_cases(metrics["tracks"], filtered)
        metrics["human_review"] = {
            "version": fragment_review.VERSION, "cases": cases,
            "pending_ids": [c["id"] for c in cases if c["pending"]],
            "sources": _review_sources, "original_ocr": _original_ocr,
        }
        previews = fragment_review.Previews(cases, filtered)
        print(f"[revisión] {len(metrics['human_review']['pending_ids'])} tramos pendientes")

    # Muestras frame a frame de cada track (court coords). touch_machine.py las
    # usa para atribuir cada toque del balón a la jugadora más cercana; sólo
    # necesita frame + court_x/court_y, así que el resto del sample se omite.
    # Sin calibración se incluye también bbox en píxeles de imagen.
    if calibrated:
        metrics["track_samples"] = [
            {"id": tid,
             "samples": [{"frame": s["frame"], "fragment": s["_fragment"],
                          "court_x": round(s["court_x"], 2),
                          "court_y": round(s["court_y"], 2)} for s in ss]}
            for tid, ss in filtered.items()
        ]
    else:
        metrics["track_samples"] = [
            {"id": tid,
             "samples": [{"frame": s["frame"],
                          "court_x": None,
                          "court_y": None,
                          "bbox": [round(float(v), 1) for v in s["bbox"]]}
                         for s in ss]}
            for tid, ss in filtered.items()
        ]

    if identifier is not None:
        # Match-local labels only, after all splits and physical merges.
        from player_registry import rebuild
        registry = rebuild(metrics)
        confirmed = sum(p["status"] == "confirmed" for p in registry["players"])
        print(f"[ID] {confirmed} identidades confirmadas · "
              f"{len(registry['appearance_suggestions'])} propuestas visuales · "
              f"{len(registry['unresolved_track_ids'])} trayectorias sin ID")

    _post_breakdown["metrics_prep_s"] = time.perf_counter() - _t_metrics_prep0

    # ─── Topdowns + diagnósticos en paralelo (FreeType en un hilo dedicado) ───
    # El topdown es un mapa del PISO: sólo tiene sentido con calibración y con
    # balones cerca del piso, donde su proyección a cancha es fiable. Los
    # balones aéreos siguen en ball_track (JSON) para la máquina de toques.
    _t_render0 = time.perf_counter()
    _render_jobs = []
    if calibrated:
        ball_floor = [b for b in ball_clean
                      if is_in_court(b["court_x"], b["court_y"],
                                     court_w, court_h, margin=1.0)]
        first = {tid: [s for s in ss if s["frame"] < half_frame]
                 for tid, ss in filtered.items()}
        first = {k: v for k, v in first.items() if len(v) >= 5}
        second = {tid: [s for s in ss if s["frame"] >= half_frame]
                  for tid, ss in filtered.items()}
        second = {k: v for k, v in second.items() if len(v) >= 5}
        ball_floor_first = [b for b in ball_floor if b["frame"] < half_frame]
        ball_floor_second = [b for b in ball_floor if b["frame"] >= half_frame]

        def _render_topdowns():
            # Los 3 topdowns comparten _TOPDOWN_FONT_CACHE (FreeType no es thread-safe).
            save_topdown(filtered, ball_floor, court_w, court_h, ppm,
                         out / "topdown.png", title="Total",
                         metrics=metrics, half_court=half_court, net_y=net_y)
            save_topdown(first, ball_floor_first,
                         court_w, court_h, ppm,
                         out / "topdown_first_half.png", title="Primera mitad",
                         half_court=half_court, net_y=net_y)
            save_topdown(second, ball_floor_second,
                         court_w, court_h, ppm,
                         out / "topdown_second_half.png", title="Segunda mitad",
                         half_court=half_court, net_y=net_y)

        _render_jobs.append(_render_topdowns)

    if save_diagnostic:
        _diag_H = (
            homography_history.get(_diag_mid_idx)
            if (homography_history is not None and _diag_mid_idx >= 0)
            else H
        )
        _diag_roi = (
            court_roi_polygon(_diag_H, court_w, court_h, ppm, roi_margin_m)
            if (calibrated and use_roi and _diag_H is not None)
            else roi_poly
        )
        _diag_cal = cal
        if (calibrated and homography_history is not None and _diag_H is not None
                and H_base is not None and not np.array_equal(_diag_H, H_base)
                and cal and cal.get("pixel_corners")):
            try:
                _M_0_to_mid = np.linalg.inv(np.asarray(_diag_H, np.float64)) @ np.asarray(H_base, np.float64)
                _pc0 = np.asarray(cal["pixel_corners"], dtype=np.float64).reshape(-1, 1, 2)
                _pc_mid = cv2.perspectiveTransform(_pc0, _M_0_to_mid).reshape(-1, 2)
                if np.all(np.isfinite(_pc_mid)):
                    _diag_cal = {**cal, "pixel_corners": np.round(_pc_mid).astype(int).tolist()}
            except (np.linalg.LinAlgError, cv2.error, ValueError):
                pass
        _render_jobs.append(lambda: save_diagnostic_frame(
            video_path, _diag_cal, rejected_counts,
            out / "diagnostic.png", _diag_H, ppm, roi_poly=_diag_roi,
            filtered_tracks=filtered, ball_detections=ball_clean,
            calibrated=calibrated, cached_frame=_diag_mid_frame,
        ))
        if pose_enabled and _pose_sample_tracks:
            _render_jobs.append(lambda: save_pose_sample(
                video_path, _pose_sample_tracks, out / "pose_sample.png"
            ))

    if len(_render_jobs) == 1:
        _render_jobs[0]()
    elif len(_render_jobs) > 1:
        with ThreadPoolExecutor(
            max_workers=len(_render_jobs), thread_name_prefix="clara-render"
        ) as _render_pool:
            _render_futs = [_render_pool.submit(fn) for fn in _render_jobs]
            for _rf in _render_futs:
                _rf.result()
    _diag_mid_frame = None
    _pose_sample_tracks = None
    _post_breakdown["render_s"] = time.perf_counter() - _t_render0

    if journal is not None:
        metrics["checkpoint"] = {
            "replayed_frames": journal.resume_at,
            "new_frames": _frames_read - journal.resume_at,
            "replay_s": round(journal.replay_s, 3),
            "previous_loop_s": round(journal.previous_s, 3),
            "block_frames": journal.block,
            "resume_signature": journal.signature,
            "vballnet_replayed_forwards": max(0, journal.resume_at - 8),
            "benchmark_eligible": not journal.resume_at,
        }
    _vball_timing_counters = (
        {
            "input_updates": int(_vball_calls),
            "executed_forwards": int(_vball_executed_forwards),
            "eligible_frames": _vball_eligible_frames,
            "distinct_real_detections": int(_vball_distinct_real_dets),
            "cache_hit": bool(_vball_cache_hit),
        }
        if ball_detector == "vballnet"
        else None
    )

    def _write_scouting_json():
        _t_json0 = time.perf_counter()
        metrics["timing"] = _format_timing_summary(
            _frames_read, _t_decode_s, _t_yolo_s, _t_vball_s,
            time.perf_counter() - _t0_post,
            _yolo_calls, _vball_calls,
            t_pose_cpu_s=_t_pose_cpu_s,
            t_id_harvest_s=_t_id_harvest_s,
            track_stage=_track_stage,
            rf_ball_timing=(_t_rf_ball_s, _rf_ball_calls) if _had_rf_ball else None,
            loop_wall_s=_loop_s,
            vballnet_counters=_vball_timing_counters,
            ball_yolo_timing=_ball_yolo_timing,
            post_loop_breakdown_s=_post_breakdown,
        )
        # Codificador C compacto: ~7x más rápido que json.dump(indent=2) y ~60% menor en GCS.
        payload = json.dumps(metrics, separators=(",", ":"))
        with open(out / "scouting_data.json", "w", encoding="utf-8") as f:
            f.write(payload)
        del payload
        _post_breakdown["scouting_json_s"] = time.perf_counter() - _t_json0

    _write_scouting_json()

    # ── Eventos por AUDIO (opt-in --audio): silbatos (rallies) + golpes al balón ──
    # Inmune a la resolución (jugadoras a 38px). Adjunta whistles/hits/rallies al
    # scouting_data.json para que touch_machine/event_labels los crucen. Defensiva:
    # si faltan ffmpeg/panns/librosa, avisa y sigue (no afecta el análisis).
    if audio:
        try:
            import audio_events
            ev = audio_events.analyze(video_path, fps=metrics.get("fps"))
            ev["rallies"] = audio_events.rallies_from_whistles(ev.get("whistles") or [])
            metrics["audio_events"] = ev
            _write_scouting_json()
            print(f"│ Audio: {len(ev.get('whistles') or [])} silbatos, "
                  f"{len(ev.get('hits') or [])} golpes, "
                  f"{len(ev.get('rallies') or [])} rallies")
        except Exception as e:
            print(f"⚠ audio_events no aplicado ({e}); sigo sin eventos de audio")

    # ── Minimapa cenital (opt-in --birdseye): reusa las court coords ya proyectadas ──
    # Win visual de scouting; NO re-estima homografía. Defensiva ante codec/cv2.
    if birdseye:
        try:
            import birdseye as _be
            _be.render_heatmap(metrics, out / "birdseye_heat.png", source="ball")
            _be.render_video(metrics, out / "birdseye.mp4", fps=metrics.get("fps"))
            print(f"│ Birdseye: {out / 'birdseye.mp4'} + birdseye_heat.png")
        except Exception as e:
            print(f"⚠ birdseye no generado ({e})")

    # ── Video anotado con supervision (CONECTA detections_adapter al pipeline) ──
    # Dibuja sólo IDs finales, tras filtrado y OCR, sobre las detecciones que CLARA ya
    # calculó, usando sv.Detections + BoxAnnotator/LabelAnnotator + VideoSink. Pura
    # visualización: NO afecta el scouting_data.json (es un output extra que el coach
    # puede ver). annotate_video es defensiva: si supervision falla, el análisis no
    # se ve afectado. Con --no-annotate se omite (útil en partidos 40min @ 60fps).
    _t0_annotate = time.perf_counter()
    if annotate:
        import detections_adapter
        dorsals = None
        if identifier is not None:
            from jersey_id import confirmed_dorsal
            dorsals = {tid: confirmed_dorsal(identities.get(tid)) for tid in filtered}
        _ann_kw = {"previews": previews} if human_review else {}
        if camera_cuts:
            _ann_kw["camera_cuts"] = camera_cuts
        if _nvenc_gpu_index is not None:
            _ann_kw["nvenc_gpu"] = _nvenc_gpu_index
        detections_adapter.annotate_video(
            video_path, filtered, ball_track, str(out / "annotated.mp4"),
            dorsals=dorsals, **_ann_kw)
    else:
        print("[supervision] video anotado omitido (--no-annotate)")
        if human_review and previews is not None:
            previews.capture_from_video(video_path)
    _annotation_s = time.perf_counter() - _t0_annotate if annotate else 0.0

    # Actualizar post_loop final (incluye birdseye/annotate si corrieron)
    metrics["timing"] = _format_timing_summary(
        _frames_read, _t_decode_s, _t_yolo_s, _t_vball_s,
        time.perf_counter() - _t0_post,
        _yolo_calls, _vball_calls,
        t_pose_cpu_s=_t_pose_cpu_s,
        t_id_harvest_s=_t_id_harvest_s,
        track_stage=_track_stage,
        rf_ball_timing=(_t_rf_ball_s, _rf_ball_calls) if _had_rf_ball else None,
        loop_wall_s=_loop_s,
        vballnet_counters=_vball_timing_counters,
        ball_yolo_timing=_ball_yolo_timing,
        post_loop_breakdown_s=_post_breakdown,
    )
    if human_review:
        metrics["timing"]["annotation_s"] = round(_annotation_s, 3)
        with open(out / "scouting_data.json", "w", encoding="utf-8") as f:
            f.write(json.dumps(metrics, separators=(",", ":")))
        fragment_review.write_review(out, metrics, previews.images, tracks=filtered)
    elif birdseye or annotate:
        with open(out / "scouting_data.json", "w", encoding="utf-8") as f:
            f.write(json.dumps(metrics, separators=(",", ":")))
    _elapsed_s = time.perf_counter() - _prog_t0
    _loop_fps = _frames_read / max(_loop_s, 1e-6)
    _end_fps = _frames_read / max(_elapsed_s, 1e-6)
    _ms_end = metrics["timing"]["ms_per_frame"]
    _fwd_assoc_tag = (
        f" (fwd {_forward_s * 1000.0 / max(_frames_read, 1):.1f} + "
        f"assoc {_assoc_s * 1000.0 / max(_frames_read, 1):.1f})"
        if cuda_batched_pose else ""
    )
    print(f"[rendimiento] {_frames_read} frames · bucle {_loop_fps:.2f} fps · "
          f"con posprocesado {_end_fps:.2f} fps ({_elapsed_s:.3f} s) · "
          f"yolo {_ms_end.get(_track_stage, 0.0):.1f}ms{_fwd_assoc_tag} · "
          f"vball {_ms_end.get('vballnet', 0.0):.1f}ms · "
          f"dec {_ms_end.get('decode', 0.0):.1f}ms")
    try:
        (out / "progress.json").write_text(json.dumps({
            "frame": _frames_read,
            "phase": "done",
            **({"checkpoint": metrics["checkpoint"]} if journal else {}),
            "total": total_frames,
            "pct": 100.0,
            "fps_efectivo": round(_end_fps, 2),
            "eta_s": 0,
            "elapsed_s": int(_elapsed_s),
            "elapsed_ms": _elapsed_s * 1000,
            "fps_bucle": round(_loop_fps, 2),
            "annotation_s": _annotation_s,
            "player_tracker": player_tracker,
            "reid_verified": tracker_check.verified if tracker_check else None,
            "yolo_group_size": _eff_loop_batch_size,
            "yolo_cuda_graph": bool(_yolo_snap.get("cuda_graph", False)),
            "yolo_device": (
                None if rf_pose
                else str(_yolo_snap.get("device", yolo_device))
            ),
            **({"rfdetr_device": _yolo_snap.get("rfdetr_device"), "rfdetr_imgsz": eff_imgsz} if rf_pose else {}),
            "yolo_fp16": _eff_yolo_half if _eff_yolo_trt else _yolo_snap.get("fp16_attr"),
            **_trt_precision,
            "yolo_trt": _eff_yolo_trt,
            "yolo_trt_rect": bool(yolo_trt_rect and cuda_batched_pose),
            "yolo_trt_batch": int(_yolo_snap.get("batch_size", 1)),
            "yolo_static_hw": _yolo_snap.get("static_hw"),
            "multi_gpu": bool(gpu_plan["multi_gpu"]),
            "gpu_assignment": (
                {
                    "yolo": yolo_device,
                    "vballnet": aux_device,
                    "aux": aux_device,
                    "nvenc_gpu": _nvenc_gpu_index,
                    "gpu_count": gpu_plan["gpu_count"],
                }
                if gpu_plan["multi_gpu"]
                else None
            ),
            "vballnet_providers": list(_vball_snap.get("providers") or []),
            "vballnet_dtype": _vball_snap.get("input_dtype"),
            "vballnet_raw_sha256": _vball_hash,
            "vballnet_pred_step": (int(vballnet_pred_step) if ball_detector == "vballnet" else None),
            "vballnet_compact_windows": int(_vball_snap.get("compact_windows", 0)),
            "vballnet_compact_batches": int(_vball_snap.get("compact_batches", 0)),
            **({"yolo_forward_s": round(_forward_s, 4), "yolo_assoc_s": round(_assoc_s, 4)}
               if cuda_batched_pose else {}),
            "vballnet_trt": bool(_vball_snap.get("trt_active", False)),
            "vballnet_batch": (int(vballnet_batch) if ball_batch_step is not None else 1),
            "vballnet_cache_hit": (bool(_vball_cache_hit) if ball_detector == "vballnet" else False),
            "vballnet_executed_forwards": (int(_vball_executed_forwards) if ball_detector == "vballnet" else 0),
            "ball_yolo_calls": (_ball_yolo_timing["calls"] if _ball_yolo_timing else None),
            "ball_yolo_ms_per_frame": (_ball_yolo_timing["ms_per_frame"] if _ball_yolo_timing else None),
            "timing_ms_per_frame": metrics["timing"]["ms_per_frame"],
            "timing": metrics["timing"],
        }))
    except OSError:
        pass

    quality_label = ("EXCELENTE" if score >= 80 else
                     "BUENO" if score >= 60 else
                     "REGULAR" if score >= 40 else
                     "BAJO — interpreta con cuidado")

    print("\n┌─ Resultado ────────────────────────────")
    print(f"│ Tracks limpios: {len(filtered)} "
          f"(de {n_tracks_before_stitch} crudos → {_tracks_after_stitch_count} tras cosido)")
    if n_stitched > 0:
        print(f"│ Tracks cosidos: {n_stitched} fragmentos unidos")
    print(f"│ Balones: {len(ball_clean)} ({metrics['ball_detection_rate']*100:.1f}%) "
          f"[{ball_detector}/{ball_filter_mode}]")
    if recon_summary.get("interpolated", 0) > 0:
        print(f"│ Trayectoria: {recon_summary['total']} puntos "
              f"({recon_summary['real']} reales + "
              f"{recon_summary['interpolated']} interpolados, "
              f"{recon_summary['flights']} vuelos)")
    if play_summary["n_rallies"] > 0:
        print(f"│ Rallies: {play_summary['n_rallies']} "
              f"(~{play_summary['n_serves']} saques) · "
              f"promedio {play_summary['avg_rally_s']}s · "
              f"más largo {play_summary['longest_rally_s']}s")
    if pose_enabled:
        _pose_res_suffix = f" ({metrics['pose_model']})" if "pose_model" in metrics else ""
        print(f"│ Pose: {len(pose_stats)} tracks con keypoints{_pose_res_suffix}")
    else:
        print("│ Pose: deshabilitado")
    if identifier:
        named = [t for t in metrics["tracks"] if (t.get("identity") or {}).get("number")]
        print(f"│ Jersey: {len(named)}/{len(metrics['tracks'])} tracks "
              f"identificados ({'+'.join(identifier.engines)})")
        for t in named:
            idy = t["identity"]
            print(f"│   #{idy['number']:<3} {idy['name']:<18} "
                  f"track {t['id']} · conf {idy['confidence']} · "
                  f"peso {idy['weight']}")
    _fg_occ = (rejected_counts.get("fg_occluder_edge", 0)
               + rejected_counts.get("fg_occluder_oversized", 0))
    _rej_extra = f" (fg_occluder: {_fg_occ})" if _fg_occ else ""
    print(f"│ Rechazos: {sum(rejected_counts.values())}{_rej_extra}")
    _mpf = metrics["timing"]["ms_per_frame"]
    _ball_timing_label = f"rfdetr_ball={_mpf['rfdetr_ball']:.2f} · " if _had_rf_ball else ""
    print(f"│ Timing (ms/f): decode={_mpf['decode']:.2f} · "
          f"{_track_stage}={_mpf[_track_stage]:.2f} · "
          f"pose_cpu={_mpf['pose_cpu']:.2f} · "
          f"{_ball_timing_label}"
          f"vballnet={_mpf['vballnet']:.2f} · "
          f"id_harvest={_mpf['id_harvest']:.2f} · "
          f"post_loop={_mpf['post_loop']:.2f}")
    print("│")
    if identity_merge_aliases:
        print(f"│ ★ CALIDAD FÍSICA (pre-fusión OCR): {physical_score}/100")
    print(f"│ ★ CALIDAD: {score}/100 — {quality_label}")
    for k, v in score_breakdown.items():
        print(f"│   {k}: {v}")
    print("└────────────────────────────────────────")
    return metrics


def compute_quality_score(tracks, zones, ball_frames, rejected,
                          total_samples, expected_tracks, half_court,
                          ball_frames_evaluated=None, *,
                          court_tracker_stats=None,
                          identify_enabled=False,
                          confirmed_id_coverage=None,
                          live_ball_rate=None):
    """Score de calidad v2 (0..100): evalúa percepción + salud de cámara + cobertura de identidad.

    ball_frames: número de frames únicos con al menos una detección de balón.
    ball_frames_evaluated: frames que el detector de balón realmente evaluó.
    court_tracker_stats: stats() de CourtTracker; si la cámara se perdió (`lost=True`
        o >15% de cuadros en `held`), penaliza hasta -25 pts para evitar falsos "EXCELENTE".
    identify_enabled / confirmed_id_coverage: cuando `--identify` está activo y la
        cobertura confirmada es <70%, penaliza hasta -20 pts.
    live_ball_rate: tasa de balón exclusivamente en rallies vivos (si se provee, evita
        castigar injustamente los tiempos muertos en partidos de 90–120 min)."""
    breakdown = {}
    # Medir ocupación simultánea en cuadros observados. Las sustituciones
    # y los cortes correctos aumentan el total de tramos sin añadir jugadoras.
    # La continuidad se mide aparte. Esto no verifica la identidad individual.
    per_frame = Counter()
    for samples in tracks.values():
        per_frame.update({s["frame"] for s in samples})
    track_ratio = sum(min(n, expected_tracks) / max(n, expected_tracks, 1)
                      for n in per_frame.values()) / max(len(per_frame), 1)
    track_pts = int(round(30 * track_ratio))
    breakdown["tracks"] = (f"{track_pts}/30 (objetivo {expected_tracks} simultáneas, "
                           f"{len(per_frame)} cuadros observados)")

    expected_zones = 6 if half_court else 12
    valid_zone_keys = (VALID_HALF_COURT_ZONES if half_court
                       else VALID_FULL_COURT_ZONES)
    valid_zone_counts = [
        v for k, v in (zones or {}).items()
        if k in valid_zone_keys and v > 0
    ]
    total_zone_samples = sum(valid_zone_counts)
    # Umbral adaptativo al volumen del clip: anclado al 15% de la cuota uniforme
    # esperada y acotado a [3, 40]. Evita que 4 detecciones de ruido en un partido
    # largo otorguen crédito lleno y que clips muy cortos (~10s) sufran por un
    # corte rígido. Crédito suave por zona para reflejar cobertura parcial.
    uniform_share = total_zone_samples / max(expected_zones, 1)
    min_zone_samples = max(3, min(40, int(round(0.15 * uniform_share))))
    zone_credit = sum(min(1.0, c / min_zone_samples) for c in valid_zone_counts)
    zone_pts = max(0, min(25, int(round((zone_credit / expected_zones) * 25))))
    zones_with_data = sum(1 for v in valid_zone_counts if v >= min_zone_samples)
    breakdown["zonas"] = (
        f"{zone_pts}/25 ({zones_with_data} de {expected_zones}, "
        f"min={min_zone_samples})"
    )

    ball_denom = ball_frames_evaluated if ball_frames_evaluated else total_samples
    ball_rate = ball_frames / max(ball_denom, 1)
    eff_ball_rate = max(ball_rate, float(live_ball_rate)) if live_ball_rate is not None else ball_rate
    if eff_ball_rate >= 0.50:
        ball_pts = 20
    elif eff_ball_rate >= 0.10:
        ball_pts = int(4 + (eff_ball_rate - 0.10) / 0.40 * 16)
    else:
        ball_pts = int(eff_ball_rate / 0.10 * 4)
    if live_ball_rate is not None:
        breakdown["balon"] = f"{ball_pts}/20 ({ball_rate*100:.1f}% total, {live_ball_rate*100:.1f}% en juego)"
    else:
        breakdown["balon"] = f"{ball_pts}/20 ({ball_rate*100:.1f}%)"

    # Limpieza de detecciones en cancha/candidatas: excluye rechazos de escena
    # (espectadores fuera del ROI, oclusores frente a cámara) para no penalizar
    # gimnasios llenos cuando CLARA los filtra correctamente.
    kept_dets = sum(len(s) for s in tracks.values())
    rejected_map = rejected or {}
    total_rej = sum(rejected_map.values())
    scene_rejected = sum(
        v for k, v in rejected_map.items() if k in SCENE_REJECTION_KEYS
    )
    noise_rejected = sum(
        v for k, v in rejected_map.items() if k not in SCENE_REJECTION_KEYS
    )
    if kept_dets == 0:
        accept_pts = 0
    else:
        denom = kept_dets + noise_rejected
        accept_ratio = kept_dets / denom if denom > 0 else 0.0
        accept_pts = max(0, min(15, int(round(accept_ratio * 15))))
    breakdown["filtrado"] = (
        f"{accept_pts}/15 (rechazos: {total_rej}, "
        f"ruido: {noise_rejected}, escena: {scene_rejected})"
    )

    # Termometro honesto de continuidad de identidad. Blend 50/50 de dos
    # señales que NO se contradicen entre si:
    #   - persistencia: de las N tracks principales (las expected_tracks mas
    #     largas, ignorando la cola de fragmentos espurios), que fraccion del
    #     video duran. 50%+ = credito lleno.
    #   - consolidacion: que fraccion de los IDs totales esta justificada por la
    #     presencia simultanea = peak_occupancy / n_tracks. 12 IDs para 12
    #     simultaneos = 1.0; 23 IDs para un pico de 12 = 0.52 (la mitad sobran,
    #     por rotacion de jugadoras o fragmentacion). Es sin parametros y NO
    #     hardcodea 6v6. La version vieja (1 - |n-esperado|/esperado) explotaba
    #     con n>>esperado (23 vs 12 -> 0.08), mezclando rotacion LEGITIMA con
    #     sobre-segmentacion. OJO: peak/n no separa rotacion de fragmentacion
    #     (ambas inflan n); el desempate real es el re-ID por apariencia (--vit).
    #     La sub-deteccion la cubren la submetrica `tracks` y `zonas`, no esta.
    if per_frame and total_samples > 0:
        lengths = sorted((len(s) for s in tracks.values()), reverse=True)
        top = lengths[:expected_tracks]
        persist_ratio = (sum(top) / len(top)) / total_samples
        persist_score = min(1.0, persist_ratio / 0.50)
        # peak_occupancy = pico robusto de identidades simultaneas = percentil 95
        # de cuantas tracks coexisten por frame (robusto a picos de 1 frame por
        # doble deteccion). Anclar contra el #IDs totales mide que fraccion esta
        # justificada por presencia real, sin hardcodear 6v6.
        occ = sorted(per_frame.values())
        peak_occupancy = occ[min(len(occ) - 1, int(round(0.95 * (len(occ) - 1))))]
        consol_score = min(1.0, peak_occupancy / max(len(tracks), 1))
        stability_pts = int(round(10 * (0.5 * persist_score
                                        + 0.5 * consol_score)))
    else:
        persist_score = consol_score = 0.0
        stability_pts = 0
    breakdown["estabilidad"] = (
        f"{stability_pts}/10 (persist {persist_score:.2f}, "
        f"consol {consol_score:.2f})")

    total = track_pts + zone_pts + ball_pts + accept_pts + stability_pts
    # Penalizaciones honestas v2: nunca marcar EXCELENTE si la cámara se perdió o falló la identidad
    if isinstance(court_tracker_stats, dict):
        upd = int(court_tracker_stats.get("updates") or 0)
        held = int(court_tracker_stats.get("held") or 0)
        lost_now = bool(court_tracker_stats.get("lost", False))
        held_ratio = (held / upd) if upd > 0 else (1.0 if lost_now else 0.0)
        cam_pen = 0
        if lost_now or held_ratio > 0.15:
            cam_pen = min(25, int(round(25.0 * max(held_ratio, 0.4 if lost_now else 0.0))))
        if cam_pen > 0:
            total = max(0, total - cam_pen)
            breakdown["camara"] = f"-{cam_pen} (held={held}/{upd}, lost={lost_now})"

    if identify_enabled and confirmed_id_coverage is not None:
        cov = max(0.0, min(1.0, float(confirmed_id_coverage)))
        id_pen = 0
        if cov < 0.70:
            id_pen = min(20, int(round(20.0 * (0.70 - cov) / 0.70)))
        if id_pen > 0:
            total = max(0, total - id_pen)
        breakdown["identidad"] = f"{'-' + str(id_pen) if id_pen else '0'} (cobertura confirmada {cov*100:.1f}%)"

    return total, breakdown


_TOPDOWN_FONT_PATHS = None
_TOPDOWN_FONT_CACHE = {}

_TOPDOWN_ASCII_MAP = str.maketrans({
    "á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ü": "u", "ñ": "n",
    "Á": "A", "É": "E", "Í": "I", "Ó": "O", "Ú": "U", "Ü": "U", "Ñ": "N",
    "·": "-", "×": "x", "—": "-", "–": "-", "≈": "~", "…": "...",
})


def _topdown_build_lut(stops_rgb):
    """Construye una tabla de color BGR (256, 3) uint8 desde paradas RGB."""
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    ts = np.array([s[0] for s in stops_rgb], dtype=np.float32)
    r = np.interp(xs, ts, [s[1][0] for s in stops_rgb])
    g = np.interp(xs, ts, [s[1][1] for s in stops_rgb])
    b = np.interp(xs, ts, [s[1][2] for s in stops_rgb])
    return np.stack([b, g, r], axis=-1).clip(0, 255).astype(np.uint8)


# Paletas tácticas BGR para el mapa cenital (Lado A: teal/cyan, Lado B: coral/ámbar, Balón: oro suave)
_TOPDOWN_LUT_SIDE_A = _topdown_build_lut([
    (0.00, (17, 43, 56)),
    (0.32, (14, 108, 128)),
    (0.68, (34, 186, 206)),
    (1.00, (172, 245, 255)),
])
_TOPDOWN_LUT_SIDE_B = _topdown_build_lut([
    (0.00, (56, 27, 26)),
    (0.32, (182, 70, 48)),
    (0.68, (238, 134, 58)),
    (1.00, (255, 224, 158)),
])
_TOPDOWN_LUT_BALL = _topdown_build_lut([
    (0.00, (70, 56, 22)),
    (0.50, (214, 174, 62)),
    (1.00, (255, 232, 138)),
])


def _topdown_discover_fonts():
    """Busca fuentes TrueType del sistema (opcional, con fallback limpio a OpenCV)."""
    global _TOPDOWN_FONT_PATHS
    if _TOPDOWN_FONT_PATHS is not None:
        return _TOPDOWN_FONT_PATHS

    reg_candidates = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    bold_candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
    ]
    reg = next((p for p in reg_candidates if os.path.isfile(p)), None)
    bold = next((p for p in bold_candidates if os.path.isfile(p)), reg)
    _TOPDOWN_FONT_PATHS = (reg, bold)
    return _TOPDOWN_FONT_PATHS


class _TopdownCanvasText:
    """Renderizador de texto nítido para save_topdown: TrueType vía Pillow si está
    disponible (en una sola pasada) con fallback automático a OpenCV LINE_AA."""

    def __init__(self):
        self._ops = []
        self._use_pil = False
        self._pil_image_mod = None
        self._pil_draw_mod = None
        self._pil_font_mod = None
        self._reg_path = None
        self._bold_path = None
        try:
            from PIL import Image, ImageDraw, ImageFont
            reg, bold = _topdown_discover_fonts()
            if reg is not None:
                # Validar carga una vez para garantizar que freetype funciona
                self._get_pil_font_raw(ImageFont, reg, 16)
                self._use_pil = True
                self._pil_image_mod = Image
                self._pil_draw_mod = ImageDraw
                self._pil_font_mod = ImageFont
                self._reg_path = reg
                self._bold_path = bold or reg
        except Exception:
            self._use_pil = False

    @staticmethod
    def _get_pil_font_raw(image_font_mod, path, size):
        key = (path, int(size))
        font = _TOPDOWN_FONT_CACHE.get(key)
        if font is None:
            font = image_font_mod.truetype(path, int(size))
            _TOPDOWN_FONT_CACHE[key] = font
        return font

    def _font(self, size, bold=False):
        path = self._bold_path if bold else self._reg_path
        return self._get_pil_font_raw(self._pil_font_mod, path, max(8, int(round(size))))

    @staticmethod
    def _cv_params(size, bold=False):
        s = float(size)
        scale = max(0.34, s / 29.0)
        if s >= 34:
            thick = 3 if bold else 2
        elif s >= 16:
            thick = 2 if bold else 1
        else:
            # En tamaños pequeños, thickness=2 en Hershey empasta las letras;
            # usar thickness=1 con leve refuerzo de escala mantiene nitidez.
            thick = 1
            if bold:
                scale *= 1.05
        return scale, thick

    def measure(self, text, size, bold=False):
        if not text:
            return (0, int(round(size)))
        if self._use_pil:
            font = self._font(size, bold)
            l, t, r, b = font.getbbox(text)
            return (max(0, int(round(r - l))), max(1, int(round(b - t))))
        clean = text.translate(_TOPDOWN_ASCII_MAP)
        scale, thick = self._cv_params(size, bold)
        (tw, th), _ = cv2.getTextSize(clean, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        return (int(tw), int(th))

    def fit_text(self, text, max_w, size, bold=False):
        if not text or max_w <= 0:
            return ""
        if self.measure(text, size, bold)[0] <= max_w:
            return text
        ell = "..."
        ell_w = self.measure(ell, size, bold)[0]
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.measure(text[:mid], size, bold)[0] + ell_w <= max_w:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo].rstrip() + ell if lo > 0 else ell

    def add(self, text, x, y, size, color_bgr, bold=False,
            align="left", valign="top"):
        if not text:
            return
        self._ops.append((str(text), float(x), float(y), float(size),
                          tuple(int(c) for c in color_bgr), bool(bold),
                          align, valign))

    def flush(self, img_bgr):
        if not self._ops:
            return
        if self._use_pil:
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil_img = self._pil_image_mod.fromarray(rgb)
            draw = self._pil_draw_mod.Draw(pil_img)
            for text, x, y, size, color_bgr, bold, align, valign in self._ops:
                font = self._font(size, bold)
                l, t, r, b = font.getbbox(text)
                if align == "center":
                    dx = x - (l + r) * 0.5
                elif align == "right":
                    dx = x - r
                else:
                    dx = x - l
                if valign == "middle":
                    dy = y - (t + b) * 0.5
                elif valign == "baseline":
                    ascent, _ = font.getmetrics()
                    dy = y - ascent
                elif valign == "bottom":
                    dy = y - b
                else:
                    dy = y
                rgb_col = (color_bgr[2], color_bgr[1], color_bgr[0])
                draw.text((dx, dy), text, fill=rgb_col, font=font)
            cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR, dst=img_bgr)
            return

        for text, x, y, size, color_bgr, bold, align, valign in self._ops:
            clean = text.translate(_TOPDOWN_ASCII_MAP)
            scale, thick = self._cv_params(size, bold)
            (tw, th), _ = cv2.getTextSize(
                clean, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            if align == "center":
                dx = x - tw * 0.5
            elif align == "right":
                dx = x - tw
            else:
                dx = x
            if valign == "middle":
                dy = y + th * 0.5
            elif valign == "baseline":
                dy = y
            elif valign == "bottom":
                dy = y
            else:
                dy = y + th
            cv2.putText(img_bgr, clean, (int(round(dx)), int(round(dy))),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color_bgr, thick,
                        cv2.LINE_AA)


def _topdown_rounded_rect(img, pt1, pt2, radius, fill_bgr=None,
                          border_bgr=None, border_thickness=1, alpha=1.0):
    """Dibuja un rectángulo con esquinas redondeadas antialiased (soporta alpha)."""
    x1, y1 = int(round(pt1[0])), int(round(pt1[1]))
    x2, y2 = int(round(pt2[0])), int(round(pt2[1]))
    h_img, w_img = img.shape[:2]
    if x2 <= x1 or y2 <= y1:
        return
    r = max(0, min(int(round(radius)), (x2 - x1) // 2, (y2 - y1) // 2))

    # Recortar a un sub-ROI para no copiar el canvas completo en cada pill/card
    pad = max(2, int(border_thickness) + 1)
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(w_img, x2 + pad + 1), min(h_img, y2 + pad + 1)
    if rx2 <= rx1 or ry2 <= ry1:
        return
    roi = img[ry1:ry2, rx1:rx2]
    lx1, ly1 = x1 - rx1, y1 - ry1
    lx2, ly2 = x2 - rx1, y2 - ry1

    def _draw_filled(dst, color):
        if r <= 0:
            cv2.rectangle(dst, (lx1, ly1), (lx2, ly2), color, -1)
            return
        cv2.rectangle(dst, (lx1 + r, ly1), (lx2 - r, ly2), color, -1)
        cv2.rectangle(dst, (lx1, ly1 + r), (lx2, ly2 - r), color, -1)
        cv2.circle(dst, (lx1 + r, ly1 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(dst, (lx2 - r, ly1 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(dst, (lx1 + r, ly2 - r), r, color, -1, cv2.LINE_AA)
        cv2.circle(dst, (lx2 - r, ly2 - r), r, color, -1, cv2.LINE_AA)

    def _draw_border(dst, color, thick):
        if r <= 0:
            cv2.rectangle(dst, (lx1, ly1), (lx2, ly2), color, thick, cv2.LINE_AA)
            return
        cv2.line(dst, (lx1 + r, ly1), (lx2 - r, ly1), color, thick, cv2.LINE_AA)
        cv2.line(dst, (lx1 + r, ly2), (lx2 - r, ly2), color, thick, cv2.LINE_AA)
        cv2.line(dst, (lx1, ly1 + r), (lx1, ly2 - r), color, thick, cv2.LINE_AA)
        cv2.line(dst, (lx2, ly1 + r), (lx2, ly2 - r), color, thick, cv2.LINE_AA)
        cv2.ellipse(dst, (lx1 + r, ly1 + r), (r, r), 180, 0, 90, color, thick, cv2.LINE_AA)
        cv2.ellipse(dst, (lx2 - r, ly1 + r), (r, r), 270, 0, 90, color, thick, cv2.LINE_AA)
        cv2.ellipse(dst, (lx1 + r, ly2 - r), (r, r), 90, 0, 90, color, thick, cv2.LINE_AA)
        cv2.ellipse(dst, (lx2 - r, ly2 - r), (r, r), 0, 0, 90, color, thick, cv2.LINE_AA)

    if fill_bgr is not None:
        if alpha >= 0.999:
            _draw_filled(roi, fill_bgr)
        else:
            overlay = roi.copy()
            _draw_filled(overlay, fill_bgr)
            cv2.addWeighted(overlay, float(alpha), roi, 1.0 - float(alpha), 0, dst=roi)
    if border_bgr is not None and border_thickness > 0:
        _draw_border(roi, border_bgr, int(border_thickness))


def _topdown_dashed_line(img, pt1, pt2, color, thickness=2,
                         dash_len=14, gap_len=10, alpha=1.0):
    """Dibuja una línea punteada antialiased."""
    x1, y1 = float(pt1[0]), float(pt1[1])
    x2, y2 = float(pt2[0]), float(pt2[1])
    dist = float(np.hypot(x2 - x1, y2 - y1))
    if dist < 1.0:
        return
    dx, dy = (x2 - x1) / dist, (y2 - y1) / dist
    target = img if alpha >= 0.999 else img.copy()
    step = float(dash_len + gap_len)
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash_len)
        p0 = (int(round(x1 + dx * pos)), int(round(y1 + dy * pos)))
        p1 = (int(round(x1 + dx * end)), int(round(y1 + dy * end)))
        cv2.line(target, p0, p1, color, int(thickness), cv2.LINE_AA)
        pos += step
    if alpha < 0.999:
        cv2.addWeighted(target, float(alpha), img, 1.0 - float(alpha), 0, dst=img)


def _topdown_density_grid(xs, ys, x_min, x_max, y_min, y_max,
                          gw, gh, sigma_m=0.42, pct_clip=98.5,
                          gamma=0.65, floor=0.04, mask_y_bounds=None):
    """Acumula posiciones en una grilla 2D suave [gh, gw] en [0, 1]."""
    if xs.size == 0:
        return None
    span_x = max(x_max - x_min, 1e-6)
    span_y = max(y_max - y_min, 1e-6)

    gx = np.floor((xs - x_min) / span_x * gw).astype(np.int32)
    gy = np.floor((ys - y_min) / span_y * gh).astype(np.int32)
    valid = (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh)
    if not np.any(valid):
        return None
    gx = gx[valid]
    gy = gy[valid]

    hist = np.zeros((gh, gw), dtype=np.float32)
    np.add.at(hist, (gy, gx), 1.0)

    sigma_px = max(1.0, float(sigma_m) * (gw / span_x))
    smooth = cv2.GaussianBlur(hist, (0, 0), sigmaX=sigma_px, sigmaY=sigma_px,
                              borderType=cv2.BORDER_CONSTANT)

    if mask_y_bounds is not None:
        my0, my1 = mask_y_bounds
        row0 = max(0, min(gh, int(round((my0 - y_min) / span_y * gh))))
        row1 = max(0, min(gh, int(round((my1 - y_min) / span_y * gh))))
        if row0 > 0:
            smooth[:row0, :] = 0.0
        if row1 < gh:
            smooth[row1:, :] = 0.0

    peak = float(smooth.max())
    if peak <= 1e-9:
        return None

    active = smooth[smooth > peak * 0.02]
    ref = float(np.percentile(active, pct_clip)) if active.size > 0 else peak
    ref = max(ref, peak * 0.15, 1e-9)

    norm = np.clip(smooth / ref, 0.0, 1.0)
    if gamma != 1.0:
        norm = np.power(norm, float(gamma))
    if floor > 0.0:
        norm = np.clip((norm - floor) / (1.0 - floor), 0.0, 1.0)
    return norm


def _topdown_composite_layers_onto_roi(roi_bgr, layers, bg_freezone, bg_court,
                                       court_box):
    """Compone varias capas de densidad en espacio premultiplicado (gh, gw)
    contra los colores de fondo de zona libre y cancha, y escala con INTER_LINEAR
    en ~4 ms manteniendo el borde de cancha nítido."""
    active = [lay for lay in layers if lay[0] is not None]
    if not active:
        return
    gh, gw = active[0][0].shape[:2]
    out_h, out_w = roi_bgr.shape[:2]
    c_left, c_top, c_right, c_bot = court_box

    # Composición Porter-Duff source-over en espacio premultiplicado (gh, gw)
    premul = np.zeros((gh, gw, 3), dtype=np.float32)
    alpha_acc = np.zeros((gh, gw), dtype=np.float32)
    for grid, lut_bgr, max_alpha, alpha_gamma in active:
        idx = np.clip(np.rint(grid * 255.0), 0, 255).astype(np.uint8)
        col = lut_bgr[idx].astype(np.float32)
        src_a = np.power(grid, float(alpha_gamma)) * float(max_alpha)
        inv_src = (1.0 - src_a)[..., None]
        premul = col * src_a[..., None] + premul * inv_src
        alpha_acc = src_a + alpha_acc * (1.0 - src_a)

    inv_a = (1.0 - alpha_acc)[..., None]
    fz_bg = np.array(bg_freezone, dtype=np.float32)[None, None, :]
    ct_bg = np.array(bg_court, dtype=np.float32)[None, None, :]

    fz_grid = np.clip(np.rint(fz_bg * inv_a + premul), 0, 255).astype(np.uint8)
    ct_grid = np.clip(np.rint(ct_bg * inv_a + premul), 0, 255).astype(np.uint8)

    cv2.resize(fz_grid, (out_w, out_h), dst=roi_bgr, interpolation=cv2.INTER_LINEAR)
    ct_full = cv2.resize(ct_grid, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    roi_bgr[c_top:c_bot, c_left:c_right] = ct_full[c_top:c_bot, c_left:c_right]


def _topdown_zone_counts(xs, ys, court_w, court_h, half_court, net_y,
                         split_net_y, margin=0.5):
    """Cuenta muestras por zona (A1-A6 / B1-B6) de forma vectorizada,
    espejando exactamente la geometría de zone_for_court_pos()."""
    if half_court:
        counts = {f"A{i}": 0 for i in range(1, 7)}
    else:
        counts = {f"{s}{i}": 0 for s in ("A", "B") for i in range(1, 7)}
    if xs.size == 0 or court_w <= 0 or court_h <= 0:
        return counts

    in_m = ((xs >= -margin) & (xs <= court_w + margin) &
            (ys >= -margin) & (ys <= court_h + margin))
    if not np.any(in_m):
        return counts
    xc = np.clip(xs[in_m], 0.0, float(court_w))
    yc = np.clip(ys[in_m], 0.0, float(court_h))

    if half_court:
        if net_y is not None and net_y > court_h / 2.0:
            lx = float(court_w) - xc
            ly = float(court_h) - yc
        else:
            lx = xc
            ly = yc
        front = ly < (float(court_h) / 3.0)
        col = np.where(lx < court_w / 3.0, 0,
                       np.where(lx < 2.0 * court_w / 3.0, 1, 2))
        zmap = {(0, True): "A4", (1, True): "A3", (2, True): "A2",
                (0, False): "A5", (1, False): "A6", (2, False): "A1"}
        for (c_idx, is_f), zname in zmap.items():
            counts[zname] = int(np.count_nonzero((col == c_idx) & (front == is_f)))
        return counts

    is_a = yc <= split_net_y
    if np.any(is_a):
        xa = xc[is_a]
        ya = yc[is_a]
        front_a = ya > (float(court_h) / 3.0)
        col_a = np.where(xa < court_w / 3.0, 0,
                         np.where(xa < 2.0 * court_w / 3.0, 1, 2))
        zmap_a = {(0, True): "A4", (1, True): "A3", (2, True): "A2",
                  (0, False): "A5", (1, False): "A6", (2, False): "A1"}
        for (c_idx, is_f), zname in zmap_a.items():
            counts[zname] = int(np.count_nonzero((col_a == c_idx) & (front_a == is_f)))

    is_b = ~is_a
    if np.any(is_b):
        xb = xc[is_b]
        local_yb = float(court_h) - yc[is_b]
        front_b = local_yb > (float(court_h) / 3.0)
        col_b = np.where(xb < court_w / 3.0, 0,
                         np.where(xb < 2.0 * court_w / 3.0, 1, 2))
        zmap_b = {(2, True): "B4", (1, True): "B3", (0, True): "B2",
                  (2, False): "B5", (1, False): "B6", (0, False): "B1"}
        for (c_idx, is_f), zname in zmap_b.items():
            counts[zname] = int(np.count_nonzero((col_b == c_idx) & (front_b == is_f)))
    return counts


def _topdown_parse_quality_breakdown(breakdown):
    """Extrae filas (key, label, pts, max_pts, detail) desde metrics['quality_breakdown']."""
    if not isinstance(breakdown, dict):
        return []
    spec = [
        ("tracks", "Tracks", 30.0),
        ("zonas", "Zonas", 25.0),
        ("balon", "Balón", 20.0),
        ("filtrado", "Filtrado", 15.0),
        ("estabilidad", "Estabilidad", 10.0),
    ]
    rows = []
    for key, label, default_max in spec:
        raw = breakdown.get(key)
        if raw is None:
            continue
        pts = None
        max_pts = default_max
        detail = ""
        if isinstance(raw, (int, float)) and np.isfinite(raw):
            pts = float(raw)
        elif isinstance(raw, str):
            m = re.match(r"\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*(.*)", raw)
            if m:
                pts = float(m.group(1))
                max_pts = max(float(m.group(2)), 1e-6)
                tail = m.group(3).strip()
                if tail.startswith("(") and tail.endswith(")"):
                    tail = tail[1:-1].strip()
                detail = tail
        if pts is not None:
            pts = max(0.0, min(pts, max_pts))
            rows.append((key, label, pts, max_pts, detail))
    return rows


def _topdown_fmt_duration_s(seconds):
    """Segundos -> 'Xm YYs' si >= 60s, si no 'X.Xs'."""
    if seconds is None:
        return "—"
    try:
        val = float(seconds)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(val) or val < 0:
        return "—"
    if val >= 60.0:
        total = int(round(val))
        return f"{total // 60}m {total % 60:02d}s"
    return f"{val:.1f}s"


def _topdown_draw_gradient_bar(img, x1, y1, x2, y2, lut_bgr, border_bgr=None):
    """Dibuja una barra horizontal degradada usando un LUT BGR (para leyenda)."""
    x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    w = x2 - x1
    h = y2 - y1
    if w <= 1 or h <= 1:
        return
    idx = np.linspace(25, 250, w).astype(np.uint8)
    strip = lut_bgr[idx][None, :, :]
    img[y1:y2, x1:x2] = np.repeat(strip, h, axis=0)
    if border_bgr is not None:
        cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), border_bgr, 1, cv2.LINE_AA)


def _topdown_draw_serve_diamond(img, cx, cy, radius, fill_bgr, outline_bgr):
    """Dibuja un marcador de origen de saque en diamante con borde oscuro."""
    cx, cy = int(round(cx)), int(round(cy))
    r = max(4, int(round(radius)))
    pts = np.array([[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]],
                   dtype=np.int32)
    cv2.fillConvexPoly(img, pts, fill_bgr, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, outline_bgr, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), max(1, r // 4), (225, 248, 255), -1, cv2.LINE_AA)


def _topdown_humanize_quality_row(key, blabel, detail):
    """Traduce las etiquetas técnicas de quality_breakdown a lenguaje claro para coach."""
    label_map = {
        "tracks": "Jugadoras",
        "zonas": "Zonas activas",
        "balon": "Balón",
        "filtrado": "Limpieza",
        "estabilidad": "Estabilidad ID",
    }
    nice_label = label_map.get(key, blabel)
    if not detail:
        return nice_label, ""
    det = str(detail).strip()
    if key == "estabilidad":
        m_p = re.search(r"persist\s+([0-9.]+)", det)
        m_c = re.search(r"consol\s+([0-9.]+)", det)
        if m_p and m_c:
            try:
                p_pct = int(round(float(m_p.group(1)) * 100))
                c_pct = int(round(float(m_c.group(1)) * 100))
                return nice_label, f"Continuidad {p_pct}% · Unión {c_pct}%"
            except ValueError:
                pass
    elif key == "filtrado":
        m_r = re.search(r"rechazos:\s*([0-9,]+)", det)
        if m_r:
            return nice_label, f"{m_r.group(1)} descartes de fondo"
    elif key == "tracks":
        m_cnt = re.search(r"(\d+\s+de\s+\d+)", det)
        if m_cnt:
            return nice_label, f"{m_cnt.group(1)} en cancha"
        m_obj = re.search(r"objetivo\s+(\d+)", det)
        if m_obj:
            return nice_label, f"Objetivo {m_obj.group(1)} simultáneas"
    elif key == "zonas":
        m_z = re.search(r"(\d+\s+de\s+\d+)", det)
        if m_z:
            return nice_label, f"{m_z.group(1)} cubiertas"
    return nice_label, det


def _topdown_draw_contours_on_roi(roi_bgr, grid, levels, color_bgr,
                                  thickness=1, alpha=0.65, halo_bgr=None):
    """Dibuja curvas de nivel limpias desde una grilla [gh, gw] en [0, 1] sobre roi_bgr."""
    if grid is None:
        return
    gh, gw = grid.shape[:2]
    out_h, out_w = roi_bgr.shape[:2]
    sx = float(out_w) / max(gw, 1)
    sy = float(out_h) / max(gh, 1)
    overlay = roi_bgr.copy() if alpha < 0.999 else roi_bgr
    drew = False
    for lvl, thick in levels:
        mask = (grid >= float(lvl)).astype(np.uint8) * 255
        if not np.any(mask):
            continue
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        scaled = []
        for c in cnts:
            if len(c) < 6 or cv2.contourArea(c) < 4.0:
                continue
            pts = c.reshape(-1, 2).astype(np.float32)
            # Suavizado ligero de polilínea para eliminar escalonado de grilla
            if len(pts) >= 5:
                prev_p = np.roll(pts, 1, axis=0)
                next_p = np.roll(pts, -1, axis=0)
                pts = 0.25 * prev_p + 0.50 * pts + 0.25 * next_p
            pts[:, 0] = np.clip((pts[:, 0] + 0.5) * sx, 0, out_w - 1)
            pts[:, 1] = np.clip((pts[:, 1] + 0.5) * sy, 0, out_h - 1)
            scaled.append(np.rint(pts).astype(np.int32).reshape(-1, 1, 2))
        if not scaled:
            continue
        drew = True
        if halo_bgr is not None:
            cv2.polylines(overlay, scaled, True, halo_bgr,
                          max(2, int(thick) + 2), cv2.LINE_AA)
        cv2.polylines(overlay, scaled, True, color_bgr, int(thick), cv2.LINE_AA)
    if drew and alpha < 0.999:
        cv2.addWeighted(overlay, float(alpha), roi_bgr, 1.0 - float(alpha), 0, dst=roi_bgr)


def save_topdown(tracks, ball, court_w, court_h, ppm, path,
                 title="", metrics=None, half_court=False, net_y=0.0):
    # ── Escala High-DPI y geometría de lienzo ─────────────────────────────
    render_ppm = max(int(ppm) * 2, 80)
    ui = min(1.5, max(1.0, render_ppm / 80.0))

    court_w_f = float(court_w)
    court_h_f = float(court_h)
    court_W = max(1, int(round(court_w_f * render_ppm)))
    court_H = max(1, int(round(court_h_f * render_ppm)))

    free_m = 0.8
    free_px = int(round(free_m * render_ppm))
    fz_W = court_W + 2 * free_px
    fz_H = court_H + 2 * free_px

    has_metrics = isinstance(metrics, dict) and bool(metrics)
    is_half = bool(half_court)
    is_half_badge = is_half or (has_metrics and bool(metrics.get("half_court")))

    outer_x = int(round(26 * ui))
    outer_b = int(round(26 * ui))
    header_h = int(round(76 * ui))
    gap_x = int(round(24 * ui))
    sidebar_w = int(round(436 * ui)) if has_metrics else 0
    compact_legend_h = int(round(68 * ui)) if not has_metrics else 0
    compact_legend_gap = int(round(18 * ui)) if not has_metrics else 0

    fz_x0 = outer_x
    fz_y0 = header_h
    fz_x1 = fz_x0 + fz_W
    fz_y1 = fz_y0 + fz_H
    cx0 = fz_x0 + free_px
    cy0 = fz_y0 + free_px

    W = outer_x + fz_W + (gap_x + sidebar_w if has_metrics else 0) + outer_x
    min_sidebar_h = int(round(760 * ui)) if has_metrics else 0
    body_h = max(fz_H, min_sidebar_h) if has_metrics else (
        fz_H + compact_legend_gap + compact_legend_h
    )
    Hi = header_h + body_h + outer_b

    # ── Paleta oscura táctica (BGR) ───────────────────────────────────────
    BG_CANVAS = (22, 17, 14)       # #0E1116
    BG_FREEZONE = (30, 23, 18)     # #12171E
    BORDER_FREEZONE = (66, 51, 40) # #283342
    BG_COURT = (39, 30, 24)        # #181E27
    BG_CARD = (34, 25, 20)         # #141922
    BG_TILE = (29, 21, 16)         # #10151D
    BORDER_CARD = (64, 49, 39)     # #273140
    BAR_TRACK = (52, 38, 30)       # #1E2634
    DIVIDER = (54, 40, 31)         # #1F2836

    LINE_COURT = (242, 234, 226)   # #E2EAF2
    LINE_ATTACK = (206, 188, 170)  # #AABCCE
    LINE_ZONE = (132, 112, 96)     # #607084
    TXT_PRIMARY = (248, 243, 238)  # #EEF3F8
    TXT_SECOND = (202, 186, 172)   # #ACBACA
    TXT_MUTED = (150, 132, 118)    # #768496
    ACCENT_A = (234, 214, 62)      # #3ED6EA (teal/cyan)
    ACCENT_B = (82, 156, 246)      # #F69C52 (coral/amber)
    COL_BALL_CONTOUR = (108, 222, 255)  # #FFDE6C (crisp gold)
    COL_BALL_DOT = (128, 224, 255)      # #FFE080 (soft gold)
    COL_SERVE = (77, 216, 255)          # #FFD84D (bright gold)
    COL_LIBERO = (176, 236, 255)        # #FFECB0 (light gold ring)
    COL_DARK_CORE = (18, 14, 11)        # #0B0E12

    img = np.full((Hi, W, 3), BG_CANVAS, dtype=np.uint8)
    txt = _TopdownCanvasText()

    # ── Superficie de zona libre y cancha ─────────────────────────────────
    img[fz_y0:fz_y1, fz_x0:fz_x1] = BG_FREEZONE
    img[cy0:cy0 + court_H, cx0:cx0 + court_W] = BG_COURT

    # Límite efectivo de la red para dividir Equipo A vs Equipo B en cancha completa
    if not is_half:
        split_net_y = (
            float(net_y)
            if (net_y is not None and 0.0 < float(net_y) < court_h_f)
            else court_h_f * 0.5
        )
    else:
        split_net_y = float(net_y) if net_y is not None else 0.0

    x_min, x_max = -free_m, court_w_f + free_m
    y_min, y_max = -free_m, court_h_f + free_m

    # Metadatos por track (dorsal confirmado + bandera de líbero) cuando existen en metrics
    track_meta = {}
    if has_metrics and isinstance(metrics.get("tracks"), list):
        for tr in metrics["tracks"]:
            if not isinstance(tr, dict) or tr.get("id") is None:
                continue
            tid_k = tr["id"]
            dorsal = None
            ident = tr.get("identity")
            if isinstance(ident, dict):
                num = ident.get("number")
                if (num is not None
                        and not ident.get("mixed_identities")
                        and not ident.get("needs_review")
                        and not ident.get("conflict_fallback")
                        and float(ident.get("confidence") or 0.0) >= 0.85
                        and int(ident.get("votes") or 0) >= 2):
                    dorsal = num
            track_meta[tid_k] = (dorsal, bool(tr.get("is_libero", False)))
            try:
                track_meta[int(tid_k)] = (dorsal, bool(tr.get("is_libero", False)))
            except (TypeError, ValueError):
                pass

    # ── Extracción vectorizada de tracks + medianas por jugadora ──────────
    all_x_parts = []
    all_y_parts = []
    track_medians = []  # (n_samples, med_x, med_y, tid)
    for tid, samples in (tracks or {}).items():
        if not samples:
            continue
        try:
            ax = np.fromiter((s["court_x"] for s in samples),
                             dtype=np.float32, count=len(samples))
            ay = np.fromiter((s["court_y"] for s in samples),
                             dtype=np.float32, count=len(samples))
        except (KeyError, TypeError, ValueError):
            pairs = [
                (cx, cy)
                for s in samples
                if (cx := s.get("court_x")) is not None
                and (cy := s.get("court_y")) is not None
            ]
            if not pairs:
                continue
            arr = np.asarray(pairs, dtype=np.float32)
            ax, ay = arr[:, 0], arr[:, 1]
        fin = np.isfinite(ax) & np.isfinite(ay)
        if not np.all(fin):
            ax = ax[fin]
            ay = ay[fin]
        if ax.size == 0:
            continue
        all_x_parts.append(ax)
        all_y_parts.append(ay)
        track_medians.append((int(ax.size), float(np.median(ax)), float(np.median(ay)), tid))

    if all_x_parts:
        px_all = np.concatenate(all_x_parts)
        py_all = np.concatenate(all_y_parts)
    else:
        px_all = np.empty(0, dtype=np.float32)
        py_all = np.empty(0, dtype=np.float32)

    # ── Extracción vectorizada de balón (estrictamente dentro de free-zone) ─
    ball_seq = ball or ()
    n_ball_raw = len(ball_seq) if hasattr(ball_seq, "__len__") else 0
    if n_ball_raw > 12000:
        b_step = max(1, n_ball_raw // 8000)
        ball_iter = ball_seq[::b_step]
    else:
        ball_iter = ball_seq
    b_pairs = [
        (cx, cy)
        for b in ball_iter
        if (cx := b.get("court_x")) is not None
        and (cy := b.get("court_y")) is not None
    ]
    if b_pairs:
        barr = np.asarray(b_pairs, dtype=np.float32)
        bx = barr[:, 0]
        by = barr[:, 1]
        b_ok = (np.isfinite(bx) & np.isfinite(by) &
                (bx >= x_min) & (bx <= x_max) &
                (by >= y_min) & (by <= y_max))
        bx = bx[b_ok]
        by = by[b_ok]
    else:
        bx = np.empty(0, dtype=np.float32)
        by = np.empty(0, dtype=np.float32)

    # ── Capa 1: Heatmap limpio de jugadoras (sin manchar con niebla de balón) ─
    fz_roi = img[fz_y0:fz_y1, fz_x0:fz_x1]
    grid_ppm = 20.0
    gw = max(16, int(round((x_max - x_min) * grid_ppm)))
    gh = max(16, int(round((y_max - y_min) * grid_ppm)))
    density_layers = []
    dens_a = None
    dens_b = None
    if px_all.size > 0:
        in_fz = ((px_all >= x_min) & (px_all <= x_max) &
                 (py_all >= y_min) & (py_all <= y_max))
        hx = px_all[in_fz]
        hy = py_all[in_fz]
        if hx.size > 0:
            if is_half:
                dens_a = _topdown_density_grid(
                    hx, hy, x_min, x_max, y_min, y_max, gw, gh,
                    sigma_m=0.38, pct_clip=98.5, gamma=0.68, floor=0.05,
                )
                density_layers.append((dens_a, _TOPDOWN_LUT_SIDE_A, 0.80, 0.84))
            else:
                mask_a = hy < split_net_y
                if np.any(mask_a):
                    dens_a = _topdown_density_grid(
                        hx[mask_a], hy[mask_a], x_min, x_max, y_min, y_max,
                        gw, gh, sigma_m=0.38, pct_clip=98.5, gamma=0.68,
                        floor=0.05, mask_y_bounds=(y_min, split_net_y),
                    )
                    density_layers.append((dens_a, _TOPDOWN_LUT_SIDE_A, 0.80, 0.84))
                mask_b = ~mask_a
                if np.any(mask_b):
                    dens_b = _topdown_density_grid(
                        hx[mask_b], hy[mask_b], x_min, x_max, y_min, y_max,
                        gw, gh, sigma_m=0.38, pct_clip=98.5, gamma=0.68,
                        floor=0.05, mask_y_bounds=(split_net_y, y_max),
                    )
                    density_layers.append((dens_b, _TOPDOWN_LUT_SIDE_B, 0.80, 0.84))
    _topdown_composite_layers_onto_roi(
        fz_roi, density_layers, BG_FREEZONE, BG_COURT,
        (free_px, free_px, free_px + court_W, free_px + court_H),
    )

    # Curvas de nivel sutiles de densidad de jugadoras para lectura topográfica nítida
    if dens_a is not None:
        _topdown_draw_contours_on_roi(
            fz_roi, dens_a, [(0.55, 1)], ACCENT_A, alpha=0.34,
        )
    if dens_b is not None:
        _topdown_draw_contours_on_roi(
            fz_roi, dens_b, [(0.55, 1)], ACCENT_B, alpha=0.34,
        )

    # ── Capa 2: Líneas de cancha, red y rejilla FIVB ENCIMA del heatmap ────
    def _w2fz(mx, my):
        return (int(round((mx + free_m) * render_ppm)),
                int(round((my + free_m) * render_ppm)))

    col_x1 = int(round((court_w_f / 3.0 + free_m) * render_ppm))
    col_x2 = int(round((2.0 * court_w_f / 3.0 + free_m) * render_ppm))
    c_top = free_px
    c_bot = free_px + court_H
    c_left = free_px
    c_right = free_px + court_W
    for cx_div in (col_x1, col_x2):
        sx_a = max(0, cx_div - 2)
        sx_b = min(fz_W, cx_div + 3)
        if sx_b > sx_a:
            strip = fz_roi[c_top:c_bot, sx_a:sx_b]
            strip_ov = strip.copy()
            _topdown_dashed_line(strip_ov, (cx_div - sx_a, 0),
                                 (cx_div - sx_a, c_bot - c_top),
                                 LINE_ZONE, thickness=1, dash_len=8, gap_len=9,
                                 alpha=1.0)
            cv2.addWeighted(strip_ov, 0.56, strip, 0.44, 0, dst=strip)

    # Líneas de ataque (3 m) y geometría exacta de cada celda FIVB (x0, y0, x1, y1 en m)
    att_px = int(round(3.0 * render_ppm))
    att_lines_fz_y = []
    if not is_half:
        net_fz_y = int(round((split_net_y + free_m) * render_ppm))
        att_a_y = max(c_top, net_fz_y - att_px)
        att_b_y = min(c_bot, net_fz_y + att_px)
        att_lines_fz_y = [att_a_y, att_b_y]
        for ay in att_lines_fz_y:
            _topdown_dashed_line(fz_roi, (c_left, ay), (c_right, ay),
                                 LINE_ATTACK, thickness=max(1, int(round(1.6 * ui))),
                                 dash_len=14, gap_len=8, alpha=1.0)
        ext_tick = int(round(0.28 * render_ppm))
        for ay in att_lines_fz_y:
            cv2.line(fz_roi, (c_left - ext_tick, ay), (c_left - 4, ay),
                     LINE_ATTACK, 1, cv2.LINE_AA)
            cv2.line(fz_roi, (c_right + 4, ay), (c_right + ext_tick, ay),
                     LINE_ATTACK, 1, cv2.LINE_AA)

        a_att_m = max(0.0, split_net_y - 3.0)
        b_att_m = min(court_h_f, split_net_y + 3.0)
        cw3 = court_w_f / 3.0
        zone_cells = {
            "A5": (0.0, 0.0, cw3, a_att_m),
            "A6": (cw3, 0.0, 2.0 * cw3, a_att_m),
            "A1": (2.0 * cw3, 0.0, court_w_f, a_att_m),
            "A4": (0.0, a_att_m, cw3, split_net_y),
            "A3": (cw3, a_att_m, 2.0 * cw3, split_net_y),
            "A2": (2.0 * cw3, a_att_m, court_w_f, split_net_y),
            "B2": (0.0, split_net_y, cw3, b_att_m),
            "B3": (cw3, split_net_y, 2.0 * cw3, b_att_m),
            "B4": (2.0 * cw3, split_net_y, court_w_f, b_att_m),
            "B1": (0.0, b_att_m, cw3, court_h_f),
            "B6": (cw3, b_att_m, 2.0 * cw3, court_h_f),
            "B5": (2.0 * cw3, b_att_m, court_w_f, court_h_f),
        }
        net_draw_y = net_fz_y
    elif net_y is not None and net_y > court_h_f / 2.0:
        att_y = max(c_top, c_bot - att_px)
        att_lines_fz_y = [att_y]
        _topdown_dashed_line(fz_roi, (c_left, att_y), (c_right, att_y),
                             LINE_ATTACK, thickness=max(1, int(round(1.6 * ui))),
                             dash_len=14, gap_len=8, alpha=1.0)
        att_m = court_h_f - min(3.0, court_h_f / 3.0)
        cw3 = court_w_f / 3.0
        zone_cells = {
            "A1": (0.0, 0.0, cw3, att_m),
            "A6": (cw3, 0.0, 2.0 * cw3, att_m),
            "A5": (2.0 * cw3, 0.0, court_w_f, att_m),
            "A2": (0.0, att_m, cw3, court_h_f),
            "A3": (cw3, att_m, 2.0 * cw3, court_h_f),
            "A4": (2.0 * cw3, att_m, court_w_f, court_h_f),
        }
        net_draw_y = c_bot
    else:
        att_y = min(c_bot, c_top + att_px)
        att_lines_fz_y = [att_y]
        _topdown_dashed_line(fz_roi, (c_left, att_y), (c_right, att_y),
                             LINE_ATTACK, thickness=max(1, int(round(1.6 * ui))),
                             dash_len=14, gap_len=8, alpha=1.0)
        att_m = min(3.0, court_h_f / 3.0)
        cw3 = court_w_f / 3.0
        zone_cells = {
            "A4": (0.0, 0.0, cw3, att_m),
            "A3": (cw3, 0.0, 2.0 * cw3, att_m),
            "A2": (2.0 * cw3, 0.0, court_w_f, att_m),
            "A5": (0.0, att_m, cw3, court_h_f),
            "A6": (cw3, att_m, 2.0 * cw3, court_h_f),
            "A1": (2.0 * cw3, att_m, court_w_f, court_h_f),
        }
        net_draw_y = c_top

    # Etiquetas discretas "3m" en la zona libre junto a cada línea de ataque
    for ay in att_lines_fz_y:
        txt.add("3m", fz_x0 + c_left // 2, fz_y0 + ay,
                int(round(10.5 * ui)), LINE_ATTACK, bold=True,
                align="center", valign="middle")
        txt.add("3m", fz_x0 + c_right + (fz_W - c_right) // 2, fz_y0 + ay,
                int(round(10.5 * ui)), LINE_ATTACK, bold=True,
                align="center", valign="middle")

    # Contorno nítido de cancha + borde exterior de zona libre
    cv2.rectangle(fz_roi, (c_left, c_top), (c_right, c_bot),
                  LINE_COURT, max(2, int(round(2 * ui))), cv2.LINE_AA)
    cv2.rectangle(fz_roi, (0, 0), (fz_W - 1, fz_H - 1),
                  BORDER_FREEZONE, 1, cv2.LINE_AA)

    # Línea de red distintiva (PAL_OXBLOOD) con postes y pill compacto "RED"
    post_ext = int(round(0.32 * render_ppm))
    net_x0 = max(2, c_left - post_ext)
    net_x1 = min(fz_W - 3, c_right + post_ext)
    cv2.line(fz_roi, (net_x0, net_draw_y), (net_x1, net_draw_y),
             COL_DARK_CORE, max(6, int(round(7 * ui))), cv2.LINE_AA)
    cv2.line(fz_roi, (net_x0, net_draw_y), (net_x1, net_draw_y),
             PAL_OXBLOOD, max(3, int(round(4 * ui))), cv2.LINE_AA)
    post_r = max(3, int(round(4 * ui)))
    cv2.circle(fz_roi, (net_x0, net_draw_y), post_r, LINE_COURT, -1, cv2.LINE_AA)
    cv2.circle(fz_roi, (net_x1, net_draw_y), post_r, LINE_COURT, -1, cv2.LINE_AA)
    # Badge compacto "RED" al centro de la red (deja >90% de la línea roja libre)
    net_lbl_w = int(round(44 * ui))
    net_lbl_h = int(round(18 * ui))
    net_cx = (c_left + c_right) // 2
    _topdown_rounded_rect(
        fz_roi,
        (net_cx - net_lbl_w // 2, net_draw_y - net_lbl_h // 2),
        (net_cx + net_lbl_w // 2, net_draw_y + net_lbl_h // 2),
        radius=net_lbl_h // 2,
        fill_bgr=(26, 20, 22), border_bgr=PAL_OXBLOOD, border_thickness=1, alpha=0.92,
    )
    txt.add("RED", fz_x0 + net_cx, fz_y0 + net_draw_y,
            int(round(10 * ui)), TXT_PRIMARY, bold=True,
            align="center", valign="middle")

    # Conteo por zonas (lo usamos tanto en headers de equipo como en celdas y sidebar)
    zone_counts = _topdown_zone_counts(
        px_all, py_all, court_w_f, court_h_f, is_half, net_y, split_net_y
    )
    total_a = sum(v for k, v in zone_counts.items() if k.startswith("A"))
    total_b = sum(v for k, v in zone_counts.items() if k.startswith("B"))

    def _side_split_text(prefix, s_tot):
        if s_tot <= 0:
            return ""
        f_cnt = sum(zone_counts.get(f"{prefix}{z}", 0) for z in (4, 3, 2))
        fp = int(round(100.0 * f_cnt / s_tot))
        return f"Red {fp}%  ·  Fondo {100 - fp}%"

    # Encabezados claros de equipo en la zona libre superior e inferior
    dot_r_hdr = max(4, int(round(5 * ui)))
    if not is_half:
        y_top_lbl = max(12, free_px // 2)
        cv2.circle(fz_roi, (c_left + dot_r_hdr, y_top_lbl), dot_r_hdr,
                   ACCENT_A, -1, cv2.LINE_AA)
        txt.add("EQUIPO A  (ARRIBA)", fz_x0 + c_left + dot_r_hdr * 2 + int(round(7 * ui)),
                fz_y0 + y_top_lbl, int(round(12.5 * ui)), ACCENT_A, bold=True,
                align="left", valign="middle")
        sp_a = _side_split_text("A", total_a)
        if sp_a:
            txt.add(sp_a, fz_x0 + c_right, fz_y0 + y_top_lbl,
                    int(round(11.5 * ui)), TXT_SECOND, bold=False,
                    align="right", valign="middle")

        y_bot_lbl = c_bot + max(12, free_px // 2)
        cv2.circle(fz_roi, (c_left + dot_r_hdr, y_bot_lbl), dot_r_hdr,
                   ACCENT_B, -1, cv2.LINE_AA)
        txt.add("EQUIPO B  (ABAJO)", fz_x0 + c_left + dot_r_hdr * 2 + int(round(7 * ui)),
                fz_y0 + y_bot_lbl, int(round(12.5 * ui)), ACCENT_B, bold=True,
                align="left", valign="middle")
        sp_b = _side_split_text("B", total_b)
        if sp_b:
            txt.add(sp_b, fz_x0 + c_right, fz_y0 + y_bot_lbl,
                    int(round(11.5 * ui)), TXT_SECOND, bold=False,
                    align="right", valign="middle")
    else:
        y_hc_lbl = (max(12, free_px // 2)
                    if net_draw_y == c_bot else c_bot + max(12, free_px // 2))
        cv2.circle(fz_roi, (c_left + dot_r_hdr, y_hc_lbl), dot_r_hdr,
                   ACCENT_A, -1, cv2.LINE_AA)
        txt.add("EQUIPO A  ·  MEDIA CANCHA",
                fz_x0 + c_left + dot_r_hdr * 2 + int(round(7 * ui)),
                fz_y0 + y_hc_lbl, int(round(12.5 * ui)), ACCENT_A, bold=True,
                align="left", valign="middle")
        sp_a = _side_split_text("A", total_a)
        if sp_a:
            txt.add(sp_a, fz_x0 + c_right, fz_y0 + y_hc_lbl,
                    int(round(11.5 * ui)), TXT_SECOND, bold=False,
                    align="right", valign="middle")

    # ── Capa 3: Zona de mayor actividad del balón (contornos limpios, sin ruido) ─
    if bx.size >= 40:
        dens_ball = _topdown_density_grid(
            bx, by, x_min, x_max, y_min, y_max, gw, gh,
            sigma_m=0.52, pct_clip=97.0, gamma=0.88, floor=0.06,
        )
        if dens_ball is not None:
            _topdown_draw_contours_on_roi(
                fz_roi, dens_ball,
                [(0.58, max(1, int(round(1.5 * ui)))),
                 (0.82, max(2, int(round(2.0 * ui))))],
                COL_BALL_CONTOUR, alpha=0.68, halo_bgr=COL_DARK_CORE,
            )
    elif bx.size > 0:
        dot_r = max(3, int(round(3.2 * ui)))
        lx_arr = np.rint((bx + free_m) * render_ppm).astype(np.int32)
        ly_arr = np.rint((by + free_m) * render_ppm).astype(np.int32)
        for lpx, lpy in zip(lx_arr.tolist(), ly_arr.tolist()):
            cv2.circle(fz_roi, (lpx, lpy), dot_r + 1, COL_DARK_CORE, -1, cv2.LINE_AA)
            cv2.circle(fz_roi, (lpx, lpy), dot_r, COL_BALL_CONTOUR, -1, cv2.LINE_AA)

    # ── Capa 4: Badges de zonas FIVB en esquina superior izquierda de cada celda ─
    # Al ubicarse en la esquina de cada celda, nunca chocan con las fichas de jugadoras.
    badge_font_sz = int(round(12.5 * ui))
    badge_pad_x = int(round(9 * ui))
    badge_h = int(round(24 * ui))
    badge_inset = int(round(10 * ui))
    badge_rects = []
    for zname, (zx0_m, zy0_m, zx1_m, zy1_m) in zone_cells.items():
        cnt = zone_counts.get(zname, 0)
        denom = total_a if zname.startswith("A") else total_b
        if cnt > 0 and denom > 0:
            pct = int(round(100.0 * cnt / denom))
            pct_str = "<1%" if pct == 0 else f"{pct}%"
            label = f"{zname} · {pct_str}"
            is_empty_zone = False
        else:
            label = zname
            is_empty_zone = True

        tw, _ = txt.measure(label, badge_font_sz, bold=not is_empty_zone)
        bw = tw + 2 * badge_pad_x
        cell_x0, cell_y0 = _w2fz(zx0_m, zy0_m)
        cell_x1, cell_y1 = _w2fz(zx1_m, zy1_m)
        bx1 = max(c_left + 4, min(cell_x1 - bw - 4, cell_x0 + badge_inset))
        by1 = max(c_top + 4, min(cell_y1 - badge_h - 4, cell_y0 + badge_inset))
        bx2 = min(fz_W - 3, bx1 + bw)
        by2 = min(fz_H - 3, by1 + badge_h)
        badge_rects.append((bx1, by1, bx2, by2))

        if is_empty_zone:
            border_c = (72, 60, 50)
            text_c = TXT_MUTED
            pill_alpha = 0.62
        elif zname.startswith("A"):
            border_c = (158, 142, 62)
            text_c = TXT_PRIMARY
            pill_alpha = 0.80
        else:
            border_c = (68, 108, 168)
            text_c = TXT_PRIMARY
            pill_alpha = 0.80

        _topdown_rounded_rect(fz_roi, (bx1, by1), (bx2, by2),
                              radius=int(round(7 * ui)), fill_bgr=(18, 14, 11),
                              border_bgr=border_c, border_thickness=1,
                              alpha=pill_alpha)
        txt.add(label, fz_x0 + (bx1 + bx2) * 0.5, fz_y0 + (by1 + by2) * 0.5,
                badge_font_sz, text_c, bold=not is_empty_zone,
                align="center", valign="middle")

    # ── Capa 5: Fichas identificadas de jugadoras (dorsal #N, L o T#) ───────
    if track_medians:
        max_len = max(n for n, _, _, _ in track_medians)
        min_anchor_samples = max(5, int(round(0.03 * max_len)))
        anchors_a, anchors_b = [], []
        for n_samp, mx, my, tid in track_medians:
            if n_samp < min_anchor_samples:
                continue
            if not (x_min <= mx <= x_max and y_min <= my <= y_max):
                continue
            if is_half or my < split_net_y:
                anchors_a.append((n_samp, mx, my, tid))
            else:
                anchors_b.append((n_samp, mx, my, tid))
        anchors_a.sort(key=lambda t: -t[0])
        anchors_b.sort(key=lambda t: -t[0])

        max_per_side = 7
        chip_r = max(12, int(round(14.5 * ui)))
        min_sep = float(chip_r * 2 + int(round(4 * ui)))

        for side_idx, (group, ring_col) in enumerate(
            ((anchors_a[:max_per_side], ACCENT_A),
             (anchors_b[:max_per_side], ACCENT_B))
        ):
            if not group:
                continue
            # Coordenadas en píxeles de fz_roi + separación mínima entre fichas y badges
            pts_px = []
            for _, mx, my, tid in group:
                px_c, py_c = _w2fz(mx, my)
                pts_px.append([float(px_c), float(py_c), tid])

            # Límites verticales del lado para no cruzar la red ni salir del lienzo
            if is_half:
                y_lo, y_hi = float(c_top + chip_r + 4), float(c_bot - chip_r - 4)
            elif side_idx == 0:
                y_lo, y_hi = float(c_top + chip_r + 4), float(net_draw_y - chip_r - 8)
            else:
                y_lo, y_hi = float(net_draw_y + chip_r + 8), float(c_bot - chip_r - 4)
            x_lo, x_hi = float(c_left + chip_r + 4), float(c_right - chip_r - 4)

            for _ in range(4):
                # Evitar colisión entre fichas de jugadoras
                for i_a in range(len(pts_px)):
                    for i_b in range(i_a + 1, len(pts_px)):
                        dx = pts_px[i_b][0] - pts_px[i_a][0]
                        dy = pts_px[i_b][1] - pts_px[i_a][1]
                        dist = float(np.hypot(dx, dy))
                        if dist < min_sep:
                            if dist < 1e-3:
                                dx, dy, dist = 1.0, 0.0, 1.0
                            push = 0.5 * (min_sep - dist)
                            ux, uy = dx / dist, dy / dist
                            pts_px[i_a][0] -= ux * push
                            pts_px[i_a][1] -= uy * push
                            pts_px[i_b][0] += ux * push
                            pts_px[i_b][1] += uy * push
                # Evitar que una ficha tape un badge de zona FIVB
                for p in pts_px:
                    for bx1, by1, bx2, by2 in badge_rects:
                        if (bx1 - chip_r < p[0] < bx2 + chip_r
                                and by1 - chip_r < p[1] < by2 + chip_r):
                            p[1] = float(by2 + chip_r + 4)
                    p[0] = max(x_lo, min(x_hi, p[0]))
                    p[1] = max(y_lo, min(y_hi, p[1]))

            for px_f, py_f, tid in pts_px:
                ax_px, ay_px = int(round(px_f)), int(round(py_f))
                dorsal, is_lib = track_meta.get(tid, (None, False))
                if dorsal is not None:
                    chip_txt = f"#{dorsal}"
                elif is_lib:
                    chip_txt = "L"
                else:
                    chip_txt = f"T{tid}"
                eff_ring = COL_LIBERO if is_lib else ring_col
                # Sombra exterior + núcleo oscuro + aro brillante de equipo
                cv2.circle(fz_roi, (ax_px, ay_px), chip_r + 2, COL_DARK_CORE, -1, cv2.LINE_AA)
                cv2.circle(fz_roi, (ax_px, ay_px), chip_r, (24, 19, 15), -1, cv2.LINE_AA)
                cv2.circle(fz_roi, (ax_px, ay_px), chip_r, eff_ring,
                           max(2, int(round(2.4 * ui))), cv2.LINE_AA)
                chip_sz = int(round((10.0 if len(chip_txt) >= 4 else 11.2) * ui))
                chip_fit = txt.fit_text(chip_txt, int(chip_r * 1.75), chip_sz, bold=True)
                txt.add(chip_fit, fz_x0 + ax_px, fz_y0 + ay_px,
                        chip_sz, TXT_PRIMARY, bold=True,
                        align="center", valign="middle")

    # ── Capa 6: Marcadores de origen de saque (rallies con serve_pos_m) ─────
    rallies_list = (metrics.get("rallies")
                    if has_metrics and isinstance(metrics.get("rallies"), list)
                    else [])
    serve_pts = []
    for rly in rallies_list:
        if not isinstance(rly, dict):
            continue
        sp = rly.get("serve_pos_m")
        if isinstance(sp, (list, tuple)) and len(sp) >= 2:
            sx, sy = sp[0], sp[1]
            if (sx is not None and sy is not None and
                    np.isfinite(sx) and np.isfinite(sy) and
                    x_min <= float(sx) <= x_max and
                    y_min <= float(sy) <= y_max):
                serve_pts.append((float(sx), float(sy)))
    serve_r = max(6, int(round(8.0 * ui)))
    for sx, sy in serve_pts:
        spx, spy = _w2fz(sx, sy)
        _topdown_draw_serve_diamond(fz_roi, spx, spy, serve_r,
                                    COL_SERVE, COL_DARK_CORE)

    # ── Header con subtítulo explicativo en español claro ───────────────────
    bar_x = outer_x
    bar_y1 = int(round(14 * ui))
    bar_y2 = int(round(58 * ui))
    cv2.rectangle(img, (bar_x, bar_y1), (bar_x + max(4, int(round(4 * ui))), bar_y2),
                  PAL_OXBLOOD, -1)
    hdr_title = title.strip() if isinstance(title, str) and title.strip() else "Mapa Táctico"
    title_y = int(round(25 * ui))
    sub_y = int(round(49 * ui))
    txt.add("CLARA", bar_x + int(round(14 * ui)), title_y,
            int(round(19.5 * ui)), TXT_PRIMARY, bold=True, align="left", valign="middle")
    clara_w, _ = txt.measure("CLARA", int(round(19.5 * ui)), bold=True)
    sep_x = bar_x + int(round(14 * ui)) + clara_w + int(round(10 * ui))
    sep_w, _ = txt.measure("·", int(round(19.5 * ui)), bold=True)
    txt.add("·", sep_x, title_y,
            int(round(19.5 * ui)), TXT_MUTED, bold=True, align="left", valign="middle")
    txt.add(hdr_title, sep_x + sep_w + int(round(10 * ui)), title_y,
            int(round(18 * ui)), TXT_PRIMARY, bold=False, align="left", valign="middle")
    sub_txt = "Dónde pasa más tiempo cada equipo por zona FIVB (% del tiempo en cancha)"
    txt.add(sub_txt, bar_x + int(round(14 * ui)), sub_y,
            int(round(11.5 * ui)), TXT_SECOND, bold=False, align="left", valign="middle")

    # Pill derecha en header con dimensiones de cancha
    dim_txt = (f"{court_w_f:g} × {court_h_f:g} m"
               + (" · MEDIA CANCHA" if is_half_badge else " · CANCHA COMPLETA"))
    dim_sz = int(round(11.5 * ui))
    dim_w, _ = txt.measure(dim_txt, dim_sz, bold=True)
    dp_x2 = W - outer_x
    dp_x1 = dp_x2 - dim_w - int(round(22 * ui))
    dp_y1 = int(round(20 * ui))
    dp_y2 = int(round(48 * ui))
    _topdown_rounded_rect(img, (dp_x1, dp_y1), (dp_x2, dp_y2),
                          radius=int(round(13 * ui)), fill_bgr=BG_CARD,
                          border_bgr=BORDER_CARD, border_thickness=1)
    txt.add(dim_txt, (dp_x1 + dp_x2) * 0.5, (dp_y1 + dp_y2) * 0.5,
            dim_sz, TXT_SECOND, bold=True, align="center", valign="middle")
    cv2.line(img, (outer_x, header_h - int(round(8 * ui))),
             (W - outer_x, header_h - int(round(8 * ui))),
             DIVIDER, 1, cv2.LINE_AA)

    # ── Panel lateral para coach (cuando metrics está presente) ─────────────
    if has_metrics:
        sx0 = fz_x1 + gap_x
        sx1 = sx0 + sidebar_w
        card_pad = int(round(20 * ui))
        card_rad = int(round(12 * ui))
        sidebar_bottom_target = fz_y0 + body_h
        compact = (body_h < int(round(1150 * ui)))
        card_gap = int(round((14 if compact else 18) * ui))

        # --- Card 1: Calidad del análisis ---
        score_raw = metrics.get("quality_score", 0)
        try:
            score_val = int(round(float(score_raw)))
        except (TypeError, ValueError):
            score_val = 0
        if score_val >= 80:
            status_lbl = "EXCELENTE"
            score_col = (142, 199, 72)   # #48C78E
            badge_bg = (36, 52, 24)
        elif score_val >= 60:
            status_lbl = "BUENO"
            score_col = (138, 199, 90)   # #5AC78A
            badge_bg = (36, 50, 26)
        elif score_val >= 40:
            status_lbl = "REGULAR"
            score_col = (60, 173, 232)   # #E8AD3C
            badge_bg = (22, 42, 54)
        else:
            status_lbl = "BAJO"
            score_col = (91, 91, 226)    # #E25B5B
            badge_bg = (28, 25, 56)

        bd_rows = _topdown_parse_quality_breakdown(metrics.get("quality_breakdown"))
        row_step = int(round((26 if compact else 40) * ui))
        q_top = fz_y0
        q_header_h = int(round((84 if compact else 102) * ui))
        q_bars_h = (len(bd_rows) * row_step + int(round(6 * ui))) if bd_rows else 0
        q_bot = q_top + q_header_h + q_bars_h + int(round(10 * ui))

        _topdown_rounded_rect(img, (sx0, q_top), (sx1, q_bot),
                              radius=card_rad, fill_bgr=BG_CARD,
                              border_bgr=BORDER_CARD, border_thickness=1)
        cv2.line(img, (sx0 + card_rad, q_top + 1), (sx1 - card_rad, q_top + 1),
                 score_col, 2, cv2.LINE_AA)

        txt.add("CALIDAD DEL ANÁLISIS", sx0 + card_pad, q_top + int(round(14 * ui)),
                int(round(11 * ui)), TXT_MUTED, bold=True)

        score_y = q_top + int(round((72 if compact else 80) * ui))
        score_str = str(score_val)
        score_sz = int(round((36 if compact else 42) * ui))
        txt.add(score_str, sx0 + card_pad, score_y,
                score_sz, score_col, bold=True, align="left", valign="baseline")
        sw_num, _ = txt.measure(score_str, score_sz, bold=True)
        txt.add("/100", sx0 + card_pad + sw_num + int(round(4 * ui)), score_y,
                int(round(17 * ui)), TXT_MUTED, bold=False, align="left", valign="baseline")

        bsz = int(round(12 * ui))
        btw, _ = txt.measure(status_lbl, bsz, bold=True)
        bp_x2 = sx1 - card_pad
        bp_x1 = bp_x2 - btw - int(round(24 * ui))
        bp_y1 = q_top + int(round((40 if compact else 46) * ui))
        bp_y2 = bp_y1 + int(round(28 * ui))
        _topdown_rounded_rect(img, (bp_x1, bp_y1), (bp_x2, bp_y2),
                              radius=int(round(14 * ui)), fill_bgr=badge_bg,
                              border_bgr=score_col, border_thickness=1)
        txt.add(status_lbl, (bp_x1 + bp_x2) * 0.5, (bp_y1 + bp_y2) * 0.5,
                bsz, score_col, bold=True, align="center", valign="middle")

        if bd_rows:
            div_y = q_top + q_header_h - int(round(6 * ui))
            cv2.line(img, (sx0 + card_pad, div_y), (sx1 - card_pad, div_y),
                     DIVIDER, 1, cv2.LINE_AA)
            bar_x1 = sx0 + card_pad
            bar_x2 = sx1 - card_pad
            bar_w = bar_x2 - bar_x1
            bar_h = int(round((7 if compact else 8) * ui))
            ry = q_top + q_header_h + int(round(4 * ui))
            for bkey, blabel, pts, max_pts, detail in bd_rows:
                nice_lbl, nice_det = _topdown_humanize_quality_row(bkey, blabel, detail)
                frac = max(0.0, min(1.0, pts / max(max_pts, 1e-6)))
                bcol = ((138, 199, 90) if frac >= 0.75 else
                        (60, 173, 232) if frac >= 0.45 else (91, 91, 226))
                pts_txt = (f"{int(round(pts))}/{int(round(max_pts))}"
                           if abs(pts - round(pts)) < 1e-3
                           else f"{pts:.1f}/{max_pts:g}")
                txt.add(nice_lbl, bar_x1, ry, int(round(12.2 * ui)),
                        TXT_PRIMARY, bold=True)
                if not compact and nice_det:
                    lbl_w, _ = txt.measure(nice_lbl, int(round(12.2 * ui)), bold=True)
                    pts_w, _ = txt.measure(pts_txt, int(round(12 * ui)), bold=True)
                    avail_d = bar_w - lbl_w - pts_w - int(round(18 * ui))
                    if avail_d > int(round(40 * ui)):
                        det_fit = txt.fit_text(nice_det, avail_d, int(round(10.5 * ui)))
                        txt.add(det_fit, bar_x1 + lbl_w + int(round(8 * ui)),
                                ry + int(round(2 * ui)), int(round(10.5 * ui)),
                                TXT_MUTED, bold=False)
                txt.add(pts_txt, bar_x2, ry, int(round(12 * ui)),
                        TXT_SECOND, bold=True, align="right")

                by_bar = ry + int(round((16 if compact else 20) * ui))
                _topdown_rounded_rect(img, (bar_x1, by_bar),
                                      (bar_x2, by_bar + bar_h),
                                      radius=bar_h // 2, fill_bgr=BAR_TRACK)
                fill_w = int(round(bar_w * frac))
                if fill_w >= max(4, bar_h):
                    _topdown_rounded_rect(img, (bar_x1, by_bar),
                                          (bar_x1 + fill_w, by_bar + bar_h),
                                          radius=bar_h // 2, fill_bgr=bcol)
                elif fill_w > 0:
                    cv2.rectangle(img, (bar_x1, by_bar),
                                  (bar_x1 + fill_w, by_bar + bar_h), bcol, -1)
                ry += row_step

        # --- Card 2: Resumen del partido ---
        ps = metrics.get("play_summary")
        if not isinstance(ps, dict):
            ps = {}

        dur_raw = metrics.get("duration_min")
        try:
            dur_str = f"{float(dur_raw):.1f} min" if dur_raw is not None else "—"
        except (TypeError, ValueError):
            dur_str = "—"

        tracks_raw = metrics.get("filtered_tracks")
        n_tracks_str = (str(int(tracks_raw)) if tracks_raw is not None
                        else str(len(tracks or {})))

        n_rallies = ps.get("n_rallies", len(rallies_list) if rallies_list else 0)
        n_rallies_str = str(int(n_rallies)) if n_rallies is not None else "—"

        total_play_raw = ps.get("total_play_s")
        active_str = (_topdown_fmt_duration_s(total_play_raw)
                      if total_play_raw is not None else "—")

        n_serves = ps.get("n_serves", n_rallies)
        serves_kpi_str = str(int(n_serves)) if n_serves is not None else "—"
        serves_by_side = ps.get("serves_by_side")
        if isinstance(serves_by_side, dict) and serves_by_side:
            side_parts = [f"Equipo {k}: {v}" for k, v in sorted(serves_by_side.items())]
            serves_str = " · ".join(side_parts)
        elif n_serves is not None:
            serves_str = str(int(n_serves))
        else:
            serves_str = "—"

        avg_r = ps.get("avg_rally_s")
        max_r = ps.get("longest_rally_s")
        if avg_r is not None and max_r is not None and (n_rallies or 0) > 0:
            rally_dur_str = f"{float(avg_r):.1f}s prom. · {float(max_r):.1f}s máx."
        else:
            rally_dur_str = "—"

        ball_cnt = metrics.get("ball_detections_oncourt")
        ball_rate = metrics.get("ball_detection_rate")
        if ball_cnt is not None and ball_rate is not None:
            try:
                ball_str = f"{int(ball_cnt):,} cuadros ({float(ball_rate) * 100:.0f}%)"
            except (TypeError, ValueError):
                ball_str = str(ball_cnt)
        elif ball_cnt is not None:
            ball_str = f"{int(ball_cnt):,} cuadros"
        else:
            ball_str = f"{len(ball or ())} puntos"

        detector_str = str(metrics.get("ball_detector") or "—")
        pose_str = str(_format_topdown_pose_label(metrics))
        motor_str = f"{detector_str} · {pose_str}"

        kv_rows = [
            ("Saques por equipo", serves_str),
            ("Duración de rally", rally_dur_str),
            ("Balón visible", ball_str),
            ("Trayectorias activas", f"{n_tracks_str} pistas"),
            ("Modelos", motor_str),
        ]

        m_top = q_bot + card_gap
        tile_gap = int(round((8 if compact else 10) * ui))
        tile_h = int(round((46 if compact else 60) * ui))
        kv_step = int(round((23 if compact else 30) * ui))
        half_badge_h = int(round(30 * ui)) if is_half_badge else 0
        m_h = (int(round((36 if compact else 42) * ui)) + 2 * tile_h + tile_gap
               + int(round((12 if compact else 14) * ui)) + len(kv_rows) * kv_step
               + half_badge_h + int(round((10 if compact else 14) * ui)))
        m_bot = m_top + m_h

        _topdown_rounded_rect(img, (sx0, m_top), (sx1, m_bot),
                              radius=card_rad, fill_bgr=BG_CARD,
                              border_bgr=BORDER_CARD, border_thickness=1)
        txt.add("RESUMEN DEL PARTIDO", sx0 + card_pad,
                m_top + int(round(14 * ui)), int(round(11 * ui)),
                TXT_MUTED, bold=True)

        inner_w = sidebar_w - 2 * card_pad
        tile_w = (inner_w - tile_gap) // 2
        kpis = [
            ("DURACIÓN", dur_str),
            ("RALLIES", n_rallies_str),
            ("TIEMPO EN JUEGO", active_str),
            ("SAQUES", serves_kpi_str),
        ]
        ty0 = m_top + int(round((34 if compact else 38) * ui))
        for idx_k, (klbl, kval) in enumerate(kpis):
            col_k = idx_k % 2
            row_k = idx_k // 2
            tx1 = sx0 + card_pad + col_k * (tile_w + tile_gap)
            ty1 = ty0 + row_k * (tile_h + tile_gap)
            _topdown_rounded_rect(img, (tx1, ty1), (tx1 + tile_w, ty1 + tile_h),
                                  radius=int(round(8 * ui)), fill_bgr=BG_TILE,
                                  border_bgr=DIVIDER, border_thickness=1)
            txt.add(klbl, tx1 + int(round(12 * ui)), ty1 + int(round(7 * ui)),
                    int(round(9.8 * ui)), TXT_MUTED, bold=True)
            val_fit = txt.fit_text(kval, tile_w - int(round(20 * ui)),
                                   int(round((17 if compact else 19.5) * ui)), bold=True)
            txt.add(val_fit, tx1 + int(round(12 * ui)),
                    ty1 + int(round((23 if compact else 27) * ui)),
                    int(round((17 if compact else 19.5) * ui)), TXT_PRIMARY, bold=True)

        ky = ty0 + 2 * tile_h + tile_gap + int(round(12 * ui))
        kv_lbl_sz = int(round(12 * ui))
        kv_val_sz = int(round(12 * ui))
        for idx_r, (klbl, kval) in enumerate(kv_rows):
            if idx_r > 0:
                cv2.line(img, (sx0 + card_pad, ky - int(round(6 * ui))),
                         (sx1 - card_pad, ky - int(round(6 * ui))),
                         DIVIDER, 1, cv2.LINE_AA)
            txt.add(klbl, sx0 + card_pad, ky, kv_lbl_sz, TXT_SECOND, bold=False)
            lw, _ = txt.measure(klbl, kv_lbl_sz, bold=False)
            avail_v = inner_w - lw - int(round(12 * ui))
            vfit = txt.fit_text(kval, avail_v, kv_val_sz, bold=True)
            txt.add(vfit, sx1 - card_pad, ky, kv_val_sz, TXT_PRIMARY,
                    bold=True, align="right")
            ky += kv_step

        if is_half_badge:
            hb_y1 = ky + int(round(2 * ui))
            hb_y2 = hb_y1 + int(round(24 * ui))
            _topdown_rounded_rect(img, (sx0 + card_pad, hb_y1),
                                  (sx1 - card_pad, hb_y2),
                                  radius=int(round(7 * ui)),
                                  fill_bgr=(44, 38, 22),
                                  border_bgr=ACCENT_A, border_thickness=1)
            txt.add("MODO: MEDIA CANCHA", (sx0 + sx1) * 0.5, (hb_y1 + hb_y2) * 0.5,
                    int(round(11.5 * ui)), ACCENT_A, bold=True,
                    align="center", valign="middle")

        # --- Card 3 (cancha completa): Ocupación por zona FIVB (Delanteras vs Zagueras) ---
        has_serve_legend = bool(rallies_list) or bool(serve_pts)
        leg_rows_n = (2 if not is_half else 1) + 2 + (1 if has_serve_legend else 0)
        leg_row_h = int(round((26 if compact else 35) * ui))
        leg_needed_h = int(round((44 if compact else 48) * ui)) + leg_rows_n * leg_row_h + int(round(14 * ui))

        spare_h = sidebar_bottom_target - (m_bot + card_gap) - (leg_needed_h + card_gap)
        next_top = m_bot + card_gap
        if not compact and spare_h >= int(round(220 * ui)):
            t_top = next_top
            t_bot = sidebar_bottom_target - leg_needed_h - card_gap
            _topdown_rounded_rect(img, (sx0, t_top), (sx1, t_bot),
                                  radius=card_rad, fill_bgr=BG_CARD,
                                  border_bgr=BORDER_CARD, border_thickness=1)
            txt.add("OCUPACIÓN POR ZONA FIVB (% DEL TIEMPO)", sx0 + card_pad,
                    t_top + int(round(14 * ui)), int(round(10.8 * ui)),
                    TXT_MUTED, bold=True)

            side_blocks = [("EQUIPO A (ARRIBA)", "A", total_a, ACCENT_A)]
            if not is_half:
                side_blocks.append(("EQUIPO B (ABAJO)", "B", total_b, ACCENT_B))

            avail_t = (t_bot - t_top) - int(round(46 * ui))
            block_h = avail_t // max(len(side_blocks), 1)
            by_cur = t_top + int(round(40 * ui))
            col_w = (inner_w - int(round(16 * ui))) // 2
            for b_i, (s_title, prefix, s_tot, s_col) in enumerate(side_blocks):
                if b_i > 0:
                    cv2.line(img, (sx0 + card_pad, by_cur - int(round(8 * ui))),
                             (sx1 - card_pad, by_cur - int(round(8 * ui))),
                             DIVIDER, 1, cv2.LINE_AA)
                front_cnt = sum(zone_counts.get(f"{prefix}{z}", 0) for z in (4, 3, 2))
                if s_tot > 0:
                    fp = int(round(100.0 * front_cnt / s_tot))
                    bp = 100 - fp
                    split_str = f"Red {fp}%  ·  Fondo {bp}%"
                else:
                    split_str = "Sin muestras"
                txt.add(s_title, sx0 + card_pad, by_cur,
                        int(round(11.8 * ui)), s_col, bold=True)
                txt.add(split_str, sx1 - card_pad, by_cur,
                        int(round(11.2 * ui)), TXT_SECOND, bold=False, align="right")

                # Encabezados claros de columnas: Delanteras (Red) | Zagueras (Fondo)
                sub_y_z = by_cur + int(round(20 * ui))
                txt.add("DELANTERAS (RED)", sx0 + card_pad, sub_y_z,
                        int(round(9.2 * ui)), TXT_MUTED, bold=True)
                txt.add("ZAGUERAS (FONDO)", sx0 + card_pad + col_w + int(round(16 * ui)),
                        sub_y_z, int(round(9.2 * ui)), TXT_MUTED, bold=True)

                z_order = [f"{prefix}{z}" for z in (4, 3, 2, 5, 6, 1)]
                max_zc = max([zone_counts.get(z, 0) for z in z_order] + [1])
                grid_y = sub_y_z + int(round(16 * ui))
                row_sp = max(int(round(20 * ui)),
                             (block_h - int(round(44 * ui))) // 3)
                for zi, zkey in enumerate(z_order):
                    zc = zone_counts.get(zkey, 0)
                    zpct = int(round(100.0 * zc / s_tot)) if s_tot > 0 else 0
                    c_col = zi // 3
                    c_row = zi % 3
                    zx = sx0 + card_pad + c_col * (col_w + int(round(16 * ui)))
                    zy = grid_y + c_row * row_sp
                    txt.add(zkey, zx, zy, int(round(11.5 * ui)), TXT_PRIMARY, bold=True)
                    pct_lbl = f"{zpct}%" if s_tot > 0 else "—"
                    txt.add(pct_lbl, zx + col_w, zy, int(round(11 * ui)),
                            TXT_MUTED if zc == 0 else TXT_PRIMARY, bold=True,
                            align="right")
                    bx_bar1 = zx + int(round(28 * ui))
                    bx_bar2 = zx + col_w - int(round(36 * ui))
                    if bx_bar2 > bx_bar1 + 8:
                        bar_y = zy + int(round(5 * ui))
                        bar_bh = int(round(6 * ui))
                        _topdown_rounded_rect(img, (bx_bar1, bar_y),
                                              (bx_bar2, bar_y + bar_bh),
                                              radius=3, fill_bgr=BAR_TRACK)
                        fw = int(round((bx_bar2 - bx_bar1) * (zc / max_zc)))
                        if fw > 0:
                            _topdown_rounded_rect(
                                img, (bx_bar1, bar_y),
                                (bx_bar1 + max(4, fw), bar_y + bar_bh),
                                radius=3, fill_bgr=s_col)
                by_cur += block_h
            next_top = t_bot + card_gap

        # --- Card final: Cómo leer este mapa (Leyenda clara para coach) ---
        leg_top = next_top
        leg_bot = max(leg_top + leg_needed_h, sidebar_bottom_target)
        if leg_bot + outer_b > img.shape[0]:
            extra = (leg_bot + outer_b) - img.shape[0]
            pad_arr = np.full((extra, img.shape[1], 3), BG_CANVAS, dtype=np.uint8)
            img = np.vstack([img, pad_arr])

        _topdown_rounded_rect(img, (sx0, leg_top), (sx1, leg_bot),
                              radius=card_rad, fill_bgr=BG_CARD,
                              border_bgr=BORDER_CARD, border_thickness=1)
        txt.add("CÓMO LEER ESTE MAPA", sx0 + card_pad, leg_top + int(round(14 * ui)),
                int(round(11 * ui)), TXT_MUTED, bold=True)

        leg_avail = max(leg_rows_n * leg_row_h,
                        (leg_bot - leg_top) - int(round(46 * ui)))
        leg_step = min(int(round(40 * ui)), max(leg_row_h, leg_avail // max(leg_rows_n, 1)))
        leg_content_h = (leg_rows_n - 1) * leg_step
        ly = leg_top + int(round(38 * ui)) + max(
            int(round(10 * ui)),
            ((leg_bot - leg_top) - int(round(50 * ui)) - leg_content_h) // 2,
        )
        icon_x = sx0 + card_pad
        sw_w = int(round(44 * ui))
        sw_h = int(round(10 * ui))
        lbl_x = icon_x + sw_w + int(round(14 * ui))
        leg_sz = int(round(12 * ui))
        leg_max_w = (sx1 - card_pad) - lbl_x

        # Equipo A heatmap
        _topdown_draw_gradient_bar(img, icon_x, ly - sw_h // 2,
                                   icon_x + sw_w, ly + sw_h // 2,
                                   _TOPDOWN_LUT_SIDE_A, border_bgr=BORDER_CARD)
        lbl_a = ("Equipo A (arriba): más brillo = más tiempo"
                 if not is_half else "Jugadoras: más brillo = más tiempo")
        txt.add(txt.fit_text(lbl_a, leg_max_w, leg_sz),
                lbl_x, ly, leg_sz, TXT_PRIMARY, valign="middle")
        ly += leg_step

        # Equipo B heatmap (solo cancha completa)
        if not is_half:
            _topdown_draw_gradient_bar(img, icon_x, ly - sw_h // 2,
                                       icon_x + sw_w, ly + sw_h // 2,
                                       _TOPDOWN_LUT_SIDE_B, border_bgr=BORDER_CARD)
            lbl_b = "Equipo B (abajo): más brillo = más tiempo"
            txt.add(txt.fit_text(lbl_b, leg_max_w, leg_sz),
                    lbl_x, ly, leg_sz, TXT_PRIMARY, valign="middle")
            ly += leg_step

        # Ficha de jugadora
        ic_cx = icon_x + sw_w // 2
        ic_r = max(8, int(round(10 * ui)))
        cv2.circle(img, (ic_cx, ly), ic_r + 1, COL_DARK_CORE, -1, cv2.LINE_AA)
        cv2.circle(img, (ic_cx, ly), ic_r, (24, 19, 15), -1, cv2.LINE_AA)
        cv2.circle(img, (ic_cx, ly), ic_r, ACCENT_A, 2, cv2.LINE_AA)
        txt.add("T1", ic_cx, ly, int(round(8.5 * ui)), TXT_PRIMARY,
                bold=True, align="center", valign="middle")
        txt.add(txt.fit_text("Posición promedio de jugadora (dorsal o ID)", leg_max_w, leg_sz),
                lbl_x, ly, leg_sz, TXT_PRIMARY, valign="middle")
        ly += leg_step

        # Zona de mayor actividad del balón (contorno dorado limpio)
        cv2.ellipse(img, (ic_cx, ly), (int(round(14 * ui)), int(round(7 * ui))),
                    0, 0, 360, COL_DARK_CORE, 4, cv2.LINE_AA)
        cv2.ellipse(img, (ic_cx, ly), (int(round(14 * ui)), int(round(7 * ui))),
                    0, 0, 360, COL_BALL_CONTOUR, 2, cv2.LINE_AA)
        txt.add(txt.fit_text("Zona con mayor actividad del balón", leg_max_w, leg_sz),
                lbl_x, ly, leg_sz, TXT_PRIMARY, valign="middle")
        ly += leg_step

        # Saque (cuando existen rallies)
        if has_serve_legend:
            _topdown_draw_serve_diamond(img, ic_cx, ly, max(6, int(round(8.0 * ui))),
                                        COL_SERVE, COL_DARK_CORE)
            txt.add(txt.fit_text("Punto de origen de saque", leg_max_w, leg_sz),
                    lbl_x, ly, leg_sz, TXT_PRIMARY, valign="middle")

    else:
        # ── Leyenda compacta debajo de la cancha (metrics=None) ───────────
        leg_y1 = fz_y1 + compact_legend_gap
        leg_y2 = leg_y1 + compact_legend_h
        _topdown_rounded_rect(img, (fz_x0, leg_y1), (fz_x1, leg_y2),
                              radius=int(round(10 * ui)), fill_bgr=BG_CARD,
                              border_bgr=BORDER_CARD, border_thickness=1)

        items = [("A", "Equipo A (arriba)" if not is_half else "Jugadoras")]
        if not is_half:
            items.append(("B", "Equipo B (abajo)"))
        items.append(("anchor", "Jugadora (T#)"))
        items.append(("ball", "Zona balón"))

        cy_leg = (leg_y1 + leg_y2) // 2
        slot_w = fz_W / len(items)
        sw_w = int(round(32 * ui))
        sw_h = int(round(9 * ui))
        leg_sz = int(round(12 * ui))
        for idx_i, (kind, lbl) in enumerate(items):
            slot_cx = fz_x0 + int(round((idx_i + 0.5) * slot_w))
            tw, _ = txt.measure(lbl, leg_sz)
            item_w = sw_w + int(round(10 * ui)) + tw
            ix = slot_cx - item_w // 2
            if kind == "A":
                _topdown_draw_gradient_bar(img, ix, cy_leg - sw_h // 2,
                                           ix + sw_w, cy_leg + sw_h // 2,
                                           _TOPDOWN_LUT_SIDE_A, border_bgr=BORDER_CARD)
            elif kind == "B":
                _topdown_draw_gradient_bar(img, ix, cy_leg - sw_h // 2,
                                           ix + sw_w, cy_leg + sw_h // 2,
                                           _TOPDOWN_LUT_SIDE_B, border_bgr=BORDER_CARD)
            elif kind == "anchor":
                acx = ix + sw_w // 2
                ar = max(8, int(round(9.5 * ui)))
                cv2.circle(img, (acx, cy_leg), ar + 1, COL_DARK_CORE, -1, cv2.LINE_AA)
                cv2.circle(img, (acx, cy_leg), ar, (24, 19, 15), -1, cv2.LINE_AA)
                cv2.circle(img, (acx, cy_leg), ar, ACCENT_A, 2, cv2.LINE_AA)
                txt.add("T1", acx, cy_leg, int(round(8 * ui)), TXT_PRIMARY,
                        bold=True, align="center", valign="middle")
            else:
                bcx = ix + sw_w // 2
                cv2.ellipse(img, (bcx, cy_leg), (int(round(12 * ui)), int(round(6.5 * ui))),
                            0, 0, 360, COL_DARK_CORE, 3, cv2.LINE_AA)
                cv2.ellipse(img, (bcx, cy_leg), (int(round(12 * ui)), int(round(6.5 * ui))),
                            0, 0, 360, COL_BALL_CONTOUR, 2, cv2.LINE_AA)
            txt.add(lbl, ix + sw_w + int(round(10 * ui)), cy_leg,
                    leg_sz, TXT_PRIMARY, valign="middle")

    # Renderizado final de toda la tipografía en una sola pasada
    txt.flush(img)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])


def _draw_hud_box(frame, lines, x0=12, y0=12, font_scale=0.6, alpha=0.68):
    """Dibuja un recuadro HUD oscuro semitransparente detrás del texto para
    garantizar legibilidad sobre vigas, ventanas o fondo claro."""
    if not lines:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    pad = max(10, int(round(14 * font_scale)))
    line_gap = max(6, int(round(9 * font_scale)))

    measured = []
    max_w = 0
    total_h = 0
    for text, color, scale_mul, thick in lines:
        sc = font_scale * scale_mul
        (tw, th), baseline = cv2.getTextSize(text, font, sc, thick)
        measured.append((text, color, sc, thick, th, baseline))
        if tw > max_w:
            max_w = tw
        total_h += th + baseline + line_gap

    Hf, Wf = frame.shape[:2]
    x1 = max(0, x0)
    y1 = max(0, y0)
    x2 = min(Wf - 1, x1 + max_w + pad * 2)
    y2 = min(Hf - 1, y1 + total_h + pad * 2 - line_gap)
    if x2 > x1 and y2 > y1:
        roi = frame[y1:y2, x1:x2]
        backdrop = np.full_like(roi, (16, 16, 20))
        cv2.addWeighted(backdrop, alpha, roi, 1.0 - alpha, 0, dst=roi)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 84, 96), 1, cv2.LINE_AA)

    cy = y1 + pad
    for text, color, sc, thick, th, baseline in measured:
        cy += th
        cv2.putText(frame, text, (x1 + pad, cy), font, sc, color, thick,
                    cv2.LINE_AA)
        cy += baseline + line_gap


def save_diagnostic_frame(video_path, cal, rejected_counts, path, H, ppm,
                          roi_poly=None, filtered_tracks=None,
                          ball_detections=None, calibrated=True,
                          cached_frame=None):
    cap = None
    try:
        if cached_frame is not None:
            frame = cached_frame.copy()
        else:
            cap = cv2.VideoCapture(video_path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
            ok, frame = cap.read()
            if not ok:
                return
        Hf, Wf = frame.shape[:2]
        corners = cal.get("pixel_corners", []) if cal else []
        if corners:
            if not (calibrated and H is not None and cal.get("court_size_m")):
                pts = np.array(corners, dtype=np.int32)
                cv2.polylines(frame, [pts], True, (60, 220, 230), 2, cv2.LINE_AA)
            for x, y in corners:
                cv2.circle(frame, (int(x), int(y)), 6, (60, 220, 230), -1,
                           cv2.LINE_AA)
        # Comprueba el trazado de la H que se usó al proyectar los pies en este cuadro.
        if calibrated and H is not None and cal and cal.get("court_size_m"):
            length = cal["court_size_m"][1]
            inv = np.linalg.inv(np.asarray(H, dtype=np.float64))
            lines = court_constants.court_template_lines(length, cal.get("net_y"))
            for a, b, tag in lines:
                seg = np.asarray([[a, b]], np.float64) * ppm
                xy = cv2.perspectiveTransform(seg, inv)[0]
                if not np.isfinite(xy).all() or np.max(np.abs(xy)) > 1e7:
                    continue
                endpoints = np.rint(xy).astype(np.int32)
                color = (0, 255, 155) if tag == "interior" else (60, 220, 230)
                cv2.line(frame, tuple(endpoints[0]), tuple(endpoints[1]), color, 2, cv2.LINE_AA)
        # ROI de zona de juego (verde): todo punto de pie fuera de aquí se descarta.
        if roi_poly is not None:
            cv2.polylines(frame, [roi_poly.reshape(-1, 1, 2)], True,
                          (90, 156, 122), 2, cv2.LINE_AA)
        hor = cal.get("court_horizon_y") if cal else None
        if hor is not None:
            cv2.line(frame, (0, int(hor)), (Wf, int(hor)),
                     (60, 156, 220), 1, cv2.LINE_AA)
        elif calibrated and H is not None:
            vline = court_constants.vanishing_line_y(H, Wf)
            if vline is not None and (0.0 <= vline[0] <= Hf or 0.0 <= vline[1] <= Hf):
                cv2.line(
                    frame,
                    (0, int(round(vline[0]))),
                    (Wf, int(round(vline[1]))),
                    (60, 156, 220), 1, cv2.LINE_AA,
                )

        # En modo sin calibración: dibujar trayectoria de balón detectada y
        # puntos de pie de los tracks limpios + guía del borde inferior FG (96%).
        if not calibrated:
            fg_y = int(round(0.96 * Hf))
            cv2.line(frame, (0, fg_y), (Wf, fg_y), (70, 90, 210), 1, cv2.LINE_AA)

            if ball_detections:
                real_balls = sorted(
                    (b for b in ball_detections
                     if not b.get("is_interpolated", False)
                     and b.get("img_x") is not None and b.get("img_y") is not None),
                    key=lambda b: b["frame"],
                )
                prev_b = None
                for b in real_balls:
                    pt = (int(round(b["img_x"])), int(round(b["img_y"])))
                    if prev_b is not None and (b["frame"] - prev_b[0]) <= 6:
                        cv2.line(frame, prev_b[1], pt, (0, 220, 255), 1, cv2.LINE_AA)
                    cv2.circle(frame, pt, 2, (0, 240, 255), -1, cv2.LINE_AA)
                    prev_b = (b["frame"], pt)

            if filtered_tracks:
                overlay = frame.copy()
                palette = [(80, 190, 255), (100, 230, 140), (240, 160, 80),
                           (220, 110, 230), (90, 140, 255), (180, 230, 90)]
                for idx_t, (tid, samples) in enumerate(filtered_tracks.items()):
                    color = palette[idx_t % len(palette)]
                    foot_pts = [
                        ((s["bbox"][0] + s["bbox"][2]) / 2.0, s["bbox"][3])
                        for s in samples if s.get("bbox")
                    ]
                    if not foot_pts:
                        continue
                    step = max(1, len(foot_pts) // 80)
                    for fx, fy in foot_pts[::step]:
                        cv2.circle(overlay, (int(round(fx)), int(round(fy))),
                                   3, color, -1, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)
                for idx_t, (tid, samples) in enumerate(filtered_tracks.items()):
                    color = palette[idx_t % len(palette)]
                    foot_pts = [
                        ((s["bbox"][0] + s["bbox"][2]) / 2.0, s["bbox"][3])
                        for s in samples if s.get("bbox")
                    ]
                    if not foot_pts:
                        continue
                    mx = int(round(float(np.mean([p[0] for p in foot_pts]))))
                    my = int(round(float(np.mean([p[1] for p in foot_pts]))))
                    cv2.circle(frame, (mx, my), 5, color, -1, cv2.LINE_AA)
                    cv2.putText(frame, f"#{tid}", (mx + 6, my - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245),
                                1, cv2.LINE_AA)

        mode_tag = "CALIBRADO" if calibrated else "SIN CALIBRACION"
        hud_lines = [
            (f"DIAGNOSTICO CLARA [{mode_tag}]", (240, 236, 224), 1.15, 2),
        ]
        if filtered_tracks is not None or ball_detections is not None:
            n_tr = len(filtered_tracks) if filtered_tracks is not None else 0
            n_b = len(ball_detections) if ball_detections is not None else 0
            hud_lines.append((f"Tracks limpios: {n_tr} | Balones: {n_b}",
                              (170, 235, 195), 0.9, 1))
        if calibrated and H is not None and cal and cal.get("court_size_m"):
            hud_lines.append(("Perimetro proyectado", (60, 220, 230), .85, 2))
            hud_lines.append(("Lineas interiores", (0, 255, 155), .85, 2))
        if rejected_counts is not None:
            hud_lines.append((f"Rechazos: {sum(rejected_counts.values())}",
                              (240, 236, 224), 0.9, 1))
        for reason, count in sorted((rejected_counts or {}).items(), key=lambda kv: -kv[1]):
            hud_lines.append((f"  {reason}: {count}", (100, 210, 255), 0.82, 1))

        base_scale = max(0.55, min(0.95, Hf / 1350.0))
        _draw_hud_box(frame, hud_lines, x0=12, y0=12, font_scale=base_scale)
        cv2.imwrite(str(path), frame)
    finally:
        if cap is not None:
            cap.release()


def save_pose_sample(video_path, filtered_tracks, path):
    """Render frame with skeletons of detected players."""
    try:
        from pose_utils import draw_pose
    except ImportError:
        return

    frame_counts = Counter(
        s["frame"]
        for samples in filtered_tracks.values()
        for s in samples
        if s.get("pose") and s["pose"].get("kp") is not None and len(s["pose"]["kp"]) > 0
    )
    if not frame_counts:
        return
    best_frame_idx, _ = frame_counts.most_common(1)[0]

    cap = cv2.VideoCapture(video_path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, best_frame_idx)
        ok, frame = cap.read()
        if not ok:
            return

        for tid, samples in filtered_tracks.items():
            for s in samples:
                if (s["frame"] == best_frame_idx
                        and s.get("pose") and s["pose"].get("kp") is not None and len(s["pose"]["kp"]) > 0):
                    bb = s.get("bbox")
                    bbox_h = (float(bb[3]) - float(bb[1])) if bb else None
                    try:
                        draw_pose(frame, s["pose"]["kp"], s["pose"]["sc"],
                                  min_score=0.40, bbox_h=bbox_h)
                    except TypeError:
                        draw_pose(frame, s["pose"]["kp"], s["pose"]["sc"])

        Hf = frame.shape[0]
        base_scale = max(0.55, min(0.90, Hf / 1400.0))
        _draw_hud_box(
            frame,
            [(f"CLARA pose sample - frame {best_frame_idx}",
              (240, 236, 224), 1.05, 2)],
            x0=12, y0=12, font_scale=base_scale,
        )
        cv2.imwrite(str(path), frame)
    finally:
        cap.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="CLARA v0.8 — multimodal scouting")
    p.add_argument("video", nargs="?",
                   help="Video de entrada (.mp4). Omitible solo con --device-check.")
    p.add_argument("--no-preprocess", action="store_true",
                   help="salta la aduana de video (tonemap HDR→SDR y escalado "
                        ">4K). Úsalo solo si el video YA está corregido.")
    p.add_argument("--calibration", default=None,
                   help="cal.json manual (de MIRA). Opcional si se usa "
                        "--court-model.")
    p.add_argument("--calibrate", action="store_true",
                   help="Abre MIRA (calibrador manual integrado) sobre el video "
                        "ANTES de analizar: marcas 4+ puntos, verificas en vivo, "
                        "y CLARA sigue con esa cal — todo en un solo terminal. "
                        "El cal.json se escribe en --calibration (si se dio) o en "
                        "<out>/cal_mira.json.")
    p.add_argument("--calibrate-only", action="store_true",
                   help="Como --calibrate pero termina al guardar el cal.json "
                        "(no corre el análisis).")
    p.add_argument("--calibrate-frame", type=int, default=None,
                   help="Frame a usar en MIRA (default: el del medio del video).")
    p.add_argument("--ui", action="store_true",
                   help="Calibra con la MIRA WEB (Next.js en CLARA/mira): CLARA "
                        "lanza el server, abre el navegador, auto-carga el frame "
                        "y recibe el cal.json por el puente — todo en un comando. "
                        "Requiere Node. Sin --ui, --calibrate usa la UI OpenCV.")
    p.add_argument("--court-model", default=None,
                   help="Modelo YOLO-pose de cancha para auto-calibracion. "
                        "Si se da, CLARA calibra sola; si falla, cae a "
                        "--calibration.")
    p.add_argument("--court-seg-model", default=None,
                   help="Modelo YOLO-seg de cancha (court/weights/best.pt de "
                        "volleyball_analytics) para auto-calibracion por "
                        "segmentacion SIN entrenar. Se usa como fallback si "
                        "--court-model no se da o falla; mismo cal.json.")
    p.add_argument("--court-sam", default=None,
                   help="Pesos SAM3 (sam3.pt, gateado de facebook/sam3) para "
                        "auto-calibracion por SEGMENTACION DEL PISO con SAM3. El "
                        "metodo mas robusto en gimnasios multiuso/oblicuos donde "
                        "los demas fallan. Lento en CPU (~3-4 min/frame). Mismo "
                        "cal.json. Se usa como fallback final de la cadena.")
    p.add_argument("--vit", action="store_true",
                   help="Extraer apariencia por jugadora para cosido, continuidad y asignación de equipo.")
    p.add_argument("--vit-model", default=RADIO_MODEL,
                   help=f"Modelo de apariencia con --vit. Predeterminado {RADIO_MODEL}. "
                        "Alternativas explícitas: google/siglip-base-patch16-224 y facebook/dinov2-small.")
    p.add_argument("--device", default="auto",
                   help="El reparto GPU integrada + CPU es OBLIGATORIO y NO se "
                        "elige: la iGPU corre la inferencia y la CPU el resto. "
                        "Pedir SOLO CPU (--device cpu, o --no-gpu) ABORTA con "
                        "error. Cualquier otro valor = el mismo reparto iGPU+CPU.")
    p.add_argument("--no-gpu", action="store_true",
                   help="(NO permitido) Intento de correr solo en CPU. CLARA "
                        "aborta con error: el reparto iGPU+CPU es obligatorio.")
    p.add_argument("--device-check", action="store_true",
                   help="Diagnostica el reparto iGPU+CPU (FIJO, no se elige): "
                        "imprime qué dispositivo usará cada motor y, si la iGPU "
                        "no se usa, qué instalar para tu hardware. Luego termina "
                        "(no procesa video).")
    p.add_argument("--out", default="out",
                   help="Directorio de salida (default: out/)")
    p.add_argument("--stride", type=int, default=5,
                   help="Muestrear la analítica 1 de cada N frames (default 5; "
                        "el tracking SIEMPRE procesa todos los frames)")
    p.add_argument("--person-conf", type=float, default=0.4,
                   help="Confianza mínima de detección de jugadoras (default 0.4)")
    player_tracking.add_tracker_args(p)
    p.add_argument("--person-model",
                   default=None,
                   help="Pesos RF-DETR Keypoint (.pth, opcional) o YOLO de jugadoras "
                        "(default: $CLARA_YOLO_MODEL o yolo26m.pt; con --pose yolo: yolo26x-pose.pt)")
    p.add_argument("--ball-conf", type=float, default=0.10,
                   help="Confianza mínima de detección de balón (default 0.10)")
    p.add_argument("--min-track-samples", type=int, default=15,
                   help="Mínimo de samples para que un track sobreviva el "
                        "filtrado (default 15 = histórico). Palanca de régimen "
                        "chico (R3) — bajar solo con A/B; con default la "
                        "run_signature queda idéntica a versiones previas")
    p.add_argument("--ball-detector", choices=["yolo", "vballnet", "rfdetr"], default="yolo",
                   help="Detector de balón: rfdetr (--ball-model .pth), yolo (clase 32 del base, o "
                        "--ball-model) o vballnet (motion-based, requiere "
                        "--vballnet-model)")
    p.add_argument("--ball-model", default=None,
                   help="YOLO de balón (.pt) o RF-DETR de una clase (.pth). Si no existe la "
                        "ruta, CLARA aborta (antes lo saltaba en silencio).")
    p.add_argument("--ball-imgsz", type=int, default=None,
                   help="Resolución imgsz efectiva para --ball-model (default: "
                        "imgsz del modelo o 640).")
    p.add_argument("--ball-class", default=None, dest="ball_classes",
                   help="Mapeo explícito de clase(s) de balón para --ball-model "
                        "(ID numérico o nombre, separado por comas; nunca persona).")
    p.add_argument("--vballnet-model", default=None,
                   help="Modelo VballNet (.onnx) para --ball-detector vballnet")
    p.add_argument("--vballnet-stride", type=int, default=1,
                   help="Submuestreo del buffer de VballNet (1=todos los frames). "
                        "Subir a 2-3 reduce RAM e inferencias en clips largos a "
                        "costa de recall.")
    p.add_argument("--vballnet-pred-step", type=int, choices=[1, 3], default=1,
                   help="Paso de predicción temporal de VballNet (1=ventana por "
                        "frame, 3=avance de 3 frames decodificando slots 3,4,5; "
                        "default 1).")
    p.add_argument("--vballnet-threshold", type=float, default=0.5,
                   help="Umbral del heatmap de VballNet (0-1, default 0.5). "
                        "BAJARLO (p.ej. 0.3) sube recall a costa de precisión — "
                        "el experimento de recall más barato (la trayectoria y "
                        "touch_machine toleran falsos balones aislados). Usa "
                        "ball_threshold_sweep.py para elegirlo con datos. Cambia "
                        "la clave del cache, así que recomputa al variarlo.")
    p.add_argument("--no-vballnet-cache", action="store_true",
                   help="No cachear ni leer la pasada de VballNet "
                        "(siempre recomputa). Por defecto cachea junto al video.")
    p.add_argument("--pose", choices=["none", "yolo", "rfdetr"], default="none",
                   help="Keypoints por jugadora: yolo (single-pass yolo26x-pose COCO-17 en GPU + "
                        "post-procesado CPU, recomendado), rfdetr (opt-in Keypoint Preview, "
                        "--imgsz 576 u 888) o none (solo bounding boxes)")
    p.add_argument("--pose-stride", type=int, default=1,
                   help="Desempaca y guarda keypoints en CPU 1 de cada N muestras procesadas "
                        "(default 1 = todas). Mantiene YOLO tracking y VballNet "
                        "a tasa completa.")
    p.add_argument("--human-review", action="store_true",
                   help="Con --identify, separar tramos dudosos y generar revision.html")
    p.add_argument("--identify", action="store_true",
                   help="Identifica jugadoras post-stitch por número de jersey "
                        "(1-99) con Vertex AI Gemini Helium (paid tier). Cero "
                        "impacto GPU durante el tracking: cosecha recortes de "
                        "torso guiados por pose y resuelve tras stitch_tracks.")
    p.add_argument("--id-model", default="gemini-helium",
                   help="Modelo multimodal Vertex AI para OCR de jersey "
                        "(default: gemini-helium).")
    p.add_argument("--gcp-project", default=None,
                   help="Proyecto GCP para Vertex AI paid tier "
                        "(default: $GOOGLE_CLOUD_PROJECT).")
    p.add_argument("--gcp-location", default="global",
                   help="Ubicación Vertex AI (default: global).")
    p.add_argument("--roster", default=None,
                   help="roster.json opcional {num: nombre} como contexto de "
                        "desambiguación (ej. 18 vs 19 / 10). Sin esto: "
                        "open-set completo 1-99.")
    p.add_argument("--save-ocr-crops", action="store_true",
                   help="Guarda los PNG individuales seleccionados por track en "
                        "<out_dir>/ocr_crops/ para auditoría y src/ocr_review_ui.py.")
    p.add_argument("--id-max-workers", type=int, default=12,
                   help="Workers concurrentes hacia Vertex AI para --identify "
                        "(default: 12; en lucia_pipeline.py pasa --id-max-workers 12 "
                        "explícitamente si quieres igualar este valor).")
    # Flags legados deprecados (ocultos en --help; emiten aviso si se invocan).
    p.add_argument("--id-engine", default=None, help=argparse.SUPPRESS)
    p.add_argument("--id-stride", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--roi-margin", type=float, default=2.0,
                   help="Margen en metros alrededor de la cancha para el ROI "
                        "de imagen (filtra público/banca/equipo lejano). "
                        "Súbelo si recorta jugadoras reales, bájalo si se "
                        "cuela gente del fondo. Verifica en diagnostic.png.")
    p.add_argument("--no-roi", action="store_true",
                   help="Desactiva el filtro ROI de imagen (vuelve al "
                        "comportamiento previo: solo is_in_court).")
    p.add_argument("--track-court", action="store_true",
                   help="Calibración ADAPTABLE: sigue la cancha por flujo óptico "
                        "y actualiza la homografía frame a frame (para cámara en "
                        "movimiento). Arranca de la cal dada y la mantiene al día.")
    p.add_argument("--imgsz", type=int, default=None,
                   help="RF-DETR Keypoint admite 576 (default) u 888. YOLO usa por defecto el "
                        "lado mayor del frame, cap 1280. Subirlo mejora el recall "
                        "de jugadoras LEJANAS/chicas (vista frontal); bajarlo "
                        "acelera en CPU a costa de recall lejano.")
    p.add_argument("--visual-qc", choices=["true", "false"], default=None,
                   help="Resultado del QC VISUAL de la calibración (alguien "
                        "miró el overlay con zoom). Sin flag = null en el "
                        "bloque run: 'nadie miró'. NUNCA se defaultea a true.")
    # --- Categoría / ruleset (3 ejes ortogonales) ---
    p.add_argument("--category", default=None,
                   help="Categoría de categories.yaml (centellas/minis/chispitas/"
                        "verdes/moradas/rosas): fija court_size + players_per_side. "
                        "Precedencia: flags explícitos > --category > default.")
    p.add_argument("--players-per-side", type=int, default=None,
                   help="Jugadoras por lado (ruleset, NO geometría): 2/3/4/6. "
                        "expected_tracks = sides_in_frame × players_per_side. "
                        "Default 6 (override de --category).")
    p.add_argument("--court-size", choices=["auto", "full", "half"], default=None,
                   help="Tamaño de cancha para la AUTO-cal: auto detecta media/"
                        "completa por aspecto; full/half fuerzan. Default auto "
                        "(o el de --category).")
    p.add_argument("--sides-in-frame", type=int, choices=[1, 2], default=None,
                   help="Lados de la red en cuadro: 2=análisis propio (default), "
                        "1=scouting de rival (un solo lado).")
    p.add_argument("--net-side",
                   choices=["auto", "far", "near", "left", "right",
                            "lateral", "esquina"],
                   default="auto",
                   help="MEDIA cancha: extremo donde está la red. auto=línea de "
                        "ataque; far=lejana (y=0); near=cercana (y=court_h). "
                        "CANCHA COMPLETA (modos de MIRA): lateral=cámara en las "
                        "bandas; esquina=cámara en un rincón, cancha en diagonal "
                        "con un fondo fuera de cuadro.")
    p.add_argument("--no-ball-gate", action="store_true",
                   help="Desactiva el filtro de balón en píxeles previo al Kalman, "
                        "incluida la selección de cajas y el rechazo de fondo fijo.")
    p.add_argument("--birdseye", action="store_true",
                   help="Genera un minimapa cenital (birdseye.mp4 + heatmap) "
                        "reusando las court coords ya calibradas. Win visual.")
    p.add_argument("--audio", action="store_true",
                   help="Detecta eventos por audio: silbatos (rallies) + golpes "
                        "al balón (onsets). Inmune a la resolución; requiere "
                        "ffmpeg + panns_inference/librosa. Se adjunta al scouting.")
    p.add_argument("--no-annotate", action="store_true",
                   help="Omite la escritura de annotated.mp4 (ahorra re-codificación "
                        "CPU en partidos completos 60fps).")
    p.add_argument("--no-fg-filter", action="store_true",
                   help="Desactiva el filtro de oclusores en primer plano (espectadores "
                        "frente al tripié / borde inferior / cajas sobredimensionadas).")
    half_grp = p.add_mutually_exclusive_group()
    half_grp.add_argument("--yolo-half", dest="yolo_half", action="store_true",
                          default=None,
                          help="Ejecuta YOLO en FP16 (Tensor Cores) solo cuando corre en CUDA. "
                               "VballNet permanece en FP32.")
    half_grp.add_argument("--no-yolo-half", dest="yolo_half", action="store_false",
                          help="Desactiva FP16 en YOLO (fuerza FP32 incluso en CUDA).")
    trt_grp = p.add_mutually_exclusive_group()
    trt_grp.add_argument("--yolo-trt", dest="yolo_trt", action="store_true",
                         default=None,
                         help="Usa/exporta engine TensorRT FP16 cacheado para YOLO en CUDA "
                              "(cae a PyTorch .pt FP16 si TensorRT no está o falla la exportación).")
    trt_grp.add_argument("--no-yolo-trt", dest="yolo_trt", action="store_false",
                         help="Desactiva TensorRT y fuerza PyTorch (.pt).")
    p.add_argument("--trt-cache-dir", default=None,
                   help="Directorio de caché para engines TensorRT "
                        "(default: $CLARA_TRT_CACHE_DIR o junto a los pesos del modelo).")
    trt_rect_grp = p.add_mutually_exclusive_group()
    trt_rect_grp.add_argument(
        "--yolo-trt-rect", dest="yolo_trt_rect", action="store_true", default=False,
        help="Compila/usa engine TensorRT rectangular (ej. 736x1280 en 1080p 16:9: -42.5%% FLOPs, "
             "misma escala 2/3 por jugadora) con adaptador directo y tracker CPU desacoplado."
    )
    trt_rect_grp.add_argument(
        "--no-yolo-trt-rect", dest="yolo_trt_rect", action="store_false",
        help="Usa forma cuadrada estándar imgsz x imgsz en TensorRT."
    )
    p.add_argument(
        "--yolo-trt-batch", type=int, default=1,
        help="Tamaño de lote estático en GPU [B, 3, H, W] (1–16) para el adaptador directo "
             "CUDA/TensorRT de YOLO26x-pose (rellena el lote final y rebana sin saltar frames)."
    )
    vb_trt_grp = p.add_mutually_exclusive_group()
    vb_trt_grp.add_argument(
        "--vballnet-trt", dest="vballnet_trt", action="store_true", default=False,
        help="Compila/usa engine TensorRT nativo estrictamente FP32 para VBallNet en un "
             "CUDA Stream dedicado (sin contención ORT<->PyTorch, sin pérdida de precisión)."
    )
    vb_trt_grp.add_argument(
        "--no-vballnet-trt", dest="vballnet_trt", action="store_false",
        help="Usa ONNX Runtime estándar para VBallNet."
    )
    p.add_argument(
        "--vballnet-batch", type=int, default=1,
        help="Ventanas deslizantes consecutivas [B, 9, 288, 512] (1–16) evaluadas en un "
             "solo forward de VBallNet (idéntico a pred_step=1, cero frames saltados)."
    )
    p.add_argument("--yolo-group-size", type=int, default=1,
                   help="Agrupa 1–16 cuadros consecutivos de YOLO26-pose. 1 conserva la ruta original. "
                        "Con 4 se solapa la analítica y se usa CUDA Graph si pasa la verificación.")
    p.add_argument("--set-boundaries", default=None,
                   help="Cuadros separados por comas donde cambia el set o los equipos cambian de lado "
                        "(ej. 36000,72000). Complementa la detección automática de cambios de cancha.")
    a = p.parse_args()
    try:
        device_utils.reject_cpu_only("cpu" if a.no_gpu else a.device)
    except device_utils.CpuOnlyForbiddenError as e:
        print(f"\n{e}")
        raise SystemExit(2)
    # Diagnóstico de dispositivo: no necesita video ni calibración. Imprime el
    # reparto iGPU+CPU FIJO (y qué instalar si la iGPU no se usa) y sale.
    if a.device_check:
        raise SystemExit(device_utils.run_doctor())
    if a.video is None:
        p.error("se requiere el argumento 'video' (u omítelo solo con "
                "--device-check)")
    # ADUANA DE VIDEO: HDR→SDR (tonemap) y >4K→4K automáticos ANTES de todo
    # (MIRA, calibración y run reciben el video ya corregido). Sin esto, un
    # HDR del teléfono entra lavado a OpenCV y degrada balón/líneas/dorsales.
    # video_preprocessor vive en la raíz del repo, no en src/.
    if not a.no_preprocess:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from video_preprocessor import prepare_for_clara
        try:
            _prep = prepare_for_clara(a.video)
        except (RuntimeError, FileNotFoundError) as e:
            print(f"[preprocessor] ⚠ aduana de video falló ({e}); sigo con "
                  "el original.", file=sys.stderr)
        else:
            # Comparar como Path: la ruta vuelve normalizada (backslashes) y
            # compararla como str daba "corregido" falso con el mismo archivo.
            if Path(_prep["processed_path"]) != Path(a.video):
                print(f"[preprocessor] Video corregido para el pipeline: "
                      f"{_prep['processed_path']}")
            a.video = str(_prep["processed_path"])
    if (a.calibration is None and a.court_model is None and
            a.court_seg_model is None and a.court_sam is None
            and not (a.calibrate or a.calibrate_only or a.ui)):
        p.error("Se requiere --calibration cal.json, --court-model, "
                "--court-seg-model, --court-sam, "
                "--calibrate (MIRA OpenCV) o --ui (MIRA web)")
    # Resolver los 3 ejes (ruleset/encuadre) con precedencia flag > categoría >
    # default. Falla ruidoso si --category no existe (no caer en 6/12 erróneo).
    try:
        players_per_side, court_size_sel, sides_in_frame, category = \
            court_constants.resolve_axes(
                category=a.category, players_per_side=a.players_per_side,
                court_size=a.court_size, sides_in_frame=a.sides_in_frame)
    except ValueError as e:
        p.error(str(e))
    print(f"[•] Categoría={category or '(default)'} · court_size={court_size_sel} "
          f"· players_per_side={players_per_side} · sides_in_frame={sides_in_frame} "
          f"· expected_tracks={sides_in_frame * players_per_side}")
    # MIRA: calibrador integrado. Abre la UI (web con --ui, OpenCV con
    # --calibrate), produce el cal.json y CLARA sigue con esa cal — un solo
    # terminal.
    if a.ui or a.calibrate or a.calibrate_only:
        import mira
        Path(a.out).mkdir(parents=True, exist_ok=True)
        cal_out = a.calibration or str(Path(a.out) / "cal_mira.json")
        half = (court_size_sel == "half")
        if a.ui:
            produced = mira.run_web_ui(
                a.video, cal_out, half_court=half,
                frame_idx=a.calibrate_frame, net_side=a.net_side)
        else:
            produced = mira.run_calibrator(
                a.video, cal_out, half_court=half,
                frame_idx=a.calibrate_frame, net_side=a.net_side)
        if produced is None:
            raise SystemExit("[MIRA] calibración cancelada — no se analiza.")
        a.calibration = produced
        if a.calibrate_only:
            print(f"[MIRA] listo: {produced} (--calibrate-only: no analizo).")
            raise SystemExit(0)
    try:
        run(a.video, a.calibration, a.out, a.stride,
            a.person_conf, a.ball_conf,
            min_track_samples=a.min_track_samples,
            person_model_path=a.person_model,
            player_tracker=a.player_tracker, reid_model=a.reid_model,
            human_review=a.human_review,
            set_boundaries=a.set_boundaries,
            ball_detector=a.ball_detector,
            ball_model_path=a.ball_model,
            ball_imgsz=a.ball_imgsz,
            ball_classes=a.ball_classes,
            vballnet_model=a.vballnet_model,
            vballnet_stride=a.vballnet_stride,
            vballnet_threshold=a.vballnet_threshold,
            vballnet_cache=not a.no_vballnet_cache,
            vballnet_pred_step=a.vballnet_pred_step,
            pose_mode=a.pose,
            pose_stride=a.pose_stride,
            court_model=a.court_model,
            court_seg_model=a.court_seg_model,
            court_sam=a.court_sam,
            vit=a.vit,
            vit_model=a.vit_model,
            identify=a.identify,
            roster_path=a.roster,
            id_model=a.id_model,
            gcp_project=a.gcp_project,
            gcp_location=a.gcp_location,
            save_ocr_crops=a.save_ocr_crops,
            id_max_workers=a.id_max_workers,
            id_stride=a.id_stride,
            id_engine=a.id_engine,
            roi_margin_m=a.roi_margin,
            use_roi=not a.no_roi,
            track_court=a.track_court,
            person_imgsz=a.imgsz,
            players_per_side=players_per_side,
            sides_in_frame=sides_in_frame,
            court_size=court_size_sel,
            net_side=a.net_side,
            category=category,
            ball_physics_gate=not a.no_ball_gate,
            birdseye=a.birdseye,
            audio=a.audio,
            visual_qc={"true": True, "false": False}.get(a.visual_qc),
            annotate=not a.no_annotate,
            fg_filter=not a.no_fg_filter,
            yolo_half=bool(a.yolo_half or (a.yolo_half is None and a.yolo_trt is True)),
            yolo_group_size=a.yolo_group_size,
            yolo_trt=bool(a.yolo_trt) if a.yolo_trt is not None else False,
            trt_cache_dir=a.trt_cache_dir,
            yolo_trt_rect=bool(a.yolo_trt_rect),
            yolo_trt_batch=int(a.yolo_trt_batch),
            vballnet_trt=bool(a.vballnet_trt),
            vballnet_batch=int(a.vballnet_batch))
    except device_utils.NoAcceleratorError as e:
        print(f"\n{e}")
        raise SystemExit(2)
