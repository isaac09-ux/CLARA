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
  - INTEGRACIÓN: rtmlib (RTMPose) para keypoints de jugadoras
    17 puntos COCO, análisis biomecánico básico
  - Mantiene compatibilidad con clara_balon_v1.pt (YOLO custom)

Selectores de detector de balón:
  --ball-detector yolo       (default — usa YOLO26 base, clase 32, o --ball-model)
  --ball-detector vballnet   (usa modelo VballNet ONNX, requiere --vballnet-model)

Selectores de pose:
  --pose none      (default — solo bounding boxes)
  --pose rtmlib    (RTMPose ONNX en segunda pasada, 17 pts COCO)
  --pose yolo      (YOLO-pose single-pass en la misma pasada CUDA, 17 pts COCO)
"""
import cv2
import numpy as np
import hashlib
import json
import os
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
import court_constants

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
# El balón vuela ENCIMA del plano de cancha. Proyectarlo por la homografía
# del piso lo manda a coordenadas de cancha falsas (un balón aéreo "aterriza"
# fuera de las líneas). Por eso el balón NO se filtra con is_in_court sobre
# court_x/court_y — se filtra en PÍXELES contra el polígono de la cancha
# (pixel_corners de MIRA) estirado hacia arriba para darle aire al balón.
# Estas 3 constantes son las únicas perillas de criterio; se calibran mirando
# los resultados sobre tu propio video.
BALL_HEADROOM_FRAC = 0.30      # aire SOBRE la cancha que cuenta como válido,
                               # fracción del alto del frame. 30% cubre el ápice
                               # de un remate potente (~3 m de altura visto desde
                               # ángulo de TV) sin admitir público en gradas altas.
                               # Un FP de más lo limpia filter_ball_tracks; matar
                               # un balón aéreo real reproduce el bug que arreglamos.
BALL_SIDE_MARGIN_FRAC = 0.03   # margen lateral, fracción del ancho del frame.
                               # Apretado: un balón muy fuera de banda es
                               # del público / otra cancha.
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
    if not isinstance(cal["pixels_per_meter"], (int, float)) or \
            cal["pixels_per_meter"] <= 0:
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
        print(f"[cal] gate geométrico OK — reproyección "
              f"{m['reprojection_error_px']}px{extra}")
    if m.get("interior_warn"):
        if cal.get("half_court", False):
            print("⚠ [cal] alineación de líneas interiores BAJA en MEDIA cancha — "
                  "posible orientación/rotación 90° equivocada. Verifica el QC o "
                  "pasa --net-side {far,near}.")
        else:
            print("⚠ [cal] alineación de líneas interiores BAJA — verifica el QC "
                  "(la cancha proyectada debe pegar con las líneas reales).")
    return m


def refit_homography_from_marks(cal):
    """Re-estima la homografía EN PYTHON (cv2, error geométrico) desde los
    clics reales del usuario, si la cal los trae con su coordenada de cancha
    (marked_points[].court_px — MIRA >= 2026-07-12). Se adopta SOLO si baja
    el RMS de reproyección; si no mejora o faltan datos, la cal queda igual.
    Con 4 puntos el ajuste es exacto en ambos lados (no cambia nada); la
    ganancia real es con 5+ puntos, donde el DLT algebraico de JS reparte el
    error distinto que el refinamiento LM de cv2."""
    marks = cal.get("marked_points") or []
    pares = [(m["pixel"], m["court_px"]) for m in marks
             if isinstance(m, dict) and m.get("pixel") and m.get("court_px")]
    if len(pares) < 5:
        return cal
    src = np.array([p for p, _ in pares], dtype=np.float64)
    dst = np.array([c for _, c in pares], dtype=np.float64)

    def _rms(H):
        proy = cv2.perspectiveTransform(
            src.reshape(-1, 1, 2), np.asarray(H, dtype=np.float64)
        ).reshape(-1, 2)
        return float(np.sqrt(((proy - dst) ** 2).sum(axis=1).mean()))

    try:
        rms_orig = _rms(cal["homography_matrix"])
        H_py, _ = cv2.findHomography(src, dst, 0)   # LSQ + refinamiento LM
        if H_py is None:
            return cal
        rms_py = _rms(H_py)
    except (cv2.error, ValueError, KeyError):
        return cal
    if rms_py < rms_orig:
        cal["homography_matrix_original"] = cal["homography_matrix"]
        cal["homography_matrix"] = H_py.tolist()
        cal["refit"] = {"por": "cv2.findHomography+LM", "n_puntos": len(pares),
                        "rms_antes": round(rms_orig, 2),
                        "rms_despues": round(rms_py, 2)}
        print(f"[cal] H re-ajustada en PYTHON (cv2/LM, {len(pares)} puntos): "
              f"RMS {rms_orig:.2f} → {rms_py:.2f} px de cancha")
    return cal


def project(H, x, y):
    """Proyecta un solo punto usando la homografía H (numpy 3x3).
    Optimizado con aritmética directa para evitar el overhead de cv2 y la
    re-conversión de H a np.array en cada llamada."""
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    # `w != w` cacha NaN (homografía degenerada/NaN) SIN el overhead de np.isfinite
    # en este hot-path. Sin esto, una H con NaN propaga court_x/court_y=NaN en
    # silencio aguas abajo (is_in_court devuelve False para NaN, pero otros usos
    # del coord no lo detectan). abs(w)<1e-9 ya cubría el denominador proyectivo ~0.
    if w != w or abs(w) < 1e-9:
        return (0.0, 0.0)
    return (
        (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w,
        (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w
    )


def project_batch(H, pts):
    """Proyecta múltiples puntos (N, 2) usando la homografía H.
    Vectorizado en OpenCV para máximo rendimiento en lotes."""
    if len(pts) == 0:
        return np.empty((0, 2))
    pts_arr = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts_arr, H).reshape(-1, 2)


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

    def stop(self):
        self.stopped.set()
        self.thread.join()
        self.cap.release()


def _ordered_inference(reader, total_frames, group_size, track, detect_ball, ball_stride):
    """Un hilo por modelo con estado y a lo sumo dos grupos en vuelo.

    El consumidor recibe cuadros en orden. El grupo siguiente se puede inferir
    mientras CPU hace flujo óptico, proyección, pose y analítica del anterior.
    """
    pending = deque()
    with ThreadPoolExecutor(1) as yolo, ThreadPoolExecutor(1) as ball:
        start = 0
        while start < total_frames or pending:
            while start < total_frames and len(pending) < (2 if group_size > 1 else 1):
                t0 = time.perf_counter()
                frames = []
                for i in range(start, min(start + group_size, total_frames)):
                    frame = reader.get()
                    if frame is None:
                        raise RuntimeError(f"Video incompleto: decodificados {i}/{total_frames} frames")
                    frames.append(frame)
                decode_s = time.perf_counter() - t0
                tracked = yolo.submit(track, frames)
                if start == 0 and group_size > 1:
                    # Durante la captura CUDA no se permite otra inferencia en paralelo.
                    tracked.result()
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
                if group_size > 1 and getattr(result, "orig_img", img) is not img:
                    raise RuntimeError("YOLO alteró el orden de los frames")
                yield (first + offset, img, result, future, decode_s / len(images),
                       track_s / len(images), offset == 0)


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
        """Pre-asignación de matrices para evitar picos de Garbage Collector."""
        self.pts_buffer = np.zeros((max_detections, 1, 2), dtype=np.float32)
        self.out_buffer = np.zeros((max_detections, 1, 2), dtype=np.float32)

    def project_fast(self, H, pts):
        """Versión zero-copy de project_batch."""
        n = len(pts)
        if n == 0:
            return np.empty((0, 2), dtype=np.float32)
        if n > len(self.pts_buffer):
            return project_batch(H, pts)
        
        self.pts_buffer[:n, 0, :] = pts
        cv2.perspectiveTransform(self.pts_buffer[:n], H.astype(np.float32), 
                                 dst=self.out_buffer[:n])
        return self.out_buffer[:n].reshape(-1, 2)


def zone_for_court_pos(x_m, y_m, court_w, court_h, half_court=False, margin=0.0,
                       net_y=0.0):
    if (x_m < -margin or x_m > court_w + margin or
        y_m < -margin or y_m > court_h + margin):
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

    if y_m <= court_h / 2:
        side, local_y = "A", y_m
    else:
        side, local_y = "B", court_h - y_m
    # local_y mide desde el fondo (0) hasta la red (court_h/2). La línea de
    # ataque FIVB está a 3 m de la red = 6 m del fondo = court_h/3 (cancha 18 m).
    front = local_y > court_h / 3
    col = "L" if x_m < court_w / 3 else ("M" if x_m < 2 * court_w / 3 else "R")
    if side == "A":
        zmap = {("L", True): 4, ("M", True): 3, ("R", True): 2,
                ("L", False): 5, ("M", False): 6, ("R", False): 1}
    else:
        zmap = {("R", True): 4, ("M", True): 3, ("L", True): 2,
                ("R", False): 5, ("M", False): 6, ("L", False): 1}
    return f"{side}{zmap[(col, front)]}"


def is_in_court(cx, cy, cw, ch, margin=0.5):
    return (cx is not None and cy is not None and
            -margin <= cx <= cw + margin and -margin <= cy <= ch + margin)


def court_roi_polygon(H, court_w, court_h, ppm, margin_m=2.0):
    """Polígono de la zona de juego en PÍXELES DE IMAGEN (no en cancha).

    is_in_court() filtra en coords proyectadas, pero el público detrás de la
    línea de fondo y el equipo del lado lejano (en media cancha) se PROYECTAN
    dentro del rango numérico de la cancha — la homografía extiende el plano
    del piso, así que gente parada en ese plano cae en coords [0..court].
    Por eso is_in_court() no los descarta.

    Este polígono trabaja en el espacio donde esa gente SÍ está separada: la
    imagen. Tomamos las 4 esquinas de la cancha (expandidas margin_m metros
    para no recortar jugadoras que persiguen balones fuera de línea o sacan
    desde atrás del fondo), las llevamos de metros → topdown(px) → imagen con
    H^-1. El margen se expande EN METROS (uniforme en cancha) y luego se
    proyecta, así respeta la perspectiva: cerca de cámara el margen se ve
    grande, lejos se ve chico — que es justo lo que se quiere.

    Devuelve un np.array (4,2) int32 listo para cv2.pointPolygonTest /
    cv2.polylines, o None si H no es invertible.

    Nota media cancha: un margen grande sobre la red (borde court_h) puede
    readmitir al equipo del lado lejano. Verifica el polígono en
    diagnostic.png y baja --roi-margin si se cuela gente del fondo.
    """
    try:
        Hinv = np.linalg.inv(np.array(H, dtype=np.float64))
    except np.linalg.LinAlgError:
        return None
    m = margin_m
    # esquinas de cancha expandidas, en metros
    corners_m = np.array([
        [-m,            -m],
        [court_w + m,   -m],
        [court_w + m,    court_h + m],
        [-m,             court_h + m],
    ], dtype=np.float64)
    # metros -> topdown(px) -> imagen(px)
    topdown = (corners_m * ppm).reshape(-1, 1, 2).astype(np.float32)
    img_pts = cv2.perspectiveTransform(topdown, Hinv.astype(np.float32))
    return img_pts.reshape(-1, 2).astype(np.int32)


def point_in_polygon(px, py, polygon):
    """True si (px,py) cae dentro del polígono (o si no hay polígono).

    UNIFICADO: única prueba punto-en-polígono de CLARA. La usan tanto el ROI
    de jugadoras (court_roi_polygon — trapecio en perspectiva) como el filtro
    del balón (ball_valid_region — bbox recto con headroom). Acepta el polígono
    como np.array (N,2) o lista de (x,y), en float o int. polygon None => sin
    filtro => todo pasa.
    """
    if polygon is None:
        return True
    poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(poly, (float(px), float(py)), False) >= 0


def ball_valid_region(cal, frame_h, frame_w):
    """Polígono (en píxeles) donde un balón es válido: la cancha estirada
    hacia arriba para darle aire al balón aéreo.

    Variante del mismo concepto que court_roi_polygon (el footprint de la
    cancha en la imagen), pero con geometría distinta a propósito:
      - court_roi_polygon proyecta la cancha+margen por la homografía → trapecio
        en perspectiva. Correcto para el PIE de una jugadora (está en el piso).
      - aquí se usa el BOUNDING BOX recto de pixel_corners, expandido mucho
        hacia ARRIBA (headroom) y poco a los lados/abajo. Un bbox recto y no
        las bandas prolongadas porque prolongar las bandas convergentes hasta
        el techo las cruza en el punto de fuga y el polígono se autointersecta.
        El box recto siempre contiene la cancha y no tiene esa patología.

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
    bottom_m = BALL_SIDE_MARGIN_FRAC * frame_h     # tolerancia bajo la red
    headroom = BALL_HEADROOM_FRAC * frame_h        # aire sobre la cancha

    left = min(xs) - side
    right = max(xs) + side
    y_bottom = max(ys) + bottom_m
    y_top = max(0.0, min(ys) - headroom)

    return [
        (left, y_bottom),    # inferior izq (bajo la línea cercana)
        (right, y_bottom),   # inferior der
        (right, y_top),      # superior der (techo)
        (left, y_top),       # superior izq
    ]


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
    inferior, gente cruzando frente al lente) ANTES de correr RTMPose/tracking.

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
# ── Cache de la pasada de VballNet ──────────────────────────────
# La pasada de VballNet (stride 1 sobre todo el video) es la parte lenta.
# Se cachea su salida CRUDA (coords en píxeles) a disco junto al video. En
# re-corridas con el mismo video/modelo/stride se carga del cache y se salta
# la pasada. El cache NO depende de la calibración: la proyección a cancha y
# el filtro de polígono se rehacen al cargar, así que recalibrar o mover
# BALL_HEADROOM_FRAC no lo invalida. Cualquier fallo de cache cae a recomputar.

def _vballnet_cache_key(video_path, model_path, threshold, stride):
    p = Path(video_path)
    try:
        st = p.stat()
        sig = {"video": p.name, "size": st.st_size, "mtime": int(st.st_mtime)}
    except OSError:
        sig = {"video": p.name, "size": -1, "mtime": -1}
    sig["model"] = Path(model_path).name
    sig["threshold"] = round(float(threshold), 4)
    sig["stride"] = int(stride)
    return sig


def _load_vballnet_cache(video_path, model_path, threshold, stride, cache_path=None):
    if cache_path is None:
        cache_path = Path(video_path).with_suffix(".vballnet_cache.json")
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return None
    key = _vballnet_cache_key(video_path, model_path, threshold, stride)
    try:
        with open(cache_path) as f:
            cached = json.load(f)
        if cached.get("key") == key:
            return cached["detections"]
    except Exception as e:
        print(f"⚠ [vballnet-cache] Error leyendo cache ({cache_path}): {e}")
    return None


def _save_vballnet_cache(video_path, model_path, threshold, stride, raw,
                         cache_path=None):
    if cache_path is None:
        cache_path = Path(video_path).with_suffix(".vballnet_cache.json")
    cache_path = Path(cache_path)
    key = _vballnet_cache_key(video_path, model_path, threshold, stride)
    try:
        tmp = cache_path.with_name(cache_path.name + ".tmp")
        with open(tmp, "w") as f:
            json.dump({"key": key, "detections": raw}, f)
        tmp.replace(cache_path)
        return True
    except Exception as e:
        print(f"⚠ [vballnet-cache] Error guardando cache ({cache_path}): {e}")
        return False


def _vballnet_detect_cached(video_path, model_path, threshold, stride, verbose,
                            use_cache=True, cache_path=None, device=None):
    """detect_balls envuelto en cache de disco. Devuelve la lista cruda de
    detecciones (frame, x, y, radius, confidence)."""
    from ball_vballnet import detect_balls

    if use_cache:
        dets = _load_vballnet_cache(video_path, model_path, threshold, stride,
                                    cache_path=cache_path)
        if dets is not None:
            print(f"[VballNet] cache HIT: {len(dets)} detecciones — "
                  "saltando la pasada")
            return dets

    raw = detect_balls(video_path, model_path,
                       threshold=threshold, stride=stride, verbose=verbose,
                       device=device)

    if use_cache:
        if _save_vballnet_cache(video_path, model_path, threshold, stride, raw,
                                cache_path=cache_path):
            print(f"[VballNet] cache guardado ({len(raw)} detecciones)")

    return raw


def detect_balls_vballnet(video_path, model_path, H, ppm,
                          court_w, court_h,
                          frame_h, frame_w, court_horizon_y=None,
                          max_h_ratio=0.55, max_w_ratio=0.40,
                          rejected_counts=None,
                          threshold=0.5, stride=1, verbose=True,
                          use_cache=True, cache_path=None, device=None):
    """VballNet adapter. Returns CLARA-compatible ball detection list.

    Applies the same foreground filter (bottom-edge guard) used for YOLO
    ball detections so detecciones de tribuna/banca se descartan.

    stride > 1 alimenta el buffer de 9 frames sólo cada N frames del video.
    Reduce inferencias y RAM ~stride×; el balón salta más entre frames de
    la secuencia, así que el recall baja proporcionalmente.
    """
    raw = _vballnet_detect_cached(video_path, model_path, threshold, stride,
                                  verbose, use_cache=use_cache,
                                  cache_path=cache_path, device=device)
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
        cx_m, cy_m = project(H, d["x"], d["y"])
        out.append({
            "frame": d["frame"],
            # Posición en PÍXELES — la verdad principal del balón (la
            # proyección a cancha sólo es fiable cerca del piso).
            "img_x": float(d["x"]),
            "img_y": float(d["y"]),
            "court_x": float(cx_m) / ppm,
            "court_y": float(cy_m) / ppm,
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
                              max_buffer: int = 180) -> str:
    """Convierte la tolerancia a oclusiones en frames del video para ByteTrack."""
    if not base_cfg_path.is_file():
        return "bytetrack.yaml"

    cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    # Ultralytics cuenta frames consecutivos, sin ajustar al FPS real ni al stride.
    eff_fps = fps if _valid_fps(fps) else 30.0
    scaled_buffer = int(round(buffer_s * eff_fps))
    cfg["track_buffer"] = max(min_buffer, min(scaled_buffer, max_buffer))

    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_path = out_dir / "bytetrack_runtime.yaml"
    with runtime_path.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return str(runtime_path)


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


def _write_raw_tracks(path, tracks):
    """Conserva el JSON pre-cosido. Codifica por bloques para acotar la RAM."""
    def clean(samples):
        return [{k: v for k, v in s.items() if k != "vit_emb"} if "vit_emb" in s else s
                for s in samples]

    with open(path, "w", encoding="utf-8") as f:
        if sum(map(len, tracks.values())) <= 50_000:
            json.dump({str(tid): clean(ss) for tid, ss in tracks.items()}, f, indent=2)
            return
        # dumps usa el codificador C. dump recorre en Python cada coordenada
        # de las 17 articulaciones de cada jugadora en cada cuadro.
        f.write("{")
        for i, (tid, samples) in enumerate(tracks.items()):
            if i:
                f.write(",")
            f.write(json.dumps(str(tid)) + ":[")
            for j in range(0, len(samples), 1024):
                if j:
                    f.write(",")
                chunk = clean(samples[j:j + 1024])
                f.write(json.dumps(chunk, separators=(",", ":"))[1:-1])
            f.write("]")
        f.write("}")


def stitch_tracks(raw_tracks, fps, max_gap_s=1.5, max_jump_m=2.5,
                  track_embeddings=None, min_sim=0.55, aliases=None,
                  max_jump_px=None,
                  half_court=False, net_y=9.0, net_margin_m=0.35,
                  base_jump_m=1.2, max_speed_mps=4.5):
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

    Returns:
        dict {tid: [samples]} con los tracks cosidos.
    """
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
    # Un mismo fragmento participa en muchos pares. Su mediana solo cambia
    # cuando se fusiona. Invalidar ambos extremos en cada unión.
    sides = {}

    def _side(tid, tail):
        key = (tid, tail)
        if key not in sides:
            sides[key] = _track_net_side(tracks[tid], tail, net_y_f, net_margin_m)
        return sides[key]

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

    init_tids = list(tracks.keys())
    for tid_a in init_tids:
        for tid_b in init_tids:
            if tid_a != tid_b:
                _push_if_valid(tid_a, tid_b)

    while heap:
        _, ver_a, ver_b, _, tid_a, tid_b = heapq.heappop(heap)
        if tid_a not in tracks or tid_b not in tracks:
            continue
        if version[tid_a] != ver_a or version[tid_b] != ver_b:
            continue

        # Coser B dentro de A
        n_a = len(tracks[tid_a])
        n_b = len(tracks[tid_b])
        tracks[tid_a] = tracks[tid_a] + tracks[tid_b]
        del tracks[tid_b]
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
    if len(pts) < 2 or not frame_w or frame_w <= 0 or not fps or fps <= 0:
        return pts

    half_win_f = max(2.0, 0.5 * active_window_s * float(fps))
    max_pair_dt_f = max(2.0, 0.5 * float(fps))
    min_speed_px_s = float(min_speed_frac_per_s) * float(frame_w)
    min_span_px = float(min_window_span_frac) * float(frame_w)

    frames = np.array([p["frame"] for p in pts], dtype=np.float64)
    xs = np.array([float(p["img_x"]) for p in pts], dtype=np.float64)
    ys = np.array([float(p["img_y"]) for p in pts], dtype=np.float64)

    # Velocidad instantánea entre detecciones reales consecutivas (px/s),
    # descartando saltos no físicos (glitches de 1 frame > 3.5 * frame_w / s).
    df = np.diff(frames)
    dist = np.hypot(np.diff(xs), np.diff(ys))
    raw_speed = dist / np.maximum(df, 1e-6) * float(fps)
    max_phys_speed_px_s = 3.5 * float(frame_w)
    valid_seg = (df > 0) & (df <= max_pair_dt_f) & (raw_speed <= max_phys_speed_px_s)
    seg_speed = np.where(valid_seg, raw_speed, np.nan)

    active = []
    n = len(pts)
    lo = 0
    hi = 0
    for i in range(n):
        fi = frames[i]
        while lo < n and frames[lo] < fi - half_win_f:
            lo += 1
        while hi < n and frames[hi] <= fi + half_win_f:
            hi += 1
        win_len = hi - lo
        if win_len < 2:
            continue
        wx = xs[lo:hi]
        wy = ys[lo:hi]
        if win_len >= 5:
            # Recorte simétrico (drop k extremos) para que un glitch de 1-2
            # frames en medio de balón muerto no infle el desplazamiento.
            k = max(1, win_len // 10)
            s_x = np.sort(wx)[k:-k]
            s_y = np.sort(wy)[k:-k]
            span_x = float(s_x[-1] - s_x[0])
            span_y = float(s_y[-1] - s_y[0])
        else:
            span_x = float(wx.max() - wx.min())
            span_y = float(wy.max() - wy.min())
        if float(np.hypot(span_x, span_y)) < min_span_px:
            continue
        win_speeds = seg_speed[lo:hi - 1]
        win_speeds = win_speeds[np.isfinite(win_speeds)]
        if len(win_speeds) == 0:
            continue
        if float(np.median(win_speeds)) >= min_speed_px_s:
            active.append(pts[i])
    return active


def segment_rallies(ball_pts, fps, max_gap_s=2.0, min_rally_s=1.0,
                    min_points=3, court_h=18.0, half_court=False,
                    frame_w=None, min_speed_frac_per_s=0.09,
                    min_window_span_frac=0.055, active_window_s=0.6):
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
    if has_img and frame_w and min_speed_frac_per_s > 0:
        pts = _filter_active_ball_points(
            pts, fps, frame_w,
            min_speed_frac_per_s=min_speed_frac_per_s,
            min_window_span_frac=min_window_span_frac,
            active_window_s=active_window_s,
        )
        if not pts:
            return [], empty_summary

    max_gap_f = max_gap_s * fps
    groups = [[pts[0]]]
    for p in pts[1:]:
        if p["frame"] - groups[-1][-1]["frame"] <= max_gap_f:
            groups[-1].append(p)
        else:
            groups.append([p])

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
            side = ("A" if half_court else
                    "A" if sy <= court_h / 2 else "B")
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
                     pose_stride=1, pose_mode=None, yolo_group_size=1):
    """Params que entran a run_signature. Los campos NUEVOS solo aparecen
    cuando difieren de su default — así una corrida con defaults produce
    una firma byte-idéntica a la de versiones previas (contrato de
    equivalencia, plan R1)."""
    p = {"ball_detector": ball_detector,
         "vballnet_threshold": vballnet_threshold,
         "stride": stride, "vballnet_stride": vballnet_stride,
         "ball_conf": ball_conf, "person_conf": person_conf}
    if min_track_samples != 15:
        p["min_track_samples"] = min_track_samples
    if yolo_half:
        p["yolo_half"] = True
    if yolo_group_size != 1:
        p["yolo_group_size"] = yolo_group_size
    if pose_stride != 1:
        p["pose_stride"] = pose_stride
    if pose_mode == "yolo":
        p["pose_mode"] = "yolo"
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
    """Acota hilos de OpenCV (2) y PyTorch CPU (4) cuando CUDA está activo para
    evitar contención de kernel (%sy) con ThreadPoolExecutor + sesiones ORT."""
    if not str(yolo_device).startswith("cuda"):
        return False
    _cv2 = cv2 if cv2_mod is None else cv2_mod
    if hasattr(_cv2, "setNumThreads"):
        try:
            _cv2.setNumThreads(2)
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


def _build_yolo_pose_entry(kp_xy, kp_conf, det_idx, min_avg_score=0.3):
    """Construye `sample['pose']` COCO-17 usando el índice crudo `det_idx` de `r.boxes`.

    Indexa directamente `kp_xy[det_idx]` y `kp_conf[det_idx]` (antes de cualquier
    filtrado ROI/occluder/conf) para mantener alineación exacta 1:1. Si `kp_conf`
    es None, usa confianza binaria por coordenadas `(x, y)` finitas no-cero.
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
        return {
            "kp": kps.tolist(),
            "sc": scs.tolist(),
            "avg": avg_sc,
        }
    return None


def _format_topdown_pose_label(metrics):
    """Etiqueta de pose para el panel lateral de topdown.png."""
    pmode = metrics.get("pose_mode", "none")
    if pmode == "yolo":
        pmodel = metrics.get("pose_model")
        return f"yolo ({pmodel})" if pmodel else "yolo"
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


def _format_timing_summary(frames_read, t_decode_s, t_yolo_s, t_vball_s,
                           t_rtmpose_s, t_post_s, yolo_calls=0,
                           vball_calls=0, rtmpose_calls=0):
    """Construye el desglose ligero de tiempos por etapa (total_ms y ms_per_frame)."""
    denom = max(1, int(frames_read))
    stages_ms = {
        "decode": float(t_decode_s) * 1000.0,
        "yolo_track": float(t_yolo_s) * 1000.0,
        "vballnet": float(t_vball_s) * 1000.0,
        "rtmpose": float(t_rtmpose_s) * 1000.0,
        "post_loop": float(t_post_s) * 1000.0,
    }
    return {
        "frames": int(frames_read),
        "ms_per_frame": {k: round(v / denom, 2) for k, v in stages_ms.items()},
        "total_ms": {k: round(v, 1) for k, v in stages_ms.items()},
        "calls": {
            "yolo_track": int(yolo_calls),
            "vballnet": int(vball_calls),
            "rtmpose": int(rtmpose_calls),
        },
    }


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
        pose_quality="balanced",
        pose_stride=1,
        court_model=None,
        court_seg_model=None,
        court_sam=None,
        vit=False,
        vit_model="google/siglip-base-patch16-224",
        identify=False,
        roster_path=None,
        id_stride=1,
        id_engine="cascade",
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
        yolo_half=False, yolo_group_size=1):

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pose_stride = int(pose_stride)
    if pose_stride < 1:
        raise ValueError(f"pose_stride debe ser >= 1 (recibido: {pose_stride})")
    if pose_mode is None:
        pose_mode = "none"
    yolo_half = bool(yolo_half)
    if not isinstance(yolo_group_size, int) or not 1 <= yolo_group_size <= 16:
        raise ValueError("yolo_group_size debe estar entre 1 y 16")
    if yolo_group_size > 1 and pose_mode != "yolo":
        raise ValueError("--yolo-group-size > 1 requiere --pose yolo")
    if pose_mode not in ("none", "rtmlib", "yolo"):
        raise ValueError(
            f"pose_mode inválido: {pose_mode!r} (válidos: 'none', 'rtmlib', 'yolo')"
        )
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
        # RE-AJUSTE EN PYTHON (Isaac, 2026-07-12): si la cal trae marked_points
        # con court_px (MIRA nueva), cv2 re-estima la homografía con refinamiento
        # GEOMÉTRICO (Levenberg-Marquardt) — igual o mejor que el DLT de JS,
        # siempre. MIRA marca, Python calcula. Solo se adopta si MEJORA el RMS.
        cal = refit_homography_from_marks(cal)
        # Falla claro y temprano si la cal es inválida (clave faltante, homografía
        # singular/mal condicionada, court_size↔half_court inconsistente, esquinas
        # que no reproyectan) — antes esto era un KeyError críptico o, peor, datos
        # basura silenciosos en el marco de coordenadas equivocado.
        cal_gate = validate_calibration(cal, source=cal_src, frame=gate_frame,
                                        max_reproj_px=max_reproj)
        # Fin de la fase de calibración. Suelta la VRAM que reservaron SAM3 /
        # LocateAnything (el caching allocator de torch la retiene aunque el modelo
        # ya salió de scope) para que el tracking arranque con la GPU limpia — clave
        # en GPUs de 8 GB, donde calibración + tracking no deben sumar.
        device_utils.free_torch_memory()
        H = np.array(cal["homography_matrix"])
        # Calibración ADAPTABLE (--track-court): la cancha es un plano; si la cámara
        # se mueve, seguimos puntos del piso por flujo óptico y actualizamos H frame
        # a frame (court_tracker.CourtTracker). Así la cal SIGUE a la cámara sin
        # re-calibrar. _court_tracker se crea perezosamente con el 1er frame.
        H_base = H.copy()
        _court_tracker = None
        court_w, court_h = cal["court_size_m"]
        ppm = cal["pixels_per_meter"]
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

    _person_weights = _resolve_person_model(person_model_path, pose_mode)
    _person_model_label = Path(str(_person_weights)).stem

    print(f"\n┌─ CLARA v0.8 ─────────────────────────────")
    print(f"│ Video: {Path(video_path).name}")
    print(f"│ {W}x{Hf} @ {fps:.1f}fps | {total_frames/fps/60:.2f} min")
    if calibrated:
        print(f"│ Cancha: {court_w}x{court_h}m {'[HALF]' if half_court else '[FULL]'}")
    else:
        print(f"│ Cancha: SIN CALIBRACIÓN (solo coords de imagen)")
    print(f"│ Balón: {ball_detector}")
    _pose_banner = pose_mode
    if pose_mode == "yolo":
        _pose_banner += (
            f" ({_person_model_label}, pose_stride={pose_stride})"
            if pose_stride > 1 else f" ({_person_model_label})"
        )
    elif pose_mode != "none":
        _pose_banner += (
            f" ({pose_quality}, pose_stride={pose_stride})"
            if pose_stride > 1 else f" ({pose_quality})"
        )
    print(f"│ Pose:  {_pose_banner}")
    print(f"│ Stride: {stride}")
    print(f"└──────────────────────────────────────────\n")

    # Reparto GPU integrada + CPU: detecta el acelerador (el que sea) y lo
    # usa para la inferencia; la CPU corre el resto del pipeline y los ops
    # que la iGPU no soporta. Ver device_utils.py.
    print(device_utils.describe() + "\n")
    # El reparto iGPU+CPU es OBLIGATORIO: si NINGÚN motor alcanza una GPU, no
    # seguimos en CPU a escondidas — abortamos con qué instalar para tu hardware.
    # Falla rápido, antes de cargar modelos o abrir el video.
    device_utils.require_acceleration()
    yolo_device = device_utils.pick_torch_device()
    # Configura variables de entorno y topes de hilos ANTES de instanciar
    # modelos PyTorch / sesiones ONNX Runtime para evitar contención %sy.
    device_utils.setup_runtime_env()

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
    person_model = YOLO(_person_weights)
    if pose_mode == "yolo":
        _validate_yolo_pose_model(person_model, _person_weights)
    # Mueve la red a la GPU integrada/discreta si la hay. .to() valida el device
    # ya (cuda/mps/xpu); si falla, caemos a CPU sin tumbar el pipeline.
    if yolo_device != "cpu":
        try:
            person_model.to(yolo_device)
        except Exception as e:
            print(f"⚠ YOLO no pudo usar '{yolo_device}' ({e}); usando CPU.")
            yolo_device = "cpu"

    _apply_cuda_thread_caps(yolo_device)
    _eff_yolo_half = bool(yolo_half and str(yolo_device).startswith("cuda"))
    if yolo_half and not _eff_yolo_half:
        print(f"⚠ --yolo-half ignorado: device activo es '{yolo_device}' (requiere CUDA).")
    elif _eff_yolo_half:
        _fp16_note = (
            "(single-pass YOLO-pose FP16; VballNet permanece en FP32)"
            if pose_mode == "yolo"
            else "(VballNet y RTMPose permanecen en FP32)"
        )
        print(f"[YOLO] FP16 habilitado (--yolo-half) en {yolo_device} {_fp16_note}")

    pose_estimator = None
    if pose_mode == "rtmlib":
        try:
            from pose_rtmlib import PoseEstimator
            pose_dev, pose_backend = device_utils.rtmlib_device_backend()
            pose_estimator = PoseEstimator(mode=pose_quality,
                                           device=pose_dev, backend=pose_backend)
        except ImportError:
            print("⚠ rtmlib no disponible. pip install rtmlib")
            pose_mode = "none"
    pose_enabled = (pose_mode == "yolo" or pose_estimator is not None)

    # Embeddings de apariencia (ViT) para re-ID/cosido y equipo. Pesado en CPU:
    # se acota a VIT_MAX_OBS muestras por track (suficiente para la mediana).
    # El embebedor se elige por el nombre del modelo: SigLIP (rama "color" de
    # roboflow/sports, repartida iGPU+CPU en team_classifier.py) o DINOv2/otro
    # ViT (vit_processor.ViTEmbedder, token CLS). Ambos exponen embed_batch().
    vit_embedder = None
    if vit:
        try:
            vit_dev = device_utils.pick_torch_device()
            if "siglip" in vit_model.lower():
                from team_classifier import SiglipEmbedder
                vit_embedder = SiglipEmbedder(model_name=vit_model, device=vit_dev)
            else:
                from vit_processor import ViTEmbedder
                vit_embedder = ViTEmbedder(model_name=vit_model, device=vit_dev)
        except ImportError as e:
            print(f"⚠ ViT no disponible ({e}). pip install transformers")
            vit = False
    vit_obs = defaultdict(int)
    VIT_MAX_OBS = 20

    # Identificación por número de jersey (cascade PARSeq-small → GLM-OCR).
    # Reusa los IDs de track de ByteTrack y, si hay --pose, el recorte cropeado
    # por pose. Vota por track contra el roster (conjunto cerrado). Pesado en
    # CPU: las observaciones se espacian con id_stride y se topan por track.
    identifier = None
    if identify:
        try:
            from jersey_id import JerseyIdentifier
            identifier = JerseyIdentifier(
                roster_path=roster_path, engine=id_engine, device=None)
            print(f"[•] Identificación de jersey: motores "
                  f"{'+'.join(identifier.engines)} · "
                  f"{'roster' if roster_path else 'open-set'}")
        except Exception as e:
            print(f"⚠ Identificación no disponible ({e}). Continúo sin nombres.")
            identifier = None
    # Mapa de cosido {tid_fusionado: superviviente} para plegar los votos de
    # OCR de tracks partidos por ByteTrack tras stitch_tracks (ver resolve()).
    stitch_aliases = {}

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

    tracker_cfg = Path(__file__).parent / "bytetrack_clara.yaml"
    tracker_arg = build_runtime_tracker_cfg(tracker_cfg, out, fps)

    # IMPORTANTE: el tracker procesa TODOS los frames del video.
    # ByteTrack predice la posicion de cada jugadora con un filtro de
    # Kalman y asocia por IoU asumiendo frames consecutivos. Si se le
    # alimentan frames salteados (el viejo vid_stride=stride), una
    # jugadora se desplaza ~stride veces mas en pixeles entre frame y
    # frame, el costo puede superar match_thresh y ByteTrack crea un
    # ID nuevo -> tracks fragmentados. El submuestreo para analitica se
    # hace DESPUES, en el loop, no aqui.
    # RESOLUCIÓN de detección. El default de YOLO (640) downscalea frames anchos
    # y PIERDE a las jugadoras chicas del fondo (vista frontal/lejana): a 640 se
    # detectan ~la mitad de las lejanas que a tamaño nativo. Auto = lado mayor
    # del frame, cap 1280 (sweet spot recall/velocidad en CPU). --imgsz lo fija.
    eff_imgsz = person_imgsz if person_imgsz else min(max(int(W), int(Hf)), 1280)

    # Optimización Fase 2: Cargar modelo de balón antes del loop para procesar en una sola pasada.
    ball_model = None
    if ball_detector == "yolo" and ball_model_path:
        ball_model = YOLO(ball_model_path)
        if yolo_device != "cpu":
            try:
                ball_model.to(yolo_device)
            except Exception as e:
                print(f"⚠ Ball model no pudo usar '{yolo_device}' ({e}); usando CPU.")

    # Fusión Fase 2: VballNet en tiempo real si no hay cache
    vballnet_predictor = None
    vballnet_new_raw_dets = []
    vballnet_cached_dets = None
    if ball_detector == "vballnet":
        if vballnet_cache:
            vballnet_cached_dets = _load_vballnet_cache(video_path, vballnet_model,
                                                        vballnet_threshold,
                                                        vballnet_stride)
        if vballnet_cached_dets is not None:
            vballnet_cached_dets = deque(vballnet_cached_dets)
            print(f"[VballNet] cache HIT: {len(vballnet_cached_dets)} detecciones "
                  "— proyectando en el loop")
        else:
            from ball_vballnet import VballNetPredictor
            vballnet_predictor = VballNetPredictor(vballnet_model,
                                                   threshold=vballnet_threshold)
            print(f"[VballNet] Iniciando predictor para fusión en tiempo real...")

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
        registro.fuente(_vp, video_original=(
            _orig if (_orig is not None and _orig.exists()) else None))
        registro.resolucion(eff_imgsz)

        _yolo_ckpt = getattr(person_model, "ckpt_path", None) or _person_weights
        _yolo_name = Path(str(_yolo_ckpt)).stem
        registro.modelo("deteccion", nombre=_yolo_name,
                        checkpoint=Path(str(_yolo_ckpt)).name,
                        checkpoint_sha256=sha256_archivo(_yolo_ckpt),
                        group_size=yolo_group_size if yolo_group_size > 1 else None,
                        precision=("fp16" if _eff_yolo_half else None))
        import ultralytics
        registro.modelo(
            "tracking", nombre="ByteTrack (ultralytics)",
            version=getattr(ultralytics, "__version__", None),
            config=Path(tracker_arg).name,
            config_sha256=(sha256_archivo(tracker_arg)
                           if Path(tracker_arg).is_file() else None))

        if ball_detector == "vballnet":
            registro.modelo("ball", nombre="VballNet",
                            checkpoint=Path(str(vballnet_model)).name,
                            checkpoint_sha256=sha256_archivo(vballnet_model))
        elif ball_detector == "yolo" and ball_model_path:
            registro.modelo("ball", nombre="YOLO (ball)",
                            checkpoint=Path(str(ball_model_path)).name,
                            checkpoint_sha256=sha256_archivo(ball_model_path))
        elif ball_detector == "yolo":
            registro.modelo("ball",
                            nombre=f"{_yolo_name} clase sports-ball (checkpoint de "
                                   "deteccion)",
                            checkpoint_sha256=sha256_archivo(_yolo_ckpt))
        else:
            registro.modelo("ball", habilitado=False)

        if pose_estimator is not None:
            import rtmlib
            # rtmlib no expone __version__ como atributo del módulo; la
            # versión instalada vive en la metadata de la distribución.
            _rtm_v = getattr(rtmlib, "__version__", None)
            if _rtm_v is None:
                try:
                    import importlib.metadata
                    _rtm_v = importlib.metadata.version("rtmlib")
                except importlib.metadata.PackageNotFoundError:
                    _rtm_v = None
            if _rtm_v is None:
                raise RunProvenanceError(
                    "[run] rtmlib sin versión (ni __version__ ni metadata) "
                    "— pose sin identidad estable, no se acepta")
            registro.modelo("pose", nombre="RTMPose (rtmlib)",
                            version=_rtm_v, mode=pose_quality,
                            stride=(pose_stride if pose_stride > 1 else None))
        elif pose_mode == "yolo":
            registro.modelo("pose", nombre=f"YOLO-pose ({_yolo_name})",
                            checkpoint=Path(str(_yolo_ckpt)).name,
                            checkpoint_sha256=sha256_archivo(_yolo_ckpt),
                            version=getattr(ultralytics, "__version__", None),
                            precision=("fp16" if _eff_yolo_half else None),
                            stride=(pose_stride if pose_stride > 1 else None))
        else:
            registro.modelo("pose", habilitado=False)

        if identifier is not None:
            registro.modelo(
                "ocr", nombre=f"cascade({'+'.join(identifier.engines)})",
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
        _half_tag = ", yolo_fp16" if _eff_yolo_half else ""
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

    # Inicialización del pipeline asíncrono y paralelo
    pool = InferencePool()

    # Acumuladores ligeros de tiempo por etapa (perf_counter, <0.01 ms/frame)
    _t_decode_s = 0.0
    _t_yolo_s = 0.0
    _t_vball_s = 0.0
    _t_rtmpose_s = 0.0
    _frames_read = 0
    _yolo_calls = 0
    _vball_calls = 0
    _rtmpose_calls = 0
    _yolo_extra_kw = _yolo_fp16_kwargs(_eff_yolo_half)
    if yolo_group_size > 1:
        from yolo_pipeline import SequentialPosePredictor
        _yolo_extra_kw["predictor"] = SequentialPosePredictor
        print(f"[YOLO] Grupos de {yolo_group_size} frames consecutivos, batch de red = 1")

    def _run_yolo_timed(images):
        _t0 = time.perf_counter()
        _res = person_model.track(
            images if yolo_group_size > 1 else images[0],
            persist=True, tracker=tracker_arg,
            classes=classes_to_track,
            conf=min(person_conf, ball_conf),
            device=yolo_device, imgsz=eff_imgsz,
            verbose=False, **_yolo_extra_kw,
        )
        return _res, (time.perf_counter() - _t0)

    def _run_vball_timed(img, fidx):
        _t0 = time.perf_counter()
        _det = vballnet_predictor.update(img, fidx)
        return _det, (time.perf_counter() - _t0)

    # ── Invariante de ByteTrack: frames CONSECUTIVOS ──────────────────────
    # El Kalman interno de ByteTrack asocia detecciones por IoU asumiendo que ve
    # TODOS los frames del video, en orden. Si alguien reintroduce un salto
    # (vid_stride, o un `continue` que decime frames ANTES de person_model.track),
    # la jugadora se desplaza ~stride veces más en píxeles entre dos frames vistos,
    # el costo puede superar match_thresh y ByteTrack le inventa un ID nuevo →
    # tracks fragmentados. Lo peor: ocurre EN SILENCIO. Este contador convierte
    # cualquier salto futuro en un fallo ruidoso al consumir los resultados.
    _prev_tracked_idx = -1

    # ── Marcador de PROGRESO ────────────────────────────────────────────────
    # En runs en background stdout va bufferizado (no-TTY): sin flush el
    # avance es INVISIBLE desde fuera (aprendido en el scouting 2026-07-05:
    # 1h de run sin poder saber si iba a la mitad o al 90%). Dos canales:
    #   - línea flusheada cada ~10 s (legible en el log en vivo), y
    #   - out/progress.json cada ~2 s (parseable por UI/agente/monitor).
    _prog_t0 = time.perf_counter()
    _prog_last_json = 0.0
    _prog_last_print = 0.0

    def _publish_progress(_done):
        nonlocal _prog_last_json, _prog_last_print
        _now = time.perf_counter()
        if (_now - _prog_last_json >= 2.0) or _done == total_frames:
            _prog_last_json = _now
            _fps_ef = _done / max(_now - _prog_t0, 1e-6)
            _eta_s = int((total_frames - _done) / max(_fps_ef, 1e-6))
            _live_timing = _format_timing_summary(
                _frames_read, _t_decode_s, _t_yolo_s, _t_vball_s,
                _t_rtmpose_s, 0.0, _yolo_calls, _vball_calls, _rtmpose_calls,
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
                _prog_last_print = _now
                print(f"[progreso] {_done}/{total_frames} "
                      f"({100.0 * _done / total_frames:.1f}%) · "
                      f"{_fps_ef:.1f} fps efectivos · "
                      f"ETA {_eta_s // 60}m{_eta_s % 60:02d}s",
                      flush=True)

    reader = AsyncFrameReader(video_path).start()
    inference = _ordered_inference(
        reader, total_frames, yolo_group_size, _run_yolo_timed,
        _run_vball_timed if vballnet_predictor is not None else None, vballnet_stride,
    )
    try:
        for frame_idx, frame_img, r, future_vball, dt_dec, dt_yolo, group_start in inference:
            if frame_idx != _prev_tracked_idx + 1:
                raise RuntimeError(
                    f"ByteTrack recibió frames NO consecutivos ({_prev_tracked_idx} → {frame_idx})"
                )
            _prev_tracked_idx = frame_idx
            _frames_read += 1
            _t_decode_s += dt_dec
            _t_yolo_s += dt_yolo
            _yolo_calls += int(group_start)

            # 1. Cal adaptable: actualizar H con flujo óptico. A 60fps la cámara
            # se desplaza poco entre frames — trackear cada 2do frame (reusando
            # la H del anterior) recorta ~10-15% del costo del run sin pérdida
            # medible de geometría (OPTIMIZACIONES.md #8, cazada en hardware
            # chico). El tracker sigue anclado a keyframes, así que saltarse
            # frames intermedios no acumula deriva extra.
            if track_court:
                if _court_tracker is None:
                    from court_tracker import CourtTracker
                    _court_tracker = CourtTracker(frame_img, H_base, court_w,
                                                  court_h, ppm)
                if frame_idx % 2 == 0:
                    H = _court_tracker.update(frame_img)

            # 2. Fusión Fase 2: VballNet (si no hay cache)
            if future_vball:
                det, _dt_vball = future_vball.result()
                _t_vball_s += _dt_vball
                _vball_calls += 1
                if det:
                    vballnet_new_raw_dets.append(det)
                    if calibrated:
                        cx_m, cy_m = project(H, det["x"], det["y"])
                        bx_m, by_m = float(cx_m) / ppm, float(cy_m) / ppm
                    else:
                        bx_m, by_m = None, None
                    ball_detections.append({
                        "frame": det["frame"],
                        "img_x": float(det["x"]), "img_y": float(det["y"]),
                        "court_x": bx_m,
                        "court_y": by_m,
                        "conf": det["confidence"],
                        "area": det.get("area"), "peak": det.get("peak"),
                    })

            # 3. Inyectar VballNet desde cache si existe (para proyectar con H actual)
            if vballnet_cached_dets:
                while vballnet_cached_dets and vballnet_cached_dets[0]["frame"] <= frame_idx:
                    d = vballnet_cached_dets.popleft()
                    if d["frame"] == frame_idx:
                        if calibrated:
                            cx_m, cy_m = project(H, d["x"], d["y"])
                            bx_m, by_m = float(cx_m) / ppm, float(cy_m) / ppm
                        else:
                            bx_m, by_m = None, None
                        ball_detections.append({
                            "frame": d["frame"],
                            "img_x": float(d["x"]), "img_y": float(d["y"]),
                            "court_x": bx_m,
                            "court_y": by_m,
                            "conf": d["confidence"],
                            "area": d.get("area"), "peak": d.get("peak"),
                        })

            # Solo recolectamos un sample para analitica cada `stride` frames
            if frame_idx % stride != 0:
                _publish_progress(_frames_read)
                continue
            actual_frame = frame_idx

            if track_court and use_roi:
                roi_poly = court_roi_polygon(H, court_w, court_h, ppm, roi_margin_m)

            if r.boxes is not None:
                cls = r.boxes.cls.int().cpu().tolist()
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().tolist()
                ids = (r.boxes.id.int().cpu().tolist()
                       if r.boxes.id is not None else [None] * len(cls))

                # Optimización Fase 3: Proyección fast (Memory Pooling)
                projected = None
                if calibrated:
                    pts_to_project = []
                    for c, box in zip(cls, xyxy):
                        x1, y1, x2, y2 = box
                        cx = (x1 + x2) / 2.0
                        gy = y2 if c == 0 else (y1 + y2) / 2.0
                        pts_to_project.append([cx, gy])

                    projected = pool.project_fast(H, pts_to_project)

                if ball_model is not None:
                    ball_res = ball_model(frame_img, verbose=False, conf=ball_conf)[0]
                    if ball_res.boxes is not None and len(ball_res.boxes) > 0:
                        for box, conf in zip(ball_res.boxes.xyxy.cpu().numpy(),
                                             ball_res.boxes.conf.cpu().tolist()):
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
                                cx_m, cy_m = project(H, cx, cy)
                                bx_m, by_m = float(cx_m) / ppm, float(cy_m) / ppm
                            else:
                                bx_m, by_m = None, None
                            ball_detections.append({
                                "frame": actual_frame,
                                "img_x": float(cx), "img_y": float(cy),
                                "court_x": bx_m,
                                "court_y": by_m,
                                "conf": conf,
                            })

                # Single-pass YOLO-pose: convertir tensores UNA sola vez por frame
                # e indexar con el índice crudo `i` de `r.boxes` al pasar filtros.
                yolo_kp_xy, yolo_kp_conf = (
                    _extract_frame_yolo_keypoints(r)
                    if (pose_mode == "yolo" and samples_processed % pose_stride == 0)
                    else (None, None)
                )

                valid_persons = []
                for i, (c, box, conf, tid) in enumerate(zip(cls, xyxy, confs, ids)):
                    x1, y1, x2, y2 = box
                    if calibrated:
                        cx_m, cy_m = projected[i]
                        court_x = float(cx_m) / ppm
                        court_y = float(cy_m) / ppm
                    else:
                        court_x, court_y = None, None

                    if c == 0:
                        if tid is not None:
                            regime_n_prefilter += 1
                            regime_confs.append(float(conf))
                            if conf >= person_conf:
                                regime_n_postconf += 1
                        if conf < person_conf or tid is None:
                            continue
                        status, _ = classify_detection(
                            box, Hf, W, court_horizon_y,
                            max_h_ratio, max_w_ratio, is_ball=False,
                            fg_filter=fg_filter,
                        )
                        if status != "ok":
                            rejected_counts[status] += 1
                            continue
                        cx = (x1 + x2) / 2.0
                        if not point_in_polygon(cx, y2, roi_poly):
                            rejected_counts["fg_outside_roi"] += 1
                            continue
                        sample = {
                            "frame": actual_frame,
                            "court_x": court_x, "court_y": court_y,
                            "conf": conf,
                            "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        }
                        if pose_mode == "yolo" and yolo_kp_xy is not None:
                            _pose_entry = _build_yolo_pose_entry(
                                yolo_kp_xy, yolo_kp_conf, i
                            )
                            if _pose_entry is not None:
                                sample["pose"] = _pose_entry
                        raw_tracks[tid].append(sample)
                        # OJO: el identificador de jersey TAMBIÉN consume esta
                        # lista. Condicionarla solo a pose/ViT hacía que
                        # --identify sin --pose diera 0 dorsales EN SILENCIO
                        # (bug histórico, cazado 2026-07-06 con el embudo).
                        if pose_estimator or vit_embedder or identifier:
                            valid_persons.append((tid, sample,
                                                  [float(x1), float(y1),
                                                   float(x2), float(y2)]))
                    elif c == 32 and ball_detector == "yolo" and conf >= ball_conf:
                        status, _ = classify_detection(
                            box, Hf, W, court_horizon_y,
                            max_h_ratio, max_w_ratio, is_ball=True,
                        )
                        if status != "ok":
                            rejected_counts[f"ball_{status}"] += 1
                            continue
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0
                        ball_detections.append({
                            "frame": actual_frame,
                            "img_x": float(cx), "img_y": float(cy),
                            "court_x": court_x, "court_y": court_y,
                            "conf": conf,
                        })

                if (pose_estimator and valid_persons
                        and samples_processed % pose_stride == 0):
                    bboxes = [vp[2] for vp in valid_persons]
                    _t0_pose = time.perf_counter()
                    try:
                        pose_results = pose_estimator.estimate_batch(
                            frame_img, bboxes)
                        for (tid, sample, _), pose_data in zip(
                                valid_persons, pose_results):
                            if pose_data["avg_score"] >= 0.3:
                                sample["pose"] = {
                                    "kp": pose_data["keypoints"],
                                    "sc": pose_data["scores"],
                                    "avg": pose_data["avg_score"],
                                }
                    except Exception as e:
                        if samples_processed % 50 == 0:
                            print(f"⚠ Pose error frame {actual_frame}: {e}")
                    finally:
                        _t_rtmpose_s += time.perf_counter() - _t0_pose
                        _rtmpose_calls += 1

                # ─── Embeddings de apariencia (ViT) ───
                if vit_embedder and valid_persons:
                    todo = [(tid, s, bb) for (tid, s, bb) in valid_persons
                            if vit_obs[tid] < VIT_MAX_OBS]
                    if todo:
                        crops = [frame_img[int(b[1]):int(b[3]), int(b[0]):int(b[2])]
                                 for (_, _, b) in todo]
                        try:
                            embs = vit_embedder.embed_batch(crops)
                            for (tid, s, _), emb in zip(todo, embs):
                                if np.any(emb):
                                    s["vit_emb"] = emb
                                    vit_obs[tid] += 1
                        except Exception as e:
                            if samples_processed % 50 == 0:
                                print(f"⚠ ViT error frame {actual_frame}: {e}")

                # ─── Identificación por jersey ───
                if (identifier and valid_persons
                        and samples_processed % id_stride == 0):
                    for tid, sample, bb in valid_persons:
                        try:
                            identifier.observe(tid, frame_img, bb,
                                               pose=sample.get("pose"))
                        except Exception as e:
                            if samples_processed % 50 == 0:
                                print(f"⚠ ID error frame {actual_frame}: {e}")

            samples_processed += 1
            _publish_progress(_frames_read)
            if samples_processed % 200 == 0:
                pct = actual_frame / total_frames * 100
                print(f"  ⏳ {samples_processed} muestras ({pct:.0f}%)")
    finally:
        inference.close()
        reader.stop()

    _t0_post = time.perf_counter()
    _loop_s = _t0_post - _prog_t0
    _vball_hash = None
    if vballnet_predictor is not None and not vballnet_cache:
        # Verificar también la señal original, antes del filtro físico y del Kalman.
        _vball_hash = hashlib.sha256(json.dumps(
            vballnet_new_raw_dets, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
    # Una corrida interrumpida nunca debe dejar un caché parcial para la siguiente.
    if vballnet_new_raw_dets and vballnet_cache:
        if _save_vballnet_cache(video_path, vballnet_model,
                                vballnet_threshold, vballnet_stride,
                                vballnet_new_raw_dets):
            print(f"[VballNet] cache guardado ({len(vballnet_new_raw_dets)} detecciones)")

    # ─── Prior FÍSICO de píxeles (gate de outliers) ANTES del Kalman ───
    # ball_trajectory_physics.gate_outliers descarta detecciones físicamente
    # imposibles (saltos incoherentes con un vuelo) que el Kalman, al solo
    # SUAVIZAR, integraría como ruido. interpolate_gaps NO se usa aquí: el relleno
    # de huecos cortos ya lo hace el Kalman (filter_ball_detections) — no duplicar.
    # Activo por defecto (prompt de física, "prior activo hoy"); --no-ball-gate apaga.
    if ball_detections and ball_physics_gate:
        from ball_trajectory_physics import gate_outliers
        ball_detections.sort(key=lambda d: d["frame"])
        _pts = np.array([[d["img_x"], d["img_y"]] for d in ball_detections], float)
        _keep = gate_outliers(_pts)
        _ndrop = int((~_keep).sum())
        if _ndrop:
            rejected_counts["ball_physics_outlier"] = _ndrop
            ball_detections = [d for d, k in zip(ball_detections, _keep) if k]
            print(f"[•] Prior físico de balón: {_ndrop} outliers descartados "
                  f"(gate cinemático drag+Magnus).")

    # ─── Filtrado de tracks del balón (Kalman) ───
    if ball_detections:
        from ball_tracker import filter_ball_detections
        print(f"[•] Optimizando trayectoria del balón ({len(ball_detections)} pts crudos)...")
        ball_detections = filter_ball_detections(ball_detections, fps=fps)
        
        # Proyectar las posiciones interpoladas/suavizadas a coordenadas de cancha
        for d in ball_detections:
            # Reproyectar TODOS a coords de cancha para suavidad (incluye interpolados;
            # el flag is_interpolated se conserva aguas abajo — ver F7).
            if calibrated:
                cx_m, cy_m = project(H, d["img_x"], d["img_y"])
                d["court_x"] = float(cx_m) / ppm
                d["court_y"] = float(cy_m) / ppm
            else:
                d["court_x"] = None
                d["court_y"] = None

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
    _write_raw_tracks(out / "raw_tracks.json", raw_tracks)
    # En cancha completa calibrada, la barrera de red evita unir lados opuestos
    # y el límite de velocidad descarta saltos imposibles en huecos cortos.
    # En raw_tracks.json de v4, pasar de 5 a 8 s con un tope de 6 m redujo
    # los tracks de 31 a 21 sin bajar peak95 (9). Con 10 s y 7.5 m bajó a 8.
    # Embeddings de apariencia por track (mediana) para el gate de cosido.
    track_emb_pre = {}
    if vit_embedder:
        from vit_processor import aggregate_track_embeddings
        track_emb_pre = aggregate_track_embeddings(raw_tracks)
    _stitch_net_y = None
    if calibrated and not half_court and court_h:
        _stitch_net_y = (
            float(net_y)
            if (net_y is not None and 0.0 < float(net_y) < float(court_h))
            else float(court_h) / 2.0
        )
    raw_tracks = stitch_tracks(raw_tracks, fps,
                               max_gap_s=8.0, max_jump_m=6.0,
                               track_embeddings=track_emb_pre or None,
                               aliases=stitch_aliases,
                               max_jump_px=(0.25 * W if not calibrated else None),
                               half_court=half_court,
                               net_y=_stitch_net_y)
    n_stitched = n_tracks_before_stitch - len(raw_tracks)

    # ─── Identidades por jersey ───
    # Cierra la votación por track DESPUÉS del cosido: los votos de OCR de los
    # tracks que ByteTrack partió (y stitch_tracks unió) se pliegan al
    # superviviente vía stitch_aliases, así una jugadora no pierde evidencia.
    identities = identifier.resolve(aliases=stitch_aliases) if identifier else {}

    # Equipo por apariencia (rama "color" del gate): SigLIP → UMAP → KMeans
    # (receta roboflow/sports) sobre los recortes ya cosidos, repartido iGPU+CPU
    # en team_classifier.py. Cae al 2-means esférico si faltan umap/sklearn. El
    # GATE no cambia: team_sep decide más abajo si confiar en el color o usar
    # `side` (geometría) — el clip de un solo color da separación baja → side.
    track_emb, teams, team_sep = {}, {}, 0.0
    if vit_embedder:
        from vit_processor import aggregate_track_embeddings
        from team_classifier import cluster_teams
        track_emb = aggregate_track_embeddings(raw_tracks)
        if len(track_emb) >= 2:
            # Puntos para UMAP: una fila por recorte (no solo la mediana/track).
            samples_by_track = {
                tid: [s["vit_emb"] for s in samples
                      if s.get("vit_emb") is not None and np.any(s["vit_emb"])]
                for tid, samples in raw_tracks.items()}
            teams, team_sep, team_method = cluster_teams(track_emb,
                                                         samples_by_track)
            gate = "color" if team_sep >= 0.15 else "→ side (geometría)"
            print(f"[•] Equipos por apariencia: {team_method} · "
                  f"separación={team_sep:.2f} · gate={gate}")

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

    # ─── Filtrado de balón: en PÍXELES contra el polígono de cancha ───
    # El balón vuela encima del piso; proyectarlo por la homografía del piso
    # da coords de cancha falsas (un balón aéreo "aterriza" fuera de las
    # líneas, e is_in_court lo mataba — se perdía ~96% de lo detectado).
    # Se filtra con el píxel del balón contra la cancha-en-imagen estirada
    # hacia arriba. court_x/court_y se conservan: son fiables cuando el balón
    # está cerca del piso (para saber en qué zona cayó la jugada).
    if not calibrated:
        ball_clean = list(ball_detections)
        ball_filter_mode = "uncalibrated_image_only"
    else:
        ball_region = ball_valid_region(cal, Hf, W)
        if ball_region is not None:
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
    ball_frames_oncourt = len({b["frame"] for b in ball_clean
                               if not b.get("is_interpolated", False)})
    ball_interpolated_frames = len({b["frame"] for b in ball_clean
                                    if b.get("is_interpolated", False)})
    # Denominador honesto: frames que el detector de balón REALMENTE evaluó.
    # vballnet corre sobre el video completo / vballnet_stride; yolo va en el
    # loop de personas, con su stride. (El bug previo dividía frames de balón
    # a tasa completa entre samples_processed, que va con stride: unidades
    # distintas, tasa subestimada.)
    if ball_detector == "vballnet":
        ball_frames_evaluated = max(1, total_frames // max(vballnet_stride, 1))
    else:
        ball_frames_evaluated = max(1, samples_processed)

    # ─── Reconstrucción de trayectoria del balón (rellena huecos) ───
    # VballNet detecta ~1 de cada 3 frames; entre dos contactos el balón vuela
    # en arco, así que los frames perdidos se reconstruyen ajustando el vuelo
    # en espacio de imagen (img_x/img_y) y reproyectando a cancha. Los puntos
    # interpolados van marcados (interp=True) y NO cuentan para el recall ni el
    # score — esto sólo densifica la trayectoria para zonas/tempo/visualización.
    ball_trajectory_dense, recon_summary = reconstruct_trajectory(
        ball_clean, fps, H, ppm, frame_w=W)

    # ─── Segmentación de rallies / saques (heurística sobre el balón) ───
    rallies, play_summary = segment_rallies(
        ball_clean, fps, court_h=court_h or 18.0, half_court=half_court,
        frame_w=W)

    # ─── Score de calidad ───
    # Conteo esperado de jugadoras = lados en cuadro × jugadoras por lado
    # (RULESET, no geometría). NO sale de half_court: un 3v3 en media cancha con
    # ambas triadas en cuadro espera 6, no 3. Default (2 × 6) = 12 (retrocompat).
    expected_tracks = max(1, int(sides_in_frame) * int(players_per_side))
    score, score_breakdown = compute_quality_score(
        filtered, zone_visits, ball_frames_oncourt, rejected_counts,
        samples_processed, expected_tracks, half_court,
        ball_frames_evaluated=ball_frames_evaluated,
    )

    # ─── Pose analytics ───
    pose_stats = {}
    if pose_enabled:
        try:
            from pose_rtmlib import torso_lean_angle, stance_width, knee_flexion
            for tid, samples in filtered.items():
                stats = _compute_pose_stats(
                    samples, torso_lean_angle, stance_width, knee_flexion,
                    min_score=0.5, max_lean_deg=85.0,
                )
                if stats is not None:
                    pose_stats[tid] = stats
        except ImportError:
            pass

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
          "is_interpolated": bool(b.get("is_interpolated", False))}
         for b in ball_clean),
        key=lambda b: b["frame"])

    import run_signature
    _sig_models = {
        "vballnet": vballnet_model,
        "ball_yolo": ball_model_path,
        "calibration": calibration_path,
    }
    if pose_mode == "yolo":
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
                pose_mode=pose_mode)),
        "video": Path(video_path).name,
        "duration_s": round(total_frames / fps, 1),
        "duration_min": round(total_frames / fps / 60, 2),
        # fps y ppm explícitos: los post-procesadores (touch_machine) los
        # necesitan — antes touch_machine INFERÍA el fps del último frame con
        # balón (mal si el balón no llega al final del clip).
        "fps": round(float(fps), 3),
        "frame_size_px": [int(W), int(Hf)],
        "calibrated": calibrated,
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
        "yolo_half": _eff_yolo_half,
        "pose_mode": pose_mode,
        "pose_quality": (pose_quality if pose_estimator else None),
        "identify": bool(identifier),
        "id_engine": (id_engine if identifier else None),
        "id_engines_active": (identifier.engines if identifier else None),
        "raw_tracks": n_tracks_before_stitch,
        "tracks_after_stitch": len(raw_tracks),
        "tracks_stitched": n_stitched,
        "filtered_tracks": len(filtered),
        "min_track_samples": min_track_samples,
        # Bloque `regime` (R1): escala efectiva del tracking en ESTA corrida.
        # Alturas post-cosido (idénticas a las pre-cosido: stitch no toca
        # bboxes); fragmentos medidos ANTES del cosido.
        "regime": regime_metrics(
            fragment_lens=regime_fragment_lens,
            sample_heights_px=[s["bbox"][3] - s["bbox"][1]
                               for ss in raw_tracks.values() for s in ss
                               if s.get("bbox")],
            person_confs_prefilter=regime_confs,
            n_person_prefilter=regime_n_prefilter,
            n_person_postconf=regime_n_postconf,
            samples_processed=samples_processed,
            eff_imgsz=eff_imgsz,
            frame_max_side=max(int(W), int(Hf))),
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
        "play_summary": play_summary,
        "rallies": rallies,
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
    if pose_mode == "yolo":
        metrics["pose_model"] = _yolo_name
    if pose_enabled and pose_stride > 1:
        metrics["pose_stride"] = pose_stride

    for tid, samples in filtered.items():
        t_span = (samples[-1]["frame"] - samples[0]["frame"]) / fps
        img_pts = [((s["bbox"][0] + s["bbox"][2]) / 2.0, s["bbox"][3])
                   for s in samples if s.get("bbox")]
        avg_img_pos = ([round(float(np.mean([p[0] for p in img_pts])), 1),
                        round(float(np.mean([p[1] for p in img_pts])), 1)]
                       if img_pts else None)
        if calibrated:
            xs = np.array([s["court_x"] for s in samples])
            ys = np.array([s["court_y"] for s in samples])
            _raw_dist = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
            dist_m = round(_raw_dist, 1)
            speed = round(_raw_dist / t_span, 2) if t_span > 0 else None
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
            side = "A" if half_court or np.median(ys) <= court_h / 2 else "B"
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
        # Fiabilidad del track: distingue una jugadora bien seguida de un
        # fragmento corto (normalizado por duración y tasa de muestreo).
        reliability = _track_reliability(len(samples), t_span, fps, stride)
        metrics["tracks"].append({
            "id": tid, "samples": len(samples),
            "seconds_tracked": round(t_span, 1),
            "reliability": reliability,
            "distance_m": dist_m,
            "avg_speed_m_per_s": speed,
            "side": side, "team": team, "dominant_zone": dom,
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
             if t.get("identity")})

    # Muestras frame a frame de cada track (court coords). touch_machine.py las
    # usa para atribuir cada toque del balón a la jugadora más cercana; sólo
    # necesita frame + court_x/court_y, así que el resto del sample se omite.
    # Sin calibración se incluye también bbox en píxeles de imagen.
    if calibrated:
        metrics["track_samples"] = [
            {"id": tid,
             "samples": [{"frame": s["frame"],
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

    # ─── Topdowns ───
    # El topdown es un mapa del PISO: sólo tiene sentido con calibración y con
    # balones cerca del piso, donde su proyección a cancha es fiable. Los
    # balones aéreos siguen en ball_track (JSON) para la máquina de toques.
    if calibrated:
        ball_floor = [b for b in ball_clean
                      if is_in_court(b["court_x"], b["court_y"],
                                     court_w, court_h, margin=1.0)]
        save_topdown(filtered, ball_floor, court_w, court_h, ppm,
                     out / "topdown.png", title="Total",
                     metrics=metrics, half_court=half_court, net_y=net_y)
        first = {tid: [s for s in ss if s["frame"] < half_frame]
                 for tid, ss in filtered.items()}
        first = {k: v for k, v in first.items() if len(v) >= 5}
        save_topdown(first, [b for b in ball_floor if b["frame"] < half_frame],
                     court_w, court_h, ppm,
                     out / "topdown_first_half.png", title="Primera mitad",
                     half_court=half_court, net_y=net_y)
        second = {tid: [s for s in ss if s["frame"] >= half_frame]
                  for tid, ss in filtered.items()}
        second = {k: v for k, v in second.items() if len(v) >= 5}
        save_topdown(second, [b for b in ball_floor if b["frame"] >= half_frame],
                     court_w, court_h, ppm,
                     out / "topdown_second_half.png", title="Segunda mitad",
                     half_court=half_court, net_y=net_y)

    if save_diagnostic:
        save_diagnostic_frame(
            video_path, cal, rejected_counts,
            out / "diagnostic.png", H, ppm, roi_poly=roi_poly,
            filtered_tracks=filtered, ball_detections=ball_clean,
            calibrated=calibrated,
        )
        if pose_enabled:
            save_pose_sample(video_path, filtered,
                              out / "pose_sample.png")

    _compact_scouting = sum(len(ss) for ss in filtered.values()) > 50_000

    def _write_scouting_json():
        metrics["timing"] = _format_timing_summary(
            _frames_read, _t_decode_s, _t_yolo_s, _t_vball_s, _t_rtmpose_s,
            time.perf_counter() - _t0_post,
            _yolo_calls, _vball_calls, _rtmpose_calls,
        )
        with open(out / "scouting_data.json", "w", encoding="utf-8") as f:
            if _compact_scouting:
                json.dump(metrics, f, separators=(",", ":"))
            else:
                json.dump(metrics, f, indent=2)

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
    # Dibuja jugadoras (con tracker_id) + balón sobre las detecciones que CLARA ya
    # calculó, usando sv.Detections + BoxAnnotator/LabelAnnotator + VideoSink. Pura
    # visualización: NO afecta el scouting_data.json (es un output extra que el coach
    # puede ver). annotate_video es defensiva: si supervision falla, el análisis no
    # se ve afectado. Con --no-annotate se omite (útil en partidos 40min @ 60fps).
    _t0_annotate = time.perf_counter()
    if annotate:
        import detections_adapter
        detections_adapter.annotate_video(
            video_path, raw_tracks, ball_track, str(out / "annotated.mp4"))
    else:
        print("[supervision] video anotado omitido (--no-annotate)")
    _annotation_s = time.perf_counter() - _t0_annotate if annotate else 0.0

    # Actualizar post_loop final (incluye birdseye/annotate si corrieron)
    metrics["timing"] = _format_timing_summary(
        _frames_read, _t_decode_s, _t_yolo_s, _t_vball_s, _t_rtmpose_s,
        time.perf_counter() - _t0_post,
        _yolo_calls, _vball_calls, _rtmpose_calls,
    )
    if (birdseye or annotate) and not _compact_scouting:
        with open(out / "scouting_data.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
    _elapsed_s = time.perf_counter() - _prog_t0
    _loop_fps = _frames_read / max(_loop_s, 1e-6)
    _end_fps = _frames_read / max(_elapsed_s, 1e-6)
    predictor = getattr(person_model, "predictor", None)
    vball_session = getattr(vballnet_predictor, "session", None)
    print(f"[rendimiento] {_frames_read} frames · bucle {_loop_fps:.2f} fps · "
          f"con posprocesado {_end_fps:.2f} fps ({_elapsed_s:.3f} s)")
    try:
        (out / "progress.json").write_text(json.dumps({
            "frame": _frames_read,
            "phase": "done",
            "total": total_frames,
            "pct": 100.0,
            "fps_efectivo": round(_end_fps, 2),
            "eta_s": 0,
            "elapsed_s": int(_elapsed_s),
            "elapsed_ms": _elapsed_s * 1000,
            "fps_bucle": round(_loop_fps, 2),
            "annotation_s": _annotation_s,
            "yolo_group_size": yolo_group_size,
            "yolo_cuda_graph": getattr(predictor, "graph", None) is not None,
            "yolo_device": str(getattr(predictor, "device", yolo_device)),
            "yolo_fp16": getattr(getattr(predictor, "model", None), "fp16", None),
            "vballnet_providers": vball_session.get_providers() if vball_session else [],
            "vballnet_dtype": vball_session.get_inputs()[0].type if vball_session else None,
            "vballnet_raw_sha256": _vball_hash,
            "timing_ms_per_frame": metrics["timing"]["ms_per_frame"],
            "timing": metrics["timing"],
        }))
    except OSError:
        pass

    quality_label = ("EXCELENTE" if score >= 80 else
                     "BUENO" if score >= 60 else
                     "REGULAR" if score >= 40 else
                     "BAJO — interpreta con cuidado")

    print(f"\n┌─ Resultado ────────────────────────────")
    print(f"│ Tracks limpios: {len(filtered)} "
          f"(de {n_tracks_before_stitch} crudos → {len(raw_tracks)} tras cosido)")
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
        _pose_res_suffix = f" ({_yolo_name})" if pose_mode == "yolo" else ""
        print(f"│ Pose: {len(pose_stats)} tracks con keypoints{_pose_res_suffix}")
    else:
        print(f"│ Pose: deshabilitado")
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
    print(f"│ Timing (ms/f): decode={_mpf['decode']:.2f} · "
          f"yolo_track={_mpf['yolo_track']:.2f} · "
          f"vballnet={_mpf['vballnet']:.2f} · "
          f"rtmpose={_mpf['rtmpose']:.2f} · "
          f"post_loop={_mpf['post_loop']:.2f}")
    print(f"│")
    print(f"│ ★ CALIDAD: {score}/100 — {quality_label}")
    for k, v in score_breakdown.items():
        print(f"│   {k}: {v}")
    print(f"└────────────────────────────────────────")
    return metrics


def compute_quality_score(tracks, zones, ball_frames, rejected,
                          total_samples, expected_tracks, half_court,
                          ball_frames_evaluated=None):
    """ball_frames: número de frames únicos con al menos una detección de balón.
    ball_frames_evaluated: frames que el detector de balón realmente evaluó —
    denominador correcto para la tasa de balón. Si no se pasa, cae a
    total_samples (compatibilidad)."""
    breakdown = {}
    # Simetrico: premia ACERTAR el numero de jugadoras, no tener "muchas".
    # 48 tracks para 6 jugadoras es tracking roto (espectadores/fragmentos),
    # no 30/30. Penaliza sobre-deteccion tanto como sub-deteccion. La vieja
    # `len/expected*30` topada daba 30/30 a cualquier conteo >= esperado.
    n_tr = len(tracks)
    track_ratio = min(n_tr, expected_tracks) / max(n_tr, expected_tracks, 1)
    track_pts = int(round(30 * track_ratio))
    breakdown["tracks"] = f"{track_pts}/30 ({n_tr} de {expected_tracks})"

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
    if ball_rate >= 0.50:
        ball_pts = 20
    elif ball_rate >= 0.10:
        ball_pts = int(4 + (ball_rate - 0.10) / 0.40 * 16)
    else:
        ball_pts = int(ball_rate / 0.10 * 4)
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
    if tracks and total_samples > 0:
        lengths = sorted((len(s) for s in tracks.values()), reverse=True)
        top = lengths[:expected_tracks]
        persist_ratio = (sum(top) / len(top)) / total_samples
        persist_score = min(1.0, persist_ratio / 0.50)
        # peak_occupancy = pico robusto de identidades simultaneas = percentil 95
        # de cuantas tracks coexisten por frame (robusto a picos de 1 frame por
        # doble deteccion). Anclar contra el #IDs totales mide que fraccion esta
        # justificada por presencia real, sin hardcodear 6v6.
        per_frame = Counter()
        for samples in tracks.values():
            for s in samples:
                per_frame[s["frame"]] += 1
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
    return total, breakdown


def save_topdown(tracks, ball, court_w, court_h, ppm, path,
                 title="", metrics=None, half_court=False, net_y=0.0):
    court_W = int(court_w * ppm)
    court_H = int(court_h * ppm)
    pad = 50
    stats_w = 220 if metrics else 0
    W = court_W + pad * 2 + stats_w
    Hi = court_H + pad * 2 + 60

    img = np.full((Hi, W, 3), 12, dtype=np.uint8)
    cx0, cy0 = pad, pad + 40

    cv2.rectangle(img, (cx0, cy0), (cx0 + court_W, cy0 + court_H),
                  (28, 26, 22), -1)
    cv2.rectangle(img, (cx0, cy0), (cx0 + court_W, cy0 + court_H),
                  PAL_BONE, 2)

    if not half_court:
        cv2.line(img, (cx0, cy0 + court_H // 2),
                 (cx0 + court_W, cy0 + court_H // 2), PAL_OXBLOOD, 3)
        att = int(3 * ppm)
        cv2.line(img, (cx0, cy0 + court_H // 2 - att),
                 (cx0 + court_W, cy0 + court_H // 2 - att), PAL_DARK, 1)
        cv2.line(img, (cx0, cy0 + court_H // 2 + att),
                 (cx0 + court_W, cy0 + court_H // 2 + att), PAL_DARK, 1)
        zones_pos = {
            "A4": (1.5, 7.5), "A3": (4.5, 7.5), "A2": (7.5, 7.5),
            "A5": (1.5, 1.5), "A6": (4.5, 1.5), "A1": (7.5, 1.5),
            "B4": (7.5, 10.5), "B3": (4.5, 10.5), "B2": (1.5, 10.5),
            "B5": (7.5, 16.5), "B6": (4.5, 16.5), "B1": (1.5, 16.5),
        }
    elif net_y is not None and net_y > court_h / 2:
        # Red en el borde de ABAJO (y=court_h): línea de ataque hacia arriba y
        # zonas rotadas 180° respecto al canónico, igual que zone_for_court_pos.
        att = int(3 * ppm)
        cv2.line(img, (cx0, cy0 + court_H), (cx0 + court_W, cy0 + court_H),
                 PAL_OXBLOOD, 3)
        cv2.line(img, (cx0, cy0 + court_H - att),
                 (cx0 + court_W, cy0 + court_H - att), PAL_DARK, 1)
        zones_pos = {
            "A4": (7.5, 7.5), "A3": (4.5, 7.5), "A2": (1.5, 7.5),
            "A5": (7.5, 1.5), "A6": (4.5, 1.5), "A1": (1.5, 1.5),
        }
    else:
        cv2.line(img, (cx0, cy0), (cx0 + court_W, cy0), PAL_OXBLOOD, 3)
        att = int(3 * ppm)
        cv2.line(img, (cx0, cy0 + att), (cx0 + court_W, cy0 + att),
                 PAL_DARK, 1)
        zones_pos = {
            "A4": (1.5, 1.5), "A3": (4.5, 1.5), "A2": (7.5, 1.5),
            "A5": (1.5, 7.5), "A6": (4.5, 7.5), "A1": (7.5, 7.5),
        }

    for zname, (mx, my) in zones_pos.items():
        px = int(cx0 + mx * ppm)
        py = int(cy0 + my * ppm)
        cv2.putText(img, zname, (px - 13, py + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 56, 50), 1)

    overlay = img.copy()
    palette = [(40, 40, 165), (60, 200, 220), (122, 156, 90),
               (198, 154, 60), (208, 100, 200), (100, 100, 250),
               (50, 180, 100), (220, 120, 90), (160, 80, 220),
               (220, 200, 60), (60, 60, 200), (200, 60, 100)]
    for i, (tid, samples) in enumerate(tracks.items()):
        color = palette[i % len(palette)]
        for s in samples:
            px = int(cx0 + s["court_x"] * ppm)
            py = int(cy0 + s["court_y"] * ppm)
            cv2.circle(overlay, (px, py), 4, color, -1)
    img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)

    for b in ball:
        px = int(cx0 + b["court_x"] * ppm)
        py = int(cy0 + b["court_y"] * ppm)
        cv2.circle(img, (px, py), 4, PAL_BALL, 2)

    cv2.putText(img, f"CLARA - {title}", (cx0, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, PAL_BONE, 1)

    leg_y = cy0 + court_H + 25
    cv2.circle(img, (cx0 + 8, leg_y), 4, PAL_OXBLOOD, -1)
    cv2.putText(img, "jugadora", (cx0 + 20, leg_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, PAL_BONE, 1)
    cv2.circle(img, (cx0 + 100, leg_y), 4, PAL_BALL, 2)
    cv2.putText(img, "balon", (cx0 + 112, leg_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, PAL_BONE, 1)

    if metrics and stats_w > 0:
        sx = cx0 + court_W + pad
        sy = cy0
        score = metrics.get("quality_score", 0)
        score_color = (PAL_OK if score >= 60 else
                       PAL_WARN if score >= 40 else PAL_REJECT)
        cv2.putText(img, "CALIDAD", (sx, sy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, PAL_BONE, 1)
        cv2.putText(img, f"{score}/100", (sx, sy + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, score_color, 2)

        lines = [
            "",
            f"Duracion: {metrics['duration_min']:.1f}m",
            f"Tracks: {metrics['filtered_tracks']}",
            f"Balones: {metrics['ball_detections_oncourt']}",
            f"Detector: {metrics.get('ball_detector', '?')}",
            f"Pose: {_format_topdown_pose_label(metrics)}",
        ]
        if metrics.get("half_court"):
            lines.append("MODO: HALF-COURT")
        for i, line in enumerate(lines):
            cv2.putText(img, line, (sx, sy + 50 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, PAL_BONE, 1)

    cv2.imwrite(str(path), img)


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
                          ball_detections=None, calibrated=True):
    cap = cv2.VideoCapture(video_path)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
        ok, frame = cap.read()
        if not ok:
            return
        Hf, Wf = frame.shape[:2]
        corners = cal.get("pixel_corners", []) if cal else []
        if corners:
            pts = np.array(corners, dtype=np.int32)
            cv2.polylines(frame, [pts], True, (60, 220, 230), 2, cv2.LINE_AA)
            for x, y in corners:
                cv2.circle(frame, (int(x), int(y)), 6, (60, 220, 230), -1,
                           cv2.LINE_AA)
        # ROI de zona de juego (verde): todo punto de pie fuera de aquí se descarta.
        if roi_poly is not None:
            cv2.polylines(frame, [roi_poly.reshape(-1, 1, 2)], True,
                          (90, 156, 122), 2, cv2.LINE_AA)
        hor = cal.get("court_horizon_y") if cal else None
        if hor is not None:
            cv2.line(frame, (0, int(hor)), (Wf, int(hor)),
                     (60, 156, 220), 1, cv2.LINE_AA)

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
        hud_lines.append((f"Rechazos: {sum(rejected_counts.values())}",
                          (240, 236, 224), 0.9, 1))
        for reason, count in sorted(rejected_counts.items(), key=lambda kv: -kv[1]):
            hud_lines.append((f"  {reason}: {count}", (100, 210, 255), 0.82, 1))

        base_scale = max(0.55, min(0.95, Hf / 1350.0))
        _draw_hud_box(frame, hud_lines, x0=12, y0=12, font_scale=base_scale)
        cv2.imwrite(str(path), frame)
    finally:
        cap.release()


def save_pose_sample(video_path, filtered_tracks, path):
    """Render frame with skeletons of detected players."""
    try:
        from pose_rtmlib import draw_pose
    except ImportError:
        return

    frame_counts = Counter(
        s["frame"]
        for samples in filtered_tracks.values()
        for s in samples
        if s.get("pose") and s["pose"].get("kp")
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
                        and s.get("pose") and s["pose"].get("kp")):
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
                   help="Embeddings de apariencia (HuggingFace ViT) por jugadora "
                        "para FORTALECER el cosido/re-ID y asignar equipo A/B por "
                        "apariencia. La rama 'color' de equipos usa SigLIP→UMAP→"
                        "KMeans (receta roboflow/sports) repartida iGPU+CPU; el "
                        "gate decide si confiar en el color o caer a 'side'. "
                        "Usa GPU si puedes. Requiere 'pip install transformers' "
                        "(+ umap-learn scikit-learn para el clustering fuerte).")
    p.add_argument("--vit-model", default="google/siglip-base-patch16-224",
                   help="Modelo de apariencia (HuggingFace). Default "
                        "google/siglip-base-patch16-224 (SigLIP, receta "
                        "roboflow/sports, reparto iGPU+CPU en 2 workers). Un "
                        "modelo con 'siglip' en el nombre usa esa ruta; "
                        "cualquier otro (p.ej. facebook/dinov2-small) usa el ViT "
                        "de token CLS de vit_processor.")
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
    p.add_argument("--person-model",
                   default=None,
                   help="Pesos YOLO de detección de jugadoras "
                        "(default: $CLARA_YOLO_MODEL o yolo26m.pt; con --pose yolo: yolo26x-pose.pt)")
    p.add_argument("--ball-conf", type=float, default=0.10,
                   help="Confianza mínima de detección de balón (default 0.10)")
    p.add_argument("--min-track-samples", type=int, default=15,
                   help="Mínimo de samples para que un track sobreviva el "
                        "filtrado (default 15 = histórico). Palanca de régimen "
                        "chico (R3) — bajar solo con A/B; con default la "
                        "run_signature queda idéntica a versiones previas")
    p.add_argument("--ball-detector", choices=["yolo", "vballnet"], default="yolo",
                   help="Detector de balón: yolo (clase 32 del base, o "
                        "--ball-model) o vballnet (motion-based, requiere "
                        "--vballnet-model)")
    p.add_argument("--ball-model", default=None,
                   help="Modelo YOLO custom de balón (.pt). Si no existe la "
                        "ruta, CLARA aborta (antes lo saltaba en silencio).")
    p.add_argument("--vballnet-model", default=None,
                   help="Modelo VballNet (.onnx) para --ball-detector vballnet")
    p.add_argument("--vballnet-stride", type=int, default=1,
                   help="Submuestreo del buffer de VballNet (1=todos los frames). "
                        "Subir a 2-3 reduce RAM e inferencias en clips largos a "
                        "costa de recall.")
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
    p.add_argument("--pose", choices=["none", "rtmlib", "yolo"], default="none",
                   help="Keypoints por jugadora: yolo (single-pass YOLO-pose COCO-17, "
                        "recomendado en GPU), rtmlib (RTMPose 17 pts COCO, fallback A/B) "
                        "o none (default, solo bounding boxes)")
    p.add_argument("--pose-mode",
                   choices=["lightweight", "balanced", "performance"],
                   default="balanced",
                   help="Calidad del modelo RTMPose (solo --pose rtmlib): "
                        "lightweight (rtmpose-s), balanced (rtmpose-m 256x192, default) "
                        "o performance (rtmpose-x 384x288, máxima precisión en GPU)")
    p.add_argument("--pose-stride", type=int, default=1,
                   help="Extrae pose 1 de cada N muestras procesadas "
                        "(default 1 = todas). Mantiene YOLO tracking y VballNet "
                        "a tasa completa.")
    p.add_argument("--identify", action="store_true",
                   help="Identifica a cada jugadora por su número de jersey: "
                        "cascade PARSeq-small (rápido) → GLM-OCR (adjudicador), "
                        "votación por track contra el roster. Reusa los IDs de "
                        "ByteTrack y, con --pose yolo/rtmlib, el recorte cropeado por "
                        "pose. Pesado en CPU: sube --id-stride / --stride.")
    p.add_argument("--roster", default=None,
                   help="roster.json {num: nombre} para --identify (conjunto "
                        "cerrado: sólo se nombran y cuentan esos números; las "
                        "rivales quedan anónimas). Sin esto: open-set (descubre "
                        "todos los dorsales 1-99 y los nombra #N).")
    p.add_argument("--id-engine", choices=["cascade", "parseq", "glm"],
                   default="cascade",
                   help="motor OCR de --identify: cascade (PARSeq-small + "
                        "GLM-OCR, default), parseq (sólo PARSeq) o glm (sólo "
                        "GLM-OCR). El cascade degrada con gracia si falta uno.")
    p.add_argument("--id-stride", type=int, default=1,
                   help="corre el OCR de jersey 1 de cada N muestras procesadas "
                        "(además de --stride). Súbelo para abaratar en CPU.")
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
                   help="Resolución de detección de personas (YOLO). Default: "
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
                   help="Desactiva el prior FÍSICO de píxeles (gate de outliers "
                        "drag+Magnus, ball_trajectory_physics) que corre antes del "
                        "Kalman del balón. Por defecto está ACTIVO.")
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
                          default=False,
                          help="Ejecuta YOLO en FP16 (Tensor Cores) solo cuando corre en CUDA. "
                               "VballNet y RTMPose permanecen en FP32.")
    half_grp.add_argument("--no-yolo-half", dest="yolo_half", action="store_false",
                          help="Desactiva FP16 en YOLO (fuerza FP32 incluso en CUDA).")
    p.add_argument("--yolo-group-size", type=int, default=1,
                   help="Agrupa 1–16 cuadros consecutivos de YOLO26-pose. 1 conserva la ruta original. "
                        "Con 4 se solapa la analítica y se usa CUDA Graph si pasa la verificación.")
    a = p.parse_args()
    # El reparto iGPU+CPU es OBLIGATORIO. Si se pidió correr SOLO en CPU
    # (--no-gpu / --device cpu / CLARA_DEVICE=cpu), aborta con un mensaje claro
    # ANTES de cargar nada: CLARA no arranca en solo-CPU.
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
            ball_detector=a.ball_detector,
            ball_model_path=a.ball_model,
            vballnet_model=a.vballnet_model,
            vballnet_stride=a.vballnet_stride,
            vballnet_threshold=a.vballnet_threshold,
            vballnet_cache=not a.no_vballnet_cache,
            pose_mode=a.pose,
            pose_quality=a.pose_mode,
            pose_stride=a.pose_stride,
            court_model=a.court_model,
            court_seg_model=a.court_seg_model,
            court_sam=a.court_sam,
            vit=a.vit,
            vit_model=a.vit_model,
            identify=a.identify,
            roster_path=a.roster,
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
            yolo_half=a.yolo_half, yolo_group_size=a.yolo_group_size)
    except device_utils.NoAcceleratorError as e:
        # Reparto iGPU+CPU obligatorio pero sin GPU utilizable: mensaje accionable
        # (qué instalar) y salida no-cero, en vez de un traceback.
        print(f"\n{e}")
        raise SystemExit(2)
