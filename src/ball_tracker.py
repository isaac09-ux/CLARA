"""
ball_tracker.py
===============

Implementación de Filtro de Kalman para el seguimiento y optimización de la
trayectoria del balón en CLARA. Maneja oclusiones y suaviza ruido.

v0.8.1 — correcciones de auditoría:
  - process_noise subido de 1e-2 → 5e-1 (el voleibol es alta aceleración;
    ruido bajo borraba los picos que touch_machine necesita para detectar
    toques).
  - MAX_MISSED_FRAMES = 15: si el balón desaparece más de 15 frames (0.5 s
    a 30 fps), se deja de interpolar. Evita trayectorias fantasma en gaps
    grandes (lesión, cambio de set).
  - conf interpolada proporcional al gap: un frame pegado a una detección
    real recibe conf ~0.9; uno en el fondo del gap recibe ~0.3.
  - Eliminado self.history (atributo muerto que sólo consumía RAM).

v0.8.2 — CONCLUSIONES de la investigación "hardening del Kalman" (jun 2026,
validado con ground-truth de toques sobre Test1_clip). LEER antes de tocar
PROCESS_NOISE o de "desacoplar" touch_machine de la señal filtrada:

  (a) PROCESS_NOISE alto NO mejora la detección de toques. touch_machine ya
      re-suaviza por su cuenta (SMOOTH_WINDOW=3) y umbral por percentil +
      prominencia, así que es robusto al nivel de suavizado del Kalman: con la
      señal CRUDA (sin filtro) salen ~igual o MENOS toques, no más (el jitter
      en la 2ª derivada se auto-normaliza por el umbral de percentil). Subir Q
      a 5e-1 fue para no aplanar picos, pero su efecto MEDIDO en los toques es
      marginal. => Bajar Q es SEGURO, pero solo aporta a la VISUALIZACIÓN
      (trayectoria más limpia), NO a los toques.

  (b) NO desacoplar touch_machine para que lea las detecciones CRUDAS. Medido:
      es PÉRDIDA NETA de recall (81% → 56% sobre toques reales). La
      interpolación del Kalman RECUPERA toques reales durante oclusiones que el
      crudo se pierde; la precisión NO mejora (24% → 23%). El Kalman ayuda —
      déjalo alimentando a touch_machine.

  (c) El cuello de botella de los toques es detect_touches (touch_machine), NO
      este filtro: ~24% de precisión (3 de cada 4 "toques" no son contactos
      reales), por igual en frames reales que interpolados — así que los
      "artefactos de re-adquisición" del Kalman no son peores que el resto.
      [El 24% absoluto es incierto: etiquetado por modelo sobre footage de
      scouting diminuto y con criterio estricto; lo robusto es lo RELATIVO.]
      Atacarlo es OTRA investigación (gate espacial más estricto / event-
      spotting tipo T-DEED / repensar el heurístico de picos), no tocar aquí.
"""

import math
import numpy as np
import cv2

# ─── Perillas del Kalman ─────────────────────────────────────────────
MAX_MISSED_FRAMES = 15       # frames consecutivos sin detección antes de rendirse
PROCESS_NOISE = 5e-1         # ruido de proceso (alto = reacciona rápido a quiebres)
MEASUREMENT_NOISE = 1e-1     # ruido de medición (mismo que antes)
INIT_ERROR = 1.0             # covarianza inicial


class BallKalmanTracker:
    def __init__(self, dt=1.0, process_noise=PROCESS_NOISE,
                 measurement_noise=MEASUREMENT_NOISE, error_init=INIT_ERROR,
                 max_missed=MAX_MISSED_FRAMES):
        """
        Filtro de Kalman 2D de velocidad constante.
        Estado: [x, y, vx, vy]
        """
        self.kf = cv2.KalmanFilter(4, 2)

        # Matriz de Transición de Estado (A)
        self.kf.transitionMatrix = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], np.float32)

        # Matriz de Medición (H)
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], np.float32)

        # Ruido de Proceso (Q) — ALTO para reaccionar a quiebres de voleibol.
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise

        # Ruido de Medición (R)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise

        # Covarianza de Error Inicial (P)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * error_init

        self.initialized = False
        self.missed_frames = 0
        self.max_missed = max_missed

    def update(self, x, y):
        """Actualiza el filtro con una nueva medición."""
        measurement = np.array([[np.float32(x)], [np.float32(y)]])

        if not self.initialized:
            self.kf.statePost = np.array([[np.float32(x)], [np.float32(y)],
                                          [0], [0]], np.float32)
            self.initialized = True
            return float(x), float(y)

        self.kf.predict()
        estimate = self.kf.correct(measurement)
        self.missed_frames = 0
        return float(estimate[0, 0]), float(estimate[1, 0])

    def predict(self):
        """Predice la posición cuando no hay medición (interpolación).
        Retorna (None, None) si se excedió MAX_MISSED_FRAMES."""
        if not self.initialized:
            return None, None

        self.missed_frames += 1
        if self.missed_frames > self.max_missed:
            return None, None

        estimate = self.kf.predict()
        self.kf.statePost = estimate
        return float(estimate[0, 0]), float(estimate[1, 0])

    @property
    def gap_frames(self):
        """Número de frames consecutivos sin detección real."""
        return self.missed_frames


class BallTrajectoryOptimizer:
    """Orquestador de alto nivel para el tracking del balón."""

    def __init__(self, fps=30, max_missed=None):
        if max_missed is None:
            # 0.5 s de tolerancia a oclusiones (15 frames a 30 fps, 30 a 60 fps),
            # con piso histórico de MAX_MISSED_FRAMES (15) para compatibilidad.
            max_missed = max(MAX_MISSED_FRAMES, int(round(0.5 * fps)))
        self.tracker = BallKalmanTracker(dt=1.0 / fps, max_missed=max_missed)

    def process(self, frame_idx, x, y):
        """
        Procesa una detección o ausencia de ella.
        Si x/y son None, interpola (hasta MAX_MISSED_FRAMES).
        """
        if x is not None and y is not None:
            nx, ny = self.tracker.update(x, y)
            return {"frame": frame_idx, "x": nx, "y": ny,
                    "is_interpolated": False, "gap_frames": 0}
        else:
            nx, ny = self.tracker.predict()
            if nx is None:
                return {"frame": frame_idx, "x": None, "y": None,
                        "is_interpolated": True,
                        "gap_frames": self.tracker.gap_frames}
            return {"frame": frame_idx, "x": nx, "y": ny,
                    "is_interpolated": True,
                    "gap_frames": self.tracker.gap_frames}


def _interpolation_confidence(gap_frames, min_conf=0.25, max_conf=0.90,
                              half_life=3.0):
    """Confianza de un frame interpolado: decaimiento exponencial con el gap.

    Un frame a 1 frame de distancia de una detección real → conf ~0.80.
    Un frame a gap_frames=10 de distancia → conf ~0.25 (mínimo).

    NOTA (Fase 2): esta salida cae en ball_track["conf"] y touch_machine la usa
    SÓLO como desempate por-frame en reconstruct_ball (elegir la detección de
    mayor conf cuando hay varias en el mismo frame). NO se propaga al toque ni se
    convierte en contact_confidence, así que NO se compone con la penalización por
    gap de touch_gate (son cantidades distintas; no hay doble penalización).
    """
    if gap_frames <= 0:
        return 1.0
    decay = 0.5 ** (gap_frames / half_life)
    return round(max(min_conf, min(max_conf, decay)), 3)


def _bounded_predictions(points, fps, width):
    """Fill brief, bracketed gaps only. Do not extrapolate into a pause.

    Both endpoints must be real. Interpolate between them, not along the
    incoming velocity past a possible contact. Reject implausible speed.
    """
    left = None
    pending = []
    for point in points:
        if point["is_interpolated"]:
            pending.append(point)
            continue
        if left is not None and pending:
            dt = point["frame"] - left["frame"]
            dx = point["img_x"] - left["img_x"]
            dy = point["img_y"] - left["img_y"]
            if (dt == len(pending) + 1 and dt <= max(2, round(.15 * fps))
                    and np.hypot(dx, dy) * fps <= 3.5 * width * dt):
                for p in pending:
                    u = (p["frame"] - left["frame"]) / dt
                    p["img_x"] = left["img_x"] + u * dx
                    p["img_y"] = left["img_y"] + u * dy
                    yield p
        pending.clear()
        yield point
        left = point


def _inv3x3_sym(a00, a01, a02, a11, a12, a22):
    """Inversa analítica de matriz simétrica 3x3; None si es mal condicionada."""
    c00 = a11 * a22 - a12 * a12
    c01 = -(a01 * a22 - a12 * a02)
    c02 = a01 * a12 - a11 * a02
    c11 = a00 * a22 - a02 * a02
    c12 = -(a00 * a12 - a01 * a02)
    c22 = a00 * a11 - a01 * a01
    det = a00 * c00 + a01 * c01 + a02 * c02
    frob2 = a00 * a00 + a11 * a11 + a22 * a22 + 2.0 * (a01 * a01 + a02 * a02 + a12 * a12)
    if frob2 <= 0.0 or det <= 1e-12 * (frob2 * math.sqrt(frob2)):
        return None
    inv_det = 1.0 / det
    return (
        c00 * inv_det, c01 * inv_det, c02 * inv_det,
        c11 * inv_det, c12 * inv_det, c22 * inv_det,
    )


def _filter_ball_bounded_parabolic(det_map, fps, frame_width):
    """Ruta de producción sin lag causal (cuando se conoce `frame_width`):

    1. Suavizado cuadrático local 5-pt (Savitzky-Golay sin lag) SOLO en tramos
       lisos de vuelo (guarda estricta anti-contacto para no borrar vértices).
    2. Puentes acotados entre dos mediciones reales cercanas (`<= 0.15 * fps`):
       usa parábola local consistente con gravedad y anclada en ambos extremos
       cuando existe soporte bilateral limpio (`>= 2` puntos por lado), cayendo
       a interpolación lineal si falta soporte o hay un contacto en el hueco.
    """
    frames = sorted(det_map)
    n = len(frames)
    xs = [float(det_map[f][0]) for f in frames]
    ys = [float(det_map[f][1]) for f in frames]
    sx = list(xs)
    sy = list(ys)

    fps_f = float(fps) if (fps and fps > 0) else 30.0
    width_f = float(frame_width)
    max_step = max(2, int(round(0.08 * fps_f)))
    smooth_guard = max(3.5, 0.0022 * width_f)

    # 1) Suavizado cuadrático local 5-pt sin lag en interiores de vuelo limpio
    for i in range(2, n - 2):
        f0, f1, f2, f3, f4 = frames[i - 2], frames[i - 1], frames[i], frames[i + 1], frames[i + 2]
        if (f1 - f0 > max_step or f2 - f1 > max_step
                or f3 - f2 > max_step or f4 - f3 > max_step):
            continue
        t0, t1, t3, t4 = f0 - f2, f1 - f2, f3 - f2, f4 - f2
        inv_s = 1.0 / max(-t0, t4, 1)
        u0, u1, u3, u4 = t0 * inv_s, t1 * inv_s, t3 * inv_s, t4 * inv_s
        q0, q1, q3, q4 = u0 * u0, u1 * u1, u3 * u3, u4 * u4
        s1 = u0 + u1 + u3 + u4
        s2 = q0 + q1 + q3 + q4
        s3 = u0 * q0 + u1 * q1 + u3 * q3 + u4 * q4
        s4 = q0 * q0 + q1 * q1 + q3 * q3 + q4 * q4
        inv = _inv3x3_sym(5.0, s1, s2, s2, s3, s4)
        if inv is None:
            continue
        i00, i01, i02, i11, i12, i22 = inv
        x0, x1, x2, x3, x4 = xs[i - 2], xs[i - 1], xs[i], xs[i + 1], xs[i + 2]
        y0, y1, y2, y3, y4 = ys[i - 2], ys[i - 1], ys[i], ys[i + 1], ys[i + 2]
        bx0 = x0 + x1 + x2 + x3 + x4
        bx1 = u0 * x0 + u1 * x1 + u3 * x3 + u4 * x4
        bx2 = q0 * x0 + q1 * x1 + q3 * x3 + q4 * x4
        by0 = y0 + y1 + y2 + y3 + y4
        by1 = u0 * y0 + u1 * y1 + u3 * y3 + u4 * y4
        by2 = q0 * y0 + q1 * y1 + q3 * y3 + q4 * y4

        cx0 = i00 * bx0 + i01 * bx1 + i02 * bx2
        cx1 = i01 * bx0 + i11 * bx1 + i12 * bx2
        cx2 = i02 * bx0 + i12 * bx1 + i22 * bx2
        cy0 = i00 * by0 + i01 * by1 + i02 * by2
        cy1 = i01 * by0 + i11 * by1 + i12 * by2
        cy2 = i02 * by0 + i12 * by1 + i22 * by2

        if (math.hypot(x2 - cx0, y2 - cy0) <= smooth_guard
                and math.hypot(x0 - (cx0 + cx1 * u0 + cx2 * q0), y0 - (cy0 + cy1 * u0 + cy2 * q0)) <= smooth_guard
                and math.hypot(x1 - (cx0 + cx1 * u1 + cx2 * q1), y1 - (cy0 + cy1 * u1 + cy2 * q1)) <= smooth_guard
                and math.hypot(x3 - (cx0 + cx1 * u3 + cx2 * q3), y3 - (cy0 + cy1 * u3 + cy2 * q3)) <= smooth_guard
                and math.hypot(x4 - (cx0 + cx1 * u4 + cx2 * q4), y4 - (cy0 + cy1 * u4 + cy2 * q4)) <= smooth_guard):
            sx[i] = cx0
            sy[i] = cy0

    # 2) Emitir mediciones reales y puentear únicamente huecos cortos entre reales
    max_gap_dt = max(2, int(round(0.15 * fps_f)))
    half_life = 3.0 * max(1.0, fps_f / 30.0)
    max_speed = 3.5 * width_f
    parab_rms_lim = max(4.5, 0.003 * width_f)
    out = []

    for i in range(n):
        f_i = frames[i]
        _, _, conf, area, peak = det_map[f_i]
        out.append({
            "frame": f_i,
            "img_x": sx[i],
            "img_y": sy[i],
            "is_interpolated": False,
            "conf": conf,
            "gap_frames": 0,
            "area": area,
            "peak": peak,
        })
        if i + 1 >= n:
            break
        dt = frames[i + 1] - f_i
        if dt <= 1 or dt > max_gap_dt:
            continue
        dx = sx[i + 1] - sx[i]
        dy = sy[i + 1] - sy[i]
        if math.hypot(dx, dy) * fps_f > max_speed * dt:
            continue

        use_parab = False
        cx2 = cy2 = 0.0
        if i >= 1 and i + 2 < n:
            f_next = frames[i + 1]
            span = 3 * dt
            a_u = []
            a_x = []
            a_y = []
            n_l = 0
            n_r = 0
            inv_dt = 1.0 / float(dt)
            for j in range(max(0, i - 2), min(n, i + 4)):
                fj = frames[j]
                if f_i - span <= fj <= f_next + span:
                    a_u.append((fj - f_i) * inv_dt)
                    a_x.append(sx[j])
                    a_y.append(sy[j])
                    if fj <= f_i:
                        n_l += 1
                    if fj >= f_next:
                        n_r += 1
            if len(a_u) >= 4 and n_l >= 2 and n_r >= 2:
                s0 = float(len(a_u))
                s1 = s2 = s3 = s4 = bx0 = bx1 = bx2 = by0 = by1 = by2 = 0.0
                for uj, xj, yj in zip(a_u, a_x, a_y):
                    u2 = uj * uj
                    s1 += uj
                    s2 += u2
                    s3 += uj * u2
                    s4 += u2 * u2
                    bx0 += xj
                    bx1 += uj * xj
                    bx2 += u2 * xj
                    by0 += yj
                    by1 += uj * yj
                    by2 += u2 * yj
                inv = _inv3x3_sym(s0, s1, s2, s2, s3, s4)
                if inv is not None:
                    i00, i01, i02, i11, i12, i22 = inv
                    px0 = i00 * bx0 + i01 * bx1 + i02 * bx2
                    px1 = i01 * bx0 + i11 * bx1 + i12 * bx2
                    px2 = i02 * bx0 + i12 * bx1 + i22 * bx2
                    py0 = i00 * by0 + i01 * by1 + i02 * by2
                    py1 = i01 * by0 + i11 * by1 + i12 * by2
                    py2 = i02 * by0 + i12 * by1 + i22 * by2
                    sse = 0.0
                    for uj, xj, yj in zip(a_u, a_x, a_y):
                        u2 = uj * uj
                        rx = xj - (px0 + px1 * uj + px2 * u2)
                        ry = yj - (py0 + py1 * uj + py2 * u2)
                        sse += rx * rx + ry * ry
                    rms = math.sqrt(sse / s0)
                    # Guarda gravitatoria: evitar parábolas acelerando hacia arriba
                    if rms <= parab_rms_lim and py2 >= -0.08 * dt * dt:
                        use_parab = True
                        cx2, cy2 = px2, py2

        inv_dt = 1.0 / float(dt)
        for k in range(1, dt):
            uk = k * inv_dt
            if use_parab:
                bend = uk * (uk - 1.0)
                px = sx[i] + uk * dx + cx2 * bend
                py = sy[i] + uk * dy + cy2 * bend
            else:
                px = sx[i] + uk * dx
                py = sy[i] + uk * dy
            out.append({
                "frame": f_i + k,
                "img_x": px,
                "img_y": py,
                "is_interpolated": True,
                "conf": _interpolation_confidence(k, half_life=half_life),
                "gap_frames": k,
                "area": None,
                "peak": None,
            })
    return out


def filter_ball_detections(detections, fps=30, *, frame_width=None):
    """
    Toma una lista de detecciones crudas y devuelve la trayectoria suavizada/interpolada.
    detections: list of dicts with 'frame', 'img_x', 'img_y'

    Con frame_width aplica suavizado cuadrático local sin lag (con guarda de
    contactos) y puentes parabólicos/lineales acotados entre dos mediciones
    reales cercanas, sin extrapolar hacia pausas. Sin frame_width conserva el
    contrato previo del Kalman con MAX_MISSED_FRAMES.
    """
    if not detections:
        return []

    detections.sort(key=lambda d: d['frame'])

    # Una detección por frame: gana la de MAYOR confianza (determinista).
    det_map = {}
    for d in detections:
        f = d['frame']
        c = d.get('conf', 1.0)
        if f not in det_map or c > det_map[f][2]:
            det_map[f] = (d['img_x'], d['img_y'], c, d.get('area'), d.get('peak'))

    if frame_width:
        return _filter_ball_bounded_parabolic(det_map, fps, frame_width)

    start_f = detections[0]['frame']
    end_f = detections[-1]['frame']
    optimizer = BallTrajectoryOptimizer(fps=fps)
    half_life = 3.0 * max(1.0, float(fps) / 30.0)
    smoothed = []

    for f in range(start_f, end_f + 1):
        if f in det_map:
            x, y, conf, area, peak = det_map[f]
            res = optimizer.process(f, x, y)
            res['conf'] = conf
        else:
            res = optimizer.process(f, None, None)
            if res['x'] is None:
                continue  # gap demasiado grande → no interpolamos
            gap = res.get('gap_frames', 1)
            res['conf'] = _interpolation_confidence(gap, half_life=half_life)
            area, peak = None, None

        smoothed.append({
            "frame": res['frame'],
            "img_x": res['x'],
            "img_y": res['y'],
            "is_interpolated": res['is_interpolated'],
            "conf": res['conf'],
            "gap_frames": res.get('gap_frames', 0),
            "area": area,
            "peak": peak,
        })

    return smoothed
