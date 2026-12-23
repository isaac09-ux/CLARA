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


def filter_ball_detections(detections, fps=30, *, frame_width=None):
    """
    Toma una lista de detecciones crudas y devuelve la trayectoria suavizada/interpolada.
    detections: list of dicts with 'frame', 'img_x', 'img_y'

    Con frame_width se exigen dos mediciones cercanas para rellenar y se
    reinicia el estimador al reaparecer tras un hueco largo. Sin frame_width,
    se conserva el contrato previo de MAX_MISSED_FRAMES, aplicado por
    BallKalmanTracker.predict() cuando devuelve (None, None) (el bucle de abajo
    descarta ese frame con `continue`). El antiguo parámetro `max_gap=10` era una
    perilla MUERTA:
    ningún llamador lo pasaba y el cuerpo de la función nunca lo leía: sólo
    sugería un segundo corte que no existía. Eliminado para no tener dos perillas
    que aparenten controlar lo mismo.
    """
    if not detections:
        return []

    detections.sort(key=lambda d: d['frame'])
    start_f = detections[0]['frame']
    end_f = detections[-1]['frame']

    # Una detección por frame: si hay varias (balón real + globo/luz), gana la de
    # MAYOR confianza (determinista) — antes el dict se quedaba con la última,
    # perdiendo silenciosamente la mejor.
    # Llevamos también area/peak del heatmap (señal de tamaño/deformación del
    # balón en el contacto) cuando vienen de VballNet. Sólo existen en frames
    # REALES; en los interpolados por el Kalman van como None.
    det_map = {}
    for d in detections:
        f = d['frame']
        c = d.get('conf', 1.0)
        if f not in det_map or c > det_map[f][2]:
            det_map[f] = (d['img_x'], d['img_y'], c, d.get('area'), d.get('peak'))

    optimizer = BallTrajectoryOptimizer(fps=fps)
    half_life = 3.0 * max(1.0, float(fps) / 30.0)
    smoothed = []

    for f in range(start_f, end_f + 1):
        if f in det_map:
            x, y, conf, area, peak = det_map[f]
            if frame_width and optimizer.tracker.gap_frames >= round(.15 * fps):
                optimizer = BallTrajectoryOptimizer(fps=fps)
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

    if frame_width:
        return list(_bounded_predictions(smoothed, fps, frame_width))
    return smoothed
