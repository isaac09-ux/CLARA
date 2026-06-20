"""court_constants.py — Fuente única de verdad (SoT) de la geometría de cancha
de PRODUCCIÓN de CLARA + el gate geométrico de calibración.

CONVENCIÓN DE PRODUCCIÓN  (la de setup_calibration / sam_court_calibration /
clara.py — NO la de src/court/court_geometry.py):

  - `homography_matrix` mapea PÍXELES de imagen → topdown px = metros · ppm.
    (clara.py hace project(H, x, y) y divide / ppm para obtener metros.)
  - Ejes en metros: x ∈ [0, COURT_W];  y ∈ [0, court_l]  con
        y = 0          → línea de fondo LEJANA  (lejos de la cámara)
        y = court_l    → línea de fondo CERCANA (cerca de la cámara)
  - Esquinas (pixel_corners / canónicas) en orden [TL, TR, BR, BL] =
        [lejana-izq, lejana-der, cercana-der, cercana-izq].

OJO — DOS SISTEMAS DE COORDENADAS A PROPÓSITO:
  src/court/court_geometry.py usa OTRA convención (render FIVB: lado A en y=0,
  zonas enteras 1-6). Las dos NO deben mezclarse ni "unificarse": hacerlo
  reintroduce el bug y=0-vs-y=court_h. Este módulo es SOLO el pipeline.
"""
from __future__ import annotations

import numpy as np
import cv2

# --- Dimensiones FIVB (metros) ----------------------------------------------
COURT_W = 9.0           # ancho (línea de fondo) → eje x, igual en media y completa
FULL_COURT_L = 18.0     # largo cancha completa → eje y
HALF_COURT_L = 9.0      # largo media cancha (minivoleibol)
NET_Y_FULL = 9.0        # red al centro en cancha completa
ATTACK_OFFSET = 3.0     # línea de ataque a 3 m de la red


def expected_length(half_court: bool) -> float:
    """Largo canónico en metros según media/completa."""
    return HALF_COURT_L if half_court else FULL_COURT_L


def canonical_corners(court_l: float = FULL_COURT_L) -> np.ndarray:
    """4 esquinas canónicas en METROS, orden [TL, TR, BR, BL] =
    [lejana-izq, lejana-der, cercana-der, cercana-izq]."""
    court_l = float(court_l)
    return np.array([[0.0, 0.0],
                     [COURT_W, 0.0],
                     [COURT_W, court_l],
                     [0.0, court_l]], dtype=np.float64)


def to_clara_corners(corners) -> np.ndarray:
    """Normaliza 4 puntos de imagen al orden [TL, TR, BR, BL] por POSICIÓN en
    imagen (arriba=lejana, abajo=cercana), con la misma regla suma/resta que
    usan SAM (sam_court_calibration ~608) y court_segmentation. Acepta cualquier
    orden/rotación de entrada."""
    c = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    s = c.sum(axis=1)        # x + y
    d = c[:, 0] - c[:, 1]    # x - y
    return np.array([c[np.argmin(s)],   # TL = lejana-izq  (min x+y)
                     c[np.argmax(d)],   # TR = lejana-der  (max x-y)
                     c[np.argmax(s)],   # BR = cercana-der (max x+y)
                     c[np.argmin(d)]],  # BL = cercana-izq (min x-y)
                    dtype=np.float64)


def project(H, pts) -> np.ndarray:
    """Aplica la homografía H a (N,2) → (N,2)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, np.asarray(H, dtype=np.float64))
    return out.reshape(-1, 2)


# ---------------------------------------------------------------------------
# Plantilla de líneas de cancha + alineación (señal geométrica HONESTA).
# Generalizado desde sam_court_calibration.line_alignment para soportar media
# cancha (red en un borde) y completa (red al centro).
# ---------------------------------------------------------------------------
def court_template_lines(court_l: float = FULL_COURT_L, net_y=None):
    """Marcas de cancha en METROS canónicos: lista de (p0, p1, tag) con tag en
    {'boundary','interior'}. Las interiores (red/ataque) NO se usan para ajustar
    la homografía → son la señal de validación honesta.

    net_y:
      - None o ≈court_l/2 → cancha COMPLETA: red al centro + 2 líneas de ataque.
      - 0.0 o court_l     → MEDIA cancha: red en ese borde + 1 línea de ataque a
        3 m hacia el interior. (La orientación de la red desambigua el cuadrado
        9×9 — ver A3 en clara.validate_calibration.)
    """
    court_l = float(court_l)
    cw = COURT_W
    L: list[tuple] = [
        ((0.0, 0.0), (cw, 0.0), "boundary"),
        ((cw, 0.0), (cw, court_l), "boundary"),
        ((cw, court_l), (0.0, court_l), "boundary"),
        ((0.0, court_l), (0.0, 0.0), "boundary"),
    ]
    full = net_y is None or abs(float(net_y) - court_l / 2.0) < 1e-6
    if full:
        cy = court_l / 2.0
        L.append(((0.0, cy), (cw, cy), "interior"))               # red (centro)
        for ay in (cy - ATTACK_OFFSET, cy + ATTACK_OFFSET):       # 2 ataques
            if 0.0 < ay < court_l:
                L.append(((0.0, ay), (cw, ay), "interior"))
    else:
        ny = float(net_y)
        ay = ny + ATTACK_OFFSET if ny <= court_l / 2.0 else ny - ATTACK_OFFSET
        if 0.0 < ay < court_l:
            L.append(((0.0, ay), (cw, ay), "interior"))           # 1 ataque
    return [(np.array(p0, np.float64), np.array(p1, np.float64), tag)
            for p0, p1, tag in L]


def line_alignment(image, H_c2i, court_l: float = FULL_COURT_L, net_y=None,
                   band: int = 7, samples: int = 200) -> dict:
    """Fracción de la longitud de las líneas-plantilla proyectadas que cae sobre
    un borde de Canny. Devuelve {'boundary','interior','overall'} ∈ [0,1].

    H_c2i mapea METROS de cancha → píxeles de imagen. 'interior' es el gate
    significativo (esas líneas no se usaron para ajustar H).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(gray, 50, 150)
    if band > 1:
        edges = cv2.dilate(edges, np.ones((band, band), np.uint8))
    h, w = edges.shape[:2]

    def score_line(p0, p1):
        pts_img = project(H_c2i, np.linspace(p0, p1, samples))
        hits = inb = 0
        for x, y in pts_img:
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < w and 0 <= yi < h:
                inb += 1
                if edges[yi, xi] > 0:
                    hits += 1
        return (hits / inb) if inb >= samples * 0.5 else None

    by_tag = {"boundary": [], "interior": []}
    for p0, p1, tag in court_template_lines(court_l, net_y):
        s = score_line(p0, p1)
        if s is not None:
            by_tag[tag].append(s)

    def avg(xs):
        return round(float(np.mean(xs)), 3) if xs else 0.0
    b, i = avg(by_tag["boundary"]), avg(by_tag["interior"])
    return {"boundary": b, "interior": i,
            "overall": avg(by_tag["boundary"] + by_tag["interior"])}


# ---------------------------------------------------------------------------
# Gate geométrico
# ---------------------------------------------------------------------------
def _court_to_image_H(H_i2c, ppm):
    """De la homografía de la cal (imagen → topdown px = metros·ppm) deriva la
    homografía METROS de cancha → imagen, para line_alignment.
    metros --(×ppm)--> topdown px --(inv H)--> imagen."""
    H_i2c = np.asarray(H_i2c, np.float64)
    Hinv = np.linalg.inv(H_i2c)                 # topdown px → imagen
    S = np.diag([float(ppm), float(ppm), 1.0])  # metros → topdown px
    return Hinv @ S


def measure_reprojection_error(H, pixel_corners, court_size_m, ppm,
                               allowed_ks=None) -> float:
    """Error de reproyección en PÍXELES de imagen entre las esquinas canónicas
    (metros·ppm proyectadas a imagen por inv(H)) y `pixel_corners`.

    H mapea imagen → topdown px (metros·ppm). Devuelve el MENOR error máximo
    sobre las rotaciones cíclicas permitidas `allowed_ks` ⊆ {0,1,2,3} (la
    ambigüedad de orden de las 4 esquinas); por defecto las 4. Para MEDIA cancha
    el cuadrado 9×9 tiene simetría rotacional de 4 y la reproyección sola NO
    desambigua una cal rotada 90° — el llamador debe restringir `allowed_ks` a la
    rotación consistente con la red (A3). Devuelve np.inf si H no es invertible
    o los datos son inválidos.
    """
    H = np.asarray(H, np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return float("inf")
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return float("inf")
    try:
        court_l = float(court_size_m[1])
    except (TypeError, IndexError):
        return float("inf")
    canon_px = canonical_corners(court_l) * float(ppm)     # topdown px
    pred_img = project(Hinv, canon_px)                     # → imagen, orden [TL,TR,BR,BL]
    pc = np.asarray(pixel_corners, np.float64).reshape(-1, 2)
    if pc.shape[0] != 4 or not np.all(np.isfinite(pred_img)):
        return float("inf")
    ks = tuple(allowed_ks) if allowed_ks is not None else (0, 1, 2, 3)
    best = float("inf")
    for k in ks:
        rolled = np.roll(pc, -k, axis=0)
        best = min(best, float(np.max(np.linalg.norm(pred_img - rolled, axis=1))))
    return best


def validate_geometry(cal, frame=None, max_reproj_px=None, min_interior=0.45,
                      allowed_ks=None, det_eps=1e-9, cond_max=1e8):
    """Valida la GEOMETRÍA de una calibración (no solo la forma del JSON).

    Devuelve (ok: bool, reason: str, metrics: dict). `reason` es "" si ok.

    Chequeos:
      1. homography 3×3 finita, invertible (det) y bien condicionada (cond).
      2. court_size_m consistente con half_court (half→L≈9, full→L≈18);
         net_y ∈ [0, court_l] si está presente.
      3. si hay pixel_corners + ppm: error de reproyección ≤ max_reproj_px
         (si max_reproj_px es None, solo se reporta en metrics, no se rechaza).
      4. si hay frame: alineación de líneas interiores (gate fuerte) — bajo
         min_interior es WARN (metrics['interior_warn']=True), no fallo, salvo
         que se quiera endurecer en el llamador.
    """
    metrics: dict = {}
    H = cal.get("homography_matrix")
    if H is None:
        return False, "falta homography_matrix", metrics
    H = np.asarray(H, np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False, "homography_matrix no es 3x3 finita", metrics
    det = float(np.linalg.det(H))
    metrics["det"] = det
    if abs(det) < det_eps:
        return False, f"homography singular (det={det:.2e})", metrics
    cond = float(np.linalg.cond(H))
    metrics["cond"] = round(cond, 1)
    if not np.isfinite(cond) or cond > cond_max:
        return False, f"homography mal condicionada (cond={cond:.2e})", metrics

    cs = cal.get("court_size_m")
    if not (isinstance(cs, (list, tuple)) and len(cs) == 2):
        return False, "court_size_m inválido", metrics
    court_l = float(cs[1])
    half = bool(cal.get("half_court", False))
    exp_l = expected_length(half)
    if abs(court_l - exp_l) > 1.0:
        return (False,
                f"court_size_m {list(cs)} inconsistente con half_court={half} "
                f"(esperaba largo ~{exp_l} m)", metrics)
    net_y = cal.get("net_y")
    if net_y is not None and not (-0.01 <= float(net_y) <= court_l + 0.01):
        return False, f"net_y={net_y} fuera de [0, {court_l}]", metrics

    pc = cal.get("pixel_corners")
    ppm = cal.get("pixels_per_meter")
    if pc and ppm:
        err = measure_reprojection_error(H, pc, cs, ppm, allowed_ks=allowed_ks)
        metrics["reprojection_error_px"] = (round(err, 2)
                                            if np.isfinite(err) else None)
        if max_reproj_px is not None and (not np.isfinite(err)
                                          or err > max_reproj_px):
            return (False,
                    f"reproyección {err:.1f}px > {max_reproj_px:.1f}px "
                    "(esquinas/H/tamaño no concuerdan)", metrics)

    if frame is not None and ppm:
        try:
            H_c2i = _court_to_image_H(H, ppm)
            la = line_alignment(frame, H_c2i, court_l=court_l, net_y=net_y)
            metrics["interior"] = la["interior"]
            metrics["boundary"] = la["boundary"]
            metrics["interior_warn"] = la["interior"] < min_interior
        except Exception as e:  # noqa: BLE001 — el gate nunca debe tumbar el pipeline
            metrics["interior_error"] = str(e)

    return True, "", metrics


def reproj_threshold_px(frame_shape, frac=0.02, floor=8.0):
    """Umbral de reproyección auto-escalado al diagonal del frame (px).
    frame_shape: (H, W[, C]). frac=2% del diagonal por defecto; piso `floor` px."""
    h, w = frame_shape[0], frame_shape[1]
    return max(float(floor), frac * float(np.hypot(w, h)))
