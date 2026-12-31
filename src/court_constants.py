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

import os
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


def court_w_sign(H, court_size_m, ppm) -> float | None:
    """Signo proyectivo (+1 o -1) del denominador w = H[2,:] · [x, y, 1]
    en el centro de la cancha. Permite detectar puntos por encima del horizonte
    (w con signo opuesto ⇒ rayo detrás de la cámara) y calcular el signo real
    del Jacobiano local de H sin depender de la escala arbitraria de H."""
    try:
        H = np.asarray(H, dtype=np.float64)
        if H.shape != (3, 3) or not np.all(np.isfinite(H)):
            return None
        Hinv = np.linalg.inv(H)
        cw, ch = float(court_size_m[0]), float(court_size_m[1])
        ppm_f = float(ppm)
        if not (np.isfinite(cw) and np.isfinite(ch) and np.isfinite(ppm_f)
                and cw > 0 and ch > 0 and ppm_f > 0):
            return None
        cu, cv_ = 0.5 * cw * ppm_f, 0.5 * ch * ppm_f
        w_inv = Hinv[2, 0] * cu + Hinv[2, 1] * cv_ + Hinv[2, 2]
        if not np.isfinite(w_inv) or abs(w_inv) < 1e-12:
            return None
        px = (Hinv[0, 0] * cu + Hinv[0, 1] * cv_ + Hinv[0, 2]) / w_inv
        py = (Hinv[1, 0] * cu + Hinv[1, 1] * cv_ + Hinv[1, 2]) / w_inv
        w = H[2, 0] * px + H[2, 1] * py + H[2, 2]
        if not np.isfinite(w) or abs(w) < 1e-12:
            return None
        return 1.0 if w > 0.0 else -1.0
    except (np.linalg.LinAlgError, ValueError, TypeError, IndexError):
        return None


def local_jacobian_det(H, px: float, py: float) -> float | None:
    """Determinante exacto del Jacobiano de H en el píxel (px, py):
        det(J(px, py)) = det(H) / w(px, py)^3.
    Invariante a escala λ·H (λ^3 cancela). Positivo ⇒ orientación propia
    (rotación/perspectiva válida); negativo ⇒ reflexión/espejo (zonas volteadas)."""
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return None
    w = float(H[2, 0] * px + H[2, 1] * py + H[2, 2])
    if not np.isfinite(w) or abs(w) < 1e-12:
        return None
    det_h = float(np.linalg.det(H))
    val = det_h / (w ** 3)
    return val if np.isfinite(val) else None


def check_court_orientation_and_horizon(H, court_size_m, ppm) -> tuple[bool, str, dict]:
    """Verifica dos invariantes proyectivos críticos de H sobre la cancha:
      1. Todas las esquinas canónicas [0..cw]×[0..ch] y el centro caen del MISMO
         lado del plano focal (mismo signo de w_inv en H⁻¹) — la cancha no cruza
         la línea del horizonte / plano en el infinito.
      2. El Jacobiano local en el centro de la cancha tiene det(J) > 0 — H es
         orientación-preservante (no está espejeada/reflejada).
    """
    info: dict = {}
    H = np.asarray(H, dtype=np.float64)
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return False, "homography no invertible", info
    cw, ch = float(court_size_m[0]), float(court_size_m[1])
    ppm_f = float(ppm)
    pts_px = np.array([
        [0.0, 0.0],
        [cw * ppm_f, 0.0],
        [cw * ppm_f, ch * ppm_f],
        [0.0, ch * ppm_f],
        [0.5 * cw * ppm_f, 0.5 * ch * ppm_f],
    ], dtype=np.float64)
    w_invs = Hinv[2, 0] * pts_px[:, 0] + Hinv[2, 1] * pts_px[:, 1] + Hinv[2, 2]
    if not np.all(np.isfinite(w_invs)) or np.any(np.abs(w_invs) < 1e-12):
        return False, "homography degenerada sobre esquinas de cancha (w_inv≈0)", info
    if not (np.all(w_invs > 0.0) or np.all(w_invs < 0.0)):
        return (
            False,
            "las esquinas de la cancha cruzan el plano focal (signos de w_inv opuestos)",
            info,
        )
    center_img = (Hinv[:2, 0] * pts_px[4, 0] + Hinv[:2, 1] * pts_px[4, 1] + Hinv[:2, 2]) / w_invs[4]
    det_j = local_jacobian_det(H, float(center_img[0]), float(center_img[1]))
    if det_j is None:
        return False, "jacobiano indefinido en el centro de la cancha", info
    info["jacobian_det"] = round(float(det_j), 6)
    w_ctr = float(H[2, 0] * center_img[0] + H[2, 1] * center_img[1] + H[2, 2])
    info["w_sign"] = 1.0 if w_ctr > 0.0 else -1.0
    if det_j <= 0.0:
        return (
            False,
            f"homografía reflejada/espejeada (detJ={det_j:.4g} <= 0); "
            "revisa el orden de esquinas (intercambia izquierda↔derecha)",
            info,
        )
    return True, "", info


def vanishing_line_y(H, frame_w: float) -> tuple[float, float] | None:
    """Rango (y_en_x0, y_en_xW) de la línea del horizonte w(x, y) = 0 de H en
    el cuadro [0, frame_w], o None si la línea es casi vertical/en el infinito."""
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return None
    if abs(float(H[2, 1])) < 1e-12:
        return None
    y0 = -(float(H[2, 2])) / float(H[2, 1])
    y1 = -(float(H[2, 0]) * float(frame_w) + float(H[2, 2])) / float(H[2, 1])
    if not (np.isfinite(y0) and np.isfinite(y1)):
        return None
    return (float(y0), float(y1))


def project_point_safe(H, x: float, y: float, *, w_sign: float | None = None,
                       min_w: float = 1e-9) -> tuple[float | None, float | None]:
    """Proyecta un píxel (x, y) con H validando finitud, singularidad (|w|<min_w)
    y lado del horizonte (w * w_sign <= 0 ⇒ detrás de cámara). Devuelve (None, None)
    cuando no es proyectable — NUNCA devuelve (0.0, 0.0) dentro de la cancha."""
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    if w != w or abs(w) < min_w or not np.isfinite(w):
        return (None, None)
    if w_sign is not None and (w * w_sign) <= 0.0:
        return (None, None)
    u = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w
    v = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w
    if not (np.isfinite(u) and np.isfinite(v)):
        return (None, None)
    return (float(u), float(v))


def clip_court_polygon_to_front_of_camera(Hinv, corners_px, center_px,
                                          min_w_frac: float = 1e-2,
                                          coord_limit: float = 8192.0) -> np.ndarray | None:
    """Recorta un polígono convexo en espacio topdown (px) contra el semiplano
    frente a la cámara (w_inv * sign(w_center) >= eps) mediante Sutherland-Hodgman
    antes de dividir por w_inv, y luego acota los vértices proyectados a
    [-coord_limit, +coord_limit] para garantizar que nunca haya desbordamiento
    int32 en `cv2.pointPolygonTest` / `cv2.fillConvexPoly` / `cv2.isContourConvex`
    ni polígonos retorcidos ('moño') cuando un margen cruza el plano focal."""
    Hinv = np.asarray(Hinv, dtype=np.float64)
    poly = [np.asarray(p, dtype=np.float64) for p in corners_px]
    if len(poly) < 3:
        return None
    w_c = float(Hinv[2, 0] * center_px[0] + Hinv[2, 1] * center_px[1] + Hinv[2, 2])
    if not np.isfinite(w_c) or abs(w_c) < 1e-12:
        return None
    sign = 1.0 if w_c > 0.0 else -1.0
    eps = max(1e-6, abs(w_c) * float(min_w_frac))

    def _clip_halfplane(verts, eval_fn):
        res = []
        n_v = len(verts)
        for i in range(n_v):
            a = verts[i]
            b = verts[(i + 1) % n_v]
            fa = eval_fn(a)
            fb = eval_fn(b)
            if fa >= 0.0:
                res.append(a)
                if fb < 0.0:
                    t = fa / (fa - fb)
                    res.append(a + t * (b - a))
            elif fb >= 0.0:
                t = fa / (fa - fb)
                res.append(a + t * (b - a))
        return res

    clipped = _clip_halfplane(
        poly,
        lambda pt: sign * float(Hinv[2, 0] * pt[0] + Hinv[2, 1] * pt[1] + Hinv[2, 2]) - eps,
    )
    if len(clipped) < 3:
        return None
    projected = []
    for pt in clipped:
        w = float(Hinv[2, 0] * pt[0] + Hinv[2, 1] * pt[1] + Hinv[2, 2])
        if not np.isfinite(w) or abs(w) < 1e-12:
            return None
        ix = float(Hinv[0, 0] * pt[0] + Hinv[0, 1] * pt[1] + Hinv[0, 2]) / w
        iy = float(Hinv[1, 0] * pt[0] + Hinv[1, 1] * pt[1] + Hinv[1, 2]) / w
        if not (np.isfinite(ix) and np.isfinite(iy)):
            return None
        projected.append(np.array([ix, iy], dtype=np.float64))

    # Acotar a [-coord_limit, +coord_limit] preservando convexidad exacta (evita
    # desbordamiento int32 en cross-products de OpenCV cuando un borde se proyecta
    # a cientos de miles de píxeles cerca del plano focal).
    lim = float(coord_limit)
    if lim > 0.0:
        for fn in (
            lambda p: p[0] + lim,
            lambda p: lim - p[0],
            lambda p: p[1] + lim,
            lambda p: lim - p[1],
        ):
            projected = _clip_halfplane(projected, fn)
            if len(projected) < 3:
                return None

    # Deduplicar vértices colapsados consecutivos tras el recorte.
    dedup = []
    for pt in projected:
        if not dedup or float(np.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1])) > 1e-3:
            dedup.append(pt)
    if len(dedup) >= 2 and float(np.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1])) <= 1e-3:
        dedup.pop()
    if len(dedup) < 3:
        return None
    return np.asarray(dedup, dtype=np.float64)


def evaluate_marked_points_residuals(cal) -> dict | None:
    """Evalúa los residuales en PÍXELES de imagen de todas las marcas reales
    (`marked_points[].court_px`) proyectadas de vuelta por H⁻¹.

    Agnóstico al ángulo de cámara (frontal, esquina, lateral, media-izq/der/far/near)
    porque usa directamente el `court_px` que MIRA emitió para cada marca.
    Devuelve None si `cal` no trae `marked_points` con `court_px` o si H es singular.
    """
    marks = cal.get("marked_points") or []
    valid = [
        m for m in marks
        if isinstance(m, dict)
        and isinstance(m.get("pixel"), (list, tuple)) and len(m["pixel"]) == 2
        and isinstance(m.get("court_px"), (list, tuple)) and len(m["court_px"]) == 2
    ]
    if not valid:
        return None
    H = np.asarray(cal.get("homography_matrix"), dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return None
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    per_point = []
    sq_errs = []
    for m in valid:
        clicked = [float(m["pixel"][0]), float(m["pixel"][1])]
        cpx = [float(m["court_px"][0]), float(m["court_px"][1])]
        w = float(Hinv[2, 0] * cpx[0] + Hinv[2, 1] * cpx[1] + Hinv[2, 2])
        if not np.isfinite(w) or abs(w) < 1e-12:
            resid = float("inf")
            pred = [float("nan"), float("nan")]
        else:
            px = float(Hinv[0, 0] * cpx[0] + Hinv[0, 1] * cpx[1] + Hinv[0, 2]) / w
            py = float(Hinv[1, 0] * cpx[0] + Hinv[1, 1] * cpx[1] + Hinv[1, 2]) / w
            resid = float(np.hypot(px - clicked[0], py - clicked[1]))
            pred = [round(px, 1), round(py, 1)]
        per_point.append((str(m.get("name") or "?"), resid, clicked, pred))
        sq_errs.append(resid * resid if np.isfinite(resid) else float("inf"))
    per_point.sort(key=lambda r: -r[1] if np.isfinite(r[1]) else -float("inf"))
    max_resid = per_point[0][1]
    rms = float(np.sqrt(np.mean(sq_errs))) if all(np.isfinite(e) for e in sq_errs) else float("inf")
    return {
        "n_marks": len(per_point),
        "max_residual_px": max_resid,
        "rms_px": rms,
        "worst_point": per_point[0][0],
        "per_point": per_point,
    }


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

    ppm = cal.get("pixels_per_meter")
    if ppm and float(ppm) > 0:
        ori_ok, ori_reason, ori_info = check_court_orientation_and_horizon(H, cs, ppm)
        metrics.update(ori_info)
        if not ori_ok:
            return False, ori_reason, metrics

    pc = cal.get("pixel_corners")
    if pc and ppm:
        err = measure_reprojection_error(H, pc, cs, ppm, allowed_ks=allowed_ks)
        metrics["reprojection_error_px"] = (round(err, 2)
                                            if np.isfinite(err) else None)
        if max_reproj_px is not None and (not np.isfinite(err)
                                          or err > max_reproj_px):
            return (False,
                    f"reproyección {err:.1f}px > {max_reproj_px:.1f}px "
                    "(esquinas/H/tamaño no concuerdan)", metrics)

    mp_eval = evaluate_marked_points_residuals(cal)
    if mp_eval is not None:
        max_mr = mp_eval["max_residual_px"]
        rms_mr = mp_eval["rms_px"]
        metrics["marked_max_residual_px"] = (round(max_mr, 2) if np.isfinite(max_mr) else None)
        metrics["marked_rms_px"] = (round(rms_mr, 2) if np.isfinite(rms_mr) else None)
        metrics["marked_worst_point"] = mp_eval["worst_point"]
        metrics["marked_residual_warn"] = bool(not np.isfinite(max_mr) or max_mr > 12.0)
        if max_reproj_px is not None and (not np.isfinite(max_mr) or max_mr > max_reproj_px):
            return (
                False,
                f"residual de marca '{mp_eval['worst_point']}' = {max_mr:.1f}px > "
                f"{max_reproj_px:.1f}px (revisa tus clics en MIRA / cal_diagnose)",
                metrics,
            )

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


# ===========================================================================
#  CATEGORÍAS (ruleset) — 3 ejes ortogonales: court_size / players_per_side /
#  sides_in_frame. NO derivar el conteo de jugadoras de la geometría de cancha.
# ===========================================================================
_DEFAULT_CATEGORIES = {
    "centellas": {"court": "half", "players_per_side": 3},
    "minis":     {"court": "half", "players_per_side": 4},
    "chispitas": {"court": "full", "players_per_side": 6},
    "verdes":    {"court": "full", "players_per_side": 6},
    "moradas":   {"court": "full", "players_per_side": 6},
    "rosas":     {"court": "full", "players_per_side": 6},
}
_DEFAULT_FALLBACK = {"court": "full", "players_per_side": 6}


def load_categories():
    """Lee categories.yaml (junto a este módulo) -> (categories, default).
    Degradación con gracia: sin PyYAML o sin archivo usa la tabla embebida."""
    path = os.path.join(os.path.dirname(__file__), "categories.yaml")
    try:
        import yaml
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        cats = {str(k).lower(): v
                for k, v in (data.get("categories") or {}).items()}
        return (cats or dict(_DEFAULT_CATEGORIES),
                data.get("default") or dict(_DEFAULT_FALLBACK))
    except Exception:
        return dict(_DEFAULT_CATEGORIES), dict(_DEFAULT_FALLBACK)


def resolve_axes(category=None, players_per_side=None, court_size=None,
                 sides_in_frame=None, default_sides=2):
    """Resuelve los 3 ejes con precedencia ESTRICTA flag > categoría > default.

    Devuelve (players_per_side:int, court_size:str∈{auto,full,half},
    sides_in_frame:int, category:str|None). Falla ruidoso (ValueError) si la
    categoría no existe (Riesgo #10: nunca caer en silencio a 6/12 equivocado).

    Defaults sin categoría ni flags: players=6, court='auto', sides=2 ->
    expected_tracks=12 (retrocompat con el 6v6 completo). Para minivoleibol usa
    --category (centellas=3/half, minis=4/half) o los flags.
    """
    cats, fallback = load_categories()
    catrow = None
    if category is not None:
        key = str(category).strip().lower()
        if key not in cats:
            raise ValueError(
                f"--category '{category}' desconocida. Opciones: "
                f"{sorted(cats)} (o edita src/categories.yaml).")
        catrow, category = cats[key], key

    if players_per_side:
        pps = int(players_per_side)
    elif catrow:
        pps = int(catrow["players_per_side"])
    else:
        pps = int(fallback.get("players_per_side", 6))

    if court_size:
        cs = court_size
    elif catrow:
        cs = catrow.get("court", "auto")
    else:
        cs = "auto"

    sif = int(sides_in_frame) if sides_in_frame else int(default_sides)
    return pps, cs, sif, category


# ===========================================================================
#  DETECTORES DE TAMAÑO/ORIENTACIÓN/RED  (compartidos por TODOS los backends)
#  Movidos desde court_motion_calibration.py para que keypoints/segmentation/
#  sam/consensus/headless detecten media cancha sin ciclos de import (este
#  módulo es hoja: solo numpy/cv2). court_motion los re-importa por retrocompat.
# ===========================================================================
def detect_orientation(points, heights, frame_shape):
    """flip_vertical: True si la zona CERCANA (jugadoras más grandes) está ARRIBA.

    Las jugadoras cercanas a la cámara tienen bbox más alto. Si la mitad
    superior de la imagen concentra bboxes más altos que la inferior, la cámara
    está invertida respecto a la convención (cercana abajo)."""
    if len(points) < 4:
        return False
    Hf = frame_shape[0]
    top = heights[points[:, 1] < Hf / 2]
    bot = heights[points[:, 1] >= Hf / 2]
    if len(top) == 0 or len(bot) == 0:
        return False
    return float(top.mean()) > float(bot.mean())


def detect_net_side(frame, H, court_w, court_h, ppm, verbose=True):
    """Borde donde está la RED en MEDIA cancha, por la LÍNEA DE ATAQUE.

    Rectifica el frame a vista cenital (warpPerspective con H) y mide la
    respuesta a línea horizontal (|gradiente vertical|) en las dos bandas donde
    podría estar la línea de ataque (court_h/3 y 2·court_h/3). El extremo con
    línea fuerte a 3 m (=court_h/3 de su borde) es la red.

    Conservador: solo decide con un ganador claro; si es ambigua devuelve None y
    el llamador usa el default avisando. Devuelve net_y ∈ {0.0, court_h} o None.
    """
    if frame is None:
        return None
    cw, ch = int(round(court_w * ppm)), int(round(court_h * ppm))
    if cw < 2 or ch < 6:
        return None
    top = cv2.warpPerspective(frame, np.array(H, np.float64), (cw, ch))
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    row_resp = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)
    band = max(2, int(round(0.5 * ppm)))        # ±0.5 m alrededor de lo esperado
    a = int(round(court_h / 3 * ppm))           # ataque si la red está en y=0
    b = int(round(court_h * 2 / 3 * ppm))       # ataque si la red está en y=ch
    s_a = float(row_resp[max(0, a - band):a + band].max()) if a < ch else 0.0
    s_b = float(row_resp[max(0, b - band):b + band].max()) if b < ch else 0.0
    hi, lo = max(s_a, s_b), min(s_a, s_b)
    if hi < 1e-3 or lo / (hi + 1e-9) > 0.8:     # sin línea o empate -> no decide
        if verbose:
            print("[court-cal] red: línea de ataque ambigua "
                  f"(resp {s_a:.3f} vs {s_b:.3f}) -> sin decisión. "
                  "Verifica el QC o pasa --net-side {far,near}.")
        return None
    net_y = 0.0 if s_a > s_b else float(court_h)
    if verbose:
        edge = "cerca/y=0" if net_y == 0.0 else "lejos/y=court_h"
        print(f"[court-cal] red: línea de ataque -> red en {edge} "
              f"(resp {s_a:.3f} vs {s_b:.3f})")
    return net_y


def _line(p, q):
    """Recta homogénea por dos puntos (cross product)."""
    return np.cross([p[0], p[1], 1.0], [q[0], q[1], 1.0])


def _intersect(l1, l2):
    """Punto de fuga (intersección) de dos rectas homogéneas, o None si ~paralelas."""
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-6:
        return None                      # se cruzan en el infinito (fronto-paralelo)
    return np.array([p[0] / p[2], p[1] / p[2]], np.float64)


def _aspect_pixels(TL, TR, BR, BL):
    """Aspecto SÓLO en píxeles (no métrico). Para el caso no-confiable."""
    width = 0.5 * (np.linalg.norm(TR - TL) + np.linalg.norm(BR - BL))
    length = 0.5 * (np.linalg.norm(BL - TL) + np.linalg.norm(BR - TR))
    lo = min(width, length)
    return float(max(width, length) / lo) if lo > 1e-6 else None


def rectangle_aspect(corners, frame_shape):
    """Aspecto métrico (lado largo / lado corto) de un rectángulo desde su imagen.

    Rectificación métrica con dos puntos de fuga ortogonales: fija la focal vía
    (v1-p0)·(v2-p0)+f²=0, reconstruye los 4 vértices 3D salvo escala resolviendo
    el paralelogramo, y devuelve el cociente de lados adyacentes. Solo las 4
    esquinas (orden cíclico). Devuelve (aspect, reliable): reliable=True solo si
    ambos puntos de fuga son finitos y f²>0 (cámara OBLICUA); reliable=False
    cuando una dirección es fronto-paralela (cámara centrada): aspecto solo en
    píxeles, no usar para decidir tamaño. (None, False) si degenerado.
    """
    if corners is None or len(corners) != 4:
        return None, False
    TL, TR, BR, BL = [np.asarray(corners[i], np.float64) for i in range(4)]
    Hf, W = frame_shape[:2]
    cx, cy = W / 2.0, Hf / 2.0

    v1 = _intersect(_line(TL, TR), _line(BL, BR))   # fuga dir. lados top/bottom
    v2 = _intersect(_line(TL, BL), _line(TR, BR))   # fuga dir. lados left/right
    if v1 is None or v2 is None:                    # alguna dir. fronto-paralela
        return _aspect_pixels(TL, TR, BR, BL), False
    f2 = -((v1[0] - cx) * (v2[0] - cx) + (v1[1] - cy) * (v2[1] - cy))
    if f2 <= 1e-6:
        return _aspect_pixels(TL, TR, BR, BL), False
    f = float(np.sqrt(f2))

    Kinv = np.array([[1 / f, 0, -cx / f], [0, 1 / f, -cy / f], [0, 0, 1.0]])
    r = {k: Kinv @ np.array([p[0], p[1], 1.0])
         for k, p in (("TL", TL), ("TR", TR), ("BR", BR), ("BL", BL))}
    M = np.column_stack([r["TR"], -r["BR"], r["BL"]])
    try:
        lam = np.linalg.solve(M, r["TL"])
    except np.linalg.LinAlgError:
        return _aspect_pixels(TL, TR, BR, BL), False
    P_TL, P_TR, P_BL = r["TL"], lam[0] * r["TR"], lam[2] * r["BL"]
    side_w = np.linalg.norm(P_TR - P_TL)
    side_l = np.linalg.norm(P_BL - P_TL)
    if min(side_w, side_l) < 1e-6:
        return None, False
    return float(max(side_w, side_l) / min(side_w, side_l)), True


def detect_court_size(corners, frame_shape, court_size="auto", verbose=True):
    """Decide media (9×9) vs completa (9×18) por el ASPECTO métrico del quad.

    El ancho es 9 m en ambos casos; solo cambia el largo (9 vs 18) -> el aspecto
    largo/ancho discrimina (~1 media, ~2 completa). Cámara OBLICUA: exacto; cámara
    centrada (fronto-paralela): indeterminado -> asume FULL avisando.
    'full'/'half' fuerzan. Devuelve (court_w, court_h, half_court).
    """
    if court_size == "full":
        return COURT_W, FULL_COURT_L, False
    if court_size == "half":
        return COURT_W, HALF_COURT_L, True

    aspect, reliable = rectangle_aspect(corners, frame_shape)
    if not reliable or aspect is None:
        if verbose:
            print("[court-size] aspecto indeterminado (cámara centrada/"
                  "fronto-paralela) -> asumo FULL 9x18. Si es media cancha, pasa "
                  "--court-size half.")
        return COURT_W, FULL_COURT_L, False
    is_full = aspect >= 1.5      # umbral entre ~1 (media) y ~2 (completa)
    if verbose:
        print(f"[court-size] aspecto largo/corto={aspect:.2f} "
              f"-> {'FULL 9x18' if is_full else 'HALF 9x9'}")
    return (COURT_W, FULL_COURT_L, False) if is_full else (COURT_W, HALF_COURT_L, True)


# ===========================================================================
#  CONSTRUCTOR ÚNICO DE CALIBRACIÓN  (todos los backends lo usan -> consistencia)
# ===========================================================================
def build_calibration_core(corners, frame_shape, ppm, frame=None,
                           court_size="auto", net_side="auto", verbose=True):
    """Construye el NÚCLEO de cal.json consistente desde 4 esquinas de imagen.

    Es el punto único donde TODOS los backends (keypoints/segmentation/sam/
    consensus/headless) derivan tamaño, homografía, red y reproyección, así
    emiten exactamente la misma convención y pasan validate_geometry:

      1. Normaliza las esquinas a [TL,TR,BR,BL] (lejana-izq, lejana-der,
         cercana-der, cercana-izq) con to_clara_corners.
      2. Detecta media (9×9) vs completa (9×18) por aspecto (detect_court_size).
      3. Construye H (imagen → topdown px = metros·ppm) con la canónica del
         tamaño DETECTADO — clave: si el tamaño es media, la H usa L=9, no 18.
      4. Fija net_y: completa → centro; media → net_side (far/near) o
         detect_net_side (con frame). Sin frame y auto → 0.0 (avisa).
      5. Mide measure_reprojection_error (consistencia/sanidad).

    Devuelve el dict-núcleo (court_size_m/pixels_per_meter/pixel_corners/
    homography_matrix/half_court/net_y/reprojection_error_px) o None si las
    esquinas son degeneradas (H singular).
    """
    try:
        pc = to_clara_corners(corners)
    except Exception:  # noqa: BLE001
        return None
    if not np.all(np.isfinite(pc)):
        return None
    cw, ch, half = detect_court_size(pc, frame_shape, court_size, verbose)
    canon_px = (canonical_corners(ch) * float(ppm)).astype(np.float32)
    try:
        H = cv2.getPerspectiveTransform(pc.astype(np.float32), canon_px)
    except cv2.error:
        return None
    if H is None or not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-9:
        return None

    if not half:
        net_y = ch / 2.0
    elif net_side == "far":
        net_y = 0.0
    elif net_side == "near":
        net_y = float(ch)
    else:                                  # auto (media cancha)
        net_y = (detect_net_side(frame, H, cw, ch, ppm, verbose)
                 if frame is not None else None)
        if net_y is None:
            net_y = 0.0
            if verbose:
                print("[court-cal] red no detectable -> net_y=0.0 (verifica el QC "
                      "o pasa --net-side {far,near}).")

    err = measure_reprojection_error(H, pc, [cw, ch], ppm)
    return {
        "court_size_m": [cw, ch],
        "pixels_per_meter": ppm,
        "pixel_corners": pc.astype(int).tolist(),
        "homography_matrix": H.tolist(),
        "half_court": half,
        "net_y": net_y,
        "reprojection_error_px": (round(float(err), 2)
                                  if np.isfinite(err) else None),
    }
