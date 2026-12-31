"""Ajuste inicial y contraste de las marcas de MIRA en el plano de imagen."""
from __future__ import annotations

import cv2
import numpy as np

import court_constants


def _sync_corners(cal, H_best, marked_cpx):
    # Sincronizar esquinas EXTRAPOLADAS en pixel_corners con la nueva H_best:
    # las esquinas marcadas manualmente se conservan intactas; las no marcadas
    # se re-proyectan con H_best⁻¹ para no dejar pixel_corners congelados del JS.
    cs, ppm = cal.get("court_size_m"), cal.get("pixels_per_meter")
    updated_corners = []
    pc = cal.get("pixel_corners")
    if (isinstance(pc, list) and len(pc) == 4
            and isinstance(cs, (list, tuple)) and len(cs) == 2
            and ppm and float(ppm) > 0):
        try:
            Hinv_best = np.linalg.inv(H_best)
            canon_px = court_constants.canonical_corners(float(cs[1])) * float(ppm)
            new_pc = [list(c) for c in pc]
            for idx_c in range(4):
                c_pt = canon_px[idx_c]
                was_marked = any(
                    float(np.hypot(c_pt[0] - mc[0], c_pt[1] - mc[1])) <= 1.5
                    for mc in marked_cpx
                )
                if not was_marked:
                    w_i = float(
                        Hinv_best[2, 0] * c_pt[0]
                        + Hinv_best[2, 1] * c_pt[1]
                        + Hinv_best[2, 2]
                    )
                    if np.isfinite(w_i) and abs(w_i) > 1e-12:
                        px_n = float(
                            Hinv_best[0, 0] * c_pt[0]
                            + Hinv_best[0, 1] * c_pt[1]
                            + Hinv_best[0, 2]
                        ) / w_i
                        py_n = float(
                            Hinv_best[1, 0] * c_pt[0]
                            + Hinv_best[1, 1] * c_pt[1]
                            + Hinv_best[1, 2]
                        ) / w_i
                        if np.isfinite(px_n) and np.isfinite(py_n):
                            new_pc[idx_c] = [int(round(px_n)), int(round(py_n))]
                            updated_corners.append(idx_c)
            if updated_corners:
                cal.setdefault("pixel_corners_original", pc)
                cal["pixel_corners"] = new_pc
        except np.linalg.LinAlgError:
            pass

    return updated_corners


def refit_homography_from_marks(cal):
    """Re-estima la homografía EN PYTHON (cv2, error geométrico) desde los
    clics reales del usuario, si la cal los trae con su coordenada de cancha
    (marked_points[].court_px — MIRA >= 2026-07-12).

    Evalúa tanto el ajuste en espacio topdown (`findHomography(src, dst, 0)`)
    como el ajuste MLE en espacio imagen (`inv(findHomography(dst, src, 0))`,
    que pondera por igual el ruido isotrópico de clic en píxeles en lugar de
    sobre-ponderar las marcas lejanas). Valida preservación de orientación
    (`det(J) > 0`), adopta el mejor candidato que reduce el error, y sincroniza
    las esquinas extrapoladas de `pixel_corners` (las NO marcadas a mano) con
    la nueva H para que `ball_valid_region`, el gate y `diagnostic.png` queden
    consistentes.
    """
    marks = cal.get("marked_points") or []
    pares = [(m["pixel"], m["court_px"]) for m in marks
             if isinstance(m, dict) and m.get("pixel") and m.get("court_px")]
    if len(pares) < 5:
        return cal
    src = np.array([p for p, _ in pares], dtype=np.float64)
    dst = np.array([c for _, c in pares], dtype=np.float64)
    cs = cal.get("court_size_m")
    ppm = cal.get("pixels_per_meter")

    def _dst_rms(H_mat):
        proy = cv2.perspectiveTransform(
            src.reshape(-1, 1, 2), np.asarray(H_mat, dtype=np.float64)
        ).reshape(-1, 2)
        return float(np.sqrt(((proy - dst) ** 2).sum(axis=1).mean()))

    def _img_rms(H_mat):
        Hinv = np.linalg.inv(np.asarray(H_mat, dtype=np.float64))
        proy = cv2.perspectiveTransform(
            dst.reshape(-1, 1, 2), Hinv
        ).reshape(-1, 2)
        return float(np.sqrt(((proy - src) ** 2).sum(axis=1).mean()))

    def _orientation_ok(H_mat):
        if cs and len(cs) == 2 and ppm and float(ppm) > 0:
            ok, _, _ = court_constants.check_court_orientation_and_horizon(H_mat, cs, ppm)
            return ok
        return True

    try:
        H_orig = np.asarray(cal["homography_matrix"], dtype=np.float64)
        rms_orig = _dst_rms(H_orig)
        img_rms_orig = _img_rms(H_orig)
    except (cv2.error, ValueError, KeyError, np.linalg.LinAlgError):
        return cal

    candidates = []
    # Candidato 1: LM directo en espacio topdown (histórico).
    try:
        H_dst, _ = cv2.findHomography(src, dst, 0)
        if H_dst is not None and np.all(np.isfinite(H_dst)) and _orientation_ok(H_dst):
            candidates.append(("cv2.findHomography+LM(dst)", H_dst,
                               _img_rms(H_dst), _dst_rms(H_dst)))
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        pass

    # Candidato 2: LM en espacio imagen (MLE para ruido de clic en px).
    try:
        H_c2i, _ = cv2.findHomography(dst, src, 0)
        if H_c2i is not None and np.all(np.isfinite(H_c2i)):
            H_img = np.linalg.inv(H_c2i)
            if abs(H_img[2, 2]) > 1e-12:
                H_img = H_img / H_img[2, 2]
            if np.all(np.isfinite(H_img)) and _orientation_ok(H_img):
                candidates.append(("cv2.findHomography+LM(img)", H_img,
                                   _img_rms(H_img), _dst_rms(H_img)))
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        pass

    if not candidates:
        return cal

    # Preferir el candidato con menor RMS en espacio imagen que no empeore el
    # RMS en cancha respecto a H_orig (mantiene mejora estricta en ambos planos).
    better_both = [
        c for c in candidates
        if c[3] < rms_orig and c[2] <= img_rms_orig + 1e-6
    ]
    pool_cands = better_both or [c for c in candidates if c[3] < rms_orig]
    if not pool_cands:
        return cal
    method_name, H_best, img_rms_best, dst_rms_best = min(
        pool_cands, key=lambda c: (c[2], c[3])
    )

    cal["homography_matrix_original"] = cal["homography_matrix"]
    cal["homography_matrix"] = H_best.tolist()

    updated_corners = _sync_corners(cal, H_best, dst)

    cal["refit"] = {
        "por": method_name,
        "n_puntos": len(pares),
        "rms_antes": round(rms_orig, 2),
        "rms_despues": round(dst_rms_best, 2),
        "img_rms_antes": round(img_rms_orig, 2),
        "img_rms_despues": round(img_rms_best, 2),
        "esquinas_extrapoladas_actualizadas": updated_corners,
    }
    print(f"[cal] H re-ajustada en PYTHON ({method_name}, {len(pares)} puntos): "
          f"RMS cancha {rms_orig:.2f} → {dst_rms_best:.2f} px · "
          f"imagen {img_rms_orig:.2f} → {img_rms_best:.2f} px")
    return cal


def _projection(matrix, xy):
    q = xy @ matrix[:, :2].T + matrix[:, 2]
    if not np.isfinite(q).all() or np.any(np.abs(q[..., 2]) < 1e-9):
        raise ValueError("Proyección no finita")
    return q[..., :2] / q[..., 2:]


def _rms(error):
    return float(np.sqrt(np.mean(np.square(error))))


def _has_anchors(points):
    # La geometría de cancha debe bastar por sí misma. El ruido del clic
    # podría dar rango artificial a cuatro marcas con tres en la misma recta.
    x = points - points.mean(axis=0)
    x = x / np.maximum(np.ptp(x, axis=0), 1.)
    basis = np.column_stack((x, np.ones(len(x))))
    zero = np.zeros_like(basis)
    rows = np.vstack((np.hstack((basis, zero, -x[:, :1] * basis)),
                      np.hstack((zero, basis, -x[:, 1:] * basis))))
    return np.linalg.matrix_rank(rows) >= 8


def check_marks(cal, court, image):
    """Proyecta cada clic sin usarlo para el ajuste. Nunca elimina mediciones."""
    results = []
    for i, mark in enumerate(cal["marked_points"]):
        row = {"name": mark.get("name"), "prediction": None}
        results.append(row)
        keep = np.arange(len(image)) != i
        if keep.sum() < 4 or not _has_anchors(court[keep]):
            continue
        try:
            inverse, _ = cv2.findHomography(court[keep], image[keep], 0)
            if inverse is None:
                continue
            ok, _, _ = court_constants.check_court_orientation_and_horizon(
                np.linalg.inv(inverse), cal["court_size_m"], cal["pixels_per_meter"])
            if not ok:
                continue
            expected = _projection(inverse, court)
            delta = np.linalg.norm(expected - image, axis=1)
            row.update(prediction=expected[i].round(2).tolist(),
                       error_px=round(float(delta[i]), 2),
                       other_rms_px=round(_rms(delta[keep]), 2),
                       other_max_px=round(float(delta[keep].max()), 2))
        except (np.linalg.LinAlgError, cv2.error, ValueError):
            continue
    return results


def _distances(points, segment):
    direction = segment[1] - segment[0]
    normal = np.array([-direction[1], direction[0]]) / max(np.linalg.norm(direction), 1e-9)
    return (points - segment[0]) @ normal


def _match_segments(observed, predicted, tolerance):
    """Asociar cada segmento a una sola recta de la plantilla, dentro de sus extremos."""
    ends = np.asarray(observed, float).reshape(-1, 2, 2)
    lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    ends = ends[lengths > 0]
    if not len(ends):
        return {}
    lengths = lengths[lengths > 0]
    scores = []
    for line in predicted:
        distance = _distances(ends, line)
        axis = line[1] - line[0]
        t = (ends - line[0]) @ axis / max(axis @ axis, 1e-9)
        eligible = ((np.abs(distance).max(axis=1) <= tolerance)
                    & (np.abs(distance[:, 0] - distance[:, 1]) <= lengths * np.sin(np.deg2rad(4)))
                    & (t.min(axis=1) >= -.05) & (t.max(axis=1) <= 1.05))
        scores.append(np.where(eligible, np.abs(distance).mean(axis=1), np.inf))
    scores = np.asarray(scores)
    matches = {}
    for k, line in enumerate(predicted):
        # Rechazar ambigüedades y segmentos aislados con poco alcance.
        ok = np.isfinite(scores[k]) & (np.isfinite(scores).sum(axis=0) == 1)
        if ok.sum() < 2:
            continue
        pts = ends[ok].reshape(-1, 2)
        axis = line[1] - line[0]
        if np.ptp(pts @ axis) >= .30 * (axis @ axis):
            matches[k] = pts
    return matches


def _joint_fit(initial, court, image, template, boundary):
    """Ajuste robusto en píxeles. Cada línea pesa como máximo lo mismo que un clic."""
    from scipy.optimize import least_squares

    def residual(params):
        inverse = np.append(params, 1.0).reshape(3, 3)
        projected = _projection(inverse, template)
        terms = [(_projection(inverse, court) - image).ravel()]
        for k, points in boundary.items():
            terms.append(_distances(points, projected[k]) / np.sqrt(len(points)))
        return np.concatenate(terms)

    result = least_squares(residual, (initial / initial[2, 2]).ravel()[:8],
                           loss="soft_l1", f_scale=2., x_scale="jac", max_nfev=60)
    if not result.success:
        raise ValueError("El ajuste de puntos y líneas no convergió")
    return np.append(result.x, 1.0).reshape(3, 3)


def compatible_frame(cal, frame):
    h, w = frame.shape[:2]
    return ((not cal.get("frame_shape") or list(cal["frame_shape"][:2]) == [h, w])
            and (not cal.get("frame_size_px") or list(cal["frame_size_px"]) == [w, h]))


def _compare(cal, frame, baseline, max_reproj, audit):
    marks = cal.get("marked_points") or []
    if len(marks) < 4 or any(not isinstance(m, dict) or m.get("court_px") is None
                             or m.get("pixel") is None for m in marks):
        return "incomplete_marks"
    court = np.asarray([m["court_px"] for m in marks], float)
    image = np.asarray([m["pixel"] for m in marks], float)
    if (image.shape != court.shape or court.shape != (len(marks), 2)
            or not np.isfinite(court).all() or not np.isfinite(image).all()
            or len(np.unique(court, axis=0)) != len(marks)
            or len(np.unique(image, axis=0)) != len(marks)
            or not _has_anchors(court) or not _has_anchors(image)):
        return "invalid_marks"
    checks = audit["leave_one_out"] = check_marks(cal, court, image)
    # No acusar a la esquina con mayor palanca. Una sugerencia requiere
    # desacuerdo también en el ajuste original y respaldo de las demás marcas.
    if len(marks) >= 6 and baseline.get("marked_residual_warn"):
        for row in checks:
            if (row["name"] == baseline.get("marked_worst_point") and row["prediction"]
                    and row["error_px"] > 12 and row["other_max_px"] <= 12):
                audit["review"] = row["name"]
    if frame is None:
        return "no_frame"
    if not compatible_frame(cal, frame):
        return "frame_size"
    from court_geometric_calibration import detect_line_segments
    ppm = cal["pixels_per_meter"]
    # Plantilla de producción (incluye media cancha y net_y), con coordenadas
    # en px de vista cenital, igual que marked_points[].court_px.
    lines = court_constants.court_template_lines(cal["court_size_m"][1], cal.get("net_y"))
    template = np.array([[a, b] for a, b, _ in lines]) * ppm
    initial = np.linalg.inv(np.asarray(cal["homography_matrix"], float))
    predicted = _projection(initial, template)
    matches = _match_segments(detect_line_segments(frame), predicted,
                              max(4., min(frame.shape[:2]) / 135.))
    audit["segments_by_line"] = {str(k): len(v) // 2 for k, v in matches.items()}
    # Reservar todos los segmentos interiores. Se requieren tres lados
    # distintos (dos direcciones) y como mínimo una línea de control.
    boundary = {k: v for k, v in matches.items() if lines[k][2] == "boundary"}
    held = [k for k in matches if lines[k][2] == "interior"]
    if not held or len(boundary) < 3:
        return "insufficient_lines"
    audit["held_lines"] = held
    inverse = _joint_fit(initial, court, image, template, boundary)
    candidate = np.linalg.inv(inverse)
    if abs(candidate[2, 2]) < 1e-9:
        return "invalid_projection"
    candidate /= candidate[2, 2]
    ok, _, _ = court_constants.check_court_orientation_and_horizon(
        candidate, cal["court_size_m"], ppm)
    if not ok:
        return "invalid_projection"
    updated = _projection(inverse, template)
    trial = dict(cal, homography_matrix=candidate.tolist())
    _sync_corners(trial, candidate, court)
    valid, _, metrics = court_constants.validate_geometry(trial, frame=frame, max_reproj_px=max_reproj)
    # Evaluar antes y después con exactamente los mismos segmentos, con
    # igual peso por línea incluso si hay más bordes sobre una que otra.
    def control(projection):
        return np.array([_rms(_distances(matches[k], projection[k])) for k in held])

    base_errors, new_errors = control(predicted), control(updated)
    before, after = _rms(base_errors), _rms(new_errors)
    audit["held_rms_px"] = [round(before, 3), round(after, 3)]
    for key in ("marked_rms_px", "marked_max_residual_px", "interior", "boundary"):
        audit[key] = [baseline.get(key), metrics.get(key)]
    # Nunca lavar una advertencia de las marcas mediante la propia optimización.
    if not valid or any(m.get("marked_residual_warn") or m.get("interior_warn")
                        or m.get("interior_error") or m.get("interior") is None
                        or m.get("boundary") is None or m.get("marked_rms_px") is None
                        for m in (baseline, metrics)):
        return "review_required"
    if (before - after < .25 or np.any(new_errors > base_errors + .25)
            or metrics["interior"] < baseline["interior"]
            or metrics["boundary"] < baseline["boundary"]
            or metrics["marked_rms_px"] > baseline["marked_rms_px"] + .5
            or np.max(np.linalg.norm(updated - predicted, axis=2)) > 12.):
        return "no_validated_gain"
    audit["homography_matrix"] = trial["homography_matrix"]
    return trial, metrics


def refine_calibration(cal, frame, baseline, max_reproj=None):
    """Una vez por ancla, fuera del bucle. La entrada y sus clics quedan intactos."""
    audit = {}
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            result = _compare(cal, frame, baseline, max_reproj, audit)
    except (ValueError, TypeError, ImportError, KeyError, FloatingPointError,
            cv2.error, np.linalg.LinAlgError) as exc:
        result = "refinement_error"
        audit["detail"] = str(exc)[:180]
    if isinstance(result, str):
        audit["decision"] = result
        return cal, dict(baseline, points_lines=audit)
    chosen, metrics = result
    audit["decision"] = "accepted"
    return chosen, dict(metrics, points_lines=audit)
