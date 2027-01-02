"""Regresiones de MIRA y ajuste de una única ancla dinámica."""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cal_diagnose
import court_constants as cc
import court_refinement as cr


def scene(shift=3, half=False):
    """Intersecciones exactas con base desplazada y dos segmentos por línea."""
    length = 9 if half else 18
    lines = cc.court_template_lines(length, 0 if half else 9)
    corners = cc.canonical_corners(length) * 40
    positions = np.vstack([corners, [[0, 120], [360, 120], [180, length * 40]]])
    origin = [100, 50]
    cal = {
        "frame_shape": [840, 600],
        "homography_matrix": [[1, 0, -100], [0, 1, -50-shift], [0, 0, 1]],
        "pixels_per_meter": 40, "court_size_m": [9, length], "half_court": half,
        "net_y": 0 if half else 9,
        "pixel_corners": (corners + origin).tolist(),
        "marked_points": [
            {"name": f"p{i}", "court_px": p.tolist(), "pixel": (p + origin).tolist()}
            for i, p in enumerate(positions)
        ],
    }
    segments = []
    for a, b, _ in lines:
        p, mid, q = np.linspace(a, b, 3) * 40 + origin
        segments.extend(([*p, *mid], [*q, *mid]))
    return cal, np.asarray(segments), np.zeros((840, 600), np.uint8)


def run_trial(cal, segments, frame):
    original = copy.deepcopy(cal)
    with patch("court_geometric_calibration.detect_line_segments", return_value=segments), \
            patch.object(cc, "line_alignment", return_value={"interior": .9, "boundary": .8}):
        ok, _, metrics = cc.validate_geometry(cal, frame=frame, max_reproj_px=45)
        assert ok
        chosen, report = cr.refine_calibration(cal, frame, metrics, 45)
    assert cal == original
    assert chosen["marked_points"] == original["marked_points"]
    assert "points_lines" not in metrics
    json.dumps(report, allow_nan=False)
    return chosen, report["points_lines"]


def test_refit_uses_control_lines_only_for_validation():
    for half in (False, True):
        cal, segments, frame = scene(half=half)
        chosen, audit = run_trial(cal, segments, frame)
        assert audit["decision"] == "accepted"
        assert audit["held_lines"] == ([4] if half else [4, 5, 6])
        assert audit["held_rms_px"] == [3., 0.]
        assert np.allclose(chosen["homography_matrix"], scene(0, half)[0]["homography_matrix"])
        assert chosen["pixel_corners"] == cal["pixel_corners"]
        # Cambiar solo el control no debe arrastrar el ajuste hacia él.
        segments[8:, [1, 3]] += 3
        chosen, audit = run_trial(cal, segments, frame)
        assert audit["decision"] == "no_validated_gain"
        assert audit["held_rms_px"] == [0., 3.]
        assert chosen is cal


def test_independent_check_retains_bad_mark_and_alert():
    cal, segments, frame = scene()
    cal["marked_points"][-1]["pixel"][0] += 30
    chosen, audit = run_trial(cal, segments, frame)
    assert chosen is cal
    assert audit["decision"] == "review_required"
    assert audit["review"] == "p6"
    check = audit["leave_one_out"][-1]
    assert check["prediction"] == [280, 770]
    assert check["error_px"] == 30
    assert check["other_rms_px"] == 0


def test_weak_or_ambiguous_evidence_never_overrides_calibration():
    cal, segments, frame = scene()
    for subset in (segments[:0], segments[:8], np.vstack((segments[:4], segments[8:]))):
        chosen, audit = run_trial(cal, subset, frame)
        assert chosen is cal and audit["decision"] == "insufficient_lines"
    assert not cr._match_segments(segments[:2], np.repeat(segments[:1].reshape(1, 2, 2), 2, 0), 8)
    chosen, audit = run_trial(cal, segments, frame[:400])
    assert chosen is cal and audit["decision"] == "frame_size"
    chosen, audit = run_trial(cal, segments, None)
    assert chosen is cal and audit["decision"] == "no_frame"


def test_no_guess_for_four_or_collinear_references():
    cal, segments, frame = scene()
    cal["marked_points"] = cal["marked_points"][:4]
    _, audit = run_trial(cal, segments, frame)
    assert all(m["prediction"] is None for m in audit["leave_one_out"])
    # Al excluir la primera esquina quedarían tres puntos en un fondo.
    cal["marked_points"].append(scene()[0]["marked_points"][-1])
    _, audit = run_trial(cal, segments, frame)
    assert audit["leave_one_out"][0]["prediction"] is None
    assert audit["leave_one_out"][-1]["prediction"] == [280, 770]
    cal["marked_points"][-1] = cal["marked_points"][0]
    chosen, audit = run_trial(cal, segments, frame)
    assert chosen is cal and audit["decision"] == "invalid_marks"


def test_unstable_optimizer_cannot_replace_or_hide_warning():
    cal, segments, frame = scene()
    with patch.object(cr, "_joint_fit", side_effect=ValueError("sin convergencia")):
        chosen, audit = run_trial(cal, segments, frame)
        assert chosen is cal and audit["decision"] == "refinement_error"
    with patch.object(cr, "_joint_fit", return_value=np.diag([-1., 1., 1.])):
        chosen, audit = run_trial(cal, segments, frame)
        assert chosen is cal and audit["decision"] == "invalid_projection"


def test_diagnose_image_is_read_only(tmp_path, capsys):
    cal, segments, frame = scene(0)
    for x1, y1, x2, y2 in segments.astype(int):
        cv2.line(frame, (x1, y1), (x2, y2), 255, 2)
    source, image = tmp_path / "cal.json", tmp_path / "court.png"
    source.write_text(json.dumps(cal))
    assert cv2.imwrite(str(image), frame)
    with patch.object(sys, "argv", ["cal_diagnose", str(source), "--frame", str(image)]):
        cal_diagnose.main()
    out = capsys.readouterr().out
    assert "Sin p6" in out and "Puntos y líneas" in out
    assert "refinement_error" not in out
    assert source.read_text() == json.dumps(cal)


def test_mira_exports_pass_python_geometry_in_all_views():
    # Ejecuta el módulo JS real sin Next ni dependencias npm.
    if not shutil.which("node"):
        import pytest
        pytest.skip("Prueba de interoperabilidad con MIRA requiere Node")
    script = """
        import { readFileSync } from 'node:fs';
        const src = readFileSync('mira/lib/homography.js').toString('base64');
        const m = await import('data:text/javascript;base64,' + src);
        const xy = [[100,500], [700,400], [700,200], [100,100]];
        const points = m.CORNER_NAMES.map((id, i) => ({id, x: xy[i][0], y: xy[i][1]}));
        const views = [[false,'esquina'], [false,'near'], [false,'lateral'],
                       [true,'left'], [true,'right'], [true,'near'], [true,'far']];
        console.log(JSON.stringify(views.map(([halfCourt, netSide]) => {
            const guides = m.guiasDeCentro(points, halfCourt, netSide);
            if (guides.length !== 2) throw new Error(netSide);
            return m.buildCalibration({points, halfCourt, netSide, frameShape:[600,800]});
        })));
    """
    result = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT,
                            text=True, check=True, capture_output=True, timeout=15)
    for cal in json.loads(result.stdout):
        ok, reason, metrics = cc.validate_geometry(cal, max_reproj_px=1.)
        assert ok, reason
        assert metrics["marked_max_residual_px"] == metrics["reprojection_error_px"] == 0
        assert len(cal["marked_points"]) == 4



def test_painted_lines_can_improve_a_self_consistent_four_click_fit():
    cal, segments, frame = scene(shift=1)
    # Los cuatro clics y la H coinciden, pero están una fila bajo la pintura.
    cal["marked_points"] = cal["marked_points"][:4]
    for mark, corner in zip(cal["marked_points"], cal["pixel_corners"]):
        mark["pixel"][1] += 1
        corner[1] += 1
    chosen, audit = run_trial(cal, segments, frame)
    assert audit["decision"] == "accepted"
    assert audit["held_rms_px"][1] < .75
    assert audit["marked_rms_px"][1] <= .5
    assert chosen["pixel_corners"] == cal["pixel_corners"]


def test_point_refit_never_trades_worse_click_accuracy_for_topdown_gain():
    cal, _, _ = scene(0)
    # Perspectiva fuerte y errores repartidos de manera desigual.
    court = np.array([m["court_px"] for m in cal["marked_points"]])
    inverse = np.array([[1., .2, 100], [.1, 2., 30], [0., .003, 1.]])
    image = cr._projection(inverse, court)
    image[-1] += [14., 6.]
    for m, xy in zip(cal["marked_points"], image):
        m["pixel"] = xy.tolist()
    h_top = cv2.findHomography(image, court, 0)[0]
    h_img = np.linalg.inv(cv2.findHomography(court, image, 0)[0])
    # Entre los dos óptimos, cualquiera de los extremos degrada un plano.
    base = (h_top / h_top[2, 2] + h_img / h_img[2, 2]) / 2
    cal["homography_matrix"] = base.tolist()
    assert cr._rms(cr._projection(h_top, image) - court) < cr._rms(cr._projection(base, image) - court)
    assert (cr._rms(cr._projection(np.linalg.inv(h_top), court) - image)
            > cr._rms(cr._projection(np.linalg.inv(base), court) - image))
    result = cr.refit_homography_from_marks(cal)
    assert "refit" not in result


def test_gate_connects_dynamic_lines_and_keeps_fixed_anchor():
    import clara
    import pytest
    cal, segments, frame = scene(0)
    before = copy.deepcopy(cal)
    with patch("court_geometric_calibration.detect_line_segments", return_value=segments) as detector:
        fixed, gate = clara.prepare_calibration(cal, "test", frame, None, track_court=False)
        detector.assert_not_called()
        assert not gate["track_court"] and "points_lines" not in gate
        assert gate["homography_matrix"] == fixed["homography_matrix"]
        dynamic, gate = clara.prepare_calibration(cal, "test", frame, None, track_court=True)
        detector.assert_called_once()
        assert gate["reference_frame"] == 0 and "points_lines" in gate
        assert gate["homography_matrix"] == dynamic["homography_matrix"]
        assert cal == before
    with pytest.raises(RuntimeError, match="incompatible"):
        clara.prepare_calibration(cal, "test", frame[::2], None, track_court=False)
