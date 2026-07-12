"""Refit de homografía en PYTHON desde los clics de MIRA (Isaac, 2026-07-12:
'revisa la matemática interna y asegúrate de que calcule de forma correcta
con Python'). MIRA marca, cv2 re-calcula con error geométrico; se adopta
solo si mejora."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

cv2 = pytest.importorskip("cv2")
from clara import refit_homography_from_marks  # noqa: E402


def _cal_sintetica(n_puntos=6, ruido_px=3.0, semilla=7):
    """Cancha sintética: H exacta conocida + clics con ruido + una H 'de
    MIRA' deliberadamente peor (ajustada solo con los primeros 4 puntos)."""
    rng = np.random.default_rng(semilla)
    H_real = np.array([[0.9, 0.12, -40.0], [0.05, 1.1, -25.0],
                       [1e-4, 2e-4, 1.0]])
    court = rng.uniform(0, 360, size=(n_puntos, 2))
    pix = cv2.perspectiveTransform(
        court.reshape(-1, 1, 2), np.linalg.inv(H_real)).reshape(-1, 2)
    pix_ruidoso = pix + rng.normal(0, ruido_px, pix.shape)
    # la "H de MIRA": exacta sobre los primeros 4 clics ruidosos → sesgada
    H_js = cv2.getPerspectiveTransform(
        pix_ruidoso[:4].astype(np.float32), court[:4].astype(np.float32))
    marks = [{"name": f"p{i}", "pixel": list(map(float, pix_ruidoso[i])),
              "court_px": list(map(float, court[i]))}
             for i in range(n_puntos)]
    return {"homography_matrix": H_js.tolist(), "marked_points": marks,
            "court_size_m": [9, 9], "pixels_per_meter": 40}


def _rms(H, marks):
    src = np.array([m["pixel"] for m in marks])
    dst = np.array([m["court_px"] for m in marks])
    p = cv2.perspectiveTransform(
        src.reshape(-1, 1, 2), np.asarray(H, float)).reshape(-1, 2)
    return float(np.sqrt(((p - dst) ** 2).sum(axis=1).mean()))


def test_refit_mejora_y_deja_rastro():
    cal = _cal_sintetica()
    antes = _rms(cal["homography_matrix"], cal["marked_points"])
    cal = refit_homography_from_marks(cal)
    despues = _rms(cal["homography_matrix"], cal["marked_points"])
    assert despues <= antes
    assert cal["refit"]["n_puntos"] == 6
    assert cal["refit"]["rms_despues"] <= cal["refit"]["rms_antes"]
    assert "homography_matrix_original" in cal   # auditable, no se pierde


def test_sin_court_px_no_toca_nada():
    """Cals viejas (MIRA anterior, autocal, a mano): sin court_px el refit
    no opina — cero backfill, cero sorpresas."""
    cal = _cal_sintetica()
    for m in cal["marked_points"]:
        del m["court_px"]
    H0 = [row[:] for row in cal["homography_matrix"]]
    cal = refit_homography_from_marks(cal)
    assert cal["homography_matrix"] == H0 and "refit" not in cal


def test_con_4_puntos_no_toca_nada():
    """4 puntos = ajuste exacto en ambos lados: no hay nada que refinar."""
    cal = _cal_sintetica(n_puntos=4)
    H0 = [row[:] for row in cal["homography_matrix"]]
    cal = refit_homography_from_marks(cal)
    assert cal["homography_matrix"] == H0 and "refit" not in cal
