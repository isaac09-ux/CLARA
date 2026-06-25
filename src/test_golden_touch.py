"""
test_golden_touch.py — guarda de regresión DETERMINISTA para detect_touches.

Por qué: detect_touches (el heurístico de toques) es el cuello #1 (~24% precisión)
y va a recibir cambios (umbrales adaptativos, fusión con el cabezal TCN). Este test
NO mide calidad contra ground truth (el GT humano es N≈2 toques en 1 clip: un umbral
de F1 sería flaky). Es un snapshot de "no cambió el comportamiento en silencio":
alimenta una trayectoria sintética FIJA por la ruta REAL
(touch_machine.reconstruct_ball → detect_touches, vía temporal_touch_head.
detect_touches_frames) y verifica que los frames de toque siguen siendo los mismos.

Si cambias detect_touches a propósito, este test FALLARÁ — es lo esperado: corre
`python src/test_golden_touch.py --print`, revisa que los frames nuevos tengan
sentido y actualiza EXPECTED_FRAMES.

Es env-pinned (numpy + scipy.signal.find_peaks): un cambio de comportamiento en esas
libs también lo dispara, que es justo lo que queremos cazar. Pensado como job manual
(`python src/test_golden_touch.py` o `pytest src/test_golden_touch.py`), no CI sin-GPU.
"""
import sys
from pathlib import Path

# Permite correr tanto desde src/ (como los demás test_*.py) como desde la raíz.
sys.path.insert(0, str(Path(__file__).resolve().parent))


# Trayectoria sintética: zig-zag determinista en una "caja". Cada 12 frames la
# velocidad se invierte (un "contacto"): genera un pico limpio de |aceleración|
# muy por encima del percentil 92 y de la prominencia mínima (3 px/frame²).
def _synthetic_ball_track(segments=7, seg_len=12, vx0=9.0, vy0=-4.0,
                          x0=100.0, y0=320.0):
    x, y, vx, vy, f = x0, y0, vx0, vy0, 0
    bt = []
    for _ in range(segments):
        for _ in range(seg_len):
            bt.append({"frame": f, "img_x": round(x, 2), "img_y": round(y, 2),
                       "conf": 1.0, "is_interpolated": False})
            x += vx; y += vy; f += 1
        vx, vy = -vx, -vy   # contacto: invierte la dirección
    return bt


# Snapshot generado con la trayectoria de arriba (segments=7, seg_len=12). Si un
# cambio INTENCIONAL en detect_touches mueve estos frames, regenéralo con --print.
EXPECTED_FRAMES = [13, 25, 37, 49, 61, 73]


def _run():
    import temporal_touch_head as tth
    fps = 30
    data = {"fps": fps, "ball_track": _synthetic_ball_track()}
    return list(tth.detect_touches_frames(data, fps))


def test_golden_detect_touches():
    try:
        import numpy  # noqa: F401
        import scipy  # noqa: F401
    except ImportError:  # pragma: no cover
        import pytest
        pytest.skip("numpy/scipy no instalados — detect_touches no evaluable")
    frames = _run()
    assert frames == EXPECTED_FRAMES, (
        f"detect_touches cambió de comportamiento.\n"
        f"  esperado: {EXPECTED_FRAMES}\n  obtenido: {frames}\n"
        f"Si el cambio es intencional, actualiza EXPECTED_FRAMES "
        f"(python src/test_golden_touch.py --print).")


if __name__ == "__main__":
    try:  # consolas Windows cp1252 revientan con caracteres no-ASCII
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if "--print" in sys.argv:
        print(_run())
    else:
        test_golden_detect_touches()
        print("[OK] golden detect_touches:", EXPECTED_FRAMES)
