"""Preflight del JSON de smoke en Cloud Shell, sin NumPy, OpenCV ni GPU."""
import hashlib
import json
import math
import sys


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def check(raw):
    cal = json.loads(raw)
    if not isinstance(cal, dict):
        raise ValueError("se requiere un objeto JSON")
    if cal.get("court_size_m") != [9, 18] or cal.get("half_court", False) is not False:
        raise ValueError("el smoke requiere cancha completa de 9 × 18 m")
    # MIRA guarda [alto, ancho]. Validar también el orden [ancho, alto]
    # del campo heredado si están presentes los dos.
    shape = cal.get("frame_shape", [1080, 1920])
    if (not isinstance(shape, list) or shape[:2] != [1080, 1920]
            or cal.get("frame_size_px", [1920, 1080]) != [1920, 1080]):
        raise ValueError("el smoke requiere calibración de 1920 × 1080")
    ppm = cal.get("pixels_per_meter")
    if not _number(ppm) or ppm <= 0:
        raise ValueError("pixels_per_meter debe ser finito y positivo")
    h = cal.get("homography_matrix")
    if not (isinstance(h, list) and len(h) == 3
            and all(isinstance(row, list) and len(row) == 3 and all(map(_number, row)) for row in h)):
        raise ValueError("homography_matrix debe ser 3 × 3 finita")
    (a, b, c), (d, e, f), (g, i, j) = h
    det = a * (e*j - f*i) - b * (d*j - f*g) + c * (d*i - e*g)
    if not math.isfinite(det) or abs(det) < 1e-9:
        raise ValueError("homografía singular")
    # Tercera fila de adj(H). Su producto con cada esquina da el signo
    # del jacobiano local, incluso si el JSON contiene -H en lugar de H.
    for x, y in ((0, 0), (9, 0), (9, 18), (0, 18)):
        scale = (d*i - e*g) * x * ppm + (b*g - a*i) * y * ppm + a*e - b*d
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("cancha reflejada o con esquinas detrás de la cámara")
    corners = cal.get("pixel_corners")
    if corners is not None and not (
        isinstance(corners, list) and len(corners) == 4
        and all(isinstance(p, list) and len(p) == 2 and all(map(_number, p)) for p in corners)
    ):
        raise ValueError("pixel_corners debe contener cuatro puntos finitos")
    return hashlib.sha256(raw).hexdigest()


if __name__ == "__main__":
    try:
        print(check(sys.stdin.buffer.read()))
    except (ValueError, OverflowError) as exc:
        sys.exit(f"Calibración inválida para etapa 3 · {exc}")
