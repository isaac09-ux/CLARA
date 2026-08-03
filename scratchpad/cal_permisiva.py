# -*- coding: utf-8 -*-
"""
cal_permisiva.py — calibración de COSECHA (sin geometría real).

Idea de Isaac (2026-08-03): "¿y si lo corremos sin homografía?". CLARA
exige una cal, pero lo único que aporta es píxel->metro. Para COSECHAR
VENTANAS (balón, jugadoras, toques, rallies) todo vive en píxeles.
Entonces: un polígono que cubre TODO el cuadro ⇒ nada se rechaza por
"fuera de cancha".

Convención respetada (src/court_constants.py): la homografía de la cal
mapea IMAGEN -> topdown px (metros × ppm), y el gate compara
project(inv(H), canonical_corners·ppm) contra pixel_corners. Aquí se
construye exactamente así, con las esquinas canónicas mapeadas al
cuadro completo ⇒ reproyección ~0.

⚠️ Los runs hechos con esta cal tienen coordenadas de cancha SIN
SENTIDO (la "cancha" es el cuadro). Sirven para cosechar ventanas de
entrenamiento; NO deben ingerirse a LUCIA ni usarse para zonas o
distancias. Se marca con "_sin_geometria": true.

Uso: cal_permisiva.py <video.mp4> [salida.json]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\isaac\CLARA\src")
import court_constants as cc  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

video = Path(sys.argv[1])
salida = Path(sys.argv[2]) if len(sys.argv) > 2 else \
    video.with_name(video.stem + "_cal_permisiva.json")

cap = cv2.VideoCapture(str(video))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H_px = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()
if not W or not H_px:
    sys.exit(f"no pude leer {video}")

LARGO_M = 18.0
ANCHO_M = 9.0
ppm = W / LARGO_M          # arbitrario pero coherente

# esquinas canónicas de cancha (metros) en el orden del repo, y las
# mismas cuatro esquinas del cuadro para mapearlas
canon_m = np.asarray(cc.canonical_corners(LARGO_M), dtype=np.float64)
canon_top = canon_m * ppm                       # topdown px
frame_esq = np.float32([[1.0, 1.0], [W - 1.0, 1.0],
                        [W - 1.0, H_px - 1.0], [1.0, H_px - 1.0]])

# H: imagen -> topdown px
Hi2c, _ = cv2.findHomography(frame_esq, np.float32(canon_top))

err = cc.measure_reprojection_error(Hi2c, frame_esq.tolist(),
                                    [ANCHO_M, LARGO_M], ppm)
print(f"esquinas canónicas (m): {[[round(v,1) for v in p] for p in canon_m]}")
print(f"reproyección de la cal permisiva: {err:.2f} px")

cal = {
    "_comment": "CAL PERMISIVA DE COSECHA — geometria FALSA a proposito. "
                "El poligono es el cuadro completo para que nada se "
                "rechace por 'fuera de cancha'. NO usar para zonas, "
                "distancias ni ingesta a LUCIA.",
    "_sin_geometria": True,
    "_generado": "scratchpad/cal_permisiva.py 2026-08-03",
    "pixels_per_meter": float(ppm),
    "court_size_m": [ANCHO_M, LARGO_M],
    "frame_shape": [H_px, W, 3],
    "half_court": False,
    "pixel_corners": [[float(a), float(b)] for a, b in frame_esq],
    "homography_matrix": Hi2c.tolist(),
    "marked_points": [],
    "court_horizon_y": 0,
    "max_person_height_ratio": 0.95,
    "max_person_width_ratio": 0.95,
}
salida.write_text(json.dumps(cal, ensure_ascii=False, indent=2),
                  encoding="utf-8")
print(f"-> {salida}")
