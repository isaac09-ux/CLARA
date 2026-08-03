# -*- coding: utf-8 -*-
"""
cal_permisiva.py — calibración de COSECHA (sin geometría real).

Idea de Isaac (2026-08-03): "¿y si lo corremos sin homografía?". CLARA
exige una cal, pero lo único que la cal aporta es píxel->metro. Para
COSECHAR VENTANAS (balón, jugadoras, toques, rallies) todo vive en
píxeles. Entonces: un polígono que cubre TODO el cuadro ⇒ nada se
rechaza por "fuera de cancha".

⚠️ Los runs hechos con esta cal tienen coordenadas de cancha SIN
SENTIDO. Sirven para cosechar ventanas de entrenamiento; NO deben
ingerirse a LUCIA ni usarse para zonas/distancias. El archivo se marca
con "_sin_geometria": true para que sea imposible confundirlo.

Uso: cal_permisiva.py <video.mp4> [salida.json]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

video = Path(sys.argv[1])
salida = Path(sys.argv[2]) if len(sys.argv) > 2 else \
    video.with_name(video.stem + "_cal_permisiva.json")

cap = cv2.VideoCapture(str(video))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()
if not W or not H:
    sys.exit(f"no pude leer {video}")

# polígono = el cuadro completo, con un margen hacia adentro de 1 px
# para que ningún test de borde lo rechace
esquinas = [[1.0, 1.0], [W - 1.0, 1.0], [W - 1.0, H - 1.0], [1.0, H - 1.0]]

# homografía cancha(cm)->píxel que mapea la cancha a ese mismo cuadro.
# Es ARBITRARIA: existe solo para que el pipeline no reviente.
src = np.float32([[0, 0], [360, 0], [360, 720], [0, 720]])   # 9x18 m en cm
dst = np.float32(esquinas)
Hm, _ = cv2.findHomography(src, dst)

cal = {
    "_comment": "CAL PERMISIVA DE COSECHA — geometria FALSA a proposito. "
                "Sirve para cosechar ventanas (balon/jugadoras/toques) sin "
                "que el poligono on-court rechace nada. NO usar para zonas, "
                "distancias ni ingesta a LUCIA.",
    "_sin_geometria": True,
    "_generado": "scratchpad/cal_permisiva.py 2026-08-03",
    "court_size_m": [9, 18],
    "frame_shape": [H, W, 3],
    "half_court": False,
    "pixel_corners": esquinas,
    "homography_matrix": Hm.tolist(),
    "marked_points": [],
    "court_horizon_y": None,
    "max_person_height_ratio": 0.95,
    "max_person_width_ratio": 0.95,
}
salida.write_text(json.dumps(cal, ensure_ascii=False, indent=2),
                  encoding="utf-8")
print(f"cal permisiva para {video.name} ({W}x{H}) -> {salida}")
print("  polígono: cuadro completo · geometría: FALSA (marcada)")
