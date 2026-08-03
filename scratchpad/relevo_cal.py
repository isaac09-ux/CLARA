# -*- coding: utf-8 -*-
"""
relevo_cal.py — CAL POR RELEVO (técnica de Isaac): pásale la calibración
de un segmento que SÍ funcionó a uno que falló, re-registrando por ORB.

Caso 2026-08-03: segA y segB de Hormigas dieron 0 tracks porque sus
marcas no incluían las esquinas cercanas y la homografía extrapoló las
esquinas 500 px fuera del cuadro. segC (63 tracks) y segE (28) tienen
cals sanas y vistas parecidas.

Uso: relevo_cal.py <destino> <donante>   p.ej.  relevo_cal.py segA segE
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
VID = RAIZ / "data" / "videos"
DEST = RAIZ / "scratchpad" / "cal_hormigas"
DEST.mkdir(exist_ok=True)
BASE = "20260721_kioto_vs_hormigas_RAW_{}_kioto-vs-hormigas_estab.mp4"
RUNS = {"segA": "scout_20260721_h_segA", "segB": "scout_20260721_h_segB",
        "segC": "scout_20260721_h_segC", "segE": "scout_20260721_h_segE"}


def frame_medio(seg):
    cap = cv2.VideoCapture(str(VID / BASE.format(seg)))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 3)
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


def registrar(a, b):
    orb = cv2.ORB_create(nfeatures=10000)
    k1, d1 = orb.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = orb.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    buenos = [m for m, n in bf.knnMatch(d1, d2, k=2)
              if m.distance < 0.75 * n.distance]
    if len(buenos) < 20:
        return None, len(buenos)
    src = np.float32([k1[m.queryIdx].pt for m in buenos]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in buenos]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return H, int(mask.sum()) if mask is not None else 0


destino, donante = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 \
    else ("segA", "segE")
fr_d, fr_o = frame_medio(destino), frame_medio(donante)
if fr_d is None or fr_o is None:
    sys.exit("faltan frames")

H, inl = registrar(fr_o, fr_d)
print(f"{donante} -> {destino}: {inl} inliers")
if H is None:
    sys.exit("registro insuficiente")

cal_o = json.loads((RAIZ / "out" / RUNS[donante] / "cal_mira.json")
                   .read_text(encoding="utf-8"))
cal_d = json.loads((RAIZ / "out" / RUNS[destino] / "cal_mira.json")
                   .read_text(encoding="utf-8"))

pc = np.array(cal_o["pixel_corners"], np.float32).reshape(-1, 1, 2)
nuevo = cv2.perspectiveTransform(pc, H).reshape(-1, 2)
print(f"  esquinas donadas: {[[int(v) for v in p] for p in nuevo]}")
print(f"  esquinas rotas  : {[[int(v) for v in p] for p in cal_d['pixel_corners']]}")

# marcas del donante transportadas -> re-derivar homografía cancha->píxel
marcas = []
for m in cal_o.get("marked_points", []):
    p = np.array([[m["pixel"]]], np.float32)
    q = cv2.perspectiveTransform(p, H).reshape(2)
    marcas.append({"name": m["name"], "pixel": [float(q[0]), float(q[1])],
                   "court_px": m["court_px"]})
if len(marcas) >= 4:
    src = np.float32([m["court_px"] for m in marcas])
    dst = np.float32([m["pixel"] for m in marcas])
    Hc, _ = cv2.findHomography(src, dst, cv2.RANSAC, 8.0)
else:
    Hc = None

cal2 = dict(cal_d)
cal2["pixel_corners"] = [[float(a), float(b)] for a, b in nuevo]
cal2["marked_points"] = marcas
if Hc is not None:
    cal2["homography_matrix"] = Hc.tolist()
cal2["_relevo"] = {"donante": donante, "inliers": inl, "fecha": "2026-08-03",
                   "motivo": "homografia propia mal condicionada (esquinas "
                             "cercanas extrapoladas fuera del cuadro)"}
salida = RAIZ / "out" / RUNS[destino] / "cal_mira_relevo.json"
salida.write_text(json.dumps(cal2, ensure_ascii=False, indent=2),
                  encoding="utf-8")

viz = fr_d.copy()
cv2.polylines(viz, [np.int32(cal_d["pixel_corners"])], True, (0, 0, 255), 3)
cv2.polylines(viz, [np.int32(nuevo)], True, (0, 255, 0), 4)
for m in marcas:
    cv2.circle(viz, (int(m["pixel"][0]), int(m["pixel"][1])), 9,
               (255, 200, 0), -1)
cv2.putText(viz, f"{destino}: rojo=roto  verde=relevo de {donante}",
            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
h, w = viz.shape[:2]
cv2.imwrite(str(DEST / f"relevo_{destino}.jpg"),
            cv2.resize(viz, (1100, int(h * 1100 / w))),
            [cv2.IMWRITE_JPEG_QUALITY, 86])
print(f"  -> {salida.name} · control: relevo_{destino}.jpg")
