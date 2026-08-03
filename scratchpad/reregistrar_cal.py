# -*- coding: utf-8 -*-
"""
reregistrar_cal.py — cura del polígono corrido (segA/segB de Hormigas:
0 tracks, 39k y 17k detecciones tiradas "fuera de cancha").

Diagnóstico visual 2026-08-03: el polígono está desplazado respecto a la
cancha real. Es el bug conocido: la cal se marcó sobre un ancla del video
CRUDO y el segmento corre ESTABILIZADO (el estabilizador recorta/mueve el
cuadro). Cura: re-registro ORB del ancla al frame del segmento y
transporte del polígono por esa homografía.

Uso: reregistrar_cal.py segA segB  (o los que sean)
Escribe out/<run>/cal_mira_reregistrada.json y una imagen de control.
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
MIN_INLIERS = 25


def candidatos_ancla():
    ancs = list(VID.glob("*hormigas*ancla*.jpg")) + \
        list(VID.glob("*hormigas*_ancla.jpg"))
    return sorted(set(ancs))


def registrar(img_src, img_dst):
    """Homografía src->dst por ORB+RANSAC. Devuelve (H, inliers)."""
    orb = cv2.ORB_create(nfeatures=8000)
    g1 = cv2.cvtColor(img_src, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img_dst, cv2.COLOR_BGR2GRAY)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        return None, 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    pares = bf.knnMatch(d1, d2, k=2)
    buenos = [m for m, n in pares if m.distance < 0.75 * n.distance]
    if len(buenos) < MIN_INLIERS:
        return None, len(buenos)
    src = np.float32([k1[m.queryIdx].pt for m in buenos]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in buenos]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return H, int(mask.sum()) if mask is not None else 0


def frame_medio(ruta):
    cap = cv2.VideoCapture(str(ruta))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 3)
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


for seg in (sys.argv[1:] or ["segA", "segB"]):
    run = RUNS[seg]
    cal_p = RAIZ / "out" / run / "cal_mira.json"
    cal = json.loads(cal_p.read_text(encoding="utf-8"))
    destino = frame_medio(VID / BASE.format(seg))
    if destino is None:
        print(f"{seg}: sin frame"); continue

    mejor = (None, 0, None)
    for anc in candidatos_ancla():
        img = cv2.imread(str(anc))
        if img is None:
            continue
        H, inl = registrar(img, destino)
        print(f"  {seg} <- {anc.name}: {inl} inliers")
        if H is not None and inl > mejor[1]:
            mejor = (H, inl, anc)
    H, inl, anc = mejor
    if H is None or inl < MIN_INLIERS:
        print(f"{seg}: SIN registro fiable (mejor {inl}) — no toco nada\n")
        continue

    pc = np.array(cal["pixel_corners"], dtype=np.float32).reshape(-1, 1, 2)
    nuevo = cv2.perspectiveTransform(pc, H).reshape(-1, 2)
    print(f"{seg}: registrado con {anc.name} ({inl} inliers)")
    print(f"   antes: {[[int(v) for v in p] for p in pc.reshape(-1,2)]}")
    print(f"   ahora: {[[int(v) for v in p] for p in nuevo]}")

    cal2 = dict(cal)
    cal2["pixel_corners"] = [[float(a), float(b)] for a, b in nuevo]
    cal2["_reregistro"] = {"ancla": anc.name, "inliers": inl,
                           "fecha": "2026-08-03",
                           "motivo": "poligono corrido: cal de video crudo "
                                     "sobre segmento estabilizado"}
    (RAIZ / "out" / run / "cal_mira_reregistrada.json").write_text(
        json.dumps(cal2, ensure_ascii=False, indent=2), encoding="utf-8")

    viz = destino.copy()
    cv2.polylines(viz, [np.int32(cal["pixel_corners"])], True, (0, 0, 255), 3)
    cv2.polylines(viz, [np.int32(nuevo)], True, (0, 255, 0), 4)
    cv2.putText(viz, f"{seg}: rojo=viejo  verde=re-registrado", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    h, w = viz.shape[:2]
    cv2.imwrite(str(DEST / f"rereg_{seg}.jpg"),
                cv2.resize(viz, (1100, int(h * 1100 / w))),
                [cv2.IMWRITE_JPEG_QUALITY, 86])
    print(f"   control: rereg_{seg}.jpg\n")
