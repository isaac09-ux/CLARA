# -*- coding: utf-8 -*-
"""ab_pose_acuerdo.py — la segunda mitad del A/B: ¿la cobertura de RTMPose
es REAL o es que no sabe abstenerse?

RTMPose es top-down: recibe una caja y SIEMPRE devuelve 17 keypoints. Su
"cobertura del 100%" podría ser incapacidad de decir "no sé". YOLO-pose, de
una pasada, simplemente no reporta a quien no ve — sus 60% son abstenciones,
no fallos. Por eso la cobertura sola no decide nada.

Prueba sin verdad de keypoints: donde YOLO-pose SÍ se compromete (confianza
alta), tratamos su hombro como referencia y medimos qué tan lejos cae el de
RTMPose. Si RTMPose coincide ahí, sus detecciones extra son creíbles; si ni
en los casos fáciles coincide, su cobertura es humo.

Además dibuja los dos esqueletos sobre el mismo frame para inspección propia
(protocolo: nada se entrega sin haberlo visto).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(r"C:\Users\isaac\CLARA")
sys.path.insert(0, str(RAIZ / "src"))
sys.stdout.reconfigure(encoding="utf-8")
POOL = RAIZ / "out/bateria_nueva/frames_nativo"
HOMBROS = (5, 6)
ESQUELETO = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12),
             (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def main():
    from ultralytics import YOLO
    from pose_rtmlib import PoseEstimator
    import json
    pool = json.loads((RAIZ / "scratchpad/bateria_nueva_pool.json")
                      .read_text(encoding="utf-8"))["windows"]
    por_vista = {}
    for w in pool:
        por_vista.setdefault(w["origen"]["vista"], []).append(w["window_id"])
    muestras = [(v, ws[0]) for v, ws in sorted(por_vista.items())]

    det = YOLO("yolo26m.pt")
    yp = YOLO("yolo26m-pose.pt")
    rtm = PoseEstimator(device="cpu", backend="onnxruntime")

    dists, n_par = [], 0
    for vista, wid in muestras:
        img = cv2.imread(str(POOL / wid / "f06.jpg"))
        cajas = det(img, verbose=False, conf=0.35, classes=[0])[0].boxes.xyxy.cpu().numpy()
        rp = yp(img, verbose=False, conf=0.35)[0]
        ky = (rp.keypoints.data.cpu().numpy()
              if rp.keypoints is not None and len(rp.keypoints) else np.empty((0, 17, 3)))
        lote = rtm.estimate_batch(img, cajas)
        kr = (np.array([np.c_[np.array(d["keypoints"]), np.array(d["scores"])]
                        for d in lote]) if lote else np.empty((0, 17, 3)))

        # emparejar por cercania del punto medio de hombros
        for a in ky:
            if (a[list(HOMBROS), 2] < 0.7).any():
                continue                       # solo donde YOLO se compromete
            ma = a[list(HOMBROS), :2].mean(axis=0)
            if not len(kr):
                continue
            mb = kr[:, list(HOMBROS), :2].mean(axis=1)
            j = int(np.argmin(np.linalg.norm(mb - ma, axis=1)))
            d = float(np.linalg.norm(mb[j] - ma))
            # normalizar por el alto de la persona (px absolutos enganan
            # entre vistas: la misma jugadora mide distinto de lejos)
            alto = float(np.linalg.norm(a[5, :2] - a[11, :2])) or 1.0
            if d < 200:                        # mismo humano, no otro
                dists.append(d / max(alto, 1e-6))
                n_par += 1

        # ---- dibujo para inspeccion propia
        vis = img.copy()
        for k, col in ((ky, (0, 200, 255)), (kr, (255, 120, 0))):
            for p in k:
                for i, j2 in ESQUELETO:
                    if p[i, 2] > 0.4 and p[j2, 2] > 0.4:
                        cv2.line(vis, tuple(p[i, :2].astype(int)),
                                 tuple(p[j2, :2].astype(int)), col, 2)
        cv2.putText(vis, f"{vista}  AMARILLO=YOLO-pose  AZUL=RTMPose",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        cv2.imwrite(str(RAIZ / f"scratchpad/ab_pose_{vista}.jpg"),
                    cv2.resize(vis, (1280, 720)))

    d = np.array(dists)
    print(f"\npares comparados (YOLO confiado >0.7): {n_par}")
    if len(d):
        print(f"distancia RTM vs YOLO en el mismo hombro, "
              f"normalizada por torso:")
        print(f"   mediana {np.median(d):.3f}   p90 {np.percentile(d, 90):.3f}"
              f"   max {d.max():.3f}")
        print(f"   dentro de 0.15 torso (coinciden): "
              f"{100*(d < 0.15).mean():.0f}%")
    print("\nimagenes: scratchpad/ab_pose_<vista>.jpg")


if __name__ == "__main__":
    main()
