# -*- coding: utf-8 -*-
"""ab_pose.py — A/B de estimadores de pose sobre NUESTRO régimen chico.

Pregunta (Isaac, 2026-08-09): RTMPose (rtmlib) vs YOLO-pose, ¿cuál nos sirve?
Importa porque tres señales de docs/DOCTRINA_COACH.md están marcadas 🦴
(bloqueadas por falta de pose): contacto adelante-del-torso en digs, apertura
temprana de hombros, y el careo FIVB-vs-Chijo de orientación al recibir.

Hipótesis a falsear: los dos enfoques son estructuralmente distintos y eso
debería importar EN NUESTRO CASO más que en un benchmark COCO —

  YOLO-pose  es de una pasada: mira el frame completo a imgsz fijo. Una
             jugadora de 100 px sigue midiendo 100 px para la red.
  RTMPose    es top-down: recorta cada caja de persona y la re-escala a
             192×256 ANTES de estimar. La jugadora chica llega "ampliada".

Si eso es cierto, RTMPose debería aguantar mejor el régimen chico aunque en
COCO empaten — y COCO está lleno de gente grande, así que el benchmark no lo
diría. Sin verdad de keypoints, no se puede declarar un ganador por precisión;
lo que SÍ se puede medir sin mentir:

  cobertura      : % de jugadoras detectadas que reciben esqueleto usable
  confianza      : de los keypoints que la doctrina necesita (hombros/muñecas)
  acuerdo        : distancia entre ambos métodos en los mismos hombros
                   (donde coinciden, probablemente ambos aciertan; donde no,
                   al menos uno se equivoca)
  velocidad      : s/frame, que decide si es viable en producción

Uso: ab_pose.py [n_frames]
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(r"C:\Users\isaac\CLARA")
sys.path.insert(0, str(RAIZ / "src"))
sys.stdout.reconfigure(encoding="utf-8")

POOL = RAIZ / "out/bateria_nueva/frames_nativo"
N_FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 12
HOMBROS, MUNECAS = (5, 6), (9, 10)
CONF_MIN = 0.5          # umbral de keypoint "usable"


def frames_de_prueba():
    """Frames reales de las 3 vistas, priorizando las difíciles (detras)."""
    import json
    pool = json.loads((RAIZ / "scratchpad/bateria_nueva_pool.json")
                      .read_text(encoding="utf-8"))["windows"]
    por_vista = {}
    for w in pool:
        por_vista.setdefault(w["origen"]["vista"], []).append(w["window_id"])
    sel = []
    for vista, wids in sorted(por_vista.items()):
        for wid in wids[:max(1, N_FRAMES // len(por_vista))]:
            f = POOL / wid / "f06.jpg"
            if f.exists():
                sel.append((vista, wid, f))
    return sel[:N_FRAMES]


def main():
    from ultralytics import YOLO
    pruebas = frames_de_prueba()
    print(f"frames de prueba: {len(pruebas)} "
          f"({len(set(v for v, _, _ in pruebas))} vistas)\n")

    det = YOLO("yolo26m.pt")          # el MISMO detector de personas de CLARA
    yolo_pose = YOLO("yolo26m-pose.pt")
    from pose_rtmlib import PoseEstimator
    rtm = PoseEstimator(device="cpu", backend="onnxruntime")

    filas = []
    for vista, wid, f in pruebas:
        img = cv2.imread(str(f))
        # 1) cajas de persona con NUESTRO detector (el escenario real)
        t0 = time.time()
        r = det(img, verbose=False, conf=0.35, classes=[0])[0]
        cajas = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.empty((0, 4))
        t_det = time.time() - t0
        altos = [b[3] - b[1] for b in cajas]

        # 2) YOLO-pose (una pasada sobre el frame completo)
        t0 = time.time()
        rp = yolo_pose(img, verbose=False, conf=0.35)[0]
        t_yolo = time.time() - t0
        ky = (rp.keypoints.data.cpu().numpy()
              if rp.keypoints is not None and len(rp.keypoints) else
              np.empty((0, 17, 3)))

        # 3) RTMPose (top-down: recorta cada caja y la amplía)
        t0 = time.time()
        try:
            lote = rtm.estimate_batch(img, cajas) if len(cajas) else []
            # estimate_batch devuelve dicts {keypoints, scores}; se arma el
            # mismo tensor (N,17,3) que YOLO para comparar peras con peras
            kr = (np.array([np.c_[np.array(d["keypoints"]),
                                  np.array(d["scores"])] for d in lote])
                  if lote else np.empty((0, 17, 3)))
        except Exception as e:
            print(f"  ! rtmlib falló en {wid}: {str(e)[:90]}")
            kr = np.empty((0, 17, 3))
        t_rtm = time.time() - t0

        def usables(k, idxs):
            if not len(k):
                return 0, 0.0
            c = k[:, idxs, 2]
            return int((c >= CONF_MIN).all(axis=1).sum()), float(c.mean())

        uy_h, cy_h = usables(ky, list(HOMBROS))
        ur_h, cr_h = usables(kr, list(HOMBROS))
        uy_m, cy_m = usables(ky, list(MUNECAS))
        ur_m, cr_m = usables(kr, list(MUNECAS))
        filas.append(dict(vista=vista, wid=wid, n=len(cajas),
                          alto_med=float(np.median(altos)) if altos else 0,
                          y_pers=len(ky), r_pers=len(kr),
                          y_h=uy_h, r_h=ur_h, y_m=uy_m, r_m=ur_m,
                          cy_h=cy_h, cr_h=cr_h, cy_m=cy_m, cr_m=cr_m,
                          t_det=t_det, t_yolo=t_yolo, t_rtm=t_rtm,
                          ky=ky, kr=kr))
        print(f"  {vista:20s} personas {len(cajas):2d} (alto med "
              f"{filas[-1]['alto_med']:5.0f}px) | hombros usables  "
              f"YOLO {uy_h:2d}  RTM {ur_h:2d}", flush=True)

    # ---- resumen
    tot_p = sum(f["n"] for f in filas)
    print(f"\n{'':22s}{'YOLO-pose':>14s}{'RTMPose':>12s}")
    print("-" * 48)
    print(f"{'personas detectadas':22s}{sum(f['y_pers'] for f in filas):>14d}"
          f"{sum(f['r_pers'] for f in filas):>12d}   (cajas: {tot_p})")
    for lbl, ky_, kr_ in [("hombros usables", "y_h", "r_h"),
                          ("muñecas usables", "y_m", "r_m")]:
        a, b = sum(f[ky_] for f in filas), sum(f[kr_] for f in filas)
        print(f"{lbl:22s}{a:>10d} ({100*a/max(1,tot_p):3.0f}%)"
              f"{b:>8d} ({100*b/max(1,tot_p):3.0f}%)")
    for lbl, ky_, kr_ in [("conf. hombros", "cy_h", "cr_h"),
                          ("conf. muñecas", "cy_m", "cr_m")]:
        a = np.mean([f[ky_] for f in filas if f[ky_]] or [0])
        b = np.mean([f[kr_] for f in filas if f[kr_]] or [0])
        print(f"{lbl:22s}{a:>14.2f}{b:>12.2f}")
    print(f"{'seg/frame':22s}{np.mean([f['t_yolo'] for f in filas]):>14.2f}"
          f"{np.mean([f['t_rtm'] for f in filas]):>12.2f}"
          f"   (+{np.mean([f['t_det'] for f in filas]):.2f} del detector)")

    # ---- por vista (el régimen chico vive en 'detras')
    print(f"\n{'vista':22s}{'alto med':>10s}{'YOLO h':>9s}{'RTM h':>8s}")
    print("-" * 49)
    for v in sorted(set(f["vista"] for f in filas)):
        sub = [f for f in filas if f["vista"] == v]
        n = sum(s["n"] for s in sub)
        print(f"{v:22s}{np.median([s['alto_med'] for s in sub]):>9.0f}px"
              f"{100*sum(s['y_h'] for s in sub)/max(1,n):>8.0f}%"
              f"{100*sum(s['r_h'] for s in sub)/max(1,n):>7.0f}%")

    np.save(RAIZ / "scratchpad/ab_pose_datos.npy",
            np.array([{k: v for k, v in f.items() if k not in ("ky", "kr")}
                      for f in filas], dtype=object))
    print("\n(datos en scratchpad/ab_pose_datos.npy)")


if __name__ == "__main__":
    main()
