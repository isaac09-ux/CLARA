"""
train_court_model.py — Cierra el loop de aprendizaje de la calibración.

Toma los EJEMPLOS ETIQUETADOS que junta calibrate_assisted.py cada vez que
revisás/corregís las esquinas de SAM (data/court_labels/), arma un dataset
YOLO-pose y entrena un modelo de keypoints de cancha. Ese modelo es el que usa
clara.py --court-model para auto-calibrar: con cada corrección tuya MEJORA, y
con el tiempo SAM/el modelo deja de necesitar arrastre.

APRENDIZAJE DE LO MALO Y LO BUENO
---------------------------------
Cada label trae `correction_px` = cuánto erró SAM en cada esquina. Los ejemplos
donde SAM falló FEO (corrección grande) son los CASOS DIFÍCILES: los que el
modelo más necesita aprender. Por eso los SOBRE-MUESTREAMOS (active learning):
un ejemplo donde SAM erró 700px pesa más en el entrenamiento que uno donde casi
acertó. Así el modelo aprende sobre todo de los errores de SAM.

KEYPOINTS (mismo esquema que court_keypoints.py)
------------------------------------------------
6 puntos: P0(0,18) P1(9,18) P2(9,0) P3(0,0) C_izq(0,9) C_der(9,9) [metros].
Las 4 esquinas vienen del editor (TL,TR,BR,BL → [0,0][9,0][9,18][0,18]); los 2
centrales se derivan proyectando por la homografía de esas 4 esquinas.

Uso:
  python src/train_court_model.py --labels data/court_labels --epochs 100
  # luego:
  python src/clara.py video.mp4 --court-model runs/court_kp/weights/best.pt ...
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

# Esquema de keypoints (idéntico a court_keypoints.COURT_POINTS_ORDER/_METERS).
KP_ORDER = ["P0", "P1", "P2", "P3", "C_izq", "C_der"]
KP_METERS = {"P0": (0.0, 18.0), "P1": (9.0, 18.0), "P2": (9.0, 0.0),
             "P3": (0.0, 0.0), "C_izq": (0.0, 9.0), "C_der": (9.0, 9.0)}
# Al espejar horizontal: izquierda↔derecha (P0↔P1, P2↔P3, C_izq↔C_der).
FLIP_IDX = [1, 0, 3, 2, 5, 4]


def keypoints_from_corners(corners_true, court_size, side_view=False):
    """4 esquinas TL,TR,BR,BL (px) → 6 keypoints (px) en orden KP_ORDER.

    corners_true mapean a [[0,0],[cw,0],[cw,ch],[0,ch]] (convención del editor),
    o a la versión rotada 90° si side_view (cámara al costado) — IGUAL que
    calibrate_assisted.build_homography, para que los keypoints NO salgan
    transpuestos en los ejemplos laterales. Proyectamos los 6 puntos métricos
    por la homografía inversa a imagen.
    """
    cw, ch = court_size
    src = np.asarray(corners_true, np.float32).reshape(4, 2)
    if side_view:
        dst = np.float32([[0, 0], [0, ch], [cw, ch], [cw, 0]])   # rotado 90°
    else:
        dst = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    H = cv2.getPerspectiveTransform(src, dst)            # imagen → cancha(m)
    Hinv = np.linalg.inv(H)
    pts_m = np.float32([KP_METERS[n] for n in KP_ORDER]).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts_m, Hinv).reshape(-1, 2)   # imagen px


def yolo_pose_label(kpts, frame_hw, corners):
    """Línea de label YOLO-pose normalizada: clase + bbox + 6 kpts (x,y,vis)."""
    h, w = frame_hw
    cs = np.asarray(corners, np.float32).reshape(4, 2)
    x0, y0 = cs[:, 0].min(), cs[:, 1].min()
    x1, y1 = cs[:, 0].max(), cs[:, 1].max()
    cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
    bw, bh = (x1 - x0) / w, (y1 - y0) / h
    parts = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"]
    for (kx, ky) in kpts:
        parts.append(f"{kx / w:.6f} {ky / h:.6f} 2")     # vis=2 (visible)
    return " ".join(parts)


def build_dataset(labels_dir, out_dir, val_frac=0.2, max_oversample=5):
    labels = sorted(Path(labels_dir).glob("*.json"))
    if not labels:
        raise SystemExit(f"No hay ejemplos en {labels_dir}. Corregí alguna cal "
                         "con calibrate_assisted.py primero.")
    out = Path(out_dir)
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    for lp in labels:
        d = json.loads(lp.read_text())
        img_src = Path(labels_dir) / d["image"]
        if not img_src.exists():
            print(f"[train] falta la imagen de {lp.name} — salto")
            continue
        # peso por dificultad: SAM erró mucho → más copias (active learning)
        maxc = d.get("max_correction_px") or 0
        reps = 1 if maxc < 30 else min(max_oversample, 1 + int(maxc // 150))
        rows.append((d, img_src, reps))

    # split: los ejemplos van casi todos a train (pocos datos); val = ~20%.
    # YOLO necesita un set de val, así que con >=2 ejemplos reservamos al menos 1.
    n_val = max(1, int(round(len(rows) * val_frac))) if len(rows) >= 2 else 0
    n_made = {"train": 0, "val": 0}
    for i, (d, img_src, reps) in enumerate(rows):
        split = "val" if i < n_val else "train"
        kpts = keypoints_from_corners(d["corners_true"], d["court_size_m"],
                                      d.get("side_view", False))
        label_line = yolo_pose_label(kpts, d["frame_shape"], d["corners_true"])
        copies = 1 if split == "val" else reps
        for c in range(copies):
            stem = img_src.stem + (f"_{c}" if c else "")
            shutil.copy(img_src, out / f"images/{split}/{stem}.jpg")
            (out / f"labels/{split}/{stem}.txt").write_text(label_line + "\n")
            n_made[split] += 1

    data_yaml = out / "court_kp.yaml"
    data_yaml.write_text(
        f"path: {out.resolve()}\n"
        f"train: images/train\nval: images/val\n"
        f"kpt_shape: [6, 3]\nflip_idx: {FLIP_IDX}\n"
        f"names:\n  0: court\n")
    print(f"[train] dataset: {n_made['train']} train (con oversample) + "
          f"{n_made['val']} val · de {len(rows)} ejemplos reales")
    return data_yaml, len(rows)


def main():
    ap = argparse.ArgumentParser(
        description="Entrena el modelo de keypoints de cancha con tus correcciones.")
    ap.add_argument("--labels", default="data/court_labels",
                    help="carpeta de ejemplos etiquetados (de calibrate_assisted)")
    ap.add_argument("--dataset", default="data/court_kp_dataset",
                    help="dónde armar el dataset YOLO-pose")
    ap.add_argument("--base", default="yolo26n-pose.pt",
                    help="modelo pose base a afinar (yolo26n-pose / yolo11n-pose)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--build-only", action="store_true",
                    help="solo arma el dataset y NO entrena (para revisar)")
    a = ap.parse_args()

    data_yaml, n = build_dataset(a.labels, a.dataset)
    if a.build_only:
        print(f"[train] dataset listo en {data_yaml} (build-only). {n} ejemplos.")
        return
    if n < 5:
        print(f"[train] ⚠ solo {n} ejemplo(s). El modelo necesita MÁS correcciones "
              "para aprender bien (idealmente 20+). Entreno igual, pero no esperes "
              "milagros con tan pocos. Seguí corrigiendo cals para acumular.")

    from ultralytics import YOLO
    model = YOLO(a.base)
    model.train(data=str(data_yaml), epochs=a.epochs, imgsz=a.imgsz,
                device=a.device, project="runs", name="court_kp",
                exist_ok=True, patience=30)
    print("[train] ✓ Modelo entrenado en runs/court_kp/weights/best.pt")
    print("  Úsalo: python src/clara.py video.mp4 "
          "--court-model runs/court_kp/weights/best.pt ...")


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    main()
