"""
Asistente interactivo de calibración para CLARA.

Uso:
    python setup_calibration.py video.mp4 --out my_calibration.json

Pide que hagas clic en las 4 esquinas de la cancha (o media cancha).
Convención: cercana_izq, cercana_der, lejana_der, lejana_izq.
"""
import cv2, numpy as np, json, argparse
from pathlib import Path

CORNER_NAMES = ["cercana_izq", "cercana_der", "lejana_der", "lejana_izq"]


def build_cal(points, video_path, frame_shape, half_court=False,
              net_side="far", ppm=40):
    """Construye el dict de cal.json desde las 4 esquinas clicadas.

    points: [cercana_izq, cercana_der, lejana_der, lejana_izq] en px de imagen
    (el orden de CORNER_NAMES). Usa la convención CANÓNICA de CLARA — la misma
    que court_segmentation/court_keypoints/calibrate_assisted: lejana → y=0,
    cercana → y=court_h, x crece de izquierda a derecha.

    (Bug histórico corregido: el dst viejo de cancha completa transponía la
    cancha — mapeaba la baseline de 9 m sobre el eje de 18 m — y el de media
    cancha invertía cercana/lejana respecto a su propio comentario, dejando
    net_y apuntando al borde equivocado.)
    """
    src = np.float32(points)
    court_w, court_h = (9, 9) if half_court else (9, 18)
    cw, ch = court_w * ppm, court_h * ppm
    # Mapeo canónico: cercana_izq→(0,ch), cercana_der→(cw,ch),
    # lejana_der→(cw,0), lejana_izq→(0,0). Vale igual para media cancha
    # (solo cambia ch).
    dst = np.float32([[0, ch], [cw, ch], [cw, 0], [0, 0]])
    H, _ = cv2.findHomography(src, dst)

    # Red: cancha completa al medio. Media cancha: en el borde que diga
    # net_side — far = lejana = y=0 bajo el mapeo canónico; near = cercana =
    # y=court_h.
    net_y = (court_h / 2.0 if not half_court
             else (0.0 if net_side == "far" else float(court_h)))
    return {
        "video_reference": Path(video_path).name,
        "frame_shape": list(frame_shape[:2]),
        "court_size_m": [court_w, court_h],
        "pixels_per_meter": ppm,
        "pixel_corners": src.astype(int).tolist(),
        "homography_matrix": H.tolist(),
        "half_court": half_court,
        "net_y": net_y,
    }


def calibrate(video_path, out_path, half_court=False, frame_idx=None,
              net_side="far", ppm=40):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx or total // 2)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"No pude leer frame de {video_path}")

    points = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            print(f"  {CORNER_NAMES[len(points)-1]}: ({x}, {y})")

    cv2.namedWindow("Calibracion CLARA")
    cv2.setMouseCallback("Calibracion CLARA", on_click)

    print(f"\nHaz clic en las 4 esquinas en orden:")
    for n in CORNER_NAMES:
        print(f"  - {n}")
    print("\nPresiona 'r' para reiniciar, 'q' para terminar.")

    while True:
        vis = frame.copy()
        for i, (x, y) in enumerate(points):
            cv2.circle(vis, (x, y), 6, (40, 40, 255), -1)
            cv2.putText(vis, CORNER_NAMES[i][:4], (x+8, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 255), 1)
        if len(points) > 1:
            for i in range(len(points)):
                cv2.line(vis, points[i], points[(i+1) % len(points)],
                        (0, 255, 255), 1)
        cv2.imshow("Calibracion CLARA", vis)
        k = cv2.waitKey(20) & 0xFF
        if k == ord('q') and len(points) == 4: break
        if k == ord('r'): points.clear(); print("[reiniciado]")
    cv2.destroyAllWindows()

    cal = build_cal(points, video_path, frame.shape, half_court, net_side, ppm)
    Path(out_path).write_text(json.dumps(cal, indent=2))
    print(f"\n[✓] Calibración guardada en {out_path}")

if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--out", required=True)
    p.add_argument("--half-court", action="store_true")
    p.add_argument("--net-side", choices=["far", "near"], default="far",
                   help="MEDIA cancha: extremo donde está la RED. far=lejana "
                        "(default), near=cercana a cámara.")
    p.add_argument("--frame", type=int, default=None)
    p.add_argument("--ppm", type=int, default=40,
                   help="pixels_per_meter del topdown (default 40). build_cal "
                        "ya lo soportaba; ahora el CLI lo expone.")
    a = p.parse_args()
    calibrate(a.video, a.out, a.half_court, a.frame, a.net_side, ppm=a.ppm)
