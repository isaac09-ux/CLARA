"""
tools/click_landmarks.py — Calibración ASISTIDA de CLARA (una vez por cámara fija).

Pensado para gimnasios MULTIUSO y cámaras de costado/oblicuas donde la auto-cal
falla y NO se ven las 4 esquinas. En vez de exigir esquinas, clicas CUALQUIER
subconjunto (>=4) de los landmarks métricamente conocidos de la cancha:

    esquinas (4) + postes de RED (2) + extremos de líneas de ATAQUE (4)

La RED es el rasgo más confiable (siempre visible, 9 m de ancho, postes en las
líneas laterales). Con 2 postes de red + 2 esquinas + ataque sobran puntos.

Emite un cal.json en la convención de PRODUCCIÓN de CLARA (lejana→y=0,
cercana→y=court_h; homografía imagen→metros·ppm) que clara.py consume directo, lo
valida con el gate geométrico (court_constants.validate_geometry) y lo cachea por
`--camera-id` para reusarlo sin re-clicar. Con --hfov además guarda la pose de
cámara (PnP) para habilitar el balón 3D métrico (ball_3d_monocular).

Uso (local, con ventana):
    python tools/click_landmarks.py "C:/.../video.mp4" --camera-id gym_A --time 95
    # luego:
    python src/clara.py "C:/.../video.mp4" --calibration calibration/gym_A.json --sides-in-frame 2

Controles en la ventana:
    click izq  = coloca el landmark actual
    n / click der = ese landmark NO se ve (saltar)
    u          = deshacer el último
    ENTER      = terminar (cuando hay >=4)
    q / ESC    = cancelar
"""
from __future__ import annotations
import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import court_constants as cc  # noqa: E402


def _landmarks_metric(court_w, court_h, net_y):
    """Landmarks en METROS, convención de PRODUCCIÓN (lejana→y=0, cercana→y=court_h).
    Solo se ofrecen los que existen para el tamaño/red dados (en media cancha hay
    1 línea de ataque, no 2)."""
    a_far = net_y - cc.ATTACK_OFFSET    # ataque del lado lejano (hacia y=0)
    a_near = net_y + cc.ATTACK_OFFSET   # ataque del lado cercano (hacia y=court_h)
    cand = [
        ("esquina LEJANA-IZQUIERDA",  (0.0, 0.0)),
        ("esquina LEJANA-DERECHA",    (court_w, 0.0)),
        ("esquina CERCANA-DERECHA",   (court_w, court_h)),
        ("esquina CERCANA-IZQUIERDA", (0.0, court_h)),
        ("POSTE de red IZQUIERDO",    (0.0, net_y)),
        ("POSTE de red DERECHO",      (court_w, net_y)),
        ("ATAQUE lejano - IZQUIERDA", (0.0, a_far)),
        ("ATAQUE lejano - DERECHA",   (court_w, a_far)),
        ("ATAQUE cercano - IZQUIERDA", (0.0, a_near)),
        ("ATAQUE cercano - DERECHA",  (court_w, a_near)),
    ]
    return [(name, xy) for name, xy in cand if 0.0 <= xy[1] <= court_h]


def _draw_overlay(frame, H, ppm, court_w, court_h, net_y):
    """Dibuja la cancha recuperada (contorno + red + ataque) proyectando los
    metros canónicos a imagen vía inv(H). Para confirmar a ojo antes de guardar."""
    Hinv = np.linalg.inv(np.array(H, float)).astype(np.float32)

    def to_img(mx, my):
        p = cv2.perspectiveTransform(
            np.array([[[mx * ppm, my * ppm]]], np.float32), Hinv)[0][0]
        return (int(round(p[0])), int(round(p[1])))

    out = frame.copy()
    poly = [to_img(0, 0), to_img(court_w, 0), to_img(court_w, court_h), to_img(0, court_h)]
    cv2.polylines(out, [np.array(poly, np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.line(out, to_img(0, net_y), to_img(court_w, net_y), (0, 160, 255), 2, cv2.LINE_AA)
    for ay in (net_y - cc.ATTACK_OFFSET, net_y + cc.ATTACK_OFFSET):
        if 0 < ay < court_h:
            cv2.line(out, to_img(0, ay), to_img(court_w, ay), (0, 255, 255), 1, cv2.LINE_AA)
    return out


def _confirm_overlay(frame, cal, ppm, court_w, court_h, net_y):
    """Muestra el overlay; ENTER = guardar, otra tecla = descartar. True si confirma."""
    ov = _draw_overlay(frame, cal["homography_matrix"], ppm, court_w, court_h, net_y)
    sc = min(1.0, 1280.0 / ov.shape[1])
    disp = cv2.resize(ov, None, fx=sc, fy=sc) if sc < 1.0 else ov
    cv2.rectangle(disp, (0, 0), (disp.shape[1], 26), (20, 20, 20), -1)
    cv2.putText(disp, "Verde=cancha recuperada. ENTER=GUARDAR si pega; otra tecla=descartar",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.imshow("CLARA - confirmar calibracion", disp)
    k = cv2.waitKey(0) & 0xFF
    cv2.destroyAllWindows()
    return k in (13, 10)


def _grab_frame(video, time_s=None, frame_idx=None):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"No pude abrir el video: {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if frame_idx is None:
        frame_idx = int((time_s or 0) * fps) if time_s is not None else total // 2
    frame_idx = max(0, min(frame_idx, max(total - 1, 0)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"No pude leer el frame {frame_idx}")
    return frame


def _click_loop(frame, landmarks):
    """Ventana interactiva. Devuelve {name: (px,py)} de los que el usuario clicó."""
    Hf, W = frame.shape[:2]
    scale = min(1.0, 1280.0 / W)
    disp0 = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame.copy()
    clicked: dict[str, tuple] = {}
    idx = [0]
    state = {"done": False, "cancel": False}

    def redraw():
        d = disp0.copy()
        for nm, (px, py) in clicked.items():
            cv2.circle(d, (int(px * scale), int(py * scale)), 5, (60, 220, 60), -1)
            cv2.putText(d, nm.split()[0], (int(px * scale) + 6, int(py * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 220, 60), 1, cv2.LINE_AA)
        cur = landmarks[idx[0]][0] if idx[0] < len(landmarks) else "(todos)"
        bar = f"[{len(clicked)} puestos] Clic: {cur}"
        cv2.rectangle(d, (0, 0), (d.shape[1], 26), (20, 20, 20), -1)
        cv2.putText(d, bar, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(d, "izq=poner  n/der=saltar  u=deshacer  ENTER=fin  q=cancelar",
                    (8, d.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (180, 180, 180), 1, cv2.LINE_AA)
        cv2.imshow("CLARA - calibracion asistida", d)

    def _advance():
        while idx[0] < len(landmarks) and landmarks[idx[0]][0] in clicked:
            idx[0] += 1

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and idx[0] < len(landmarks):
            clicked[landmarks[idx[0]][0]] = (x / scale, y / scale)
            idx[0] += 1
            _advance()
            redraw()
        elif event == cv2.EVENT_RBUTTONDOWN:      # saltar (no visible)
            idx[0] += 1
            _advance()
            redraw()

    cv2.namedWindow("CLARA - calibracion asistida", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("CLARA - calibracion asistida", on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 10):            # ENTER
            break
        if k in (ord("q"), 27):      # q / ESC
            state["cancel"] = True
            break
        if k == ord("n"):
            idx[0] += 1; _advance(); redraw()
        if k == ord("u") and clicked:
            last = list(clicked)[-1]
            del clicked[last]
            idx[0] = min(i for i, (nm, _) in enumerate(landmarks) if nm == last)
            redraw()
    cv2.destroyAllWindows()
    if state["cancel"]:
        raise SystemExit("Cancelado.")
    return clicked


def build_cal(clicked_named, frame_shape, court_w, court_h, net_y, half_court,
              ppm, lm_metric, video_ref, camera_id, hfov_deg=None):
    """Homografía CLARA (imagen→metros·ppm) desde landmarks clicados (>=4).
    Opcional: pose de cámara (PnP) si se da hfov."""
    names = list(clicked_named)
    img_pts = np.array([clicked_named[n] for n in names], np.float32)
    metric = dict(lm_metric)
    court_pts = np.array([metric[n] for n in names], np.float32)
    if len(img_pts) < 4:
        raise SystemExit(f"Solo {len(img_pts)} landmarks (<4). No alcanza.")

    dst = (court_pts * ppm).astype(np.float32)         # topdown px = metros·ppm
    H, _ = cv2.findHomography(img_pts, dst, 0)          # mínimos cuadrados (exacto con 4)
    if H is None or not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-9:
        raise SystemExit("Homografía inválida (puntos casi colineales). Reintenta.")
    # Residual de los clics (px imagen): proyecta los landmarks métricos por H^-1
    # y compara con lo clicado. Alto = clics inconsistentes (mal ubicados).
    proj = cv2.perspectiveTransform(dst.reshape(-1, 1, 2),
                                    np.linalg.inv(H)).reshape(-1, 2)
    resid = np.linalg.norm(proj - img_pts, axis=1)
    click_rmse = float(np.sqrt(np.mean(resid ** 2)))
    per_point = {names[i]: round(float(resid[i]), 1) for i in range(len(names))}

    Hf, W = frame_shape[:2]
    # pixel_corners solo si se clicaron las 4 esquinas (activa el filtro de balón)
    corner_names = ["esquina LEJANA-IZQUIERDA", "esquina LEJANA-DERECHA",
                    "esquina CERCANA-DERECHA", "esquina CERCANA-IZQUIERDA"]
    pixel_corners = None
    if all(n in clicked_named for n in corner_names):
        pixel_corners = [[int(round(clicked_named[n][0])),
                          int(round(clicked_named[n][1]))] for n in corner_names]

    cal = {
        "_comment": f"Calibracion asistida (tools/click_landmarks.py) — camara {camera_id}",
        "video_reference": video_ref,
        "frame_shape": [Hf, W],
        "court_size_m": [court_w, court_h],
        "pixels_per_meter": ppm,
        "homography_matrix": H.tolist(),
        "half_court": half_court,
        "net_y": net_y,
        "court_horizon_y": None,
        "max_person_height_ratio": 0.55,
        "max_person_width_ratio": 0.40,
        "camera_id": camera_id,
        "auto_calibration": {
            "method": "assisted_clicks",
            "landmarks_used": names,
            "n_landmarks": len(names),
            "click_reprojection_error_px": round(click_rmse, 2),
            "per_point_px": per_point,
        },
    }
    if pixel_corners is not None:
        cal["pixel_corners"] = pixel_corners

    # Pose de cámara (PnP) para el balón 3D métrico, si se da el FOV.
    if hfov_deg:
        import court_geometric_calibration as gc
        K = gc.approx_intrinsics_from_fov((W, Hf), hfov_deg)
        obj = np.hstack([court_pts, np.zeros((len(court_pts), 1), np.float32)]).astype(np.float32)
        flag = cv2.SOLVEPNP_IPPE if len(obj) >= 4 else cv2.SOLVEPNP_ITERATIVE
        ok, rvec, tvec = cv2.solvePnP(obj, img_pts, K, None, flags=flag)
        if ok:
            R, _ = cv2.Rodrigues(rvec)
            cam_h = float((-R.T @ tvec).ravel()[2])
            cal["camera_pose"] = {
                "intrinsics": K.tolist(), "rvec": rvec.ravel().tolist(),
                "tvec": tvec.ravel().tolist(), "hfov_deg": hfov_deg,
                "camera_height_m": round(cam_h, 2),
            }
    return cal


def main():
    ap = argparse.ArgumentParser(description="Calibración asistida de CLARA (clics).")
    ap.add_argument("video")
    ap.add_argument("--camera-id", required=True, help="id de la cámara fija (para cachear)")
    ap.add_argument("--out", default=None, help="cal.json (default calibration/<camera-id>.json)")
    ap.add_argument("--time", type=float, default=None, help="segundo del frame a usar")
    ap.add_argument("--frame-idx", type=int, default=None)
    ap.add_argument("--ppm", type=int, default=40)
    ap.add_argument("--court-size", choices=["full", "half"], default="full")
    ap.add_argument("--net-side", choices=["far", "near", "center"], default="center",
                    help="dónde está la red: center (cancha completa), far (y=0) o near (y=court_h) en media")
    ap.add_argument("--hfov", type=float, default=None,
                    help="FOV horizontal aprox (grados) para guardar pose de cámara (balón 3D). Ej: 67")
    a = ap.parse_args()

    court_w = cc.COURT_W
    court_h = cc.HALF_COURT_L if a.court_size == "half" else cc.FULL_COURT_L
    half_court = a.court_size == "half"
    if a.net_side == "center":
        net_y = court_h / 2.0
    else:
        net_y = 0.0 if a.net_side == "far" else float(court_h)

    frame = _grab_frame(a.video, a.time, a.frame_idx)
    lm = _landmarks_metric(court_w, court_h, net_y)
    print(f"[click] Clic los landmarks visibles (>=4). Cancha {court_w}x{court_h}m, "
          f"red en y={net_y:.0f}.")
    clicked = _click_loop(frame, lm)
    if len(clicked) < 4:
        raise SystemExit(f"Solo {len(clicked)} landmarks. Necesito >=4.")

    cal = build_cal(clicked, frame.shape, court_w, court_h, net_y, half_court,
                    a.ppm, lm, Path(a.video).name, a.camera_id, hfov_deg=a.hfov)

    # Gate de CONSISTENCIA de clics: si los puntos no forman una cancha coherente
    # (reproyección alta), casi siempre es un punto mal etiquetado (izq/der o
    # lejano/cercano confundidos en vista de costado). No guardar basura.
    ac = cal["auto_calibration"]
    rmse = ac["click_reprojection_error_px"]
    thr = max(15.0, cc.reproj_threshold_px(frame.shape))
    if rmse > thr:
        print(f"\n✗ CLICS INCONSISTENTES: reproyección {rmse}px > {thr:.0f}px.")
        print("  Los puntos no forman una cancha coherente — probablemente "
              "confundiste izquierda/derecha o lejano/cercano.")
        print("  Residual por punto (el más alto es el sospechoso):")
        for n, r in sorted(ac["per_point_px"].items(), key=lambda kv: -kv[1]):
            print(f"      {r:7.1f}px   {n}")
        print("\n  NO guardé la cal. Reintenta: clic los 2 POSTES DE RED (lo más "
              "fácil de ubicar) + 2 esquinas + ataque, cuidando izq/der.")
        raise SystemExit(1)

    ok, reason, m = cc.validate_geometry(cal, frame=frame,
                                         max_reproj_px=cc.reproj_threshold_px(frame.shape))
    print(f"[gate] ok={ok} reason='{reason}' reproj={m.get('reprojection_error_px')}px "
          f"interior={m.get('interior')}")
    if not ok:
        print("⚠ La cal NO pasó el gate geométrico — revisa los clics (¿bien ubicados?).")

    # Confirmación VISUAL: el contorno verde debe caer sobre la cancha real.
    if not _confirm_overlay(frame, cal, a.ppm, court_w, court_h, net_y):
        print("✗ Descartada (el contorno no caía sobre la cancha real). Reintenta.")
        raise SystemExit(1)

    out = a.out or f"calibration/{a.camera_id}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(cal, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] cal guardada en {out}  ({len(clicked)} landmarks)")
    if "camera_pose" in cal:
        print(f"[pose] cámara a {cal['camera_pose']['camera_height_m']} m "
              "(verifica plausibilidad para el balón 3D).")
    print(f"\nÚsala:\n  python src/clara.py \"{a.video}\" --calibration {out} "
          f"--sides-in-frame 2")


if __name__ == "__main__":
    main()
