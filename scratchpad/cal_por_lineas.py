"""Auto-calibración por LÍNEAS DE COLOR (candidato a Motor C de CLARA).

Receta validada con el scouting real del ISSSTE (2026-07-05): la cancha de
vóley está pintada en AMARILLO (las blancas son de basket). Se detectan las 4
líneas (banda cercana, banda lejana, ataque, red) con máscara HSV + HoughLinesP
+ fitLine por región, y las 4 esquinas salen como INTERSECCIONES ANALÍTICAS —
sin marcar a mano ni SAM. La línea de fondo suele quedar fuera del encuadre
(vista lateral desde gradas): se extrapola, igual que hacía MIRA.

La banda lejana se ocluye por gente: se ESCANEA el video buscando un frame
donde aparezca limpia (larga y horizontal).

Uso:
    python scratchpad/cal_por_lineas.py data/videos/X_sdr.mp4 --out out/scout_X \
        [--net-side right|left] [--qc-times 60,300,500]
Escribe out/scout_X/cal_lineas.json + cal_qc_lineas.jpg (+ QCs de deriva).
Salida por stdout: veredicto del gate + rutas. Revisar el QC SIEMPRE.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Máscaras en CASCADA: estricta primero (la duela cálida inunda con sat baja:
# 60k px/franja de puro piso), y se relaja por línea si el fit no sale — la
# banda lejana se deslava con la distancia (hue 15-17, val ~100) y la
# exposición varía entre videos. El control de calidad del fit (rms) evita
# que la laxa devuelva basura de duela.
NIVELES_HSV = {
    "estricta": ((18, 110, 110), (42, 255, 255)),
    "media": ((16, 70, 100), (42, 255, 255)),
    "laxa": ((15, 40, 100), (45, 255, 255)),
}


def mascara_amarilla(img, nivel="estricta"):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lo, hi = NIVELES_HSV[nivel]
    return cv2.inRange(hsv, lo, hi)


def buscar_frame_banda_lejana(video, y_zona=(560, 700), paso_s=20, verbose=True):
    """Escanea el video y devuelve (frame_idx, frame) donde la banda lejana
    (línea larga ~horizontal en la franja alta) se ve más larga/limpia."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mejor = (0, None, None, 660.0)  # largo, frame_idx, img, y de la línea
    for sec in range(20, max(int(total / fps) - 10, 21), paso_s):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ok, img = cap.read()
        if not ok:
            continue
        m = mascara_amarilla(img, "laxa")
        z = np.zeros_like(m)
        z[y_zona[0]:y_zona[1], 300:1850] = m[y_zona[0]:y_zona[1], 300:1850]
        ls = cv2.HoughLinesP(z, 1, np.pi / 360, 50, minLineLength=250,
                             maxLineGap=35)
        if ls is None:
            continue
        for l in ls[:, 0]:
            x1, y1, x2, y2 = l
            ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            largo = abs(int(x2) - int(x1))
            if ang < 3 and largo > mejor[0]:
                mejor = (largo, int(sec * fps), img.copy(),
                         float((y1 + y2) / 2.0))
    cap.release()
    if verbose and mejor[1] is not None:
        print(f"[cal-lineas] banda lejana más limpia en frame {mejor[1]} "
              f"(largo {mejor[0]}px, y~{mejor[3]:.0f})")
    return mejor[1], mejor[2], mejor[3]


def _fit(mask, region, abs_lo, abs_hi, min_len):
    """Ajusta UNA línea (cx,cy,vx,vy) a los segmentos Hough de una región.

    El filtro va por |ORIENTACIÓN| normalizada a [0,90]: un segmento Hough se
    reporta con sus extremos en cualquier orden, así que el ángulo con signo
    cambia según la dirección (+79 y -101 son la MISMA línea) — filtrar con
    signo aceptaba/rechazaba la misma línea al azar (bug visto en 115746:
    ataque chueco).
    """
    y0, y1, x0, x1 = region
    z = np.zeros_like(mask)
    z[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    ls = cv2.HoughLinesP(z, 1, np.pi / 720, 40, minLineLength=min_len,
                         maxLineGap=40)
    if ls is None:
        return None
    pts = []
    for l in ls[:, 0]:
        a, b, c, d = l
        ang = np.degrees(np.arctan2(d - b, c - a))
        if ang < -90:
            ang += 180.0
        elif ang > 90:
            ang -= 180.0
        if abs_lo <= abs(ang) <= abs_hi:
            pts += [(a, b), (c, d)]
    if len(pts) < 4:
        return None
    vx, vy, cx, cy = cv2.fitLine(np.float32(pts), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    # Control de calidad: rms de los puntos a la línea. Un fit de duela/ruido
    # dispersa los puntos (rms alto) — mejor None (y que la cascada relaje o
    # falle ruidoso) que una línea inventada que "pasa" el gate.
    p = np.float32(pts) - np.float32([cx, cy])
    dist = np.abs(p[:, 0] * vy - p[:, 1] * vx)
    # 12px: una línea pintada GRUESA cerca de cámara mide 15-20px de ancho y
    # sus dos bordes dan rms ~9 — legítima. La basura de duela dispersa mucho más.
    if float(np.sqrt(np.mean(dist ** 2))) > 12.0:
        return None
    return (float(cx), float(cy), float(vx), float(vy))


def _fit_cascada(img, niveles, region, abs_lo, abs_hi, min_len):
    """Prueba _fit con cada nivel de máscara hasta que uno dé línea de calidad."""
    for nivel in niveles:
        L = _fit(mascara_amarilla(img, nivel), region, abs_lo, abs_hi, min_len)
        if L is not None:
            return L
    return None


def _inter(L1, L2):
    x1, y1, u1, v1 = L1
    x2, y2, u2, v2 = L2
    t, _ = np.linalg.solve(np.array([[u1, -u2], [v1, -v2]]),
                           np.array([x2 - x1, y2 - y1]))
    return (x1 + t * u1, y1 + t * v1)


def detectar_lineas(img, net_side, y_lejana):
    """Devuelve dict de 4 líneas (alguna puede ser None si no se pudo).

    Máscara ESTRICTA para cercana/ataque/red (líneas cerca de cámara,
    saturadas) y LAXA para la banda lejana (deslavada por distancia), acotada
    a su franja. Ángulos por |orientación|: bandas ~horizontales (<=8°),
    ataque/red empinadas (40-89°), separadas por región en x.
    """
    h, w = img.shape[:2]
    yl = int(y_lejana)
    cerca = ("estricta", "media")
    lejos = ("media", "laxa")
    lineas = {
        "cercana": _fit_cascada(img, cerca, (930, h, 0, w), 0, 8, 180),
        "lejana": _fit_cascada(img, lejos, (yl - 25, yl + 25, 300, w - 60),
                               0, 3, 250),
    }
    if net_side == "right":
        lineas["ataque"] = _fit_cascada(img, cerca, (yl, 1070, 550, 1350),
                                        40, 88, 80)
        lineas["red"] = _fit_cascada(img, cerca, (yl, 1030, w - 150, w),
                                     55, 89, 60)
    else:
        lineas["ataque"] = _fit_cascada(img, cerca, (yl, 1070, 570, 1370),
                                        40, 88, 80)
        lineas["red"] = _fit_cascada(img, cerca, (yl, 1030, 0, 150),
                                     55, 89, 60)
    return lineas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--net-side", choices=["right", "left"], default="right")
    ap.add_argument("--qc-times", default="60,300,500",
                    help="segundos para QCs de deriva de cámara")
    a = ap.parse_args()

    from mira import build_calibration, court_lines
    import court_constants
    import device_utils
    device_utils.enable_utf8_stdout()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    fi, img, y_lejana = buscar_frame_banda_lejana(a.video)
    if img is None:
        sys.exit("[cal-lineas] ✗ no encontré la banda lejana en ningún frame")

    L = detectar_lineas(img, a.net_side, y_lejana)
    if L.get("red") is None and L.get("lejana") is not None:
        # Fallback para la RED (aprendido con ABA Tokio): la línea de red en
        # el piso suele NO detectarse (la cuerda tensora amarilla engaña al
        # detector, o la línea cae al borde del encuadre). El EXTREMO de la
        # banda lejana del lado de la red ES la esquina red-lejana (medida),
        # y de ahí se levanta la red con dirección casi vertical (validada
        # contra la cal confiable del 093011).
        m = mascara_amarilla(img, "laxa")
        yl = int(y_lejana)
        z = np.zeros_like(m)
        z[yl - 30:yl + 30, 300:1919] = m[yl - 30:yl + 30, 300:1919]
        ls = cv2.HoughLinesP(z, 1, np.pi / 360, 50, minLineLength=250,
                             maxLineGap=35)
        if ls is not None:
            ext, y_at = 0, float(yl)
            for l in ls[:, 0]:
                x1, y1, x2, y2 = l
                if abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) < 3:
                    xe = max(x1, x2) if a.net_side == "right" else min(x1, x2)
                    if (a.net_side == "right" and xe > ext) or \
                       (a.net_side == "left" and (ext == 0 or xe < ext)):
                        ext = xe
                        y_at = float(y2 if x2 == xe else y1)
            if ext:
                L["red"] = (float(ext), y_at,
                            0.09 if a.net_side == "right" else -0.09, 0.996)
                print(f"[cal-lineas] red por FALLBACK: esquina medida "
                      f"({ext},{y_at:.0f}) + dirección de referencia")
    faltan = [k for k, v in L.items() if v is None]
    if faltan:
        sys.exit(f"[cal-lineas] ✗ no pude ajustar: {faltan} — revisar regiones/HSV")

    P_ac = _inter(L["ataque"], L["cercana"])
    P_rc = _inter(L["red"], L["cercana"])
    P_al = _inter(L["ataque"], L["lejana"])
    P_rl = _inter(L["red"], L["lejana"])
    # ids según el lado de la red (catálogo lateral de mira.py)
    if a.net_side == "right":
        marks = [
            {"id": "ataque_cerca", "x": P_ac[0], "y": P_ac[1]},
            {"id": "cercana_der", "x": P_rc[0], "y": P_rc[1]},
            {"id": "ataque_lejos", "x": P_al[0], "y": P_al[1]},
            {"id": "lejana_der", "x": P_rl[0], "y": P_rl[1]},
        ]
    else:
        marks = [
            {"id": "ataque_cerca", "x": P_ac[0], "y": P_ac[1]},
            {"id": "cercana_izq", "x": P_rc[0], "y": P_rc[1]},
            {"id": "ataque_lejos", "x": P_al[0], "y": P_al[1]},
            {"id": "lejana_izq", "x": P_rl[0], "y": P_rl[1]},
        ]
    cal = build_calibration(marks, img.shape[:2], True,
                            Path(a.video).name, 40, a.net_side)
    umbral = court_constants.reproj_threshold_px(img.shape)
    ok, reason, met = court_constants.validate_geometry(
        cal, frame=img, max_reproj_px=umbral)
    print(f"[cal-lineas] gate: {'OK' if ok else 'RECHAZADA — ' + reason} | "
          f"interior={met.get('interior')} (bajo = normal con cancha parcial)")
    if not ok:
        sys.exit(2)
    (out / "cal_lineas.json").write_text(json.dumps(cal, indent=2))

    H = np.array(cal["homography_matrix"])
    Hinv = np.linalg.inv(H)

    def overlay(img2):
        v = img2.copy()
        for p, q in court_lines(True, 40, a.net_side):
            pa = cv2.perspectiveTransform(np.float32([[p]]), Hinv)[0][0]
            pb = cv2.perspectiveTransform(np.float32([[q]]), Hinv)[0][0]
            cv2.line(v, tuple(np.int32(pa)), tuple(np.int32(pb)), (216, 208, 95), 3)
        return v

    qc = overlay(img)
    for mk in marks:
        cv2.circle(qc, (int(mk["x"]), int(mk["y"])), 9, (108, 0, 240), -1)
    cv2.imwrite(str(out / "cal_qc_lineas.jpg"), qc)
    # QCs de deriva en otros momentos
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    for t in [int(x) for x in a.qc_times.split(",") if x.strip()]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok2, im2 = cap.read()
        if ok2:
            cv2.imwrite(str(out / f"qc_t{t:03d}.jpg"), overlay(im2))
    cap.release()
    print(f"[cal-lineas] ✓ {out/'cal_lineas.json'} + QCs — REVISAR VISUALMENTE")


if __name__ == "__main__":
    main()
