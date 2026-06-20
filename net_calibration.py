#!/usr/bin/env python3
"""
net_calibration.py - Solver de calibracion VERSATIL (PASO 4 del pipeline).

De keypoints de red (+ verticales de pose opcionales) -> homografia imagen->piso
metrico (top-down), acumulada sobre el clip, pesada por covarianza, con confianza.

Filosofia (ancla: equipo + personas, escala declarada por sesion):
  - Motor A (homografia directa): si hay >=4 puntos de PISO no colineales
    (esquinas de cancha que SI existen en algunos gyms, si las etiquetas) -> los usa.
    Es lo mas robusto. No requiere lineas; las aprovecha si estan.
  - Motor B (metrologia por puntos de fuga): si solo tienes la red, reconstruye el
    piso con los cables (fuga horizontal) + verticales de antenas/postes/jugadoras
    (fuga vertical) + una longitud conocida de la plantilla (ancho de cancha).
  - El solver intenta A; si no alcanza, cae a B. Devuelve metodo + confianza.

La PLANTILLA de cancha por sesion (full / mini / custom) fija escala y boundary.
Cambiar de categoria (incl. una de 50) = elegir plantilla, no tocar codigo.

Entrada esperada (lo que escupe el PASO 3 de inferencia), por frame:
    {
      "net_top_left":    {"xy": [x, y], "v": 2, "cov": [[a,b],[b,c]]},
      "antenna_left_top":{"xy": [x, y], "v": 1, "cov": [[...]]},
      ...
    }
Verticales de pose opcionales por frame: lista de (cabeza_xy, tobillo_xy).

NOTA: el Motor B (metrologia) se valida aqui con camara/cancha SINTETICAS, no con
footage real. La robustez final es empirica; por eso todo sale con confianza.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


# ===========================================================================
# PLANTILLAS DE CANCHA (3D metrico, origen en el centro; x = a lo largo de la
# red/ancho, y = profundidad de cancha, z = altura). Editable / por sesion.
# Solo se necesitan las posiciones de los landmarks que tu esquema detecta.
# ===========================================================================
def build_template(width=9.0, length=18.0, net_height=2.24,
                   post_offset=1.0, antenna_over=0.8, net_band=1.0,
                   include_floor_corners=False):
    """
    Devuelve dict landmark_name -> (X, Y, Z) en metros.
    - antenna feet / net ends en los costados (X = +-width/2), en el plano de la red (Y=0).
    - net top/bottom a la altura de la red.
    - post feet en el PISO, un poco afuera de la banda (X = +-(width/2 + post_offset)).
    - corners de piso OPCIONALES (linea de ataque y fondo) si los etiquetas:
      disparan el Motor A y mejoran muchisimo la robustez.
    """
    hw = width / 2.0
    z_top = net_height
    z_bot = net_height - net_band
    z_ant = net_height + antenna_over
    t = {
        "net_top_left":      (-hw, 0.0, z_top),
        "net_top_right":     (+hw, 0.0, z_top),
        "net_bottom_left":   (-hw, 0.0, z_bot),
        "net_bottom_right":  (+hw, 0.0, z_bot),
        "antenna_left_top":  (-hw, 0.0, z_ant),
        "antenna_right_top": (+hw, 0.0, z_ant),
        "antenna_left_bottom":  (-hw, 0.0, z_bot),
        "antenna_right_bottom": (+hw, 0.0, z_bot),
        "post_left_base":    (-(hw + post_offset), 0.0, 0.0),   # PISO (pero colineal en Y=0)
        "post_right_base":   (+(hw + post_offset), 0.0, 0.0),   # PISO
    }
    if include_floor_corners:
        attack = 3.0
        half_len = length / 2.0
        t.update({
            "atk_left_front":  (-hw, +attack, 0.0),
            "atk_right_front": (+hw, +attack, 0.0),
            "atk_left_back":   (-hw, -attack, 0.0),
            "atk_right_back":  (+hw, -attack, 0.0),
            "base_left_front": (-hw, +half_len, 0.0),
            "base_right_front":(+hw, +half_len, 0.0),
            "base_left_back":  (-hw, -half_len, 0.0),
            "base_right_back": (+hw, -half_len, 0.0),
        })
    return t


TEMPLATES = {
    "full_w": dict(width=9.0, length=18.0, net_height=2.24),   # cancha completa, red femenil
    "full_m": dict(width=9.0, length=18.0, net_height=2.43),   # cancha completa, red varonil
    "mini":   dict(width=4.5, length=6.0,  net_height=2.10),   # minivoley (ajusta a tu reglamento)
}


# ===========================================================================
# Helpers geometricos
# ===========================================================================
def _h(p):  # a homogeneo
    return np.array([p[0], p[1], 1.0])


def line_through(p1, p2):
    return np.cross(_h(p1), _h(p2))


def intersect(l1, l2):
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-9:
        return None  # paralelas en la imagen (fuga al infinito)
    return p[:2] / p[2]


def fit_line_tls(points, weights=None):
    """Recta por minimos cuadrados totales (homogenea l=[a,b,c], a^2+b^2=1)."""
    pts = np.asarray(points, float)
    w = np.ones(len(pts)) if weights is None else np.asarray(weights, float)
    c = np.average(pts, axis=0, weights=w)
    d = pts - c
    cov = (d * w[:, None]).T @ d
    _, _, vt = np.linalg.svd(cov)
    n = vt[-1]                      # normal (a, b)
    return np.array([n[0], n[1], -(n @ c)])


def intersect_lines_lsq(lines):
    """Punto que mejor intersecta varias rectas (para fugas robustas)."""
    A = np.array([[l[0], l[1]] for l in lines])
    b = np.array([-l[2] for l in lines])
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    return p


def cov_weight(cov, floor=1.0):
    """Peso ~ 1/traza(cov). cov None -> 1."""
    if cov is None:
        return 1.0
    tr = float(np.trace(np.asarray(cov, float)))
    return 1.0 / max(tr, floor)


# ===========================================================================
# Acumulacion sobre el clip
# ===========================================================================
def pool_landmarks(frames, template):
    """
    Junta detecciones de todos los frames -> por landmark, mediana robusta de xy +
    peso por covarianza. Solo landmarks presentes en la plantilla y con v>0.
    Devuelve: {name: {"xy": (x,y), "w": float, "world": (X,Y,Z)}}
    """
    acc = {}
    for fr in frames:
        for name, d in fr.items():
            if name not in template:
                continue
            if d.get("v", 0) <= 0:
                continue
            acc.setdefault(name, {"xy": [], "w": []})
            acc[name]["xy"].append(d["xy"])
            acc[name]["w"].append(cov_weight(d.get("cov")))
    out = {}
    for name, v in acc.items():
        xy = np.asarray(v["xy"], float)
        w = np.asarray(v["w"], float)
        med = np.median(xy, axis=0)               # robusto a frames malos
        out[name] = {"xy": (float(med[0]), float(med[1])),
                     "w": float(np.sum(w)), "world": template[name]}
    return out


def collect_vertical_lines(pooled, pose_verticals=None):
    """Rectas verticales en imagen: por costado, los landmarks que comparten (X,Y)
    y difieren en Z; mas verticales de pose (cabeza-tobillo)."""
    groups = {}
    for name, v in pooled.items():
        X, Y, Z = v["world"]
        key = (round(X, 3), round(Y, 3))
        groups.setdefault(key, []).append(v["xy"])
    lines, wsum = [], []
    for key, pts in groups.items():
        if len(pts) >= 2:
            lines.append(fit_line_tls(pts))
            wsum.append(len(pts))
    if pose_verticals:
        for head, ankle in pose_verticals:
            lines.append(line_through(head, ankle))
            wsum.append(1)
    return lines


def collect_cable_lines(pooled):
    """Rectas horizontales de los cables (top y bottom) -> fuga horizontal."""
    lines = []
    for a, b in [("net_top_left", "net_top_right"),
                 ("net_bottom_left", "net_bottom_right"),
                 ("antenna_left_bottom", "antenna_right_bottom")]:
        if a in pooled and b in pooled:
            lines.append(line_through(pooled[a]["xy"], pooled[b]["xy"]))
    return lines


# ===========================================================================
# MOTOR A - homografia directa desde puntos de PISO (no colineales)
# ===========================================================================
def engine_floor_homography(pooled, min_points=4, spread_min=0.15):
    floor = {n: v for n, v in pooled.items() if abs(v["world"][2]) < 1e-6}
    if len(floor) < min_points:
        return None
    img = np.array([v["xy"] for v in floor.values()], float)
    wld = np.array([[v["world"][0], v["world"][1]] for v in floor.values()], float)
    w = np.array([v["w"] for v in floor.values()], float)

    # colinealidad: PCA sobre (X,Y) del mundo
    d = wld - wld.mean(0)
    s = np.linalg.svd(d, compute_uv=False)
    if s[-1] / (s[0] + 1e-9) < spread_min:
        return None  # puntos casi colineales -> A no aplica, usar B

    H, mask = cv2.findHomography(img, wld, cv2.RANSAC, ransacReprojThreshold=0.25)
    if H is None:
        return None
    inl = int(mask.sum())
    # error de reproyeccion medio (px en mundo->img seria ideal; aqui mundo en m)
    proj = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.mean(np.linalg.norm(proj - wld, axis=1)))
    conf = max(0.0, min(1.0, (inl / max(len(img), 1)) * (1.0 - min(err / 0.5, 1.0))))
    return {"H": H, "method": "A_floor_homography",
            "confidence": round(0.5 + 0.5 * conf, 3),  # A arranca alto
            "inliers": inl, "n_points": len(img), "reproj_err_m": round(err, 4)}


# ===========================================================================
# MOTOR B - metrologia por puntos de fuga (cuando solo hay red)
# ===========================================================================
def _best_chirality(K, vx, vz, pooled):
    """Prueba signos de los ejes; elige el que da profundidades positivas y det +1."""
    Kinv = np.linalg.inv(K)
    dx = Kinv @ _h(vx); dx /= np.linalg.norm(dx)
    dz = Kinv @ _h(vz); dz /= np.linalg.norm(dz)
    names = list(pooled.keys())
    Xw = np.array([pooled[n]["world"] for n in names], float)
    xi = np.array([pooled[n]["xy"] for n in names], float)
    wi = np.array([pooled[n]["w"] for n in names], float)

    best = None
    for sx in (1, -1):
        for sz in (1, -1):
            r1 = sx * dx
            r3 = sz * dz
            r2 = np.cross(r3, r1)
            if np.linalg.norm(r2) < 1e-6:
                continue
            r2 /= np.linalg.norm(r2)
            R = np.column_stack([r1, r2, r3])
            if np.linalg.det(R) < 0:
                r2 = -r2
                R = np.column_stack([r1, r2, r3])
            # resolver m = K t por minimos cuadrados (cross(xi, KR Xw + m) = 0)
            rows, rhs = [], []
            for X, x, w in zip(Xw, xi, wi):
                c = K @ (R @ X)                      # KR Xw
                xh = _h(x)
                xpx = np.array([[0, -xh[2], xh[1]],
                                [xh[2], 0, -xh[0]],
                                [-xh[1], xh[0], 0]])
                for r in range(2):                   # 2 ecuaciones independientes
                    rows.append(np.sqrt(w) * xpx[r])
                    rhs.append(-np.sqrt(w) * (xpx[r] @ c))
            m, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
            t = Kinv @ m
            Xc = (R @ Xw.T).T + t                     # puntos en camara
            depths = Xc[:, 2]
            pos = float(np.mean(depths > 0))
            # error de reproyeccion de los landmarks (lo que DESAMBIGUA el signo)
            with np.errstate(divide="ignore", invalid="ignore"):
                proj = (K @ Xc.T).T
                proj = proj[:, :2] / proj[:, 2:3]
            reproj = float(np.nanmean(np.linalg.norm(proj - xi, axis=1)))
            # valido si la mayoria de profundidades son positivas; elige min reproj
            score = (pos > 0.6, -reproj)
            if best is None or score > best[0]:
                a1 = K @ R[:, 0]
                a2 = K @ R[:, 1]
                H = np.column_stack([a1, a2, m])     # imagen <- piso (X,Y,1)
                best = (score, H, R, t, pos, reproj)
    return best


def engine_vanishing_metrology(pooled, image_size, pose_verticals=None):
    cables = collect_cable_lines(pooled)
    verts = collect_vertical_lines(pooled, pose_verticals)
    if len(cables) < 2 or len(verts) < 2:
        return None  # faltan fugas

    vx = intersect_lines_lsq(cables)
    vz = intersect_lines_lsq(verts)
    w, h = image_size
    p0 = np.array([w / 2.0, h / 2.0])

    # focal desde ortogonalidad vx _|_ vz (pp en el centro, pixeles cuadrados)
    val = -np.dot(vx - p0, vz - p0)
    if val <= 1e-6:
        return None  # fugas degeneradas (mismo lado) -> sin focal valida
    f = float(np.sqrt(val))
    K = np.array([[f, 0, p0[0]], [0, f, p0[1]], [0, 0, 1.0]])

    best = _best_chirality(K, vx, vz, pooled)
    if best is None:
        return None
    score, H, R, t, pos_frac, reproj = best
    if reproj > 8.0:                                  # px: reconstruccion incoherente
        return None

    # H imagen<-piso; invertir a imagen->piso (lo que consume CLARA)
    Hi = np.linalg.inv(H)
    Hi /= Hi[2, 2]
    # condicionamiento: si vx esta lejisimos (cables casi paralelos), la
    # profundidad es degenerada (camara de frente) -> baja la confianza.
    diag = float(np.hypot(w, h))
    vx_far = float(np.linalg.norm(vx - p0) / diag)
    cond = float(np.clip(8.0 / max(vx_far, 1e-6), 0.0, 1.0))
    # confianza: B arranca medio; sube con profundidades validas, baja con reproj
    # y con mala geometria (cond).
    conf = (0.25 + 0.25 * float(pos_frac) - min(reproj / 20.0, 0.2)) * (0.4 + 0.6 * cond)
    return {"H": Hi, "method": "B_vanishing_metrology",
            "confidence": round(max(0.05, conf), 3), "focal_px": round(f, 1),
            "vx": [round(float(vx[0]), 1), round(float(vx[1]), 1)],
            "vz": [round(float(vz[0]), 1), round(float(vz[1]), 1)],
            "reproj_px": round(reproj, 2), "vx_far_diag": round(vx_far, 1),
            "conditioning": round(cond, 3),
            "depth_pos_frac": round(float(pos_frac), 3),
            "n_landmarks": len(pooled)}


# ===========================================================================
# SOLVER (intenta A, cae a B)
# ===========================================================================
def calibrate(frames, template, image_size, pose_verticals=None):
    pooled = pool_landmarks(frames, template)
    if len(pooled) < 4:
        return {"ok": False, "reason": "muy pocos landmarks detectados", "n": len(pooled)}

    res = engine_floor_homography(pooled)
    if res is None:
        res = engine_vanishing_metrology(pooled, image_size, pose_verticals)
    if res is None:
        return {"ok": False, "reason": "ni A ni B alcanzaron (faltan puntos de piso y/o fugas)",
                "n_landmarks": len(pooled)}

    res["ok"] = True
    res["n_landmarks"] = len(pooled)
    res["H"] = res["H"].tolist() if isinstance(res["H"], np.ndarray) else res["H"]
    return res


def warp_to_topdown(image, H_img_to_floor, template, px_per_m=40, margin_m=1.0):
    """Rectifica la imagen a vista cenital metrica. H mapea imagen->piso (metros)."""
    xs = [v[0] for v in template.values()]
    ys = [v[1] for v in template.values()]
    x0, x1 = min(xs) - margin_m, max(xs) + margin_m
    y0, y1 = min(ys) - margin_m, max(ys) + margin_m
    W = int((x1 - x0) * px_per_m)
    Hh = int((y1 - y0) * px_per_m)
    S = np.array([[px_per_m, 0, -x0 * px_per_m],
                  [0, -px_per_m, y1 * px_per_m],   # y hacia arriba
                  [0, 0, 1.0]])
    M = S @ np.asarray(H_img_to_floor, float)
    return cv2.warpPerspective(image, M, (W, Hh))


# ===========================================================================
# main + autotest sintetico
# ===========================================================================
def _synthetic_camera(template, f=1100, img=(1280, 720), elev=4.0, dist=9.0, side=2.0):
    """Camara virtual mirando al centro; devuelve detecciones por landmark."""
    w, h = img
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    cam = np.array([side, -dist, elev])             # detras y arriba
    fwd = -cam / np.linalg.norm(cam)
    up0 = np.array([0, 0, 1.0])
    right = np.cross(fwd, up0); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R = np.vstack([right, -up, fwd])                # world->cam
    t = -R @ cam
    rvec, _ = cv2.Rodrigues(R)
    names = list(template.keys())
    Xw = np.array([template[n] for n in names], float)
    pts, _ = cv2.projectPoints(Xw, rvec, t, K, None)
    pts = pts.reshape(-1, 2)
    frame = {}
    rng = np.random.default_rng(0)
    for n, p in zip(names, pts):
        noisy = p + rng.normal(0, 0.4, 2)           # ruido sub-pixel
        frame[n] = {"xy": [float(noisy[0]), float(noisy[1])], "v": 2,
                    "cov": [[1.0, 0.0], [0.0, 1.0]]}
    return frame, K, R, t


def _autotest():
    print("=== AUTOTEST SINTETICO ===")
    test_floor = {"c1": (-4.5, 3.0, 0.0), "c2": (4.5, 3.0, 0.0),
                  "c3": (-4.5, -3.0, 0.0), "c4": (0.0, 6.0, 0.0), "c5": (2.0, -6.0, 0.0)}
    Xt = np.array(list(test_floor.values()), float)

    def floor_err(H, K, R, t):
        rvec, _ = cv2.Rodrigues(R)
        proj, _ = cv2.projectPoints(Xt, rvec, t, K, None)
        proj = proj.reshape(-1, 2)
        rec = cv2.perspectiveTransform(proj.reshape(-1, 1, 2), np.array(H)).reshape(-1, 2)
        return np.linalg.norm(rec - Xt[:, :2], axis=1)

    # --- Motor B a varios angulos. Contrato: si confianza alta -> error chico;
    #     geometria degenerada (camara de frente) -> debe salir con BAJA confianza. ---
    tpl_net = build_template(include_floor_corners=False)
    cams = [(1100, 4, 9, 2), (1300, 6, 8, 4), (1000, 2.5, 10, -3),
            (1200, 5, 7, 6), (900, 3, 11, 0)]  # el ultimo es degenerado (de frente)
    print("Motor B (solo red) a varios angulos:")
    for f, elev, dist, side in cams:
        frame, K, R, t = _synthetic_camera(tpl_net, f=f, elev=elev, dist=dist, side=side)
        res = calibrate([frame] * 4, tpl_net, (1280, 720))
        assert res["ok"], res
        err = floor_err(res["H"], K, R, t)
        flag = "ok" if res["confidence"] >= 0.35 else "BAJA-CONF (flagueada)"
        print(f"  side={side:+d}: {res['method'][0]} conf={res['confidence']:.2f} "
              f"cond={res.get('conditioning')} reproj={res.get('reproj_px')}px "
              f"piso max={err.max():.2f}m  [{flag}]")
        # contrato: confianza alta => piso preciso
        if res["confidence"] >= 0.35:
            assert err.max() < 0.6, f"alta conf pero error {err.max():.2f}m: {res}"
    print("  Contrato cumplido: alta confianza => piso preciso; degenerado => flagueado. OK")

    # --- Motor A: con corners de piso etiquetados, debe elegirse y clavar ---
    tpl_full = build_template(include_floor_corners=True)
    frame2, K2, R2, t2 = _synthetic_camera(tpl_full)
    resA = calibrate([frame2] * 5, tpl_full, (1280, 720))
    assert resA["ok"] and resA["method"].startswith("A"), resA
    errA = floor_err(resA["H"], K2, R2, t2)
    print(f"Motor A (con corners): {resA['method']} conf={resA['confidence']} "
          f"piso max={errA.max():.3f}m")
    assert errA.max() < 0.2, f"Motor A impreciso: {errA}"
    print("  Motor A (homografia directa) clava el piso. OK")

    # --- warp no truena ---
    top = warp_to_topdown(np.zeros((720, 1280, 3), np.uint8),
                          np.array(resA["H"]), tpl_full, px_per_m=40)
    print(f"warp_to_topdown OK -> canvas {top.shape[1]}x{top.shape[0]} px")
    print("\nAUTOTEST PASADO")


def main():
    ap = argparse.ArgumentParser(description="Calibracion versatil red->top-down")
    ap.add_argument("--detections", help="JSON con lista de frames (salida del paso 3)")
    ap.add_argument("--template", default="full_w", choices=list(TEMPLATES) + ["custom"])
    ap.add_argument("--width", type=float, default=9.0, help="ancho de cancha (template custom)")
    ap.add_argument("--length", type=float, default=18.0)
    ap.add_argument("--net-height", type=float, default=2.24)
    ap.add_argument("--floor-corners", action="store_true",
                    help="la plantilla incluye corners de piso (si los etiquetaste)")
    ap.add_argument("--img-w", type=int, default=1280)
    ap.add_argument("--img-h", type=int, default=720)
    ap.add_argument("--out", default="calibration.json")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest or not args.detections:
        _autotest()
        return

    if args.template == "custom":
        tpl = build_template(width=args.width, length=args.length,
                             net_height=args.net_height,
                             include_floor_corners=args.floor_corners)
    else:
        tpl = build_template(**TEMPLATES[args.template],
                             include_floor_corners=args.floor_corners)

    data = json.loads(Path(args.detections).read_text())
    frames = data["frames"] if isinstance(data, dict) else data
    pose = data.get("pose_verticals") if isinstance(data, dict) else None
    res = calibrate(frames, tpl, (args.img_w, args.img_h), pose)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
