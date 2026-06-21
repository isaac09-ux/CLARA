#!/usr/bin/env python3
"""
net_to_calibration.py — ENCHUFE: modelo de keypoints de RED (RF-DETR) -> cal.json de CLARA.

Cadena:
  RFDETRKeypointPreview detecta los 10 keypoints de la red por frame
   -> se acumulan sobre N frames (cámara fija)
   -> net_calibration.calibrate()  (Motor B = fuga por cables/postes; Motor A si hay piso)
   -> H imagen->piso métrico
   -> se proyectan las 4 ESQUINAS de cancha por inv(H) -> 4 esquinas en píxeles
   -> court_constants.build_calibration_core(esquinas) -> cal.json CLARA (con gate geométrico)

Los 10 nombres del modelo coinciden 1:1 con el template de net_calibration, así que
no hay remapeo. Salida: cal.json que consume clara.py igual que cualquier backend.

Uso (Colab/GPU, con rfdetr):
    python net_to_calibration.py --video clip.mp4 \
        --checkpoint runs/net/checkpoint_final.pth --coco red_coco.json \
        --template full_w --out calibration/net_cal.json --topdown viz_topdown.png

Self-test (headless, sin rfdetr ni GPU):
    python net_to_calibration.py --self-test
"""
from __future__ import annotations
import os, sys, json, argparse
from pathlib import Path

import numpy as np
import cv2

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import net_calibration as nc          # noqa: E402  (raíz)
import court_constants as cc          # noqa: E402  (src/)

# orden de keypoints del modelo de red (= red_coco.json / kp_annotator DEFAULT_SCHEMA)
KP_NAMES = [
    "post_left_base", "post_right_base", "net_top_left", "net_top_right",
    "net_bottom_left", "net_bottom_right", "antenna_left_top", "antenna_left_bottom",
    "antenna_right_top", "antenna_right_bottom",
]


# ── modelo RF-DETR -> keypoints nombrados por frame (aislado; requiere rfdetr) ─
class NetKeypointDetector:
    def __init__(self, checkpoint, threshold=0.5, names=None):
        from rfdetr import RFDETRKeypointPreview
        import torch
        self.names = names or KP_NAMES
        self.threshold = threshold
        device = "cuda" if torch.cuda.is_available() else "cpu"
        last = None
        for loader in (lambda: RFDETRKeypointPreview.from_checkpoint(checkpoint, device=device),
                       lambda: RFDETRKeypointPreview(pretrain_weights=checkpoint, device=device),
                       lambda: RFDETRKeypointPreview.from_checkpoint(checkpoint)):
            try:
                self.model = loader(); break
            except Exception as e:
                last = e
        else:
            raise SystemExit(f"No pude cargar el checkpoint: {last}")

    def detect(self, frame_bgr):
        """Devuelve {name: (x, y, conf)} de la instancia de red más confiable."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pred = self.model.predict(rgb, threshold=self.threshold)
        insts = _pred_to_instances(pred)           # lista de (K,3)
        if not insts:
            return {}
        # instancia con mayor confianza media
        best = max(insts, key=lambda a: float(np.mean(a[:, 2])))
        return {self.names[k]: (float(best[k, 0]), float(best[k, 1]), float(best[k, 2]))
                for k in range(min(len(self.names), len(best)))}


def _pred_to_instances(pred):
    """sv.KeyPoints / tupla / dict / ndarray -> lista de arrays (K,3)=[x,y,conf]."""
    obj = pred
    if isinstance(pred, (list, tuple)):
        obj = next((p for p in pred if hasattr(p, "xy")), pred[0] if pred else None)
    if obj is None:
        return []
    if hasattr(obj, "xy"):
        xy = np.asarray(obj.xy)
        conf = getattr(obj, "confidence", None)
        if xy.ndim == 2:
            xy = xy[None]
        out = []
        for i in range(xy.shape[0]):
            c = np.asarray(conf[i]) if conf is not None else np.ones(xy.shape[1])
            out.append(np.concatenate([xy[i], c.reshape(-1, 1)], axis=1))
        return out
    if isinstance(obj, dict) and "keypoints" in obj:
        return [np.asarray(obj["keypoints"], float).reshape(-1, 3)]
    arr = np.asarray(obj, float)
    if arr.ndim == 3 and arr.shape[-1] >= 2:
        return [a if a.shape[-1] == 3 else np.concatenate([a, np.ones((len(a), 1))], 1)
                for a in arr]
    return []


# ── conf -> covarianza (net_calibration pondera por 1/traza(cov)) ────────────
def conf_to_cov(conf, base_px=2.0):
    s = base_px / max(float(conf), 0.05)           # menor conf -> sigma mayor -> menos peso
    return [[s * s, 0.0], [0.0, s * s]]


def named_kps_to_nc_frame(named, kp_thr=0.3):
    """{name:(x,y,conf)} -> frame de net_calibration {name:{xy,v,cov}} (conf>=thr)."""
    fr = {}
    for name, (x, y, c) in named.items():
        if c >= kp_thr:
            fr[name] = {"xy": [float(x), float(y)], "v": 2, "cov": conf_to_cov(c)}
    return fr


# ── correr el modelo sobre el clip y calibrar ────────────────────────────────
def calibrate_video(video, detector, template, n_frames=60, kp_thr=0.3):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"No pude abrir el video: {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    idxs = np.linspace(0, max(total - 1, 0), min(n_frames, total)).astype(int)
    frames, rep = [], None
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if not ok:
            continue
        if rep is None:
            rep = fr.copy()
        ncf = named_kps_to_nc_frame(detector.detect(fr), kp_thr)
        if ncf:
            frames.append(ncf)
    cap.release()
    print(f"[net->cal] {len(frames)}/{len(idxs)} frames con red detectada")
    res = nc.calibrate(frames, template, (w, h))
    if not res.get("ok") and frames:                  # diagnóstico de por qué falló
        pooled = nc.pool_landmarks(frames, template)
        print("[diag] landmarks pooled (px):")
        for n, v in pooled.items():
            print(f"    {n:20} ({v['xy'][0]:.0f}, {v['xy'][1]:.0f})")
        cables = nc.collect_cable_lines(pooled)
        verts = nc.collect_vertical_lines(pooled)
        print(f"[diag] cables(horizontal)={len(cables)}  verticales={len(verts)} "
              f"(Motor B exige >=2 y >=2)")
        if len(cables) >= 2 and len(verts) >= 2:
            vx = nc.intersect_lines_lsq(cables)
            vz = nc.intersect_lines_lsq(verts)
            p0 = np.array([w / 2.0, h / 2.0])
            val = -float(np.dot(vx - p0, vz - p0))
            print(f"[diag] vx(fuga horiz)={np.round(vx,0)} vz(fuga vert)={np.round(vz,0)}")
            print(f"[diag] val=focal^2={val:.0f}  (<=0 => fugas degeneradas, sin focal "
                  "valida -> Motor B aborta)")
    return res, (h, w), rep


# ── H de net_calibration -> cal.json de CLARA (vía 4 esquinas proyectadas) ────
def nc_to_clara_cal(res, width, length, frame_shape, frame=None, ppm=40,
                    court_size="auto", net_side="auto"):
    """Proyecta las 4 esquinas de cancha por inv(H) y construye el cal.json CLARA
    (build_calibration_core valida con el gate geométrico)."""
    if not res.get("ok"):
        raise SystemExit(f"net_calibration no resolvió: {res.get('reason')}")
    H = np.asarray(res["H"], float)                 # imagen->piso (metros, centro)
    Hinv = np.linalg.inv(H)                          # metros->imagen
    hw, hl = width / 2.0, length / 2.0
    corners_m = np.array([[-hw, -hl], [hw, -hl], [hw, hl], [-hw, hl]], float)
    corners_px = cc.project(Hinv, corners_m)         # 4 esquinas en píxeles
    if not np.all(np.isfinite(corners_px)):
        raise SystemExit("Las 4 esquinas se proyectan al infinito (la cámara no ve "
                         "la cancha completa o la calibración es degenerada).")
    ordered = cc.to_clara_corners(corners_px)        # -> [TL,TR,BR,BL]
    if court_size == "auto":
        court_size = "full" if length >= 13.5 else "half"
    cal = cc.build_calibration_core(ordered, frame_shape, ppm, frame=frame,
                                    court_size=court_size, net_side=net_side)
    if cal is None:
        raise SystemExit(f"build_calibration_core rechazó las esquinas (degeneradas): "
                         f"{ordered.tolist()}")
    cal["_source"] = "net_keypoints_rfdetr -> net_calibration -> court_constants"
    cal["net_cal_method"] = res.get("method")
    cal["net_cal_confidence"] = res.get("confidence")
    return cal


# ── self-test headless (sin rfdetr): cámara sintética -> bridge -> cal ────────
def self_test():
    print("[self-test] enchufe net->calibración (sin rfdetr) ...")
    # Para el self-test usamos plantilla CON esquinas de piso -> Motor A (H precisa)
    # y una cámara que ve la cancha completa. Así se valida toda la plumbing
    # (detect->calibrate->proyectar esquinas->cal CLARA->gate). En PRODUCCIÓN solo
    # se ve la red -> Motor B (puntos de fuga), que extrapola con MENOS precisión a
    # las esquinas lejanas; por eso la rectificación cenital es la prueba visual.
    tpl = nc.build_template(width=9.0, length=18.0, include_floor_corners=True)
    # side moderado: vista oblicua normal (no extrema). Con side muy grande el
    # cuadrilátero se escora tanto que court_constants.to_clara_corners (heurística
    # suma/resta) falla -> el bridge lo caza con guards y aborta ruidoso.
    frame_nc, K, R, t = nc._synthetic_camera(tpl, f=1100, img=(1280, 720),
                                             elev=9.0, dist=16.0, side=2.0)
    # 1) probar conversión named->nc (solo los 10 de red, como da el modelo)
    net_only = {n: (d["xy"][0], d["xy"][1], 0.9) for n, d in frame_nc.items()
                if n in KP_NAMES}
    fr = named_kps_to_nc_frame(net_only, kp_thr=0.3)
    assert len(fr) == len(net_only) and all("cov" in v for v in fr.values())
    # 2) calibrar (con esquinas de piso -> Motor A)
    res = nc.calibrate([frame_nc] * 5, tpl, (1280, 720))
    assert res["ok"], res
    print(f"   net_calibration: método={res['method']} conf={res['confidence']}")
    # 3) H -> cal.json CLARA por 4 esquinas proyectadas
    cal = nc_to_clara_cal(res, 9.0, 18.0, (720, 1280), frame=None, ppm=40)
    assert "homography_matrix" in cal and "pixel_corners" in cal
    assert cal["court_size_m"][0] == 9.0
    # las 4 esquinas proyectadas deben caer dentro/cerca del frame
    pc = np.array(cal["pixel_corners"], float)
    assert pc.shape == (4, 2)
    print(f"   cal CLARA: court={cal['court_size_m']} corners_px={cal['pixel_corners']}")
    # 4) gate geométrico de court_constants
    ok, reason, _ = cc.validate_geometry(cal, frame=None)
    print(f"   validate_geometry: ok={ok} reason='{reason}'")
    print("[self-test] OK")


def main():
    ap = argparse.ArgumentParser(description="Enchufe modelo de red -> cal.json CLARA")
    ap.add_argument("--video")
    ap.add_argument("--checkpoint", help="checkpoint RF-DETR del modelo de red")
    ap.add_argument("--coco", default=None, help="COCO de entreno (orden de keypoints)")
    ap.add_argument("--template", default="full_w", choices=list(nc.TEMPLATES))
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--kp-threshold", type=float, default=0.3)
    ap.add_argument("--ppm", type=int, default=40)
    ap.add_argument("--out", default="calibration/net_cal.json")
    ap.add_argument("--topdown", default=None, help="PNG de rectificación cenital (prueba visual)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        self_test(); return
    if not (a.video and a.checkpoint):
        ap.error("da --video y --checkpoint (o --self-test)")

    names = KP_NAMES
    if a.coco and Path(a.coco).exists():
        d = json.loads(Path(a.coco).read_text(encoding="utf-8", errors="ignore"))
        cat = next((c for c in d.get("categories", []) if c.get("keypoints")), None)
        if cat:
            names = cat["keypoints"]
    tpl_kw = nc.TEMPLATES[a.template]
    template = nc.build_template(**tpl_kw)

    detector = NetKeypointDetector(a.checkpoint, threshold=a.threshold, names=names)
    res, frame_shape, rep = calibrate_video(a.video, detector, template,
                                            n_frames=a.n_frames, kp_thr=a.kp_threshold)
    print(json.dumps({k: v for k, v in res.items() if k != "H"}, indent=2, ensure_ascii=False))

    cal = nc_to_clara_cal(res, tpl_kw["width"], tpl_kw["length"], frame_shape,
                          frame=rep, ppm=a.ppm)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(cal, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] cal CLARA -> {a.out} | método={res['method']} conf={res['confidence']}")

    if a.topdown and rep is not None:
        top = nc.warp_to_topdown(rep, np.asarray(res["H"], float), template, px_per_m=a.ppm)
        cv2.imwrite(a.topdown, top)
        print(f"[ok] rectificación cenital -> {a.topdown} (la cancha debe verse rectangular)")
    print(f"\nÚsala:\n  python src/clara.py \"{a.video}\" --calibration {a.out} --sides-in-frame 2")


if __name__ == "__main__":
    main()
