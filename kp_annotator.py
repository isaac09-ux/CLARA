"""
kp_annotator.py — Anotador de KEYPOINTS de cancha (formato COCO) para CLARA.

Construye el dataset de keypoints para el detector de cancha por REGRESIÓN
NEURONAL (YOLO-pose) descrito en RESEARCH_COURT_DETECTION.md: en vez de
SAM+Hough+homografía-de-4-puntos (frágil con líneas de basket superpuestas y
esquinas ocluidas), una red aprende a localizar 6 puntos de control con contexto
global. Este tool genera las ETIQUETAS de entrenamiento.

Esquema de 6 keypoints (consistente con data/court_kp_dataset/court_kp.yaml,
kpt_shape [6,3], flip_idx [1,0,3,2,5,4] -> pares espejo 0<->1, 2<->3, 4<->5):

    0 corner_far_left    1 corner_far_right      (esquinas LEJANAS)
    2 corner_near_left   3 corner_near_right     (esquinas CERCANAS)
    4 net_post_left      5 net_post_right        (POSTES de la RED)

Visibilidad COCO por punto:  2 = visible, 1 = anotado pero ocluido, 0 = ausente.

Uso (tal cual el recetario):
    pip install opencv-python numpy
    python kp_annotator.py --video VIDEO.mp4 --stride 15 --out red_coco.json   # extrae frames y abre
    python kp_annotator.py --images ./frames --out red_coco.json               # o sobre una carpeta

Headless (sin ventana, lo que corre el pipeline en lote — extrae y REGISTRA los
frames en el COCO con annotations vacías, listas para anotar/corregir luego):
    python kp_annotator.py --video VIDEO.mp4 --stride 15 --out red_coco.json --extract-only

Otros:
    --frames-dir DIR     dónde escribir los frames extraídos (default frames/<video>)
    --max-frames N       muestrea N frames repartidos (cámara fija => no necesitas miles)
    --prefill CAL.json   pre-coloca los 6 keypoints proyectando la cancha canónica
                         por la homografía de un cal.json (anotar = corregir)
    --self-test          prueba headless del esquema/IO COCO (no toca video)

Controles en la ventana:
    click izq   = coloca el keypoint actual (visible, v=2)
    o           = el actual está OCLUIDO pero lo ubicas igual (v=1)  [luego clic]
    n / clic der= el actual NO existe / no se ve -> saltar (v=0)
    u           = deshacer el último
    . / ,       = imagen siguiente / anterior  (guarda lo anotado)
    g           = ir a la primera imagen sin anotar
    s           = guardar el COCO ahora
    ENTER       = guardar imagen y avanzar
    q / ESC     = guardar y salir
"""
from __future__ import annotations
import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import cv2

# Consolas Windows (cp1252) revientan con acentos/símbolos — forzar utf-8.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ── Esquema de keypoints (alineado con court_kp.yaml) ───────────────────────
KP_NAMES = [
    "corner_far_left", "corner_far_right",
    "corner_near_left", "corner_near_right",
    "net_post_left", "net_post_right",
]
NUM_KP = len(KP_NAMES)
FLIP_IDX = [1, 0, 3, 2, 5, 4]                 # espejo horizontal (augmentación)
# Esqueleto COCO (1-indexado): rectángulo de cancha + línea de red.
SKELETON = [[1, 2], [2, 4], [4, 3], [3, 1], [5, 6]]
KP_SHORT = ["FL", "FR", "NL", "NR", "PL", "PR"]   # etiqueta corta en pantalla
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ── COCO IO ─────────────────────────────────────────────────────────────────
def empty_coco():
    return {
        "info": {"description": "CLARA court keypoints", "version": "1.0"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [{
            "id": 1, "name": "court", "supercategory": "court",
            "keypoints": KP_NAMES, "skeleton": SKELETON,
        }],
    }


def load_coco(path):
    p = Path(path)
    if not p.exists():
        return empty_coco()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise SystemExit(f"[X] {path} ilegible ({e}). Muévelo o bórralo y reintenta.")
    for k in ("images", "annotations", "categories"):
        d.setdefault(k, [])
    if not d["categories"]:
        d["categories"] = empty_coco()["categories"]
    return d


def save_coco(coco, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(coco, indent=2, ensure_ascii=False),
                          encoding="utf-8")


def _next_id(items):
    return (max((it["id"] for it in items), default=0) + 1)


def register_image(coco, file_name, w, h):
    """Añade (o reusa) una entrada de imagen por file_name. Devuelve su id."""
    fn = str(file_name).replace("\\", "/")
    for im in coco["images"]:
        if im["file_name"] == fn:
            return im["id"]
    img_id = _next_id(coco["images"])
    coco["images"].append({"id": img_id, "file_name": fn,
                           "width": int(w), "height": int(h)})
    return img_id


def ann_for_image(coco, image_id):
    for a in coco["annotations"]:
        if a["image_id"] == image_id:
            return a
    return None


def _bbox_area(kps):
    """bbox/area COCO desde los keypoints anotados (v>0)."""
    pts = [(kps[i * 3], kps[i * 3 + 1]) for i in range(NUM_KP) if kps[i * 3 + 2] > 0]
    if not pts:
        return [0, 0, 0, 0], 0.0
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    return [round(x0, 1), round(y0, 1), round(w, 1), round(h, 1)], round(w * h, 1)


def upsert_annotation(coco, image_id, kps):
    """Crea/actualiza la annotation de una imagen con la lista plana de kps."""
    num = sum(1 for i in range(NUM_KP) if kps[i * 3 + 2] > 0)
    bbox, area = _bbox_area(kps)
    a = ann_for_image(coco, image_id)
    if a is None:
        a = {"id": _next_id(coco["annotations"]), "image_id": image_id,
             "category_id": 1, "iscrowd": 0}
        coco["annotations"].append(a)
    a.update({"keypoints": [round(float(v), 2) for v in kps],
              "num_keypoints": num, "bbox": bbox, "area": area})
    return a


# ── Extracción de frames (solo cv2, como pide el recetario) ─────────────────
def extract_frames(video, stride, frames_dir, max_frames=None):
    """Lee el video y escribe 1 de cada `stride` frames como JPG. Resumible
    (salta los que ya existen). Devuelve [(file_name, w, h), ...]."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"[X] No pude abrir el video: {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stem = Path(video).stem
    out_dir = Path(frames_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # índices objetivo (stride), opcionalmente submuestreados a max_frames
    targets = list(range(0, max(total, 1), max(1, stride)))
    if max_frames and len(targets) > max_frames:
        sel = np.linspace(0, len(targets) - 1, max_frames).round().astype(int)
        targets = [targets[i] for i in sorted(set(sel.tolist()))]
    target_set = set(targets)

    records, idx, kept = [], 0, 0
    print(f"[extract] {stem}: {total} frames, stride {stride} -> {len(targets)} "
          f"objetivo{' (submuestreado)' if max_frames else ''}")
    ok = True
    while ok:
        if idx > (max(target_set) if target_set else -1):
            break
        ok = cap.grab()
        if not ok:
            break
        if idx in target_set:
            fn = out_dir / f"{stem}_f{idx:06d}.jpg"
            if fn.exists():
                im = cv2.imread(str(fn))
                if im is not None:
                    h, w = im.shape[:2]
                    records.append((fn.as_posix(), w, h)); kept += 1
                    idx += 1
                    continue
            ret, frame = cap.retrieve()
            if ret and frame is not None:
                cv2.imwrite(str(fn), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                h, w = frame.shape[:2]
                records.append((fn.as_posix(), w, h)); kept += 1
                if kept % 100 == 0:
                    print(f"    ...{kept}/{len(targets)}")
        idx += 1
    cap.release()
    print(f"[extract] {stem}: {kept} frames en {out_dir}")
    return records


def list_image_dir(images_dir):
    """Lista imágenes de una carpeta -> [(file_name, w, h), ...]."""
    recs = []
    for p in sorted(Path(images_dir).iterdir()):
        if p.suffix.lower() in IMG_EXTS:
            im = cv2.imread(str(p))
            if im is not None:
                h, w = im.shape[:2]
                recs.append((p.as_posix(), w, h))
    if not recs:
        raise SystemExit(f"[X] Sin imágenes en {images_dir}")
    return recs


# ── Prefill por homografía (anotar = corregir) ──────────────────────────────
def _canonical_metric(cal):
    """Los 6 keypoints en METROS según la convención de producción de CLARA
    (esquinas [TL,TR,BR,BL] = [lejana-izq, lejana-der, cercana-der, cercana-izq];
    postes de red en (0,net_y) y (court_w,net_y)). Orden = KP_NAMES."""
    cw, ch = cal.get("court_size_m", [9.0, 18.0])
    net_y = cal.get("net_y", ch / 2.0)
    if net_y is None:
        net_y = ch / 2.0
    return np.array([
        [0.0, 0.0],        # corner_far_left   (TL)
        [cw, 0.0],         # corner_far_right  (TR)
        [0.0, ch],         # corner_near_left  (BL)
        [cw, ch],          # corner_near_right (BR)
        [0.0, net_y],      # net_post_left
        [cw, net_y],       # net_post_right
    ], np.float32)


def prefill_kps(cal, w, h):
    """Proyecta los 6 puntos canónicos (metros) a píxeles vía inv(H) y devuelve
    la lista plana COCO. v=2 si cae dentro del frame, v=1 si fuera (ocluido)."""
    H = np.array(cal["homography_matrix"], float)
    ppm = cal.get("pixels_per_meter", 40)
    metric = _canonical_metric(cal)
    dst = (metric * ppm).astype(np.float32).reshape(-1, 1, 2)
    img = cv2.perspectiveTransform(dst, np.linalg.inv(H)).reshape(-1, 2)
    flat = []
    for (x, y) in img:
        inside = (0 <= x < w) and (0 <= y < h)
        flat += [float(x), float(y), 2 if inside else 1]
    return flat


# ── Lupa (zoom full-res que sigue el cursor) ────────────────────────────────
def _magnifier(frame, ox, oy, R=42, Z=6):
    Hf, W = frame.shape[:2]
    x0, y0 = int(round(ox)) - R, int(round(oy)) - R
    canvas = np.zeros((2 * R, 2 * R, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x0 + 2 * R), min(Hf, y0 + 2 * R)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    mag = cv2.resize(canvas, (2 * R * Z, 2 * R * Z), interpolation=cv2.INTER_NEAREST)
    c = R * Z
    cv2.line(mag, (c, 0), (c, 2 * R * Z), (0, 255, 0), 1)
    cv2.line(mag, (0, c), (2 * R * Z, c), (0, 255, 0), 1)
    cv2.rectangle(mag, (0, 0), (2 * R * Z - 1, 2 * R * Z - 1), (0, 255, 0), 2)
    return mag


def _resolve_image(file_name, coco_path):
    """Resuelve la ruta de la imagen: tal cual, o relativa al cwd / al COCO."""
    cands = [Path(file_name), Path.cwd() / file_name,
             Path(coco_path).resolve().parent / file_name]
    for c in cands:
        if c.exists():
            return str(c)
    return str(file_name)


# ── GUI de anotación COCO (multi-imagen, lupa, resumible) ────────────────────
WIN = "CLARA - anotador de keypoints (COCO)"


def annotate_gui(coco, coco_path, start_unlabeled=True):
    imgs = coco["images"]
    if not imgs:
        raise SystemExit("[X] El COCO no tiene imágenes. Extrae frames primero.")

    def has_ann(im):
        a = ann_for_image(coco, im["id"])
        return a is not None and a.get("num_keypoints", 0) > 0

    pos = 0
    if start_unlabeled:
        for i, im in enumerate(imgs):
            if not has_ann(im):
                pos = i; break

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    state = {"quit": False}

    while not state["quit"] and 0 <= pos < len(imgs):
        im = imgs[pos]
        path = _resolve_image(im["file_name"], coco_path)
        frame = cv2.imread(path)
        if frame is None:
            print(f"[!] No pude abrir {path}, salto.")
            pos += 1
            continue
        Hf, W = frame.shape[:2]
        scale = min(1.0, 1280.0 / W)

        # estado de keypoints de ESTA imagen (lista plana de 18)
        a = ann_for_image(coco, im["id"])
        kps = list(a["keypoints"]) if a and len(a.get("keypoints", [])) == NUM_KP * 3 \
            else [0.0] * (NUM_KP * 3)
        cur = [0]
        # primer keypoint sin poner
        for i in range(NUM_KP):
            if kps[i * 3 + 2] == 0:
                cur[0] = i; break
        else:
            cur[0] = NUM_KP
        cursor = [int(W * scale) // 2, int(Hf * scale) // 2]
        occlude = [False]
        action = {"go": None}   # 'next','prev','quit','goto_unlab'

        def redraw():
            d = (cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0
                 else frame.copy())
            for i in range(NUM_KP):
                x, y, v = kps[i * 3:i * 3 + 3]
                if v > 0:
                    col = (60, 220, 60) if v == 2 else (40, 170, 255)
                    cv2.circle(d, (int(x * scale), int(y * scale)), 5, col, -1)
                    cv2.putText(d, KP_SHORT[i], (int(x * scale) + 6, int(y * scale)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            mag = _magnifier(frame, cursor[0] / scale, cursor[1] / scale)
            mh, mw = mag.shape[:2]
            mx, my = d.shape[1] - mw - 8, 32
            if mx > 0 and my + mh < d.shape[0]:
                d[my:my + mh, mx:mx + mw] = mag
                cv2.putText(d, "LUPA 6x", (mx + 4, my + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
            done = sum(1 for i in range(NUM_KP) if kps[i * 3 + 2] > 0)
            nm = KP_NAMES[cur[0]] if cur[0] < NUM_KP else "(completo)"
            tag = " [OCLUIDO: clic igual]" if occlude[0] else ""
            cv2.rectangle(d, (0, 0), (d.shape[1], 26), (20, 20, 20), -1)
            cv2.putText(d, f"[{pos + 1}/{len(imgs)}] kp {done}/{NUM_KP}  ->{nm}{tag}",
                        (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (230, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(d, "izq=poner  o=ocluido  n/der=saltar  u=deshacer  "
                        ".=sig ,=ant  g=sig.sin-anotar  s=guardar  q=salir",
                        (8, d.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (180, 180, 180), 1, cv2.LINE_AA)
            cv2.imshow(WIN, d)

        def _advance():
            while cur[0] < NUM_KP and kps[cur[0] * 3 + 2] > 0:
                cur[0] += 1

        def on_mouse(event, x, y, flags, _):
            if event == cv2.EVENT_MOUSEMOVE:
                cursor[0], cursor[1] = x, y
                redraw()
            elif event == cv2.EVENT_LBUTTONDOWN and cur[0] < NUM_KP:
                i = cur[0]
                kps[i * 3:i * 3 + 3] = [x / scale, y / scale, 1 if occlude[0] else 2]
                occlude[0] = False
                cur[0] += 1; _advance(); redraw()
            elif event == cv2.EVENT_RBUTTONDOWN and cur[0] < NUM_KP:
                kps[cur[0] * 3:cur[0] * 3 + 3] = [0.0, 0.0, 0]
                cur[0] += 1; _advance(); redraw()

        cv2.setMouseCallback(WIN, on_mouse)
        redraw()
        while action["go"] is None:
            k = cv2.waitKey(20) & 0xFF
            if k == 255:
                continue
            if k in (ord("."), 13, 10):
                action["go"] = "next"
            elif k == ord(","):
                action["go"] = "prev"
            elif k in (ord("q"), 27):
                action["go"] = "quit"
            elif k == ord("g"):
                action["go"] = "goto_unlab"
            elif k == ord("s"):
                upsert_annotation(coco, im["id"], kps); save_coco(coco, coco_path)
                print(f"[guardado] {coco_path}")
            elif k == ord("o"):
                occlude[0] = not occlude[0]; redraw()
            elif k == ord("n") and cur[0] < NUM_KP:
                kps[cur[0] * 3:cur[0] * 3 + 3] = [0.0, 0.0, 0]
                cur[0] += 1; _advance(); redraw()
            elif k == ord("u"):
                # deshacer el último puesto
                placed = [i for i in range(NUM_KP) if kps[i * 3 + 2] > 0]
                if placed:
                    i = placed[-1]
                    kps[i * 3:i * 3 + 3] = [0.0, 0.0, 0]
                    cur[0] = i; redraw()

        # persistir lo anotado de esta imagen antes de movernos
        upsert_annotation(coco, im["id"], kps)
        save_coco(coco, coco_path)
        go = action["go"]
        if go == "next":
            pos += 1
        elif go == "prev":
            pos = max(0, pos - 1)
        elif go == "quit":
            state["quit"] = True
        elif go == "goto_unlab":
            nxt = next((i for i in range(len(imgs)) if not has_ann(imgs[i])), None)
            pos = nxt if nxt is not None else min(pos + 1, len(imgs) - 1)
            if nxt is None:
                print("[i] No quedan imágenes sin anotar.")

    cv2.destroyAllWindows()
    n_done = sum(1 for im in imgs if has_ann(im))
    print(f"[fin] {n_done}/{len(imgs)} imágenes con keypoints. COCO: {coco_path}")


# ── Self-test (headless) ────────────────────────────────────────────────────
def self_test():
    import tempfile
    print("[self-test] esquema + IO COCO ...")
    tmp = Path(tempfile.mkdtemp())
    out = tmp / "red_coco.json"
    coco = empty_coco()
    # 2 imágenes sintéticas
    for k in range(2):
        img = np.zeros((480, 640, 3), np.uint8)
        p = tmp / f"syn_{k}.jpg"
        cv2.imwrite(str(p), img)
        iid = register_image(coco, p.as_posix(), 640, 480)
        # keypoints sintéticos válidos
        kps = []
        for i in range(NUM_KP):
            kps += [100 + 20 * i, 200 + 10 * i, 2]
        upsert_annotation(coco, iid, kps)
    save_coco(coco, out)
    assert out.exists()

    # idempotencia de register_image
    again = register_image(coco, coco["images"][0]["file_name"], 640, 480)
    assert again == coco["images"][0]["id"], "register_image debe ser idempotente"

    # recarga y validación estructural
    d = load_coco(out)
    assert len(d["images"]) == 2 and len(d["annotations"]) == 2
    cat = d["categories"][0]
    assert cat["keypoints"] == KP_NAMES and len(cat["keypoints"]) == NUM_KP
    for a in d["annotations"]:
        assert len(a["keypoints"]) == NUM_KP * 3
        assert a["num_keypoints"] == NUM_KP
        assert a["bbox"][2] > 0 and a["bbox"][3] > 0

    # validación con pycocotools si está
    try:
        from pycocotools.coco import COCO
        c = COCO(str(out))
        assert len(c.getImgIds()) == 2
        assert len(c.getAnnIds()) == 2
        print("[self-test] pycocotools cargó el COCO OK")
    except ImportError:
        print("[self-test] (pycocotools no instalado; salto su validación)")

    # prefill por homografía: identidad-escala simple
    cal = {"court_size_m": [9.0, 18.0], "net_y": 9.0, "pixels_per_meter": 40,
           "homography_matrix": np.eye(3).tolist()}
    flat = prefill_kps(cal, 2000, 2000)
    assert len(flat) == NUM_KP * 3
    # con H=identidad, metros*ppm = px directos; (0,0)->(0,0) dentro -> v=2
    assert flat[2] == 2 and abs(flat[0]) < 1e-6 and abs(flat[1]) < 1e-6
    print("[self-test] OK")


# ── CLI ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Anotador de keypoints de cancha en formato COCO (CLARA).")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--video", help="video a extraer + anotar")
    src.add_argument("--images", help="carpeta de imágenes ya extraídas")
    ap.add_argument("--out", default="red_coco.json", help="COCO de salida (acumula)")
    ap.add_argument("--stride", type=int, default=15, help="1 de cada N frames")
    ap.add_argument("--frames-dir", default=None,
                    help="dónde escribir los frames (default frames/<video>)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="submuestrea a N frames repartidos (cámara fija)")
    ap.add_argument("--prefill", default=None,
                    help="cal.json para pre-colocar los 6 keypoints por homografía")
    ap.add_argument("--extract-only", action="store_true",
                    help="solo extrae y registra en el COCO; NO abre ventana")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        self_test(); return
    if not a.video and not a.images:
        ap.error("da --video o --images (o --self-test)")

    coco = load_coco(a.out)

    # 1) reunir imágenes (extraer del video o listar carpeta) y registrarlas
    if a.video:
        fdir = a.frames_dir or (Path("frames") / Path(a.video).stem).as_posix()
        records = extract_frames(a.video, a.stride, fdir, a.max_frames)
    else:
        records = list_image_dir(a.images)

    cal = None
    if a.prefill:
        cal = json.loads(Path(a.prefill).read_text(encoding="utf-8"))
        print(f"[prefill] usando homografía de {a.prefill}")

    new_imgs = 0
    for (fn, w, h) in records:
        existed = any(im["file_name"] == fn.replace("\\", "/") for im in coco["images"])
        iid = register_image(coco, fn, w, h)
        if not existed:
            new_imgs += 1
        if cal is not None and ann_for_image(coco, iid) is None:
            upsert_annotation(coco, iid, prefill_kps(cal, w, h))
    save_coco(coco, a.out)
    print(f"[coco] {len(coco['images'])} imágenes ({new_imgs} nuevas), "
          f"{len(coco['annotations'])} annotations -> {a.out}")

    if a.extract_only:
        print("[extract-only] frames extraídos y registrados. Para anotar:")
        print(f"    python kp_annotator.py --images {records and Path(records[0][0]).parent.as_posix()} --out {a.out}")
        return

    annotate_gui(coco, a.out)


if __name__ == "__main__":
    main()
