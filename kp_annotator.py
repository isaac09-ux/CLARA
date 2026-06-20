#!/usr/bin/env python3
"""
kp_annotator.py - Anotador de keypoints local (OpenCV) -> COCO keypoints.

ADITIVO: produce el MISMO formato COCO que exporta Roboflow, asi que alimenta
directo el pipeline de RF-DETR (infer_coco_keypoint_schema -> RFDETRKeypointPreview).
No reemplaza nada: es una opcion local para no subir footage de menores a terceros.

ESQUEMA-AGNOSTICO: el "skeleton" se define en config (--schema archivo.json).
El default es red/antenas/postes, pero le cambias el JSON y etiquetas lo que sea
(cancha, otra disciplina, otra categoria). El deporte NO se hardcodea.

Uso:
    pip install opencv-python numpy
    # desde una carpeta de frames:
    python kp_annotator.py --images ./frames --out red_coco.json
    # o extrayendo frames de un video (cada N cuadros):
    python kp_annotator.py --video VID-20260517-WA0005.mp4 --stride 15 --out red_coco.json
    # con tu propio esquema:
    python kp_annotator.py --images ./frames --schema mi_esquema.json --out salida.json

Controles (overlay con tecla h):
    click izq            colocar keypoint actual (VISIBLE) y avanzar
    SHIFT + click izq    colocar keypoint actual (OCLUIDO: tu mejor estimacion)
    a                    marcar keypoint actual como AUSENTE (fuera de cuadro) y avanzar
    u                    deshacer / regresar un keypoint
    TAB                  cambiar de keypoint objetivo sin colocar
    rueda                zoom centrado en el cursor
    click der + arrastrar  paneo
    + / - / f            zoom in / zoom out / encuadrar
    n  o  ESPACIO        siguiente frame
    p                    frame anterior
    r                    borrar anotaciones de este frame
    s                    guardar COCO
    q  o  ESC            guardar y salir
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Esquema por defecto (editable / override con --schema archivo.json).
# Anclamos al EQUIPO normado (red/antenas/postes), no a las lineas del piso.
# ---------------------------------------------------------------------------
DEFAULT_SCHEMA = {
    "class_name": "net",
    "keypoints": [
        "post_left_base", "post_right_base",
        "net_top_left", "net_top_right",
        "net_bottom_left", "net_bottom_right",
        "antenna_left_top", "antenna_left_bottom",
        "antenna_right_top", "antenna_right_bottom",
    ],
    "skeleton": [
        ["net_top_left", "net_top_right"],
        ["net_bottom_left", "net_bottom_right"],
        ["net_top_left", "net_bottom_left"],
        ["net_top_right", "net_bottom_right"],
        ["post_left_base", "net_bottom_left"],
        ["post_right_base", "net_bottom_right"],
        ["antenna_left_bottom", "antenna_left_top"],
        ["antenna_right_bottom", "antenna_right_top"],
        ["net_bottom_left", "antenna_left_bottom"],
        ["net_bottom_right", "antenna_right_bottom"],
    ],
}

VIS_COLORS = {2: (0, 255, 0), 1: (0, 215, 255), 0: (120, 120, 120)}  # BGR
VIS_MARK = {2: "V", 1: "~", 0: "x"}
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def ipt(p):
    return (int(round(p[0])), int(round(p[1])))


# ---------------------------------------------------------------------------
# Transformacion de vista: zoom/paneo con mapeo pantalla <-> imagen.
# screen = (img - offset) * scale ;  img = screen/scale + offset
# ---------------------------------------------------------------------------
class View:
    def __init__(self, img_w, img_h, win_w, win_h):
        self.iw, self.ih = float(img_w), float(img_h)
        self.ww, self.wh = int(win_w), int(win_h)
        self.fit()

    def fit(self):
        self.scale = min(self.ww / self.iw, self.wh / self.ih)
        self.ox = self.iw / 2 - self.ww / (2 * self.scale)
        self.oy = self.ih / 2 - self.wh / (2 * self.scale)

    def s2i(self, sx, sy):
        return sx / self.scale + self.ox, sy / self.scale + self.oy

    def i2s(self, ix, iy):
        return (ix - self.ox) * self.scale, (iy - self.oy) * self.scale

    def matrix(self):
        s = self.scale
        return np.float32([[s, 0, -self.ox * s], [0, s, -self.oy * s]])

    def zoom_at(self, sx, sy, factor):
        ix, iy = self.s2i(sx, sy)
        self.scale = float(np.clip(self.scale * factor, 0.05, 80.0))
        self.ox = ix - sx / self.scale
        self.oy = iy - sy / self.scale

    def pan(self, dx_screen, dy_screen):
        self.ox += dx_screen / self.scale
        self.oy += dy_screen / self.scale


# ---------------------------------------------------------------------------
# Conversion a COCO keypoints (formato identico al export de Roboflow).
# ---------------------------------------------------------------------------
def build_categories(schema):
    names = schema["keypoints"]
    idx = {n: i for i, n in enumerate(names)}
    skel = [[idx[a] + 1, idx[b] + 1] for a, b in schema.get("skeleton", [])
            if a in idx and b in idx]
    return [{
        "id": 1,
        "name": schema["class_name"],
        "supercategory": schema["class_name"],
        "keypoints": names,
        "skeleton": skel,
    }]


def annotations_to_coco(images_meta, anns_by_image, schema):
    names = schema["keypoints"]
    coco = {"images": [], "annotations": [], "categories": build_categories(schema)}
    ann_id = 1
    for img_id in sorted(images_meta):
        meta = images_meta[img_id]
        coco["images"].append({
            "id": img_id, "file_name": meta["file_name"],
            "width": meta["width"], "height": meta["height"],
        })
        ann = anns_by_image.get(img_id)
        if not ann:
            continue
        flat, xs, ys, nk = [], [], [], 0
        for n in names:
            x, y, v = ann.get(n, (0.0, 0.0, 0))
            flat += [round(float(x), 2), round(float(y), 2), int(v)]
            if v > 0:
                nk += 1
                xs.append(x)
                ys.append(y)
        if nk == 0:
            continue
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        pad = 8.0
        bx, by = max(0.0, x0 - pad), max(0.0, y0 - pad)
        bw, bh = (x1 - x0) + 2 * pad, (y1 - y0) + 2 * pad
        coco["annotations"].append({
            "id": ann_id, "image_id": img_id, "category_id": 1,
            "keypoints": flat, "num_keypoints": nk,
            "bbox": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
            "area": round(bw * bh, 2), "iscrowd": 0,
        })
        ann_id += 1
    return coco


def load_existing(out_path, schema):
    """Devuelve {file_name: {kp_name: (x, y, v)}} para reanudar."""
    p = Path(out_path)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text())
    except Exception:
        return {}
    id2file = {im["id"]: im["file_name"] for im in data.get("images", [])}
    names = schema["keypoints"]
    res = {}
    for a in data.get("annotations", []):
        f = id2file.get(a["image_id"])
        if not f:
            continue
        kp = a.get("keypoints", [])
        d = {}
        for i, n in enumerate(names):
            if 3 * i + 2 < len(kp):
                d[n] = (kp[3 * i], kp[3 * i + 1], int(kp[3 * i + 2]))
        res[f] = d
    return res


def extract_frames(video, out_dir, stride):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"No pude abrir el video: {video}")
    i = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            cv2.imwrite(str(out_dir / f"f{i:06d}.jpg"), frame)
            saved += 1
        i += 1
    cap.release()
    return saved


# ---------------------------------------------------------------------------
# Aplicacion de anotacion.
# ---------------------------------------------------------------------------
class Annotator:
    def __init__(self, image_dir, files, out_path, schema, win_w, win_h):
        self.dir = Path(image_dir)
        self.files = files
        self.out = out_path
        self.schema = schema
        self.names = schema["keypoints"]
        self.win = "kp_annotator"
        self.win_w, self.win_h = win_w, win_h
        self.idx = 0
        self.cur = 0
        self.cursor = (0, 0)
        self._pan = None
        self.show_help = False
        self.toast = ""
        self.sizes = {}
        self.ann = load_existing(out_path, schema)  # {file: {name:(x,y,v)}}
        self.img = None
        self.view = None

    # --- estado del frame actual ---
    def frame_ann(self):
        return self.ann.setdefault(self.files[self.idx], {})

    def first_pending(self):
        a = self.frame_ann()
        for i, n in enumerate(self.names):
            if n not in a:
                return i
        return 0

    def load_frame(self):
        f = self.files[self.idx]
        img = cv2.imread(str(self.dir / f))
        if img is None:
            self.img = np.zeros((self.win_h, self.win_w, 3), np.uint8)
            cv2.putText(self.img, f"No pude leer {f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            self.view = View(self.win_w, self.win_h, self.win_w, self.win_h)
            return
        self.img = img
        h, w = img.shape[:2]
        self.sizes[f] = (w, h)
        self.view = View(w, h, self.win_w, self.win_h)
        self.cur = self.first_pending()

    def goto(self, new_idx):
        self.idx = int(np.clip(new_idx, 0, len(self.files) - 1))
        self.load_frame()
        self.save(quiet=True)

    # --- edicion ---
    def place(self, ix, iy, v):
        self.frame_ann()[self.names[self.cur]] = (float(ix), float(iy), int(v))
        self.advance()

    def mark_absent(self):
        self.frame_ann()[self.names[self.cur]] = (0.0, 0.0, 0)
        self.advance()

    def advance(self):
        a, n = self.frame_ann(), len(self.names)
        for k in range(1, n + 1):
            j = (self.cur + k) % n
            if self.names[j] not in a:
                self.cur = j
                return
        self.cur = (self.cur + 1) % n

    def undo(self):
        self.cur = (self.cur - 1) % len(self.names)
        self.frame_ann().pop(self.names[self.cur], None)

    # --- mouse ---
    def on_mouse(self, event, x, y, flags, _):
        self.cursor = (x, y)
        if event == cv2.EVENT_MOUSEWHEEL:
            try:
                delta = cv2.getMouseWheelDelta(flags)
            except Exception:
                delta = flags
            self.view.zoom_at(x, y, 1.2 if delta > 0 else 1 / 1.2)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._pan = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_RBUTTON):
            if self._pan:
                self.view.pan(self._pan[0] - x, self._pan[1] - y)
                self._pan = (x, y)
        elif event == cv2.EVENT_RBUTTONUP:
            self._pan = None
        elif event == cv2.EVENT_LBUTTONDOWN:
            ix, iy = self.view.s2i(x, y)
            v = 1 if (flags & cv2.EVENT_FLAG_SHIFTKEY) else 2
            self.place(ix, iy, v)

    # --- render ---
    def render(self):
        disp = cv2.warpAffine(self.img, self.view.matrix(), (self.win_w, self.win_h))
        a = self.frame_ann()
        for n1, n2 in self.schema.get("skeleton", []):
            if n1 in a and n2 in a and a[n1][2] > 0 and a[n2][2] > 0:
                cv2.line(disp, ipt(self.view.i2s(*a[n1][:2])),
                         ipt(self.view.i2s(*a[n2][:2])), (200, 200, 200), 1, cv2.LINE_AA)
        for n, (x, y, v) in a.items():
            if v == 0:
                continue
            s = ipt(self.view.i2s(x, y))
            cv2.circle(disp, s, 4, VIS_COLORS[v], -1, cv2.LINE_AA)
            cv2.circle(disp, s, 4, (0, 0, 0), 1, cv2.LINE_AA)
        cx, cy = self.cursor
        cv2.line(disp, (cx - 14, cy), (cx + 14, cy), (255, 255, 255), 1)
        cv2.line(disp, (cx, cy - 14), (cx, cy + 14), (255, 255, 255), 1)
        self.draw_hud(disp)
        if self.show_help:
            self.draw_help(disp)
        return disp

    def _panel(self, disp, x0, y0, x1, y1, alpha=0.5):
        ov = disp.copy()
        cv2.rectangle(ov, (x0, y0), (x1, y1), (0, 0, 0), -1)
        cv2.addWeighted(ov, alpha, disp, 1 - alpha, 0, disp)

    def draw_hud(self, disp):
        w = self.win_w
        self._panel(disp, 0, 0, w, 30, 0.55)
        f = self.files[self.idx]
        txt = (f"[{self.idx + 1}/{len(self.files)}] {f}   objetivo: "
               f"{self.names[self.cur]} ({self.cur + 1}/{len(self.names)})   "
               f"zoom {self.view.scale:.2f}x   h=ayuda")
        cv2.putText(disp, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

        a = self.frame_ann()
        x0 = w - 232
        self._panel(disp, x0, 38, w, 38 + 18 * len(self.names) + 12)
        for i, n in enumerate(self.names):
            if n in a:
                v = a[n][2]
                mark, col = VIS_MARK[v], (VIS_COLORS[v] if v > 0 else (130, 130, 130))
            else:
                mark, col = ".", (170, 170, 170)
            pre = ">" if i == self.cur else " "
            cv2.putText(disp, f"{pre}{mark} {n}", (x0 + 8, 58 + 18 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        if self.toast:
            self._panel(disp, 0, self.win_h - 28, w, self.win_h, 0.55)
            cv2.putText(disp, self.toast, (8, self.win_h - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1, cv2.LINE_AA)

    def draw_help(self, disp):
        lines = [
            "click izq        colocar (VISIBLE) y avanzar",
            "SHIFT+click izq  colocar (OCLUIDO) y avanzar",
            "a                ausente (fuera de cuadro) y avanzar",
            "u                deshacer / regresar uno",
            "TAB              cambiar objetivo sin colocar",
            "rueda            zoom en el cursor",
            "click der+arr.   paneo",
            "+ / - / f        zoom in / out / encuadrar",
            "n / ESPACIO      siguiente frame",
            "p                frame anterior",
            "r                borrar este frame",
            "s                guardar    |    q / ESC  guardar y salir",
        ]
        self._panel(disp, 30, 50, 560, 50 + 22 * len(lines) + 16, 0.78)
        for i, ln in enumerate(lines):
            cv2.putText(disp, ln, (44, 78 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (235, 235, 235), 1, cv2.LINE_AA)

    # --- persistencia ---
    def save(self, quiet=False):
        images_meta, anns = {}, {}
        for i, f in enumerate(self.files):
            d = self.ann.get(f)
            if not d or not any(v[2] > 0 for v in d.values()):
                continue
            w, h = self.sizes.get(f, (0, 0))
            if w == 0:
                im = cv2.imread(str(self.dir / f))
                if im is None:
                    continue
                h, w = im.shape[:2]
                self.sizes[f] = (w, h)
            img_id = i + 1
            images_meta[img_id] = {"file_name": f, "width": w, "height": h}
            anns[img_id] = d
        coco = annotations_to_coco(images_meta, anns, self.schema)
        Path(self.out).write_text(json.dumps(coco, indent=2))
        if not quiet:
            self.toast = f"guardado: {len(coco['annotations'])} anotaciones -> {self.out}"

    def run(self):
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win, self.win_w, self.win_h)
        cv2.setMouseCallback(self.win, self.on_mouse)
        self.load_frame()
        while True:
            cv2.imshow(self.win, self.render())
            k = cv2.waitKey(20) & 0xFF
            if k == 255:
                continue
            self.toast = ""
            if k in (ord('q'), 27):
                self.save()
                break
            elif k in (ord('n'), ord(' ')):
                self.goto(self.idx + 1)
            elif k == ord('p'):
                self.goto(self.idx - 1)
            elif k == ord('a'):
                self.mark_absent()
            elif k == ord('u'):
                self.undo()
            elif k == 9:  # TAB
                self.cur = (self.cur + 1) % len(self.names)
            elif k == ord('r'):
                self.ann[self.files[self.idx]] = {}
                self.cur = 0
            elif k in (ord('+'), ord('=')):
                self.view.zoom_at(self.win_w // 2, self.win_h // 2, 1.2)
            elif k == ord('-'):
                self.view.zoom_at(self.win_w // 2, self.win_h // 2, 1 / 1.2)
            elif k == ord('f'):
                self.view.fit()
            elif k == ord('s'):
                self.save()
            elif k == ord('h'):
                self.show_help = not self.show_help
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Anotador de keypoints local -> COCO")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="carpeta de frames a anotar")
    src.add_argument("--video", help="video del que extraer frames")
    ap.add_argument("--stride", type=int, default=15, help="extraer 1 de cada N frames (modo --video)")
    ap.add_argument("--out", default="keypoints_coco.json", help="archivo COCO de salida")
    ap.add_argument("--schema", default=None, help="JSON con {class_name, keypoints, skeleton}")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    schema = json.loads(Path(args.schema).read_text()) if args.schema else DEFAULT_SCHEMA

    if args.video:
        image_dir = Path(Path(args.video).stem + "_frames")
        n = extract_frames(Path(args.video), image_dir, args.stride)
        print(f"extraidos {n} frames (cada {args.stride}) -> {image_dir}")
    else:
        image_dir = Path(args.images)

    files = sorted(p.name for p in Path(image_dir).iterdir()
                   if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"No encontre imagenes en {image_dir}")

    print(f"{len(files)} frames | esquema '{schema['class_name']}' con "
          f"{len(schema['keypoints'])} keypoints | salida {args.out}")
    Annotator(image_dir, files, args.out, schema, args.width, args.height).run()


if __name__ == "__main__":
    main()
