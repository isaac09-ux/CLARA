#!/usr/bin/env python3
"""
dorsal_annotator.py - Anotador de números de dorsal (OpenCV).

DOS MODOS:

  (A) MANUAL (--images / --video): dibujas la caja sobre el dorsal y tecleas el
      número. Salida {file: [{bbox, label}]}.

  (B) POR TRACKS (--tracks raw_tracks.json --video clip.mp4): RÁPIDO. Reusa las
      cajas que CLARA ya detectó. Navega TRACK por track (un jugador = un
      número), te muestra al jugador en su mejor frame con la caja resaltada y
      la sugerencia del OCR pre-cargada. Solo TECLEAS el número y Enter (o
      aceptas la sugerencia). Sin dibujar, sin clics. Una decisión por track →
      el número se propaga a todos sus frames. Salida {track_id: number}
      (number = -1 si no se ve / ilegible).

Uso (modo rápido, recomendado):
    python dorsal_annotator.py --tracks out/Test1/raw_tracks.json \\
        --video out/Test1_clip_1080.mp4 --scale 1.5 \\
        --suggest out/Test1/jersey_numbers_Test1.json \\
        --out data/dorsales/labels.json --export-crops data/dorsales/crops

Uso (modo manual clásico):
    python dorsal_annotator.py --images ./frames --out dorsales.json
    python dorsal_annotator.py --video partido.mp4 --stride 15 --out dorsales.json

Controles MODO TRACKS:
    0-9               teclear el número
    ENTER             aceptar (si está vacío, acepta la sugerencia del OCR) y siguiente
    BACKSPACE         borrar dígito
    x                 sin número visible / ilegible (-1) y siguiente
    j / k             cambiar de frame DENTRO del track (busca uno donde se vea el número)
    ESPACIO / ->      siguiente track       <- / b   track anterior
    rueda / +/-/f     zoom / encuadrar      click der+arr  paneo
    s                 guardar               q / ESC  guardar y salir
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def ipt(p):
    return (int(round(p[0])), int(round(p[1])))


# ---------------------------------------------------------------------------
# Transformacion de vista (zoom/paneo) — del kp_annotator.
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

    def focus(self, bbox, frac=0.6):
        """Encuadra (zoom + centro) sobre una caja [x0,y0,x1,y1]."""
        x0, y0, x1, y1 = bbox
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = max(x1 - x0, y1 - y0, 1.0) / frac     # la caja ocupa ~frac de la ventana
        self.scale = float(np.clip(min(self.ww, self.wh) / side, 0.05, 80.0))
        self.ox = cx - self.ww / (2 * self.scale)
        self.oy = cy - self.wh / (2 * self.scale)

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


def load_json(path):
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


# ===========================================================================
#  MODO B — Anotador POR TRACKS (rápido, reusa las detecciones de CLARA)
# ===========================================================================
class TrackAnnotator:
    def __init__(self, tracks_path, video, out_path, scale, suggest_path,
                 export_crops, win_w, win_h, min_obs=3):
        raw = load_json(tracks_path)
        self.scale_coords = float(scale)
        self.out = out_path
        self.export_crops = export_crops
        self.win = "dorsal_annotator [tracks]"
        self.win_w, self.win_h = win_w, win_h

        # Sugerencias del OCR: {tid: number}
        sj = load_json(suggest_path) if suggest_path else {}
        self.suggest = {k: v.get("number") for k, v in sj.get("numbers", {}).items()} \
            if "numbers" in sj else {}

        # Construir tracks: por cada uno, sus (frame, bbox); el "mejor" frame =
        # la caja más grande (jugador más cerca/grande → número más legible).
        self.tracks = []
        for tid, seq in raw.items():
            if not isinstance(seq, list):
                continue
            obs = [(int(it["frame"]), it["bbox"]) for it in seq
                   if it.get("bbox") and it.get("frame") is not None]
            if len(obs) < min_obs:
                continue
            obs.sort(key=lambda fb: fb[0])
            self.tracks.append({"tid": tid, "obs": obs})  # views/fi -> _precache
        # ordenar por primera aparición
        self.tracks.sort(key=lambda t: t["obs"][0][0])

        self.labels = load_json(out_path)          # {tid: number}  (resume)
        self.ti = self._first_unlabeled()
        self.text = ""
        self.cursor = (0, 0)
        self._pan = None
        self.toast = ""
        self.cap = cv2.VideoCapture(str(video))
        if not self.cap.isOpened():
            raise SystemExit(f"No pude abrir el video: {video}")
        self.video = video
        self.img = None
        self.view = None

    def _first_unlabeled(self):
        for i, t in enumerate(self.tracks):
            if t["tid"] not in self.labels:
                return i
        return 0

    def cur(self):
        return self.tracks[self.ti]

    def _precache(self, max_views=4, pad=0.40, max_disp=560):
        """Lee el video UNA vez y guarda en memoria, por track, recortes de
        contexto (jugador + margen) de ~4 frames. Así la navegación no hace
        seeks (que es lo que trababa)."""
        need = {}   # frame_idx -> [(track, slot, bbox720)]
        for t in self.tracks:
            obs = t["obs"]
            areas = [(b[2]-b[0])*(b[3]-b[1]) for _, b in obs]
            picks = [int(np.argmax(areas))]                       # mayor área 1°
            for s in np.linspace(0, len(obs)-1, max_views).round().astype(int):
                if int(s) not in picks:
                    picks.append(int(s))
            t["picks"] = picks[:max_views]
            t["views"] = [None]*len(t["picks"])
            for slot, oi in enumerate(t["picks"]):
                need.setdefault(obs[oi][0], []).append((t, slot, obs[oi][1]))
        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        s = self.scale_coords
        fidx = 0
        print("precargando crops (una pasada al video)...")
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            for t, slot, bb in need.get(fidx, []):
                H, W = frame.shape[:2]
                x0, y0, x1, y1 = bb[0]*s, bb[1]*s, bb[2]*s, bb[3]*s
                px, py = (x1-x0)*pad, (y1-y0)*pad
                crop = frame[int(max(0, y0-py)):int(min(H, y1+py)),
                             int(max(0, x0-px)):int(min(W, x1+px))].copy()
                if crop.size:
                    ch, cw = crop.shape[:2]
                    sc = min(max_disp/max(ch, cw, 1), 4.0)
                    if sc > 1:
                        crop = cv2.resize(crop, (int(cw*sc), int(ch*sc)),
                                          interpolation=cv2.INTER_CUBIC)
                    t["views"][slot] = (fidx, crop)
            fidx += 1
            if fidx % 1500 == 0:
                print(f"  {100*fidx/total:.0f}%")
        for t in self.tracks:
            t["views"] = [v for v in t["views"] if v is not None]
            if not t["views"]:
                t["views"] = [(0, np.zeros((120, 80, 3), np.uint8))]
            t["fi"] = 0
        print(f"precache listo: {len(self.tracks)} tracks.")

    def load_frame(self):
        t = self.cur()
        crop = t["views"][t["fi"]][1]
        self.img = crop
        h, w = crop.shape[:2]
        self.view = View(w, h, self.win_w, self.win_h)
        self.view.fit()
        if t["tid"] in self.labels:
            n = self.labels[t["tid"]]
            self.text = "" if n == -1 else str(n)
        else:
            sug = self.suggest.get(t["tid"])
            self.text = str(sug) if sug not in (None, -1) else ""

    # --- navegacion ---
    def goto_track(self, i):
        self.ti = int(np.clip(i, 0, len(self.tracks) - 1))
        self.load_frame()
        self.save(quiet=True)

    def next_unlabeled(self):
        for off in range(1, len(self.tracks) + 1):
            i = (self.ti + off) % len(self.tracks)
            if self.tracks[i]["tid"] not in self.labels:
                self.goto_track(i)
                return
        self.goto_track((self.ti + 1) % len(self.tracks))

    def cycle_frame(self, d):
        t = self.cur()
        t["fi"] = (t["fi"] + d) % len(t["views"])
        self.load_frame()

    def set_label(self, number):
        self.labels[self.cur()["tid"]] = int(number)
        self.save(quiet=True)
        self.next_unlabeled()

    # --- mouse (solo zoom/paneo; la anotacion es por teclado) ---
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

    # --- render ---
    def render(self):
        disp = cv2.warpAffine(self.img, self.view.matrix(), (self.win_w, self.win_h))
        t = self.cur()
        box_txt = f"#{self.text}_" if self.text else "#_"
        x = self.win_w // 2 - 95
        cv2.rectangle(disp, (x, 60), (x + 190, 112), (0, 0, 0), -1)
        cv2.putText(disp, box_txt, (x + 12, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 215, 255), 3, cv2.LINE_AA)
        self.draw_hud(disp, self.suggest.get(t["tid"]), t["tid"] in self.labels)
        return disp

    def _panel(self, disp, x0, y0, x1, y1, alpha=0.55):
        ov = disp.copy()
        cv2.rectangle(ov, (x0, y0), (x1, y1), (0, 0, 0), -1)
        cv2.addWeighted(ov, alpha, disp, 1 - alpha, 0, disp)

    def draw_hud(self, disp, sug, labeled):
        w = self.win_w
        self._panel(disp, 0, 0, w, 52)
        t = self.cur()
        done = len(self.labels)
        fr = t["views"][t["fi"]][0]
        cv2.putText(disp, f"Track {self.ti + 1}/{len(self.tracks)} (id {t['tid']})  "
                    f"vista {t['fi'] + 1}/{len(t['views'])} (#{fr})   "
                    f"ETIQUETADOS: {done}/{len(self.tracks)}",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        sug_txt = f"sugerencia OCR: #{sug}" if sug not in (None, -1) else "sugerencia OCR: (ninguna)"
        st = "  [YA ETIQUETADO]" if labeled else ""
        cv2.putText(disp, sug_txt + st + "   |  0-9 teclea · ENTER acepta · x ilegible · "
                    "j/k otro frame · ESPACIO siguiente",
                    (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 230, 150), 1, cv2.LINE_AA)
        if self.toast:
            self._panel(disp, 0, self.win_h - 28, w, self.win_h)
            cv2.putText(disp, self.toast, (8, self.win_h - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1, cv2.LINE_AA)

    # --- persistencia ---
    def save(self, quiet=False):
        Path(self.out).parent.mkdir(parents=True, exist_ok=True)
        Path(self.out).write_text(json.dumps(self.labels, indent=2))
        if not quiet:
            n_ok = sum(1 for v in self.labels.values() if v != -1)
            self.toast = f"guardado: {len(self.labels)} tracks ({n_ok} con número) -> {self.out}"

    def do_export_crops(self):
        """Escribe crops por track etiquetado: {export}/{number}/{tid}_{i}.jpg
        (number=-1 -> carpeta 'ilegible'). Para fine-tune de PARSeq/legibilidad."""
        if not self.export_crops:
            return
        import sys
        sys.path.insert(0, "src")
        try:
            from jersey_id import torso_crop
        except Exception:
            torso_crop = lambda f, b: f[int(b[1]):int(b[3]), int(b[0]):int(b[2])]
        root = Path(self.export_crops)
        n = 0
        for t in self.tracks:
            if t["tid"] not in self.labels:
                continue
            num = self.labels[t["tid"]]
            sub = "ilegible" if num == -1 else str(num)
            d = root / sub
            d.mkdir(parents=True, exist_ok=True)
            s = self.scale_coords
            # muestrear hasta 8 frames del track
            idxs = np.linspace(0, len(t["obs"]) - 1, min(8, len(t["obs"]))).round().astype(int)
            for j in idxs:
                fr, bb = t["obs"][j]
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
                ok, img = self.cap.read()
                if not ok:
                    continue
                crop = torso_crop(img, [bb[0]*s, bb[1]*s, bb[2]*s, bb[3]*s])
                if crop is None or crop.size == 0:
                    continue
                cv2.imwrite(str(d / f"{t['tid']}_{fr}.jpg"), crop)
                n += 1
        print(f"[export] {n} crops -> {root}")

    def run(self):
        if not self.tracks:
            raise SystemExit("No hay tracks con suficientes observaciones.")
        self._precache()
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win, self.win_w, self.win_h)
        cv2.setMouseCallback(self.win, self.on_mouse)
        self.load_frame()
        print(f"{len(self.tracks)} tracks para etiquetar. Teclea el número y ENTER.")
        while True:
            cv2.imshow(self.win, self.render())
            k = cv2.waitKeyEx(20)
            if k == -1:
                continue
            key = k & 0xFF
            self.toast = ""
            if key in (ord('q'), 27):
                self.save()
                self.do_export_crops()
                break
            elif ord('0') <= key <= ord('9'):
                if len(self.text) < 2:
                    self.text += chr(key)
            elif key == 8:                      # backspace
                self.text = self.text[:-1]
            elif key in (13, 10):               # ENTER
                val = self.text.strip()
                if not val and self.suggest.get(self.cur()["tid"]) not in (None, -1):
                    val = str(self.suggest[self.cur()["tid"]])
                if val:
                    self.set_label(int(val))
            elif key == ord('x'):               # ilegible / sin número
                self.set_label(-1)
            elif key == ord('j'):
                self.cycle_frame(+1)
            elif key == ord('k'):
                self.cycle_frame(-1)
            elif key in (ord(' '),) or k in (2555904,):   # espacio / flecha der
                self.goto_track(self.ti + 1)
            elif key in (ord('b'),) or k in (2424832,):   # b / flecha izq
                self.goto_track(self.ti - 1)
            elif key in (ord('+'), ord('=')):
                self.view.zoom_at(self.win_w // 2, self.win_h // 2, 1.2)
            elif key == ord('-'):
                self.view.zoom_at(self.win_w // 2, self.win_h // 2, 1 / 1.2)
            elif key == ord('f'):
                self.view.fit()
            elif key == ord('s'):
                self.save()
        self.cap.release()
        cv2.destroyAllWindows()


# ===========================================================================
#  MODO A — Manual (el tuyo): dibujar caja + teclear número
# ===========================================================================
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


class DorsalAnnotator:
    def __init__(self, image_dir, files, out_path, win_w, win_h):
        self.dir = Path(image_dir)
        self.files = files
        self.out = out_path
        self.win = "dorsal_annotator"
        self.win_w, self.win_h = win_w, win_h
        self.idx = 0
        self.cursor = (0, 0)
        self._pan = None
        self.is_drawing = False
        self.start_pt = None
        self.current_pt = None
        self.is_typing = False
        self.current_text = ""
        self.temp_bbox = None
        self.toast = ""
        self.ann = load_json(out_path)
        self.img = None
        self.view = None

    def frame_anns(self):
        return self.ann.setdefault(self.files[self.idx], [])

    def load_frame(self):
        f = self.files[self.idx]
        img = cv2.imread(str(self.dir / f))
        if img is None:
            self.img = np.zeros((self.win_h, self.win_w, 3), np.uint8)
            self.view = View(self.win_w, self.win_h, self.win_w, self.win_h)
            return
        self.img = img
        h, w = img.shape[:2]
        self.view = View(w, h, self.win_w, self.win_h)

    def goto(self, new_idx):
        if self.is_typing:
            return
        self.idx = int(np.clip(new_idx, 0, len(self.files) - 1))
        self.load_frame()
        self.save(quiet=True)

    def on_mouse(self, event, x, y, flags, _):
        self.cursor = (x, y)
        if self.is_typing:
            return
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
            self.is_drawing = True
            self.start_pt = self.view.s2i(x, y)
            self.current_pt = self.start_pt
        elif event == cv2.EVENT_MOUSEMOVE and self.is_drawing:
            self.current_pt = self.view.s2i(x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.is_drawing:
            self.is_drawing = False
            self.current_pt = self.view.s2i(x, y)
            x0, y0 = self.start_pt
            x1, y1 = self.current_pt
            if abs(x1 - x0) > 5 and abs(y1 - y0) > 5:
                self.temp_bbox = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                self.is_typing = True
                self.current_text = ""

    def render(self):
        disp = cv2.warpAffine(self.img, self.view.matrix(), (self.win_w, self.win_h))
        for obj in self.frame_anns():
            bx, by, bw, bh = obj["bbox"]
            p1 = ipt(self.view.i2s(bx, by))
            p2 = ipt(self.view.i2s(bx + bw, by + bh))
            cv2.rectangle(disp, p1, p2, (0, 255, 0), 2)
            cv2.putText(disp, obj["label"], (p1[0], max(0, p1[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if self.is_drawing and self.start_pt and self.current_pt:
            cv2.rectangle(disp, ipt(self.view.i2s(*self.start_pt)),
                          ipt(self.view.i2s(*self.current_pt)), (0, 165, 255), 1, cv2.LINE_AA)
        if self.is_typing and self.temp_bbox:
            p1 = ipt(self.view.i2s(self.temp_bbox[0], self.temp_bbox[1]))
            p2 = ipt(self.view.i2s(self.temp_bbox[2], self.temp_bbox[3]))
            cv2.rectangle(disp, p1, p2, (0, 215, 255), 2)
            cv2.rectangle(disp, (p1[0], p1[1] - 30), (p1[0] + 150, p1[1]), (0, 0, 0), -1)
            cv2.putText(disp, f"Dorsal: {self.current_text}_", (p1[0] + 5, p1[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)
        cx, cy = self.cursor
        cv2.line(disp, (cx - 14, cy), (cx + 14, cy), (255, 255, 255), 1)
        cv2.line(disp, (cx, cy - 14), (cx, cy + 14), (255, 255, 255), 1)
        w = self.win_w
        ov = disp.copy()
        cv2.rectangle(ov, (0, 0), (w, 30), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.55, disp, 0.45, 0, disp)
        cv2.putText(disp, f"[{self.idx + 1}/{len(self.files)}] {self.files[self.idx]} | "
                    f"anotaciones: {len(self.frame_anns())}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return disp

    def save(self, quiet=False):
        clean = {k: v for k, v in self.ann.items() if len(v) > 0}
        Path(self.out).write_text(json.dumps(clean, indent=2))
        if not quiet:
            self.toast = "guardado"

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
            if self.is_typing:
                if k in (13, 10):
                    if self.current_text.strip():
                        xmin, ymin, xmax, ymax = self.temp_bbox
                        self.frame_anns().append({
                            "bbox": [round(xmin, 1), round(ymin, 1),
                                     round(xmax - xmin, 1), round(ymax - ymin, 1)],
                            "label": self.current_text.strip()})
                    self.is_typing = False
                elif k == 27:
                    self.is_typing = False
                elif k == 8:
                    self.current_text = self.current_text[:-1]
                elif 32 <= k <= 126:
                    self.current_text += chr(k)
                continue
            if k in (ord('q'), 27):
                self.save()
                break
            elif k in (ord('n'), ord(' ')):
                self.goto(self.idx + 1)
            elif k == ord('p'):
                self.goto(self.idx - 1)
            elif k == ord('r'):
                self.ann[self.files[self.idx]] = []
            elif k in (ord('+'), ord('=')):
                self.view.zoom_at(self.win_w // 2, self.win_h // 2, 1.2)
            elif k == ord('-'):
                self.view.zoom_at(self.win_w // 2, self.win_h // 2, 1 / 1.2)
            elif k == ord('f'):
                self.view.fit()
            elif k == ord('s'):
                self.save()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Anotador de dorsales (manual o por tracks)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="[manual] carpeta de frames")
    src.add_argument("--video", help="[manual] video del que extraer frames; "
                                     "[tracks] el video fuente de los crops")
    # --tracks NO va en el grupo: el modo tracks usa --tracks + --video juntos.
    ap.add_argument("--tracks", help="[tracks] raw_tracks.json de CLARA (modo rápido); "
                                     "úsalo junto con --video (el video fuente)")
    ap.add_argument("--stride", type=int, default=15, help="[manual --video] 1 de cada N frames")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="[tracks] factor coords-track -> video (1.5 si tracks 720p y video 1080p)")
    ap.add_argument("--suggest", default=None, help="[tracks] jersey_numbers JSON con sugerencias del OCR")
    ap.add_argument("--export-crops", default=None, help="[tracks] carpeta para exportar crops etiquetados")
    ap.add_argument("--out", default="dorsales.json", help="JSON de salida")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    # MODO B — por tracks (rápido)
    if args.tracks:
        if not args.video:
            raise SystemExit("--tracks requiere --video (el video fuente de los crops).")
        TrackAnnotator(args.tracks, args.video, args.out, args.scale, args.suggest,
                       args.export_crops, args.width, args.height).run()
        return

    # MODO A — manual
    if args.video:
        image_dir = Path(Path(args.video).stem + "_frames")
        n = extract_frames(Path(args.video), image_dir, args.stride)
        print(f"Extraidos {n} frames -> {image_dir}")
    else:
        image_dir = Path(args.images)
    files = sorted(p.name for p in Path(image_dir).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"No encontre imagenes en {image_dir}")
    print(f"{len(files)} frames listos. Salida: {args.out}")
    DorsalAnnotator(image_dir, files, args.out, args.width, args.height).run()


if __name__ == "__main__":
    main()
