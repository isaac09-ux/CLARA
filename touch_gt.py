#!/usr/bin/env python3
"""
touch_gt.py — etiquetador manual de toques (ground truth) para CLARA

Marca a mano el frame EXACTO de cada contacto con el balón en 1-2 clips, para:
  (1) entrenar el spotter de eventos que reemplace a detect_touches, y
  (2) servir de verdad-terreno en el A/B contra detect_touches.

Esto es ground truth CONFIRMADO por ti, no los auto-labels débiles de
event_labels.py. Pocos clips bien marcados > miles de labels ruidosos.

Se apoya en supervision (Roboflow): si le pasas las detecciones del balón
(--ball-csv) pinta el balón y su ESTELA sobre el video. El quiebre de la
trayectoria es la señal visual del contacto — ahí marcas el frame.
Opcional: --players-csv dibuja las cajas de jugadoras con su track id.

Controles
  espacio            play / pausa
  d / →              +1 frame          a / ←   -1 frame
  . (punto)          +10 frames        , (coma) -10 frames
  1-6                fija el tipo de toque (ver abajo)
  t / enter          marca un toque en el frame actual (con el tipo activo)
  u / backspace      borra el último toque marcado
  s                  guarda
  h                  muestra/oculta la ayuda
  q / ESC            salir (autoguarda)

Tipos:  0 toque  1 saque  2 recepción  3 colocación  4 ataque  5 bloqueo  6 defensa

Uso
  python touch_gt.py --video clip1.mp4 --ball-csv ball_clip1.csv
  # luego clip2 sobre el mismo gt:
  python touch_gt.py --video clip2.mp4 --ball-csv ball_clip2.csv --out touch_gt.json
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

try:
    import supervision as sv
    HAS_SV = True
except ImportError:
    HAS_SV = False

TYPES = {
    0: "toque", 1: "saque", 2: "recepcion", 3: "colocacion",
    4: "ataque", 5: "bloqueo", 6: "defensa",
}
BALL_COLOR = (60, 200, 255)   # ámbar (BGR)
TRACE_COLOR = (255, 210, 90)  # cian claro
PLAYER_COLOR = (60, 230, 60)  # verde lima
TOUCH_COLOR = (60, 60, 235)   # rojo


class TouchGT:
    def __init__(self, args):
        self.video = Path(args.video)
        if not self.video.exists():
            raise SystemExit(f"No existe el video: {self.video}")
        self.out = Path(args.out)
        self.csv_out = self.out.with_suffix(".csv")
        self.view = args.view
        self.trace_len = args.trace_len

        # --- metadata del video ---
        if HAS_SV:
            info = sv.VideoInfo.from_video_path(str(self.video))
            self.fps = info.fps or 30.0
            self.total = info.total_frames or self._count_frames()
            self.W, self.H = info.width, info.height
        else:
            self.cap_meta()

        self.scale = self.view / max(self.W, self.H)

        # --- detecciones opcionales ---
        self.ball = self._load_ball(args.ball_csv) if args.ball_csv else {}
        self.players = self._load_players(args.players_csv) if args.players_csv else {}

        # --- estado ---
        self.cap = cv2.VideoCapture(str(self.video))
        self._last_read = -2
        self.cur_frame = None
        self.idx = 0
        self.playing = False
        self.active_type = 0
        self.show_help = True

        # --- ground truth (resume-safe) ---
        self.data = self._load_gt()
        self.touches = self.data.get(self.video.name, {}).get("touches", [])
        # touches: lista de dicts {frame, time_s, type}
        self._touch_frames = {t["frame"]: t for t in self.touches}

        # --- anotador de balón con supervision (con fallback) ---
        self._dot = None
        if HAS_SV and self.ball:
            try:
                # color_lookup=INDEX: sin esto, supervision >=0.22 intenta resolver el
                # color por class_id (que el balón no tiene) y revienta en annotate().
                self._dot = sv.DotAnnotator(color=sv.Color(60, 200, 255), radius=7,
                                            color_lookup=sv.ColorLookup.INDEX)
            except Exception:
                self._dot = None

        self.win = "CLARA · touch ground-truth"

    # ---------- metadata / carga ----------

    def cap_meta(self):
        cap = cv2.VideoCapture(str(self.video))
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        self.W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

    def _count_frames(self):
        cap = cv2.VideoCapture(str(self.video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n or 1

    def _load_ball(self, path):
        """CSV con columnas frame,x,y[,conf] -> dict frame -> (x,y)."""
        d = {}
        with open(path, newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                try:
                    fr = int(float(row["frame"]))
                    x = float(row["x"]); y = float(row["y"])
                except (KeyError, ValueError):
                    continue
                d[fr] = (x, y)
        print(f"↺ {len(d)} posiciones de balón cargadas")
        return d

    def _load_players(self, path):
        """CSV con columnas frame,track_id,x1,y1,x2,y2 -> dict frame -> [(tid,(x1,y1,x2,y2))]."""
        d = {}
        with open(path, newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                try:
                    fr = int(float(row["frame"]))
                    tid = int(float(row.get("track_id", -1)))
                    box = (float(row["x1"]), float(row["y1"]),
                           float(row["x2"]), float(row["y2"]))
                except (KeyError, ValueError):
                    continue
                d.setdefault(fr, []).append((tid, box))
        print(f"↺ jugadoras cargadas en {len(d)} frames")
        return d

    def _load_gt(self):
        if self.out.exists():
            try:
                data = json.loads(self.out.read_text())
                n = len(data.get(self.video.name, {}).get("touches", []))
                if n:
                    print(f"↺ Recuperé {n} toques de {self.out} para este clip")
                return data
            except Exception as e:
                print(f"⚠ No pude leer {self.out} ({e}); empiezo de cero.")
        return {}

    # ---------- persistencia ----------

    def save(self):
        self.touches.sort(key=lambda t: t["frame"])
        self.data[self.video.name] = {
            "fps": self.fps,
            "total_frames": self.total,
            "width": self.W,
            "height": self.H,
            "touches": self.touches,
        }
        tmp = self.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2))
        tmp.replace(self.out)

        # CSV plano de todos los clips
        with open(self.csv_out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["video", "frame", "time_s", "type"])
            for vid, blk in self.data.items():
                for t in blk.get("touches", []):
                    w.writerow([vid, t["frame"], f"{t['time_s']:.3f}", t["type"]])

        print(f"✓ {len(self.touches)} toques en este clip -> {self.out} (+ {self.csv_out.name})")

    # ---------- frames ----------

    def _get_frame(self, idx):
        idx = max(0, min(idx, self.total - 1))
        if idx == self._last_read + 1:
            ok, frame = self.cap.read()
        else:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = self.cap.read()
        self._last_read = idx
        if not ok or frame is None:
            return np.zeros((self.H, self.W, 3), dtype=np.uint8)
        return frame

    # ---------- marcado ----------

    def mark(self):
        if self.idx in self._touch_frames:
            return  # ya hay uno en este frame
        t = {"frame": self.idx, "time_s": self.idx / self.fps, "type": TYPES[self.active_type]}
        self.touches.append(t)
        self._touch_frames[self.idx] = t

    def undo(self):
        if not self.touches:
            return
        last = max(self.touches, key=lambda t: t["frame"])
        self.touches.remove(last)
        self._touch_frames.pop(last["frame"], None)

    # ---------- render ----------

    def _render(self):
        frame = self.cur_frame.copy()

        # estela del balón (manual: robusta ante saltos)
        if self.ball:
            pts = []
            for f in range(max(0, self.idx - self.trace_len), self.idx + 1):
                if f in self.ball:
                    pts.append(self.ball[f])
            if len(pts) >= 2:
                arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [arr], False, TRACE_COLOR, 2, cv2.LINE_AA)
            # punto actual del balón
            if self.idx in self.ball:
                bx, by = self.ball[self.idx]
                drawn = False
                if self._dot is not None:
                    try:
                        dets = sv.Detections(
                            xyxy=np.array([[bx - 1, by - 1, bx + 1, by + 1]], dtype=float))
                        frame = self._dot.annotate(scene=frame, detections=dets)
                        drawn = True
                    except Exception:
                        self._dot = None   # cae a cv2.circle de aquí en adelante
                if not drawn:
                    cv2.circle(frame, (int(bx), int(by)), 7, BALL_COLOR, -1)

        # jugadoras
        for tid, (x1, y1, x2, y2) in self.players.get(self.idx, []):
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), PLAYER_COLOR, 2)
            cv2.putText(frame, str(tid), (int(x1), int(y1) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, PLAYER_COLOR, 1, cv2.LINE_AA)

        disp = cv2.resize(frame, None, fx=self.scale, fy=self.scale,
                          interpolation=cv2.INTER_AREA)
        disp = self._draw_hud(disp)
        cv2.imshow(self.win, disp)

    def _draw_hud(self, disp):
        h, w = disp.shape[:2]

        # banner si este frame tiene un toque marcado
        if self.idx in self._touch_frames:
            cv2.rectangle(disp, (0, 0), (w, h), TOUCH_COLOR, 6)
            tag = self._touch_frames[self.idx]["type"]
            cv2.putText(disp, f"# TOQUE: {tag}", (12, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, TOUCH_COLOR, 2, cv2.LINE_AA)

        # barra superior
        bar = disp.copy()
        cv2.rectangle(bar, (0, 0), (w, 34), (20, 20, 20), -1)
        disp = cv2.addWeighted(bar, 0.75, disp, 0.25, 0)
        st = (f"f {self.idx}/{self.total - 1}   {self.idx / self.fps:5.2f}s   "
              f"tipo: {TYPES[self.active_type]}   toques: {len(self.touches)}   "
              f"{'▶' if self.playing else 'II'}")
        cv2.putText(disp, st, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (240, 240, 240), 1, cv2.LINE_AA)

        # timeline abajo con marcas de toques + cursor
        ty = h - 22
        cv2.line(disp, (10, ty), (w - 10, ty), (90, 90, 90), 2)
        span = max(1, self.total - 1)
        for t in self.touches:
            tx = int(10 + (w - 20) * t["frame"] / span)
            cv2.line(disp, (tx, ty - 7), (tx, ty + 7), TOUCH_COLOR, 2)
        cx = int(10 + (w - 20) * self.idx / span)
        cv2.line(disp, (cx, ty - 11), (cx, ty + 11), (240, 240, 240), 2)

        if self.show_help:
            lines = [
                "espacio play/pausa   a/d +-1   ,/. +-10",
                "1-6 tipo   t/enter marca   u/backspace borra",
                "s guarda   h ayuda   q/ESC salir",
            ]
            y = h - 44 - 18 * (len(lines) - 1)
            for ln in lines:
                cv2.rectangle(disp, (6, y - 14), (8 + 7 * len(ln), y + 4), (20, 20, 20), -1)
                cv2.putText(disp, ln, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (200, 200, 200), 1, cv2.LINE_AA)
                y += 18
        return disp

    # ---------- loop ----------

    def run(self):
        if not HAS_SV:
            print("⚠ supervision no está instalado (pip install supervision). "
                  "Sigo sin overlays avanzados del balón.")
        cv2.namedWindow(self.win, cv2.WINDOW_AUTOSIZE)
        self.cur_frame = self._get_frame(self.idx)
        print("Listo. h para ayuda, q para salir.")

        while True:
            self._render()
            delay = max(1, int(1000 / self.fps)) if self.playing else 20
            k = cv2.waitKeyEx(delay)

            if self.playing and k == -1:
                if self.idx < self.total - 1:
                    self.idx += 1
                    self.cur_frame = self._get_frame(self.idx)
                else:
                    self.playing = False
                continue
            if k == -1:
                continue

            kc = k & 0xFF
            moved = False
            if kc == ord(" "):
                self.playing = not self.playing
            elif kc in (ord("d"),) or k in (65363, 2555904):  # → +1
                self.idx = min(self.total - 1, self.idx + 1); moved = True
            elif kc in (ord("a"),) or k in (65361, 2424832):  # ← -1
                self.idx = max(0, self.idx - 1); moved = True
            elif kc == ord("."):
                self.idx = min(self.total - 1, self.idx + 10); moved = True
            elif kc == ord(","):
                self.idx = max(0, self.idx - 10); moved = True
            elif ord("0") <= kc <= ord("6"):
                self.active_type = kc - ord("0")
            elif kc in (ord("t"), 13):  # t / enter
                self.mark()
            elif kc in (ord("u"), 8, 127, 255):
                self.undo()
            elif kc == ord("s"):
                self.save()
            elif kc == ord("h"):
                self.show_help = not self.show_help
            elif kc in (ord("q"), 27):
                break

            if moved:
                self.playing = False
                self.cur_frame = self._get_frame(self.idx)

        self.save()
        self.cap.release()
        cv2.destroyAllWindows()
        print("Hasta luego.")


def main():
    ap = argparse.ArgumentParser(description="Etiquetador manual de toques (GT) — CLARA")
    ap.add_argument("--video", required=True, help="clip a etiquetar")
    ap.add_argument("--out", default="touch_gt.json",
                    help="ground truth de salida; acumula varios clips (default: touch_gt.json)")
    ap.add_argument("--ball-csv", default=None,
                    help="detecciones del balón (frame,x,y[,conf]) para la estela con supervision")
    ap.add_argument("--players-csv", default=None,
                    help="cajas de jugadoras (frame,track_id,x1,y1,x2,y2) para atribución visual")
    ap.add_argument("--trace-len", type=int, default=30,
                    help="largo de la estela del balón en frames (default: 30)")
    ap.add_argument("--view", type=int, default=1280,
                    help="tamaño del lado mayor en pantalla (default: 1280)")
    args = ap.parse_args()

    TouchGT(args).run()


if __name__ == "__main__":
    main()
