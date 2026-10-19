"""
mira.py — Calibrador manual de cancha de CLARA (porteo nativo de MIRA).
========================================================================

MIRA era la interfaz web (Next.js) de Las Chispas; su Fase 1 es un calibrador
de cancha. Esto la PORTEA a Python/OpenCV e INTEGRA en CLARA, para calibrar y
analizar en un solo terminal (sin Node, sin segundo proceso).

Qué conserva de MIRA:
  • Marcas FLEXIBLES: 4 esquinas, o puntos internos conocidos (intersecciones
    de líneas de ataque/central con las bandas, medios de fondo) cuando alguna
    esquina no se ve. Con 4 puntos → homografía exacta; con 5+ → mínimos
    cuadrados (cv2.findHomography), más robusto al ruido de marcado.
  • LUPA con zoom para clavar el píxel exacto.
  • Arrastre y flechas (1 px; Shift = 10 px) para afinar.
  • Verificación EN VIVO: dibuja la cancha proyectada en cian sobre el frame.
  • Exporta cal.json EXACTO que come clara.py.

Diferencia clave vs la MIRA web (que quedó desactualizada): usa la convención
de cancha CANÓNICA de CLARA (la misma de setup_calibration / calibrate_assisted
/ court_segmentation): cercana_izq→(0,ch), cercana_der→(cw,ch), lejana_der→
(cw,0), lejana_izq→(0,0). La web mapeaba transpuesto (un bug histórico ya
corregido en el motor), que el gate geométrico de CLARA rechazaría.

Uso directo:
    python src/mira.py video.mp4 --out cal.json
    python src/mira.py video.mp4 --half-court --net-side far --frame 120

Integrado en CLARA (un solo terminal):
    python src/clara.py video.mp4 --calibrate --ball-detector vballnet ...
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

DEFAULT_PPM = 40
GRAB_RADIUS = 22          # px (coords ESCALADAS de la UI) para agarrar una marca
LUPA_SIZE = 180           # lado del recuadro de la lupa (px de pantalla)
LUPA_ZOOM = 5             # aumento de la lupa

# Orden estricto de esquinas de CLARA (el de los puntos de referencia).
CORNER_NAMES = ["cercana_izq", "cercana_der", "lejana_der", "lejana_izq"]
# Winding CANÓNICO [TL,TR,BR,BL] para `pixel_corners` del cal.json — igual que
# canonical_corners del gate y que los generadores SAM/keypoints (lejana=arriba,
# cercana=abajo). El gate de reproyección rechaza el orden inverso.
PIXEL_CORNER_ORDER = ["lejana_izq", "lejana_der", "cercana_der", "cercana_izq"]


# ── Puntos de referencia ────────────────────────────────────────────────
# (s,t) normalizados: s = banda izq(0)→der(1) [ancho 9 m]; t = línea cercana(0)
# →lejana(1) [fondo]. `corner` = índice 0..3 si la marca ES una esquina, o None.
# Mapeo CANÓNICO a espacio-cancha (px): court_x = s·cw ; court_y = (1−t)·ch
# (t=0 cercana → y=ch ; t=1 lejana → y=0), idéntico al dst de setup_calibration.
def _rp(id, label, short, s, t, corner=None):
    return {"id": id, "label": label, "short": short, "s": s, "t": t,
            "corner": corner}

REFERENCE_POINTS_FULL = [
    _rp("cercana_izq", "Cercana izquierda", "1", 0, 0, 0),
    _rp("cercana_der", "Cercana derecha", "2", 1, 0, 1),
    _rp("lejana_der", "Lejana derecha", "3", 1, 1, 2),
    _rp("lejana_izq", "Lejana izquierda", "4", 0, 1, 3),
    _rp("ataque_cerca_izq", "Ataque (cerca) x banda izq.", "Aci", 0, 1 / 3),
    _rp("ataque_cerca_der", "Ataque (cerca) x banda der.", "Acd", 1, 1 / 3),
    _rp("ataque_lejos_izq", "Ataque (lejos) x banda izq.", "Ali", 0, 2 / 3),
    _rp("ataque_lejos_der", "Ataque (lejos) x banda der.", "Ald", 1, 2 / 3),
    _rp("central_izq", "Central x banda izq.", "Ci", 0, 1 / 2),
    _rp("central_der", "Central x banda der.", "Cd", 1, 1 / 2),
    _rp("fondo_cercano_medio", "Medio fondo cercano", "Fc", 1 / 2, 0),
    _rp("fondo_lejano_medio", "Medio fondo lejano", "Fl", 1 / 2, 1),
]

REFERENCE_POINTS_HALF = [
    _rp("cercana_izq", "Cercana izquierda (red)", "1", 0, 0, 0),
    _rp("cercana_der", "Cercana derecha (red)", "2", 1, 0, 1),
    _rp("lejana_der", "Lejana derecha (fondo)", "3", 1, 1, 2),
    _rp("lejana_izq", "Lejana izquierda (fondo)", "4", 0, 1, 3),
    _rp("ataque_izq", "Ataque x banda izq.", "Ai", 0, 1 / 3),
    _rp("ataque_der", "Ataque x banda der.", "Ad", 1, 1 / 3),
    _rp("red_medio", "Medio de la red", "R", 1 / 2, 0),
    _rp("fondo_lejano_medio", "Medio del fondo", "F", 1 / 2, 1),
]

# Media cancha: la RED puede estar en CUALQUIERA de los 4 lados de la imagen.
# El scouting real se graba casi siempre DESDE LAS GRADAS (vista LATERAL): la
# red queda a la IZQUIERDA o DERECHA del encuadre. No es solo etiquetas: la
# línea de ataque va a 3 m DE LA RED (lateral → se ve ~vertical, s constante)
# y el mapeo (s,t)→cancha se ROTA para que la red caiga en y=0 del espacio-
# cancha (salvo "near", que conserva la convención histórica net_y=ch).
REFERENCE_POINTS_HALF_FAR = [
    _rp("cercana_izq", "Fondo x banda izq. (abajo-izq)", "1", 0, 0, 0),
    _rp("cercana_der", "Fondo x banda der. (abajo-der)", "2", 1, 0, 1),
    _rp("lejana_der", "RED x banda der. (arriba-der)", "3", 1, 1, 2),
    _rp("lejana_izq", "RED x banda izq. (arriba-izq)", "4", 0, 1, 3),
    _rp("ataque_izq", "Ataque x banda izq.", "Ai", 0, 2 / 3),
    _rp("ataque_der", "Ataque x banda der.", "Ad", 1, 2 / 3),
    _rp("red_medio", "Medio de la red", "R", 1 / 2, 1),
    _rp("fondo_medio", "Medio del fondo", "F", 1 / 2, 0),
]

REFERENCE_POINTS_HALF_LEFT = [
    _rp("cercana_izq", "RED x banda cercana (abajo-izq)", "1", 0, 0, 0),
    _rp("cercana_der", "Fondo x banda cercana (abajo-der)", "2", 1, 0, 1),
    _rp("lejana_der", "Fondo x banda lejana (arriba-der)", "3", 1, 1, 2),
    _rp("lejana_izq", "RED x banda lejana (arriba-izq)", "4", 0, 1, 3),
    _rp("ataque_cerca", "Ataque x banda cercana", "Ac", 1 / 3, 0),
    _rp("ataque_lejos", "Ataque x banda lejana", "Al", 1 / 3, 1),
    _rp("red_medio", "Medio de la red", "R", 0, 1 / 2),
    _rp("fondo_medio", "Medio del fondo", "F", 1, 1 / 2),
]

REFERENCE_POINTS_HALF_RIGHT = [
    _rp("cercana_izq", "Fondo x banda cercana (abajo-izq)", "1", 0, 0, 0),
    _rp("cercana_der", "RED x banda cercana (abajo-der)", "2", 1, 0, 1),
    _rp("lejana_der", "RED x banda lejana (arriba-der)", "3", 1, 1, 2),
    _rp("lejana_izq", "Fondo x banda lejana (arriba-izq)", "4", 0, 1, 3),
    _rp("ataque_cerca", "Ataque x banda cercana", "Ac", 2 / 3, 0),
    _rp("ataque_lejos", "Ataque x banda lejana", "Al", 2 / 3, 1),
    _rp("red_medio", "Medio de la red", "R", 1, 1 / 2),
    _rp("fondo_medio", "Medio del fondo", "F", 0, 1 / 2),
]

_HALF_CATALOGS = {"near": REFERENCE_POINTS_HALF,
                  "far": REFERENCE_POINTS_HALF_FAR,
                  "left": REFERENCE_POINTS_HALF_LEFT,
                  "right": REFERENCE_POINTS_HALF_RIGHT}


def reference_points(half_court=False, net_side="near"):
    if not half_court:
        return REFERENCE_POINTS_FULL
    return _HALF_CATALOGS.get(net_side, REFERENCE_POINTS_HALF)


def court_uv(s, t, ppm=DEFAULT_PPM, half_court=False, net_side="near"):
    """Coordenada en espacio-cancha (px) de una posición normalizada (s,t),
    en la convención CANÓNICA de CLARA. Con red LATERAL (left/right) el mapeo
    se ROTA (rotación propia, det>0 — nunca reflexión) para que la red caiga
    en y=0 del espacio-cancha."""
    cw = 9 * ppm
    ch = (9 if half_court else 18) * ppm
    if half_court and net_side == "left":
        return [(1.0 - t) * cw, s * ch]
    if half_court and net_side == "right":
        return [t * cw, (1.0 - s) * ch]
    return [s * cw, (1.0 - t) * ch]


def pixel_corner_order(half_court=False, net_side="near"):
    """Ids de esquina cuyo mapeo produce el winding CANÓNICO [court TL, TR,
    BR, BL] que exige el gate. Con los mapeos rotados (red lateral) el id de
    imagen que cae en cada esquina de cancha cambia."""
    if not half_court or net_side in ("near", "far"):
        return PIXEL_CORNER_ORDER
    if net_side == "left":
        return ["lejana_izq", "cercana_izq", "cercana_der", "lejana_der"]
    return ["cercana_der", "lejana_der", "lejana_izq", "cercana_izq"]


# ============================================================
#  CONSTRUCCIÓN DEL cal.json
# ============================================================
def build_calibration(marks, frame_shape, half_court=False,
                      video_reference="video.mp4", ppm=DEFAULT_PPM,
                      net_side="far"):
    """marks: lista de {id, x, y} (id = id de un punto de referencia).

    Construye el cal.json canónico de CLARA. Con exactamente 4 marcas usa la
    homografía exacta (getPerspectiveTransform); con 5+ usa mínimos cuadrados
    (findHomography). pixel_corners se rellena de la marca real o se extrapola
    proyectando la esquina con H⁻¹.
    """
    if len(marks) < 4:
        raise ValueError("Se requieren al menos 4 puntos de referencia.")

    by_id = {p["id"]: p for p in reference_points(half_court, net_side)}
    src, dst = [], []
    for m in marks:
        rp = by_id.get(m["id"])
        if rp is None:
            raise ValueError(f"Punto de referencia desconocido: {m['id']}")
        src.append([float(m["x"]), float(m["y"])])
        dst.append(court_uv(rp["s"], rp["t"], ppm, half_court, net_side))
    src = np.float32(src)
    dst = np.float32(dst)

    if len(marks) == 4:
        H = cv2.getPerspectiveTransform(src, dst)
    else:
        H, _ = cv2.findHomography(src, dst, 0)   # 0 = LSQ, sin RANSAC
    if H is None or not np.all(np.isfinite(H)):
        raise ValueError("Homografía degenerada — puntos casi colineales o "
                         "mal distribuidos.")
    Hinv = np.linalg.inv(H)

    court_w, court_h = 9, (9 if half_court else 18)
    cw, ch = court_w * ppm, court_h * ppm
    # pixel_corners en winding CANÓNICO [TL,TR,BR,BL] = lejana_izq, lejana_der,
    # cercana_der, cercana_izq — el MISMO orden que los generadores SAM/keypoints
    # y que canonical_corners del gate. (setup_calibration usa el orden inverso,
    # que el gate de reproyección —solo tolera rotación, no reflexión— rechaza.)
    mark_by_id = {m["id"]: m for m in marks}
    pixel_corners = []
    for name in pixel_corner_order(half_court, net_side):
        m = mark_by_id.get(name)
        if m is not None:
            pixel_corners.append([int(round(m["x"])), int(round(m["y"]))])
        else:
            rp = by_id[name]
            uv = court_uv(rp["s"], rp["t"], ppm, half_court, net_side)
            p = cv2.perspectiveTransform(np.float32([[uv]]), Hinv)[0][0]
            pixel_corners.append([int(round(p[0])), int(round(p[1]))])

    # Los mapeos far/left/right normalizan la red a y=0 del espacio-cancha;
    # solo "near" (histórico) la deja en y=court_h.
    net_y = (court_h / 2.0 if not half_court
             else (float(court_h) if net_side == "near" else 0.0))

    cal = {
        "_comment": "Generado con MIRA (porteo nativo en CLARA). Verificado "
                    "visualmente antes de exportar.",
        "video_reference": Path(video_reference).name,
        "frame_shape": [int(frame_shape[0]), int(frame_shape[1])],
        "court_size_m": [court_w, court_h],
        "pixels_per_meter": ppm,
        "pixel_corners": pixel_corners,
        "homography_matrix": H.tolist(),
        "half_court": half_court,
        "net_y": net_y,
        "net_side": net_side if half_court else None,
        # Marcas REALES (esquinas + internos): a diferencia de pixel_corners
        # —donde las esquinas no marcadas van extrapoladas— esto deja medir la
        # COBERTURA real del campo (cal_diagnose). Ver [[homography.js]].
        "marked_points": [
            {"name": m["id"], "pixel": [int(round(m["x"])), int(round(m["y"]))]}
            for m in marks if m["id"] in by_id
        ],
    }
    ref = [m for m in marks if by_id[m["id"]]["corner"] is None]
    if ref:
        cal["reference_points"] = [{
            "name": m["id"],
            "label": by_id[m["id"]]["label"],
            "court_m": [round(by_id[m["id"]]["s"] * court_w, 2),
                        round(by_id[m["id"]]["t"] * court_h, 2)],
            "pixel": [int(round(m["x"])), int(round(m["y"]))],
        } for m in ref]
    return cal


def court_lines(half_court=False, ppm=DEFAULT_PPM, net_side="near"):
    """Segmentos [[x1,y1],[x2,y2]] en espacio-cancha CANÓNICO para el overlay
    de verificación (perímetro + red + líneas de ataque)."""
    cw = 9 * ppm
    ch = (9 if half_court else 18) * ppm
    lines = [[[0, 0], [cw, 0]], [[cw, 0], [cw, ch]],
             [[cw, ch], [0, ch]], [[0, ch], [0, 0]]]
    if half_court:
        # La línea de ataque va a 3 m DE LA RED. En espacio-cancha la red
        # queda en y=0 con todos los mapeos salvo "near" (histórico y=ch) —
        # ver court_uv. near → ataque en y=ch-3m; far/left/right → y=3m.
        y_atk = ch - 3 * ppm if net_side == "near" else 3 * ppm
        lines.append([[0, y_atk], [cw, y_atk]])
    else:
        mid = ch / 2.0           # red: mitad de la profundidad (9 m de 18)
        off = 3 * ppm            # líneas de ataque a 3 m de la red
        lines.append([[0, mid], [cw, mid]])
        lines.append([[0, mid - off], [cw, mid - off]])
        lines.append([[0, mid + off], [cw, mid + off]])
    return lines


# ============================================================
#  UI INTERACTIVA (OpenCV)
# ============================================================
class _Calibrator:
    def __init__(self, frame, half_court, ppm, net_side, video_ref):
        self.frame = frame
        self.half = half_court
        self.ppm = ppm
        self.net_side = net_side
        self.video_ref = video_ref
        self.rps = reference_points(half_court, net_side)
        self.marks = {}          # id -> (x,y) en px ORIGINALES
        self.sel = 0             # índice del punto de referencia activo
        self.dragging = None     # id que se está arrastrando
        self.mouse = (0, 0)      # posición del cursor en px ESCALADOS
        h, w = frame.shape[:2]
        screen_h = 820
        self.scale = screen_h / h if h > screen_h else 1.0
        self.disp = (int(w * self.scale), int(h * self.scale))

    # — coords —
    def to_orig(self, x, y):
        return (x / self.scale, y / self.scale)

    def to_disp(self, x, y):
        return (int(x * self.scale), int(y * self.scale))

    def _nearest_mark(self, dx, dy):
        best, bestd = None, GRAB_RADIUS
        for mid, (mx, my) in self.marks.items():
            sx, sy = self.to_disp(mx, my)
            d = ((sx - dx) ** 2 + (sy - dy) ** 2) ** 0.5
            if d < bestd:
                best, bestd = mid, d
        return best

    def on_mouse(self, event, x, y, flags, param):
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            hit = self._nearest_mark(x, y)
            if hit is not None:
                self.dragging = hit
                self.sel = next(i for i, p in enumerate(self.rps)
                                if p["id"] == hit)
            else:
                ox, oy = self.to_orig(x, y)
                self.marks[self.rps[self.sel]["id"]] = (ox, oy)
                self._advance()
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging is not None:
            self.marks[self.dragging] = self.to_orig(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = None

    def _advance(self):
        for off in range(1, len(self.rps) + 1):
            i = (self.sel + off) % len(self.rps)
            if self.rps[i]["id"] not in self.marks:
                self.sel = i
                return

    def _nudge(self, dx, dy):
        mid = self.rps[self.sel]["id"]
        if mid in self.marks:
            mx, my = self.marks[mid]
            self.marks[mid] = (mx + dx, my + dy)

    # — homografía actual (o None) —
    def _current_cal(self):
        marks = [{"id": k, "x": v[0], "y": v[1]} for k, v in self.marks.items()]
        if len(marks) < 4:
            return None
        try:
            return build_calibration(marks, self.frame.shape, self.half,
                                     self.video_ref, self.ppm, self.net_side)
        except Exception:
            return None

    def _draw_overlay(self, vis):
        cal = self._current_cal()
        if cal is None:
            return
        H = np.array(cal["homography_matrix"], np.float32)
        try:
            Hinv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return
        for (a, b) in court_lines(self.half, self.ppm, self.net_side):
            pa = cv2.perspectiveTransform(np.float32([[a]]), Hinv)[0][0]
            pb = cv2.perspectiveTransform(np.float32([[b]]), Hinv)[0][0]
            cv2.line(vis, self.to_disp(*pa), self.to_disp(*pb),
                     (255, 255, 0), 2)   # cian (BGR)

    def _draw_lupa(self, vis):
        mx, my = self.mouse
        ox, oy = self.to_orig(mx, my)
        half = LUPA_SIZE // (2 * LUPA_ZOOM)
        x0, y0 = int(ox - half), int(oy - half)
        H, W = self.frame.shape[:2]
        x0 = max(0, min(W - 2 * half, x0))
        y0 = max(0, min(H - 2 * half, y0))
        crop = self.frame[y0:y0 + 2 * half, x0:x0 + 2 * half]
        if crop.size == 0:
            return
        zoom = cv2.resize(crop, (LUPA_SIZE, LUPA_SIZE),
                          interpolation=cv2.INTER_NEAREST)
        c = LUPA_SIZE // 2
        cv2.drawMarker(zoom, (c, c), (0, 255, 255), cv2.MARKER_CROSS, 20, 1)
        cv2.rectangle(zoom, (0, 0), (LUPA_SIZE - 1, LUPA_SIZE - 1),
                      (200, 200, 200), 1)
        vis[10:10 + LUPA_SIZE, vis.shape[1] - LUPA_SIZE - 10:
            vis.shape[1] - 10] = zoom

    def _draw_panel(self, vis):
        y = 24
        sel_id = self.rps[self.sel]["id"]
        cv2.putText(vis, f"MIRA · {len(self.marks)} marcas "
                    f"({'4=exacta' if len(self.marks) == 4 else 'LSQ' if len(self.marks) > 4 else 'faltan'})",
                    (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y += 26
        for i, p in enumerate(self.rps):
            done = p["id"] in self.marks
            active = i == self.sel
            color = ((0, 255, 255) if active
                     else (120, 255, 120) if done else (180, 180, 180))
            tag = ">" if active else ("x" if done else " ")
            cv2.putText(vis, f"{tag} [{p['short']}] {p['label']}",
                        (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            y += 19

    def render(self):
        vis = cv2.resize(self.frame, self.disp)
        self._draw_overlay(vis)
        for mid, (mx, my) in self.marks.items():
            sx, sy = self.to_disp(mx, my)
            is_corner = any(p["id"] == mid and p["corner"] is not None
                            for p in self.rps)
            col = (40, 40, 255) if is_corner else (255, 80, 200)
            cv2.circle(vis, (sx, sy), 6, col, -1)
            short = next(p["short"] for p in self.rps if p["id"] == mid)
            cv2.putText(vis, short, (sx + 8, sy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        self._draw_panel(vis)
        self._draw_lupa(vis)
        cv2.putText(vis, "click=marcar  arrastra/flechas=afina  n/p=punto  "
                    "u=undo  c=limpia  s=guarda  q=cancela",
                    (12, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 0), 1)
        return vis


def run_calibrator(video_path, out_path, half_court=False, frame_idx=None,
                   net_side="far", ppm=DEFAULT_PPM, qc_path=None):
    """Abre la UI, deja marcar/afinar, y al guardar escribe cal.json (+ QC).
    Devuelve la ruta del cal.json, o None si se canceló."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cur = frame_idx if frame_idx is not None else total // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"No pude leer frame de {video_path}")

    cal = _Calibrator(frame, half_court, ppm, net_side, str(video_path))
    win = "MIRA - Calibracion CLARA"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, cal.on_mouse)
    print(f"[MIRA] {Path(video_path).name} frame {cur}/{total} · "
          f"{'media' if half_court else 'completa'} cancha · ppm={ppm}")
    print("       click=marcar · arrastra/flechas=afina · n/p=cambiar punto · "
          "u=undo · c=limpia · f/b=frame · s=guardar · q=cancelar")

    def reseek(idx):
        nonlocal cur
        cur = max(0, min(total - 1, idx))
        c = cv2.VideoCapture(str(video_path))
        c.set(cv2.CAP_PROP_POS_FRAMES, cur)
        o, fr = c.read()
        c.release()
        if o:
            cal.frame = fr
            print(f"[MIRA] frame {cur}")

    while True:
        cv2.imshow(win, cal.render())
        k = cv2.waitKeyEx(20)
        if k == -1:
            continue
        key = k & 0xFF
        if key == ord('q'):
            cv2.destroyWindow(win)
            print("[MIRA] cancelado.")
            return None
        if key == ord('s'):
            if len(cal.marks) < 4:
                print("[MIRA] faltan marcas (mínimo 4).")
                continue
            break
        if key == ord('n'):
            cal.sel = (cal.sel + 1) % len(cal.rps)
        elif key == ord('p'):
            cal.sel = (cal.sel - 1) % len(cal.rps)
        elif key == ord('u'):
            cal.marks.pop(cal.rps[cal.sel]["id"], None)
        elif key == ord('c'):
            cal.marks.clear()
        elif key == ord('f'):
            reseek(cur + 30)
        elif key == ord('b'):
            reseek(cur - 30)
        else:
            # flechas (waitKeyEx): paso 1 px, +Shift no es fiable cross-platform
            # → usamos WASD para paso grande (10 px).
            step = {2424832: (-1, 0), 2555904: (1, 0),
                    2490368: (0, -1), 2621440: (0, 1)}.get(k)
            big = {ord('a'): (-10, 0), ord('d'): (10, 0),
                   ord('w'): (0, -10), ord('x'): (0, 10)}.get(key)
            if step:
                cal._nudge(*step)
            elif big:
                cal._nudge(*big)

    marks = [{"id": k, "x": v[0], "y": v[1]} for k, v in cal.marks.items()]
    out = build_calibration(marks, frame.shape, half_court,
                            str(video_path), ppm, net_side)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2))
    print(f"[MIRA] cal.json guardado en {out_path} ({len(marks)} puntos).")

    # QC: dibuja la cancha proyectada sobre el frame y guarda imagen.
    qc = cal.render()
    qc_path = qc_path or str(Path(out_path).with_suffix(".check.jpg"))
    cv2.imwrite(qc_path, qc)
    print(f"[MIRA] QC visual en {qc_path}")
    cv2.destroyWindow(win)
    return out_path


def run_web_ui(video_path, cal_out, half_court=False, frame_idx=None,
               net_side="far", port=None):
    """Lanza la MIRA web (Next.js en CLARA/mira) en una VENTANA NATIVA
    (pywebview) y espera a que el calibrador escriba el cal.json vía el puente
    /api/save-cal.

    Un solo terminal: extrae el frame, arranca `npm run dev` con las env vars
    del puente (CLARA_CAL_OUT/FRAME/VIDEO_REF/HALF_COURT), abre MIRA en una
    ventana de app (no en el navegador) y bloquea hasta que aparezca el
    cal.json; luego cierra la ventana, apaga el server y devuelve la ruta.
    Si pywebview no está, cae al navegador del sistema. Devuelve None si se
    cierra sin calibrar o el server muere antes.
    """
    import os
    import subprocess
    import time
    import urllib.request
    import webbrowser

    mira_dir = Path(__file__).resolve().parent.parent / "mira"
    if not (mira_dir / "package.json").exists():
        raise RuntimeError(
            f"No encuentro la MIRA web en {mira_dir}. ¿Se migró el repo? "
            "Usa --calibrate (fallback OpenCV) si no.")
    if not (mira_dir / "node_modules").exists():
        raise RuntimeError(
            f"Faltan dependencias de MIRA. Corre: (cd {mira_dir} && npm install)")

    # 1. Extraer el frame principal + una GALERÍA de frames repartidos, para
    # que el usuario pueda cambiar a un frame limpio (sin jugadoras tapando
    # líneas) sin salir del calibrador ni cargar el video de GB al navegador.
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cur = frame_idx if frame_idx is not None else total // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"No pude leer frame de {video_path}")
    pub = mira_dir / "public" / "clara"
    pub.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(pub / "frame.png"), frame)

    frames_dir = pub / "frames"
    frames_dir.mkdir(exist_ok=True)
    for old in frames_dir.glob("*.jpg"):
        old.unlink()
    galeria = []
    n_gal = 16
    ts0 = int(time.time())
    for i, fi in enumerate(
            {int(x) for x in
             (cur,) + tuple(int(total * (k + 1) / (n_gal + 1))
                            for k in range(n_gal))}):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, f = cap.read()
        if not ok:
            continue
        nombre = f"f{fi:07d}.jpg"
        cv2.imwrite(str(frames_dir / nombre), f,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        galeria.append({"url": f"/clara/frames/{nombre}?ts={ts0}",
                        "time": round(fi / fps, 2), "frame": fi})
    galeria.sort(key=lambda g: g["frame"])
    cap.release()

    # 2. Preparar la ruta de salida (borrar una previa para detectar la nueva).
    cal_out = Path(cal_out).resolve()
    cal_out.parent.mkdir(parents=True, exist_ok=True)
    if cal_out.exists():
        cal_out.unlink()

    # Puerto LIBRE: evita el auto-incremento de Next (si 3000 está ocupado se
    # iría a 3001 y la ventana quedaría apuntando al puerto equivocado).
    if port is None:
        import socket
        _s = socket.socket()
        _s.bind(("127.0.0.1", 0))
        port = _s.getsockname()[1]
        _s.close()

    ts = int(time.time())
    env = dict(os.environ,
               PORT=str(port),
               CLARA_CAL_OUT=str(cal_out),
               CLARA_FRAME_URL=f"/clara/frame.png?ts={ts}",  # cache-bust
               CLARA_VIDEO_REF=Path(video_path).name,
               CLARA_HALF_COURT="1" if half_court else "0",
               # "lateral" y "esquina" son modos de cancha COMPLETA (cámara en
               # las bandas / en un rincón). Faltaban en la lista blanca y
               # caían a "far" EN SILENCIO, que es media cancha: MIRA abría con
               # el catálogo equivocado sin avisar.
               CLARA_NET_SIDE=(net_side if net_side in
                               ("far", "near", "left", "right",
                                "lateral", "esquina") else "far"),
               CLARA_FRAMES_JSON=json.dumps(galeria))

    # 3. Arrancar Next en ESE puerto (shell=True para npm.cmd en Win; -p fuerza
    # el puerto que ya validamos libre).
    print(f"[MIRA-web] arrancando MIRA en {mira_dir} (puerto {port})...")
    proc = subprocess.Popen(f"npm run dev -- -p {port}", cwd=str(mira_dir),
                            env=env, shell=True)
    url = f"http://localhost:{port}"
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError("el server de MIRA terminó al arrancar "
                                   "(revisa Node/npm).")
            try:
                urllib.request.urlopen(url, timeout=1)
                break
            except Exception:
                time.sleep(1)
        # Abrir MIRA en una VENTANA NATIVA (pywebview) — se siente parte de
        # CLARA, no una pestaña de navegador. Fallback al navegador si no está.
        try:
            import webview
        except ImportError:
            webview = None

        if webview is not None:
            import threading
            print("[MIRA-web] abriendo MIRA en ventana nativa...")
            print("[MIRA-web] calibra y pulsa 'Guardar en CLARA'.")
            # maximized: usa toda la pantalla (en monitores chicos un tamaño
            # fijo se salía). resizable para que el usuario la ajuste.
            window = webview.create_window(
                "MIRA — Calibrador de CLARA", url,
                width=1440, height=920, resizable=True, maximized=True)

            def _watch():
                # Cierra la ventana automáticamente cuando llega el cal (o si el
                # server muere), para devolver el control a CLARA sin que el
                # usuario tenga que cerrar a mano.
                while True:
                    if cal_out.exists() or proc.poll() is not None:
                        try:
                            window.destroy()
                        except Exception:
                            pass
                        return
                    time.sleep(0.5)

            threading.Thread(target=_watch, daemon=True).start()
            webview.start()   # BLOQUEA hasta que la ventana se cierra
            if cal_out.exists():
                print(f"[MIRA-web] cal recibido: {cal_out}")
                return str(cal_out)
            print("[MIRA-web] ventana cerrada sin guardar cal.")
            return None

        # Fallback: navegador del sistema.
        webbrowser.open(url)
        print(f"[MIRA-web] abierto en {url} "
              "(instala pywebview para ventana nativa)")
        print("[MIRA-web] calibra y pulsa 'Guardar en CLARA'. Esperando...")
        while not cal_out.exists():
            if proc.poll() is not None:
                print("[MIRA-web] el server se cerró antes de recibir el cal.")
                return None
            time.sleep(1)
        print(f"[MIRA-web] cal recibido: {cal_out}")
        return str(cal_out)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def main():
    import device_utils
    device_utils.enable_utf8_stdout()
    p = argparse.ArgumentParser(description="MIRA — calibrador manual de CLARA")
    p.add_argument("video")
    p.add_argument("--out", required=True, help="ruta del cal.json a escribir")
    p.add_argument("--half-court", action="store_true")
    p.add_argument("--net-side", choices=["far", "near", "left", "right"],
                   default="far",
                   help="MEDIA cancha: dónde se ve la RED en la imagen "
                        "(left/right = grabado de lado desde las gradas).")
    p.add_argument("--frame", type=int, default=None)
    p.add_argument("--ppm", type=int, default=DEFAULT_PPM)
    a = p.parse_args()
    run_calibrator(a.video, a.out, a.half_court, a.frame, a.net_side, a.ppm)


if __name__ == "__main__":
    main()
