#!/usr/bin/env python3
"""birdseye.py — Minimapa cenital (vista de pájaro) de la cancha para CLARA.

QUÉ HACE
    Dibuja una cancha FIVB a escala y proyecta sobre ella, frame a frame, las
    posiciones de las jugadoras y del balón EN COORDENADAS DE CANCHA (metros)
    que CLARA YA calculó. Saca un PNG (un frame), un MP4 (todo el clip) o un
    heatmap de densidad para scouting (zonas de ataque/recepción).

POR QUÉ ES BARATO
    NO re-estima homografía ni recalibra nada: reutiliza el court_x / court_y
    que clara.py ya proyectó con la homografía calibrada (ver
    court_constants.py — esa es la fuente de verdad de la geometría). Aquí solo
    mapeamos metros → píxeles de un canvas y dibujamos círculos. Corre en
    AMD/CPU con numpy + opencv (cv2), sin CUDA ni dependencias nuevas.

CONVENCIÓN DE COORDENADAS (la misma que court_constants / clara.py)
    - court_x ∈ [0, court_w]  →  eje ANCHO de la cancha (9 m en FIVB).
    - court_y ∈ [0, court_l]  →  eje LARGO (18 m completa, 9 m media); y=0 es la
      línea de fondo lejana, y=court_l la cercana a la cámara.
    - data["court_size_m"] = [court_w, court_l]  (orden de clara.py: ancho, largo).
    - net_y: red al centro (completa) o en un borde (media). Líneas de ataque a
      3 m de la red (court_constants.ATTACK_OFFSET).

ENTRADAS (scouting_data.json de clara.py)
    - ball_track[]:    {frame, img_x, img_y, court_x|null, court_y|null, ...}
    - track_samples[]: {id, samples:[{frame, court_x, court_y}]}   (serie cruda)
    - tracks[]:        resumen por jugadora con team / side / identity(jersey).
      El color de equipo y el dorsal se leen de aquí (track_samples solo trae
      la posición). Si un sample ya trae team/jersey, también se respeta.
    - court_size_m, half_court, net_y, fps, duration_s.

Las entidades con court_x / court_y == null (proyección no fiable, p.ej. balón
aéreo cerca del horizonte) se IGNORAN ese frame, no se dibujan basura.

Uso:
    python birdseye.py scouting_data.json            # PNG del frame del medio
    python birdseye.py scouting_data.json --video out.mp4
    python birdseye.py scouting_data.json --heatmap heat.png
"""

import sys
import json
from pathlib import Path

import numpy as np
import cv2

# Reusa la geometría FIVB de la fuente de verdad. Si por alguna razón no se
# puede importar (ejecución fuera de src/), cae a las mismas constantes FIVB.
try:
    import court_constants as cc
    COURT_W = cc.COURT_W
    FULL_COURT_L = cc.FULL_COURT_L
    HALF_COURT_L = cc.HALF_COURT_L
    ATTACK_OFFSET = cc.ATTACK_OFFSET
except Exception:  # noqa: BLE001 — el minimapa nunca debe morir por el import
    COURT_W = 9.0
    FULL_COURT_L = 18.0
    HALF_COURT_L = 9.0
    ATTACK_OFFSET = 3.0


# ─── Estilo (BGR; mismos valores que la paleta de clara.save_topdown) ──────
SCALE_PX_PER_M = 40            # px por metro del minimapa (40 → cancha 9x18 = 360x720)
COL_BG = (12, 12, 12)          # fondo casi negro
COL_COURT = (28, 26, 22)       # relleno de la cancha
COL_LINE = (208, 224, 232)     # líneas de cancha (hueso)
COL_NET = (40, 40, 165)        # red / línea central (oxblood)
COL_ATTACK = (84, 79, 68)      # líneas de ataque (gris apagado)
COL_BALL = (60, 220, 230)      # balón (amarillo)
COL_DEFAULT = (150, 150, 150)  # jugadora sin equipo conocido

# Colores por equipo. A=rojo, B=azul (lados de la red); otros valores ciclan.
_TEAM_COLORS = {
    "A": (40, 40, 200), "0": (40, 40, 200), 0: (40, 40, 200),
    "B": (200, 120, 40), "1": (200, 120, 40), 1: (200, 120, 40),
}
_TEAM_CYCLE = [(40, 40, 200), (200, 120, 40), (60, 180, 90),
               (200, 60, 200), (40, 200, 220), (200, 200, 60)]

PLAYER_INTERP_MAX_GAP_S = 1.0  # interp de posición de jugadora hasta 1 s


# ─── Geometría del minimapa ────────────────────────────────────────────────

def _court_dims(data):
    """Saca (court_w, court_l, half_court, net_y) del JSON con gracia.

    court_w = eje ancho (court_x), court_l = eje largo (court_y). Sigue el orden
    [court_w, court_l] que emite clara.py. Si net_y falta, lo deduce: completa →
    centro; media → borde y=0 (default de clara)."""
    cs = data.get("court_size_m")
    half = bool(data.get("half_court", False))
    if isinstance(cs, (list, tuple)) and len(cs) == 2:
        court_w, court_l = float(cs[0]), float(cs[1])
    else:
        court_w = COURT_W
        court_l = HALF_COURT_L if half else FULL_COURT_L
    net_y = data.get("net_y")
    if net_y is None:
        net_y = court_l / 2.0 if not half else 0.0
    return court_w, court_l, half, float(net_y)


def _make_world_to_px(court_w, court_l, scale, margin):
    """Devuelve world_to_px(court_x, court_y) → (px, py) enteros del canvas.

    Respeta el margen y la escala. Misma orientación que el topdown de clara:
    court_x crece a la derecha, court_y crece hacia abajo (la línea de fondo
    lejana queda arriba)."""
    def world_to_px(court_x, court_y):
        px = int(round(margin + float(court_x) * scale))
        py = int(round(margin + float(court_y) * scale))
        return px, py
    return world_to_px


def draw_court(court_size_m, scale_px_per_m=SCALE_PX_PER_M, half_court=False,
               net_y=None):
    """Dibuja una cancha FIVB a escala sobre un canvas numpy (cv2).

    Pinta líneas de fondo y laterales (boundary), red / línea central y líneas
    de ataque a 3 m de la red. Devuelve (canvas, world_to_px) donde world_to_px
    mapea metros de cancha → píxeles del canvas.

    court_size_m: [court_w, court_l] en metros (ancho, largo).
    net_y: posición de la red en metros sobre el eje largo; None → centro
           (completa) o borde y=0 (media)."""
    court_w, court_l = float(court_size_m[0]), float(court_size_m[1])
    scale = float(scale_px_per_m)
    margin = max(20, int(round(scale * 0.6)))

    w = int(round(court_w * scale)) + 2 * margin
    h = int(round(court_l * scale)) + 2 * margin
    canvas = np.full((h, w, 3), COL_BG, dtype=np.uint8)

    world_to_px = _make_world_to_px(court_w, court_l, scale, margin)

    if net_y is None:
        net_y = court_l / 2.0 if not half_court else 0.0

    # Relleno + borde de la cancha (las 4 esquinas en metros).
    tl = world_to_px(0.0, 0.0)
    br = world_to_px(court_w, court_l)
    cv2.rectangle(canvas, tl, br, COL_COURT, -1)
    cv2.rectangle(canvas, tl, br, COL_LINE, 2)

    # Líneas de ataque (a ±3 m de la red), solo las que caen dentro de la cancha.
    for ay in (net_y - ATTACK_OFFSET, net_y + ATTACK_OFFSET):
        if 0.0 < ay < court_l:
            p0 = world_to_px(0.0, ay)
            p1 = world_to_px(court_w, ay)
            cv2.line(canvas, p0, p1, COL_ATTACK, 1)

    # Red / línea central (resaltada).
    if 0.0 <= net_y <= court_l:
        p0 = world_to_px(0.0, net_y)
        p1 = world_to_px(court_w, net_y)
        cv2.line(canvas, p0, p1, COL_NET, 3)

    return canvas, world_to_px


# ─── Lectura de tracks / balón ──────────────────────────────────────────────

def _iter_track_samples(data):
    """Lista de (track_id, samples) desde track_samples (o tracks de compat).

    samples es la serie cruda [{frame, court_x, court_y, ...}]. Ignora tracks
    cuyo 'samples' no sea una lista (el `tracks` resumen de clara la guarda como
    entero) — para esos hay que usar track_samples."""
    raw = data.get("track_samples")
    if raw is None:
        raw = data.get("tracks")
    out = []
    if isinstance(raw, list):
        for t in raw:
            if not isinstance(t, dict):
                continue
            samples = t.get("samples") or t.get("track")
            if isinstance(samples, list) and samples:
                tid = t.get("id", t.get("track_id"))
                out.append((tid, samples))
    elif isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, list) and v:
                out.append((k, v))
    return out


def _track_meta(data):
    """Mapa track_id → {'team', 'jersey'} leído del resumen `tracks` de clara.

    track_samples solo trae posición; el equipo y el dorsal viven en el resumen
    `tracks` (team/side e identity.number). Degrada con gracia si no está."""
    meta = {}
    tracks = data.get("tracks")
    if isinstance(tracks, list):
        for t in tracks:
            if not isinstance(t, dict):
                continue
            tid = t.get("id", t.get("track_id"))
            team = t.get("team") or t.get("side")
            ident = t.get("identity") or {}
            jersey = ident.get("number") if isinstance(ident, dict) else None
            meta[tid] = {"team": team, "jersey": jersey}
    return meta


def _team_color(team):
    """Color BGR para un valor de equipo (A/B, 0/1, o cualquier etiqueta)."""
    if team is None:
        return COL_DEFAULT
    if team in _TEAM_COLORS:
        return _TEAM_COLORS[team]
    # Etiqueta arbitraria → color estable por hash.
    return _TEAM_CYCLE[hash(str(team)) % len(_TEAM_CYCLE)]


def _interp_pos(samples, frame, max_gap_frames):
    """Posición (court_x, court_y) interpolada en `frame` entre samples vecinos.

    Ignora samples con court_x/court_y null. Devuelve None si no hay vecinos
    dentro de max_gap_frames o todas las muestras son inválidas."""
    valid = [s for s in samples
             if s.get("court_x") is not None and s.get("court_y") is not None]
    if not valid:
        return None
    valid.sort(key=lambda s: s["frame"])
    before = after = None
    for s in valid:
        if s["frame"] <= frame:
            before = s
        elif after is None:
            after = s
            break
    if before is None and after is None:
        return None
    if before is None:
        if after["frame"] - frame > max_gap_frames:
            return None
        return float(after["court_x"]), float(after["court_y"])
    if after is None:
        if frame - before["frame"] > max_gap_frames:
            return None
        return float(before["court_x"]), float(before["court_y"])
    gap = after["frame"] - before["frame"]
    if gap > max_gap_frames:
        # Hueco largo: pega a la muestra más cercana si está dentro del límite.
        nearest = before if (frame - before["frame"]) <= (after["frame"] - frame) else after
        if min(frame - before["frame"], after["frame"] - frame) > max_gap_frames:
            return None
        return float(nearest["court_x"]), float(nearest["court_y"])
    u = (frame - before["frame"]) / gap
    cx = before["court_x"] + u * (after["court_x"] - before["court_x"])
    cy = before["court_y"] + u * (after["court_y"] - before["court_y"])
    return float(cx), float(cy)


def _ball_pos_at(ball_track, frame, max_delta=4):
    """(court_x, court_y) del balón en `frame` (o vecino ≤max_delta), o None.

    Ignora entradas con court_x/court_y null (balón aéreo sin proyección fiable)."""
    if not ball_track:
        return None
    by_frame = {}
    for b in ball_track:
        if b.get("court_x") is not None and b.get("court_y") is not None:
            by_frame.setdefault(b["frame"], b)
    if frame in by_frame:
        b = by_frame[frame]
        return float(b["court_x"]), float(b["court_y"])
    for d in range(1, max_delta + 1):
        for f in (frame - d, frame + d):
            if f in by_frame:
                b = by_frame[f]
                return float(b["court_x"]), float(b["court_y"])
    return None


# ─── Render de un frame ─────────────────────────────────────────────────────

def render_frame(data, frame_idx, base_canvas=None, scale_px_per_m=SCALE_PX_PER_M):
    """Minimapa cenital del frame `frame_idx`: jugadoras + balón en coords cancha.

    Dibuja un círculo por jugadora (color por equipo si hay; etiqueta de dorsal
    si hay) y un círculo distinto para el balón. Toma la muestra interpolada /
    más cercana al frame por track. Entidades con court coords null se omiten.

    base_canvas: cancha ya dibujada (de draw_court) para no re-dibujar en bucle;
    si es None, se dibuja una nueva. Devuelve la imagen BGR del minimapa."""
    court_w, court_l, half, net_y = _court_dims(data)
    scale = float(scale_px_per_m)
    margin = max(20, int(round(scale * 0.6)))

    if base_canvas is None:
        base_canvas, _ = draw_court([court_w, court_l], scale, half, net_y)
    img = base_canvas.copy()
    world_to_px = _make_world_to_px(court_w, court_l, scale, margin)

    fps = float(data.get("fps") or 30.0)
    max_gap = max(3, int(round(PLAYER_INTERP_MAX_GAP_S * fps)))
    meta = _track_meta(data)

    # ─── Jugadoras ───
    for tid, samples in _iter_track_samples(data):
        pos = _interp_pos(samples, frame_idx, max_gap)
        if pos is None:
            continue
        px, py = world_to_px(pos[0], pos[1])
        # team/jersey: del sample si vienen, si no del resumen `tracks`.
        m = meta.get(tid, {})
        cur = samples  # para buscar el sample exacto si trae team/jersey
        team = m.get("team")
        jersey = m.get("jersey")
        for s in cur:
            if s.get("frame") == frame_idx:
                team = s.get("team", team)
                jersey = s.get("jersey", jersey)
                break
        color = _team_color(team)
        cv2.circle(img, (px, py), 7, color, -1)
        cv2.circle(img, (px, py), 7, (20, 20, 20), 1)
        if jersey is not None and str(jersey) != "":
            cv2.putText(img, str(jersey), (px - 6, py + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1,
                        cv2.LINE_AA)

    # ─── Balón ───
    bpos = _ball_pos_at(data.get("ball_track") or [], frame_idx)
    if bpos is not None:
        px, py = world_to_px(bpos[0], bpos[1])
        cv2.circle(img, (px, py), 5, COL_BALL, -1)
        cv2.circle(img, (px, py), 7, (20, 20, 20), 1)

    return img


# ─── Render de video ────────────────────────────────────────────────────────

def _num_frames(data):
    """Cantidad de frames del clip: num_frames explícito o inferido del máximo
    frame visto en ball_track / track_samples."""
    n = data.get("num_frames")
    if n:
        return int(n)
    fmax = 0
    for b in data.get("ball_track") or []:
        fmax = max(fmax, int(b.get("frame", 0)))
    for _, samples in _iter_track_samples(data):
        for s in samples:
            fmax = max(fmax, int(s.get("frame", 0)))
    return fmax + 1


def _p(msg):
    """print defensivo: nunca revienta en consolas Windows cp1252. Los ✓/⚠/▸ que
    usa CLARA tumban un print normal si stdout no está en utf-8 y el llamador (p.ej.
    clara.py como librería, o un test) no lo reconfiguró. Aquí degradamos a ascii."""
    try:
        print(msg)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(str(msg).encode(enc, "replace").decode(enc))


def render_video(data, out_path, fps=None, scale_px_per_m=SCALE_PX_PER_M):
    """Genera un MP4 del minimapa para todo el clip (cv2.VideoWriter).

    Degrada con gracia: si no hay codec/writer disponible devuelve None avisando,
    sin reventar. Devuelve la ruta del MP4 escrito o None."""
    out_path = Path(out_path)
    court_w, court_l, half, net_y = _court_dims(data)
    base_canvas, _ = draw_court([court_w, court_l], scale_px_per_m, half, net_y)
    h, w = base_canvas.shape[:2]
    fps = float(fps or data.get("fps") or 30.0)
    n_frames = _num_frames(data)

    writer = None
    for fourcc_name in ("mp4v", "avc1", "MJPG"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
        if writer is not None and writer.isOpened():
            break
        if writer is not None:
            writer.release()
        writer = None
    if writer is None or not writer.isOpened():
        _p("⚠ no se pudo abrir un VideoWriter (sin codec mp4v/avc1/MJPG). "
           "Salta el video; prueba el PNG o el heatmap.")
        return None

    for f in range(n_frames):
        frame = render_frame(data, f, base_canvas=base_canvas,
                             scale_px_per_m=scale_px_per_m)
        writer.write(frame)
    writer.release()
    _p(f"✓ video minimapa: {out_path}  ({n_frames} frames @ {fps:.1f} fps)")
    return out_path


# ─── Heatmap de densidad (scouting) ─────────────────────────────────────────

def render_heatmap(data, out_path=None, source="ball", scale_px_per_m=SCALE_PX_PER_M,
                   track_ids=None):
    """Heatmap cenital de densidad sobre la cancha (zonas de ataque/recepción).

    Acumula posiciones del balón (source='ball') o de las jugadoras
    (source='players') en una rejilla, la suaviza y la pinta con colormap sobre
    el dibujo de la cancha. Útil para ver dónde se concentra el juego. Devuelve
    la imagen BGR; si out_path, la guarda como PNG.

    `track_ids` (fase M3 de Minerva, 2026-07-08): con source='players', filtra
    a esos tracks — heatmap POR JUGADORA (rival por dorsal). None = todas."""
    court_w, court_l, half, net_y = _court_dims(data)
    base_canvas, world_to_px = draw_court([court_w, court_l], scale_px_per_m,
                                          half, net_y)
    h, w = base_canvas.shape[:2]

    # Junta posiciones válidas en coords de cancha.
    pts = []
    if source == "players":
        quiero = set(track_ids) if track_ids is not None else None
        for tid, samples in _iter_track_samples(data):
            if quiero is not None and tid not in quiero:
                continue
            for s in samples:
                if s.get("court_x") is not None and s.get("court_y") is not None:
                    pts.append((s["court_x"], s["court_y"]))
    else:
        for b in data.get("ball_track") or []:
            if b.get("court_x") is not None and b.get("court_y") is not None:
                pts.append((b["court_x"], b["court_y"]))

    accum = np.zeros((h, w), dtype=np.float32)
    for cx, cy in pts:
        px, py = world_to_px(cx, cy)
        if 0 <= px < w and 0 <= py < h:
            accum[py, px] += 1.0

    if accum.max() > 0:
        # Suavizado gaussiano → densidad continua; sigma ≈ 0.6 m.
        ksize = max(3, int(round(scale_px_per_m * 0.6)) | 1)  # impar
        accum = cv2.GaussianBlur(accum, (ksize, ksize), 0)
        accum = accum / accum.max()
        heat = cv2.applyColorMap((accum * 255).astype(np.uint8), cv2.COLORMAP_JET)
        # Mezcla solo donde hay densidad, para no teñir la cancha vacía.
        mask = (accum > 0.04).astype(np.float32)[..., None]
        img = (base_canvas * (1 - 0.65 * mask) + heat * (0.65 * mask)).astype(np.uint8)
        # Re-dibuja las líneas encima para que sigan legibles.
        overlay, _ = draw_court([court_w, court_l], scale_px_per_m, half, net_y)
        line_mask = (overlay != COL_BG).any(axis=2) & (
            (overlay == COL_LINE).all(axis=2) | (overlay == COL_NET).all(axis=2))
        img[line_mask] = overlay[line_mask]
    else:
        img = base_canvas
        _p("⚠ heatmap sin posiciones válidas (¿court_x/court_y todos null?)")

    if out_path is not None:
        cv2.imwrite(str(out_path), img)
        _p(f"✓ heatmap ({source}): {out_path}  ({len(pts)} posiciones)")
    return img


# ─── Overlay (thumbnail en la esquina del video principal) ──────────────────

def overlay_on_frame(frame, data, frame_idx, corner="br", thumb_frac=0.28,
                     scale_px_per_m=SCALE_PX_PER_M):
    """Incrusta un thumbnail del minimapa en una esquina de `frame` (BGR).

    Barato: renderiza el minimapa del frame, lo escala a thumb_frac del ancho
    del frame y lo pega en la esquina (corner ∈ {tl,tr,bl,br}). Devuelve una
    copia del frame con el minimapa encima. No requiere el video, solo el
    frame ya leído por el llamador."""
    mini = render_frame(data, frame_idx, scale_px_per_m=scale_px_per_m)
    fh, fw = frame.shape[:2]
    tw = int(fw * thumb_frac)
    th = int(mini.shape[0] * tw / mini.shape[1])
    if tw < 4 or th < 4 or th >= fh:
        return frame
    mini = cv2.resize(mini, (tw, th), interpolation=cv2.INTER_AREA)
    out = frame.copy()
    pad = 8
    if corner == "tl":
        x0, y0 = pad, pad
    elif corner == "tr":
        x0, y0 = fw - tw - pad, pad
    elif corner == "bl":
        x0, y0 = pad, fh - th - pad
    else:  # br
        x0, y0 = fw - tw - pad, fh - th - pad
    out[y0:y0 + th, x0:x0 + tw] = mini
    cv2.rectangle(out, (x0, y0), (x0 + tw, y0 + th), COL_LINE, 1)
    return out


# ─── Smoke test standalone ──────────────────────────────────────────────────

def _main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if len(sys.argv) < 2:
        print("uso: python birdseye.py scouting_data.json "
              "[--video out.mp4] [--heatmap heat.png] [--frame N]")
        return 1

    json_path = Path(sys.argv[1])
    if not json_path.exists():
        print(f"⚠ no existe: {json_path}")
        return 1
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    court_w, court_l, half, net_y = _court_dims(data)
    n_frames = _num_frames(data)
    print(f"▸ cancha: {court_w}x{court_l} m  {'[HALF]' if half else '[FULL]'}  "
          f"net_y={net_y}")
    print(f"▸ frames≈{n_frames} · tracks={len(_iter_track_samples(data))} · "
          f"ball_track={len(data.get('ball_track') or [])}")

    # --frame override
    frame_idx = n_frames // 2
    if "--frame" in sys.argv:
        try:
            frame_idx = int(sys.argv[sys.argv.index("--frame") + 1])
        except (ValueError, IndexError):
            pass

    # Video / heatmap opcionales.
    if "--video" in sys.argv:
        out = sys.argv[sys.argv.index("--video") + 1]
        render_video(data, out)
    if "--heatmap" in sys.argv:
        out = sys.argv[sys.argv.index("--heatmap") + 1]
        render_heatmap(data, out)

    # Smoke por defecto: frame del medio → PNG en el scratchpad.
    img = render_frame(data, frame_idx)
    scratch = Path(r"C:\Users\isaac\AppData\Local\Temp\claude"
                   r"\C--Users-isaac-CLARA"
                   r"\18ec0e28-2f26-4eb3-99dc-14fd1b5235e7\scratchpad")
    try:
        scratch.mkdir(parents=True, exist_ok=True)
        out_png = scratch / "birdseye_smoke.png"
    except Exception:
        out_png = json_path.with_name("birdseye_smoke.png")
    cv2.imwrite(str(out_png), img)
    print(f"✓ frame {frame_idx} renderizado → {out_png}  "
          f"({img.shape[1]}x{img.shape[0]} px)")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
