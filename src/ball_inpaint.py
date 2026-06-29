#!/usr/bin/env python3
"""
ball_inpaint.py v0.1 — Reparación FÍSICA de huecos en la trayectoria del balón.

Qué canibaliza y por qué
------------------------
Idea robada del módulo **InpaintNet** de TrackNetV3 (qaz812345/TrackNetV3, MIT —
https://github.com/qaz812345/TrackNetV3). En TrackNetV3 InpaintNet es una red que
toma la trayectoria detectada (con huecos por oclusión / falsos negativos del
detector) y la "in-pinta": predice dónde estaba el balón en los frames sin
detección, subiendo el RECALL EFECTIVO del sistema SIN re-entrenar el detector de
imagen. Aquí canibalizamos la IDEA, no los pesos: CLARA corre en AMD/CPU sin CUDA
sobre footage 720p, así que el camino PRINCIPAL es **model-free** (ajuste físico),
y la mini-red estilo InpaintNet queda como ANDAMIO entrenable para cuando haya
datos y GPU (ver sección 6, gateada por torch disponible).

Valor agregado sobre lo que CLARA ya hace
-----------------------------------------
`touch_machine.reconstruct_ball` ya rellena huecos CORTOS (<=MAX_GAP_INTERP=5)
interpolando LINEAL, y el Kalman de `ball_tracker.py` interpola hasta 15 frames.
La línea recta es una mala aproximación: en voleibol el balón en vuelo libre sigue
una PARÁBOLA (la gravedad actúa sobre el eje 'y' de la imagen, que crece hacia
abajo). Rellenar una oclusión de vuelo libre con un AJUSTE PARABÓLICO/balístico
local en vez de una recta:
  - recupera la posición REAL del balón en el hueco (la recta corta la parábola
    por la cuerda y mete error de decenas de píxeles cerca del ápice), y
  - reduce falsos picos de aceleración aguas abajo (la recta + reentrada de la
    detección real crea un quiebre artificial que `detect_touches` confunde con
    un toque).

Estrategia model-free (por hueco)
---------------------------------
Para cada tramo faltante entre dos detecciones REALES:
  1. Si el hueco es demasiado largo (> max_gap) -> se deja como hueco.
  2. Si NO: se juntan ventanas de detecciones reales a ambos lados y se ajusta
     y = a*t^2 + b*t + c (parábola) y x = lineal/cuadrático. Si el ajuste es
     consistente con VUELO LIBRE (curvatura de 'y' hacia abajo == gravedad,
     residual bajo en los anclajes) -> se rellena PARABÓLICO.
  3. Si el ajuste no es fiable (poca señal, curvatura nonfísica, residual alto)
     -> cae a interpolación LINEAL (igual que touch_machine) para no regresar.

NO inventa detecciones reales, NO borra reales y devuelve un dict nuevo (no muta
el original de forma destructiva). Pensado como post-procesador standalone:
tuneás las perillas y re-corrés sin reprocesar video.

Uso:
    python src/ball_inpaint.py scouting_data.json
    python src/ball_inpaint.py scouting_data.json --out repaired.json
"""

import sys
import json
import argparse
from pathlib import Path

import numpy as np


# ─── Perillas a calibrar contra tu video real ──────────────────────────
VERSION = "0.1"

# Reparación parabólica
ANCHOR_WINDOW = 6        # nº máx de detecciones reales por lado para anclar el ajuste
MIN_ANCHORS_SIDE = 2     # mínimo de anclas por lado (queremos parábola LOCAL, no global)
MIN_ANCHORS_TOTAL = 4    # mínimo total (la parábola tiene 3 grados de libertad)
ANCHOR_SPAN_FACTOR = 4.0 # las anclas deben estar a <= factor*gap frames del hueco
                         # (si las detecciones vecinas están lejísimo, el tramo no
                         # es un vuelo libre continuo — no extrapolar a ciegas)
MAX_FIT_RESID_PX = 6.0   # RMS de residual del ajuste en las anclas (px). Por encima
                         # => el tramo no es una parábola limpia (rebote, toque,
                         # ruido) -> no se confía y cae a lineal.
MIN_CURVATURE = -0.05    # 'a' de y=a*t^2+... debe ser >= esto. En coords de imagen
                         # la gravedad es +a (y crece hacia abajo); una curvatura
                         # MUY negativa (balón "acelerando hacia arriba") es
                         # nonfísica -> no es vuelo libre. Se tolera ~0 (tramos casi
                         # rectos: subida/bajada lejos del ápice).
EXTRAP_GUARD_FACTOR = 3.0  # los valores rellenados no pueden alejarse más de
                           # factor*span_anclas del rango de las anclas (corta
                           # extrapolaciones explosivas de un ajuste mal condicionado).

# Métodos por frame
M_REAL = "real"
M_PARAB = "parabolic"
M_LINEAR = "linear"
M_GAP = "gap"


# ─── 1. Carga: scouting_data -> arrays alineados por frame ──────────────

def load_track(data):
    """data (dict de scouting_data.json) -> (frames, x, y, present).

    Alinea ball_track por frame en arrays numpy contiguos. `present[i]` es True
    sólo donde hubo DETECCIÓN REAL (no relleno del Kalman): un frame con
    is_interpolated=True cuenta como HUECO a reparar, igual que un frame ausente.
    Los huecos quedan como NaN en x/y. Devuelve None si no hay datos usables.
    """
    bt = data.get("ball_track")
    if not bt:
        return None
    bt = sorted(bt, key=lambda d: d["frame"])
    f_min = bt[0]["frame"]
    f_max = bt[-1]["frame"]
    n = f_max - f_min + 1
    if n <= 0:
        return None

    x = np.full(n, np.nan)
    y = np.full(n, np.nan)
    present = np.zeros(n, dtype=bool)
    conf = np.zeros(n)

    for d in bt:
        i = d["frame"] - f_min
        is_interp = bool(d.get("is_interpolated", False))
        c = float(d.get("conf", 1.0))
        # Una detección REAL siempre gana a un relleno; entre dos reales gana
        # la de mayor conf (duplicados raros pero defendámonos).
        real = not is_interp
        better = real and (not present[i] or c > conf[i])
        first = np.isnan(x[i])
        if better or (first and not present[i]):
            x[i] = d["img_x"]
            y[i] = d["img_y"]
            conf[i] = c
            if real:
                present[i] = True

    frames = np.arange(f_min, f_max + 1)
    return frames, x, y, present


# ─── 2. Reparación model-free (parábola balística por hueco) ────────────

def inpaint_trajectory(frames, x, y, present, fps, max_gap=None):
    """Repara huecos de `present==False` entre detecciones reales.

    Para cada hueco decide VUELO LIBRE (parábola) vs no-fiable (lineal o hueco),
    según el ajuste local a las detecciones reales vecinas.

    Devuelve (x_rep, y_rep, method) donde:
      - x_rep, y_rep: copias reparadas (NaN donde sigue siendo hueco),
      - method: array de strings por frame en {"real","parabolic","linear","gap"}.

    max_gap: hueco máximo (frames) que se intenta reparar. Default ~0.6 s de
    frames (la oclusión típica de un balón cruzando delante de una jugadora a
    720p), con piso de 8. Más allá, el ajuste local ya no es de fiar y se deja
    como hueco (no inventamos media trayectoria).
    """
    n = len(frames)
    x_rep = x.astype(float).copy()
    y_rep = y.astype(float).copy()
    method = np.array([M_GAP] * n, dtype=object)
    method[present] = M_REAL

    if max_gap is None:
        fps = float(fps or 30.0)
        max_gap = max(8, int(round(fps * 0.6)))

    real_idx = np.where(present)[0]
    if len(real_idx) < 2:
        # Sin pares de reales no hay nada que interpolar entre ellos.
        return x_rep, y_rep, method

    # Recorrer pares consecutivos de detecciones reales; el tramo entre ellos
    # (si tiene huecos) es un candidato a reparación.
    for a, b in zip(real_idx[:-1], real_idx[1:]):
        gap = b - a - 1
        if gap <= 0:
            continue  # reales contiguos, sin hueco
        if gap > max_gap:
            continue  # demasiado largo -> se deja como hueco

        filled, kind = _repair_gap(frames, x_rep, y_rep, present,
                                   real_idx, a, b, gap)
        if filled is None:
            continue
        fx, fy = filled
        for k in range(gap):
            idx = a + 1 + k
            x_rep[idx] = fx[k]
            y_rep[idx] = fy[k]
            method[idx] = kind

    return x_rep, y_rep, method


def _repair_gap(frames, x, y, present, real_idx, a, b, gap):
    """Decide y rellena UN hueco (índices a+1..b-1). Devuelve ((fx, fy), kind)
    o (None, None) si no se pudo reparar (se deja hueco).

    kind in {"parabolic","linear"}. La 't' del ajuste es el índice de frame
    relativo al inicio del hueco (numéricamente estable y suficiente: el
    espaciado de frames es uniforme).
    """
    # Índices de anclas: hasta ANCHOR_WINDOW reales a cada lado del hueco.
    pos_a = np.searchsorted(real_idx, a)  # a == real_idx[pos_a]
    left = real_idx[max(0, pos_a - ANCHOR_WINDOW + 1): pos_a + 1]
    right = real_idx[pos_a + 1: pos_a + 1 + ANCHOR_WINDOW]
    anchors = np.concatenate([left, right])

    gap_frames = float(gap)
    # Las anclas deben estar CERCA del hueco (vuelo continuo, no dos vuelos
    # distintos pegados por casualidad).
    max_dist = ANCHOR_SPAN_FACTOR * max(gap_frames, 1.0)
    anchors = np.array([i for i in anchors
                        if (a - i) <= max_dist and (i - b) <= max_dist],
                       dtype=int)

    # 't' relativa al inicio del hueco (a) para condicionar bien el polyfit.
    t_anc = anchors.astype(float) - a
    xa = x[anchors]
    ya = y[anchors]
    valid = ~(np.isnan(xa) | np.isnan(ya))
    t_anc, xa, ya = t_anc[valid], xa[valid], ya[valid]
    anchors = anchors[valid]

    n_left = int(np.sum(anchors <= a))
    n_right = int(np.sum(anchors >= b))
    t_fill = np.arange(1, gap + 1, dtype=float)  # offsets dentro del hueco

    # ¿Tenemos señal para una parábola LOCAL fiable a ambos lados?
    can_parab = (len(anchors) >= MIN_ANCHORS_TOTAL and
                 n_left >= MIN_ANCHORS_SIDE and n_right >= MIN_ANCHORS_SIDE)

    if can_parab:
        try:
            # y = a2*t^2 + a1*t + a0 (parábola: gravedad en el eje y de imagen)
            cy = np.polyfit(t_anc, ya, 2)
            # x: lineal basta (velocidad horizontal ~ constante en vuelo libre).
            cx = np.polyfit(t_anc, xa, 1)
            resid_y = ya - np.polyval(cy, t_anc)
            resid_x = xa - np.polyval(cx, t_anc)
            rms = float(np.sqrt(np.mean(resid_y ** 2 + resid_x ** 2)))

            fy = np.polyval(cy, t_fill)
            fx = np.polyval(cx, t_fill)

            curvature_ok = cy[0] >= MIN_CURVATURE
            resid_ok = rms <= MAX_FIT_RESID_PX
            extrap_ok = _within_guard(fy, ya) and _within_guard(fx, xa)

            if curvature_ok and resid_ok and extrap_ok:
                return (fx, fy), M_PARAB
        except (np.linalg.LinAlgError, ValueError):
            pass  # ajuste mal condicionado -> cae a lineal

    # Fallback LINEAL entre las dos detecciones reales que bordean el hueco
    # (idéntico a touch_machine; no regresamos respecto a lo que ya hacía CLARA).
    xa0, ya0 = x[a], y[a]
    xb0, yb0 = x[b], y[b]
    if np.isnan(xa0) or np.isnan(xb0) or np.isnan(ya0) or np.isnan(yb0):
        return None, None
    u = t_fill / (gap + 1.0)
    fx = xa0 + (xb0 - xa0) * u
    fy = ya0 + (yb0 - ya0) * u
    return (fx, fy), M_LINEAR


def _within_guard(filled, anchors_vals):
    """True si los valores rellenados no se disparan fuera del rango de las
    anclas más un margen (corta extrapolaciones explosivas de polyfit)."""
    lo, hi = float(np.min(anchors_vals)), float(np.max(anchors_vals))
    span = max(hi - lo, 1.0)
    margin = EXTRAP_GUARD_FACTOR * span
    return bool(np.all(filled >= lo - margin) and np.all(filled <= hi + margin))


# ─── 3. Aplicar al scouting_data (ball_track reparado) ──────────────────

def apply_to_scouting(data, max_gap=None):
    """Produce un dict NUEVO con un ball_track reparado.

    - Conserva TODAS las detecciones reales tal cual (no las toca).
    - Conserva los rellenos previos (Kalman) en frames que NO reparamos, para no
      bajar la cobertura que CLARA ya tenía.
    - Sobre los frames que reparamos, emite/pisa una entrada con la posición
      física y los campos: is_interpolated=True, inpaint="parabolic"|"linear".
      (court_x/court_y quedan en null: aquí no tenemos la homografía; touch_machine
      ya sabe proyectar/atribuir con lo que haya.)

    Devuelve (new_data, diag) donde diag es el dict de diagnóstico (sección 4).
    new_data es una copia superficial de `data` con ball_track reemplazado: el
    original NO se muta de forma destructiva.
    """
    loaded = load_track(data)
    if loaded is None:
        # Degradación con gracia: sin datos, devolvemos copia intacta.
        new_data = dict(data)
        return new_data, {"error": "ball_track vacío o insuficiente"}

    frames, x, y, present = loaded
    fps = float(data.get("fps") or 30.0)
    x_rep, y_rep, method = inpaint_trajectory(frames, x, y, present, fps, max_gap)

    f_min = int(frames[0])

    # Partimos del ball_track original indexado por frame (preserva court_x/y,
    # conf, rellenos Kalman, etc.).
    out_by_frame = {}
    for d in data.get("ball_track", []):
        out_by_frame[int(d["frame"])] = dict(d)  # copia: no mutar el original

    n_real_before = 0
    for d in data.get("ball_track", []):
        if not d.get("is_interpolated", False):
            n_real_before += 1

    # Inyectar los frames reparados POR NOSOTROS (parabolic/linear) que no sean
    # detecciones reales. Nunca pisamos una detección real.
    for i, fr in enumerate(frames):
        m = method[i]
        if m not in (M_PARAB, M_LINEAR):
            continue
        fr = int(fr)
        existing = out_by_frame.get(fr)
        if existing is not None and not existing.get("is_interpolated", False):
            continue  # es real -> intocable
        out_by_frame[fr] = {
            "frame": fr,
            "img_x": float(x_rep[i]),
            "img_y": float(y_rep[i]),
            "is_interpolated": True,
            "court_x": None,
            "court_y": None,
            "conf": 0.0,
            "inpaint": m,
        }

    new_track = [out_by_frame[k] for k in sorted(out_by_frame)]

    new_data = dict(data)  # copia superficial; reemplazamos sólo ball_track
    new_data["ball_track"] = new_track
    new_data["ball_inpaint_version"] = VERSION

    diag = diagnose(frames, present, method, n_real_before, len(new_track))
    new_data["ball_inpaint_diag"] = diag
    return new_data, diag


# ─── 4. Diagnóstico ─────────────────────────────────────────────────────

def diagnose(frames, present, method, n_real_before, n_after):
    """Métrica de cobertura: frames con posición antes vs después + % por método.

    "Antes" = sólo detecciones reales (lo que el detector vio de verdad).
    "Después" = reales + reparados por nosotros. El delta es el recall efectivo
    recuperado por la reparación física.
    """
    n_total = len(frames)
    counts = {M_REAL: 0, M_PARAB: 0, M_LINEAR: 0, M_GAP: 0}
    for m in method:
        counts[m] = counts.get(m, 0) + 1

    n_with_pos_after = counts[M_REAL] + counts[M_PARAB] + counts[M_LINEAR]
    pct = {k: (round(100.0 * v / n_total, 1) if n_total else 0.0)
           for k, v in counts.items()}

    return {
        "frames_span": int(n_total),
        "real_detections": int(np.sum(present)),
        "with_position_before": int(np.sum(present)),
        "with_position_after": int(n_with_pos_after),
        "recovered_frames": int(n_with_pos_after - int(np.sum(present))),
        "by_method": {k: int(v) for k, v in counts.items()},
        "by_method_pct": pct,
        "ball_track_len_before": int(n_real_before),  # entradas reales en el JSON
        "ball_track_len_after": int(n_after),
    }


def print_diag(diag):
    """Imprime el diagnóstico de forma legible (símbolos seguros en cp1252 ya
    reconfigurado en __main__)."""
    if "error" in diag:
        print(f"⚠ {diag['error']}")
        return
    print("┌─ ball_inpaint diagnóstico ───────────────")
    print(f"│  span de frames:        {diag['frames_span']}")
    print(f"│  con posición ANTES:    {diag['with_position_before']} "
          f"(detecciones reales)")
    print(f"│  con posición DESPUÉS:  {diag['with_position_after']} "
          f"(+{diag['recovered_frames']} recuperados)")
    bm, bmp = diag["by_method"], diag["by_method_pct"]
    print(f"│  por método:")
    for k in (M_REAL, M_PARAB, M_LINEAR, M_GAP):
        print(f"│     {k:<10} {bm.get(k, 0):>6}  ({bmp.get(k, 0):>5}%)")
    print("└──────────────────────────────────────────")


# ─── 5. Orquestación standalone ─────────────────────────────────────────

def run(scouting_path, out_path=None, max_gap=None):
    scouting_path = Path(scouting_path)
    with open(scouting_path, encoding="utf-8") as f:
        data = json.load(f)

    bt = data.get("ball_track") or []
    print(f"▸ ball_track:  {len(bt)} entradas")
    fps = data.get("fps")
    print(f"▸ fps:         {fps}")

    new_data, diag = apply_to_scouting(data, max_gap=max_gap)
    print_diag(diag)

    if out_path is None:
        out_path = scouting_path.with_name(scouting_path.stem + "_inpaint.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(new_data, f, indent=2, ensure_ascii=False)
    print(f"✓ {out_path}")
    return new_data, diag


# ─── 6. ANDAMIO InpaintNet-style (gateado por torch) ────────────────────
# Camino OPCIONAL para cuando haya datos de trayectoria + GPU: una mini-red
# Conv1d sobre [x, y, present] -> [x, y] reparados, en el espíritu del InpaintNet
# de TrackNetV3 (que aprende a rellenar la trayectoria a partir de la secuencia
# entera, no de un ajuste local). Mismo patrón de degradación con gracia que
# temporal_touch_head.py: si falta torch, esto no corre y el camino model-free
# de arriba sigue funcionando YA. NO es el camino principal.

INP_FEATURES = ["x_n", "y_n", "present"]  # entrada normalizada por tamaño de frame
INP_N_FEAT = len(INP_FEATURES)


def build_inpaint_features(data, frame_wh=None):
    """scouting_data -> (frames, X[T,3], target[T,2], mask[T]).

    X = [x_norm, y_norm, present]; en los huecos x/y van a 0 y present=0 (la red
    aprende a ignorarlos). target son x/y normalizados (sólo definido donde hay
    real). mask marca los frames con detección real (para la pérdida). Reusa
    load_track — los MISMOS insumos que el camino model-free.
    """
    loaded = load_track(data)
    if loaded is None:
        z = np.zeros((0,), np.float32)
        return z, np.zeros((0, INP_N_FEAT), np.float32), \
            np.zeros((0, 2), np.float32), np.zeros((0,), np.float32)
    frames, x, y, present = loaded
    W, H = frame_wh or _infer_wh(x, y)
    xn = np.nan_to_num(x / W, nan=0.0)
    yn = np.nan_to_num(y / H, nan=0.0)
    pr = present.astype(np.float32)
    X = np.stack([xn * pr, yn * pr, pr], axis=1).astype(np.float32)
    target = np.stack([xn, yn], axis=1).astype(np.float32)
    return frames, X, target, pr


def _infer_wh(x, y):
    """Tamaño de frame para normalizar. 720p por defecto (footage objetivo de
    CLARA); si las coords exceden 1280x720, usa el máximo observado."""
    xs = x[~np.isnan(x)]
    ys = y[~np.isnan(y)]
    mx = float(np.max(xs)) if len(xs) else 1280.0
    my = float(np.max(ys)) if len(ys) else 720.0
    if mx <= 1280 and my <= 720:
        return 1280.0, 720.0
    return max(mx, 1.0), max(my, 1.0)


def _build_inpaint_model(n_feat=INP_N_FEAT, ch=32):
    """Conv1d 1D (campo receptivo dilatado) [x,y,present] -> [x,y]. Acausal/
    centrado (same-padding): ve pasado y futuro, correcto para reparación OFFLINE.
    Estilo InpaintNet pero compacto para CPU."""
    import torch.nn as nn

    class InpaintNet1D(nn.Module):
        def __init__(self):
            super().__init__()

            def block(cin, cout, d):
                return nn.Sequential(
                    nn.Conv1d(cin, cout, 5, padding=2 * d, dilation=d),
                    nn.BatchNorm1d(cout), nn.GELU())

            self.net = nn.Sequential(
                block(n_feat, ch, 1), block(ch, ch, 2),
                block(ch, ch, 4), block(ch, ch, 8))
            self.head = nn.Conv1d(ch, 2, 1)  # -> x, y normalizados

        def forward(self, x):           # x: (B, T, F)
            h = self.net(x.transpose(1, 2))
            return self.head(h).transpose(1, 2)  # (B, T, 2)

    return InpaintNet1D()


def _smoke_model(data):
    """Forward/backward de juguete: verifica que el andamio entrenable corre.
    Degrada con gracia si falta torch."""
    frames, X, target, mask = build_inpaint_features(data)
    print(f"inpaint features: {X.shape[0]} frames × {X.shape[1]} feats {INP_FEATURES}")
    if X.shape[0] < 10:
        print("⚠ pocos frames de balón para el smoke del modelo")
        return
    try:
        import torch
    except ImportError:
        print("torch no instalado — andamio de features OK, modelo no probado "
              "(el camino model-free no necesita torch)")
        return
    model = _build_inpaint_model()
    xb = torch.tensor(X[None])
    out = model(xb)
    print(f"forward OK: input {tuple(xb.shape)} → output {tuple(out.shape)}")
    tgt = torch.tensor(target[None])
    m = torch.tensor(mask[None])[..., None]
    # pérdida sólo en frames reales (la red rellena el resto, no se penaliza ahí)
    loss = (((out - tgt) ** 2) * m).sum() / (m.sum() + 1e-6)
    loss.backward()
    print(f"backward OK: loss={loss.item():.5f}, params con grad="
          f"{sum(p.grad is not None for p in model.parameters())}")
    print("✓ andamio runnable. Para entrenar de verdad: trayectorias GT densas "
          "(real en los frames hoy ocluidos) + loop estilo train_utils.")


# ─── Entrada CLI ────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description=f"ball_inpaint v{VERSION}")
    p.add_argument("scouting_json", help="ruta al scouting_data.json de CLARA")
    p.add_argument("--out", help="JSON reparado (default: ..._inpaint.json)")
    p.add_argument("--max-gap", type=int, default=None,
                   help="hueco máx (frames) a reparar (default: ~0.6 s, piso 8)")
    p.add_argument("--smoke-model", action="store_true",
                   help="corre el smoke del andamio InpaintNet-style (necesita torch)")
    args = p.parse_args()

    if args.smoke_model:
        with open(args.scouting_json, encoding="utf-8") as f:
            data = json.load(f)
        _smoke_model(data)
        return
    run(args.scouting_json, args.out, max_gap=args.max_gap)


if __name__ == "__main__":
    try:  # ✓/▸/└ revientan en consolas Windows cp1252 sin esto
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
