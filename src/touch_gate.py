#!/usr/bin/env python3
"""
touch_gate.py v0.1 — Guarda espacial para la atribución de toques de CLARA.

EL PROBLEMA
-----------
`touch_machine.attribute_touches` asigna cada pico de aceleración del balón a la
jugadora más cercana EN METROS (`player_distance_m`: distancia balón→centroide en
coords de cancha). Con perspectiva eso NO refleja si el balón estaba de verdad
sobre el cuerpo de la jugadora: en el contacto el balón está 2-3 m de ALTURA y la
homografía (plano del piso) proyecta ese punto metros más allá de los pies, así
que `MAX_ATTRIBUTION_DIST_M` es deliberadamente laxo (3 m). En los scrambles eso
produce toques fantasma — el balón al otro lado de la cancha atribuido a alguien
que ni lo tocó.

LA SOLUCIÓN
-----------
Medir la distancia balón→silueta EN PÍXELES, donde todo está donde se ve, contra
los keypoints Y los segmentos de extremidades de la pose, normalizada por el
tamaño aparente del cuerpo (torso → estatura). Si el balón está demasiado lejos
del cuerpo de la jugadora atribuida → la atribución se cae. CLARA ya guarda lo que
hace falta en `raw_tracks.json` (con `--pose rtmlib`): `bbox` y
`pose = {kp, sc, avg}` frame a frame, en los mismos píxeles que el balón
(`touch.img_x/img_y`).

CÓMO ENTRA EN EL PIPELINE
-------------------------
(a) Inline en touch_machine (el fix de verdad): si `raw_tracks.json` está junto al
    `scouting_data.json`, `touch_machine` llama a `gate_attributed_touches` tras
    la atribución — anota cada toque con gate_ratio/gate_verdict/contact_confidence
    y DESATRIBUYE (track_id→None) los espacialmente imposibles antes de agrupar
    rallies. Sin `raw_tracks.json` el comportamiento es idéntico al anterior.
(b) Post-filtro standalone (re-validar salidas viejas, como play_gate):
        python src/touch_gate.py results/scouting_data_enriched.json

LÍMITE HONESTO
--------------
Esto confirma PROXIMIDAD, no CAUSALIDAD. Junto con el pico de aceleración (que
dice "algo le pasó al balón") es mucho más fiable, pero no prueba el contacto:
mata lo espacialmente imposible (más de la mitad de las atribuciones en footage de
juego real), no prueba "ella tocó" vs "el balón pasó cerca". La causalidad real la
da el event-spotting temporal (T-DEED / E2E-Spot, ver docs/event_spotting.md), que
ve la trayectoria inflexionar SOBRE el cuerpo. Esta guarda es la ganancia de
precisión barata de hoy y filtra candidatos para el modelo pesado del día de
mañana — no son excluyentes.
"""
import argparse
import json
import math
from pathlib import Path

VERSION = "0.2"

# ─── Perillas a calibrar contra tu video real ──────────────────────────
# Umbrales del cociente distancia/estatura (en "estaturas"):
ACCEPT_RATIO = 0.50   # <= esto: el balón está en contacto/alcance → real
REJECT_RATIO = 1.00   # >= esto: más de una estatura de distancia → imposible
                      # Entre ambos queda la banda "suspect" (un dig clavado real
                      # y un casi-no-lo-toca se confunden ahí): se conserva marcado
                      # con contact_confidence bajo, NO se tira.
KP_CONF_MIN = 0.30    # confianza mínima por keypoint para fiarse de él (igual que
                      # jump_index.py / pose_rtmlib.py)
MATCH_WINDOW_S = 0.30 # ventana temporal para casar el frame del toque con una
                      # muestra de raw_tracks.json. Acota el pre/post-stitch:
                      # raw_tracks.json es PRE-cosido y el track_id del toque es el
                      # superviviente POST-cosido — su muestra puede caer en un
                      # frame vecino. Fuera de la ventana → "unknown" (se conserva,
                      # nunca se tira por falta de dato).

# ─── Señal de alerta a calibración ─────────────────────────────────────
# Fracción de toques ATRIBUIDOS rechazados espacialmente que dispara una
# advertencia de posible mala calibración (homografía desplazada, cancha mal
# orientada, pixel_corners erróneos). Se calcula sobre la base de toques que
# TENÍAN track_id (excluye unattributed), para no diluir la señal con toques
# que nunca pasaron por atribución.
REJECTION_RATE_WARN_THRESHOLD = 0.50  # >50% de atribuciones caídas → warning

# Esqueleto COCO-17 (mismos índices que pose_rtmlib.py). Segmentos para medir
# contacto en antebrazo/muslo, no sólo en las articulaciones; incluye piernas
# (un dig bajo / pancake toca cerca de los pies y debe contar) y cuello/cabeza
# (0,3,4 → hombros) para no dejar hueco arriba.
COCO_EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12),
              (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
              (3, 5), (4, 6), (0, 5), (0, 6)]

# COCO-WholeBody-133 añade pies (17-22) y manos (91-132). Si la pose viene en
# wholebody (rtmlib RTMW/wholebody en vez de body-17), medimos también los
# segmentos del PIE (tobillo→dedos/talón) para el dig/pancake bajo, donde el balón
# toca cerca de los pies. Los keypoints de MANO (sets/remates/bloqueos) ya entran
# como PUNTOS en ball_to_body_px (usa todos los kp presentes), así que con wholebody
# el contacto balón-dedos mejora gratis. Para activarlo, pose_rtmlib debe emitir
# wholebody (cambiar el modelo rtmlib); este gate es backward-compat: con body-17
# usa solo COCO_EDGES.
WHOLEBODY_FOOT_EDGES = [(15, 17), (15, 18), (15, 19),   # tobillo izq → dedos/talón
                        (16, 20), (16, 21), (16, 22)]   # tobillo der → dedos/talón


def _body_edges(n_kp):
    """Segmentos de cuerpo según el nº de keypoints (backward-compat con body-17)."""
    return COCO_EDGES + WHOLEBODY_FOOT_EDGES if n_kp >= 23 else COCO_EDGES


# ─── 1. Geometría: balón → silueta, en píxeles ─────────────────────────

def _pt_seg(px, py, ax, ay, bx, by):
    """Distancia de un punto (px,py) al segmento AB."""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _kp_ok(kp, kp_conf, i, conf_thr):
    """¿El keypoint i es usable? Valida AMBOS arrays (un JSON externo puede traer
    kp/sc de largos distintos) y la confianza si la hay — mismo blindaje que
    jump_index._pt_y, que evitaba un IndexError latente."""
    if i >= len(kp):
        return False
    if kp_conf is not None and (i >= len(kp_conf) or kp_conf[i] < conf_thr):
        return False
    return True


def ball_to_body_px(ball_xy, kp, bbox, kp_conf=None, conf_thr=KP_CONF_MIN):
    """Distancia mínima en px del balón al cuerpo (keypoints + segmentos).

    Si no hay pose usable (sin --pose, o todos los keypoints por debajo de
    `conf_thr`) cae al borde del bbox — más grueso pero válido: igual tumba lo
    espacialmente imposible (balón al otro lado de la cancha).
    """
    bx, by = ball_xy
    best = float("inf")
    if kp:
        for i in range(len(kp)):
            if not _kp_ok(kp, kp_conf, i, conf_thr):
                continue
            best = min(best, math.hypot(bx - kp[i][0], by - kp[i][1]))
        for a, b in _body_edges(len(kp)):
            if not (_kp_ok(kp, kp_conf, a, conf_thr)
                    and _kp_ok(kp, kp_conf, b, conf_thr)):
                continue
            best = min(best, _pt_seg(bx, by, kp[a][0], kp[a][1],
                                     kp[b][0], kp[b][1]))
    if best == float("inf"):
        x1, y1, x2, y2 = bbox
        dx = max(x1 - bx, 0.0, bx - x2)
        dy = max(y1 - by, 0.0, by - y2)
        best = math.hypot(dx, dy)
    return best


def body_scale_px(kp, bbox, kp_conf=None, conf_thr=KP_CONF_MIN):
    """Tamaño aparente del cuerpo en px, robusto a la postura agachada.

    Usa el torso (hombros→cadera, ~0.45x estatura → x2.2 ≈ estatura completa) y
    nunca menos que el alto del bbox. Agachada: el bbox encoge pero el torso
    aguanta, así que el cociente no se dispara en un dig.
    """
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    if kp and all(_kp_ok(kp, kp_conf, i, conf_thr) for i in (5, 6, 11, 12)):
        sx, sy = (kp[5][0] + kp[6][0]) / 2, (kp[5][1] + kp[6][1]) / 2
        hx, hy = (kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2
        torso = math.hypot(sx - hx, sy - hy)
        if torso > 1:
            return max(h, 2.2 * torso)   # 2.2*torso ~ estatura completa
    return max(h, 1.0)


def gate_touch(ball_xy, kp, bbox, kp_conf=None,
               accept=ACCEPT_RATIO, reject=REJECT_RATIO, conf_thr=KP_CONF_MIN):
    """Evalúa un toque YA atribuido.

    Devuelve (ratio, verdict, contact_conf):
      ratio        = distancia balón→silueta / tamaño cuerpo (en "estaturas")
      verdict      ∈ {"real", "suspect", "reject"}
      contact_conf ∈ [0, 1]  (1 en contacto, decae linealmente en la banda suspect)
    Uso típico: si verdict == "reject" → la atribución se cae.
    """
    d = ball_to_body_px(ball_xy, kp, bbox, kp_conf, conf_thr)
    s = body_scale_px(kp, bbox, kp_conf, conf_thr)
    r = d / s if s > 0 else float("inf")
    if r <= accept:
        return r, "real", 1.0
    if r < reject:
        denom = max(reject - accept, 1e-9)
        cc = max(0.0, min(1.0, 1.0 - (r - accept) / denom))
        return r, "suspect", cc
    return r, "reject", 0.0


# ─── 2. Lectura de raw_tracks.json + casado por frame ──────────────────

def load_raw_tracks(path):
    """raw_tracks.json de CLARA → {tid_str: [samples ordenadas por frame]}.

    Cada sample trae 'frame', 'bbox' [x1,y1,x2,y2] y, con --pose, 'pose'={kp,sc,avg}.
    Las claves son los IDs PRE-cosido; el superviviente POST-cosido (el track_id
    de un toque) conserva su ID original (stitch_tracks funde B dentro de A y
    mantiene A), así que casa contra estas claves.
    """
    data = json.loads(Path(path).read_text())
    out = {}
    for tid, samples in data.items():
        if isinstance(samples, list) and samples:
            out[str(tid)] = sorted(samples, key=lambda s: (s.get("frame") or 0))
    return out


def canonical_poses(raw_tracks, scouting):
    """Apply both stitch stages by source ID *and time*, excluding rejected samples."""
    rows = scouting.get("tracks")
    if not isinstance(rows, list) or not any("raw_spans" in r for r in rows):
        return raw_tracks  # legacy file
    from bisect import bisect_left, bisect_right
    out = {}
    frames = {}
    for row in rows:
        samples = []
        for raw, start, end in row.get("raw_spans", ()):
            key = str(raw)
            source = raw_tracks.get(key, ())
            if key not in frames:
                frames[key] = [s["frame"] for s in source]
            keys = frames[key]
            samples.extend(source[bisect_left(keys, start):bisect_right(keys, end)])
        if samples:
            out[str(row["id"])] = samples
    return out


def _nearest_sample(samples, frame, max_gap):
    """La muestra cuyo frame está más cerca de `frame`, o None si la más cercana
    queda a más de `max_gap` frames (evita gatear contra una pose lejana)."""
    if not samples or frame is None:
        return None
    best, best_d = None, None
    for s in samples:
        sf = s.get("frame")
        if sf is None:
            continue
        d = abs(sf - frame)
        if best_d is None or d < best_d:
            best, best_d = s, d
    if best is None or best_d > max_gap:
        return None
    return best


def pose_bbox_at(raw_tracks, track_id, frame, max_gap):
    """(kp, sc, bbox) de la jugadora `track_id` en `frame` (o vecino dentro de
    `max_gap`), o None si no hay muestra usable. kp/sc pueden ser None (sin pose);
    bbox es obligatorio (es el fallback de la guarda)."""
    samples = raw_tracks.get(str(track_id))
    if not samples:
        return None
    s = _nearest_sample(samples, frame, max_gap)
    if s is None:
        return None
    bbox = s.get("bbox")
    if not bbox:
        return None
    pose = s.get("pose") or {}
    return pose.get("kp"), pose.get("sc"), bbox


# ─── 3. La política: gatear los toques atribuidos ──────────────────────

def match_window_frames(fps):
    """Ventana de casado en frames a partir del fps (mín. 3)."""
    return max(3, int(round(MATCH_WINDOW_S * (fps or 30.0))))


def gate_attributed_touches(touches, raw_tracks, fps,
                            accept=ACCEPT_RATIO, reject=REJECT_RATIO,
                            match_window=None,
                            rejection_rate_warn=REJECTION_RATE_WARN_THRESHOLD):
    """Aplica la guarda espacial a una lista de toques YA atribuidos (in-place).

    Para cada toque con `track_id`:
      - busca la pose/bbox de esa jugadora en el frame del toque (±ventana);
      - sin muestra usable → gate_verdict="unknown" y CONSERVA la atribución
        (ausencia de dato no es evidencia de error);
      - con muestra → anota gate_ratio/gate_verdict/contact_confidence y, si el
        veredicto es "reject", DESATRIBUYE: guarda `gate_rejected_track_id`,
        pone `track_id=None` (el toque sigue ahí — algo le pasó al balón — pero
        ya no se le cuelga falsamente a una jugadora).

    Devuelve un dict-resumen con:
      - counts por veredicto
      - rejected_attributions: total de atribuciones caídas
      - rejection_rate: fracción de toques atribuidos que fueron rechazados
        (0.0–1.0). Solo considera toques que TENÍAN track_id (excluye
        unattributed), para no diluir la señal.
      - rejection_warning: True si rejection_rate > rejection_rate_warn.
        Umbral alto (>50%) sugiere mala calibración (homografía desplazada,
        cancha mal orientada, pixel_corners erróneos).
    """
    win = match_window if match_window is not None else match_window_frames(fps)
    counts = {"real": 0, "suspect": 0, "reject": 0,
              "unknown": 0, "unattributed": 0}
    rejected = 0
    for t in touches:
        tid = t.get("track_id")
        if tid is None:
            counts["unattributed"] += 1
            continue
        got = pose_bbox_at(raw_tracks, tid, t.get("frame"), win)
        bx, by = t.get("img_x"), t.get("img_y")
        if got is None or bx is None or by is None:
            t["gate_verdict"] = "unknown"
            counts["unknown"] += 1
            continue
        kp, sc, bbox = got
        ratio, verdict, cc = gate_touch((bx, by), kp, bbox, kp_conf=sc,
                                        accept=accept, reject=reject)
        
        # Penalización por interpolación de Kalman, sobre contact_confidence.
        # NO se compone con _interpolation_confidence de ball_tracker: ésa vive en
        # ball_track["conf"] y sólo es desempate por-frame en reconstruct_ball;
        # NUNCA llega al toque. No hay doble conteo: son cantidades distintas.
        #
        # DEUDA CONOCIDA (Fase 2 — hardening del Kalman): los toques que produce
        # touch_machine.detect_touches NO llevan 'gap_frames', así que
        # `t.get("gap_frames")` es siempre None → la rama exponencial de abajo
        # está INERTE y SIEMPRE se aplica el ×0.6 fijo. La penalización
        # "proporcional al gap" que se anunciaba aquí no ocurre hoy. Se conserva la
        # rama por si un productor futuro propaga gap_frames al toque.
        # Además, OJO: cc sólo alimenta contact_confidence (metadato reportado);
        # NO decide el conteo ni la atribución de toques — eso lo hace
        # verdict=="reject", derivado del ratio en píxeles, independiente de cc.
        if t.get("is_interpolated", False):
            gap = t.get("gap_frames", None)
            if gap is not None and gap > 0:
                # decaimiento exponencial (half-life ~4.3 frames). Inactivo hoy.
                cc *= max(0.30, 0.85 ** gap)
            else:
                cc *= 0.6  # RUTA REAL hoy: gap_frames no se propaga al toque
            
        t["gate_ratio"] = round(ratio, 3) if ratio != float("inf") else None
        t["gate_verdict"] = verdict
        t["contact_confidence"] = round(cc, 3)
        counts[verdict] += 1
        if verdict == "reject":
            t["gate_rejected_track_id"] = tid
            t["track_id"] = None
            rejected += 1

    # ── rejection_rate: fracción de atribuciones caídas sobre la base de
    #     toques que TENÍAN track_id (excluye unattributed). Una tasa alta
    #     (>50%) es una señal fuerte de mala calibración.
    attributed_touches = (counts["real"] + counts["suspect"]
                          + counts["reject"] + counts["unknown"])
    rejection_rate = (rejected / attributed_touches) if attributed_touches > 0 else 0.0

    return {
        "version": VERSION,
        "counts": counts,
        "rejected_attributions": rejected,
        "rejection_rate": round(rejection_rate, 4),
        "rejection_warning": rejection_rate > rejection_rate_warn,
        "rejection_rate_warn_threshold": rejection_rate_warn,
        "match_window_frames": win,
        "accept_ratio": accept,
        "reject_ratio": reject,
        "n_touches": len(touches),
    }


# ─── 4. CLI: post-filtro standalone (re-validar salidas viejas) ────────
#   python touch_gate.py <scouting_data_enriched.json | carpeta_clip>
# Necesita raw_tracks.json (junto al JSON, o vía --raw-tracks). Sin él no puede
# gatear: por eso, para auditar después, exporta SIEMPRE raw_tracks.json (CLARA
# lo hace con --pose rtmlib).

def _resolve_paths(target, raw_tracks_arg):
    """Acepta una carpeta (busca los archivos dentro) o el JSON enriquecido
    directo. Devuelve (enriched_path, raw_tracks_path)."""
    p = Path(target)
    if p.is_dir():
        enriched = p / "scouting_data_enriched.json"
        rt = Path(raw_tracks_arg) if raw_tracks_arg else p / "raw_tracks.json"
    else:
        enriched = p
        rt = Path(raw_tracks_arg) if raw_tracks_arg else p.with_name("raw_tracks.json")
    return enriched, rt


def run(target, raw_tracks_arg=None, out_path=None,
        accept=ACCEPT_RATIO, reject=REJECT_RATIO,
        rejection_rate_warn=REJECTION_RATE_WARN_THRESHOLD):
    import device_utils
    device_utils.enable_utf8_stdout()

    enriched, rt_path = _resolve_paths(target, raw_tracks_arg)
    if not enriched.exists():
        raise FileNotFoundError(
            f"No encuentro {enriched}. Corre antes touch_machine "
            "(-> *_enriched.json) o apunta al JSON enriquecido directo.")
    if not rt_path.exists():
        raise FileNotFoundError(
            f"No encuentro {rt_path}. La guarda espacial necesita raw_tracks.json "
            "(CLARA lo exporta con --pose rtmlib). Sin él no se puede re-validar.")

    data = json.loads(enriched.read_text())
    raw_tracks = canonical_poses(load_raw_tracks(rt_path), data)
    fps = data.get("fps", 30.0)
    touches = data.get("touches", [])

    print(f"▸ toques:      {len(touches)}")
    print(f"▸ tracks (raw): {len(raw_tracks)}  | fps {fps:.1f}")

    stats = gate_attributed_touches(touches, raw_tracks, fps, accept, reject,
                                    rejection_rate_warn=rejection_rate_warn)

    print(f"\n{'toque':<18}{'ratio':>7}  {'verdict':<9}{'conf':>6}")
    print("-" * 44)
    for t in touches:
        if "gate_verdict" not in t:
            continue
        lbl = f"r{t.get('rally_id')}s{t.get('seq_in_rally')} f{t.get('frame')}"
        r = t.get("gate_ratio")
        r_s = f"{r:>7.2f}" if isinstance(r, (int, float)) else f"{'—':>7}"
        cc = t.get("contact_confidence")
        cc_s = f"{cc:>6.2f}" if isinstance(cc, (int, float)) else f"{'—':>6}"
        print(f"{lbl:<18}{r_s}  {t['gate_verdict']:<9}{cc_s}")
    print("-" * 44)
    print(f"resumen: {stats['counts']}  |  {stats['rejected_attributions']} "
          f"atribuciones caídas (reject)")
    print(f"rejection rate: {stats['rejection_rate']:.2%} "
          f"(umbral warning: {stats['rejection_rate_warn_threshold']:.0%})")
    if stats["rejection_warning"]:
        print(
            f"\n⚠⚠  ALERTA DE CALIBRACIÓN: {stats['rejection_rate']:.0%} de las "
            f"atribuciones fueron rechazadas espacialmente "
            f"(>{stats['rejection_rate_warn_threshold']:.0%}).\n"
            f"    Posibles causas:\n"
            f"      - Homografía desplazada o mal orientada\n"
            f"      - pixel_corners incorrectos en cal.json\n"
            f"      - Cámara en movimiento sin --track-court\n"
            f"      - Cancha mal dimensionada (court_size_m)\n"
            f"    Revisa la calibración y re-corre."
        )

    data["touch_gate_version"] = VERSION
    data["touch_gate_summary"] = stats

    if out_path is None:
        # componible como play_gate: si ya es *_enriched escribe encima (añade
        # campos), si no crea el hermano.
        out_path = (enriched if enriched.stem.endswith("_enriched")
                    else enriched.with_name(enriched.stem + "_enriched.json"))
    Path(out_path).write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(f"✓ {out_path}")
    return data


def main():
    ap = argparse.ArgumentParser(
        description=f"touch_gate v{VERSION} — guarda espacial de toques (post-proc)")
    ap.add_argument("target",
                    help="scouting_data_enriched.json (o la carpeta del clip)")
    ap.add_argument("--raw-tracks", default=None,
                    help="ruta a raw_tracks.json (default: junto al JSON)")
    ap.add_argument("--out", default=None, help="JSON de salida (default: in-place)")
    ap.add_argument("--accept", type=float, default=ACCEPT_RATIO,
                    help=f"umbral 'real' en estaturas (default {ACCEPT_RATIO})")
    ap.add_argument("--reject", type=float, default=REJECT_RATIO,
                    help=f"umbral 'reject' en estaturas (default {REJECT_RATIO})")
    ap.add_argument("--rejection-rate-warn", type=float,
                    default=REJECTION_RATE_WARN_THRESHOLD,
                    help=f"umbral de rejection rate que dispara warning de "
                         f"calibración (default {REJECTION_RATE_WARN_THRESHOLD})")
    a = ap.parse_args()
    run(a.target, a.raw_tracks, a.out, a.accept, a.reject,
        rejection_rate_warn=a.rejection_rate_warn)


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    main()
