#!/usr/bin/env python3
"""event_labels.py v0.2 — Bootstrap de labels para Precise Event Spotting.

Alineado con el dataset VolleyVision (7 clases) y preparado para exportar a
entrenamiento E2E-Spot / T-DEED en Google Colab.

Clases VolleyVision:
  1. SERVE (saque)
  2. RECEPTION (recepción del saque)
  3. SET (colocada)
  4. ATTACK (remate/ataque)
  5. BLOCK (bloqueo)
  6. DIG (defensa de remate)
  7. FREEBALL (pase fácil o toque no clasificado)

Uso:
    python event_labels.py results/scouting_data_enriched.json --format e2espot
"""

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

VERSION = "0.2"

# ─── Taxonomía VolleyVision ───────────────────────────────────────────

class VolleyVision:
    SERVE = "serve"
    RECEPTION = "reception"
    SET = "set"
    ATTACK = "attack"
    BLOCK = "block"
    DIG = "dig"
    FREEBALL = "freeball"
    
    CLASSES = [SERVE, RECEPTION, SET, ATTACK, BLOCK, DIG, FREEBALL]
    
    @classmethod
    def get_id(cls, label):
        try:
            return cls.CLASSES.index(label)
        except ValueError:
            return -1

# ─── Lógica de Heurística (Weak Labels) ────────────────────────────────

# Banda (m) alrededor de la red para considerar un toque "en la red" (BLOQUEO).
NET_BAND_M = 1.0


def _seq_label(seq):
    """Etiqueta por POSICIÓN en el rally (heurística débil de siempre)."""
    return {0: VolleyVision.SERVE, 1: VolleyVision.RECEPTION,
            2: VolleyVision.SET, 3: VolleyVision.ATTACK}.get(
        seq, VolleyVision.FREEBALL)


def _net_geometry(data):
    """(net_y, court_len) en metros si la geometría es FIABLE, o None.

    None (→ se usa solo la heurística seq) cuando: es media cancha (la red queda
    en un borde), no hay court_size_m, o el aspecto no es ~2:1 (no es una cancha
    completa estándar y no podemos ubicar la red con confianza).
    """
    if data.get("half_court"):
        return None
    cs = data.get("court_size_m")
    if not (isinstance(cs, (list, tuple)) and len(cs) >= 2):
        return None
    try:
        a, b = float(cs[0]), float(cs[1])
    except (TypeError, ValueError):
        return None
    court_len, court_w = max(a, b), min(a, b)
    if court_w <= 0 or court_len / court_w < 1.5:
        return None
    raw_net = data.get("net_y")
    if raw_net is None:
        raw_net = (data.get("calibration") or {}).get("net_y")
    try:
        ny = float(raw_net) if raw_net is not None else None
    except (TypeError, ValueError):
        ny = None
    if ny is not None and 0.0 < ny < court_len:
        return ny, court_len
    return court_len / 2.0, court_len   # red a la mitad del eje largo (y)


def _court_side(court_y, net_y, court_len, margin=2.0):
    """('far'|'near', y) según el lado de la red (convención canónica CLARA:
    y=0 línea de fondo lejana, y=court_len línea cercana), o (None, None) si
    court_y es implausible (fuera de cancha ± margin)."""
    if court_y is None:
        return None, None
    try:
        y = float(court_y)
    except (TypeError, ValueError):
        return None, None
    if not (-margin <= y <= court_len + margin):
        return None, None
    return ("far" if y < net_y else "near"), y


def _geo_refine(seq, i, sides, ys, net_y):
    """Refina la etiqueta seq con geometría de red/lado. Devuelve una clase o None
    (None = no tocar, gana la heurística seq). CONSERVADOR: solo actúa cuando los
    lados de ambos extremos del cruce son plausibles."""
    s = sides[i]
    if s is None:
        return None
    s_next = sides[i + 1] if i + 1 < len(sides) else None
    s_prev = sides[i - 1] if i - 1 >= 0 else None
    cross_next = s_next is not None and s_next != s
    cross_prev = s_prev is not None and s_prev != s
    near_net = ys[i] is not None and abs(ys[i] - net_y) <= NET_BAND_M

    if seq == 0:
        return None  # SAQUE: no lo tocamos
    # La pelota cruza la red TRAS este toque → este toque la mandó al otro lado = ATAQUE
    if cross_next and seq >= 2:
        return VolleyVision.ATTACK
    # 3er toque que NO cruza la red → más probable SET que ATAQUE
    if seq == 3 and s_next is not None and not cross_next:
        return VolleyVision.SET
    # Primer toque tras un cruce (la pelota acaba de llegar del otro lado):
    if cross_prev and seq >= 2:
        return VolleyVision.BLOCK if near_net else VolleyVision.DIG
    return None  # sin señal clara → heurística seq (incl. el FREEBALL de seq>=4)


def touches_to_events(touches, label_heuristics=True, net_geom=None, *,
                      tracks=None, fps=None):
    """Convierte `touches[]` en eventos pre-clasificados.

    - Si el toque ya viene decodificado por `rally_engine` (balística 3D + Viterbi FIVB),
      preserva directamente su etiqueta verificada.
    - En caso contrario, usa la heurística secuencial refinada con geometría de red/lado
      anclada a los PIES de la jugadora en el piso (`z=0` desde `tracks`) o `pos_3d[1]`
      en vez de la proyección aérea del balón (eliminando paralaje de 2–3 m sobre la red).
    """
    from contact_events import player_pos_at_frame

    events = []
    track_idx = (
        {int(tid): sorted(ss, key=lambda s: s["frame"]) for tid, ss in tracks.items()}
        if tracks else None
    )
    max_gap = max(3, int(round(1.0 * (fps or 30.0))))

    # Agrupar por rally para tener contexto secuencial
    rallies = {}
    for t in touches:
        rallies.setdefault(t.get("rally_id", 0), []).append(t)

    net_y, court_len = net_geom if net_geom else (None, None)

    for rid, r_touches in rallies.items():
        r_touches.sort(key=lambda x: x["frame"])

        if net_y is not None:
            sides, ys = [], []
            for t in r_touches:
                cy_eff = None
                # 1) Priorizar pies en piso (z=0) de la jugadora que tocó el balón
                tid = t.get("track_id")
                if track_idx is not None and tid is not None and int(tid) in track_idx:
                    ppos = player_pos_at_frame(int(t["frame"]), track_idx[int(tid)], max_gap)
                    if ppos is not None and ppos[1] is not None:
                        cy_eff = float(ppos[1])
                # 2) Si no hay pies, usar Y real 3D de RallyEngine antes que proyección aérea plana
                if cy_eff is None and isinstance(t.get("pos_3d"), (list, tuple)) and len(t["pos_3d"]) >= 2:
                    cy_eff = float(t["pos_3d"][1])
                if cy_eff is None:
                    cy_eff = t.get("court_y")
                s, y = _court_side(cy_eff, net_y, court_len)
                sides.append(s)
                ys.append(y)
        else:
            sides = ys = None

        for i, t in enumerate(r_touches):
            label = VolleyVision.FREEBALL  # Default
            existing = str(t.get("label") or "").lower()
            src = str(t.get("label_source") or "")
            if src.startswith("rally_engine") and existing in VolleyVision.CLASSES:
                label = existing
            elif label_heuristics:
                seq = t.get("seq_in_rally", i)
                label = _seq_label(seq)
                if net_y is not None:
                    geo = _geo_refine(seq, i, sides, ys, net_y)
                    if geo is not None:
                        label = geo

            events.append({
                "frame": int(t["frame"]),
                "label": label,
                "track_id": t.get("track_id"),
                "player_id": t.get("player_id"),
                "rally_id": rid,
                "seq_in_rally": t.get("seq_in_rally", i)
            })

    return sorted(events, key=lambda x: x["frame"])


# ─── Fusión con AUDIO (intensidad del impacto) ──────────────────────────

# Qué tipo acústico (audio_events.classify_events) ESPERAS para cada etiqueta de
# visión. La visión clasifica por GEOMETRÍA (posición/red); el audio por FUERZA del
# impacto. Concordancia → sube confianza; discordancia → señal de revisar (p.ej. un
# "attack" geométrico SIN impacto fuerte suele ser una finta/tip).
_AUDIO_ESPERADO = {
    VolleyVision.SERVE: {"saque"},
    VolleyVision.ATTACK: {"remate", "remate/ataque"},
    VolleyVision.BLOCK: {"remate", "remate/ataque"},   # el bloqueo es contacto, suena
    VolleyVision.RECEPTION: {"toque"},
    VolleyVision.DIG: {"toque"},
    VolleyVision.SET: {"toque"},
    VolleyVision.FREEBALL: {"toque"},
}


def fuse_with_audio(events, data, tol_s=0.35):
    """Enriquece los eventos clasificados por VISIÓN con la señal de AUDIO (intensidad
    del impacto, `audio_events.classify_events`). La visión dice QUÉ (saque/ataque/…),
    el audio dice CUÁN FUERTE — juntos: confirman cuando concuerdan, distinguen un
    ATAQUE potente (remate) de una finta (tip), y marcan discordancias.

    ADITIVO: añade campos audio_* a cada evento, no borra nada. Sin `data['audio_events']`
    (clara.py --audio) devuelve los eventos intactos. Cruce por timestamp (frame/fps);
    el offset fino audio-video lo maneja touch_audio_fusion aguas arriba — aquí basta una
    tolerancia (tol_s)."""
    av = data.get("audio_events") or {}
    hits = av.get("hits")
    if not hits:
        return events                       # sin audio → eventos intactos
    try:
        import audio_events as ae
    except Exception as e:
        print(f"⚠ fusión de audio no aplicada ({e})")
        return events

    fps, _ = _meta(data)
    classified = ae.classify_events(hits, rallies=av.get("rallies"))
    for e in events:
        t_ev = e["frame"] / max(1e-6, fps)
        near = [a for a in classified if abs(a["t"] - t_ev) <= tol_s]
        if not near:
            e["audio_confirmed"] = False
            continue
        a = min(near, key=lambda a: abs(a["t"] - t_ev))
        e["audio_confirmed"] = True
        e["audio_strength"] = a["strength"]
        e["audio_tipo"] = a["tipo"]
        e["evt_confidence"] = ("alta" if a["tipo"] in _AUDIO_ESPERADO.get(e["label"], set())
                               else "media")
        if e["label"] == VolleyVision.ATTACK:
            e["attack_subtype"] = ("remate" if a["tipo"] in ("remate", "remate/ataque")
                                   else "finta/tip")
    return events


# ─── Exporters ─────────────────────────────────────────────────────────

def to_e2espot(data, events, video_name=None):
    """Genera la entrada para un video en el formato E2E-Spot."""
    fps, num_frames = _meta(data)
    entry = {
        "video": video_name or data.get("video") or "video",
        "num_frames": num_frames,
        "num_events": len(events),
        "fps": round(fps, 3),
        "events": [
            {
                "frame": e["frame"], 
                "label": e["label"],
                "label_id": VolleyVision.get_id(e["label"]),
                "comment": f"track_{e['track_id']} rally_{e['rally_id']}"
            }
            for e in events
        ],
    }
    return entry

def export_for_colab(data, events, scouting_path, export_dir="colab_training"):
    """
    Prepara la estructura de carpetas para llevarnos el dataset a Google Colab.
    """
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)
    
    video_name = data.get("video", scouting_path.stem)
    
    # 1. Guardar metadatos de clases
    classes_file = export_path / "classes.json"
    with open(classes_file, "w") as f:
        json.dump({"classes": VolleyVision.CLASSES}, f, indent=2)
        
    # 2. Generar labels en formato E2E-Spot
    labels_dir = export_path / "labels"
    labels_dir.mkdir(exist_ok=True)
    
    e2e_data = [to_e2espot(data, events, video_name)]
    labels_file = labels_dir / f"{video_name}_labels.json"
    with open(labels_file, "w") as f:
        json.dump(e2e_data, f, indent=2)
        
    print(f"🚀 [colab] Dataset preparado en: {export_dir}")
    print(f"  - Clases: {len(VolleyVision.CLASSES)}")
    print(f"  - Eventos: {len(events)}")
    print(f"  - Instrucción: Sube esta carpeta a tu Google Drive para el notebook T4.")


# ─── Utilidades ───────────────────────────────────────────────────────

def _meta(data):
    fps = data.get("fps", 60.0)
    num_frames = data.get("num_frames")
    if not num_frames and data.get("duration_s"):
        num_frames = int(round(float(data["duration_s"]) * float(fps)))
    return float(fps), int(num_frames or 0)

def label_histogram(events):
    return dict(Counter(e["label"] for e in events))


# ─── Orquestación ────────────────────────────────────────────────────

def run(scouting_path, out_format="both", export_colab=False):
    import device_utils
    device_utils.enable_utf8_stdout()
    
    scouting_path = Path(scouting_path)
    if not scouting_path.exists():
        print(f"❌ No existe: {scouting_path}")
        return

    with open(scouting_path) as f:
        data = json.load(f)

    touches = data.get("touches")
    if not touches:
        print("⚠ El JSON no tiene `touches`. Ejecuta primero src/rally_engine/engine.py.")
        return

    from contact_events import extract_tracks
    events = touches_to_events(
        touches, net_geom=_net_geometry(data),
        tracks=extract_tracks(data), fps=data.get("fps"),
    )
    events = fuse_with_audio(events, data)   # enriquece con la intensidad de audio si la hay
    hist = label_histogram(events)

    n_aud = sum(1 for e in events if e.get("audio_confirmed"))
    n_remate = sum(1 for e in events if e.get("attack_subtype") == "remate")
    print(f"▸ bootstrapping events: {len(events)}")
    print(f"▸ weak labels distribution: {hist}")
    if n_aud:
        print(f"▸ audio: {n_aud}/{len(events)} eventos con impacto corroborado "
              f"({n_remate} ataques confirmados como remate por fuerza)")

    stem = scouting_path.stem.replace("_enriched", "")
    
    if out_format in ("e2espot", "both"):
        p = scouting_path.with_name(f"{stem}_e2espot.json")
        with open(p, "w") as f:
            json.dump([to_e2espot(data, events)], f, indent=2)
        print(f"✓ {p}")
        
    if export_colab:
        export_for_colab(data, events, scouting_path)

    print("\n💡 Tip: Revisa los labels en un visualizador antes de entrenar.")


def main():
    p = argparse.ArgumentParser(description=f"event_labels v{VERSION}")
    p.add_argument("scouting_json", help="*_enriched.json de rally_engine")
    p.add_argument("--format", choices=["e2espot", "none"], default="e2espot")
    p.add_argument("--colab", action="store_true", help="Exportar estructura para Colab")
    args = p.parse_args()
    
    run(args.scouting_json, args.format, export_colab=args.colab)

if __name__ == "__main__":
    main()
