"""rally_intervals.py — contrato de intervalos auditables (P1, plan 2026-07-21).

Fuente de verdad de "¿este frame es JUEGO?" para el selector de sondas del
juez de video (video_judge --probe-scope). Jerarquía anti-circularidad:

  1. audio_whistle: rallies por silbato de audio_events — INDEPENDIENTE de
     los toques detectados (no puede excluir el contacto que se busca).
     Realidad medida 2026-07-21: en recinto multi-cancha (Poliforum) los
     silbatos vecinos ahogan la señal (0 rallies en seg1); en celular a pie
     de cancha sí separan. Por eso el fallback es EXPLÍCITO, nunca surtido.
  2. touch_rallies con PAD pre-saque: los rallies del detector arrancan en
     el primer toque DETECTADO — un saque no visto vive 1-3 s antes
     (medido: f105/f1425/f2250 a 1.8-5.4 s del arranque). El pad recupera
     esa franja; la circularidad residual queda declarada en `source`.
  3. sin fuente confiable: intervalos vacíos + source="none" — el caller
     decide (video_judge: controles sí, CERO sondas, probe_scope_unavailable).

Función pura sin I/O; testeable con dicts sintéticos.
"""

VERSION = "v1"

# Confianza declarada por fuente (heurística v1, no calibrada — el careo de
# fronteras del sistema de escucha la medirá post-León).
CONF_WHISTLE = 0.9
CONF_TOUCH_PADDED = 0.6
MIN_WHISTLE_RALLIES = 3   # 1-2 rallies de silbato en un partido = ruido, no señal


def _intervalo(ini, fin, source, conf):
    return {"start_frame": int(ini), "end_frame": int(fin),
            "source": source, "confidence": conf}


def construir_intervalos_auditables(enriched, *, pad_serve_s=3.0,
                                    min_whistle_rallies=MIN_WHISTLE_RALLIES):
    """→ {"intervalos", "source", "version", "diagnostics"}.

    intervalos: [{start_frame, end_frame, source, confidence}] ordenados,
    límites INCLUSIVOS. `source` global: "audio_whistle" |
    "touch_rallies_padded" | "none".
    """
    fps = enriched.get("fps") or 0
    diag = {"pad_serve_s": pad_serve_s, "fps": fps,
            "n_audio_rallies": 0, "n_touch_rallies": 0}

    # 1) silbatos (independiente de los toques)
    audio = enriched.get("audio_events") or {}
    audio_rallies = audio.get("rallies") or []
    diag["n_audio_rallies"] = len(audio_rallies)
    if fps and len(audio_rallies) >= min_whistle_rallies:
        out = []
        for r in audio_rallies:
            ini = r.get("start_frame")
            fin = r.get("end_frame")
            # segundos: audio_events viejo usa start_t/end_t; el nuevo start_s
            ini_s = r.get("start_s", r.get("start_t"))
            fin_s = r.get("end_s", r.get("end_t"))
            if ini is None and ini_s is not None:
                ini = round(ini_s * fps)
            if fin is None and fin_s is not None:
                fin = round(fin_s * fps)
            if ini is None or fin is None or fin < ini:
                continue
            out.append(_intervalo(ini, fin, "audio_whistle", CONF_WHISTLE))
        if len(out) >= min_whistle_rallies:
            return {"intervalos": sorted(out, key=lambda x: x["start_frame"]),
                    "source": "audio_whistle", "version": VERSION,
                    "diagnostics": diag}

    # 2) touch_rallies + pad pre-saque (fallback EXPLÍCITO)
    touch_rallies = enriched.get("touch_rallies") or []
    diag["n_touch_rallies"] = len(touch_rallies)
    if fps and touch_rallies:
        pad_f = round(pad_serve_s * fps)
        out = []
        for r in touch_rallies:
            ini = r.get("start_frame")
            fin = r.get("end_frame")
            if ini is None or fin is None or fin < ini:
                continue
            out.append(_intervalo(max(0, ini - pad_f), fin,
                                  "touch_rallies_padded", CONF_TOUCH_PADDED))
        if out:
            return {"intervalos": sorted(out, key=lambda x: x["start_frame"]),
                    "source": "touch_rallies_padded", "version": VERSION,
                    "diagnostics": diag}

    # 3) nada confiable — fail-declared, jamás fallback silencioso
    return {"intervalos": [], "source": "none", "version": VERSION,
            "diagnostics": diag}


def dentro_de_intervalo(frame, intervalos):
    """Límites inclusivos. Lista chica (≤ decenas): lineal es suficiente."""
    return any(iv["start_frame"] <= frame <= iv["end_frame"]
               for iv in intervalos)
