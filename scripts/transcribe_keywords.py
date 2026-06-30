#!/usr/bin/env python3
"""transcribe_keywords.py — ASR sobre el audio de un partido + spotting de palabras.

Transcribe el audio (faster-whisper, CPU, español) y busca las palabras que grita el
entrenador/jugadoras ("toques", "saque", "bloqueo"...) con sus timestamps. Pensado para
correr sobre un wav YA extraido (scripts/ephemeral_validate.py --keep-audio) — no re-baja
nada. Complementa audio_events (silbato/golpe) con la CAPA DE VOZ.

Uso:
    python scripts/transcribe_keywords.py <audio.wav> [--model small] [--words toques,saque]
"""
import sys
import argparse
import unicodedata

# Palabras tipicas de voleibol (es-MX) que da info de scouting. "toques" es la pedida.
DEFAULT_WORDS = [
    "toques", "toque", "saque", "saca", "bloqueo", "bloquea", "remate", "remata",
    "recibe", "recepcion", "colocada", "coloca", "fuera", "dentro", "mia", "tuya",
    "vamos", "eso", "afuera", "red", "linea", "doble", "falta",
]


def _norm(s):
    """minusculas sin acentos (para casar 'recepción'~'recepcion', 'mía'~'mia')."""
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def enhance_voice(wav, sr):
    """Realza la voz para que el ASR funcione en audio de gimnasio (ruido + voces
    lejanas): high-pass (quita rumble y golpes graves del balon, que no son voz) +
    denoise espectral del ruido estacionario (zumbido de gimnasio/publico) +
    normalizacion. Devuelve el wav realzado (float32)."""
    import numpy as np
    from scipy.signal import butter, sosfilt
    w = wav.astype("float32")
    # 1. high-pass 110 Hz: fuera rumble/golpes graves; la voz vive por encima.
    sos = butter(4, 110, btype="highpass", fs=sr, output="sos")
    w = sosfilt(sos, w).astype("float32")
    # 2. reduccion de ruido espectral (estacionario: ventilacion, murmullo de fondo).
    try:
        import noisereduce as nr
        w = nr.reduce_noise(y=w, sr=sr, stationary=True, prop_decrease=0.85
                            ).astype("float32")
    except Exception as e:
        print(f"  ⚠ denoise no aplicado ({e})", file=sys.stderr)
    # 3. normalizar a pico 0.95 (whisper espera niveles razonables).
    peak = float(np.max(np.abs(w))) + 1e-9
    return (w / peak * 0.95).astype("float32")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--model", default="small",
                    help="tamaño faster-whisper: tiny/base/small/medium (small = balance)")
    ap.add_argument("--words", default=None, help="lista separada por comas (default: voleibol)")
    ap.add_argument("--lang", default="es")
    ap.add_argument("--vad", action="store_true",
                    help="activa el VAD de Silero (descarta silencios; en gimnasio "
                         "ruidoso puede descartar TODO — por eso default OFF)")
    ap.add_argument("--enhance", action="store_true",
                    help="realza la voz (high-pass + denoise + normaliza) antes del ASR")
    args = ap.parse_args()

    words = [w.strip() for w in args.words.split(",")] if args.words else DEFAULT_WORDS
    wset = {_norm(w) for w in words}

    audio_path = args.audio
    if args.enhance:
        import soundfile as sf
        wav, sr = sf.read(args.audio, dtype="float32")
        if getattr(wav, "ndim", 1) > 1:
            wav = wav.mean(axis=1)
        print("▸ realzando voz (high-pass + denoise + normaliza)…")
        wav = enhance_voice(wav, sr)
        audio_path = args.audio.rsplit(".", 1)[0] + "_enhanced.wav"
        sf.write(audio_path, wav, sr)
        print(f"  ✓ audio realzado: {audio_path}")

    from faster_whisper import WhisperModel
    print(f"▸ cargando modelo faster-whisper '{args.model}' (CPU, int8)…")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    print(f"▸ transcribiendo {audio_path} (lang={args.lang})…")
    # Anti-alucinación (whisper alucina "¡Suscríbete!" en ruido sin voz):
    #  - condition_on_previous_text=False: no arrastra/repite la alucinación.
    #  - no_speech_threshold alto: descarta segmentos probablemente sin voz.
    #  - compression_ratio_threshold: tira texto repetitivo (señal de alucinación).
    #  - temperature con fallback: re-intenta con más aleatoriedad si colapsa.
    segments, info = model.transcribe(
        audio_path, language=args.lang, beam_size=5, vad_filter=args.vad,
        condition_on_previous_text=False, no_speech_threshold=0.6,
        compression_ratio_threshold=2.2, log_prob_threshold=-1.0,
        temperature=[0.0, 0.2, 0.4, 0.6])

    hits = []          # (t, palabra, texto_segmento)
    full = []
    for seg in segments:
        full.append((seg.start, seg.end, seg.text.strip()))
        toks = _norm(seg.text).split()
        for w in wset:
            if w in toks:
                hits.append((round(seg.start, 1), w, seg.text.strip()))

    print(f"\n=== PALABRAS CLAVE detectadas: {len(hits)} ===")
    for t, w, txt in hits:
        print(f"  [{t:>6.1f}s] '{w}'  →  \"{txt}\"")
    if not hits:
        print("  (ninguna de las palabras buscadas; revisa la transcripcion completa abajo)")

    # conteo por palabra
    from collections import Counter
    c = Counter(w for _, w, _ in hits)
    if c:
        print("\n  conteo:", dict(c.most_common()))

    print(f"\n=== TRANSCRIPCION COMPLETA ({len(full)} segmentos) ===")
    for s, e, txt in full:
        print(f"  [{s:>6.1f}-{e:>6.1f}s] {txt}")


if __name__ == "__main__":
    main()
