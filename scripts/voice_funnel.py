#!/usr/bin/env python3
"""voice_funnel.py — Embudo de refinación de VOZ para audio de partido.

Aprendido empíricamente sobre footage real: el audio de un partido tiene voz SÓLO
una fracción del tiempo (golpes/público/silencio el resto). Transcribir TODO a ciegas
hace que Whisper alucine en los tramos sin voz ("¡Gracias!" cada 30s, "¡Viva!" ×14).
Y separar con Demucs EMPEORA cuando la voz ya es audible. El embudo concentra el ASR
donde hay voz y filtra las alucinaciones:

  1. VAD por PANNs (clase 'Speech') → segmentos [t0,t1] donde HAY voz (no silencios).
  2. ASR enfocado SÓLO en esos segmentos (medium + anti-alucinación).
  3. Anti-repetición → tira los segmentos repetidos/colapsados (firma de alucinación).
  4. Extracción de info útil → marcadores (19-3), exclamaciones, palabras de juego, nombres.

Default `medium` (mejor relación calidad/velocidad medida; large-v3 no compensó y
demucs empeoró). Corre sobre un wav ya extraído (scripts/ephemeral_validate.py).

Uso:
    python scripts/voice_funnel.py audio.wav [--model medium] [--speech-thr 0.35]
"""
import sys
import os
import re
import argparse
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np


def _norm(s):
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


# ─── 1+2. ASR + filtro por CONFIANZA (no VAD: Silero descarta todo aquí) ─
def transcribe_confident(audio_path, model_size="medium", lang="es",
                         no_speech_max=0.95, logprob_min=-1.6):
    """ASR sin VAD (medido: Silero descarta TODO el audio de gimnasio; medium crudo sí
    saca voz real). OJO: en este audio la CONFIANZA NO discrimina alucinación — medido,
    la alucinación repetida ('¡Vamos!' ×28) sale con logprob ALTO (-0.11) y la voz real
    con logprob BAJO (-1.26). Por eso el filtro de confianza es FLOJO (sólo tira basura
    extrema); quien limpia las alucinaciones es el dedup de repeticiones (paso 3).
    Devuelve [{t0, t1, text, no_speech, conf}]."""
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segs, _ = model.transcribe(
        audio_path, language=lang, beam_size=5, vad_filter=False,
        condition_on_previous_text=False, no_speech_threshold=0.6,
        compression_ratio_threshold=2.2, log_prob_threshold=-1.0,
        temperature=[0.0, 0.2, 0.4])
    out = []
    for s in segs:
        txt = s.text.strip()
        if not txt:
            continue
        nsp = float(getattr(s, "no_speech_prob", 0.0))
        lp = float(getattr(s, "avg_logprob", 0.0))
        if nsp > no_speech_max or lp < logprob_min:   # silencio/alucinación
            continue
        out.append({"t0": round(s.start, 1), "t1": round(s.end, 1), "text": txt,
                    "no_speech": round(nsp, 2), "conf": round(lp, 2)})
    return out


# ─── 3. Anti-repetición (firma de alucinación) ──────────────────────────
def dedup_hallucinations(items, max_token_repeat=3, run_warn=4):
    """Colapsa la firma de alucinación de Whisper: RUNS del mismo texto en segmentos
    consecutivos ('¡Vamos!' ×28) → 1 entrada marcada con el conteo; y repetición de
    1-2 tokens DENTRO de un segmento ('¡Viva! ¡Viva! …'). Un run largo (≥run_warn) se
    marca `suspect_rep` (ánimo sostenido o colapso del ASR) en vez de inflar el timeline."""
    # 1) colapsar repetición intra-segmento
    norm_items = []
    for it in items:
        t = _norm(it["text"]).strip(" !¡.,¿?")
        toks = t.split()
        if toks:
            top, cnt = Counter(toks).most_common(1)[0]
            if len(set(toks)) <= 2 and cnt > max_token_repeat:
                it = {**it, "text": f"{it['text'].split()[0]} (×{cnt})", "suspect_rep": True}
                t = top
        norm_items.append((t, it))
    # 2) colapsar RUNS consecutivos del mismo texto normalizado
    out = []
    i, n = 0, len(norm_items)
    while i < n:
        t, it = norm_items[i]
        j = i
        while j < n and norm_items[j][0] == t:
            j += 1
        rep = j - i
        if rep >= run_warn:
            it = {**it, "text": f"{it['text']} (×{rep})", "suspect_rep": True}
        out.append(it)
        i = j
    return out


# ─── 4. Extracción de info útil ─────────────────────────────────────────
VOLEY = {"toque", "toques", "saque", "saca", "bloqueo", "bloquea", "remate", "remata",
         "recibe", "fuera", "dentro", "mia", "tuya", "aqui", "vamos", "red", "linea"}


def extract_info(items):
    """De los segmentos limpios saca: marcadores (19-3), palabras de juego, exclamaciones
    frecuentes (apodos/ánimo), y un timeline simple."""
    info = {"marcadores": [], "palabras_juego": [], "exclamaciones_top": [], "timeline": []}
    palabras = Counter()
    for it in items:
        txt = it["text"]
        # marcador tipo 19-3 / 6-8
        for m in re.findall(r"\b(\d{1,2})\s*[-–/]\s*(\d{1,2})\b", txt):
            info["marcadores"].append({"t": it["t0"], "marcador": f"{m[0]}-{m[1]}"})
        toks = set(_norm(txt).split())
        for w in toks & VOLEY:
            info["palabras_juego"].append({"t": it["t0"], "palabra": w, "frase": txt})
        for w in _norm(txt).strip(" !¡.,¿?").split():
            if len(w) >= 3:
                palabras[w] += 1
        info["timeline"].append({"t": it["t0"], "text": txt})
    info["exclamaciones_top"] = palabras.most_common(15)
    return info


def run(audio_path, model="medium", speech_thr=0.35):
    print(f"▸ [1+2/4] ASR ({model}) + filtro por confianza…")
    items = transcribe_confident(audio_path, model_size=model)
    print(f"  → {len(items)} segmentos con voz confiable")
    print("▸ [3/4] anti-repetición…")
    items = dedup_hallucinations(items)
    print(f"  → {len(items)} tras quitar alucinaciones repetidas")
    print("▸ [4/4] extracción de info…")
    info = extract_info(items)
    return items, info


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Embudo de refinación de voz")
    ap.add_argument("audio")
    ap.add_argument("--model", default="medium")
    ap.add_argument("--speech-thr", type=float, default=0.35)
    args = ap.parse_args()
    items, info = run(args.audio, model=args.model, speech_thr=args.speech_thr)

    print("\n=== TRANSCRIPCIÓN REFINADA ===")
    for it in items:
        flag = " ⚠" if it.get("suspect") else ""
        print(f"  [{it['t0']:>6.1f}s] {it['text']}{flag}")
    print("\n=== INFO EXTRAÍDA ===")
    print(f"  marcadores: {info['marcadores']}")
    print(f"  palabras de juego: {[(p['t'], p['palabra']) for p in info['palabras_juego']]}")
    print(f"  exclamaciones top: {info['exclamaciones_top']}")


if __name__ == "__main__":
    main()
